"""Compare the C and Python mapping pipelines on identical recorded or synthetic scans."""
import argparse
from bisect import bisect_left
from dataclasses import dataclass
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import statistics
import subprocess
import sys
import time

import numpy as np

from factory_bot.icp import WallLookup, icp_localize, scan_to_points
from factory_bot.mapping_data import MappingData


@dataclass
class Measurement:
    stamp: int
    scan: tuple
    odometry: tuple
    truth: tuple | None


PKG = Path(__file__).resolve().parents[1]


def stamped_pose(message, offset):
    p, q = message.pose.pose.position, message.pose.pose.orientation
    yaw = math.atan2(2*(q.w*q.z + q.x*q.y), 1-2*(q.y*q.y + q.z*q.z))
    return p.x-offset, p.y-offset, yaw


def read_bag(path, every, limit, offset):
    from nav_msgs.msg import Odometry
    from rclpy.serialization import deserialize_message
    from rosbag2_py import ConverterOptions, SequentialReader, StorageFilter, StorageOptions
    from sensor_msgs.msg import LaserScan
    import yaml

    scan_topic, odom_topic, truth_topic = ('/robot1/scan', '/robot1/odom', '/robot1/ground_truth')
    metadata = yaml.safe_load((path / 'metadata.yaml').read_text())
    storage = metadata['rosbag2_bagfile_information']['storage_identifier']
    reader = SequentialReader()
    reader.open(StorageOptions(uri=str(path), storage_id=storage), ConverterOptions('', ''))
    reader.set_filter(StorageFilter(topics=[scan_topic, odom_topic, truth_topic]))
    scans, odometry, truth = [], {}, {}
    scan_count = 0
    while reader.has_next():
        topic, raw, _ = reader.read_next()
        if topic == scan_topic:
            scan_count += 1
            if scan_count % every:
                continue
        msg = deserialize_message(raw, LaserScan if topic == scan_topic else Odometry)
        stamp = msg.header.stamp.sec*1_000_000_000 + msg.header.stamp.nanosec
        if topic == scan_topic:
            meta = (msg.angle_min, msg.angle_increment, msg.range_min, msg.range_max)
            if (msg.header.frame_id.lstrip('/') == 'robot1/laser_link' and len(msg.ranges) >= 20 and
                    all(math.isfinite(v) for v in meta) and 0 <= msg.range_min < msg.range_max):
                scans.append((stamp, (np.asarray(msg.ranges, dtype=float), *meta)))
        else:
            pose = stamped_pose(msg, offset if topic == truth_topic else 0.)
            if all(math.isfinite(v) for v in pose):
                (truth if topic == truth_topic else odometry)[stamp] = pose

    def closest(stamp, times, poses):
        i = bisect_left(times, stamp)
        candidate = min(times[max(0,i-1):i+1], key=lambda t: abs(t-stamp), default=None)
        return poses[candidate] if candidate is not None and abs(candidate-stamp) <= 100_000_000 else None

    odom_times, truth_times = sorted(odometry), sorted(truth)
    samples = []
    for stamp, scan in sorted(scans, key=lambda item: item[0]):
        odom = closest(stamp, odom_times, odometry)
        if odom is not None:
            samples.append(Measurement(stamp, scan, odom, closest(stamp, truth_times, truth)))
            if limit and len(samples) >= limit:
                break
    if not samples:
        raise ValueError('Bag has no timestamp-matched primary laser scans and odometry')
    return samples


def ray_cast_scan(occupied, resolution, origin, pose, n=360, range_min=0.12, range_max=12.0,
                  laser_x=0.10):
    """Ray-cast all beams together; stop at the first wall or map boundary."""
    x, y, yaw = pose
    sx, sy = x + laser_x * math.cos(yaw), y + laser_x * math.sin(yaw)
    angles = yaw - math.pi + 2 * math.pi * np.arange(n) / n
    distances = np.arange(1, math.ceil(range_max / (resolution/2)) + 1) * (resolution/2)
    cols = np.floor((sx + np.cos(angles)[:, None]*distances - origin[0])/resolution).astype(int)
    rows = np.floor((sy + np.sin(angles)[:, None]*distances - origin[1])/resolution).astype(int)
    h, w = occupied.shape
    inside = (rows >= 0) & (rows < h) & (cols >= 0) & (cols < w)
    wall = occupied[np.clip(rows, 0, h-1), np.clip(cols, 0, w-1)] & inside
    event = wall | ~inside
    first = event.argmax(axis=1)
    hit = event.any(axis=1) & wall[np.arange(n), first]
    ranges = np.where(hit, distances[first], np.inf)
    return np.where(ranges >= range_min, ranges, np.nan)


def read_synthetic(every=4, limit=0, step_m=0.05):
    import yaml
    from factory_bot.compare_maps import load_map

    occupied, res, origin = load_map(PKG / 'maps' / 'factory_map.yaml')
    gazebo = yaml.safe_load((PKG / 'config' / 'mapping_route.yaml').read_text())['waypoints_gazebo']
    points = [(0.0, 0.0)] + [(p[0] - 1.0, p[1] - 1.0) for p in gazebo]
    poses = []
    for (x0, y0), (x1, y1) in zip(points, points[1:]):
        dist = math.hypot(x1 - x0, y1 - y0)
        yaw = math.atan2(y1 - y0, x1 - x0)
        n = max(1, int(math.ceil(dist / step_m)))
        for i in range(n):
            t = i / n
            poses.append((x0 + t * (x1 - x0), y0 + t * (y1 - y0), yaw))
    poses.append((points[-1][0], points[-1][1], poses[-1][2] if poses else 0.0))
    meta = (-math.pi, 2 * math.pi / 360, 0.12, 12.0)
    samples = []
    for i, pose in enumerate(poses):
        if every > 1 and (i % every):
            continue
        scan = (ray_cast_scan(occupied, res, origin, pose), *meta)
        # Slight odometry drift so ICP has work to do; truth stays exact.
        odom = (pose[0] + 0.05, pose[1] - 0.03, pose[2] + 0.02)
        samples.append(Measurement(i, scan, odom, pose))
        if limit and len(samples) >= limit:
            break
    if not samples:
        raise ValueError('Synthetic route produced no scans')
    return samples, occupied, res, origin


def replay(backend, mode, samples, anchor):
    start = time.perf_counter_ns()
    data = MappingData(mode, anchor, backend=backend)
    setup_seconds = (time.perf_counter_ns()-start)/1e9
    timings, estimates, errors, yaw_errors = [], [], [], []
    cpu_start = time.process_time()
    for sample in samples:
        start = time.perf_counter_ns()
        pose = data.add_scan(sample.stamp, sample.scan, sample.odometry)
        timings.append((time.perf_counter_ns()-start) / 1e6)
        estimates.append(pose)
        if sample.truth is not None:
            errors.append(math.dist(pose[:2], sample.truth[:2]))
            angle = pose[2] - sample.truth[2]
            yaw_errors.append(math.degrees(math.atan2(math.sin(angle), math.cos(angle))))
    cpu = time.process_time() - cpu_start
    values = data.datasets()['slam' if mode == 'slam' else 'ogm_odom']
    return {
        'scans': data.scans, 'setup_seconds': setup_seconds,
        'elapsed_seconds': sum(timings)/1000, 'cpu_seconds': cpu,
        'ms_per_scan': float(np.mean(timings)),
        'median_scan_ms': float(np.median(timings)), 'p95_scan_ms': float(np.percentile(timings, 95)),
        'keyframes': data.slam_maps, 'truth_pairs': len(errors),
        'position_rmse_m': float(np.sqrt(np.mean(np.square(errors)))) if errors else None,
        'yaw_rmse_deg': float(np.sqrt(np.mean(np.square(yaw_errors)))) if errors else None,
        'known_percent': float(100*np.mean((values >= 65) | ((values >= 0) & (values <= 19)))),
    }, values, np.asarray(estimates)


def replay_icp(backend, samples, map_meta):
    if backend == 'c':
        from factory_bot.native_mapping import (NativeIcp as Lookup, icp_localize as localize,
                                                scan_to_points as points_from_scan)
    else:
        Lookup, localize, points_from_scan = WallLookup, icp_localize, scan_to_points
    start = time.perf_counter_ns()
    walls = Lookup(*map_meta, max_distance=0.5)
    setup_seconds = (time.perf_counter_ns()-start)/1e9
    timings, poses, matched = [], [], []
    cpu_start = time.process_time()
    for sample in samples:
        start = time.perf_counter_ns()
        points = points_from_scan(*sample.scan)
        pose, info = localize(points, sample.odometry, walls)
        timings.append((time.perf_counter_ns() - start) / 1e6)
        poses.append(pose)
        matched.append(info['matched'])
    cpu = time.process_time() - cpu_start
    return {
        'scans': len(poses), 'setup_seconds': setup_seconds,
        'elapsed_seconds': sum(timings) / 1000, 'cpu_seconds': cpu,
        'ms_per_scan': float(np.mean(timings)),
        'median_scan_ms': float(np.median(timings)), 'p95_scan_ms': float(np.percentile(timings, 95)),
        'mean_matched': float(np.mean(matched)),
    }, np.asarray(poses), np.asarray(matched)


def _summarize(trials):
    keys = ('setup_seconds', 'elapsed_seconds', 'cpu_seconds', 'ms_per_scan',
            'median_scan_ms', 'p95_scan_ms')
    summary = {**trials[-1]}
    for key in keys:
        values = [trial[key] for trial in trials]
        summary[key] = float(statistics.median(values))
        summary[key + '_min'] = float(min(values))
        summary[key + '_max'] = float(max(values))
    return summary


def sample_fingerprint(samples):
    digest = hashlib.sha256()
    for sample in samples:
        digest.update(str(sample.stamp).encode())
        digest.update(np.asarray(sample.scan[0], dtype=np.float64).tobytes())
        digest.update(np.asarray((*sample.scan[1:], *sample.odometry), dtype=np.float64).tobytes())
    return digest.hexdigest()


def benchmark(samples, anchor, repeats, map_meta=None):
    if map_meta is None:
        from factory_bot.compare_maps import load_map
        map_meta = load_map(PKG / 'maps' / 'factory_map.yaml')
    report = {}
    fingerprint = sample_fingerprint(samples)
    for mode in ('ogm', 'slam', 'icp'):
        trials = {'python': [], 'c': []}
        equality, run_order = [], []
        for repeat in range(repeats):
            order = ('c', 'python') if repeat % 2 else ('python', 'c')
            run_order.append(list(order))
            outputs = {}
            for backend in order:
                if mode == 'icp':
                    result, poses, matched = replay_icp(backend, samples, map_meta)
                    outputs[backend] = (matched, poses)
                else:
                    result, grid, poses = replay(backend, mode, samples, anchor)
                    outputs[backend] = (grid, poses)
                assert result['scans'] == len(samples)
                assert sample_fingerprint(samples) == fingerprint, 'backend mutated replay input'
                result['input_sha256'] = fingerprint
                trials[backend].append(result)
            first, second = outputs['python'][1], outputs['c'][1]
            yaw = first[:, 2] - second[:, 2]
            checks = {
                'max_position_difference_m': float(np.linalg.norm(first[:, :2]-second[:, :2], axis=1).max()),
                'max_yaw_difference_rad': float(np.abs(np.arctan2(np.sin(yaw), np.cos(yaw))).max()),
            }
            left, right = outputs['python'][0], outputs['c'][0]
            if mode == 'icp':
                checks['max_matched_fraction_difference'] = float(np.abs(left-right).max())
            else:
                checks['equal_probability_cells_percent'] = float(100*np.mean(left == right))
            equality.append(checks)
        summary = {backend: _summarize(results) for backend, results in trials.items()}
        # Report the worst difference across EVERY repeat and every scan pose.
        checks = {key: (min if key.endswith('percent') else max)(row[key] for row in equality)
                  for key in equality[0]}
        report[mode] = dict(
            summaries=summary, trials=trials, run_order=run_order,
            wall_speedup=summary['python']['ms_per_scan']/summary['c']['ms_per_scan'],
            **checks, note='C timing includes the ctypes call overhead')
    return report


def platform_facts():
    compiler = None
    for cmd in (('clang', '--version'), ('cc', '--version'), ('gcc', '--version')):
        try:
            compiler = subprocess.check_output(cmd, text=True, stderr=subprocess.STDOUT).splitlines()[0]
            break
        except (OSError, subprocess.CalledProcessError):
            continue
    return {
        'machine': platform.platform(),
        'processor': platform.processor(),
        'cpu_count': os.cpu_count(),
        'python': sys.version.split()[0],
        'numpy': np.__version__,
        'compiler': compiler,
        'c_timing_includes_ctypes_overhead': True,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('bag', type=Path, nargs='?', default=None)
    parser.add_argument('--synthetic', action='store_true',
                        help='Ray-cast factory_map along mapping_route (no ROS imports)')
    parser.add_argument('--every', type=int, default=4, help='Use every Nth recorded scan')
    parser.add_argument('--limit', type=int, default=0, help='Maximum matched scans (zero uses the whole bag)')
    parser.add_argument('--repeats', type=int, default=5)
    parser.add_argument('--anchor', nargs=3, type=float, metavar=('X', 'Y', 'YAW'),
                        help='Initial map pose. Defaults to first matched simulator pose if available.')
    parser.add_argument('--truth-offset', type=float, default=1.,
                        help='Subtract from simulator x and y to align with the factory map frame')
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    if args.every < 1 or args.limit < 0 or args.repeats < 1 or not math.isfinite(args.truth_offset):
        parser.error('require positive --every and --repeats, nonnegative --limit and finite --truth-offset')
    if args.synthetic and args.bag is not None:
        parser.error('choose either a bag path or --synthetic')
    if args.synthetic:
        samples, occupied, res, origin = read_synthetic(args.every, args.limit)
        map_meta = (occupied, res, origin)
        source = {'mode': 'synthetic', 'route': 'config/mapping_route.yaml'}
    else:
        if args.bag is None:
            parser.error('bag path is required unless --synthetic is set')
        samples = read_bag(args.bag, args.every, args.limit, args.truth_offset)
        map_meta = None
        source = {'mode': 'bag', 'bag': args.bag.name, 'truth_offset': args.truth_offset}
    anchor = args.anchor or samples[0].truth or (0., 0., 0.)
    from factory_bot.native_mapping import library
    start = time.perf_counter_ns()
    loaded = library()
    library_load_seconds = (time.perf_counter_ns()-start)/1e9
    report = {
        **source,
        'scans': len(samples), 'every_n_scans': args.every,
        'repeats': args.repeats, 'anchor': list(anchor),
        'anchor_source': 'argument' if args.anchor else 'first ground truth' if samples[0].truth else 'origin',
        'platform': platform_facts(),
        'native_library_load_seconds': library_load_seconds,
        'native_library_path': loaded._name,
        'note': 'C timing includes the ctypes call overhead',
        'icp_equivalence_note': (
            'Near-tied relocalization candidates can start from different candidates in C and '
            'Python and so report different iteration counts while reaching the same pose; the '
            'timed ICP pipeline covers scan conversion plus localization, not relocalization.'),
        'timing_method': ('ms_per_scan is elapsed scan time divided by scan count, summarized as '
                          'median/min/max across repeats. Grid or wall-table creation is timed '
                          'once per replay in setup_seconds. ICP scan time includes scan-to-points '
                          'and localization. Input generation, map loading, native library loading, '
                          'result extraction and equality checks are excluded from scan time.'),
        'modes': benchmark(samples, anchor, args.repeats, map_meta=map_meta),
    }
    output = json.dumps(report, indent=2)
    if args.output:
        args.output.write_text(output+'\n')
    print(output)


if __name__ == '__main__':
    main()
