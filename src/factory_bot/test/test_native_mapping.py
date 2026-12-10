# AI-assisted (Assignment 2): verify native mapping against every Python scan result.
"""ROS-free equivalence, boundary cases and library discovery for mapping/ICP."""
import ctypes as ct
import math
from pathlib import Path
import sys
from types import ModuleType

import numpy as np
import pytest
import yaml

from factory_bot.benchmark_mapping import Measurement, read_synthetic
from factory_bot.compare_maps import load_map, read_pgm
from factory_bot.icp import WallLookup, icp_localize, relocalize, scan_to_points
from factory_bot.mapping_data import MappingData, compose, inverse
from factory_bot import native_mapping as native
from factory_bot.ogm import OccupancyGridMapper


@pytest.fixture(scope='module')
def lib():
    try:
        return native.library()
    except FileNotFoundError as error:
        pytest.skip(str(error))


@pytest.fixture(scope='module')
def route():
    return read_synthetic(every=1, step_m=0.5)


@pytest.fixture(scope='module')
def walls(lib, route):
    _, occupied, res, origin = route
    return WallLookup(occupied, res, origin), native.NativeIcp(occupied, res, origin)


def assert_icp_equal(left, right, *, compare_iterations=True):
    a, ai = left
    b, bi = right
    assert math.dist(a[:2], b[:2]) < 1e-4
    assert abs(math.atan2(math.sin(a[2]-b[2]), math.cos(a[2]-b[2]))) < 1e-4
    assert ai['matched'] == pytest.approx(bi['matched'], abs=1e-6, rel=0)
    assert ai['rms'] == pytest.approx(bi['rms'], abs=1e-10, rel=0)
    if compare_iterations:
        assert ai['iterations'] == bi['iterations']
    else:
        assert 0 <= bi['iterations'] <= 20


def test_occupancy_grids_are_identical_after_every_scan(lib, route):
    samples = route[0]
    py = MappingData('ogm', samples[0].truth, backend='python')
    c = MappingData('ogm', samples[0].truth, backend='c')
    for sample in samples:
        assert py.add_scan(sample.stamp, sample.scan, sample.odometry) == c.add_scan(
            sample.stamp, sample.scan, sample.odometry)
        np.testing.assert_array_equal(py.datasets()['ogm_odom'], c.datasets()['ogm_odom'])


def test_slam_poses_keyframes_and_maps_agree_after_every_scan(lib):
    base = read_synthetic(every=1, step_m=0.05, limit=80)[0]
    rng = np.random.default_rng(0)
    samples = []
    for sample in base:
        odom = (sample.odometry[0] + float(rng.normal(0, 0.02)),
                sample.odometry[1] + float(rng.normal(0, 0.02)),
                sample.odometry[2] + float(rng.normal(0, 0.01)))
        samples.append(Measurement(sample.stamp, sample.scan, odom, sample.truth))
    py = MappingData('slam', samples[0].truth, backend='python')
    c = MappingData('slam', samples[0].truth, backend='c')
    keyframes = non_keyframes = 0
    position_correction = yaw_correction = False
    prev_maps, odom_origin = 0, None
    anchor = samples[0].truth
    for sample in samples:
        if odom_origin is None:
            odom_origin = sample.odometry
        prior = compose(anchor, compose(inverse(odom_origin), sample.odometry))
        a = py.add_scan(sample.stamp, sample.scan, sample.odometry)
        b = c.add_scan(sample.stamp, sample.scan, sample.odometry)
        np.testing.assert_allclose(a[:2], b[:2], atol=1e-6, rtol=0)
        assert abs(math.atan2(math.sin(a[2]-b[2]), math.cos(a[2]-b[2]))) < 1e-6
        assert py.slam_maps == c.slam_maps
        np.testing.assert_array_equal(py.datasets()['slam'], c.datasets()['slam'])
        if math.dist(a[:2], prior[:2]) > 1e-9:
            position_correction = True
        if abs(math.atan2(math.sin(a[2]-prior[2]), math.cos(a[2]-prior[2]))) > 1e-9:
            yaw_correction = True
        if py.slam_maps > prev_maps:
            keyframes += 1
            prev_maps = py.slam_maps
        else:
            non_keyframes += 1
    assert keyframes and non_keyframes
    assert position_correction and yaw_correction


def test_icp_offset_diagonal_wall(lib):
    res, origin, n = 0.05, (0.0, 0.0), 12
    occupied = np.zeros((n, n + 10), dtype=bool)
    for r in range(n):
        occupied[r, r + 10] = True
    points = np.array([[(r + 10 + 0.5) * res, (r + 0.5) * res] for r in range(n)])
    guess = (0.08, -0.05, 0.07)
    py = WallLookup(occupied, res, origin)
    c = native.NativeIcp(occupied, res, origin)
    assert_icp_equal(icp_localize(points, guess, py), c.localize(points, guess))


def test_icp_agrees_on_every_scan(walls, route):
    py, c = walls
    for sample in route[0]:
        points = scan_to_points(*sample.scan)
        c_points = native.scan_to_points(*sample.scan)
        np.testing.assert_allclose(points, c_points, atol=5e-15, rtol=0)
        guess = (sample.truth[0]+0.12, sample.truth[1]-0.08, sample.truth[2]+0.05)
        assert_icp_equal(icp_localize(points, guess, py), c.localize(c_points, guess))


def test_relocalize_from_a_pushed_guess(walls, route):
    py, c = walls
    sample = route[0][0]
    points = scan_to_points(*sample.scan)
    guess = (sample.truth[0]+1.2, sample.truth[1]-0.9, sample.truth[2]+0.4)
    expected = relocalize(points, guess, py)
    assert expected[1]['matched'] > 0.8
    assert_icp_equal(expected, c.relocalize(points, guess))


@pytest.mark.parametrize('keep', [0, 1, 4, -1])
def test_relocalize_nonbinary_grid_steps_and_keep_slice(walls, route, keep):
    py, c = walls
    points = scan_to_points(*route[0][0].scan)
    guess = (0.2, -0.1, 0.1)
    options = dict(xy_range=0.37, xy_step=0.19, yaw_range=0.21, yaw_step=0.13, keep=keep)
    # Near-equal RMS minima can select different converged starts after roundoff;
    # the winning start's iteration count then differs despite the same final pose.
    assert_icp_equal(relocalize(points, guess, py, **options), c.relocalize(points, guess, **options),
                     compare_iterations=keep in (0, 1))


@pytest.mark.parametrize('iterations', [0, 1, 2, 20])
def test_icp_iteration_limit_and_quality(walls, route, iterations):
    py, c = walls
    points = scan_to_points(*route[0][0].scan)
    guess = (0.12, -0.08, 0.05)
    assert_icp_equal(icp_localize(points, guess, py, iterations=iterations),
                     c.localize(points, guess, iterations=iterations))


@pytest.mark.parametrize('points', [np.empty((0, 2)), np.zeros((9, 2)),
                                   np.full((12, 2), 1e300)])
def test_icp_empty_too_few_and_outside_points(walls, points):
    py, c = walls
    # The reference casts huge coordinates to int and computes their squared norm.
    with np.errstate(invalid='ignore', over='ignore'):
        assert_icp_equal(icp_localize(points, (0., 0., 0.), py), c.localize(points, (0., 0., 0.)))


def test_wall_lookup_ties_pair_gate_and_convergence(lib):
    occupied = np.zeros((7, 7), dtype=bool)
    occupied[2, 3] = occupied[3, 2] = occupied[3, 4] = True
    py = WallLookup(occupied, 0.1, (0, 0), max_distance=0.1)
    c = native.NativeIcp(occupied, 0.1, (0, 0), max_distance=0.1)
    # Three equidistant neighbours: dr=-1 wins the Python stable sort.
    points = np.tile([0.35, 0.35], (12, 1))
    for gate in [0.1-1e-10, 0.1, 0.1+1e-10]:
        assert_icp_equal(icp_localize(points, (0, 0, 0), py, max_distance=gate),
                         c.localize(points, (0, 0, 0), max_distance=gate))
    centres = np.tile(py.walls, (4, 1))
    expected = icp_localize(centres, (0, 0, 0), py)
    assert expected[1]['iterations'] == 1
    assert_icp_equal(expected, c.localize(centres, (0, 0, 0)))


def test_scan_to_points_filter_offset_stride_and_output_bound(lib):
    ranges = [1., np.inf, np.nan, .05, 2., -np.inf, 11.88, 12., .12, 3.]
    for step in [1, 2, 3]:
        args = (ranges, -0.8, 0.12, 0.12, 12.)
        np.testing.assert_allclose(scan_to_points(*args, laser_x=.17, step=step),
            native.scan_to_points(*args, laser_x=.17, step=step), atol=1e-15, rtol=0)
    buffer = native.scan_buffer(ranges, -0.8, .12, .12, 12.)
    out = (ct.c_double*4)(-99, -99, -99, -99)
    assert lib.icp_scan_to_points(ct.byref(buffer), .17, 1, out, 1) == 1
    assert list(out)[2:] == [-99, -99]


def test_wall_table_rejects_invalid_maps_and_frees(lib):
    occupied = np.ones((2, 2), dtype=np.uint8)
    ptr = occupied.ctypes.data_as(ct.POINTER(ct.c_uint8))
    for height, width, res, reach in [(0, 2, .1, .5), (2, 2, 0., .5),
                                      (2, 2, .1, -1.), (2, 2, .1, np.nan),
                                      (2147483647, 2147483647, .1, .5)]:
        assert not lib.walls_create(ptr, height, width, res, 0., 0., reach)
    # A reach much larger than the table is clipped safely, including overflow to inf.
    for reach in [0., .5, 1e300]:
        handle = lib.walls_create(ptr, 2, 2, .1, 0., 0., reach)
        assert handle
        lib.walls_destroy(handle)
    lib.walls_destroy(None)
    with pytest.raises(ValueError, match='native wall table'):
        native.NativeIcp(np.zeros((2, 2)), .1, (0, 0))


def test_grid_save_pgm_round_trip(lib, route, tmp_path):
    options = dict(width_m=16.6, height_m=14.6, resolution=.05, origin=(-1.3, -1.3),
                   max_range=12., sensor_offset=.10)
    py, c = OccupancyGridMapper(**options), native.NativeOccupancyGrid(**options)
    for sample in route[0]:
        py.update(*sample.truth, *sample.scan)
        c.update(*sample.truth, *sample.scan)
    values = py.to_occupancy()
    pixels = np.full(values.shape, 205, dtype=np.uint8)
    pixels[(values >= 0) & (values <= 19)] = 254
    pixels[values >= 65] = 0
    path = tmp_path / 'grid.pgm'
    assert c.save_pgm(path)
    assert path.read_bytes().startswith(b'P5\n')
    np.testing.assert_array_equal(read_pgm(path), pixels[::-1])
    meta = dict(image=path.name, resolution=.05, origin=[-1.3, -1.3, 0],
                negate=0, occupied_thresh=.65, free_thresh=.196)
    yaml_path = path.with_suffix('.yaml')
    yaml_path.write_text(yaml.safe_dump(meta))
    np.testing.assert_array_equal(load_map(yaml_path)[0], values >= 65)
    assert not c.save_pgm(tmp_path / 'absent' / 'grid.pgm')


def test_grid_save_pgm_threshold_boundaries(lib, tmp_path):
    # Custom free/occupied deltas so one scan lands on each PGM cutover value.
    cases = ((19, -1.4503375035086772, False, 254), (20, -1.3865874271853702, False, 205),
             (64, 0.5754300863152784, True, 205), (65, 0.6191116729621244, True, 0))
    for occupancy, delta, hit, pixel in cases:
        occupied = float(delta) if hit else 0.85
        free = -0.4 if hit else float(delta)
        handle = lib.grid_create(1, 1, 1.0, 0.0, 0.0, 10.0, 0.0, occupied, free, -5.0, 5.0)
        assert handle
        ranges = (ct.c_double * 1)(0.2 if hit else 5.0)
        scan = native.Scan(ranges, 1, 0.0, 0.0, 0.12, 12.0)
        pose = (ct.c_double * 3)(*( (0.5, 0.5, 0.0) if hit else (-0.5, 0.5, 0.0) ))
        lib.grid_scan(handle, pose, ct.byref(scan))
        out = (ct.c_int8 * 1)()
        lib.grid_read(handle, out)
        assert out[0] == occupancy
        path = tmp_path / f'threshold_{occupancy}.pgm'
        assert lib.grid_save_pgm(handle, str(path).encode())
        assert int(read_pgm(path).flat[0]) == pixel
        lib.grid_destroy(handle)


def test_library_search_order_and_missing_diagnostic(lib, monkeypatch, tmp_path):
    fake_source = tmp_path / 'src' / 'factory_bot' / 'factory_bot' / 'native_mapping.py'
    monkeypatch.setattr(native, '__file__', str(fake_source))
    override = tmp_path / 'override.so'
    monkeypatch.setenv('FACTORY_MAPPING_LIB', str(override))
    ament = ModuleType('ament_index_python')
    packages = ModuleType('ament_index_python.packages')
    packages.get_package_prefix = lambda name: str(tmp_path / 'install')
    monkeypatch.setitem(sys.modules, 'ament_index_python', ament)
    monkeypatch.setitem(sys.modules, 'ament_index_python.packages', packages)
    paths = list(native._candidate_libraries())
    assert paths[0] == override
    assert all(p.parent == tmp_path / 'src' / 'factory_mapping_c' / 'build' for p in paths[1:3])
    assert all(p.parent == tmp_path / 'install' / 'lib' for p in paths[3:])
    # Valid fallback exists, but a missing override must still win (no silent fallback).
    fallback = tmp_path / 'src' / 'factory_mapping_c' / 'build'
    fallback.mkdir(parents=True)
    real = Path(lib._name)
    (fallback / real.name).write_bytes(real.read_bytes())
    native.library.cache_clear()
    try:
        with pytest.raises(FileNotFoundError, match='FACTORY_MAPPING_LIB'):
            native.library()
        override.write_bytes(b'not a shared library')
        with pytest.raises(OSError):
            native.library()
    finally:
        native.library.cache_clear()
