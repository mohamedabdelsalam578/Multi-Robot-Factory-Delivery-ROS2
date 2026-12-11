"""Multi-seed train / score / summary for mapless navigation (ROS-free).

  python -m factory_bot.navigation_seeds train --algorithm double_dqn --backend c \\
      --huber 10 --seeds 31 32 33 34 35 --steps 1000000 --out DIR --jobs 4
  python -m factory_bot.navigation_seeds score --weights DIR --out results/navigation_v2/seeds.csv
  python -m factory_bot.navigation_seeds summary --csv a.csv b.csv --shipped shipped.csv --out DIR
  python -m factory_bot.navigation_seeds shipped --config src/factory_bot/config --out shipped.csv
  python -m factory_bot.navigation_seeds install --v2 v2.json --weights DIR --config DIR
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import shutil
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import re
import statistics
import subprocess
import sys
import time

import numpy as np

from factory_bot import navigation_arenas as arenas
from factory_bot.navigation_env import evaluate

# Student-t critical values for a two-sided 95 % interval (df = n - 1), n = 2..10.
T95 = {2: 12.706, 3: 4.303, 4: 3.182, 5: 2.776, 6: 2.571,
       7: 2.447, 8: 2.365, 9: 2.306, 10: 2.262}

CSV_FIELDS = ('algorithm', 'backend', 'huber', 'seed', 'steps', 'arenas', 'capture',
              'episodes', 'reached', 'collisions', 'zone', 'timeouts', 'near_goal_timeouts',
              'mean_time_s', 'train_s', 'sha')
REQUIRED_CSV_FIELDS = frozenset(CSV_FIELDS)
NAME_RE = re.compile(
    r'^(?P<algorithm>double_dqn|ppo)(?:_h(?P<huber>[0-9.]+))?'
    r'_(?P<backend>c|rust|python)_s(?P<seed>\d+)_(?P<steps>\d+)\.(?P<ext>npz|zip)$')

SHIPPED_FILES = {
    'double_dqn.zip': ('double_dqn', 'python'),
    'ppo.zip': ('ppo', 'python'),
    'double_dqn_c.npz': ('double_dqn', 'c'),
    'ppo_c.npz': ('ppo', 'c'),
    'double_dqn_rust.npz': ('double_dqn', 'rust'),
    'ppo_rust.npz': ('ppo', 'rust'),
}
SHIPPED_NAME = {pair: name for name, pair in SHIPPED_FILES.items()}
V2_MODE = {
    ('double_dqn', 'python'): 'double_dqn_v2',
    ('ppo', 'python'): 'ppo_v2',
    ('double_dqn', 'c'): 'double_dqn_c_v2',
    ('ppo', 'c'): 'ppo_c_v2',
    ('double_dqn', 'rust'): 'double_dqn_rust_v2',
    ('ppo', 'rust'): 'ppo_rust_v2',
}
V2_EXT = {'python': '.zip', 'c': '.npz', 'rust': '.npz'}
DEFAULT_V2_CAPTURE = 0.5


def huber_tag(huber):
    value = float(huber)
    return str(int(value)) if value == int(value) else str(value)


def weight_name(algorithm, backend, seed, steps, huber=1.0):
    ext = 'zip' if backend == 'python' else 'npz'
    if algorithm == 'double_dqn':
        return f'{algorithm}_h{huber_tag(huber)}_{backend}_s{seed}_{steps}.{ext}'
    return f'{algorithm}_{backend}_s{seed}_{steps}.{ext}'


def parse_weight_name(name):
    match = NAME_RE.match(Path(name).name)
    if not match:
        raise ValueError(f'unrecognised weight file name: {name}')
    info = match.groupdict()
    huber = None if info['huber'] is None else float(info['huber'])
    if info['algorithm'] == 'double_dqn' and huber is None:
        raise ValueError(f'double_dqn weight name needs huber: {name}')
    if info['algorithm'] == 'ppo' and huber is not None:
        raise ValueError(f'ppo weight name must omit huber: {name}')
    expected = 'zip' if info['backend'] == 'python' else 'npz'
    if info['ext'] != expected:
        raise ValueError(f'extension {info["ext"]} does not match backend {info["backend"]}')
    return dict(algorithm=info['algorithm'], backend=info['backend'], huber=huber,
                seed=int(info['seed']), steps=int(info['steps']))


def is_weight_file(path):
    name = Path(path).name
    return not name.startswith('.tmp-') and bool(NAME_RE.match(name))


def tmp_weight_path(path):
    path = Path(path)
    return path.with_name(f'.tmp-{path.name}')


def file_sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for chunk in iter(lambda: handle.read(65536), b''):
            digest.update(chunk)
    return digest.hexdigest()[:16]


def mean_sd_ci(values):
    """Return n, mean, sample sd, (lo, hi) 95 % CI of the mean. sd/CI are None when n < 2."""
    values = list(values)
    n = len(values)
    mean = statistics.fmean(values) if n else float('nan')
    if n < 2:
        return n, mean, None, (None, None)
    if n > 10:
        raise ValueError('t table covers 2..10 seeds')
    sd = statistics.stdev(values)
    half = T95[n] * sd / math.sqrt(n)
    return n, mean, sd, (mean - half, mean + half)


def build_score_row(info, arenas_name, capture, result, train_s, sha):
    """One CSV row: collisions includes restricted-zone entries; zone is that part alone."""
    zone = int(result.get('zone', 0))
    huber_s = '' if info.get('huber') in (None, '') else huber_tag(info['huber'])
    seed = info['seed']
    steps = info.get('steps', '')
    return dict(
        algorithm=info['algorithm'], backend=info['backend'], huber=huber_s,
        seed=seed if seed == 'a1' else int(seed),
        steps='' if steps in ('', None) else int(steps),
        arenas=arenas_name, capture=float(capture), episodes=int(result['episodes']),
        reached=int(result['reached']), collisions=int(result['collisions']) + zone,
        zone=zone, timeouts=int(result['timeouts']),
        near_goal_timeouts=result.get('near_goal_timeouts', ''),
        mean_time_s=result['mean_time_s'], train_s=train_s, sha=sha)


def _seed_sort_value(seed):
    try:
        return (0, int(seed))
    except (TypeError, ValueError):
        return (1, str(seed))


def _steps_sort_value(steps):
    try:
        return (0, int(steps))
    except (TypeError, ValueError):
        return (1, 0)


def _native_train(algorithm, backend, seed, steps, huber, path):
    from factory_bot.native_navigation import train

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = tmp_weight_path(path)
    network, seconds = train(algorithm, steps, seed, backend, huber=huber)
    network.save(tmp, train_s=float(seconds))
    os.replace(tmp, path)
    return float(seconds)


def _python_train(algorithm, backend, seed, steps, huber, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = tmp_weight_path(path)
    meta_tmp = tmp.with_suffix(tmp.suffix + '.meta.json')
    meta_final = path.with_suffix(path.suffix + '.meta.json')
    cmd = [sys.executable, '-m', 'factory_bot.train_navigation',
           '--algorithm', algorithm, '--backend', 'sb3', '--output', str(tmp),
           '--steps', str(steps), '--seed', str(seed)]
    if algorithm == 'double_dqn':
        cmd += ['--huber', str(huber)]
    start = time.perf_counter()
    try:
        subprocess.check_call(cmd)
    except Exception:
        for leftover in (tmp, meta_tmp):
            if leftover.exists():
                leftover.unlink()
        raise
    seconds = time.perf_counter() - start
    meta = json.loads(meta_tmp.read_text()) if meta_tmp.exists() else {
        'version': 1, 'seed': int(seed), 'steps': int(steps), 'algorithm': algorithm}
    if algorithm == 'double_dqn':
        meta['huber'] = float(huber)
    meta['train_s'] = float(seconds)
    meta_tmp.write_text(json.dumps(meta) + '\n')
    os.replace(tmp, path)
    os.replace(meta_tmp, meta_final)
    return float(seconds)


def default_train_one(algorithm, backend, seed, steps, huber, path):
    if backend == 'python':
        return _python_train(algorithm, backend, seed, steps, huber, path)
    return _native_train(algorithm, backend, seed, steps, huber, path)


def _pool_train(args):
    return default_train_one(*args)


def planned_jobs(algorithm, backend, seeds, steps_list, huber, out_dir):
    jobs = []
    for seed in seeds:
        for steps in steps_list:
            path = Path(out_dir) / weight_name(algorithm, backend, seed, steps, huber)
            jobs.append((algorithm, backend, int(seed), int(steps), float(huber), path))
    return jobs


def cmd_train(args, train_fn=None):
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    huber = float(args.huber)
    if args.algorithm == 'ppo' and huber != 1.0:
        raise SystemExit('huber applies to double_dqn only')
    pending = [job for job in planned_jobs(args.algorithm, args.backend, args.seeds, args.steps,
                                           huber, out_dir) if not job[-1].exists()]
    if not pending:
        print('nothing to train')
        return 0
    worker = train_fn or default_train_one
    jobs = int(args.jobs)
    if train_fn is not None or jobs <= 1:
        for algorithm, backend, seed, steps, hub, path in pending:
            seconds = worker(algorithm, backend, seed, steps, hub, path)
            print(f'trained {Path(path).name} in {seconds:.1f} s')
        return 0
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        futures = {pool.submit(_pool_train, (a, b, s, st, h, str(p))): p
                   for a, b, s, st, h, p in pending}
        for future in as_completed(futures):
            path = futures[future]
            seconds = future.result()
            print(f'trained {Path(path).name} in {seconds:.1f} s')
    return 0


def _read_train_s(path, backend):
    path = Path(path)
    if backend == 'python':
        meta_path = path.with_suffix(path.suffix + '.meta.json')
        if meta_path.exists():
            return float(json.loads(meta_path.read_text()).get('train_s', 'nan'))
        return float('nan')
    with np.load(path, allow_pickle=False) as data:
        return float(data['train_s']) if 'train_s' in data else float('nan')


def _load_policy(path, algorithm, backend):
    if backend == 'python':
        from factory_bot.navigation_policies import act, load_model
        model = load_model(str(path), algorithm)
        return lambda obs: act(model, obs)
    from factory_bot.navigation_policies import load_native
    return load_native(str(path), backend).act


def _torch_available():
    try:
        import torch  # noqa: F401
        return True
    except ImportError:
        return False


def _load_csv(path):
    path = Path(path)
    if not path.exists():
        return []
    with path.open(newline='') as handle:
        return list(csv.DictReader(handle))


def _norm_seed(seed):
    if seed in ('a1', '', None):
        return seed if seed is not None else ''
    return int(seed)


def _norm_steps(steps):
    if steps in ('', None):
        return ''
    return int(steps)


def _row_key(row):
    return (row['algorithm'], row['backend'], row['huber'],
            _norm_seed(row['seed']), _norm_steps(row['steps']),
            row['arenas'], float(row['capture']))


def _weight_id(row_or_info, huber_s=None):
    seed = _norm_seed(row_or_info['seed'])
    steps = _norm_steps(row_or_info['steps'])
    if huber_s is None:
        return (row_or_info['algorithm'], row_or_info['backend'], row_or_info['huber'], seed, steps)
    return (row_or_info['algorithm'], row_or_info['backend'], huber_s, seed, steps)


def _huber_sort_value(huber):
    if huber in ('', None):
        return float('-inf')
    return float(huber)


def _sort_key(row):
    return (row['algorithm'], row['backend'], _huber_sort_value(row['huber']),
            _steps_sort_value(row['steps']), _seed_sort_value(row['seed']),
            row['arenas'], float(row['capture']))


def _write_csv_atomic(path, rows, fields=CSV_FIELDS):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f'.tmp-{path.name}')
    with tmp.open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    os.replace(tmp, path)


def _csv_has_required_fields(rows):
    return bool(rows) and REQUIRED_CSV_FIELDS.issubset(rows[0].keys())


def load_score_csvs(paths):
    """Load one or more score CSVs; reject old headers and duplicate keys."""
    combined = []
    seen = {}
    for path in paths:
        path = Path(path)
        rows = _load_csv(path)
        if rows and not _csv_has_required_fields(rows):
            raise SystemExit(f'{path}: missing zone/sha columns; re-run score')
        if path.exists() and not rows:
            # header-only or empty: still verify header if present
            with path.open(newline='') as handle:
                reader = csv.DictReader(handle)
                if reader.fieldnames and not REQUIRED_CSV_FIELDS.issubset(reader.fieldnames):
                    raise SystemExit(f'{path}: missing zone/sha columns; re-run score')
        for row in rows:
            key = _row_key(row)
            if key in seen:
                raise SystemExit(f'duplicate key {key}')
            seen[key] = path
            combined.append(row)
    return combined


def cmd_score(args, evaluate_fn=None):
    evaluate_fn = evaluate_fn or evaluate
    weights = Path(args.weights)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    previous = _load_csv(out)
    existing = {}
    if previous and _csv_has_required_fields(previous):
        existing = {_row_key(row): row for row in previous}
    have_torch = _torch_available()
    files = sorted(p for p in weights.iterdir() if is_weight_file(p))
    file_ids = set()
    for path in files:
        info = parse_weight_name(path.name)
        huber_s = '' if info['huber'] is None else huber_tag(info['huber'])
        file_ids.add(_weight_id(info, huber_s))
    dropped_ids = set()
    for row in previous:
        if 'algorithm' not in row:
            continue
        wid = _weight_id(row)
        if wid not in file_ids and wid not in dropped_ids:
            hub = float(row['huber']) if row.get('huber') not in ('', None) else 1.0
            try:
                name = weight_name(row['algorithm'], row['backend'], int(row['seed']),
                                   int(row['steps']), hub)
            except (TypeError, ValueError):
                name = f'{row["algorithm"]}_{row["backend"]}_s{row["seed"]}_{row["steps"]}'
            print(f'drop {name}: not in --weights')
            dropped_ids.add(wid)
    arena_sets = (('validation', arenas.VALIDATION_SEEDS), ('test', arenas.TEST_SEEDS))
    kept = {}
    failed = False
    for path in files:
        try:
            info = parse_weight_name(path.name)
            if info['backend'] == 'python' and not have_torch:
                print(f'skip {path.name}: torch not importable')
                continue
            sha = file_sha(path)
            train_s = _read_train_s(path, info['backend'])
            huber_s = '' if info['huber'] is None else huber_tag(info['huber'])
            needed = []
            for arenas_name, _ in arena_sets:
                for capture in (0.0, 0.5):
                    key = (info['algorithm'], info['backend'], huber_s, info['seed'], info['steps'],
                           arenas_name, capture)
                    old = existing.get(key)
                    if old is not None and old.get('sha') == sha:
                        kept[key] = old
                    else:
                        needed.append((arenas_name, capture, key))
            if needed:
                policy = _load_policy(path, info['algorithm'], info['backend'])
                seeds_by_name = dict(arena_sets)
                for arenas_name, capture, key in needed:
                    result = evaluate_fn(policy, seeds_by_name[arenas_name],
                                         capture=capture, near_goal=True)
                    row = build_score_row(info, arenas_name, capture, result, train_s, sha)
                    kept[key] = row
                    print(f'{path.name} {arenas_name} capture={capture} reached={result["reached"]}')
        except Exception as error:
            print(f'error {path.name}: {error}')
            failed = True
            continue
        _write_csv_atomic(out, sorted(kept.values(), key=_sort_key))
    if not files:
        _write_csv_atomic(out, [])
    return 1 if failed else 0


def _group_rows(rows):
    groups = {}
    for row in rows:
        key = (row['algorithm'], row['backend'], row['huber'], int(row['steps']),
               row['arenas'], float(row['capture']))
        groups.setdefault(key, []).append(row)
    return groups


def choose_seeds(rows):
    """Best VALIDATION seed at capture 0.5 for each (algorithm, backend, huber) at max steps."""
    chosen = {}
    all_groups = {(row['algorithm'], row['backend'], row['huber']) for row in rows}
    by_group = {}
    for row in rows:
        if row['arenas'] != 'validation' or float(row['capture']) != 0.5:
            continue
        key = (row['algorithm'], row['backend'], row['huber'])
        by_group.setdefault(key, []).append(row)
    for key in sorted(all_groups):
        label = f'{key[0]}/{key[1]}/{key[2] or "-"}'
        group = by_group.get(key)
        if not group:
            print(f'no validation capture=0.5 rows for {label}')
            continue
        max_steps = max(int(r['steps']) for r in group)
        candidates = [r for r in group if int(r['steps']) == max_steps]
        best = min(candidates, key=lambda r: (-int(r['reached']), int(r['collisions']), int(r['seed'])))
        chosen[label] = {
            'algorithm': best['algorithm'], 'backend': best['backend'], 'huber': best['huber'],
            'seed': int(best['seed']), 'steps': int(best['steps']),
            'validation_reached': int(best['reached']),
            'validation_collisions': int(best['collisions'])}
    return chosen


def _row_metrics(row):
    return {k: row[k] for k in
            ('episodes', 'reached', 'collisions', 'zone', 'timeouts', 'near_goal_timeouts',
             'mean_time_s')}


def _rows_by_file(rows, shipped=False):
    """Map (algorithm, backend, huber, seed, steps) -> {arenas/capture -> row}."""
    out = {}
    for row in rows:
        if shipped and str(row.get('seed')) != 'a1':
            continue
        if not shipped and str(row.get('seed')) == 'a1':
            continue
        key = (row['algorithm'], row['backend'], row['huber'], row['seed'], row['steps'])
        out.setdefault(key, {})[(row['arenas'], float(row['capture']))] = row
    return out


def source_weight_name(row, shipped=False):
    if shipped or str(row.get('seed')) == 'a1':
        return SHIPPED_NAME[(row['algorithm'], row['backend'])]
    hub = 1.0 if row['huber'] in ('', None) else float(row['huber'])
    return weight_name(row['algorithm'], row['backend'], int(row['seed']), int(row['steps']), hub)


def choose_v2(rows, shipped_rows):
    """Best VALIDATION capture-0.5 file per (algorithm, backend) among shipped + max-step retrains."""
    chosen = {}
    retrain = _rows_by_file(rows, shipped=False)
    shipped = _rows_by_file(shipped_rows, shipped=True)
    pairs = sorted({(r['algorithm'], r['backend']) for r in list(rows) + list(shipped_rows)})
    for algorithm, backend in pairs:
        candidates = []
        for key, by_ac in shipped.items():
            if key[0] != algorithm or key[1] != backend:
                continue
            val = by_ac.get(('validation', 0.5))
            if val is None:
                continue
            candidates.append(dict(row=val, by_ac=by_ac, shipped=True,
                                   source=source_weight_name(val, shipped=True)))
        pair_rows = [r for r in rows if r['algorithm'] == algorithm and r['backend'] == backend
                     and str(r.get('seed')) != 'a1']
        if pair_rows:
            max_steps = max(int(r['steps']) for r in pair_rows if r['steps'] not in ('', None))
            for key, by_ac in retrain.items():
                if key[0] != algorithm or key[1] != backend or int(key[4]) != max_steps:
                    continue
                val = by_ac.get(('validation', 0.5))
                if val is None:
                    continue
                candidates.append(dict(row=val, by_ac=by_ac, shipped=False,
                                       source=source_weight_name(val)))
        if not candidates:
            print(f'no v2 candidates for {algorithm}/{backend}')
            continue

        def rank(c):
            r = c['row']
            seed = r['seed']
            seed_key = int(seed) if str(seed) != 'a1' else 10 ** 9
            return (-int(r['reached']), int(r['collisions']), 0 if c['shipped'] else 1, seed_key)

        best = min(candidates, key=rank)
        row = best['row']
        by_ac = best['by_ac']
        label = f'{algorithm}/{backend}'
        chosen[label] = {
            'mode': V2_MODE[(algorithm, backend)],
            'algorithm': algorithm, 'backend': backend,
            'huber': row['huber'], 'seed': row['seed'], 'steps': row['steps'],
            'shipped': best['shipped'], 'source': best['source'], 'sha': row['sha'],
            'validation': {str(c): _row_metrics(by_ac[('validation', c)])
                           for c in (0.0, 0.5) if ('validation', c) in by_ac},
            'test': {str(c): _row_metrics(by_ac[('test', c)])
                     for c in (0.0, 0.5) if ('test', c) in by_ac},
        }
    return chosen


def write_old_vs_new(rows, shipped_rows, chosen_seeds, v2, out_dir):
    """Compare A1 shipped scores (once per pair) with per-huber retrain stats and v2 install."""
    summary_groups = _group_rows(rows)
    shipped_map = _rows_by_file(shipped_rows, shipped=True)
    fields = ['algorithm', 'backend', 'huber', 'arenas', 'capture', 'row_kind',
              'shipped_reached', 'shipped_collisions', 'shipped_timeouts',
              'retrain_n', 'retrain_reached_mean', 'retrain_reached_lo', 'retrain_reached_hi',
              'retrain_collisions_mean', 'best_retrain_seed', 'best_retrain_reached',
              'best_retrain_collisions', 'v2_source', 'v2_shipped', 'v2_reached', 'v2_collisions']
    csv_rows, md = [], ['# Shipped vs retrained', '']
    pairs = sorted({(r['algorithm'], r['backend']) for r in list(rows) + list(shipped_rows)})
    for algorithm, backend in pairs:
        md.append(f'## {algorithm} / {backend}')
        shipped_keys = [k for k in shipped_map if k[0] == algorithm and k[1] == backend]
        shipped_by = shipped_map[shipped_keys[0]] if shipped_keys else {}
        # Shipped A1 once per pair (trained at today's default Huber 1).
        ship_bits = []
        for arenas_name in ('validation', 'test'):
            for capture in (0.0, 0.5):
                ship = shipped_by.get((arenas_name, capture))
                if ship is None:
                    continue
                ship_bits.append(
                    f"{arenas_name} capture={capture}: reached {ship['reached']}, "
                    f"collisions {ship['collisions']}")
                csv_rows.append(dict(
                    algorithm=algorithm, backend=backend, huber='', arenas=arenas_name,
                    capture=capture, row_kind='shipped_a1',
                    shipped_reached=ship['reached'], shipped_collisions=ship['collisions'],
                    shipped_timeouts=ship['timeouts'],
                    retrain_n='', retrain_reached_mean='', retrain_reached_lo='',
                    retrain_reached_hi='', retrain_collisions_mean='',
                    best_retrain_seed='', best_retrain_reached='', best_retrain_collisions='',
                    v2_source='', v2_shipped='', v2_reached='', v2_collisions=''))
        if ship_bits:
            md.append('shipped A1 file (trained with huber 1): ' + '; '.join(ship_bits))
        v2_entry = v2.get(f'{algorithm}/{backend}')
        if v2_entry:
            val = v2_entry.get('validation', {}).get('0.5', {})
            test = v2_entry.get('test', {}).get('0.5', {})
            md.append(
                f"v2 installs: {v2_entry['source']} (validation capture 0.5: reached "
                f"{val.get('reached', '?')}, collisions {val.get('collisions', '?')}; "
                f"test capture 0.5: reached {test.get('reached', '?')}, "
                f"collisions {test.get('collisions', '?')})")
            csv_rows.append(dict(
                algorithm=algorithm, backend=backend, huber=v2_entry.get('huber', ''),
                arenas='validation', capture=0.5, row_kind='v2_winner',
                shipped_reached='', shipped_collisions='', shipped_timeouts='',
                retrain_n='', retrain_reached_mean='', retrain_reached_lo='',
                retrain_reached_hi='', retrain_collisions_mean='',
                best_retrain_seed='', best_retrain_reached='', best_retrain_collisions='',
                v2_source=v2_entry['source'], v2_shipped=v2_entry.get('shipped', ''),
                v2_reached=val.get('reached', ''), v2_collisions=val.get('collisions', '')))
        hubers = sorted({r['huber'] for r in rows
                         if r['algorithm'] == algorithm and r['backend'] == backend},
                        key=_huber_sort_value)
        if not hubers:
            hubers = ['']
        for huber in hubers:
            label = f'{algorithm}/{backend}/{huber or "-"}'
            pick = chosen_seeds.get(label)
            pair_steps = [int(r['steps']) for r in rows
                          if r['algorithm'] == algorithm and r['backend'] == backend
                          and r['huber'] == huber and r['steps'] not in ('', None)]
            max_steps = max(pair_steps) if pair_steps else None
            md.append(f'### huber={huber or "-"}')
            for arenas_name in ('validation', 'test'):
                for capture in (0.0, 0.5):
                    group = summary_groups.get(
                        (algorithm, backend, huber, max_steps, arenas_name, capture), []) \
                        if max_steps is not None else []
                    n, mean, sd, (lo, hi) = mean_sd_ci(int(r['reached']) for r in group) if group else \
                        (0, None, None, (None, None))
                    _, c_mean, _, _ = mean_sd_ci(int(r['collisions']) for r in group) if group else \
                        (0, None, None, (None, None))
                    chosen_row = None
                    if pick is not None:
                        for r in rows:
                            if (r['algorithm'] == algorithm and r['backend'] == backend
                                    and r['huber'] == huber and int(r['seed']) == int(pick['seed'])
                                    and int(r['steps']) == int(pick['steps'])
                                    and r['arenas'] == arenas_name
                                    and float(r['capture']) == capture):
                                chosen_row = r
                                break
                    csv_rows.append(dict(
                        algorithm=algorithm, backend=backend, huber=huber,
                        arenas=arenas_name, capture=capture, row_kind='retrain_huber',
                        shipped_reached='', shipped_collisions='', shipped_timeouts='',
                        retrain_n=n, retrain_reached_mean='' if mean is None else mean,
                        retrain_reached_lo='' if lo is None else lo,
                        retrain_reached_hi='' if hi is None else hi,
                        retrain_collisions_mean='' if c_mean is None else c_mean,
                        best_retrain_seed='' if pick is None else pick['seed'],
                        best_retrain_reached='' if chosen_row is None else chosen_row['reached'],
                        best_retrain_collisions='' if chosen_row is None else chosen_row['collisions'],
                        v2_source='', v2_shipped='', v2_reached='', v2_collisions=''))
                    if mean is None:
                        ret_s = 'n/a'
                    elif lo is None:
                        ret_s = f'mean {mean:.1f} (n={n})'
                    else:
                        ret_s = f'mean {mean:.1f} [{lo:.1f}, {hi:.1f}] (n={n})'
                    ch_s = 'n/a' if chosen_row is None else (
                        f"seed {pick['seed']} reached {chosen_row['reached']}, "
                        f"collisions {chosen_row['collisions']}")
                    md.append(f'- {arenas_name} capture={capture}: retrain {ret_s}; '
                              f'best retrained seed (this huber) {ch_s}')
            md.append('')
    with (out_dir / 'old_vs_new.csv').open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(csv_rows)
    (out_dir / 'old_vs_new.md').write_text('\n'.join(md).rstrip() + '\n')


def _budget_curve(rows, out_path):
    """validation reached at capture 0 vs steps; one line per (algorithm, huber, backend)."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    series = {}
    for row in rows:
        if row['arenas'] != 'validation' or float(row['capture']) != 0.0:
            continue
        key = (row['algorithm'], row['huber'], row['backend'])
        series.setdefault(key, {}).setdefault(int(row['seed']), {})[int(row['steps'])] = int(row['reached'])
    drew = False
    for key, by_seed in sorted(series.items()):
        all_steps = sorted({step for seed_steps in by_seed.values() for step in seed_steps})
        if len(all_steps) < 2:
            continue
        complete = [seed for seed, seed_steps in by_seed.items() if all(s in seed_steps for s in all_steps)]
        if not complete:
            continue
        means = [statistics.fmean(by_seed[seed][step] for seed in complete) for step in all_steps]
        label = f'{key[0]} h={key[1] or "-"} {key[2]}'
        plt.plot(all_steps, means, marker='o', label=label)
        drew = True
    if not drew:
        return False
    plt.xlabel('training steps')
    plt.ylabel('validation reached (capture 0)')
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path)
    plt.close()
    return True


def cmd_summary(args):
    paths = args.csv if isinstance(args.csv, list) else [args.csv]
    rows = load_score_csvs(paths)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    summary_fields = ['algorithm', 'backend', 'huber', 'steps', 'arenas', 'capture', 'n',
                      'reached_mean', 'reached_sd', 'reached_lo', 'reached_hi',
                      'collisions_mean', 'collisions_sd', 'collisions_lo', 'collisions_hi',
                      'timeouts_mean', 'timeouts_sd', 'timeouts_lo', 'timeouts_hi']
    summary_rows = []
    md_lines = ['# Navigation seed summary', '']
    for key, group in sorted(_group_rows(rows).items()):
        algorithm, backend, huber, steps, arenas_name, capture = key
        metrics = {}
        for name in ('reached', 'collisions', 'timeouts'):
            n, mean, sd, (lo, hi) = mean_sd_ci(int(r[name]) for r in group)
            metrics[name] = (n, mean, sd, lo, hi)
        n = metrics['reached'][0]
        row = dict(algorithm=algorithm, backend=backend, huber=huber, steps=steps,
                   arenas=arenas_name, capture=capture, n=n)
        for name in ('reached', 'collisions', 'timeouts'):
            _, mean, sd, lo, hi = metrics[name]
            row[f'{name}_mean'] = mean
            row[f'{name}_sd'] = '' if sd is None else sd
            row[f'{name}_lo'] = '' if lo is None else lo
            row[f'{name}_hi'] = '' if hi is None else hi
        summary_rows.append(row)
        md_lines.append(f'## {algorithm} / {backend} / huber={huber or "-"} / steps={steps} / '
                        f'{arenas_name} / capture={capture} (n={n})')
        for name in ('reached', 'collisions', 'timeouts'):
            _, mean, sd, lo, hi = metrics[name]
            if sd is None:
                md_lines.append(f'- {name}: mean {mean:.3f}')
            else:
                md_lines.append(f'- {name}: mean {mean:.3f}, sd {sd:.3f}, 95% CI [{lo:.3f}, {hi:.3f}]')
        md_lines.append('')
    with (out_dir / 'summary.csv').open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=summary_fields)
        writer.writeheader()
        writer.writerows(summary_rows)
    (out_dir / 'summary.md').write_text('\n'.join(md_lines).rstrip() + '\n')
    chosen = choose_seeds(rows)
    (out_dir / 'chosen.json').write_text(json.dumps(chosen, indent=2) + '\n')
    curve = out_dir / 'budget_curve.png'
    if _budget_curve(rows, curve):
        pass
    elif curve.exists():
        curve.unlink()
    shipped_paths = getattr(args, 'shipped', None) or []
    if shipped_paths:
        shipped_rows = load_score_csvs(shipped_paths)
        v2 = choose_v2(rows, shipped_rows)
        (out_dir / 'v2.json').write_text(json.dumps(v2, indent=2) + '\n')
        write_old_vs_new(rows, shipped_rows, chosen, v2, out_dir)
    return 0


def _shipped_meta(path, backend):
    """Optional steps/huber/train_s recorded inside an Assignment-1 weight file."""
    path = Path(path)
    huber, steps, train_s = '', '', ''
    if backend == 'python':
        meta_path = path.with_suffix(path.suffix + '.meta.json')
        if meta_path.exists():
            meta = json.loads(meta_path.read_text())
            if 'huber' in meta:
                huber = huber_tag(meta['huber'])
            if 'steps' in meta:
                steps = int(meta['steps'])
            if 'train_s' in meta:
                train_s = float(meta['train_s'])
        return huber, steps, train_s
    with np.load(path, allow_pickle=False) as data:
        if 'huber' in data:
            huber = huber_tag(data['huber'].item() if getattr(data['huber'], 'shape', ()) == ()
                              else data['huber'])
        if 'steps' in data:
            steps = int(data['steps'].item() if getattr(data['steps'], 'shape', ()) == ()
                        else data['steps'])
        if 'train_s' in data:
            train_s = float(data['train_s'].item() if getattr(data['train_s'], 'shape', ()) == ()
                            else data['train_s'])
    return huber, steps, train_s


def cmd_shipped(args, evaluate_fn=None):
    evaluate_fn = evaluate_fn or evaluate
    config = Path(args.config)
    out = Path(args.out)
    previous = _load_csv(out)
    existing = {}
    if previous and _csv_has_required_fields(previous):
        existing = {_row_key(row): row for row in previous}
    have_torch = _torch_available()
    arena_sets = (('validation', arenas.VALIDATION_SEEDS), ('test', arenas.TEST_SEEDS))
    kept = {}
    failed = False
    present = set()
    for name, (algorithm, backend) in sorted(SHIPPED_FILES.items()):
        path = config / name
        present.add((algorithm, backend))
        if not path.is_file():
            print(f'skip {name}: not found in {config}')
            continue
        if backend == 'python' and not have_torch:
            print(f'skip {name}: torch not importable')
            continue
        try:
            sha = file_sha(path)
            huber, steps, train_s = _shipped_meta(path, backend)
            info = dict(algorithm=algorithm, backend=backend, huber=huber or None,
                        seed='a1', steps=steps)
            needed = []
            for arenas_name, _ in arena_sets:
                for capture in (0.0, 0.5):
                    key = (algorithm, backend, huber, 'a1', steps, arenas_name, capture)
                    old = existing.get(key)
                    if old is not None and old.get('sha') == sha:
                        kept[key] = old
                    else:
                        needed.append((arenas_name, capture, key))
            if needed:
                policy = _load_policy(path, algorithm, backend)
                seeds_by_name = dict(arena_sets)
                for arenas_name, capture, key in needed:
                    result = evaluate_fn(policy, seeds_by_name[arenas_name],
                                         capture=capture, near_goal=True)
                    row = build_score_row(info, arenas_name, capture, result, train_s, sha)
                    kept[key] = row
                    print(f'{name} {arenas_name} capture={capture} reached={result["reached"]}')
        except Exception as error:
            print(f'error {name}: {error}')
            failed = True
            continue
        _write_csv_atomic(out, sorted(kept.values(), key=_sort_key))
    for row in previous:
        pair = (row.get('algorithm'), row.get('backend'))
        if pair in SHIPPED_FILES.values() and pair not in present:
            pass
        wid = (row.get('algorithm'), row.get('backend'))
        if wid in present:
            continue
        if row.get('seed') == 'a1' and wid not in {k[:2] for k in kept}:
            print(f'drop {SHIPPED_NAME.get(wid, wid)}: not in --config')
    return 1 if failed else 0


def cmd_install(args):
    v2 = json.loads(Path(args.v2).read_text())
    weights = Path(args.weights)
    config = Path(args.config)
    config.mkdir(parents=True, exist_ok=True)
    mapping = {}
    for label, entry in sorted(v2.items()):
        algorithm, backend = entry['algorithm'], entry['backend']
        mode = entry['mode']
        source_name = entry['source']
        source = weights / source_name if not entry.get('shipped') else config / source_name
        # Shipped winners already live under config/; retrained under --weights.
        if entry.get('shipped'):
            source = config / source_name
            if not source.is_file():
                raise SystemExit(f'shipped weight missing: {source}')
            if file_sha(source) != entry['sha']:
                raise SystemExit(f'sha mismatch for shipped {source_name}: '
                                 f'{file_sha(source)} != {entry["sha"]}')
            stale = config / f'{mode}{V2_EXT[backend]}'
            if stale.is_file():
                stale.unlink()
                print(f'{mode}: removed stale {stale.name}')
            mapping[mode] = {'weight': source_name, 'capture': DEFAULT_V2_CAPTURE,
                             'algorithm': algorithm, 'backend': backend, 'shipped': True}
            print(f'{mode}: using shipped {source_name}')
            continue
        source = weights / source_name
        if not source.is_file():
            if backend == 'rust':
                twin = source_name.replace('_rust_', '_c_')
                if (weights / twin).is_file():
                    raise SystemExit(
                        f'Rust winner {source_name} is missing; C twin {twin} exists — '
                        f'wait for the orchestrator to train the Rust file')
            raise SystemExit(f'winner weight missing: {source}')
        digest = file_sha(source)
        if digest != entry['sha']:
            raise SystemExit(f'sha mismatch for {source_name}: {digest} != {entry["sha"]}')
        dest_name = f'{mode}{V2_EXT[backend]}'
        dest = config / dest_name
        shutil.copy2(source, dest)
        mapping[mode] = {'weight': dest_name, 'capture': DEFAULT_V2_CAPTURE,
                         'algorithm': algorithm, 'backend': backend, 'shipped': False,
                         'source': source_name, 'sha': digest}
        print(f'{mode}: installed {dest_name} from {source_name}')
    # Ensure every v2 mode has an entry (default to shipped if absent from v2.json).
    for pair, mode in V2_MODE.items():
        if mode in mapping:
            continue
        shipped = SHIPPED_NAME[pair]
        if not (config / shipped).is_file():
            raise SystemExit(f'no v2 entry for {mode} and shipped {shipped} is missing')
        stale = config / f'{mode}{V2_EXT[pair[1]]}'
        if stale.is_file():
            stale.unlink()
            print(f'{mode}: removed stale {stale.name}')
        mapping[mode] = {'weight': shipped, 'capture': DEFAULT_V2_CAPTURE,
                         'algorithm': pair[0], 'backend': pair[1], 'shipped': True}
        print(f'{mode}: defaulting to shipped {shipped}')
    text = ['# Mapless v2 modes: weight file under share/factory_bot/config and capture radius.',
            '# Written by factory_bot.navigation_seeds install; do not hard-code seeds here.', '']
    for mode in sorted(mapping):
        spec = mapping[mode]
        text.append(f'{mode}:')
        text.append(f"  weight: {spec['weight']}")
        text.append(f"  capture: {spec['capture']}")
        text.append(f"  algorithm: {spec['algorithm']}")
        text.append(f"  backend: {spec['backend']}")
        text.append('')
    (config / 'navigation_v2.yaml').write_text('\n'.join(text))
    return 0


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest='command', required=True)

    train_p = sub.add_parser('train', help='train missing (seed, steps) weight files')
    train_p.add_argument('--algorithm', choices=('double_dqn', 'ppo'), required=True)
    train_p.add_argument('--backend', choices=('c', 'rust', 'python'), required=True)
    train_p.add_argument('--huber', type=float, default=1.0)
    train_p.add_argument('--seeds', type=int, nargs='+', required=True)
    train_p.add_argument('--steps', type=int, nargs='+', required=True)
    train_p.add_argument('--out', type=Path, required=True)
    train_p.add_argument('--jobs', type=int, default=1)

    score_p = sub.add_parser('score', help='evaluate weight files on validation and test')
    score_p.add_argument('--weights', type=Path, required=True)
    score_p.add_argument('--out', type=Path, required=True)

    summary_p = sub.add_parser('summary', help='aggregate seeds.csv into summary artifacts')
    summary_p.add_argument('--csv', type=Path, nargs='+', required=True)
    summary_p.add_argument('--shipped', type=Path, nargs='+', default=None)
    summary_p.add_argument('--out', type=Path, required=True)

    shipped_p = sub.add_parser('shipped', help='score Assignment-1 weight files')
    shipped_p.add_argument('--config', type=Path, required=True)
    shipped_p.add_argument('--out', type=Path, required=True)

    install_p = sub.add_parser('install', help='install v2 winners into package config/')
    install_p.add_argument('--v2', type=Path, required=True)
    install_p.add_argument('--weights', type=Path, required=True)
    install_p.add_argument('--config', type=Path, required=True)
    return parser


def main(argv=None, train_fn=None, evaluate_fn=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == 'train':
        return cmd_train(args, train_fn=train_fn)
    if args.command == 'score':
        return cmd_score(args, evaluate_fn=evaluate_fn)
    if args.command == 'summary':
        return cmd_summary(args)
    if args.command == 'shipped':
        return cmd_shipped(args, evaluate_fn=evaluate_fn)
    if args.command == 'install':
        return cmd_install(args)
    parser.error(f'unknown command {args.command}')


if __name__ == '__main__':
    raise SystemExit(main())
