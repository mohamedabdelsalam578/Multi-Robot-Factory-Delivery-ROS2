"""ROS-free checks for factory_bot.navigation_seeds (no real training)."""
import csv
import math
from pathlib import Path

import pytest

from factory_bot import navigation_seeds as seeds


def _full_row(**overrides):
    row = dict(
        algorithm='ppo', backend='c', huber='', seed=31, steps=1000,
        arenas='test', capture=0.0, episodes=200, reached=100, collisions=10,
        zone=0, timeouts=90, near_goal_timeouts=0, mean_time_s=1.0, train_s=0.1,
        sha='0' * 16)
    row.update(overrides)
    return row


def test_mean_sd_ci_matches_hand_calculation():
    # values 100, 110, 120 -> mean 110, sample sd 10, half-width 4.303 * 10 / sqrt(3)
    n, mean, sd, (lo, hi) = seeds.mean_sd_ci([100, 110, 120])
    half = 4.303 * 10 / (3 ** 0.5)
    assert n == 3
    assert mean == pytest.approx(110.0)
    assert sd == pytest.approx(10.0)
    assert lo == pytest.approx(110.0 - half)
    assert hi == pytest.approx(110.0 + half)


def test_five_seed_ci_and_wrong_t_mutation(monkeypatch):
    values = [100, 110, 120, 130, 140]
    n, mean, sd, (lo, hi) = seeds.mean_sd_ci(values)
    half = 2.776 * 15.811388300841896 / math.sqrt(5)
    assert n == 5
    assert mean == pytest.approx(120.0)
    assert sd == pytest.approx(15.811, abs=1e-3)
    assert half == pytest.approx(19.63, abs=1e-2)
    assert lo == pytest.approx(120.0 - half)
    assert hi == pytest.approx(120.0 + half)

    monkeypatch.setitem(seeds.T95, 5, 4.303)  # wrong t (n=3 value)
    _, _, _, (bad_lo, bad_hi) = seeds.mean_sd_ci(values)
    assert bad_hi != pytest.approx(120.0 + half, abs=1e-2)


def test_mean_sd_ci_rejects_n_above_ten():
    with pytest.raises(ValueError, match='t table covers 2..10 seeds'):
        seeds.mean_sd_ci(list(range(11)))


def test_weight_name_round_trip():
    dqn = seeds.weight_name('double_dqn', 'c', 31, 20_000, huber=10)
    assert dqn == 'double_dqn_h10_c_s31_20000.npz'
    assert seeds.parse_weight_name(dqn) == dict(
        algorithm='double_dqn', backend='c', huber=10.0, seed=31, steps=20_000)

    ppo = seeds.weight_name('ppo', 'rust', 32, 40_000)
    assert ppo == 'ppo_rust_s32_40000.npz'
    assert seeds.parse_weight_name(ppo) == dict(
        algorithm='ppo', backend='rust', huber=None, seed=32, steps=40_000)

    py = seeds.weight_name('double_dqn', 'python', 33, 10_000, huber=1.5)
    assert py == 'double_dqn_h1.5_python_s33_10000.zip'
    assert seeds.parse_weight_name(py)['backend'] == 'python'


def test_build_score_row_folds_zone_into_collisions():
    info = dict(algorithm='double_dqn', backend='c', huber=10.0, seed=31, steps=1000)
    result = dict(episodes=200, reached=150, collisions=20, zone=5, timeouts=25,
                  near_goal_timeouts=2, mean_time_s=12.0)
    row = seeds.build_score_row(info, 'validation', 0.5, result, train_s=1.5, sha='abcd')
    assert row['episodes'] == 200
    assert row['zone'] == 5
    assert row['collisions'] == 25
    assert row['reached'] + row['collisions'] + row['timeouts'] == row['episodes']


def test_choose_seeds_uses_validation_only():
    rows = [
        _full_row(algorithm='double_dqn', huber='10', seed=31, steps=1000,
                  arenas='validation', capture=0.5, reached=80, collisions=10),
        _full_row(algorithm='double_dqn', huber='10', seed=32, steps=1000,
                  arenas='validation', capture=0.5, reached=70, collisions=5),
        _full_row(algorithm='double_dqn', huber='10', seed=31, steps=1000,
                  arenas='test', capture=0.5, reached=50, collisions=20),
        _full_row(algorithm='double_dqn', huber='10', seed=32, steps=1000,
                  arenas='test', capture=0.5, reached=90, collisions=1),
    ]
    chosen = seeds.choose_seeds(rows)
    assert chosen['double_dqn/c/10']['seed'] == 31

    tied = [
        _full_row(seed=34, steps=500, arenas='validation', capture=0.5, reached=60, collisions=8),
        _full_row(seed=33, steps=500, arenas='validation', capture=0.5, reached=60, collisions=8),
        _full_row(seed=35, steps=500, arenas='validation', capture=0.5, reached=60, collisions=9),
    ]
    assert seeds.choose_seeds(tied)['ppo/c/-']['seed'] == 33


def test_choose_seeds_ignores_capture0_and_smaller_steps():
    rows = [
        # Winner at max steps, capture 0.5
        _full_row(seed=31, steps=40000, arenas='validation', capture=0.5, reached=50, collisions=10),
        # Distractor: capture 0 with higher reached at same steps
        _full_row(seed=32, steps=40000, arenas='validation', capture=0.0, reached=99, collisions=1),
        # Distractor: smaller steps with higher capture-0.5 reached
        _full_row(seed=33, steps=20000, arenas='validation', capture=0.5, reached=90, collisions=1),
        # Same max steps, worse than 31
        _full_row(seed=34, steps=40000, arenas='validation', capture=0.5, reached=40, collisions=1),
    ]
    assert seeds.choose_seeds(rows)['ppo/c/-']['seed'] == 31


def test_choose_seeds_reports_missing_validation_capture(capsys):
    rows = [_full_row(arenas='test', capture=0.5, reached=10)]
    assert seeds.choose_seeds(rows) == {}
    assert 'no validation capture=0.5 rows for ppo/c/-' in capsys.readouterr().out


def test_summary_stats_on_handmade_csv(tmp_path):
    csv_path = tmp_path / 'seeds.csv'
    with csv_path.open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=seeds.CSV_FIELDS)
        writer.writeheader()
        for seed, reached in ((31, 100), (32, 110), (33, 120)):
            writer.writerow(_full_row(seed=seed, reached=reached, collisions=10, timeouts=90))
    out = tmp_path / 'out'
    assert seeds.main(['summary', '--csv', str(csv_path), '--out', str(out)]) == 0
    with (out / 'summary.csv').open() as handle:
        row = next(csv.DictReader(handle))
    half = 4.303 * 10 / (3 ** 0.5)
    assert float(row['reached_mean']) == pytest.approx(110.0)
    assert float(row['reached_sd']) == pytest.approx(10.0)
    assert float(row['reached_lo']) == pytest.approx(110.0 - half)
    assert float(row['reached_hi']) == pytest.approx(110.0 + half)


def test_summary_combines_two_csvs_and_rejects_duplicates(tmp_path):
    a = tmp_path / 'a.csv'
    b = tmp_path / 'b.csv'
    for path, seed in ((a, 31), (b, 32)):
        with path.open('w', newline='') as handle:
            writer = csv.DictWriter(handle, fieldnames=seeds.CSV_FIELDS)
            writer.writeheader()
            writer.writerow(_full_row(seed=seed, reached=100 + seed))
    out = tmp_path / 'out'
    assert seeds.main(['summary', '--csv', str(a), str(b), '--out', str(out)]) == 0
    with (out / 'summary.csv').open() as handle:
        row = next(csv.DictReader(handle))
    assert int(row['n']) == 2

    with pytest.raises(SystemExit, match='duplicate key'):
        seeds.load_score_csvs([a, a])


def test_summary_rejects_old_headers(tmp_path):
    path = tmp_path / 'old.csv'
    path.write_text('algorithm,backend,huber,seed,steps,arenas,capture,reached,collisions,'
                    'timeouts,near_goal_timeouts,mean_time_s,train_s\n'
                    'ppo,c,,31,1000,test,0.0,1,2,3,0,1.0,0.1\n')
    with pytest.raises(SystemExit, match='missing zone/sha columns'):
        seeds.load_score_csvs([path])


def test_train_skips_existing_outputs(tmp_path):
    out = tmp_path / 'weights'
    out.mkdir()
    existing = out / seeds.weight_name('ppo', 'c', 31, 20_000)
    existing.write_bytes(b'x')
    calls = []

    def stub(algorithm, backend, seed, steps, huber, path):
        calls.append(Path(path).name)
        Path(path).write_bytes(b'y')
        return 0.01

    rc = seeds.main(
        ['train', '--algorithm', 'ppo', '--backend', 'c', '--seeds', '31', '32',
         '--steps', '20000', '--out', str(out), '--jobs', '1'],
        train_fn=stub)
    assert rc == 0
    assert calls == ['ppo_c_s32_20000.npz']
    assert existing.read_bytes() == b'x'

    rc = seeds.main(
        ['train', '--algorithm', 'ppo', '--backend', 'c', '--seeds', '31', '32',
         '--steps', '20000', '--out', str(out), '--jobs', '1'],
        train_fn=stub)
    assert rc == 0
    assert calls == ['ppo_c_s32_20000.npz']


def test_tmp_weight_ignored_by_train_and_score(tmp_path, monkeypatch):
    weights = tmp_path / 'weights'
    weights.mkdir()
    tmp = weights / '.tmp-ppo_c_s31_20000.npz'
    tmp.write_bytes(b'temp')
    calls = []

    def stub(algorithm, backend, seed, steps, huber, path):
        calls.append(Path(path).name)
        Path(path).write_bytes(b'final')
        return 0.01

    seeds.main(
        ['train', '--algorithm', 'ppo', '--backend', 'c', '--seeds', '31',
         '--steps', '20000', '--out', str(weights), '--jobs', '1'],
        train_fn=stub)
    assert calls == ['ppo_c_s31_20000.npz']
    assert tmp.exists()

    evals = []

    def fake_evaluate(policy, seed_list, capture=0., near_goal=False):
        evals.append(capture)
        return dict(episodes=200, reached=1, collisions=0, zone=0, timeouts=199,
                    near_goal_timeouts=0, mean_time_s=1.0)

    # Only the real weight file is scored; .tmp- is ignored.
    monkeypatch.setattr(seeds, '_read_train_s', lambda path, backend: 0.1)
    monkeypatch.setattr(seeds, '_load_policy', lambda path, algorithm, backend: (lambda obs: obs))
    out = tmp_path / 'seeds.csv'
    seeds.main(['score', '--weights', str(weights), '--out', str(out)], evaluate_fn=fake_evaluate)
    assert len(evals) == 4
    rows = list(csv.DictReader(out.open()))
    assert len(rows) == 4
    assert {int(r['seed']) for r in rows} == {31}
    assert seeds.is_weight_file(weights / 'ppo_c_s31_20000.npz')
    assert not seeds.is_weight_file(tmp)


def test_score_sha_reuse_change_and_drop(tmp_path, monkeypatch):
    weights = tmp_path / 'weights'
    weights.mkdir()
    path = weights / seeds.weight_name('ppo', 'c', 31, 20_000)
    path.write_bytes(b'v1')
    out = tmp_path / 'seeds.csv'
    evals = []

    def fake_evaluate(policy, seed_list, capture=0., near_goal=False):
        evals.append(float(capture))
        return dict(episodes=200, reached=10, collisions=5, zone=2, timeouts=183,
                    near_goal_timeouts=1, mean_time_s=2.0)

    monkeypatch.setattr(seeds, '_read_train_s', lambda p, backend: 0.5)
    monkeypatch.setattr(seeds, '_load_policy', lambda p, algorithm, backend: (lambda obs: None))

    assert seeds.main(['score', '--weights', str(weights), '--out', str(out)],
                      evaluate_fn=fake_evaluate) == 0
    assert len(evals) == 4
    first_sha = seeds.file_sha(path)
    rows = list(csv.DictReader(out.open()))
    assert len(rows) == 4 and all(r['sha'] == first_sha for r in rows)
    assert all(int(r['reached']) + int(r['collisions']) + int(r['timeouts']) == int(r['episodes'])
               for r in rows)
    assert all(int(r['collisions']) == 7 and int(r['zone']) == 2 for r in rows)

    evals.clear()
    assert seeds.main(['score', '--weights', str(weights), '--out', str(out)],
                      evaluate_fn=fake_evaluate) == 0
    assert evals == []

    path.write_bytes(b'v2-changed')
    assert seeds.main(['score', '--weights', str(weights), '--out', str(out)],
                      evaluate_fn=fake_evaluate) == 0
    assert len(evals) == 4
    assert all(r['sha'] == seeds.file_sha(path) for r in csv.DictReader(out.open()))

    path.unlink()
    other = weights / seeds.weight_name('ppo', 'c', 32, 20_000)
    other.write_bytes(b'other')
    evals.clear()
    assert seeds.main(['score', '--weights', str(weights), '--out', str(out)],
                      evaluate_fn=fake_evaluate) == 0
    rows = list(csv.DictReader(out.open()))
    assert {int(r['seed']) for r in rows} == {32}
    assert all(int(r['seed']) != 31 for r in rows)


def _val_row(algorithm, backend, huber, seed, steps, reached, collisions, shipped=False, capture=0.5,
             arenas='validation', sha='abcd'):
    return _full_row(algorithm=algorithm, backend=backend, huber=huber, seed='a1' if shipped else seed,
                     steps='' if shipped else steps, arenas=arenas, capture=capture,
                     reached=reached, collisions=collisions, timeouts=200 - reached - collisions,
                     sha=sha)


def test_choose_v2_shipped_wins_tie_and_ignores_test():
    # Equal validation capture 0.5: shipped wins. Test rows would prefer the retrain.
    shipped = [
        _val_row('ppo', 'c', '', 0, 0, 100, 10, shipped=True, capture=0.5),
        _val_row('ppo', 'c', '', 0, 0, 100, 10, shipped=True, capture=0.0),
        _val_row('ppo', 'c', '', 0, 0, 50, 10, shipped=True, capture=0.5, arenas='test'),
    ]
    rows = [
        _val_row('ppo', 'c', '', 31, 3000000, 100, 10, capture=0.5),
        _val_row('ppo', 'c', '', 31, 3000000, 100, 10, capture=0.0),
        _val_row('ppo', 'c', '', 31, 3000000, 199, 1, capture=0.5, arenas='test'),
    ]
    pick = seeds.choose_v2(rows, shipped)['ppo/c']
    assert pick['shipped'] is True and pick['source'] == 'ppo_c.npz'

    # Retrain beats shipped only on validation capture 0.5.
    rows[0] = _val_row('ppo', 'c', '', 31, 3000000, 120, 10, capture=0.5)
    pick = seeds.choose_v2(rows, shipped)['ppo/c']
    assert pick['shipped'] is False and pick['seed'] in (31, '31')


def test_choose_v2_ignores_smaller_steps_and_capture0():
    shipped = [_val_row('double_dqn', 'c', '', 0, 0, 90, 5, shipped=True, capture=0.5)]
    rows = [
        _val_row('double_dqn', 'c', '1', 31, 3000000, 80, 5, capture=0.5),
        _val_row('double_dqn', 'c', '1', 32, 1000000, 200, 1, capture=0.5),  # smaller steps
        _val_row('double_dqn', 'c', '1', 33, 3000000, 200, 1, capture=0.0),  # capture 0
        _val_row('double_dqn', 'c', '10', 34, 3000000, 85, 5, capture=0.5),
    ]
    # shipped 90 beats retrain max-step best of 85
    pick = seeds.choose_v2(rows, shipped)['double_dqn/c']
    assert pick['shipped'] is True


def test_install_copies_by_sha_and_refuses_mismatch_and_missing_rust(tmp_path):
    weights = tmp_path / 'weights'
    weights.mkdir()
    config = tmp_path / 'config'
    config.mkdir()
    src = weights / 'ppo_c_s31_3000000.npz'
    src.write_bytes(b'winner-bytes')
    sha = seeds.file_sha(src)
    # shipped file present for python defaults
    for name in ('double_dqn.zip', 'ppo.zip', 'double_dqn_c.npz', 'ppo_c.npz',
                 'double_dqn_rust.npz', 'ppo_rust.npz'):
        (config / name).write_bytes(b'shipped-' + name.encode())
    v2 = {
        'ppo/c': dict(mode='ppo_c_v2', algorithm='ppo', backend='c', huber='', seed=31,
                      steps=3000000, shipped=False, source=src.name, sha=sha,
                      validation={}, test={}),
    }
    v2_path = tmp_path / 'v2.json'
    v2_path.write_text(__import__('json').dumps(v2))
    assert seeds.main(['install', '--v2', str(v2_path), '--weights', str(weights),
                       '--config', str(config)]) == 0
    dest = config / 'ppo_c_v2.npz'
    assert dest.read_bytes() == b'winner-bytes'
    assert seeds.file_sha(dest) == sha

    bad = dict(v2)
    bad['ppo/c'] = dict(v2['ppo/c'], sha='deadbeefdeadbeef')
    v2_path.write_text(__import__('json').dumps(bad))
    with pytest.raises(SystemExit, match='sha mismatch'):
        seeds.cmd_install(__import__('argparse').Namespace(
            v2=v2_path, weights=weights, config=config))

    rust_name = 'double_dqn_h1_rust_s34_3000000.npz'
    twin = weights / 'double_dqn_h1_c_s34_3000000.npz'
    twin.write_bytes(b'c-twin')
    rust_v2 = {
        'double_dqn/rust': dict(mode='double_dqn_rust_v2', algorithm='double_dqn', backend='rust',
                                huber='1', seed=34, steps=3000000, shipped=False,
                                source=rust_name, sha='0' * 16, validation={}, test={}),
    }
    v2_path.write_text(__import__('json').dumps(rust_v2))
    with pytest.raises(SystemExit, match='Rust winner .* missing; C twin'):
        seeds.cmd_install(__import__('argparse').Namespace(
            v2=v2_path, weights=weights, config=config))


def test_install_removes_stale_v2_file_when_winner_becomes_shipped(tmp_path):
    weights = tmp_path / 'weights'
    weights.mkdir()
    config = tmp_path / 'config'
    config.mkdir()
    for name in ('double_dqn.zip', 'ppo.zip', 'double_dqn_c.npz', 'ppo_c.npz',
                 'double_dqn_rust.npz', 'ppo_rust.npz'):
        (config / name).write_bytes(b'shipped-' + name.encode())
    src = weights / 'ppo_c_s31_3000000.npz'
    src.write_bytes(b'retrained-ppo-c')
    sha = seeds.file_sha(src)
    v2_path = tmp_path / 'v2.json'
    retrain = {
        'ppo/c': dict(mode='ppo_c_v2', algorithm='ppo', backend='c', huber='', seed=31,
                      steps=3000000, shipped=False, source=src.name, sha=sha,
                      validation={}, test={}),
    }
    v2_path.write_text(__import__('json').dumps(retrain))
    assert seeds.main(['install', '--v2', str(v2_path), '--weights', str(weights),
                       '--config', str(config)]) == 0
    assert (config / 'ppo_c_v2.npz').is_file()

    shipped_sha = seeds.file_sha(config / 'ppo_c.npz')
    as_shipped = {
        'ppo/c': dict(mode='ppo_c_v2', algorithm='ppo', backend='c', huber='', seed='a1',
                      steps='', shipped=True, source='ppo_c.npz', sha=shipped_sha,
                      validation={}, test={}),
    }
    v2_path.write_text(__import__('json').dumps(as_shipped))
    assert seeds.main(['install', '--v2', str(v2_path), '--weights', str(weights),
                       '--config', str(config)]) == 0
    assert not (config / 'ppo_c_v2.npz').exists()
    text = (config / 'navigation_v2.yaml').read_text()
    assert 'ppo_c_v2:' in text and 'weight: ppo_c.npz' in text
