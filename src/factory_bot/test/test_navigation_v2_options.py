"""Opt-in navigation v2 options kept after ablation: capture (A1) and Huber delta (A2).

Pinned values come from base commit e2a0e7d. The huber=1 weight reference is the npz under
test/data/ (arrays byte-identical to that base learner), not a platform hash, so Mac and the
Linux ARM VM compare the same way."""
import ctypes as ct
import math
from pathlib import Path

import numpy as np
import pytest

from factory_bot import navigation_arenas as arenas
from factory_bot import navigation_env as env
from factory_bot import navigation_policies as policies

DATA = Path(__file__).resolve().parent / 'data'
CONFIG = Path(__file__).resolve().parents[1] / 'config'
BASE_KEYS = ('episodes', 'reached', 'collisions', 'zone', 'timeouts', 'reached_blocked',
             'reached_open', 'mean_time_s')
# Full validation set, default evaluate(), double_dqn_c.npz (e2a0e7d).
BASE_DQN_C = dict(episodes=200, reached=137, collisions=20, zone=1, timeouts=42,
                  reached_blocked=52, reached_open=85, mean_time_s=26.878102189781025)
BASE_HYBRID_HANDOVERS = 434
BASE_HYBRID_LEARNED = 0.22251620349817988


def _native_available():
    try:
        from factory_bot.native_navigation import library
        library('c')
        library('rust')
        return True
    except Exception:
        return False


def _forward_policy():
    def act(obs):
        rows = np.asarray(obs, dtype=float).reshape(-1, env.OBS_SIZE)
        return np.tile(env.DQN_ACTIONS[0], (len(rows), 1))
    return act


def _stall_near_goal_policy():
    """Homes toward the goal, but outputs a zero action inside 0.5 m."""
    def act(obs):
        rows = np.asarray(obs, dtype=float).reshape(-1, env.OBS_SIZE)
        _, distance, bearing, _, _ = env.decode(rows)
        turn = np.clip(2. * bearing / env.W_MAX, -1., 1.)
        forward = np.cos(bearing)
        near = distance < 0.5
        forward = np.where(near, 0., forward)
        turn = np.where(near, 0., turn)
        return np.stack((forward, turn), axis=1)
    return act


def _subset(result):
    return {k: result[k] for k in BASE_KEYS}


def test_capture_action_geometry():
    ahead = env.capture_action(0.0)
    assert ahead[0] == pytest.approx(1.0) and ahead[1] == pytest.approx(0.0)
    behind = env.capture_action(math.pi)
    assert behind[0] == 0.0 and behind[1] == pytest.approx(1.0)
    behind_neg = env.capture_action(-math.pi)
    assert behind_neg[0] == 0.0 and behind_neg[1] == pytest.approx(-1.0)
    at_lim = env.capture_action(0.6)
    assert at_lim[0] == 0.0 and at_lim[1] == pytest.approx(2. * 0.6 / env.W_MAX)
    under = env.capture_action(0.599)
    assert under[0] == pytest.approx(math.cos(0.599))
    over = env.capture_action(0.601)
    assert over[0] == 0.0
    clipped = env.capture_action(2.0)
    assert clipped[1] == pytest.approx(1.0) and clipped[0] == 0.0


@pytest.mark.skipif(not _native_available(), reason='native navigation libraries not loaded')
def test_evaluate_defaults_match_base_double_dqn_c():
    from factory_bot.native_navigation import NativeNetwork
    from factory_bot.navigation_hybrid import GapFollow, HybridSwitch

    net = NativeNetwork.load(CONFIG / 'double_dqn_c.npz', 'c')
    result = env.evaluate(net.act, arenas.VALIDATION_SEEDS)
    assert 'near_goal_timeouts' not in result
    assert 'capture_fraction' not in result
    for k in BASE_KEYS:
        if k == 'mean_time_s':
            assert result[k] == pytest.approx(BASE_DQN_C[k])
        else:
            assert result[k] == BASE_DQN_C[k]

    switch = HybridSwitch(GapFollow(), net)
    hybrid = env.evaluate(switch, arenas.VALIDATION_SEEDS)
    assert hybrid['handovers'] == BASE_HYBRID_HANDOVERS
    assert hybrid['learned_fraction'] == pytest.approx(BASE_HYBRID_LEARNED)


def test_capture_rescues_stalling_near_goal_policy():
    seeds, per_arena = arenas.VALIDATION_SEEDS[:2], 4
    without = env.evaluate(_stall_near_goal_policy(), seeds, per_arena=per_arena, capture=0.)
    with_cap = env.evaluate(_stall_near_goal_policy(), seeds, per_arena=per_arena, capture=0.5)
    assert without['reached'] == 0
    assert with_cap['reached'] > 0
    assert 'learned_fraction' not in with_cap and 'handovers' not in with_cap
    assert with_cap['capture_fraction'] > 0.


def test_capture_unchanged_when_policy_never_enters_radius():
    seeds, per_arena = arenas.VALIDATION_SEEDS[:2], 4
    a = env.evaluate(_forward_policy(), seeds, per_arena=per_arena, capture=0.)
    b = env.evaluate(_forward_policy(), seeds, per_arena=per_arena, capture=0.5)
    assert _subset(a) == _subset(b)
    assert 'near_goal_timeouts' not in a


def test_mapless_follower_capture_steers_and_stats_keys():
    settings = {'speed': 0.25, 'max_w': 1.5, 'goal_tolerance': 0.1, 'capture': 0.5}
    follower = policies.MaplessFollower('gap', settings)
    assert follower.capture == pytest.approx(0.5)
    follower.set_goal((0., 0., 0.), (1., 0.))
    beams = np.full(env.N_BEAMS, 4.)
    v, w, done = follower.step((1.3, 0., 0.), beams, (0., 0.), 0.)
    assert (v, w, done) == (0.0, 1.5, False)
    v, w, done = follower.step((0.6, 0., 0.), beams, (0., 0.), 0.1)
    assert v == pytest.approx(0.2) and w == pytest.approx(0.0) and not done
    v, w, done = follower.step((0.6, 0., 0.), beams, (0., 0.), 0.2, speed_limit=0.05)
    assert v == pytest.approx(0.04) and not done
    stats = follower.stats()
    assert stats is not None and 'capture_fraction' in stats
    assert 'handovers' not in stats and 'learned_fraction' not in stats
    assert stats['capture_fraction'] > 0.

    class FakeHybrid:
        def act(self, obs, position=None):
            return np.array([[0.6, 0.]])

        def stats(self):
            return {'handovers': 2, 'learned_fraction': 0.5}

        def reset(self):
            pass

    hybrid = policies.MaplessFollower('gap', settings)
    hybrid.policy = FakeHybrid()
    hybrid.set_goal((0., 0., 0.), (1., 0.))
    hybrid.step((1.3, 0., 0.), beams, (0., 0.), 0.)
    hstats = hybrid.stats()
    assert hstats['handovers'] == 2 and hstats['learned_fraction'] == 0.5
    assert 'capture_fraction' in hstats

    plain = policies.MaplessFollower('gap', {'speed': 0.25, 'max_w': 1.5, 'goal_tolerance': 0.1})
    assert plain.capture == 0.0
    assert plain.stats() is None


@pytest.mark.skipif(not _native_available(), reason='native navigation libraries not loaded')
def test_null_and_explicit_huber_one_config_match():
    """Raw ABI: NULL config and TrainConfig(1.0) must yield equal weight arrays (C and Rust)."""
    from factory_bot.native_navigation import FLOATS, NAMES, TrainConfig, arena_data, library, unpack
    from factory_bot.navigation_env import DQN_ACTIONS

    data = arena_data(arenas.TRAIN_SEEDS)
    steps, seed = 8_000, 11
    for backend in ('c', 'rust'):
        lib = library(backend)
        count = lib.nav_parameter_count(len(DQN_ACTIONS))
        null_buf = np.empty(count, dtype=np.float32)
        expl_buf = np.empty(count, dtype=np.float32)
        status_null = lib.nav_train_double_dqn(ct.byref(data.struct), steps, seed,
                                               null_buf.ctypes.data_as(FLOATS), None)
        cfg = TrainConfig(1.0)
        status_expl = lib.nav_train_double_dqn(ct.byref(data.struct), steps, seed,
                                               expl_buf.ctypes.data_as(FLOATS), ct.byref(cfg))
        assert status_null == 0 and status_expl == 0
        assert np.array_equal(null_buf, expl_buf)
        null_arrays = unpack(null_buf, len(DQN_ACTIONS))
        assert all(k in null_arrays for k in NAMES)


@pytest.mark.skipif(not _native_available(), reason='native navigation libraries not loaded')
def test_huber_one_matches_base_reference_and_ten_differs():
    from factory_bot.native_navigation import NAMES, check_huber, train

    check_huber(1.0)
    check_huber(10.0)
    with pytest.raises(ValueError):
        check_huber(0.0)
    with pytest.raises(ValueError):
        check_huber(-1.0)
    with pytest.raises(ValueError):
        check_huber(float('nan'))

    ref = np.load(DATA / 'double_dqn_huber1_8k_s11.npz', allow_pickle=False)
    today_c, _ = train('double_dqn', 8_000, 11, 'c', huber=1.0)
    today_r, _ = train('double_dqn', 8_000, 11, 'rust', huber=1.0)
    ten_c, _ = train('double_dqn', 8_000, 11, 'c', huber=10.0)
    ten_r, _ = train('double_dqn', 8_000, 11, 'rust', huber=10.0)
    assert all(np.array_equal(today_c.arrays[k], ref[k]) for k in NAMES)
    assert all(np.array_equal(today_r.arrays[k], ref[k]) for k in NAMES)
    assert all(np.array_equal(ten_c.arrays[k], ten_r.arrays[k]) for k in NAMES)
    assert any(not np.array_equal(today_c.arrays[k], ten_c.arrays[k]) for k in NAMES)


@pytest.mark.skipif(not _native_available(), reason='native navigation libraries not loaded')
def test_rust_matches_c_with_huber_ten():
    from factory_bot.native_navigation import NAMES, train

    c, rust = (train('double_dqn', 12_000, 5, b, huber=10.0)[0] for b in ('c', 'rust'))
    assert all(np.array_equal(c.arrays[k], rust.arrays[k]) for k in NAMES)


def test_invalid_huber_rejected_by_python_binding():
    from factory_bot.native_navigation import check_huber, train

    with pytest.raises(ValueError):
        check_huber(0.0)
    with pytest.raises(ValueError):
        check_huber(float('inf'))
    with pytest.raises(ValueError):
        check_huber(float('nan'))
    if _native_available():
        with pytest.raises(ValueError, match='huber applies to double_dqn only'):
            train('ppo', 10_000, 1, 'c', huber=10.0)
