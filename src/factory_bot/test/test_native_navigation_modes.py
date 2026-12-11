"""Planner-free navigation modes (course Labs 7-9): arenas, the observation contract and its runtime
adapters, the simulator, the Python / C / Rust backends and the navigator-side follower."""
import math
import os

import numpy as np
import pytest

from factory_bot import navigation_arenas as arenas
from factory_bot import navigation_env as env
from factory_bot import navigation_policies as policies

BACKENDS = ('c', 'rust')


# ------------------------------------------------------------------ arenas

def test_arenas_are_deterministic_and_fit_the_packed_limits():
    a, b = arenas.generate(7), arenas.generate(7)
    assert a.segments == b.segments and a.pairs == b.pairs
    packed = arenas.packed(arenas.TRAIN_SEEDS)
    assert packed['segment_count'].max() <= arenas.MAX_SEGMENTS
    assert packed['circle_count'].max() <= arenas.MAX_CIRCLES
    assert packed['pairs'].shape == (len(arenas.TRAIN_SEEDS), arenas.PAIRS, 4)
    assert set(arenas.TRAIN_SEEDS).isdisjoint(arenas.VALIDATION_SEEDS + arenas.TEST_SEEDS)


def test_half_the_start_goal_pairs_have_the_straight_line_blocked():
    arena = arenas.generate(3)
    blocked = [arenas.line_blocked(arena, pair) for pair in arena.pairs]
    assert blocked[0::2].count(True) >= 0.9 * len(blocked[0::2])
    for sx, sy, gx, gy in arena.pairs:
        assert arenas.GRAMMAR.min_goal_distance <= math.dist((sx, sy), (gx, gy)) <= arenas.GRAMMAR.max_goal_distance


# ------------------------------------------------------------------ observation contract

def test_scale_action_follows_the_course_then_the_fleet_limits():
    v, w = env.scale_action(env.DQN_ACTIONS, 5.0)
    assert v[0] == pytest.approx(env.FLEET_SPEED)            # 0.6 x 0.5 m/s = 0.30, capped at cruise speed
    assert v[1] == pytest.approx(0.15) and w[1] == pytest.approx(0.9)
    assert v[5] == pytest.approx(-0.05) and w[3] == pytest.approx(1.26)
    v, w = env.scale_action([[1., 1.], [-1., -1.]], 0.1)       # near the goal: a quarter of the speed
    assert v[0] == pytest.approx(0.0625) and v[1] == pytest.approx(-0.0625)
    assert w[0] == pytest.approx(env.FLEET_TURN) and w[1] == pytest.approx(-env.FLEET_TURN)


@pytest.mark.parametrize('goal, sine, cosine', [((3., 0.), 0., 1.), ((-3., 0.), 0., -1.),
                                                ((0., 3.), 1., 0.), ((-3., -1e-9), 0., -1.)])
def test_goal_bearing_ahead_behind_left_and_across_the_wrap(goal, sine, cosine):
    obs = env.observation(np.full(env.N_BEAMS, 5.), math.hypot(*goal), math.atan2(goal[1], goal[0]), 0.1, -0.2)[0]
    assert obs[env.N_BEAMS + 1] == pytest.approx(sine, abs=1e-6)
    assert obs[env.N_BEAMS + 2] == pytest.approx(cosine, abs=1e-6)
    assert obs[env.N_BEAMS + 3] == pytest.approx(0.1 / env.V_MAX)
    assert obs[env.N_BEAMS + 4] == pytest.approx(-0.2 / env.W_MAX)
    beams, distance, bearing, v, w = env.decode(obs[None])
    assert distance[0] == pytest.approx(math.hypot(*goal), abs=1e-5) and beams[0, 0] == pytest.approx(env.BEAM_SCALE)


def test_a_synthetic_360_degree_scan_gives_the_simulator_beams():
    """The Lab 9 adapter check: a full scan of the same geometry, reduced by scan_beams, gives the
    simulator's beams. The 0.5-degree scan contains the simulator's three rays per sector, so its
    sector minima can only be shorter, and only a little."""
    sim = env.ArenaEpisodes(1, 4, arenas.VALIDATION_SEEDS)
    step = math.radians(0.5)
    for _ in range(5):
        sim.reset(np.ones(1, dtype=bool))
        segments, _, segment_mask, circles, circle_mask = sim._world()
        x, y, th = sim.pose[0]
        angles = -math.pi + np.arange(720) * step
        ox, oy = x + env.LASER_X * math.cos(th), y + env.LASER_X * math.sin(th)
        ranges = env.cast(np.array([ox]), np.array([oy]), np.array([th]), segments, segment_mask,
                          circles, circle_mask, angles)[0]
        scan = env.scan_beams([(ranges, -math.pi, step, env.LIDAR_MIN, env.LIDAR_MAX, env.LASER_X, 0.)])
        beams = sim.beams()[0]
        assert np.all(scan <= beams + 1e-6)
        assert np.median(beams - scan) < 0.05


def test_scan_beams_moves_mounted_scans_to_the_laser():
    # one return 1 m straight behind the rear lidar (mounted at -0.205 m, turned by pi)
    ranges = np.full(181, np.inf)
    ranges[90] = 1.0
    beams = env.scan_beams([(ranges, -math.pi / 2, math.pi / 180, 0.02, 4.0, -0.205, math.pi)])
    behind = (beams[0], beams[-1])                                   # the sectors either side of +-pi
    assert min(behind) == pytest.approx(1.0 + 0.205 + env.LASER_X)
    assert np.all(beams[1:-1] == env.LIDAR_MAX) and max(behind) == env.LIDAR_MAX


def test_zone_beams_see_zones_as_walls_unless_the_laser_is_inside():
    pose = (0., 0., 0.)
    beams = env.zone_beams(pose, [(2., 3., -1., 1.)])
    ahead = env.N_BEAMS // 2                                        # sector starting at 0 rad
    assert beams[ahead] == pytest.approx(2. - env.LASER_X, abs=0.05)
    assert beams[0] == env.LIDAR_MAX
    assert np.all(env.zone_beams(pose, [(-1., 1., -1., 1.)]) == env.LIDAR_MAX)


# ------------------------------------------------------------------ simulator rules

def test_progress_is_rewarded_and_collisions_end_episodes():
    sim = env.ArenaEpisodes(1, 0, arenas.VALIDATION_SEEDS)
    sim.place(0, 0, 1, 0., [0., 0.])
    gx, gy = sim.goal[0]
    sim.pose[0, 2] = math.atan2(gy - sim.pose[0, 1], gx - sim.pose[0, 0])
    _, reward, terminated, truncated, _ = sim.step(np.array([[1., 0.]]))
    assert reward[0] > 0 and not terminated[0] and not truncated[0]
    sim.place(0, 0, 1, 0., [0., 0.])
    x1, y1, x2, y2 = sim.arenas['segments'][0, 0]                   # drive into the first (bottom) wall
    sim.pose[0] = (x1 + x2) / 2, (y1 + y2) / 2 + 0.2, -math.pi / 2
    _, reward, terminated, _, info = sim.step(np.array([[1., 0.]]))
    assert terminated[0] and info['collision'][0] and reward[0] < -50


def test_episodes_are_truncated_after_600_steps():
    sim = env.ArenaEpisodes(1, 0, arenas.VALIDATION_SEEDS)
    sim.place(0, 0, 1, 0., [0., 0.])
    sim.steps[0] = env.MAX_STEPS - 1
    _, _, terminated, truncated, _ = sim.step(np.zeros((1, 2)))
    assert truncated[0] and not terminated[0]


# ------------------------------------------------------------------ native backends

def random_states(count, seed=3):
    rng = np.random.default_rng(seed)
    sim = env.ArenaEpisodes(1, 0, arenas.VALIDATION_SEEDS)
    for _ in range(count):
        a, k = int(rng.integers(len(arenas.VALIDATION_SEEDS))), int(rng.integers(arenas.PAIRS))
        sim.place(0, a, k, rng.uniform(-math.pi, math.pi), list(rng.uniform(0, 2, 2)))
        for _ in range(int(rng.integers(0, 40))):
            sim.step(rng.uniform(-1, 1, (1, 2)))
        yield sim, a, rng.uniform(-1.2, 1.2, 2)


@pytest.mark.parametrize('backend', BACKENDS)
def test_native_simulator_matches_python(backend):
    from factory_bot.native_navigation import episode_step

    for sim, arena, action in random_states(200):
        state = (arena, tuple(sim.pose[0]), tuple(sim.goal[0]), tuple(sim.velocity[0]), tuple(sim.phase[0]),
                 int(sim.steps[0]))
        before = sim.observation()[0]
        after, reward, terminated, truncated, info = sim.step(action[None])
        n_before, n_after, n_reward, flags, _ = episode_step(arenas.VALIDATION_SEEDS, *state, action, backend)
        assert np.allclose(n_before, before, atol=1e-6) and np.allclose(n_after, after[0], atol=1e-6)
        assert n_reward == pytest.approx(reward[0], abs=1e-9)
        assert flags['terminated'] == terminated[0] and flags['truncated'] == truncated[0]
        assert flags['collision'] == info['collision'][0] and flags['zone'] == info['zone'][0]


@pytest.mark.parametrize('backend', BACKENDS)
def test_native_beam_scale_matches_python(backend):
    from factory_bot.native_navigation import library

    assert library(backend).nav_beam_scale() == env.BEAM_SCALE


@pytest.mark.parametrize('backend', BACKENDS)
def test_native_swarm_cost_matches_python(backend):
    from factory_bot.native_navigation import NativeSwarm

    actions = np.random.default_rng(2).uniform(-1.1, 1.1, (30, 2))
    for sim, _, _ in random_states(30, seed=8):
        obs = sim.observation()[0]
        assert np.allclose(NativeSwarm(1, backend).cost(obs, actions), policies.swarm_cost(actions, obs[None]),
                           atol=1e-9)


@pytest.mark.parametrize('name', ('double_dqn', 'ppo'))
@pytest.mark.parametrize('backend', BACKENDS)
def test_native_networks_reproduce_the_sb3_checkpoints(name, backend):
    from factory_bot.native_navigation import NativeNetwork

    model = policies.load_model(str(policies.share_config(f'{name}.zip')), name)
    obs = np.concatenate([sim.observation() for sim, _, _ in random_states(60, seed=5)])
    native = NativeNetwork.from_sb3(model, backend)
    assert np.abs(native.outputs(obs) - policies.outputs(model, obs)).max() < 1e-4
    assert np.abs(native.act(obs) - policies.act(model, obs)).max() < 1e-4


def test_rust_reproduces_c_exactly():
    from factory_bot.native_navigation import NAMES, NativeSwarm, episode_step, train

    for sim, arena, action in random_states(50, seed=11):
        state = (arena, tuple(sim.pose[0]), tuple(sim.goal[0]), tuple(sim.velocity[0]), tuple(sim.phase[0]),
                 int(sim.steps[0]))
        c, rust = (episode_step(arenas.VALIDATION_SEEDS, *state, action, b) for b in BACKENDS)
        assert np.array_equal(c[0], rust[0]) and np.array_equal(c[1], rust[1]) and c[2] == rust[2] and c[4] == rust[4]
    obs = np.concatenate([sim.observation() for sim, _, _ in random_states(20, seed=12)])
    assert np.array_equal(NativeSwarm(13, 'c').act(obs), NativeSwarm(13, 'rust').act(obs))
    for algorithm in ('double_dqn', 'ppo'):
        c, rust = (train(algorithm, 12_000, 5, b)[0] for b in BACKENDS)
        assert all(np.array_equal(c.arrays[k], rust.arrays[k]) for k in NAMES)


@pytest.mark.parametrize('backend', BACKENDS)
def test_native_checkpoints_load_and_act(backend):
    for name in ('double_dqn', 'ppo'):
        policy = policies.POLICIES[f'{name}_{backend}']()
        obs = np.concatenate([sim.observation() for sim, _, _ in random_states(10, seed=13)])
        actions = policy.act(obs)
        assert actions.shape == (10, 2) and np.all(np.abs(actions) <= 1.)
        if name == 'double_dqn':
            assert all(any(np.allclose(a, d) for d in env.DQN_ACTIONS) for a in actions)


def test_native_network_round_trips_through_npz(tmp_path):
    from factory_bot.native_navigation import NativeNetwork, train

    network, _ = train('ppo', 4_096, 3, 'c')
    network.save(tmp_path / 'ppo.npz')
    loaded = NativeNetwork.load(tmp_path / 'ppo.npz', 'c')
    obs = np.concatenate([sim.observation() for sim, _, _ in random_states(5, seed=14)])
    assert np.array_equal(loaded.act(obs), network.act(obs)) and loaded.log_std is not None


# ------------------------------------------------------------------ Python modes

def test_every_mode_maps_to_a_policy_and_acts():
    assert policies.LEARNED_MODES == ('double_dqn', 'pso', 'ppo', 'double_dqn_c', 'ppo_c', 'pso_c',
                                      'double_dqn_rust', 'ppo_rust', 'pso_rust')
    base = (policies.LEARNED_MODES + ('gap',)
            + tuple(f'hybrid_{m}' for m in policies.LEARNED_MODES))
    assert policies.POLICY_MODES[:len(base)] == base
    assert policies.POLICY_MODES[len(base):] == policies.V2_MODES
    obs = next(random_states(1, seed=15))[0].observation()
    for mode in policies.POLICY_MODES:
        action = policies.POLICIES[mode]().act(obs)
        assert action.shape == (1, 2) and np.all(np.abs(action) <= 1.)


def test_sb3_checkpoints_use_the_course_interface():
    dqn = policies.load_model(str(policies.share_config('double_dqn.zip')), 'double_dqn')
    ppo = policies.load_model(str(policies.share_config('ppo.zip')), 'ppo')
    assert dqn.observation_space.shape == (env.OBS_SIZE,) and dqn.action_space.n == len(env.DQN_ACTIONS)
    assert ppo.action_space.shape == (2,)


def test_sb3_training_runs_on_the_arenas():
    from factory_bot.train_navigation import train

    model = train('ppo', 4_096, 1)
    obs = next(random_states(1, seed=16))[0].observation()
    assert policies.act(model, obs).shape == (1, 2)


def test_swarm_steers_into_the_open_gap_when_the_goal_is_hidden():
    beams = np.full(env.N_BEAMS, 0.6)
    beams[17:21] = 4.0                                    # an opening to the left (about 75-120 degrees)
    gx, gy = policies.swarm_target(beams, 5.0, 0.0)       # goal straight ahead, behind a wall
    assert gy > 0 and math.degrees(math.atan2(gy, gx - env.LASER_X)) > 55


def test_pyswarms_keeps_quiet_and_leaves_numpy_global_random_state(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    state = np.random.get_state()[1].copy()
    swarm = policies.ParticleSwarm()
    swarm.act(next(random_states(1, seed=17))[0].observation())
    assert np.array_equal(np.random.get_state()[1], state)
    assert not os.path.exists(tmp_path / 'report.log')


def test_follower_holds_each_decision_for_one_control_period():
    follower = policies.MaplessFollower('double_dqn', {'speed': 0.25, 'max_w': 1.5, 'goal_tolerance': 0.1})
    calls = []
    follower.policy.act = lambda obs: calls.append(1) or np.array([[0.6, 0.]])
    follower.set_goal((0., 0., 0.), (3., 0.))
    beams = np.full(env.N_BEAMS, 4.)
    for k in range(4):
        v, w, done = follower.step((0., 0., 0.), beams, (0., 0.), k * 0.05)
    assert len(calls) == 2 and v == pytest.approx(0.25) and not done
    assert follower.step((2.95, 0., 0.), beams, (0., 0.), 1.)[2]                      # within tolerance
    assert follower.step((0., 0., 0.), beams, (0., 0.), 2., speed_limit=0.1)[0] == pytest.approx(0.1)
    assert follower.path[0] == (0., 0.) and follower.path[-1] == pytest.approx((3., 0.))


def test_kinematic_factory_trip_without_a_route():
    import yaml

    from factory_bot.planning_grid import PlanningGrid
    from factory_bot.show_grid import share_dir
    from factory_bot.track_benchmark import grid_beams, run_mapless

    share = share_dir()
    grid = PlanningGrid.from_files(os.path.join(share, 'maps', 'factory_map.yaml'),
                                   os.path.join(share, 'config', 'planning.yaml'),
                                   os.path.join(share, 'config', 'zones.yaml'))
    with open(os.path.join(share, 'config', 'planning.yaml')) as f:
        settings = yaml.safe_load(f)['controller']
    beams = grid_beams(grid, (0., 0., 0.))
    assert beams.shape == (env.N_BEAMS,) and beams.min() > 0.1
    result = run_mapless(grid, [], 'double_dqn', settings, (0., 0., 1.57), (0.6, 4.5), False)
    assert result['outcome'] in ('reached', 'collision', 'timeout') and result['driven_m'] > 0.5
