"""Planner-free navigation modes: Double DQN, PPO and PSO drive straight from sensors to commands.

As in the course's Labs 7-9 there is no A* route: every 0.1 s a policy gets the 29-number
observation (24 lidar/zone beams, goal distance and bearing, measured speed and turn rate; see
navigation_env) and returns a normalised (forward, turn) action.

  Double DQN   Stable-Baselines3 DQN with the Double DQN target, the course's six discrete actions
  PPO          Stable-Baselines3 PPO with continuous actions (deterministic: the clipped mean)
  PSO          pyswarms' global-best particle swarm, every cycle, over the continuous action box:
               it rolls each candidate out for one second against the beam end points and scores
               progress towards the goal (or, when the way is blocked, the open gap nearest it)
               and clearance

The '_c' and '_rust' modes are the same three with training, network evaluation and the swarm in
C (factory_navigation_c) or Rust (factory_navigation_rust). Torch, SB3, pyswarms and the native
libraries load only when a mode needs them.

Lab 9 modes (navigation_hybrid):
  gap          the course's classical gap-following baseline on the same observation
  hybrid_*     gap following by default; one of the nine modes above (hybrid_double_dqn,
               hybrid_ppo_c, hybrid_pso_rust, ...) takes over for 3 s when the robot has stalled in
               a tight spot or something is within 0.45 m at its front or sides (our one change to
               the course's rule). The switch and gap following are Python for every backend."""
from contextlib import contextmanager
from functools import lru_cache, partial
import math
import os
from pathlib import Path

import numpy as np

from factory_bot import navigation_env as env
from factory_bot.navigation_env import DQN_ACTIONS, OBS_SIZE
from factory_bot.navigation_hybrid import GapFollow, HybridSwitch

V2_MODES = ('double_dqn_v2', 'ppo_v2', 'double_dqn_c_v2', 'ppo_c_v2',
            'double_dqn_rust_v2', 'ppo_rust_v2')


def share_config(name):
    from ament_index_python.packages import get_package_share_directory

    return Path(get_package_share_directory('factory_bot')) / 'config' / name


@lru_cache(maxsize=1)
def load_v2_config():
    """mode -> {weight, capture, algorithm, backend} from config/navigation_v2.yaml."""
    path = share_config('navigation_v2.yaml')
    text = path.read_text()
    # Tiny YAML subset: "mode:" then indented "key: value" lines (no nested maps).
    mapping, mode = {}, None
    for raw in text.splitlines():
        line = raw.split('#', 1)[0].rstrip()
        if not line.strip():
            continue
        if not line.startswith(' ') and line.endswith(':'):
            mode = line[:-1].strip()
            mapping[mode] = {}
            continue
        if mode is None or ':' not in line:
            continue
        key, value = line.strip().split(':', 1)
        mapping[mode][key.strip()] = value.strip()
    for mode, spec in mapping.items():
        if 'capture' in spec:
            spec['capture'] = float(spec['capture'])
    return mapping


@lru_cache(maxsize=4)
def load_model(path, algorithm):
    """A trained Stable-Baselines3 model on the CPU: DQN for 'double_dqn', PPO for 'ppo'.
    Training schedules are replaced on load because only inference happens here."""
    import torch
    from stable_baselines3 import DQN, PPO

    torch.set_num_threads(1)   # small networks: threads only add overhead
    constant = lambda _: 0.    # noqa: E731
    if algorithm == 'double_dqn':
        model = DQN.load(path, device='cpu', custom_objects={
            'learning_rate': 0., 'lr_schedule': constant, 'exploration_schedule': constant})
        valid = getattr(model.action_space, 'n', None) == len(DQN_ACTIONS)
    elif algorithm == 'ppo':
        model = PPO.load(path, device='cpu', custom_objects={
            'learning_rate': 0., 'lr_schedule': constant, 'clip_range': constant})
        valid = getattr(model.action_space, 'shape', None) == (2,)
    else:
        raise ValueError(f'unknown learned policy {algorithm!r}')
    if model.observation_space.shape != (OBS_SIZE,) or not valid:
        raise ValueError(f'Invalid navigation policy checkpoint {path}')
    return model


@lru_cache(maxsize=8)
def load_native(path, backend='c'):
    """A network trained by the C or Rust learners, evaluated by the same library."""
    from factory_bot.native_navigation import NativeNetwork

    return NativeNetwork.load(path, backend)


def act(model, obs):
    """Normalised actions (N, 2) for observations (N, 29): the greedy DQN action (highest
    Q-value), or PPO's deterministic action (the mean, clipped to [-1, 1]). Works for SB3 models
    and the native networks alike."""
    if hasattr(model, 'act'):
        return model.act(obs)
    import torch
    from stable_baselines3 import DQN

    x = torch.as_tensor(np.asarray(obs, dtype=np.float32).reshape(-1, OBS_SIZE))
    with torch.no_grad():
        if isinstance(model, DQN):
            return DQN_ACTIONS[model.policy.q_net(x).argmax(dim=1).numpy()]
        mean = model.policy.get_distribution(x).distribution.mean
    return np.clip(mean.numpy().astype(float), -1., 1.)


def outputs(model, obs):
    """Raw network outputs, for comparing backends: Q-values (DQN) or action means (PPO)."""
    if hasattr(model, 'outputs'):
        return model.outputs(obs)
    import torch
    from stable_baselines3 import DQN

    x = torch.as_tensor(np.asarray(obs, dtype=np.float32).reshape(-1, OBS_SIZE))
    with torch.no_grad():
        if isinstance(model, DQN):
            return model.policy.q_net(x).numpy()
        return model.policy.get_distribution(x).distribution.mean.numpy()


class LearnedPolicy:
    """A trained SB3 model; act() returns its deterministic actions."""
    algorithm = checkpoint = None

    def __init__(self):
        self.model = load_model(str(share_config(self.checkpoint)), self.algorithm)

    def act(self, obs):
        return act(self.model, obs)


class DoubleDqn(LearnedPolicy):
    """SB3 DQN with the Double DQN target; the action with the highest Q-value."""
    algorithm, checkpoint = 'double_dqn', 'double_dqn.zip'


class Ppo(LearnedPolicy):
    """SB3 PPO with continuous actions; the deterministic (mean) action."""
    algorithm, checkpoint = 'ppo', 'ppo.zip'


# ------------------------------------------------------------------ particle swarm

PSO_PARTICLES, PSO_ITERATIONS = 16, 6
PSO_OPTIONS = {'w': .52, 'c1': 1.35, 'c2': 1.35}
PSO_HORIZON = 10                       # steps of 0.1 s rolled out per candidate
PSO_REACH = 4.0                        # m: beam end points nearer than this count as obstacles
GAP_REACH, LOOK = 2.0, 2.0             # m: a gap is open beyond this; steer this far into it
BEAM_CENTRES = env.BEAM_CENTRES


def swarm_target(beams, distance, bearing):
    """Where the swarm steers (robot frame): the goal when the way to it is open, otherwise the open
    gap nearest the goal's bearing, LOOK metres in (gap following, as in the course's Lab 4
    extension). A gap is three neighbouring sectors free beyond GAP_REACH (or the goal distance)."""
    k = int(math.floor((bearing + math.pi) / env.SECTOR)) % env.N_BEAMS
    near = min(distance, 1.)
    if beams[k] >= distance and beams[(k + 1) % env.N_BEAMS] >= near and beams[k - 1] >= near:
        return distance * math.cos(bearing), distance * math.sin(bearing)
    free = beams > min(distance, GAP_REACH)
    wide = free & np.roll(free, 1) & np.roll(free, -1)
    idx = np.flatnonzero(wide) if wide.any() else np.array([int(np.argmax(beams))])
    best = idx[np.argmin(np.abs(np.arctan2(np.sin(BEAM_CENTRES[idx] - bearing), np.cos(BEAM_CENTRES[idx] - bearing))))]
    r = min(beams[best], LOOK)
    return env.LASER_X + r * math.cos(BEAM_CENTRES[best]), r * math.sin(BEAM_CENTRES[best])


def swarm_cost(actions, obs):
    """Cost of normalised actions (P, 2) for one observation: roll each out for one second (the
    simulator's motion model and speed limits) against the beam end points, then score distance
    left to the target (swarm_target), facing it, clearance and reversing. Lower is better."""
    beams, distance, bearing, _, _ = (v[0] for v in env.decode(obs))
    v, w = env.scale_action(actions, distance)
    near = beams < PSO_REACH
    px = env.LASER_X + beams[near] * np.cos(BEAM_CENTRES[near])
    py = beams[near] * np.sin(BEAM_CENTRES[near])
    gx, gy = swarm_target(beams, distance, bearing)
    x = np.zeros(len(actions))
    y = np.zeros(len(actions))
    th = np.zeros(len(actions))
    clearance = np.full(len(actions), np.inf)
    for _ in range(PSO_HORIZON):
        x = x + v * np.cos(th) * env.CONTROL_PERIOD
        y = y + v * np.sin(th) * env.CONTROL_PERIOD
        th = th + w * env.CONTROL_PERIOD
        if px.size:
            gap = np.hypot(x[:, None] - px[None, :], y[:, None] - py[None, :]).min(axis=1)
            clearance = np.minimum(clearance, gap - env.ROBOT_RADIUS)
    remaining = np.hypot(gx - x, gy - y)
    angle = np.arctan2(gy - y, gx - x) - th
    facing = np.abs(np.arctan2(np.sin(angle), np.cos(angle)))
    a = np.clip(np.asarray(actions, dtype=float), -1., 1.)
    return (remaining + .4 * facing * min(1., distance) + 40. * (clearance < .03)
            + 2.5 * np.maximum(0., .30 - clearance) + .3 * np.maximum(0., -a[:, 0]))


class ParticleSwarm:
    """pyswarms' global-best PSO over the normalised (forward, turn) box, run every cycle. Six
    particles start on the DQN actions, the rest at random; the swarm has its own random stream."""

    def __init__(self, seed=13):
        self.random = np.random.RandomState(seed).get_state()
        # pyswarms' default logging takes over the root logger and writes report.log in the working
        # folder, already when its modules are imported; LOG_CFG is its documented way to supply a
        # different logging configuration, so it is set before the import.
        previous = os.environ.get('LOG_CFG')
        os.environ['LOG_CFG'] = str(share_config('pyswarms_logging.yaml'))
        try:
            from pyswarms.single.global_best import GlobalBestPSO

            with self.own_random():
                self.optimizer = GlobalBestPSO(PSO_PARTICLES, 2, PSO_OPTIONS,
                                               bounds=(-np.ones(2), np.ones(2)), bh_strategy='nearest',
                                               velocity_clamp=(-.5, .5), init_pos=self.start())
        finally:
            if previous is None:
                os.environ.pop('LOG_CFG')
            else:
                os.environ['LOG_CFG'] = previous

    @contextmanager
    def own_random(self):
        """pyswarms draws from NumPy's global generator; give this swarm its own repeatable stream
        and leave the global one as it was."""
        saved = np.random.get_state()
        np.random.set_state(self.random)
        try:
            yield
        finally:
            self.random = np.random.get_state()
            np.random.set_state(saved)

    def start(self):
        points = np.random.uniform(-1., 1., (PSO_PARTICLES, 2))
        points[:len(DQN_ACTIONS)] = DQN_ACTIONS
        return points

    def act(self, obs):
        rows = np.asarray(obs, dtype=np.float32).reshape(-1, OBS_SIZE)
        out = np.empty((len(rows), 2))
        for i, row in enumerate(rows):
            cost = lambda positions, row=row: swarm_cost(positions, row[None])   # noqa: E731
            with self.own_random():
                self.optimizer.init_pos = self.start()
                self.optimizer.reset()
                self.optimizer.optimize(cost, iters=PSO_ITERATIONS, verbose=False)
            candidates = np.vstack((self.optimizer.swarm.pbest_pos, DQN_ACTIONS))
            out[i] = candidates[int(np.argmin(cost(candidates)))]
        return out


# ------------------------------------------------------------------ native backends

class DoubleDqnC(LearnedPolicy):
    """Double DQN trained and evaluated in C (factory_navigation_c)."""
    checkpoint, backend = 'double_dqn_c.npz', 'c'

    def __init__(self):
        self.model = load_native(str(share_config(self.checkpoint)), self.backend)


class PpoC(DoubleDqnC):
    """PPO (continuous actions) trained and evaluated in C (factory_navigation_c)."""
    checkpoint = 'ppo_c.npz'


class ParticleSwarmC:
    """The same particle swarm, run in C (factory_navigation_c)."""
    backend = 'c'

    def __init__(self, seed=13):
        from factory_bot.native_navigation import NativeSwarm

        self.swarm = NativeSwarm(seed, self.backend)

    def act(self, obs):
        return self.swarm.act(obs)


class DoubleDqnRust(DoubleDqnC):
    """Double DQN trained and evaluated in Rust (factory_navigation_rust)."""
    checkpoint, backend = 'double_dqn_rust.npz', 'rust'


class PpoRust(DoubleDqnC):
    """PPO trained and evaluated in Rust (factory_navigation_rust)."""
    checkpoint, backend = 'ppo_rust.npz', 'rust'


class ParticleSwarmRust(ParticleSwarmC):
    """The same particle swarm, run in Rust (factory_navigation_rust)."""
    backend = 'rust'


POLICIES = {'double_dqn': DoubleDqn, 'pso': ParticleSwarm, 'ppo': Ppo,
            'double_dqn_c': DoubleDqnC, 'ppo_c': PpoC, 'pso_c': ParticleSwarmC,
            'double_dqn_rust': DoubleDqnRust, 'ppo_rust': PpoRust, 'pso_rust': ParticleSwarmRust}
LEARNED_MODES = tuple(POLICIES)              # the three algorithms in Python, C and Rust (no v2)


class HybridPolicy:
    """Lab 9 hybrid for one robot: gap following, and `mode` (one of LEARNED_MODES) when stuck.
    act() needs the robot's position every decision; reset() starts a new goal."""
    uses_position = True

    def __init__(self, mode):
        self.mode = mode
        self.switch = HybridSwitch(GapFollow(), POLICIES[mode]())
        self.switch.reset(1)

    def reset(self):
        self.switch.reset(1)

    def act(self, obs, position=None):
        return self.switch(obs, None if position is None else [position])

    def stats(self):
        return {'handovers': int(self.switch.handovers[0]),
                'learned_fraction': round(float(self.switch.learned_fraction()[0]), 3),
                'learned_now': bool(self.switch.last_learned[0])}


class V2Policy:
    """Retrained mapless mode: weight file and default capture come from navigation_v2.yaml."""
    mode_key = None

    def __init__(self):
        spec = load_v2_config()[self.mode_key]
        path = share_config(spec['weight'])
        backend = spec['backend']
        self.backend = backend
        if backend in ('c', 'rust'):
            self.model = load_native(str(path), backend)
        else:
            self.model = load_model(str(path), spec['algorithm'])
        self.default_capture = float(spec.get('capture', 0.5))
        self.checkpoint = spec['weight']

    def act(self, obs):
        return act(self.model, obs)

    def outputs(self, obs):
        if hasattr(self.model, 'outputs'):
            return self.model.outputs(obs)
        return act(self.model, obs)


class DoubleDqnV2(V2Policy):
    mode_key = 'double_dqn_v2'


class PpoV2(V2Policy):
    mode_key = 'ppo_v2'


class DoubleDqnCV2(V2Policy):
    mode_key = 'double_dqn_c_v2'


class PpoCV2(V2Policy):
    mode_key = 'ppo_c_v2'


class DoubleDqnRustV2(V2Policy):
    mode_key = 'double_dqn_rust_v2'


class PpoRustV2(V2Policy):
    mode_key = 'ppo_rust_v2'


POLICIES['gap'] = GapFollow
POLICIES.update({f'hybrid_{mode}': partial(HybridPolicy, mode) for mode in LEARNED_MODES})
POLICIES.update({
    'double_dqn_v2': DoubleDqnV2, 'ppo_v2': PpoV2,
    'double_dqn_c_v2': DoubleDqnCV2, 'ppo_c_v2': PpoCV2,
    'double_dqn_rust_v2': DoubleDqnRustV2, 'ppo_rust_v2': PpoRustV2,
})
POLICY_MODES = tuple(POLICIES)


class MaplessFollower:
    """Drives a policy to a goal with no route. step() is called every navigator cycle (20 Hz);
    the policy decides every CONTROL_PERIOD (0.1 s, as in training) and its command is held in
    between, re-scaled to the current speed limit."""

    def __init__(self, mode, settings, capture=None):
        if mode not in POLICIES:
            raise ValueError(f'unknown navigation policy {mode!r}: use {", ".join(POLICY_MODES)}')
        self.mode = mode
        self.speed = float(settings.get('speed', env.FLEET_SPEED))
        self.max_w = float(settings.get('max_w', env.FLEET_TURN))
        self.goal_tolerance = float(settings.get('goal_tolerance', env.GOAL_TOLERANCE))
        if capture is not None:
            self.capture = float(capture)
        elif 'capture' in settings:
            self.capture = float(settings['capture'])
        elif mode in V2_MODES:
            self.capture = float(load_v2_config()[mode].get('capture', 0.5))
        else:
            self.capture = 0.
        self.policy = POLICIES[mode]()
        self.goal = None
        self.action, self.decided_at = None, -math.inf
        self.decisions = self.capture_steps = 0
        self.path = []                         # straight line to the goal, for /plan and metrics

    def set_goal(self, start, goal):
        self.goal = (float(goal[0]), float(goal[1]))
        self.action, self.decided_at = None, -math.inf
        self.decisions = self.capture_steps = 0
        if hasattr(self.policy, 'reset'):         # the hybrid's stall history and counts are per goal
            self.policy.reset()
        steps = max(2, int(math.dist(start[:2], goal) / 0.1) + 1)
        self.path = [(start[0] + (goal[0] - start[0]) * k / (steps - 1),
                      start[1] + (goal[1] - start[1]) * k / (steps - 1)) for k in range(steps)]

    def observe(self, pose, beams, velocity):
        dx, dy = self.goal[0] - pose[0], self.goal[1] - pose[1]
        distance = math.hypot(dx, dy)
        bearing = math.atan2(math.sin(math.atan2(dy, dx) - pose[2]), math.cos(math.atan2(dy, dx) - pose[2]))
        return env.observation(beams, distance, bearing, velocity[0], velocity[1]), distance, bearing

    def step(self, pose, beams, velocity, now, speed_limit=None):
        """-> (v, w, done). beams: the 24 fused lidar/zone beams; velocity: measured (v, w)."""
        obs, distance, bearing = self.observe(pose, beams, velocity)
        if distance <= self.goal_tolerance:
            return 0., 0., True
        if self.action is None or now - self.decided_at >= env.CONTROL_PERIOD - 1e-6 or now < self.decided_at:
            action = (self.policy.act(obs, (pose[0], pose[1])) if getattr(self.policy, 'uses_position', False)
                      else self.policy.act(obs))
            self.action = np.asarray(action, dtype=float).reshape(2)
            self.decisions += 1
            if self.capture > 0 and distance < self.capture:
                self.action = env.capture_action(bearing)
                self.capture_steps += 1
            self.decided_at = now
        speed = self.speed if speed_limit is None else min(self.speed, speed_limit)
        v, w = env.scale_action(self.action, distance, speed, self.max_w)
        return float(v[0]), float(w[0]), False

    def stats(self):
        """Hybrid hand-overs / learned share; capture_fraction when capture is on. Plain modes with
        capture return only capture_fraction (no invented handovers / learned_fraction)."""
        out = self.policy.stats() if hasattr(self.policy, 'stats') else None
        if self.capture > 0 and self.decisions:
            base = dict(out) if out else {}
            base['capture_fraction'] = round(self.capture_steps / self.decisions, 3)
            return base
        return out
