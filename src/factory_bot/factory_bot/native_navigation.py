"""NumPy buffers for the native planner-free navigation libraries: the arena simulator, policy
networks, the particle swarm and the learners.

Two libraries export the same C ABI: factory_navigation_c (C) and factory_navigation_rust (Rust).
Every class and function takes backend='c' or backend='rust'. Arenas come from
navigation_arenas.packed(), so all three backends simulate exactly the same worlds."""
import argparse
import ctypes as ct
from functools import lru_cache
import math
import os
from pathlib import Path
import sys
import time

import numpy as np

from factory_bot import navigation_arenas as arenas
from factory_bot.navigation_env import DQN_ACTIONS, OBS_SIZE

NAMES = ('w1', 'b1', 'w2', 'b2', 'w3', 'b3')
RELU, TANH = 0, 1
HIDDEN = 64
FLOATS = ct.POINTER(ct.c_float)
DOUBLES = ct.POINTER(ct.c_double)
INTS = ct.POINTER(ct.c_int32)


class Network(ct.Structure):
    _fields_ = [('outputs', ct.c_int), ('activation', ct.c_int)] + [(name, FLOATS) for name in NAMES]


class Random(ct.Structure):
    _fields_ = [('s', ct.c_uint64 * 2)]


class Arenas(ct.Structure):
    _fields_ = [('count', ct.c_int), ('segments', DOUBLES), ('kinds', INTS), ('segment_count', INTS),
                ('circles', DOUBLES), ('circle_count', INTS), ('movers', DOUBLES), ('mover_count', INTS),
                ('pairs', DOUBLES)]


class Episode(ct.Structure):
    _fields_ = [('arena', ct.c_int), ('steps', ct.c_int)] + \
        [(name, ct.c_double) for name in ('x', 'y', 'theta', 'v', 'w', 'gx', 'gy')] + \
        [('phase', ct.c_double * arenas.MAX_MOVERS)]


class Outcome(ct.Structure):
    _fields_ = [(name, ct.c_int) for name in ('reached', 'collision', 'zone', 'terminated', 'truncated')]


class TrainConfig(ct.Structure):
    _fields_ = [('huber', ct.c_double)]


BACKENDS = {'c': 'factory_navigation_c', 'rust': 'factory_navigation_rust'}
ENV_LIBS = {'c': 'FACTORY_NAVIGATION_C_LIB', 'rust': 'FACTORY_NAVIGATION_RUST_LIB'}


def _candidate_libraries(backend):
    package = BACKENDS[backend]
    suffixes = ('dylib', 'so') if sys.platform == 'darwin' else ('so', 'dylib')
    names = tuple(f'lib{package}.{suffix}' for suffix in suffixes)
    env = os.environ.get(ENV_LIBS[backend])
    if env:
        yield Path(env)
    root = Path(__file__).resolve().parents[2] / package / 'build'
    for name in names:
        yield root / name
    try:
        from ament_index_python.packages import get_package_prefix
        prefix = Path(get_package_prefix(package)) / 'lib'
        for name in names:
            yield prefix / name
    except (ImportError, LookupError):
        return


@lru_cache(maxsize=2)
def library(backend='c'):
    env_key = ENV_LIBS[backend]
    env = os.environ.get(env_key)
    if env:
        path = Path(env)
        if not path.is_file():
            raise FileNotFoundError(f'{env_key}={path} does not exist')
        lib = ct.CDLL(str(path))
    else:
        searched, errors = [], []
        for path in _candidate_libraries(backend):
            searched.append(str(path))
            if not path.is_file():
                continue
            try:
                lib = ct.CDLL(str(path))
                break
            except OSError as error:
                errors.append(f'{path}: {error}')
        else:
            hint = (f'Build {BACKENDS[backend]} or set {env_key}. Searched: ' + ', '.join(searched))
            if errors:
                raise OSError('Could not load native navigation library: ' + '; '.join(errors) + '. ' + hint)
            raise FileNotFoundError('Native navigation library not found. ' + hint)
    arena_p, episode_p = ct.POINTER(Arenas), ct.POINTER(Episode)
    signatures = {
        'nav_parameter_count': (ct.c_int, [ct.c_int]),
        'nav_forward': (None, [ct.POINTER(Network), FLOATS, ct.c_int, FLOATS]),
        'nav_random_seed': (None, [ct.POINTER(Random), ct.c_uint64]),
        'nav_random_uniform': (ct.c_double, [ct.POINTER(Random)]),
        'nav_beam_scale': (ct.c_double, []),
        'nav_scale_action': (None, [ct.c_double] * 5 + [DOUBLES, DOUBLES]),
        'nav_episode_reset': (None, [arena_p, episode_p, ct.POINTER(Random)]),
        'nav_episode_place': (None, [arena_p, episode_p, ct.c_int, ct.c_int, ct.c_double, DOUBLES]),
        'nav_observation': (None, [arena_p, episode_p, FLOATS]),
        'nav_step': (ct.c_double, [arena_p, episode_p, ct.c_double, ct.c_double, ct.POINTER(Outcome)]),
        'nav_pso_cost': (ct.c_double, [FLOATS, ct.c_double, ct.c_double]),
        'nav_pso': (None, [ct.POINTER(Random), FLOATS, DOUBLES]),
        'nav_train_double_dqn': (ct.c_int, [arena_p, ct.c_long, ct.c_uint64, FLOATS,
                                            ct.POINTER(TrainConfig)]),
        'nav_train_ppo': (ct.c_int, [arena_p, ct.c_long, ct.c_uint64, FLOATS, FLOATS, FLOATS]),
        'nav_train_qlearning': (ct.c_int, [ct.POINTER(ct.c_uint8), FLOATS, ct.POINTER(ct.c_uint8),
                                           ct.c_int, ct.c_int, ct.c_int, ct.c_int,
                                           ct.c_long, ct.c_uint64, FLOATS]),
    }
    for name, (result, args) in signatures.items():
        fn = getattr(lib, name)
        fn.restype = result
        fn.argtypes = args
    return lib


class ArenaData:
    """Packed arenas as a C struct; keeps the NumPy arrays alive."""

    def __init__(self, seeds):
        packed = arenas.packed(tuple(seeds))
        self.arrays = {k: np.ascontiguousarray(v, dtype=np.int32 if v.dtype.kind == 'i' else np.float64)
                       for k, v in packed.items() if k not in ('seeds', 'size')}
        a = self.arrays
        self.struct = Arenas(len(seeds), a['segments'].ctypes.data_as(DOUBLES), a['kinds'].ctypes.data_as(INTS),
                             a['segment_count'].ctypes.data_as(INTS), a['circles'].ctypes.data_as(DOUBLES),
                             a['circle_count'].ctypes.data_as(INTS), a['movers'].ctypes.data_as(DOUBLES),
                             a['mover_count'].ctypes.data_as(INTS), a['pairs'].ctypes.data_as(DOUBLES))


@lru_cache(maxsize=4)
def arena_data(seeds):
    return ArenaData(seeds)


def shapes(outputs):
    return (OBS_SIZE, HIDDEN), (HIDDEN,), (HIDDEN, HIDDEN), (HIDDEN,), (HIDDEN, outputs), (outputs,)


def unpack(packed, outputs):
    """Split a packed parameter buffer into NumPy arrays w1..b3 (w[in][out])."""
    out, start = {}, 0
    for name, shape in zip(NAMES, shapes(outputs)):
        size = int(np.prod(shape))
        out[name] = packed[start:start + size].reshape(shape).copy()
        start += size
    return out


def check_huber(huber):
    """Reject non-finite or non-positive Huber deltas; never silently replace them."""
    value = float(huber)
    if not math.isfinite(value) or value <= 0.0:
        raise ValueError(f'huber must be finite and > 0, got {huber!r}')
    return value


class NativeNetwork:
    """A 29-64-64-n policy network evaluated in C or Rust. kind 'double_dqn': six Q-values, act()
    takes the best course action; kind 'ppo': two action means, act() clips them to [-1, 1]
    (PPO's deterministic action). log_std and the critic are kept for completeness."""

    def __init__(self, arrays, activation, kind, log_std=None, critic=None, backend='c', meta=None):
        self.backend, self.kind = backend, kind
        outputs = len(DQN_ACTIONS) if kind == 'double_dqn' else 2
        self.arrays = {name: np.ascontiguousarray(arrays[name], dtype=np.float32) for name in NAMES}
        if any(self.arrays[n].shape != s or not np.isfinite(self.arrays[n]).all()
               for n, s in zip(NAMES, shapes(outputs))):
            raise ValueError('Invalid native navigation network')
        self.outputs_count, self.activation = outputs, int(activation)
        self.log_std = None if log_std is None else np.asarray(log_std, dtype=np.float32)
        self.critic = critic
        self.meta = dict(meta or {})
        self.struct = Network(outputs, self.activation, *(self.arrays[name].ctypes.data_as(FLOATS) for name in NAMES))

    def outputs(self, obs):
        x = np.ascontiguousarray(np.asarray(obs, dtype=np.float32).reshape(-1, OBS_SIZE))
        out = np.empty((len(x), self.outputs_count), dtype=np.float32)
        library(self.backend).nav_forward(ct.byref(self.struct), x.ctypes.data_as(FLOATS), len(x),
                                          out.ctypes.data_as(FLOATS))
        return out

    def act(self, obs):
        out = self.outputs(obs)
        if self.kind == 'double_dqn':
            return DQN_ACTIONS[out.argmax(axis=1)]
        return np.clip(out.astype(float), -1., 1.)

    def save(self, path, **extra):
        payload = {**self.arrays}
        if self.critic:
            payload.update({'c_' + name: array for name, array in self.critic.items()})
        if self.log_std is not None:
            payload['log_std'] = self.log_std
        meta = {'activation': self.activation, 'kind': self.kind}
        meta.update(self.meta)
        meta.update(extra)
        for key, value in meta.items():
            payload[key] = np.asarray(value)
        np.savez(path, **payload)

    @classmethod
    def load(cls, path, backend='c'):
        with np.load(path, allow_pickle=False) as data:
            critic = {name: data['c_' + name] for name in NAMES if 'c_' + name in data}
            meta = {k: data[k].item() if getattr(data[k], 'shape', ()) == () else data[k]
                    for k in ('version', 'seed', 'steps', 'huber') if k in data}
            return cls({name: data[name] for name in NAMES}, int(data['activation']), str(data['kind']),
                       data['log_std'] if 'log_std' in data else None, critic or None, backend, meta=meta)

    @classmethod
    def from_sb3(cls, model, backend='c'):
        """The same weights as a Stable-Baselines3 DQN or PPO model, for checking a backend's
        network evaluation against SB3."""
        import torch
        from stable_baselines3 import DQN

        if isinstance(model, DQN):
            layers = [m for m in model.policy.q_net.q_net if isinstance(m, torch.nn.Linear)]
            activation, kind, log_std = RELU, 'double_dqn', None
        else:
            layers = [m for m in model.policy.mlp_extractor.policy_net if isinstance(m, torch.nn.Linear)]
            layers.append(model.policy.action_net)
            activation = TANH if model.policy.activation_fn is torch.nn.Tanh else RELU
            kind, log_std = 'ppo', model.policy.log_std.detach().cpu().numpy()
        arrays = {}
        for k, layer in enumerate(layers, start=1):
            arrays[f'w{k}'] = layer.weight.detach().cpu().numpy().T
            arrays[f'b{k}'] = layer.bias.detach().cpu().numpy()
        return cls(arrays, activation, kind, log_std, backend=backend)


class NativeSwarm:
    """The per-cycle particle swarm in C or Rust, with its own repeatable random stream."""

    def __init__(self, seed=13, backend='c'):
        self.backend = backend
        self.random = Random()
        library(backend).nav_random_seed(ct.byref(self.random), seed)

    def act(self, obs):
        rows = np.ascontiguousarray(np.asarray(obs, dtype=np.float32).reshape(-1, OBS_SIZE))
        out = np.empty((len(rows), 2))
        lib = library(self.backend)
        for i in range(len(rows)):
            action = np.empty(2)
            lib.nav_pso(ct.byref(self.random), rows[i].ctypes.data_as(FLOATS), action.ctypes.data_as(DOUBLES))
            out[i] = action
        return out

    def cost(self, obs, actions):
        row = np.ascontiguousarray(np.asarray(obs, dtype=np.float32).reshape(OBS_SIZE))
        lib = library(self.backend)
        return np.array([lib.nav_pso_cost(row.ctypes.data_as(FLOATS), float(a), float(b))
                         for a, b in np.asarray(actions, dtype=float).reshape(-1, 2)])


def episode_step(seeds, arena, pose, goal, velocity, phases, steps, action, backend='c'):
    """One step of the native simulator from a given state, for checking it against Python:
    (observation before, observation after, reward, outcome dict, state after)."""
    lib, data = library(backend), arena_data(tuple(seeds))
    e = Episode(int(arena), int(steps), *pose, *velocity, *goal, (ct.c_double * arenas.MAX_MOVERS)(*phases))
    before, after = np.empty(OBS_SIZE, dtype=np.float32), np.empty(OBS_SIZE, dtype=np.float32)
    lib.nav_observation(ct.byref(data.struct), ct.byref(e), before.ctypes.data_as(FLOATS))
    outcome = Outcome()
    reward = lib.nav_step(ct.byref(data.struct), ct.byref(e), float(action[0]), float(action[1]), ct.byref(outcome))
    lib.nav_observation(ct.byref(data.struct), ct.byref(e), after.ctypes.data_as(FLOATS))
    flags = {name: bool(getattr(outcome, name)) for name, _ in Outcome._fields_}
    state = dict(pose=(e.x, e.y, e.theta), velocity=(e.v, e.w), phases=tuple(e.phase), steps=e.steps)
    return before, after, reward, flags, state


def train(algorithm, steps, seed, backend='c', huber=1.0):
    """Train 'double_dqn' or 'ppo' in C or Rust on the training arenas. Returns
    (NativeNetwork, seconds). Huber applies to Double DQN only (default 1.0 = today)."""
    huber = check_huber(huber)
    if algorithm == 'ppo' and huber != 1.0:
        raise ValueError('huber applies to double_dqn only')
    lib, data = library(backend), arena_data(arenas.TRAIN_SEEDS)
    # NULL config pointer when huber is today's default keeps the C/Rust NULL path.
    cfg = TrainConfig(huber)
    cfg_arg = None if huber == 1.0 else ct.byref(cfg)
    start = time.perf_counter()
    meta = dict(version=1, seed=int(seed), steps=int(steps))
    if algorithm == 'double_dqn':
        meta['huber'] = float(huber)
        q = np.empty(lib.nav_parameter_count(len(DQN_ACTIONS)), dtype=np.float32)
        status = lib.nav_train_double_dqn(ct.byref(data.struct), steps, seed, q.ctypes.data_as(FLOATS),
                                          cfg_arg)
        if status == -2:
            raise ValueError(f'huber must be finite and > 0, got {huber!r}')
        network = NativeNetwork(unpack(q, len(DQN_ACTIONS)), RELU, 'double_dqn', backend=backend, meta=meta)
    elif algorithm == 'ppo':
        actor = np.empty(lib.nav_parameter_count(2), dtype=np.float32)
        log_std = np.empty(2, dtype=np.float32)
        critic = np.empty(lib.nav_parameter_count(1), dtype=np.float32)
        status = lib.nav_train_ppo(ct.byref(data.struct), steps, seed, actor.ctypes.data_as(FLOATS),
                                   log_std.ctypes.data_as(FLOATS), critic.ctypes.data_as(FLOATS))
        network = NativeNetwork(unpack(actor, 2), TANH, 'ppo', log_std, unpack(critic, 1), backend, meta=meta)
    else:
        raise ValueError(f'unknown algorithm {algorithm!r}')
    if status != 0:
        raise MemoryError('The native navigation learner ran out of memory')
    return network, time.perf_counter() - start


def train_qlearning(backend, passable, costs, height, width, goal_r, goal_c, updates, seed,
                    restricted=None):
    """Sample `updates` transitions in C or Rust; return height*width*8 float32 values."""
    pas = np.ascontiguousarray(passable, dtype=np.uint8).ravel()
    cost = np.ascontiguousarray(costs, dtype=np.float32).ravel()
    rest = np.ascontiguousarray(
        restricted if restricted is not None else np.zeros(height * width, dtype=np.uint8),
        dtype=np.uint8).ravel()
    if (height < 1 or width < 1 or pas.size != height * width or cost.size != pas.size or
            rest.size != pas.size or
            not (0 <= goal_r < height and 0 <= goal_c < width) or
            not pas[goal_r * width + goal_c] or updates < 1 or
            not np.all(np.isfinite(cost[pas != 0]) & (cost[pas != 0] > 0))):
        raise ValueError('Invalid coarse grid, goal or Q-learning budget')
    lib = library(backend)
    q = np.zeros(int(height) * int(width) * 8, dtype=np.float32)
    status = lib.nav_train_qlearning(pas.ctypes.data_as(ct.POINTER(ct.c_uint8)),
                                     cost.ctypes.data_as(FLOATS),
                                     rest.ctypes.data_as(ct.POINTER(ct.c_uint8)),
                                     int(height), int(width), int(goal_r), int(goal_c), int(updates),
                                     ct.c_uint64(seed), q.ctypes.data_as(FLOATS))
    if status != 0:
        raise MemoryError('The native Q-learning trainer ran out of memory')
    return q


def main():
    """Train without importing torch/SB3 or requiring ROS (set FACTORY_NAVIGATION_*_LIB)."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--algorithm', choices=('double_dqn', 'ppo'), default='ppo')
    parser.add_argument('--backend', choices=('c', 'rust'), default='c')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--steps', type=int, default=3_000_000)
    parser.add_argument('--seed', type=int, default=31)
    parser.add_argument('--huber', type=float, default=1.0,
                        help='Huber delta for Double DQN only (1 = today)')
    args = parser.parse_args()
    if args.steps < 10_000:
        parser.error('at least 10000 steps are required')
    try:
        check_huber(args.huber)
    except ValueError as error:
        parser.error(str(error))
    if args.algorithm == 'ppo' and args.huber != 1.0:
        parser.error('huber applies to double_dqn only')
    network, seconds = train(args.algorithm, args.steps, args.seed, args.backend, huber=args.huber)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    network.save(args.output)
    print(f'trained in {args.backend} in {seconds:.1f} s -> {args.output}')


if __name__ == '__main__':
    main()
