"""ROS-free checks for mapless v2 modes and navigation_v2.yaml mapping."""
import json
from pathlib import Path

import numpy as np
import pytest

from factory_bot import navigation_policies as policies
from factory_bot.navigation_policies import MaplessFollower, V2_MODES
from factory_bot.navigation_seeds import file_sha

CONFIG = Path(__file__).resolve().parents[1] / 'config'
ROOT = Path(__file__).resolve().parents[3]
V2_JSON = ROOT / 'results' / 'navigation_v2' / 'v2.json'
SHIPPED_CSV = ROOT / 'results' / 'navigation_v2' / 'shipped.csv'
# Fixed observation: pinned act() outputs for the Assignment-1 C checkpoints in this tree.
PINNED_OBS = np.zeros(29, dtype=np.float32)
PINNED_OBS[0] = 1.0
PINNED_OBS[24] = 0.5
PINNED_OBS[26] = 1.0
PINNED_DQN_C = [-0.4, 0.0]
PINNED_PPO_C = [-1.0, -1.0]
NATIVE_V2 = ('double_dqn_c_v2', 'ppo_c_v2', 'double_dqn_rust_v2', 'ppo_rust_v2')
A1_FOR = {
    'double_dqn_c_v2': 'double_dqn_c.npz',
    'ppo_c_v2': 'ppo_c.npz',
    'double_dqn_rust_v2': 'double_dqn_rust.npz',
    'ppo_rust_v2': 'ppo_rust.npz',
}


@pytest.fixture
def share_config(monkeypatch):
    policies.load_v2_config.cache_clear()
    monkeypatch.setattr(policies, 'share_config', lambda name: CONFIG / name)
    yield
    policies.load_v2_config.cache_clear()


def test_v2_modes_registered_without_hybrids():
    for mode in V2_MODES:
        assert mode in policies.POLICIES
        assert mode in policies.POLICY_MODES
        assert f'hybrid_{mode}' not in policies.POLICIES
    assert set(V2_MODES).isdisjoint(policies.LEARNED_MODES)


@pytest.mark.skipif(not (CONFIG / 'navigation_v2.yaml').exists(), reason='navigation_v2.yaml missing')
def test_v2_modes_default_capture_and_explicit_off(share_config):
    settings = {'speed': 0.25, 'max_w': 1.5, 'goal_tolerance': 0.1}
    for mode in V2_MODES:
        if mode in ('double_dqn_v2', 'ppo_v2'):
            try:
                import torch  # noqa: F401
            except ImportError:
                continue
        follower = MaplessFollower(mode, settings)
        assert follower.capture == pytest.approx(0.5)
        off = MaplessFollower(mode, settings, capture=0.0)
        assert off.capture == pytest.approx(0.0)
        off_settings = MaplessFollower(mode, {**settings, 'capture': 0.0})
        assert off_settings.capture == pytest.approx(0.0)


@pytest.mark.skipif(not (CONFIG / 'double_dqn_c.npz').exists(), reason='a1 checkpoints missing')
def test_existing_learned_modes_unchanged_paths_and_forward(share_config):
    settings = {'speed': 0.25, 'max_w': 1.5, 'goal_tolerance': 0.1}
    for mode, checkpoint, pinned in (
            ('double_dqn_c', 'double_dqn_c.npz', PINNED_DQN_C),
            ('ppo_c', 'ppo_c.npz', PINNED_PPO_C)):
        follower = MaplessFollower(mode, settings)
        assert follower.capture == pytest.approx(0.0)
        policy = policies.POLICIES[mode]()
        assert policy.checkpoint == checkpoint
        action = np.asarray(policy.act(PINNED_OBS[None])[0], dtype=float)
        assert action.tolist() == pytest.approx(pinned)


@pytest.mark.skipif(not (CONFIG / 'navigation_v2.yaml').exists(), reason='navigation_v2.yaml missing')
def test_native_v2_loads_mapped_weights_backend_and_differs_from_a1(share_config):
    from factory_bot.navigation_policies import load_native

    mapping = policies.load_v2_config()
    for mode in NATIVE_V2:
        spec = mapping[mode]
        weight = CONFIG / spec['weight']
        if not weight.is_file():
            pytest.skip(f'{weight.name} not installed')
        a1 = CONFIG / A1_FOR[mode]
        a1_backend = 'c' if mode.endswith('_c_v2') else 'rust'
        policy = policies.POLICIES[mode]()
        assert policy.backend == spec['backend']
        assert getattr(policy.model, 'backend', None) == spec['backend']
        direct = load_native(str(weight), spec['backend'])
        a1_net = load_native(str(a1), a1_backend)
        v2_out = np.asarray(policy.outputs(PINNED_OBS[None]), dtype=float)
        direct_out = np.asarray(direct.outputs(PINNED_OBS[None]), dtype=float)
        a1_out = np.asarray(a1_net.outputs(PINNED_OBS[None]), dtype=float)
        assert np.allclose(v2_out, direct_out)
        assert not np.allclose(v2_out, a1_out), f'{mode} outputs match Assignment-1 file'


@pytest.mark.skipif(not V2_JSON.exists() or not (CONFIG / 'navigation_v2.yaml').exists(),
                    reason='v2.json or navigation_v2.yaml missing')
def test_navigation_v2_yaml_shas_match_v2_json(share_config):
    import csv

    mapping = policies.load_v2_config()
    v2 = json.loads(V2_JSON.read_text())
    shipped_sha = {}
    if SHIPPED_CSV.exists():
        for row in csv.DictReader(SHIPPED_CSV.open()):
            if row['arenas'] == 'validation' and float(row['capture']) == 0.5:
                shipped_sha[(row['algorithm'], row['backend'])] = row['sha']
    for mode, spec in mapping.items():
        key = f"{spec['algorithm']}/{spec['backend']}"
        entry = v2[key]
        path = CONFIG / spec['weight']
        assert path.is_file(), f'missing mapped weight {path}'
        digest = file_sha(path)
        assert digest == entry['sha'], f'{mode}: {digest} != {entry["sha"]}'
        if entry.get('shipped') or spec.get('shipped') in (True, 'True', 'true'):
            assert digest == shipped_sha[(spec['algorithm'], spec['backend'])]
