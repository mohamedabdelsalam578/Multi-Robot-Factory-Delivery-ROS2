"""Dashboard-only access to existing navigation parameters; no motion commands."""
import time
from concurrent.futures import Future

from factory_bot.dashboard_state import ROBOT_NAMES

PLANNERS = (('A*', 'astar'), ('Dijkstra', 'dijkstra'), ('BFS', 'bfs'),
            ('Q-learning', 'qlearning'), ('Q-learning (C)', 'qlearning_c'),
            ('Q-learning (Rust)', 'qlearning_rust'))
CONTROLLERS = (('Pure pursuit', 'pure_pursuit'), ('PID', 'pid'),
               ('Reinforcement learning · Double DQN', 'double_dqn'),
               ('Reinforcement learning · Double DQN (C)', 'double_dqn_c'),
               ('Reinforcement learning · Double DQN (Rust)', 'double_dqn_rust'),
               ('Reinforcement learning · Double DQN (retrained, capture)', 'double_dqn_v2'),
               ('Reinforcement learning · Double DQN (C) (retrained, capture)', 'double_dqn_c_v2'),
               ('Reinforcement learning · Double DQN (Rust) (retrained, capture)', 'double_dqn_rust_v2'),
               ('Reinforcement learning · PPO', 'ppo'),
               ('Reinforcement learning · PPO (C)', 'ppo_c'),
               ('Reinforcement learning · PPO (Rust)', 'ppo_rust'),
               ('Reinforcement learning · PPO (retrained, capture)', 'ppo_v2'),
               ('Reinforcement learning · PPO (C) (retrained, capture)', 'ppo_c_v2'),
               ('Reinforcement learning · PPO (Rust) (retrained, capture)', 'ppo_rust_v2'),
               ('Swarm intelligence · PSO', 'pso'),
               ('Swarm intelligence · PSO (C)', 'pso_c'),
               ('Swarm intelligence · PSO (Rust)', 'pso_rust'),
               ('Classical · Gap following (Lab 9)', 'gap'),
               ('Hybrid · Gap following + Double DQN', 'hybrid_double_dqn'),
               ('Hybrid · Gap following + Double DQN (C)', 'hybrid_double_dqn_c'),
               ('Hybrid · Gap following + Double DQN (Rust)', 'hybrid_double_dqn_rust'),
               ('Hybrid · Gap following + PPO', 'hybrid_ppo'),
               ('Hybrid · Gap following + PPO (C)', 'hybrid_ppo_c'),
               ('Hybrid · Gap following + PPO (Rust)', 'hybrid_ppo_rust'),
               ('Hybrid · Gap following + PSO', 'hybrid_pso'),
               ('Hybrid · Gap following + PSO (C)', 'hybrid_pso_c'),
               ('Hybrid · Gap following + PSO (Rust)', 'hybrid_pso_rust'))


def navigation_targets(robots=ROBOT_NAMES):
    return {'/fleet_manager': ('algorithm',),
            **{f'/{r}/navigator': ('algorithm', 'controller') for r in robots}}


TARGETS = navigation_targets()
SETTINGS_TOPIC = '/dashboard/navigation_settings'


def navigation_request(algorithm, controller):
    if algorithm not in dict((value, label) for label, value in PLANNERS):
        raise ValueError('Choose A*, Dijkstra, BFS or Q-learning.')
    if controller not in dict((value, label) for label, value in CONTROLLERS):
        raise ValueError('Choose a navigation mode.')
    return {'algorithm': algorithm, 'controller': controller}


def display_option(value, options):
    if options is PLANNERS and value == 'none':   # goals of the planner-free modes have no route
        return 'No planner (learned mode)'
    return dict((key, label) for label, key in options).get(value, 'Unknown')


def settings_consensus(nodes):
    targets = {name: TARGETS[name] for name in nodes if name in TARGETS}
    def common(key):
        values = [nodes.get(target, {}).get(key) for target, names in targets.items() if key in names]
        return values[0] if values and values[0] is not None and len(set(values)) == 1 else None
    return {'algorithm': common('algorithm'), 'controller': common('controller')}


class NavigationSettingsClient:
    """Poll, apply and read back parameter services without blocking the ROS thread.

    Changes are atomic per node, not across all targets. Partial changes and
    uncertain timeouts remain visible; a request is never reported applied until
    every target node has acknowledged it and read-back matches the selection.
    Clients and parameter construction are injected to keep tests independent of ROS.
    """
    def __init__(self, state, clients, parameter, now=time.monotonic):
        self.state, self.clients, self.parameter, self.now = state, clients, parameter, now
        self.targets = navigation_targets(state.robots)
        self.nodes = {};self.ready = False;self.error = '';self.error_is_apply = False
        self.pending = None;self.requested = None;self.verifying = None
        self.next_poll = 0.;self.started = 0.

    def publish(self):
        self.state.update(SETTINGS_TOPIC, {'nodes': self.nodes, 'ready': self.ready,
            'applying': self.requested is not None or self.verifying is not None or
                        bool(self.pending and self.pending[0] == 'write'), 'error': self.error})

    def apply(self, payload):
        request = navigation_request(payload.get('algorithm'), payload.get('controller'))
        if self.requested or self.verifying or (self.pending and self.pending[0] == 'write'):
            raise ValueError('Navigation settings are already being applied.')
        if (not self.ready or self.targets != navigation_targets(self.state.robots) or
                not all(self.clients[n].services_are_ready() for n in self.targets)):
            self.ready = False
            self.error = 'Wait for the fleet manager and all navigators before applying settings.'
            self.publish();raise ValueError(self.error)
        self.requested = request;self.error = '';self.error_is_apply = False;self.publish()

    def begin_read(self):
        self.started = self.now()
        self.pending = ('read', {name: self.call(self.clients[name].get_parameters, list(keys))
                                 for name, keys in self.targets.items()})

    @staticmethod
    def call(method, values):
        try:return method(values)
        except Exception as error:
            future=Future();future.set_exception(error);return future

    def begin_write(self):
        request = self.requested;self.requested = None;self.verifying = request
        self.started = self.now()
        futures = {}
        # Controllers/default algorithms on each robot, then the fleet default.
        for name in [n for n in self.targets if n != '/fleet_manager'] + ['/fleet_manager']:
            values = [self.parameter(key, request[key]) for key in self.targets[name]]
            futures[name] = self.call(self.clients[name].set_parameters_atomically, values)
        self.pending = ('write', futures);self.publish()

    def tick(self):
        now = self.now()
        with self.state.lock:targets = navigation_targets(self.state.robots)
        if targets != self.targets and not (self.pending or self.requested or self.verifying):
            self.targets = targets;self.nodes = {};self.ready = False;self.next_poll = 0.
        if self.pending:
            mode, futures = self.pending
            if not all(f.done() for f in futures.values()):
                if now-self.started <= 5.:return
                for f in futures.values():
                    if not f.done():f.cancel()
                self.error_is_apply = mode == 'write' or self.verifying is not None
                self.pending = None;self.requested = None;self.verifying = None
                self.ready = False
                self.error = 'Parameter confirmation timed out. Defaults may be partially changed; waiting to read them again.'
                self.state.event('error', self.error);self.next_poll = now+1;self.publish();return
            self.pending = None
            failures = []
            if mode == 'write':
                for name, f in futures.items():
                    try:
                        result = f.result().result
                        if not result.successful:failures.append(name+': '+(result.reason or 'request rejected'))
                    except Exception as e:failures.append(name+': '+str(e))
                self.error = 'Some defaults may have changed. '+ '; '.join(failures) if failures else ''
                self.error_is_apply = bool(failures)
                self.begin_read();return
            nodes = {}
            for name, f in futures.items():
                try:
                    values = f.result().values
                    keys = self.targets[name]
                    if len(values) != len(keys) or any(v.type != 4 for v in values):
                        raise ValueError('expected declared string parameters')
                    nodes[name] = dict(zip(keys, (v.string_value for v in values)))
                except Exception as e:failures.append(name+': '+str(e))
            self.ready = not failures
            if failures:self.error = 'Unable to read navigation defaults. '+'; '.join(failures)
            else:
                self.nodes = nodes
                if not self.error_is_apply:self.error = ''
            if self.verifying:
                expected = self.verifying;self.verifying = None
                matches = not failures and all(nodes[name].get(key) == expected[key]
                    for name, keys in self.targets.items() for key in keys)
                if matches and not self.error:
                    self.state.event('settings', 'Navigation defaults confirmed: '+
                        display_option(expected['algorithm'], PLANNERS)+' / '+
                        display_option(expected['controller'], CONTROLLERS)+' · new route legs')
                else:
                    self.error = self.error or 'Read-back differs between nodes. Review defaults and retry.'
                    self.error_is_apply = True
                    self.state.event('error', self.error)
            self.next_poll = now+3;self.publish()
        if self.requested:
            if self.ready and all(self.clients[n].services_are_ready() for n in self.targets):
                self.begin_write()
            else:
                self.requested = None;self.ready = False
                self.error = 'A parameter service went offline; settings were not sent.';self.publish()
        elif self.pending is None and now >= self.next_poll:
            if all(self.clients[n].services_are_ready() for n in self.targets):self.begin_read()
            else:
                self.ready = False;self.publish();self.next_poll = now+1
