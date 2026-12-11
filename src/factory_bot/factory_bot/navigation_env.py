"""The planner-free navigation task: observation contract, actions and the arena simulator.

This follows the course's Lab 7-9 interface (arc_rl/nav_core.py). A policy gets no route and no
map. Every 0.1 s it sees 29 numbers and chooses the robot's speed and turn rate:
    24 beams      minimum range in each 15-degree sector around the laser (0.10 m ahead of the
                  centre), sector 0 starting at -pi, clipped to 0.12-12 m and scaled to 0-1 over
                  0.12-4 m (the course scales over 12 m; see BEAM_SCALE)
    goal          distance (clipped at 20 m, scaled to 0-1), sine and cosine of its bearing
    velocity      measured forward speed / 0.5 m/s and turn rate / 1.8 rad/s
In the factory the 24 beams combine the three lidars with the zone beams: rays cast against the
restricted-zone rectangles, so a zone looks like a wall to the policy (the lidar cannot see it).

Actions use the course's scale_action (forward up to 0.5 m/s, reverse down to -0.125 m/s, turning
up to 1.8 rad/s), then the fleet's limits: the cruise speed (0.25 m/s), slowing down within 0.5 m
of the goal, and 1.5 rad/s. The same limits apply in the simulator and on the robot.

ArenaEpisodes is the reference simulator (vectorised NumPy). The C and Rust libraries implement
the same step in the same order, so their environments can be checked against it."""
import math

import numpy as np

from factory_bot import navigation_arenas as arenas

N_BEAMS, RAYS_PER_BEAM = 24, 3
LIDAR_MIN, LIDAR_MAX = 0.12, 12.0
# Beams are scaled to 0-1 over LIDAR_MIN..BEAM_SCALE in the observation. The course scales over the
# whole 12 m lidar range, which leaves a nearby obstacle at a few hundredths; with 4 m the same
# PPO budget reached 153 instead of 119 of 200 validation episodes and collided less than half as often.
BEAM_SCALE = 4.0
MAX_GOAL_DISTANCE = 20.0
V_MAX, V_REVERSE, W_MAX = 0.5, 0.125, 1.8          # course scale_action (robot limits)
FLEET_SPEED, FLEET_TURN, SLOW_RADIUS = 0.25, 1.5, 0.5   # planning.yaml controller settings
GOAL_TOLERANCE = 0.10
CONTROL_PERIOD = 0.1
MAX_STEPS = 600
LASER_X = 0.10
ROBOT_RADIUS = arenas.ROBOT_RADIUS
OBS_SIZE = N_BEAMS + 5

# The course's Lab 7 discrete actions (teaching/deep_q.py): forward, forward-left, forward-right,
# turn left, turn right, slow reverse, as normalised (forward, turn) pairs.
DQN_ACTIONS = np.array([[.6, 0.], [.3, .5], [.3, -.5], [0., .7], [0., -.7], [-.4, 0.]])

SECTOR = 2 * math.pi / N_BEAMS
RAY_ANGLES = np.array([-math.pi + (i + (k + .5) / RAYS_PER_BEAM) * SECTOR
                       for i in range(N_BEAMS) for k in range(RAYS_PER_BEAM)])
BEAM_CENTRES = -math.pi + (np.arange(N_BEAMS) + .5) * SECTOR     # direction of each beam's sector
OBS_LOW = np.array([0.] * N_BEAMS + [0., -1., -1., -1., -1.], dtype=np.float32)
OBS_HIGH = np.ones(OBS_SIZE, dtype=np.float32)


def wrap(angle):
    return np.arctan2(np.sin(angle), np.cos(angle))


def scale_action(action, distance, speed=FLEET_SPEED, turn=FLEET_TURN):
    """Normalised (forward, turn) actions in [-1, 1] -> (v, w) commands, rows for many robots.
    `distance` to the goal sets the near-goal slowdown; `speed` may be lowered further (slow
    zones, obstacles close in front)."""
    a = np.clip(np.asarray(action, dtype=float).reshape(-1, 2), -1., 1.)
    v = np.where(a[:, 0] >= 0., a[:, 0] * V_MAX, a[:, 0] * V_REVERSE)
    w = a[:, 1] * W_MAX
    cap = np.asarray(speed, dtype=float) * np.clip(np.asarray(distance, dtype=float) / SLOW_RADIUS, .25, 1.)
    v = np.clip(v, -np.minimum(V_REVERSE, cap), cap)
    return v, np.clip(w, -turn, turn)


def observation(beams, distance, bearing, v, w):
    """The 29-number observation, rows for many robots (course build_observation)."""
    beams = (np.clip(np.asarray(beams, dtype=float), LIDAR_MIN, BEAM_SCALE) - LIDAR_MIN) / (BEAM_SCALE - LIDAR_MIN)
    beams = beams.reshape(-1, N_BEAMS)
    rest = np.stack((np.minimum(distance, MAX_GOAL_DISTANCE) / MAX_GOAL_DISTANCE, np.sin(bearing),
                     np.cos(bearing), np.asarray(v) / V_MAX, np.asarray(w) / W_MAX), axis=-1).reshape(-1, 5)
    return np.concatenate((beams, rest), axis=1).astype(np.float32)


def decode(obs):
    """Back from observations to (beams m, goal distance m, bearing, v, w); the distance is only
    exact below 20 m."""
    obs = np.asarray(obs, dtype=float).reshape(-1, OBS_SIZE)
    beams = obs[:, :N_BEAMS] * (BEAM_SCALE - LIDAR_MIN) + LIDAR_MIN
    return (beams, obs[:, N_BEAMS] * MAX_GOAL_DISTANCE, np.arctan2(obs[:, N_BEAMS + 1], obs[:, N_BEAMS + 2]),
            obs[:, N_BEAMS + 3] * V_MAX, obs[:, N_BEAMS + 4] * W_MAX)


def capture_action(bearing):
    """Goal-capture rule: turn to face the goal; creep forward only when roughly aligned."""
    turn = float(np.clip(2. * bearing / W_MAX, -1., 1.))
    forward = float(math.cos(bearing)) if abs(bearing) < 0.6 else 0.
    return np.array([forward, turn], dtype=float)


# ------------------------------------------------------------------ geometry (vectorised)

def cast(ox, oy, heading, segments, segment_mask, circles, circle_mask, angles=RAY_ANGLES):
    """Ranges along `angles` (relative to heading; default the observation's rays) from origins
    (N,) against segments (N, S, 4) and circles (N, C, 3); inf where nothing is hit. Masks mark the
    real (non-padding) entries."""
    angle = heading[:, None] + np.asarray(angles)[None, :]
    dx, dy = np.cos(angle)[:, :, None], np.sin(angle)[:, :, None]        # (N, R, 1)
    best = np.full(angle.shape, np.inf)
    if segments.shape[1]:
        x1, y1 = segments[:, None, :, 0], segments[:, None, :, 1]
        ex, ey = segments[:, None, :, 2] - x1, segments[:, None, :, 3] - y1
        qx, qy = x1 - ox[:, None, None], y1 - oy[:, None, None]
        denom = dx * ey - dy * ex
        ok = segment_mask[:, None, :] & (np.abs(denom) > 1e-12)
        safe = np.where(ok, denom, 1.)
        t = (qx * ey - qy * ex) / safe
        u = (qx * dy - qy * dx) / safe
        hit = ok & (t > 0.) & (u >= 0.) & (u <= 1.)
        best = np.minimum(best, np.where(hit, t, np.inf).min(axis=2))
    if circles.shape[1]:
        fx, fy = circles[:, None, :, 0] - ox[:, None, None], circles[:, None, :, 1] - oy[:, None, None]
        r = circles[:, None, :, 2]
        along = fx * dx + fy * dy
        gap = r * r - (fx * fx + fy * fy - along * along)
        t = along - np.sqrt(np.maximum(gap, 0.))
        hit = circle_mask[:, None, :] & (gap >= 0.) & (t > 0.)
        best = np.minimum(best, np.where(hit, t, np.inf).min(axis=2))
    return best


def beams_from_rays(ranges):
    """Minimum over each sector's rays, clipped to the lidar range (no hit = LIDAR_MAX)."""
    beams = np.asarray(ranges).reshape(-1, N_BEAMS, RAYS_PER_BEAM).min(axis=2)
    return np.clip(np.where(np.isfinite(beams), beams, LIDAR_MAX), LIDAR_MIN, LIDAR_MAX)


def segment_distance(px, py, segments, mask):
    """Distance from points (N,) to every segment (N, S, 4); inf on padding."""
    x1, y1 = segments[..., 0], segments[..., 1]
    ex, ey = segments[..., 2] - x1, segments[..., 3] - y1
    length = ex * ex + ey * ey
    t = np.clip(((px[:, None] - x1) * ex + (py[:, None] - y1) * ey) / np.where(length > 0., length, 1.), 0., 1.)
    d = np.hypot(px[:, None] - (x1 + t * ex), py[:, None] - (y1 + t * ey))
    return np.where(mask, d, np.inf)


def mover_positions(movers, phase):
    """Walkers go back and forth between their two end points; phase in [0, 2)."""
    tri = np.where(phase < 1., phase, 2. - phase)
    return movers[..., 0] + (movers[..., 2] - movers[..., 0]) * tri, movers[..., 1] + (movers[..., 3] - movers[..., 1]) * tri


# ------------------------------------------------------------------ the simulator

class ArenaEpisodes:
    """Vectorised episodes in the packed arenas: kinematic differential drive (course FastNavEnv
    step), 24-beam lidar, moving walkers, the course's dense progress reward. One step = 0.1 s.

    Step order (the native libraries follow it exactly):
      1. d0 = distance to goal; (v, w) = scale_action(action, d0)
      2. x += v cos(theta) dt, y += v sin(theta) dt, theta = wrap(theta + w dt)
      3. walker phases advance by speed dt / length (wrapping at 2); steps += 1
      4. collision: robot centre closer than 0.25 m to a wall or zone edge, or touching a
         pillar or walker; reached: within 0.10 m of the goal without a collision
      5. reward = 3 (d0 - d1) - 0.01 - 0.15 max(0, 0.5 - min beam) - 0.005 |w|
                  + 60 reached - 60 collision
      6. terminated = reached or collision; truncated after 600 steps (60 s)
    Reset draws, in order: arena, start/goal pair, heading, the two walker phases."""

    def __init__(self, count, seed, seeds=arenas.TRAIN_SEEDS):
        self.arenas = arenas.packed(tuple(seeds))
        self.count = count
        self.rng = np.random.default_rng(seed)
        self.arena = np.zeros(count, dtype=np.int64)
        self.pose = np.zeros((count, 3))
        self.goal = np.zeros((count, 2))
        self.velocity = np.zeros((count, 2))
        self.phase = np.zeros((count, arenas.MAX_MOVERS))
        self.steps = np.zeros(count, dtype=np.int64)
        self.reset(np.ones(count, dtype=bool))

    def reset(self, mask):
        a = self.arenas
        for i in np.flatnonzero(mask):
            arena = int(self.rng.random() * len(a['seeds']))
            pair = int(self.rng.random() * arenas.PAIRS)
            heading = -math.pi + 2 * math.pi * self.rng.random()
            phases = [2. * self.rng.random() for _ in range(arenas.MAX_MOVERS)]
            self.place(i, arena, pair, heading, phases)

    def place(self, i, arena, pair, heading, phases):
        sx, sy, gx, gy = self.arenas['pairs'][arena, pair]
        self.arena[i] = arena
        self.pose[i] = sx, sy, heading
        self.goal[i] = gx, gy
        self.velocity[i] = 0., 0.
        self.phase[i] = phases
        self.steps[i] = 0

    def set_state(self, i, arena, pose, goal, velocity, phases, steps):
        """An arbitrary state, for checking the native environments against this one."""
        self.arena[i], self.pose[i], self.goal[i] = arena, pose, goal
        self.velocity[i], self.phase[i], self.steps[i] = velocity, phases, steps

    # --- world at the current time
    def _world(self, idx=slice(None)):
        a, k = self.arenas, self.arena[idx]
        segments, kinds = a['segments'][k], a['kinds'][k]
        segment_mask = np.arange(arenas.MAX_SEGMENTS)[None, :] < a['segment_count'][k][:, None]
        movers = a['movers'][k]
        mx, my = mover_positions(movers, self.phase[idx])
        circles = np.concatenate((a['circles'][k], np.stack((mx, my, movers[..., 4]), axis=-1)), axis=1)
        circle_mask = np.concatenate((np.arange(arenas.MAX_CIRCLES)[None, :] < a['circle_count'][k][:, None],
                                      np.arange(arenas.MAX_MOVERS)[None, :] < a['mover_count'][k][:, None]), axis=1)
        return segments, kinds, segment_mask, circles, circle_mask

    def beams(self):
        segments, _, segment_mask, circles, circle_mask = self._world()
        x, y, th = self.pose.T
        rays = cast(x + LASER_X * np.cos(th), y + LASER_X * np.sin(th), th, segments, segment_mask,
                    circles, circle_mask)
        return beams_from_rays(rays)

    def goal_relative(self):
        dx, dy = self.goal[:, 0] - self.pose[:, 0], self.goal[:, 1] - self.pose[:, 1]
        return np.hypot(dx, dy), wrap(np.arctan2(dy, dx) - self.pose[:, 2])

    def observation(self, beams=None):
        beams = self.beams() if beams is None else beams
        distance, bearing = self.goal_relative()
        return observation(beams, distance, bearing, self.velocity[:, 0], self.velocity[:, 1])

    def step(self, actions):
        """Normalised actions (N, 2) -> (observations, rewards, terminated, truncated, info)."""
        d0, _ = self.goal_relative()
        v, w = scale_action(actions, d0)
        x, y, th = self.pose.T
        x = x + v * np.cos(th) * CONTROL_PERIOD
        y = y + v * np.sin(th) * CONTROL_PERIOD
        th = np.arctan2(np.sin(th + w * CONTROL_PERIOD), np.cos(th + w * CONTROL_PERIOD))
        self.pose = np.stack((x, y, th), axis=1)
        self.velocity = np.stack((v, w), axis=1)
        movers = self.arenas['movers'][self.arena]
        length = np.hypot(movers[..., 2] - movers[..., 0], movers[..., 3] - movers[..., 1])
        phase = self.phase + movers[..., 5] * CONTROL_PERIOD / np.where(length > 0., length, 1.)
        self.phase = np.where(phase >= 2., phase - 2., phase)
        self.steps += 1

        segments, kinds, segment_mask, circles, circle_mask = self._world()
        wall = segment_distance(x, y, segments, segment_mask)
        zone_hit = (np.where(kinds == 1, wall, np.inf).min(axis=1) < ROBOT_RADIUS)
        circle_gap = np.hypot(x[:, None] - circles[..., 0], y[:, None] - circles[..., 1]) - circles[..., 2]
        circle_gap = np.where(circle_mask, circle_gap, np.inf)
        collision = (wall.min(axis=1) < ROBOT_RADIUS) | (circle_gap.min(axis=1) < ROBOT_RADIUS)
        d1, _ = self.goal_relative()
        reached = (d1 <= GOAL_TOLERANCE) & ~collision
        rays = cast(x + LASER_X * np.cos(th), y + LASER_X * np.sin(th), th, segments, segment_mask,
                    circles, circle_mask)
        beams = beams_from_rays(rays)
        nearest = beams.min(axis=1)
        reward = 3. * (d0 - d1) - .01 - .15 * np.maximum(0., .5 - nearest) - .005 * np.abs(w)
        reward = reward + 60. * reached - 60. * collision
        terminated = reached | collision
        truncated = ~terminated & (self.steps >= MAX_STEPS)
        info = dict(reached=reached, collision=collision, zone=zone_hit & collision)
        return self.observation(beams), reward, terminated, truncated, info


# ------------------------------------------------------------------ Gymnasium wrapper for SB3

def make_env_class():
    import gymnasium as gym
    from gymnasium import spaces

    class ArenaEnv(gym.Env):
        """One arena episode for Stable-Baselines3. discrete=True: the course's six DQN actions;
        otherwise the continuous (forward, turn) Box. Reaching the goal or colliding terminates;
        the 600-step limit truncates (SB3 then bootstraps)."""
        metadata = {}

        def __init__(self, discrete=False, seeds=arenas.TRAIN_SEEDS):
            self.discrete, self.seeds = discrete, tuple(seeds)
            self.observation_space = spaces.Box(OBS_LOW, OBS_HIGH, dtype=np.float32)
            self.action_space = (spaces.Discrete(len(DQN_ACTIONS)) if discrete
                                 else spaces.Box(-1., 1., shape=(2,), dtype=np.float32))
            self.episodes = None

        def reset(self, *, seed=None, options=None):
            super().reset(seed=seed)
            if self.episodes is None or seed is not None:
                self.episodes = ArenaEpisodes(1, int(self.np_random.integers(2**31)), self.seeds)
            else:
                self.episodes.reset(np.ones(1, dtype=bool))
            return self.episodes.observation()[0], {}

        def step(self, action):
            pair = DQN_ACTIONS[int(action)] if self.discrete else np.asarray(action, dtype=float)
            obs, reward, terminated, truncated, info = self.episodes.step(pair[None, :])
            return obs[0], float(reward[0]), bool(terminated[0]), bool(truncated[0]), \
                {k: bool(v[0]) for k, v in info.items()}

    return ArenaEnv


# ------------------------------------------------------------------ evaluation

def evaluation_episodes(seeds, per_arena=20):
    """A fixed list of (arena, pair, heading, phases): the same for every policy and backend.
    Even pairs have the straight line blocked."""
    out = []
    for a in range(len(seeds)):
        for k in range(per_arena):
            heading = -math.pi + 2 * math.pi * ((k * 0.6180339887 + a * 0.3819660113) % 1.)
            out.append((a, k, heading, [(k * 0.37) % 2., (k * 0.71 + .5) % 2.]))
    return out


def evaluate(policy, seeds=arenas.VALIDATION_SEEDS, per_arena=20, record=False, noise=0., delay=0, seed=0,
             capture=0., near_goal=False):
    """Run a policy (observations (N, 29) -> normalised actions (N, 2)) on fixed held-out episodes.
    Returns counts of reached / collisions (zone collisions separately) / timeouts and the mean time
    of the successful episodes; with record=True also every trajectory.

    A policy with `uses_position` (the Lab 9 hybrid) is also given the robots' current positions.
    One that reports `last_learned` / `last_handover` gets its hand-overs and the share of decisions
    made by its learned half counted, over the running episodes only.
    Lab 9's disturbed run: `noise` adds Gaussian noise of that standard deviation to every
    observation number and `delay` hands the policy the observation from that many steps earlier;
    positions given to a hybrid stay current, as in the lab.
    `capture` (metres, 0 = off) replaces the policy action near the goal; counted separately as
    `capture_fraction` and does not invent learned/hand-over keys for plain policies.
    `near_goal=True` adds `near_goal_timeouts` (timeouts ending within SLOW_RADIUS)."""
    episodes = evaluation_episodes(seeds, per_arena)
    env = ArenaEpisodes(len(episodes), 0, seeds)
    for i, (a, k, heading, phases) in enumerate(episodes):
        env.place(i, a, k, heading, phases)
    running = np.ones(len(episodes), dtype=bool)
    outcome = np.full(len(episodes), 'timeout', dtype=object)
    time_s = np.zeros(len(episodes))
    tracks = [[tuple(env.pose[i, :2])] for i in range(len(episodes))] if record else None
    uses_position = getattr(policy, 'uses_position', False)
    learned_steps, decisions, handovers = np.zeros(len(episodes)), np.zeros(len(episodes)), np.zeros(len(episodes))
    capture_steps, step_counts = np.zeros(len(episodes)), np.zeros(len(episodes))
    rng = np.random.default_rng(seed)
    obs = env.observation()
    history = [obs] * (delay + 1)
    for _ in range(MAX_STEPS):
        seen = history[0] + (rng.normal(0., noise, obs.shape).astype(np.float32) if noise else 0.)
        actions = policy(seen, env.pose[:, :2].copy()) if uses_position else policy(seen)
        actions = np.asarray(actions, dtype=float).reshape(-1, 2)
        if capture > 0:
            distance, bearing = env.goal_relative()
            take = distance < capture
            for i in np.flatnonzero(take):
                actions[i] = capture_action(float(bearing[i]))
            capture_steps[running & take] += 1
        step_counts[running] += 1
        if hasattr(policy, 'last_learned'):
            learned_steps[running] += policy.last_learned[running]
            handovers[running] += policy.last_handover[running]
            decisions[running] += 1
        obs, _, terminated, _, info = env.step(actions)
        history = history[1:] + [obs]
        if record:
            for i in np.flatnonzero(running):
                tracks[i].append(tuple(env.pose[i, :2]))
        newly = running & terminated
        outcome[newly & info['reached']] = 'reached'
        outcome[newly & info['collision'] & info['zone']] = 'zone'
        outcome[newly & info['collision'] & ~info['zone']] = 'collision'
        time_s[newly] = env.steps[newly] * CONTROL_PERIOD
        running &= ~terminated
        if not running.any():
            break
    reached = outcome == 'reached'
    blocked = np.array([k % 2 == 0 for _, k, _, _ in episodes])
    result = dict(episodes=len(episodes), reached=int(reached.sum()),
                  collisions=int((outcome == 'collision').sum()), zone=int((outcome == 'zone').sum()),
                  timeouts=int((outcome == 'timeout').sum()),
                  reached_blocked=int((reached & blocked).sum()), reached_open=int((reached & ~blocked).sum()),
                  mean_time_s=float(time_s[reached].mean()) if reached.any() else None)
    if near_goal:
        final_d, _ = env.goal_relative()
        result['near_goal_timeouts'] = int(((outcome == 'timeout') & (final_d < SLOW_RADIUS)).sum())
    if decisions.any():
        result.update(handovers=int(handovers.sum()), learned_fraction=float(learned_steps.sum() / decisions.sum()))
    if capture > 0:
        result['capture_fraction'] = float(capture_steps.sum() / max(1., step_counts.sum()))
    if record:
        result['tracks'], result['outcomes'], result['episodes_list'] = tracks, outcome.tolist(), episodes
    return result


# ------------------------------------------------------------------ runtime adapters (the robot)

def scan_beams(scans):
    """24 beams from real LaserScans. Each scan is (ranges, angle_min, angle_increment, range_min,
    range_max, mount_x, mount_yaw) with the mount in the robot frame; every valid return is moved to
    the laser at LASER_X and put in its 15-degree sector (course downsample_scan: minimum per
    sector). Sectors without a return read LIDAR_MAX."""
    beams = np.full(N_BEAMS, LIDAR_MAX)
    for ranges, angle_min, increment, range_min, range_max, mount_x, mount_yaw in scans:
        r = np.asarray(ranges, dtype=float)
        a = angle_min + np.arange(r.size) * increment + mount_yaw
        valid = np.isfinite(r) & (r > range_min) & (r < range_max)
        px, py = mount_x + r[valid] * np.cos(a[valid]) - LASER_X, r[valid] * np.sin(a[valid])
        sector = np.floor((np.arctan2(py, px) + math.pi) / SECTOR).astype(int) % N_BEAMS
        np.minimum.at(beams, sector, np.hypot(px, py))
    return np.clip(beams, LIDAR_MIN, LIDAR_MAX)


def zone_beams(pose, rectangles):
    """24 beams cast from the laser against restricted-zone rectangles (x_min, x_max, y_min, y_max)
    in the map frame. A rectangle that contains the laser is skipped, so a robot allowed inside a
    zone is not walled in. The lidar cannot see zones; these beams let the policy keep out."""
    x, y, th = pose
    ox, oy = x + LASER_X * math.cos(th), y + LASER_X * math.sin(th)
    segments = []
    for x0, x1, y0, y1 in rectangles:
        if x0 <= ox <= x1 and y0 <= oy <= y1:
            continue
        segments += [(x0, y0, x1, y0), (x1, y0, x1, y1), (x1, y1, x0, y1), (x0, y1, x0, y0)]
    if not segments:
        return np.full(N_BEAMS, LIDAR_MAX)
    segs = np.asarray(segments, dtype=float)[None]
    rays = cast(np.array([ox]), np.array([oy]), np.array([th]), segs, np.ones(segs.shape[:2], bool),
                np.zeros((1, 0, 3)), np.zeros((1, 0), bool))
    return beams_from_rays(rays)[0]
