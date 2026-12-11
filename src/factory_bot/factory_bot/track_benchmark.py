"""track_benchmark: every navigation mode on every station-to-station trip of the factory, with a
kinematic robot (same start, same pose noise, the real speed and acceleration limits), plus one
picture for the report.
  ros2 run factory_bot track_benchmark
  ros2 run factory_bot track_benchmark --noise 0.05 --example TOOL_CRIB ASSEMBLY_A
  ros2 run factory_bot track_benchmark --controllers double_dqn ppo pso
  ros2 run factory_bot track_benchmark --controllers gap hybrid_ppo --out /tmp/lab9     # Lab 9 modes
Outputs in ~/factory_ws/results/: tracking_benchmark.csv, tracking_example.png

PID and Pure Pursuit follow the A* route. The planner-free modes (Double DQN, PPO, PSO and their C
and Rust versions) get no route: like the navigator they see 24 beams (map walls ray-cast from the
laser, combined with the zone beams) plus the goal's distance and bearing, and the navigator's
front proximity stop and speed limits apply. The factory map is never used in training, so this is
a transfer test. The map is static: no forklift, workers or pallets.
"""
import argparse
import csv
import itertools
import math
import os
import statistics

import numpy as np
import yaml

from factory_bot import navigation_env as env
from factory_bot.controllers import make_follower
from factory_bot.navigation_policies import POLICY_MODES, MaplessFollower
from factory_bot.planners import path_to_world, plan
from factory_bot.planning_grid import PlanningGrid
from factory_bot.show_grid import grid_image, share_dir
from factory_bot.track_sim import A_MAX, ALPHA_MAX, V_MAX, W_MAX, cross_track, evaluate, jitter, min_clearance

CONTROLLERS = ("pid", "pure_pursuit", "double_dqn", "ppo", "pso", "double_dqn_c", "ppo_c", "pso_c",
               "double_dqn_rust", "ppo_rust", "pso_rust")
COLOURS = {"pid": (220, 40, 40), "pure_pursuit": (20, 160, 60), "double_dqn": (150, 60, 200),
           "ppo": (240, 140, 0), "pso": (0, 160, 190), "double_dqn_c": (90, 30, 130),
           "ppo_c": (160, 90, 0), "pso_c": (0, 100, 120), "double_dqn_rust": (200, 120, 230),
           "ppo_rust": (250, 190, 90), "pso_rust": (90, 210, 230), "gap": (110, 110, 110)}
NAMES = {"pid": "PID", "pure_pursuit": "Pure Pursuit", "double_dqn": "Double DQN", "ppo": "PPO", "pso": "PSO",
         "double_dqn_c": "Double DQN (C)", "ppo_c": "PPO (C)", "pso_c": "PSO (C)",
         "double_dqn_rust": "Double DQN (Rust)", "ppo_rust": "PPO (Rust)", "pso_rust": "PSO (Rust)",
         "gap": "Gap following"}
# Lab 9 modes: gap following alone and gap following + each policy (not in the default run; select
# them with --controllers, e.g. --controllers gap hybrid_ppo)
LAB9 = ("gap",) + tuple(f"hybrid_{mode}" for mode in CONTROLLERS[2:])
for _mode in CONTROLLERS[2:]:
    COLOURS[f"hybrid_{_mode}"] = tuple(int(c * .6) for c in COLOURS[_mode])
    NAMES[f"hybrid_{_mode}"] = f"Gap + {NAMES[_mode]}"
RAY_STEPS = np.arange(0.025, env.LIDAR_MAX, 0.025)
FRONT = slice(10, 14)                 # beam sectors covering -30..+30 degrees
STOP_DISTANCE, SLOW_DISTANCE, SLOW_SPEED = 0.35, 0.80, 0.15     # navigator defaults
TIMEOUT = 240.0                       # navigator mapless_timeout
BODY_RADIUS = 0.234                   # half the robot's diagonal (track_sim.min_clearance)


def grid_beams(grid, pose):
    """The observation's 24 lidar beams ray-cast on the map walls from the laser, with the
    simulator's rays (three per sector)."""
    x, y, th = pose
    ox, oy = x + env.LASER_X * math.cos(th), y + env.LASER_X * math.sin(th)
    angles = th + env.RAY_ANGLES
    xs = ox + RAY_STEPS[:, None] * np.cos(angles)
    ys = oy + RAY_STEPS[:, None] * np.sin(angles)
    cols = np.floor((xs - grid.origin[0]) / grid.res).astype(int)
    rows = np.floor((ys - grid.origin[1]) / grid.res).astype(int)
    inside = (rows >= 0) & (rows < grid.height) & (cols >= 0) & (cols < grid.width)
    hit = ~inside
    hit[inside] = grid.occupied[rows[inside], cols[inside]]
    ranges = np.where(hit.any(axis=0), RAY_STEPS[hit.argmax(axis=0)], np.inf)
    return env.beams_from_rays(ranges[None])[0]


def body_gap(grid, x, y):
    """Gap between the robot's body circle and the nearest wall cell within reach (negative =
    overlap); 1.0 when no wall is near."""
    row, col = grid.world_to_cell(x, y)
    reach = int(math.ceil((BODY_RADIUS + 0.1) / grid.res))
    r0, r1 = max(0, row - reach), min(grid.height, row + reach + 1)
    c0, c1 = max(0, col - reach), min(grid.width, col + reach + 1)
    rows, cols = np.nonzero(grid.occupied[r0:r1, c0:c1])
    if not rows.size:
        return 1.0
    cx = grid.origin[0] + (cols + c0 + .5) * grid.res
    cy = grid.origin[1] + (rows + r0 + .5) * grid.res
    d = np.hypot(np.maximum(np.abs(cx - x) - grid.res / 2, 0), np.maximum(np.abs(cy - y) - grid.res / 2, 0))
    return float(d.min()) - BODY_RADIUS


def zone_cells(grid, zones, allow):
    """Cells of the zones this trip may not enter (raw rectangles, not inflated)."""
    mask = np.zeros(grid.occupied.shape, dtype=bool)
    for (x0, x1, y0, y1), rule in zones:
        if rule == "forbidden" or not allow:
            mask |= grid.rect_mask(x0, x1, y0, y1)
    return mask


def run_mapless(grid, zones, mode, settings, start, goal, allow, noise=0.0, seed=1, dt=0.05,
                capture=None):
    """A planner-free mode driven like the navigator drives it (drive_mapless), the map standing in
    for the lidar. Returns the metrics and the trajectory."""
    rng = np.random.default_rng(seed)
    follower = MaplessFollower(mode, settings, capture=capture)
    follower.set_goal(start, goal)
    rects = [rect for rect, rule in zones if rule == "forbidden" or not allow]
    banned = zone_cells(grid, zones, allow)
    x, y, yaw = start
    v = w = 0.0
    traj, cmds, outcome, zone_s, beams = [(x, y, yaw)], [], "timeout", 0.0, None
    for k in range(int(TIMEOUT / dt)):
        seen = ((x + rng.normal(0, noise), y + rng.normal(0, noise), yaw + rng.normal(0, noise))
                if noise else (x, y, yaw))
        if k % 2 == 0:                                         # the policy decides every 0.1 s
            lidar = grid_beams(grid, seen)
            beams = np.minimum(lidar, env.zone_beams(seen, rects))
        front = float(lidar[FRONT].min())
        limit = None
        if front < SLOW_DISTANCE:
            limit = 0.08 + max(0., (front - STOP_DISTANCE) / (SLOW_DISTANCE - STOP_DISTANCE)) * (follower.speed - 0.08)
        row, col = grid.world_to_cell(x, y)
        if grid.in_bounds(row, col) and grid.slow[row, col]:
            limit = SLOW_SPEED if limit is None else min(limit, SLOW_SPEED)
        v_cmd, w_cmd, done = follower.step(seen, beams, (v, w), k * dt, limit)
        if done:
            outcome = "reached"
            break
        if v_cmd > 0. and front < STOP_DISTANCE:              # the navigator's proximity stop
            v_cmd = 0.
        v += max(-A_MAX * dt, min(A_MAX * dt, v_cmd - v))
        w += max(-ALPHA_MAX * dt, min(ALPHA_MAX * dt, w_cmd - w))
        v, w = max(-V_MAX, min(V_MAX, v)), max(-W_MAX, min(W_MAX, w))
        x += v * math.cos(yaw) * dt
        y += v * math.sin(yaw) * dt
        yaw = math.atan2(math.sin(yaw + w * dt), math.cos(yaw + w * dt))
        traj.append((x, y, yaw))
        cmds.append((v, w))
        row, col = grid.world_to_cell(x, y)
        if grid.in_bounds(row, col) and banned[row, col]:
            zone_s += dt
        if body_gap(grid, x, y) < 0.:
            outcome = "collision"
            break
    traj = np.array(traj)
    return {"reached": outcome == "reached", "outcome": outcome, "time_s": round(len(cmds) * dt, 2),
            "goal_error_m": round(math.dist(traj[-1, :2], goal), 3),
            "driven_m": round(float(np.sum(np.hypot(*np.diff(traj[:, :2], axis=0).T))), 2),
            "zone_s": round(zone_s, 2), "min_clearance_m": round(min_clearance(grid, traj), 3),
            "jitter": round(jitter(np.array(cmds) if cmds else np.zeros((0, 2))), 4), "_trajectory": traj}


def run_all(grid, zones, stations, settings, noise, controllers=CONTROLLERS):
    rows, examples = [], {}
    for a, b in itertools.combinations(stations, 2):
        allow = "QC_LAB" in (a, b)
        route = plan(grid, stations[a][:2], stations[b][:2], "astar", allow_restricted=allow)
        if not route.success:
            print(f"  {a} -> {b}: no route ({route.reason})")
            continue
        path = path_to_world(grid, route.path)
        start = (path[0][0], path[0][1], stations[a][2])          # face the station's direction
        for name in controllers:
            if name in POLICY_MODES:
                m = run_mapless(grid, zones, name, settings, start, path[-1], allow, noise)
            else:
                m = evaluate(grid, make_follower(name, settings), path, start, pose_noise=noise, seed=1)
                traj = m["_trajectory"]
                m.update(outcome="reached" if m["reached"] else "timeout", zone_s=0.0,
                         driven_m=round(float(np.sum(np.hypot(*np.diff(traj[:, :2], axis=0).T))), 2))
            ct = cross_track(path, m["_trajectory"])            # distance from the A* route, for comparison
            m.update(cross_track_mean_m=round(float(ct.mean()), 3), cross_track_max_m=round(float(ct.max()), 3))
            examples[(a, b, name)] = (path, m.pop("_trajectory"))
            rows.append({"from": a, "to": b, "controller": name, "path_m": round(route.length_m, 2),
                         **{k: m[k] for k in ("reached", "outcome", "time_s", "goal_error_m", "driven_m",
                                              "cross_track_mean_m", "cross_track_max_m", "min_clearance_m",
                                              "zone_s", "jitter")}})
        print(f"  {a} -> {b} done", flush=True)
    return rows, examples


def summary(rows, controllers=CONTROLLERS):
    print(f"\n{'controller':16s} {'reached':>8s} {'coll.':>5s} {'t/o':>4s} {'time s':>7s} {'driven/A*':>10s} "
          f"{'off A* m':>9s} {'min clear m':>12s} {'zone s':>7s}")
    for name in controllers:
        mine = [r for r in rows if r["controller"] == name]
        done = [r for r in mine if r["reached"]] or mine
        mean = lambda k, rs=done: statistics.mean(r[k] for r in rs)     # noqa: E731
        print(f"{name:16s} {sum(r['reached'] for r in mine):3d}/{len(mine):<4d} "
              f"{sum(r['outcome'] == 'collision' for r in mine):5d} {sum(r['outcome'] == 'timeout' for r in mine):4d} "
              f"{mean('time_s'):7.1f} {statistics.mean(r['driven_m'] / r['path_m'] for r in done):10.2f} "
              f"{mean('cross_track_mean_m'):9.3f} {min(r['min_clearance_m'] for r in mine):12.3f} "
              f"{sum(r['zone_s'] for r in mine):7.1f}")
    print("(time, driven/A* and off-A* are means over the reached trips; 'min clear' = closest any trip came, "
          "negative = touched a wall; 'zone s' = total time inside zones the trip may not enter)")


def draw_example(grid, examples, a, b, out, controllers=CONTROLLERS):
    """Left: the whole trip. Right: a 2.5 m close-up where the modes differ most."""
    os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
    import pygame
    pygame.init()
    font = pygame.font.SysFont(None, 22)
    size = 520                                                # each panel is size x size pixels
    img = grid_image(grid)
    path = examples[(a, b, controllers[0])][0]
    trajs = {n: examples[(a, b, n)][1] for n in controllers}

    def panel(x0, y0, span):
        """Draw the square of the map with lower-left corner (x0, y0) and side `span` metres."""
        c0, r0 = int((x0 - grid.origin[0]) / grid.res), int((y0 - grid.origin[1]) / grid.res)
        n = int(span / grid.res)
        crop = np.full((n, n, 3), 150, dtype=np.uint8)        # grey outside the map
        rs, cs = slice(max(r0, 0), min(r0 + n, grid.height)), slice(max(c0, 0), min(c0 + n, grid.width))
        crop[rs.start - r0:rs.stop - r0, cs.start - c0:cs.stop - c0] = img[rs, cs]
        surf = pygame.transform.scale(pygame.surfarray.make_surface(crop[::-1].transpose(1, 0, 2)), (size, size))
        k = size / span
        to_px = lambda x, y: ((x - x0) * k, size - (y - y0) * k)          # noqa: E731
        pygame.draw.lines(surf, (40, 70, 230), False, [to_px(*p) for p in path], 2)
        for name, traj in trajs.items():
            if len(traj) > 1:
                pygame.draw.lines(surf, COLOURS[name], False, [to_px(x, y) for x, y, _ in traj], 2)
        return surf

    whole = max(grid.width, grid.height) * grid.res
    first = trajs[controllers[0]]
    m = min(len(t) for t in trajs.values())
    spread = np.max([np.linalg.norm(t[:m, :2] - first[:m, :2], axis=1) for t in trajs.values()], axis=0)
    cx, cy = first[int(np.argmax(spread)), :2]                       # where they differ most
    sheet = pygame.Surface((2 * size + 10, size + 64))
    sheet.fill((255, 255, 255))
    sheet.blit(panel(grid.origin[0], grid.origin[1], whole), (0, 0))
    sheet.blit(panel(cx - 1.25, cy - 1.25, 2.5), (size + 10, 0))
    sheet.blit(font.render(f"{a} -> {b}: blue line = A* route (planner-free modes do not get it)", True,
                           (0, 0, 0)), (6, size + 10))
    x = 6
    for name in controllers:                                          # colour key
        label = font.render(NAMES[name], True, COLOURS[name])
        sheet.blit(label, (x, size + 36))
        x += label.get_width() + 18
    pygame.image.save(sheet, out)


def main():
    share = share_dir()
    ap = argparse.ArgumentParser(description="Compare the navigation modes on the factory trips")
    ap.add_argument("--map", default=os.path.join(share, "maps", "factory_map.yaml"))
    ap.add_argument("--noise", type=float, default=0.02, help="pose noise in m (ICP is ~0.02-0.05)")
    ap.add_argument("--example", nargs=2, default=["STORES", "ASSEMBLY_B"], metavar=("FROM", "TO"))
    ap.add_argument("--controllers", nargs="+", choices=CONTROLLERS + LAB9, default=list(CONTROLLERS))
    ap.add_argument("--out", default=os.path.expanduser("~/factory_ws/results"))
    a = ap.parse_args()
    controllers = tuple(a.controllers)

    planning = os.path.join(share, "config", "planning.yaml")
    zones_yaml = os.path.join(share, "config", "zones.yaml")
    grid = PlanningGrid.from_files(a.map, planning, zones_yaml)
    with open(planning) as f:
        settings = (yaml.safe_load(f) or {}).get("controller", {})
    with open(os.path.join(share, "config", "stations.yaml")) as f:
        stations = {n: (s["x"], s["y"], s["yaw"]) for n, s in yaml.safe_load(f)["stations"].items()}
    with open(zones_yaml) as f:
        zones = [((z["x_min"], z["x_max"], z["y_min"], z["y_max"]), z["rule"])
                 for z in yaml.safe_load(f)["zones"].values() if z["rule"] in ("forbidden", "authorized_only")]
    print(f"driving {len(stations) * (len(stations) - 1) // 2} station-to-station trips with "
          f"{', '.join(NAMES[n] for n in controllers)} (pose noise {a.noise} m) ...")

    rows, examples = run_all(grid, zones, stations, settings, a.noise, controllers)
    os.makedirs(a.out, exist_ok=True)
    csv_path = os.path.join(a.out, "tracking_benchmark.csv")
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    summary(rows, controllers)
    png = os.path.join(a.out, "tracking_example.png")
    draw_example(grid, examples, *a.example, png, controllers)
    print(f"\nCSV:     {csv_path}\npicture: {png}")


if __name__ == "__main__":
    main()
