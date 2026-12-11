# Navigation modes and mapping backends

## Build and run

Build and start the demo from the Ubuntu ROS 2 Jazzy VM.

```bash
cd ~/factory_ws
source /opt/ros/jazzy/setup.bash
colcon build --symlink-install --packages-up-to factory_bot --cmake-args -DCMAKE_BUILD_TYPE=Release
./run.sh gui:=false movers:=false
```

Wait for the dashboard to show verified navigation and both robots online. Use `movers:=true` for a follow-up test with the forklift and workers enabled.

## Test navigation from the dashboard

1. Open **Navigation settings**. Leave **Global router** on **A\*** for the first comparison.
2. Select **Normal · Pure pursuit**, apply and wait for both robots to confirm the defaults. Dispatch **TOOL_CRIB → ASSEMBLY_B**.
3. Wait until the fleet finishes the delivery and returns home. Repeat the same delivery with **Reinforcement learning · Double DQN**, **Reinforcement learning · PPO** and **Swarm intelligence · PSO**. The active route panel shows the mode each leg is using; for the three planner-free modes the router shows **No planner (learned mode)**. Settings take effect on new legs.
4. Compare the path, stops, travel time and delivery outcome. Completed deliveries appear in `results/jobs.csv`. For reproducible runs, start from the same map, robot poses, traffic settings and obstacle settings.

## Two kinds of navigation

| | Normal (classical) | Planner-free (Double DQN, PPO, PSO) |
| --- | --- | --- |
| Which way? | A\*, Dijkstra or BFS plan a route on the map | nobody: there is no route |
| How to steer? | Pure Pursuit or PID follow the route | the policy chooses speed and turn rate itself, every 0.1 s |
| What it sees | the route and the robot's pose | 24 lidar beams, the goal's distance and bearing, its own speed |
| Map use | route planning, ICP, zones in the grid | ICP (to know where the goal is) and the zone rectangles (zone beams) |
| Obstacles | stop, wait, replan, back up | the policy steers round them; the navigator's lidar proximity stop stays |

This follows the course's Labs 7-9: DQN and PPO policies that map the laser and the goal straight to velocity commands, trained in random arenas, scored on held-out layouts, and then transferred to Gazebo. The classical modes stay: Coursework 1 asks for A\* and a PID / Pure Pursuit comparison, and they are the baseline the planner-free modes are compared against, as Nav2 is in Lab 9.

### What a planner-free policy sees and does

Every 0.1 s (`navigation_env.py`, the course's 29-number contract):

- **24 beams:** the minimum range in each 15° sector around the mapping laser (0.10 m ahead of the robot's centre), sector 0 starting at -π. The navigator moves every return of the 360° mapping lidar, the low front lidar and the rear lidar to the mapping laser before taking sector minima (`scan_beams`).
- **Zone beams:** the lidar cannot see the restricted zones, so rays are also cast from the laser against the zone rectangles in `zones.yaml` (`zone_beams`) and combined with the lidar beams by minimum. A zone looks like a wall to the policy. QC_LAB is left out when the trip starts or ends there (`restricted_access`); HAZARD_PRESS never is.
- **Goal:** distance (clipped at 20 m) and the sine and cosine of its bearing.
- **Velocity:** measured forward speed / 0.5 m/s and turn rate / 1.8 rad/s, from odometry.

Beams are clipped to the lidar's 0.12-12 m and scaled to 0-1 over **0.12-4 m**. The course scales over the whole 12 m, which leaves a nearby obstacle at a few hundredths; with 4 m the same PPO budget reached 153 instead of 119 of 200 validation episodes and collided less than half as often (see the experiments below).

Actions use the course's `scale_action` (forward up to 0.5 m/s, reverse down to -0.125 m/s, turning up to 1.8 rad/s) and then the fleet's limits from `planning.yaml`: cruise speed 0.25 m/s, slowing to a quarter within 0.5 m of the goal, 1.5 rad/s. The same limits apply in training and on the robot.

On the robot (`navigator.drive_mapless`) each decision is held for two 20 Hz cycles. The navigator keeps the conservative checks of the course's `policy_driver`:

- no forward motion with something closer than 0.35 m in front (turning stays possible)
- no reversing without a fresh rear scan that is clear for 0.30 m
- FAILED after 30 s blocked or 240 s in all (`mapless_timeout`)

There is no replanning or backup recovery in these modes. `/plan` carries the straight line to the goal for the traffic manager and the dashboard, and the reported algorithm is `none`. Traffic-manager ASIDE moves are plain goals, so they use the default controller (Pure Pursuit with A\*).

### The three algorithms

- **Double DQN** ([van Hasselt et al.](https://arxiv.org/abs/1509.06461)): Stable-Baselines3 `DQN` with the Double DQN target (the online network picks the next action, the target network scores it; `DoubleDQN` in `train_navigation.py` overrides only that). It chooses among the course's six Lab 7 actions: forward, forward-left, forward-right, turn left, turn right, slow reverse.
- **PPO** ([Schulman et al.](https://arxiv.org/abs/1707.06347)): Stable-Baselines3 `PPO` with **continuous** (forward, turn) actions, as in Lab 8. On the robot it uses the deterministic action, the mean clipped to [-1, 1].
- **PSO** ([Kennedy and Eberhart](https://staff.washington.edu/paymana/swarm/kennedy95-ijcnn.pdf)): pyswarms' `GlobalBestPSO` every cycle over the continuous action box (16 particles, 6 iterations, six of them starting on the DQN actions). Each candidate is rolled out for one second with the training simulator's motion model against the beam end points and scored on distance left to its target, facing it, clearance and reversing. The target is the goal when the way to it is open, otherwise the open gap nearest the goal's bearing (gap following, as in the course's Lab 4 extension). PSO is not trained; the course itself lists PSO as an optimiser, not RL.

## Training arenas

`navigation_arenas.py` draws every arena from one published grammar, and an integer seed identifies it completely (the course's `arc_rl/arenas.py` idea). The grammar describes the kinds of things the factory has, not the factory itself:

- an 11-16 × 9-14 m hall
- 1-4 racks or conveyor bars
- 1-4 machines
- 0-2 restricted zones, which look like walls through the zone beams
- 0-6 pillars and pallets
- 0-2 people walking back and forth
- sometimes a partition wall with doorways

Every passage leaves at least 0.9 m. Each arena holds 64 start/goal pairs 1-12 m apart, all reachable (flood fill on a 0.1 m grid). In half of them the straight line is blocked, so detours are trained often.

Seeds follow the course: **training 0-99, validation 500-509, test 1000-1009**. The factory map is never used for training, so the factory benchmark and the Gazebo tour are transfer tests. Validation results were used to choose settings; test results were not.

![Training, validation and test arenas](../results/navigation_comparison/arenas.png)

The simulator (`ArenaEpisodes`) follows the course's `FastNavEnv` step:
- kinematic robot, 0.1 s steps
- three rays per beam sector
- collision when the robot's centre comes within 0.25 m of a wall or zone edge, or touches a pillar or walker
- reached within 0.10 m of the goal
- 600-step (60 s) limit as a truncation, so SB3 bootstraps through timeouts
- the course's dense progress reward: 3 × progress − 0.01 − 0.15 × max(0, 0.5 − nearest beam) − 0.005 × |w|, ±60 for reaching or colliding

## Training and held-out results

```bash
source ~/factory_ws/env.sh
python3 -m pip install --user --break-system-packages stable-baselines3 pyswarms==1.3.0   # once
OPENBLAS_NUM_THREADS=1 ros2 run factory_bot train_navigation --algorithm ppo --output /tmp/ppo.zip
OPENBLAS_NUM_THREADS=1 ros2 run factory_bot train_navigation --algorithm double_dqn --output /tmp/double_dqn.zip
```

Both learners use the course's settings (two hidden layers of 64, γ = 0.99, Adam 3e-4), 16 parallel episodes and 3 million transitions:
- **Double DQN** (Lab 7): batch 64, Huber loss, 16 sampled transitions per collected one, target copied every 1,000 steps, ε from 1 to 0.05 over 70 % of training, replay buffer 200,000.
- **PPO** (Lab 8): 2,048-transition rollouts, minibatch 256, 10 epochs, GAE λ 0.95, clip 0.2, entropy 0.005.

Settings were chosen on the validation layouts (200 episodes: 20 per layout, half of them with the straight line blocked). Reached counts are split into blocked / open straight lines:

| Variant (validation) | Reached | Blocked / open | Collisions (zone) | Timeouts |
| --- | ---: | ---: | ---: | ---: |
| Random actions | 1 | 0 / 1 | 136 (10) | 63 |
| Straight to the goal (hand-written) | 94 | 2 / 92 | 106 (6) | 0 |
| PPO, beams scaled over 12 m, 1 M transitions | 99 | 24 / 75 | 53 (0) | 48 |
| PPO, 12 m, 3 M | 119 | 28 / 91 | 53 (0) | 28 |
| PPO, 4 m, 1 M | 105 | 26 / 79 | 22 (0) | 73 |
| **PPO, 4 m, 3 M (chosen)** | **153** | 59 / 94 | 24 (1) | 23 |
| Double DQN, 12 m, 1 M | 128 | 46 / 82 | 58 (2) | 14 |
| **Double DQN, 4 m, 3 M (chosen)** | **125** | 45 / 80 | 20 (1) | 55 |
| PSO, goal-only cost, 12 m | 77 | 7 / 70 | 11 (0) | 112 |
| **PSO, gap target, 4 m (chosen)** | **110** | 21 / 89 | 13 (0) | 77 |

Scaling the beams over 4 m instead of 12 m was the biggest single improvement: it roughly halved collisions for both learners. Double DQN with 4 m reaches about as often as with 12 m but collides a third as often; it was kept so that all three modes share one observation. The PSO rows changed both the cost and the beam scale, so they do not separate the two effects.

Final scores on the held-out layouts (`benchmark_navigation`; 200 episodes each; reached / collisions / timeouts):

| Policy | Python validation | Python test | C validation | C test | Rust validation | Rust test |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Double DQN | 125/20/55 | 116/11/73 | 137/21/42 | 126/18/56 | 137/21/42 | 126/18/56 |
| PPO | 153/24/23 | 133/34/33 | 127/41/32 | 105/57/38 | 127/41/32 | 105/57/38 |
| PSO | 110/13/77 | 105/1/94 | 109/13/78 | 104/1/95 | 109/13/78 | 104/1/95 |

For comparison, driving straight at the goal reached 94 of the 200 validation episodes, almost all of them with an open straight line. The learned modes reach far more goals behind obstacles (45-59 of the 100 blocked validation episodes against 2), but none of them solves every layout: collisions and timeouts remain, as the course warns for policies without a map or memory.

The SB3 and native learners use different random numbers, so they learn different policies from the same settings: the C/Rust Double DQN does a little better than SB3's, the C/Rust PPO worse than SB3's. Each is a single training seed, so these gaps show run-to-run variation more than differences between the libraries. Test results are lower than validation results throughout, which is expected: validation guided the choices.

## Factory transfer test (no Gazebo)

`track_benchmark` drives every mode between every pair of stations on the factory map (21 trips), with a kinematic robot, the real speed and acceleration limits and 2 cm pose noise:
- **PID and Pure Pursuit** follow the A\* route.
- **The planner-free modes** get no route. They see beams ray-cast from the map walls with the simulator's rays, plus the navigator's own zone beams, and the navigator's proximity stop and speed limits apply.

The map is static: no forklift, workers or pallets.

```bash
OPENBLAS_NUM_THREADS=1 ros2 run factory_bot track_benchmark --out ~/factory_ws/results/navigation_comparison
```

All 21 trips, 2 cm pose noise:

| Mode | Reached | Collisions | Timeouts | Time inside no-go zones |
| --- | ---: | ---: | ---: | ---: |
| PID (A\* route) | 21/21 | 0 | 0 | 0 s |
| Pure Pursuit (A\* route) | 21/21 | 0 | 0 | 0 s |
| Double DQN | 17/21 | 2 | 2 | 0 s |
| PPO | 13/21 | 3 | 5 | 0 s |
| PSO | 5/21 | 5 | 11 | 0 s |
| Double DQN (C), (Rust) | 18/21 | 1 | 2 | 0 s |
| PPO (C), (Rust) | 10/21 | 5 | 6 | 0 s |
| PSO (C), (Rust) | 6/21 | 5 | 10 | 0 s |

The Rust rows equal the C rows exactly. The zone beams work: no planner-free trip ever entered QC_LAB (unless it was the start or goal) or HAZARD_PRESS. The failures fall into a few patterns:

![Failed factory trips](../results/navigation_comparison/factory_failures.png)

- **Goal behind a long obstacle or zone.** Trips from QC_LAB to ASSEMBLY_B end at the 4.4 m conveyor bar, HOME_1 → ASSEMBLY_A at the HAZARD_PRESS zone, and STORES → ASSEMBLY_A at the QC_LAB zone. The policy heads straight for the goal, meets the obstacle and dithers along it. Without a map or memory it cannot know that the way round is several metres back. This is the course's "partial observability" in practice.
- **Tight starts.** STORES sits next to the racks and HOME_1's trips pass between machine boxes; most collisions happen there, brushing a corner while turning.
- **PSO dead ends.** The swarm steers into the open gap nearest the goal's bearing, which in the factory often leads into a dead end. It rarely collides, but it times out most often.

The planner-free modes are a transfer test of policies trained only in random arenas. Where a route is needed to get round long obstacles, the classical A\* route with Pure Pursuit or PID remains the reliable choice.

## Gazebo delivery tour

The last check runs the modes in the full simulator: Gazebo physics, the real lidar, ICP localization against the map and the navigator node. `nav_test` sends one robot on the station tour TOOL_CRIB → STORES → ASSEMBLY_A → ASSEMBLY_B → HOME_1, one tour per mode, with movers and cameras off:

```bash
ros2 launch factory_bot fleet_sim.launch.py robots:=robot1 movers:=false gui:=false cameras:=false
ros2 launch factory_bot navigation.launch.py robots:=robot1
ros2 run factory_bot nav_test --ros-args -p use_sim_time:=true -p controller:=ppo
```

`nav_test` appends one row per goal to `results/gazebo_nav.csv`; the rows for this comparison are in `results/navigation_comparison/gazebo_nav.csv`. Each cell is the time to arrive, or why the leg ended:

- **time limit, x m short:** the navigator's 240 s limit for a planner-free goal ran out x m from the goal
- **time limit:** `nav_test`'s own 240 s limit ran out first, so no distance was recorded (`nav_test` now waits 270 s, so the navigator's limit ends a leg first unless localization is lost)
- **blocked:** the navigator gave up after 30 s with the path ahead blocked

| Mode | Reached | TOOL_CRIB | STORES | ASSEMBLY_A | ASSEMBLY_B | HOME_1 |
| --- | ---: | --- | --- | --- | --- | --- |
| Double DQN | 3/5 | 25.0 s | 25.1 s | time limit, 9.7 m short | 73.7 s | time limit, 0.4 m short |
| PPO | 2/5 | 27.6 s | 28.5 s | time limit | time limit, 5.3 m short | time limit, 0.2 m short |
| PSO | 3/5 | 22.0 s | 23.6 s | time limit, 12.5 m short | time limit | 67.9 s |
| Double DQN (C) | 3/5 | time limit | 42.0 s | time limit, 9.0 m short | 62.5 s | 87.0 s |
| PPO (C) | 3/5 | 24.9 s | 28.8 s | blocked, 10.0 m short | time limit, 11.9 m short | 229.8 s |
| PSO (C) | 2/5 | 22.9 s | 23.6 s | time limit, 12.1 m short | time limit | localization lost |
| Double DQN (Rust) | 2/5 | 26.2 s | 26.3 s | time limit, 9.0 m short | time limit | time limit |
| PPO (Rust) | 2/5 | 25.4 s | 30.2 s | blocked, 10.1 m short | time limit\* | time limit\* |
| PSO (Rust) | 3/5 | 22.7 s | 23.7 s | time limit, 12.5 m short | time limit, 13.1 m short | 159.3 s |
| Pure Pursuit (A\* route) | 5/5 | 28.8 s | 29.1 s | 81.3 s | 40.9 s | 95.0 s |

\* ICP reported lost localization 99 times during this tour, most likely on these two legs: the first three legs match PPO (C) closely.

The tour agrees with the factory transfer test:

- **The open legs work.** All nine modes reached STORES, and all but one reached TOOL_CRIB, nearly always in 22-30 s. A\* with Pure Pursuit took 29 s on both.
- **ASSEMBLY_A is out of reach.** The straight line from STORES crosses the QC_LAB zone and the racks. The zone beams kept every mode out of QC_LAB, but with no route they stalled, most of them 9-12.5 m short.
- **Later legs inherit that failure.** ASSEMBLY_B and HOME_1 start from wherever the robot stalled, not from ASSEMBLY_A. Only 6 of these 18 legs arrived; lost localization spoiled 3 more.
- **Double DQN and PPO (Python) were still 0.2-0.4 m short of HOME_1** when the time ran out; arrival needs 0.10 m.
- **A\* with Pure Pursuit reached all five goals,** tracking its route within 2-5 cm on average.

In total the Python modes reached 8 of 15 goals, C 8 of 15 and Rust 7 of 15. The C and Rust versions of a mode pick identical actions from identical inputs. On legs both drove from nearly the same start they behave alike: PPO (C) and PPO (Rust) reached TOOL_CRIB in 24.9 s and 25.4 s and were blocked short of ASSEMBLY_A after 89.1 s and 91.6 s. The small differences come from Gazebo's sensor and clock timing. The different totals come from different start points and lost localization.

Each tour started where the previous one ended, normally at HOME_1. The Rust tours and the A\* tour each started from a freshly restarted simulator at the spawn point, 4.5 m from TOOL_CRIB, as the first Python tour did. The restarts were needed because ICP lost localization on PSO (C)'s HOME_1 leg and never recovered, which spoiled the first attempt at the Rust tours. The VM also logged two kernel CPU-stall messages during the Double DQN (Python) tour.

## Lab 9 hybrid: gap following with a learned policy

Lab 9's hybrid drives with a classical gap follower and hands over to the learned policy when the robot is stuck. Two kinds of mode reproduce it, using the same observation, zone beams and navigator checks as the planner-free modes:

- **`gap`:** the course's gap-following baseline. It scores every forward heading by clearance and by alignment with the goal, then drives towards the best one. When every heading is blocked, it backs off while turning towards the roomier side.
- **`hybrid_<mode>`:** gap following by default, for each of the nine modes (`hybrid_double_dqn`, `hybrid_ppo_c`, `hybrid_pso_rust`, ...). The policy takes over when the robot has moved less than 0.12 m in 2 s and the front ±0.6 rad is closer than 0.55 m. It then keeps control for 3 s, at most 12 times per goal.

`navigation_hybrid.py` ports the course's `make_gap_follow_policy` and `HybridController` with the same constants and three adaptations:
- the course counts 40 and 60 steps of 0.05 s; our policies decide every 0.1 s, so the same 2 s and 3 s are 20 and 30 decisions
- the course scales clearance by its 12 m lidar range; our beams stop at 4 m, so clearance is scaled by 4 m
- beam directions are sector centres; the course labels each sector by its left edge

With the course's conventions switched on, a test shows the port makes the same decisions as reference copies of the course code. The switch and gap follower are Python for every backend; the policy behind them is the Python, C or Rust one. The navigator logs every hand-over, and a goal's status includes `handovers` and `learned_fraction`.

**Our one change to the rule.** Lab 9 asks students for "one justified hybrid/risk change". With the course's rule unchanged, the hybrid behaved like gap following alone (results below): gap following fails by side swipes while driving, which the stall rule cannot see. The change also hands over when anything within ±135° is closer than a set distance. The distance was chosen on the validation arenas only, by a rule fixed in advance: the most goals reached over the six distinct policies (the Rust versions equal the C ones). The test arenas were then run once.

| Risk distance | Reached | Collisions | Timeouts |
| --- | ---: | ---: | ---: |
| 0.30 m | 769 | 307 | 124 |
| 0.35 m | 800 | 271 | 129 |
| 0.40 m | 807 | 268 | 125 |
| **0.45 m** | **829** | 240 | 131 |
| 0.50 m | 822 | 232 | 146 |

(Validation, totals over six policies × 200 episodes; for comparison the course's rule reached 715 and the policies alone 761.) The `hybrid_*` modes use 0.45 m; `HybridConfig.risk_clearance = 0`, or `navigation_hybrid.COURSE_RULE`, restores the course's rule. The course-rule results for the test arenas had already been printed before the change was made; they played no part in choosing it.

All planner-free modes decide every 0.1 s, while the course's simulator steps every 0.05 s. This applies to the trained policies as well and was not changed.

```bash
ros2 run factory_bot benchmark_navigation --hybrid        # arenas -> results/navigation_comparison/hybrid.json
ros2 run factory_bot track_benchmark --controllers gap hybrid_double_dqn hybrid_ppo hybrid_pso --out /tmp/lab9
ros2 run factory_bot nav_test --ros-args -p use_sim_time:=true -p controller:=hybrid_ppo
```

**Arenas** (as in Lab 9's experiment; reached/collisions/timeouts of 200):

| Mode | Alone: validation / test | Course's rule: validation / test | With the risk rule: validation / test | Learned share (test) |
| --- | --- | --- | --- | ---: |
| Gap following | 119/72/9 / 116/70/14 | – | – | – |
| Double DQN | 125/20/55 / 116/11/73 | 119/71/10 / 116/72/12 | 153/27/20 / **149/22/29** | 29 % |
| PPO | 153/24/23 / 133/34/33 | 120/71/9 / 116/72/12 | 151/27/22 / **135/39/26** | 23 % |
| PSO | 110/13/77 / 105/1/94 | 119/71/10 / 116/69/15 | 122/54/24 / **115/47/38** | 45 % |
| Double DQN (C), (Rust) | 137/21/42 / 126/18/56 | 119/70/11 / 116/70/14 | 156/24/20 / **150/23/27** | 27 % |
| PPO (C), (Rust) | 127/41/32 / 105/57/38 | 119/71/10 / 116/72/12 | 127/51/22 / **120/51/29** | 26 % |
| PSO (C), (Rust) | 109/13/78 / 104/1/95 | 119/71/10 / 116/69/15 | 121/55/24 / **115/48/37** | 45 % |

**With the course's rule** the hybrid behaves like gap following alone: the policy makes under 4 % of the decisions. Gap following crashes rather than stalls. Of its 72 collisions on the validation arenas, 58 are side swipes while driving forward (37 against walls, 21 against obstacles or movers) and 14 are head-on. The stall rule needs the robot to stop first, so it rarely fires.

**With the risk rule** the Double DQN and PPO hybrids reach more test goals than both of their parts (gap following alone: 116): Double DQN 149 against 116 alone, Double DQN (C) 150 against 126, PPO (C) 120 against 105, PPO 135 against 133. The PSO hybrids reach 115: more than PSO alone (105), one fewer than gap following alone. They also collide 47 times where PSO alone almost never does: PSO alone mostly times out rather than taking risks.

Lab 9's disturbed run (validation arenas, Gaussian noise 0.04 on every observation number, 0.2 s delay against the course's 0.15 s) did not act as a stress test here. Gap following and the course-rule hybrids reached 122-125, the risk-rule hybrids 119-160, about as on clean validation. Noise raised Double DQN alone from 125 to 148 (C: 137 to 159), mostly through fewer timeouts, and raised PSO's collisions from 13 to 68.

**Factory trips** (kinematic, as in the factory transfer test; out of 21):

| Mode | Policy alone | Course's rule | With the risk rule |
| --- | --- | --- | --- |
| Gap following | 7 reached, 14 collisions | – | – |
| Double DQN | 17, 2 | 11, 10 | 14, 7 |
| PPO | 13, 3 | 13, 8 | 16, 5 |
| PSO | 5, 5 | 10, 11 | 10, 11 |
| Double DQN (C), (Rust) | 18, 1 | 11, 10 | 18, 3 |
| PPO (C), (Rust) | 10, 5 | 10, 11 | 12, 9 |
| PSO (C), (Rust) | 6, 5 | 11, 10 | 11, 10 |

No trip timed out. In the factory the navigator's proximity stop halts the robot at obstacles, so even the course's rule fires and every hybrid beats gap following alone. With the risk rule the PPO and PSO hybrids reach more goals than the policies alone, and Double DQN (C) as many. The Double DQN (Python) hybrid reaches fewer (14 against 17), and every hybrid still collides more than its policy alone. One trip, Gap + PPO from HOME_1 to ASSEMBLY_B, spent 9 s inside a no-go zone on its way. The zone beams make zones look like walls, but neither gap following nor the policies are guaranteed to respect them, and the kinematic test does not stop a robot at a zone edge.

**Gazebo tour** (the station tour from the section above, with the risk rule). Each tour started from a freshly restarted simulator at the spawn point. The rows are in `results/navigation_comparison/lab9_risk/gazebo_nav.csv` and the navigator logs in `lab9_risk/gazebo_logs/`:

| Mode | Reached | TOOL_CRIB | STORES | ASSEMBLY_A | ASSEMBLY_B | HOME_1 | Total | Hand-overs |
| --- | ---: | --- | --- | --- | --- | --- | ---: | ---: |
| Gap following | 5/5 | 22.9 s | 23.9 s | 124.6 s | 149.6 s | 100.8 s | 422 s | – |
| Gap + Double DQN | 5/5 | 23.2 s | 24.0 s | 148.7 s | 36.9 s | 94.6 s | 327 s | 21 |
| Gap + PPO | 3/5 | 23.2 s | 24.0 s | 148.7 s | time limit, 4.0 m short | time limit, 0.14 m short | – | 36 |
| Gap + PSO | 5/5 | 22.8 s | 23.9 s | 153.5 s | 203.0 s | 114.9 s | 518 s | 36 |
| Gap + Double DQN (C) | 5/5 | 22.8 s | 23.9 s | 131.0 s | 37.6 s | 90.0 s | 305 s | 19 |
| Gap + PPO (C) | 5/5 | 22.8 s | 24.0 s | 158.4 s | 42.7 s | 93.6 s | 342 s | 24 |
| Gap + PSO (C) | 5/5 | 22.8 s | 23.9 s | 155.2 s | 229.8 s | 117.8 s | 550 s | 36 |
| Gap + Double DQN (Rust) | 5/5 | 22.9 s | 24.0 s | 131.8 s | 36.7 s | 85.5 s | 301 s | 19 |
| Gap + PPO (Rust) | 5/5 | 23.0 s | 24.0 s | 162.5 s | 44.2 s | 93.6 s | 347 s | 24 |
| Gap + PSO (Rust) | 4/5 | 22.8 s | 24.0 s | 153.2 s | time limit, 0.7 m short | 102.7 s | – | 36 |
| Pure Pursuit (A\* route), tour above | 5/5 | 28.8 s | 29.1 s | 81.3 s | 40.9 s | 95.0 s | 275 s | – |

Gap + PPO's first attempt reached the first four goals (24.2, 23.9, 152.9 and 223.3 s). ICP then lost localization on the HOME_1 leg and never recovered, so the tour was run again from a fresh simulator. The table shows the second run; the first is kept in `lab9_risk/gazebo_nav_hybrid_ppo_icp_lost.csv`. Gap + PPO (Rust)'s first attempt lost its first goal. `nav_test` sent TOOL_CRIB 0.5 s after it started, before the navigator's goal topic was connected, and the navigator never received it. `nav_test` now waits for that connection. The table shows the second run; the first is kept in `lab9_risk/gazebo_nav_hybrid_ppo_rust_goal_lost.csv`.

- **Gap following alone and seven of the nine hybrids reached all five goals,** where the policies alone reached 2 or 3. Most of that gain is gap following's. On the first two legs no hybrid handed over, and each matched gap following alone within 0.3 s. Gap following alone also reached ASSEMBLY_A, where no policy alone arrived and most stalled 9-12.5 m short.
- **The policy helped on ASSEMBLY_B when it was Double DQN or the C or Rust PPO.** Those hybrids arrived in 37-44 s; gap following alone needed 150 s and A\* with Pure Pursuit 41 s. The PSO hybrids did worse than gap following alone there: Python took 203 s, C took 230 s, and Rust ran out of time 0.7 m short, with the path ahead blocked 52, 36 and 52 times. Over the whole tour the Python and C PSO hybrids were also slower than gap following alone, at 518 s and 550 s against 422 s.
- **The PPO (Python) hybrid wandered.** On ASSEMBLY_A it strayed up to 3.7 m from the A\* route in both attempts, against 1.5-2.4 m for the other hybrids. On the second run it then ran out of time 4.0 m short of ASSEMBLY_B, and 0.14 m short of HOME_1 (arrival needs 0.10 m).
- **ASSEMBLY_A used every hand-over.** Each hybrid handed over the maximum 12 times on that leg, and the policy made 23-28 % of its decisions there.
- **A\* with Pure Pursuit is still the fastest,** at 275 s for the tour against 301-550 s, and it tracks its route within 2-5 cm. The planner-free modes have no route; their cross-track numbers in the CSV are distances from the A\* route, 0.06-2.1 m on average per leg.
- **The PPO and PSO hybrids came closer to obstacles.** Their closest front reading was 0.07-0.26 m, against 0.36 m for gap following alone and 0.39-0.41 m for the Double DQN hybrids.

**Rust against C.** The Rust and C policies pick identical actions from identical inputs, and their tours were close. Double DQN took 301 s against 305 s and PPO 347 s against 342 s, with the same number of hand-overs (19 and 24). PSO (Rust) ran out of time 0.7 m short of ASSEMBLY_B; PSO (C) finished that leg in 230 s of its 240 s. The differences come from Gazebo's sensor and clock timing. With 5 legs per mode, the tour is a check that the hybrids work in the full simulator, not a ranking. Gap following alone collided on 14 of the 21 kinematic factory trips, which take different routes from this tour.

## C and Rust implementations

`factory_navigation_c` implements all three planner-free modes in C. `factory_navigation_rust` is a Rust port with the same C-compatible functions. Python loads either through `ctypes` in `native_navigation.py` (`backend='c'` or `'rust'`). Each contains:

- the arena simulator, with the same step order and floating-point operations as `ArenaEpisodes`; the arenas themselves are generated once in Python and passed in as arrays, so all three backends simulate exactly the same worlds
- evaluation of the 29-64-64-n networks
- the per-cycle particle swarm, with the same cost, gap target, swarm size, coefficients, velocity clamp and boundary handling as the pyswarms mode
- Double DQN and PPO learners with the SB3 runs' budget, network size, losses, schedules, gradient clipping and Adam settings:
  - Double DQN: replay buffer, ε-greedy exploration, target network, Huber loss
  - PPO: a Gaussian policy with a learned log standard deviation, orthogonal initialisation, GAE, the clipped objective, entropy bonus and value network, and timeout bootstrapping

The dashboard lists them as **Double DQN (C)**, **PPO (C)**, **PSO (C)** and the same three with **(Rust)** (`*_c`, `*_rust`). They use their own learner's weights (`config/double_dqn_c.npz`, `config/ppo_c.npz`, `config/double_dqn_rust.npz`, `config/ppo_rust.npz`). The Rust crate has no dependencies; `colcon` builds it through `cargo` (rustup's `~/.cargo` on the VM).

Retrained v2 modes (`double_dqn_v2`, `ppo_v2`, and the `_c_v2` / `_rust_v2` forms) load the
file named in `config/navigation_v2.yaml` and turn the capture rule on at 0.5 m by default
(an explicit `capture` setting still wins). There are no v2 hybrids. The dashboard labels
them “… (retrained, capture)”.

```bash
colcon build --packages-select factory_navigation_c factory_navigation_rust --cmake-args -DCMAKE_BUILD_TYPE=Release
OPENBLAS_NUM_THREADS=1 ros2 run factory_bot train_navigation --algorithm ppo --backend c --output /tmp/ppo_c.npz
OPENBLAS_NUM_THREADS=1 ros2 run factory_bot benchmark_navigation
```

`benchmark_navigation` compares the three backends and writes `results/navigation_comparison/backends.json`. Measured on the Ubuntu VM:

**Same results from the same inputs:**
- **Simulator:** the C and Rust arena simulators match the Python one over 3,000 random states. Observations, rewards and every flag (reached, collision, zone, terminated, truncated) are identical, with a largest difference of 0.
- **Networks:** the SB3 models' own weights evaluated in C or Rust differ from SB3 by at most 4e-6 (Double DQN) and 2.4e-6 (PPO). Double DQN picks the same action every time, and PPO's actions differ by at most 7e-7.
- **Swarm:** the native swarm cost equals the Python `swarm_cost` exactly. The search itself uses each library's own random numbers, so the pyswarms and native swarms pick slightly different actions.
- **Rust against C:** Rust reproduces C exactly. The simulator, every swarm search and the trained weights of both learners after 3 million transitions are identical. A unit test checks this.

**Time for one decision** (median over 1,000 calls, p95 in brackets):

| Policy | Python | C | Rust |
| --- | ---: | ---: | ---: |
| Double DQN | 18.1 µs (33) | 5.8 µs (6) | 5.2 µs (6) |
| PPO | 39.4 µs (133) | 8.3 µs (9) | 8.3 µs (13) |
| PSO | 1479 µs (2340) | 87.1 µs (172) | 84.6 µs (183) |

The networks are small, so the Python times are mostly call overhead (torch); the swarm runs 16 particles × 6 iterations of one-second roll-outs, which costs pyswarms about 1.5 ms and C or Rust under 0.1 ms. All of them fit easily in the 0.1 s decision period.

**Training time** for 200,000 transitions, timed with the `--train` measurement of `benchmark_navigation` (`training_times`), one run at a time on an otherwise idle VM:

| Learner | Stable-Baselines3 | C | Rust |
| --- | ---: | ---: | ---: |
| Double DQN | 103.7 s | 36.2 s | 39.0 s |
| PPO | 63.1 s | 29.3 s | 37.7 s |

The first run also generates the training arenas (6.4 s, done once); here that was the Stable-Baselines3 Double DQN run. Without that, C trains Double DQN 2.7× faster than Stable-Baselines3 and PPO 2.2× faster; Rust is a little slower than C (2.5× and 1.7×). The full 3-million-transition training runs, two at a time on the VM, took 1,060 s, 481 s and 482 s for Double DQN and 710 s, 341 s and 420 s for PPO.

The native learners are two to three times faster. The speed-up is smaller than for the old 6-input waypoint task, because the networks are now larger (29-64-64) and SB3's batched updates use optimised matrix code, while the simulator itself runs in compiled code for every backend's environment except SB3's.

## Test mapping from the dashboard

1. Wait until both robots are idle at home. Open **Maps → Mapping Studio**.
2. Choose **SLAM + OGM** and **C**, then start a survey. The preview should show the measured map and trajectory as the robot moves. You can use **Finish & save now** after the robot has collected scans across several waypoints.
3. Wait for Robot 1 to return home. The saved outputs should include SLAM, odometry OGM and SLAM-pose OGM. Preview a saved result and use **Use this map** only when you intend to switch the fleet's navigation map.
4. Run the same survey with **Python**. Choose **SLAM Toolbox + Python OGM** to use the original implementation. For a controlled timing comparison, use the recorded replay below.

The Python and C backends use the same log-odds occupancy updates and online correlative scan-to-map SLAM, with wheel-odometry prediction and keyframe integration. The C package owns the ray tracing, map updates, motion prediction and pose search. The ROS adapter handles subscriptions, clock matching, live previews and map export for both. The two new SLAM implementations correct live poses against the accumulated map. Global pose-graph optimization and historical loop-closure correction remain available through SLAM Toolbox.

## Reproduce the performance comparison

```bash
cd ~/factory_ws
source ./env.sh
OPENBLAS_NUM_THREADS=1 ros2 run factory_bot benchmark_mapping \
  bags/mapping_20261023_230335 --every 4 --repeats 3 \
  --output /tmp/factory-mapping-benchmark.json
```

Run with the demo stopped for repeatable timings. The command pairs the same lidar scans with wheel odometry within 100 ms for both backends. The initial simulator pose aligns the map coordinate frame. Subsequent simulator poses are used only for trajectory evaluation. The output includes every trial, median and p95 update times, CPU time, map agreement, and pose errors. Timing covers processing after bag decoding and excludes map export and visualization.

### Measured on the Ubuntu VM

The replay used 1,205 matched scans and three trials per backend. The C library was built in Release mode on a six-vCPU VirtualBox VM with an Intel Core Ultra 7 265KF host CPU.

| Pipeline | Python total | C total | C speedup | Python p95 / C p95 |
| --- | ---: | ---: | ---: | ---: |
| Occupancy grid with wheel odometry | 4.595 s | 0.407 s | 11.30× | 5.32 / 0.48 ms |
| Correlative lidar SLAM | 2.579 s | 0.235 s | 10.98× | 5.30 / 0.49 ms |

The Python and C occupancy grids were identical for each pipeline. They integrated the same 577 SLAM keyframes and both produced 2.13 cm position RMSE and 0.21° yaw RMSE against simulator truth on this recording. Wheel odometry alone produced 1.94 m and 26.76° RMSE. This recording is one route, so the quality metrics describe that replay.

## Mapless retrain options (opt-in)

Defaults match today's behaviour (`capture=0`, `huber=1`). Ablation at 1M steps (see
`results/navigation_v2/`) kept only these; frame stacks, trap curriculum and training-loop rules
are not in the code.

| Option | Default | Effect |
| --- | ---: | --- |
| `capture` | 0 | Near the goal (e.g. 0.5 m), replace the policy action by a turn-to-goal creep; `scale_action` and the proximity stop still apply. Reported as `capture_fraction`. |
| `huber` | 1 | Huber δ for Double DQN (C, Rust, SB3 via `F.huber_loss`). Stored in npz metadata (or a `.meta.json` beside an SB3 zip). |

Native training without torch/SB3 or ROS:

```bash
export FACTORY_NAVIGATION_C_LIB=/path/to/libfactory_navigation_c.dylib   # or .so
python -m factory_bot.native_navigation --algorithm double_dqn --backend c \
  --huber 10 --seed 31 --steps 3000000 \
  --output results/navigation_v2/weights/double_dqn_huber10_c_s31.npz
```

Multi-seed retrain (resume-safe; pick the ship seed on validation only):

```bash
python -m factory_bot.navigation_seeds train --algorithm double_dqn --backend c \
  --huber 10 --seeds 31 32 33 34 35 --steps 1000000 3000000 --out DIR --jobs 4
python -m factory_bot.navigation_seeds score --weights DIR --out results/navigation_v2/seeds.csv
python -m factory_bot.navigation_seeds shipped --config src/factory_bot/config \
  --out results/navigation_v2/shipped.csv
python -m factory_bot.navigation_seeds summary --csv mac.csv vm.csv \
  --shipped results/navigation_v2/shipped.csv --out results/navigation_v2
python -m factory_bot.navigation_seeds install --v2 results/navigation_v2/v2.json \
  --weights DIR --config src/factory_bot/config
```

`train` skips existing weight files; `backend python` runs `train_navigation` in a subprocess
(needs torch/SB3); its `train_s` is wall clock of that whole subprocess, including its validation
evals. `score` / `shipped` store zone-folded `collisions` and a file `sha`. Score `.npz` on
the Mac and `.zip` in the VM, then `summary --csv a.csv b.csv --shipped shipped.csv`
(writes `old_vs_new.*` and `v2.json`). `install` copies retrained winners to `*_v2.*` weights.

## Run the functional checks

```bash
cd ~/factory_ws
source ./env.sh
QT_QPA_PLATFORM=offscreen PYTHONPATH="$PWD/src/factory_bot:${PYTHONPATH}" python3 -m pytest -q \
  src/factory_bot/test/test_native_navigation_modes.py \
  src/factory_bot/test/test_dashboard_ui.py \
  src/factory_bot/test/test_dashboard_generation.py
```
