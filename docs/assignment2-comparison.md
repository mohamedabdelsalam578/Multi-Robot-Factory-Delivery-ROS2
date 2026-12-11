# Assignment 2 comparison tools

Fair comparison (2 vs 3 robots, central vs peer, greedy/PSO/ACO). Incomplete or
timed-out runs must not look better than complete ones. `compare` builds
**independent** tables (one input file each; no cross-file joins).

## Tools

| Tool | Role |
| --- | --- |
| `fleet_trial` | Observe one launched demo → one `fleet_trials.csv` row |
| `run_fleet_trials.sh` | Round-robin fleet batch under xvfb (default `--timeout 1500`) |
| `run_nav_tours.sh` | Round-robin tours (`fleet_sim` + `navigation` only) |
| `allocation_benchmark.py` | Greedy/PSO/ACO vs bitmask DP → `allocation_quality.csv` |
| `plan_benchmark` | Planner pairs → copy/move into `results/assignment2/planner_benchmark.csv` |
| `compare` | Tables from result CSVs → `--out` (default `/tmp/a2-compare`) |

Lock: each batch takes `/tmp/gazebo.lock`. If a caller already holds it, set
`GAZEBO_LOCK_HELD=1` so the script skips `flock` (avoids deadlock). Waiting is
interruptible (TERM/INT while waiting for the lock).

Boot cleanup matches this batch’s `A2_RUN_TAG` and, on the `*_boot` sweep, any
leftover `A2_RUN_TAG=fleet_*` / `tour_*` in `/proc/*/environ` (plus cmdline
paths under `$ROOT/install` or `$ROOT/src/factory_bot`). Limit: processes with
neither tag nor `$ROOT` in argv after a SIGKILL’d prior batch can still be
missed if they also lack those path fragments.

## Complete-run rule

A fleet row is **complete** when `delivered` equals jobs sent (`demo`=4, `eight`=8),
`failed`=`unfinished`=0, and `note` has no `not ready` / `killed` / `timed_out` /
`sim timeout` / `clock stalled`. Times, A1 ratios, and safety cells use complete
runs only.

A run that reaches the sim-time limit is written with `timed_out` in `note` and
**excluded** from complete-run means. The limit itself is **not** a CSV column
(frozen header); the batch that produced `results/assignment2/fleet_trials.csv`
used **1500** s (now the script/fleet_trial default). `--redo` appends another
full set (does not replace rows).

**Assignment 1 baseline:** `robots=2`, `coordination=central`, `allocation=greedy`,
`algorithm=astar`, **same `jobs` and same `mover_patience`** as the compared row.
Two matching A1 labels → `SystemExit`.

## `fleet_trials.csv` columns

| Column | Meaning |
| --- | --- |
| `stamp` | Wall-clock time when the first request was sent |
| `batch_index` | 1-based position in this batch invocation |
| `label`…`jobs` | Configuration identity (tuple with robots/coord/alloc/alg/patience/jobs) |
| `delivered`/`failed`/`unfinished`/`unassigned` | Counts for THIS run’s job uids |
| `makespan_s` | First request sim time → latest finish stamp of this run’s jobs |
| `wait_mean_s`/`wait_max_s` | Over assigned jobs; `wait_max` blank if any unassigned |
| `total_mean_s` | Mean total time over DELIVERED jobs only |
| `distance_m` | Sum of GT path lengths (blank if GT missing/stale by the safety rule) |
| `closest_m`/`closest_pair` | Min centre–centre distance / which pair (fresh GT only; age ≤ 1 s) |
| `contacts` | Proximity events (centre < 0.50 m; re-arm > 0.55 m; bodies ~0.47 m) |
| `lost_robots` | Robots with `localization_ok` False at end of run |
| `sim_rtf` | Sim span / wall span of the job phase |
| `note` | Ready failures, `timed_out`, `sim clock stalled`, GT issues, etc. |

Ready (both modes): `/fleet/state` with `map_paused` false, every `--robots` pose +
`localization_ok`, enough `/delivery_request` subscribers (peer: N; central: ≥1).

## `fleet_jobs.csv`

`results/assignment2/fleet_jobs.csv` is the fleet manager’s / peer’s own per-job
`jobs.csv` for the batch runs, labelled by run: columns begin with `label`,
`stamp`, then the usual jobs.csv fields (`id`, `state`, `delivered`, …). It is
produced alongside the fleet batch; **do not regenerate or reorder** it when
rebuilding tables. `fleet_trial` reads the live `jobs.csv` during a run; this
archive is the labelled copy for auditing.

## `gazebo_tours.csv` columns

| Column | Meaning |
| --- | --- |
| `mode`/`repeat`/`stamp`/`batch_index` | Batch identity |
| `result` | `ARRIVED` / `FAILED` / `TIMEOUT` (nav_test); `NOT_STARTED` / `KILLED` (infra) |
| `travel_s`/`goal_error_m`/… | Leg metrics (blanked on nav_test TIMEOUT and infra rows) |
| `reason` | Failure text; also records blank `sim_rtf` cause when clock sample fails |
| `sim_rtf` | `Δsim/Δwall` seconds from `/clock` samples around the tour (same on each leg) |
| `astar_fallbacks` | 1 when initial `planner_used` ≠ requested algorithm |
| `planner_used` | Planner that produced the initial plan (not updated on replan) |

Infra rows (`NOT_STARTED` = launch never ready / no CSV; `KILLED` = wall-clock
kill) are **not** `TIMEOUT`. Resume skips only tours that already have a
nav_test result (`ARRIVED`/`FAILED`/`TIMEOUT`).

Default modes: `astar+pure_pursuit`, `qlearning_c+pure_pursuit`, `double_dqn_c`,
`double_dqn_c_v2`, `ppo_c`, `ppo_c_v2`, `pso_c`, `hybrid_ppo_c`.

## compare tables (each one source file)

| Table | Source | Content |
| --- | --- | --- |
| `table_fleet` | `fleet_trials.csv` | `runs`=complete/started, `never_started`, delivered over ready+sent, times/safety complete-only with n, vs A1 (same jobs+patience) |
| `table_a1_vs_a2` | same | Per compared label: A1 vs other (same jobs+patience); ratio **not measured** if no A1 complete run |
| `table_planners` | `planner_benchmark.csv` | valid, Q learned/fallback, means; paired A* ratios on learned∩A* pairs |
| `table_learned` | `navigation_v2/summary.csv` | Per (alg, backend, huber) at largest steps, test arenas; `m (lo-hi)` or `m (n=1)` |
| `table_shipped_vs_v2` | `v2.json` + `shipped.csv` | Shipped TEST @0 / @0.5 vs v2 winner TEST @0.5 |
| `table_tours` | `gazebo_tours.csv` | tours_started / tours_ran / legs / arrived; travel over ARRIVED (Q: learned only); fallbacks; RTF |
| `table_allocation` | `allocation_quality.csv` | equal_opt, gap %, time ms |

Missing data → cell `not measured` (never invent 0 for unmeasured delivered/safety).

### `table_fleet` columns

`label`, `runs` (complete/started), `never_started`, `complete`, `delivered` (a/b over
ready runs with numeric delivered), `makespan`, `wait_mean`, `closest_min` (`v (n=k)`),
`proximity_events` (`sum total over k complete runs`), `lost_robots`, `sim_rtf`,
`vs_a1_baseline`.

### `table_tours` columns

`mode`, `tours_started`, `tours_ran`, `legs` (ran tours only), `arrived`,
`travel_s`, `goal_error_m`, `blocked`, `fallbacks`, `sim_rtf`.

## Allocation discrepancy

Commit a4713c2 drew all 20 cases from one shared `RandomState(0)` stream (as
`test_swarm` does); this benchmark seeds each case with `RandomState(seed)`;
`swarm.py` is unchanged, so 11 vs 15/20 (PSO 6×6) and 9 vs 15/20 (ACO 10×10) is
case-sampling variation. Equality: `abs(cost−opt)<1e-9`; domain [0,20]² Euclidean.
Generator: `scripts/allocation_benchmark.py` → `results/assignment2/allocation_quality.csv`.
