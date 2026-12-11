#!/usr/bin/env bash
# AI-assisted (Assignment 2): headless batch runner for fleet_trial configs
# Round-robin; EXIT trap; GAZEBO_LOCK_HELD=1 skips taking /tmp/gazebo.lock.
set -uo pipefail
# Note: no `set -e` — a failed/killed run must still leave a row and the batch continues.

ROOT="$(cd "$(dirname "$0")/.." && pwd -P)"
OUT="$ROOT/results/assignment2/fleet_trials.csv"
PATIENCE="8.0"
FILTER=""
DRY=0
READY=180
TIMEOUT=1500
ALGORITHM="astar"
REPEATS_OVERRIDE=""
REDO=0
LAUNCHER=""
TRIAL=""
BATCH_INDEX=0
A2_RUN_TAG=""

FLEET_HEADER="stamp,batch_index,label,robots,coordination,allocation,algorithm,mover_patience,jobs,delivered,failed,unfinished,unassigned,makespan_s,wait_mean_s,wait_max_s,total_mean_s,distance_m,closest_m,closest_pair,contacts,lost_robots,sim_rtf,note"

# label | robots | coordination | allocation | jobs | repeats
CONFIGS=(
  "a1_2_central_greedy_demo|2|central|greedy|demo|3"
  "a2_3_central_greedy_demo|3|central|greedy|demo|3"
  "a2_3_central_pso_demo|3|central|pso|demo|3"
  "a2_3_central_aco_demo|3|central|aco|demo|3"
  "a2_3_peer_demo|3|peer|auction|demo|3"
  "a1_2_central_greedy_eight|2|central|greedy|eight|2"
  "a2_3_central_greedy_eight|3|central|greedy|eight|2"
  "a2_3_central_pso_eight|3|central|pso|eight|2"
  "a2_3_peer_eight|3|peer|auction|eight|2"
)

usage() {
  echo "usage: $0 [--output PATH] [--mover-patience SEC] [--label GLOB[,GLOB]] [--dry-run] [--redo]" >&2
  echo "          [--ready SEC] [--timeout SIM_SEC] [--algorithm NAME] [--repeats N]" >&2
  echo "Takes /tmp/gazebo.lock itself. If a caller already holds it, set GAZEBO_LOCK_HELD=1." >&2
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --output) OUT="$2"; shift 2 ;;
    --mover-patience) PATIENCE="$2"; shift 2 ;;
    --label) FILTER="$2"; shift 2 ;;
    --dry-run) DRY=1; shift ;;
    --redo) REDO=1; shift ;;
    --ready) READY="$2"; shift 2 ;;
    --timeout) TIMEOUT="$2"; shift 2 ;;
    --algorithm) ALGORITHM="$2"; shift 2 ;;
    --repeats) REPEATS_OVERRIDE="$2"; shift 2 ;;
    -h|--help) usage; exit 0 ;;
    *) echo "unknown arg: $1" >&2; usage; exit 2 ;;
  esac
done

robot_list() {
  case "$1" in
    1) echo "robot1" ;;
    2) echo "robot1,robot2" ;;
    *) echo "robot1,robot2,robot3" ;;
  esac
}

_ancestor_pids() {
  local p=$$
  while [[ -n "$p" && "$p" != "1" ]]; do
    echo "$p"
    p=$(ps -o ppid= -p "$p" 2>/dev/null | tr -d ' ')
  done
}

_is_ancestor() {
  local pid="$1" p
  for p in $(_ancestor_pids); do
    [[ "$p" == "$pid" ]] && return 0
  done
  return 1
}

# Skip $$ and its descendants (e.g. wc/tr in verify_clean pipelines inherit A2_RUN_TAG).
_is_self_tree() {
  local pid="$1" p="$1"
  while [[ -n "$p" && "$p" != "1" ]]; do
    [[ "$p" == "$$" ]] && return 0
    p=$(ps -o ppid= -p "$p" 2>/dev/null | tr -d ' ')
  done
  return 1
}

kill_tree() {
  local pid="$1" sig="${2:-TERM}" child
  [[ -z "$pid" ]] && return 0
  for child in $(pgrep -P "$pid" 2>/dev/null || true); do
    kill_tree "$child" "$sig"
  done
  kill "-$sig" "$pid" 2>/dev/null || true
}

# PIDs tagged by this batch, or sim/ROS nodes whose args name this workspace install.
# Boot tags (*_boot) also match any leftover A2_RUN_TAG=fleet_*|tour_* from a prior batch.
workspace_pids() {
  local pid envf cmd boot=0
  [[ "${A2_RUN_TAG:-}" == *_boot ]] && boot=1
  for pid in $(ps -eo pid= 2>/dev/null); do
    _is_self_tree "$pid" && continue
    _is_ancestor "$pid" && continue
    envf="/proc/$pid/environ"
    if [[ -n "$A2_RUN_TAG" && -f "$envf" ]]; then
      if grep -zqx "A2_RUN_TAG=${A2_RUN_TAG}" "$envf" 2>/dev/null; then
        echo "$pid"
        continue
      fi
      if [[ "$boot" -eq 1 ]] \
          && grep -zqE '^A2_RUN_TAG=(fleet|tour)_' "$envf" 2>/dev/null; then
        echo "$pid"
        continue
      fi
    fi
    cmd=$(ps -p "$pid" -o args= 2>/dev/null || true)
    [[ -z "$cmd" ]] && continue
    [[ "$cmd" == *"$ROOT/install"* || "$cmd" == *"$ROOT/src/factory_bot"* ]] || continue
    echo "$cmd" | grep -Eq \
      'gz( |-)sim|Xvfb|xvfb-run|parameter_bridge|map_server|lifecycle_manager|robot_state_publisher|spawner|/create |lib/factory_bot/|ros2 launch factory_bot|ruby.*gz' \
      || continue
    echo "$pid"
  done
}

stop_run() {
  local launcher="$1"
  local pid
  if [[ -n "${TRIAL:-}" ]]; then
    kill_tree "$TRIAL" TERM; sleep 2; kill_tree "$TRIAL" KILL
    TRIAL=""
  fi
  if [[ -n "$launcher" ]]; then
    kill_tree "$launcher" TERM; sleep 6; kill_tree "$launcher" KILL
  fi
  for pid in $(workspace_pids); do
    kill -TERM "$pid" 2>/dev/null || true
  done
  sleep 3
  for pid in $(workspace_pids); do
    kill -KILL "$pid" 2>/dev/null || true
  done
  sleep 1
  ros2 daemon stop >/dev/null 2>&1 || true
  LAUNCHER=""
}

verify_clean() {
  local left pids
  # Close lock fd in the pipeline so wc/tr do not inherit the flock.
  pids=$(exec 9<&-; workspace_pids)
  left=$(printf '%s\n' "$pids" | grep -c . || true)
  if [[ "$left" != "0" ]]; then
    echo "FATAL: $left leftover processes of this batch/workspace after stop:" >&2
    printf '%s\n' "$pids" | while read -r pid; do
      [[ -n "$pid" ]] && ps -p "$pid" -o pid,args= 2>/dev/null || true
    done
    return 1
  fi
  echo "clean"
  return 0
}

cleanup() {
  local rc=$?
  trap '' INT TERM HUP
  local L="${LAUNCHER:-}" T="${TRIAL:-}"
  LAUNCHER=""; TRIAL=""
  [[ -n "$T" ]] && kill_tree "$T" TERM && sleep 1 && kill_tree "$T" KILL
  [[ -n "$L" ]] && stop_run "$L"
  exit "$rc"
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
trap '' PIPE

take_lock() {
  if [[ "${GAZEBO_LOCK_HELD:-}" == "1" ]]; then
    echo "GAZEBO_LOCK_HELD=1: skipping /tmp/gazebo.lock (caller holds it)" >&2
    return 0
  fi
  exec 9>/tmp/gazebo.lock
  echo "waiting for /tmp/gazebo.lock ..." >&2
  # Interruptible wait: flock in background so TERM/INT can fire.
  while ! flock -n 9; do
    sleep 2 &
    wait $! || exit 75
  done
  echo "acquired /tmp/gazebo.lock" >&2
}

check_out_header() {
  [[ ! -f "$OUT" || ! -s "$OUT" ]] && return 0
  local existing
  existing=$(head -1 "$OUT" | tr -d '\r')
  if [[ "$existing" != "$FLEET_HEADER" ]]; then
    echo "CSV header mismatch in $OUT:" >&2
    echo "  file: $existing" >&2
    echo "  need: $FLEET_HEADER" >&2
    exit 1
  fi
}

count_rows() {
  python3 - "$OUT" <<'PY'
import csv, os, sys
path = sys.argv[1]
if not os.path.exists(path) or os.path.getsize(path) == 0:
    print(0); raise SystemExit
print(sum(1 for _ in csv.DictReader(open(path, newline=""))))
PY
}

count_label_repeat() {
  # Count only rows matching this invocation's config; skip never-started / killed.
  local label="$1" repeat="$2"
  python3 - "$OUT" "$label" "$NROBOTS_CUR" "$COORD_CUR" "$ALLOC_CUR" \
      "$ALGORITHM" "$PATIENCE" "$JOBS_CUR" <<'PY'
import csv, os, sys
path, label, robots, coord, alloc, alg, patience, jobs = sys.argv[1:9]
if not os.path.exists(path) or os.path.getsize(path) == 0:
    print(0); raise SystemExit
n = 0
for r in csv.DictReader(open(path, newline="")):
    if r.get("label") != label:
        continue
    if (str(r.get("robots")) != str(robots)
            or (r.get("coordination") or "") != coord
            or (r.get("allocation") or "") != alloc
            or (r.get("algorithm") or "astar") != alg
            or str(r.get("mover_patience") or "") != str(patience)
            or (r.get("jobs") or "") != jobs):
        continue
    note = (r.get("note") or "").lower()
    if note.startswith("not ready") or note.startswith("killed") or note.startswith("launch failed"):
        continue
    n += 1
print(n)
PY
}

already_done() {
  local label="$1" repeat="$2"
  [[ "$REDO" -eq 1 || "$DRY" -eq 1 || ! -f "$OUT" ]] && return 1
  local n
  n=$(count_label_repeat "$label" "$repeat")
  [[ "$n" -ge "$repeat" ]]
}

append_killed_fleet() {
  local label="$1" nrobots="$2" coord="$3" alloc="$4" jobs="$5" note="$6" bidx="$7" stamp="$8"
  python3 - "$OUT" "$label" "$nrobots" "$coord" "$alloc" "$jobs" "$note" "$PATIENCE" "$ALGORITHM" "$bidx" "$stamp" <<'PY'
import csv, os, sys
dest, label, nrobots, coord, alloc, jobs, note, patience, algorithm, bidx, stamp = sys.argv[1:]
fields = ["stamp","batch_index","label","robots","coordination","allocation","algorithm",
          "mover_patience","jobs","delivered","failed","unfinished","unassigned",
          "makespan_s","wait_mean_s","wait_max_s","total_mean_s","distance_m",
          "closest_m","closest_pair","contacts","lost_robots","sim_rtf","note"]
os.makedirs(os.path.dirname(os.path.abspath(dest)) or ".", exist_ok=True)
if os.path.exists(dest) and os.path.getsize(dest) > 0:
    with open(dest, newline="") as f:
        existing = next(csv.reader(f), [])
    if existing and existing != fields:
        raise SystemExit(f"CSV header mismatch in {dest}:\n  file: {existing}\n  need: {fields}")
    new = False
else:
    new = True
row = {k: "" for k in fields}
row.update(stamp=stamp, batch_index=bidx, label=label, robots=nrobots,
           coordination=coord, allocation=alloc, algorithm=algorithm,
           mover_patience=patience, jobs=jobs, note=note)
with open(dest, "a", newline="") as f:
    w = csv.DictWriter(f, fieldnames=fields)
    if new: w.writeheader()
    w.writerow(row)
PY
}

run_one() {
  local label="$1" nrobots="$2" coord="$3" alloc="$4" jobs="$5" repeat="$6" bidx="$7"
  local robots launch_cmd trial_cmd start_stamp n0 n1
  robots="$(robot_list "$nrobots")"
  start_stamp=$(date +%Y-%m-%dT%H:%M:%S)
  A2_RUN_TAG="fleet_$$_${bidx}"
  export A2_RUN_TAG
  launch_cmd=(ros2 launch factory_bot demo.launch.py
    "gui:=false" "dashboard:=false" "cameras:=false"
    "mover_patience:=${PATIENCE}" "robots:=${robots}"
    "coordination:=${coord}" "allocation:=${alloc}" "algorithm:=${ALGORITHM}")
  trial_cmd=(ros2 run factory_bot fleet_trial
    --robots "$robots" --jobs "$jobs" --ready "$READY" --timeout "$TIMEOUT"
    --coordination "$coord" --allocation "$alloc" --algorithm "$ALGORITHM"
    --mover_patience "$PATIENCE" --label "$label" --output "$OUT"
    --batch-index "$bidx" --stamp "$start_stamp"
    --ros-args -p use_sim_time:=true)

  if [[ "$DRY" -eq 1 ]]; then
    printf 'LAUNCH %s\n' "${launch_cmd[*]}"
    printf 'TRIAL  %s\n' "${trial_cmd[*]}"
    return 0
  fi

  n0=$(count_rows)
  local log="/tmp/fleet_trial_${label}_$$.log"
  local t0=$SECONDS
  local wall_limit=$(( READY + TIMEOUT * 3 ))
  ( exec 9<&-; export A2_RUN_TAG; setsid xvfb-run -a -s "-screen 0 1280x720x24" \
      "${launch_cmd[@]}" >"$log" 2>&1 </dev/null ) &
  LAUNCHER=$!
  echo "== $label repeat $repeat batch_index=$bidx launch pid=$LAUNCHER (wall ${wall_limit}s)"
  local rc=0 killed=0
  ( exec 9<&-; export A2_RUN_TAG; "${trial_cmd[@]}" ) &
  TRIAL=$!
  while kill -0 "$TRIAL" 2>/dev/null; do
    if (( SECONDS - t0 >= wall_limit )); then
      kill_tree "$TRIAL" TERM; sleep 2; kill_tree "$TRIAL" KILL
      killed=1
      break
    fi
    sleep 2
  done
  wait "$TRIAL" 2>/dev/null || rc=$?
  TRIAL=""
  stop_run "$LAUNCHER"
  n1=$(count_rows)
  local elapsed=$((SECONDS - t0))

  if [[ "$killed" -eq 1 ]]; then
    if [[ "$n1" -eq "$n0" ]]; then
      append_killed_fleet "$label" "$nrobots" "$coord" "$alloc" "$jobs" \
        "killed: wall-clock limit" "$bidx" "$start_stamp" || return 99
      n1=$(count_rows)
    fi
    echo "== $label repeat $repeat KILLED after ${elapsed}s wall"
  elif [[ "$rc" -ne 0 ]]; then
    if [[ "$n1" -eq "$n0" ]]; then
      append_killed_fleet "$label" "$nrobots" "$coord" "$alloc" "$jobs" \
        "launch failed (rc=$rc)" "$bidx" "$start_stamp" || return 99
      n1=$(count_rows)
    fi
  fi

  if [[ "$n1" -lt $((n0 + 1)) ]]; then
    echo "FATAL: no CSV row written for $label repeat $repeat" >&2
    return 99
  fi
  echo "== $label repeat $repeat done in ${elapsed}s wall (rc=$rc; row ensured)"

  if ! verify_clean; then
    echo "FATAL: unclean after $label; stopping batch" >&2
    return 99
  fi
  return 0
}

if [[ "$DRY" -eq 0 ]]; then
  take_lock
  check_out_header
  A2_RUN_TAG="fleet_$$_boot"; export A2_RUN_TAG
  stop_run ""
  if ! verify_clean; then
    sleep 2
    stop_run ""
    verify_clean || { echo "FATAL: could not clear leftover processes before batch" >&2; exit 1; }
  fi
  set +u
  # shellcheck disable=SC1091
  source "$ROOT/env.sh" || { echo "FATAL: env.sh failed" >&2; exit 1; }
  set -u
  mkdir -p "$(dirname "$OUT")"
fi

LABELS=(); NROBOTS=(); COORDS=(); ALLOCS=(); JOBS=(); REPS=()
max_rep=0
for line in "${CONFIGS[@]}"; do
  IFS='|' read -r label nrobots coord alloc jobs repeats <<<"$line"
  if [[ -n "$FILTER" ]]; then
    keep=0
    IFS=',' read -r -a _filt <<<"$FILTER"
    for pat in "${_filt[@]}"; do
      [[ "$label" == $pat ]] && keep=1 && break
    done
    [[ "$keep" -eq 1 ]] || continue
  fi
  if [[ -n "$REPEATS_OVERRIDE" ]]; then
    repeats="$REPEATS_OVERRIDE"
  fi
  LABELS+=("$label"); NROBOTS+=("$nrobots"); COORDS+=("$coord")
  ALLOCS+=("$alloc"); JOBS+=("$jobs"); REPS+=("$repeats")
  (( repeats > max_rep )) && max_rep=$repeats
done

for ((i = 1; i <= max_rep; i++)); do
  for ((c = 0; c < ${#LABELS[@]}; c++)); do
    label="${LABELS[$c]}"; nrobots="${NROBOTS[$c]}"; coord="${COORDS[$c]}"
    alloc="${ALLOCS[$c]}"; jobs="${JOBS[$c]}"; repeats="${REPS[$c]}"
    NROBOTS_CUR="$nrobots"; COORD_CUR="$coord"; ALLOC_CUR="$alloc"; JOBS_CUR="$jobs"
    if (( i > repeats )); then
      continue
    fi
    if already_done "$label" "$i"; then
      echo "== config $label repeat $i/$repeats skipped (already in $OUT)"
      continue
    fi
    BATCH_INDEX=$((BATCH_INDEX + 1))
    echo "== config $label repeat $i/$repeats (batch_index=$BATCH_INDEX)"
    run_one "$label" "$nrobots" "$coord" "$alloc" "$jobs" "$i" "$BATCH_INDEX"
    rc=$?
    if (( rc == 99 )); then
      echo "FATAL: stopping batch" >&2
      exit 1
    elif (( rc != 0 )); then
      echo "WARN: $label repeat $i rc=$rc" >&2
    fi
  done
done
