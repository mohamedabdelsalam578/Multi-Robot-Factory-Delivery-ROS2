#!/usr/bin/env bash
# AI-assisted (Assignment 2): headless single-robot nav_test tour batch
# fleet_sim + navigation only. GAZEBO_LOCK_HELD=1 skips taking the lock.
set -uo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd -P)"
OUT="$ROOT/results/assignment2/gazebo_tours.csv"
REPEATS=3
DRY=0
REDO=0
READY_SLEEP=120
GOAL_TIMEOUT=270
TOUR="TOOL_CRIB,STORES,ASSEMBLY_A,ASSEMBLY_B,HOME_1"
LAUNCHER=""
NAVTEST=""
A2_RUN_TAG=""
BATCH_INDEX=0

TOUR_HEADER="robot,name,algorithm,controller,result,plan_ms,expanded,path_m,travel_s,driven_m,goal_error_m,heading_error_deg,cross_track_mean_m,cross_track_max_m,min_front_m,blocked_count,replans,replan_ms,reason,planner_used,mode,repeat,sim_rtf,astar_fallbacks,stamp,batch_index"

MODES=(
  "astar+pure_pursuit"
  "qlearning_c+pure_pursuit"
  "double_dqn_c"
  "double_dqn_c_v2"
  "ppo_c"
  "ppo_c_v2"
  "pso_c"
  "hybrid_ppo_c"
)

usage() {
  echo "usage: $0 [--output PATH] [--modes CSV] [--repeats N] [--tour CSV] [--dry-run] [--redo]" >&2
  echo "Takes /tmp/gazebo.lock itself. If a caller already holds it, set GAZEBO_LOCK_HELD=1." >&2
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --output) OUT="$2"; shift 2 ;;
    --modes) IFS=',' read -r -a MODES <<<"$2"; shift 2 ;;
    --repeats) REPEATS="$2"; shift 2 ;;
    --tour) TOUR="$2"; shift 2 ;;
    --ready-sleep) READY_SLEEP="$2"; shift 2 ;;
    --dry-run) DRY=1; shift ;;
    --redo) REDO=1; shift ;;
    -h|--help) usage; exit 0 ;;
    *) echo "unknown arg: $1" >&2; usage; exit 2 ;;
  esac
done

mode_params() {
  local mode="$1"
  case "$mode" in
    *+*) echo "${mode%%+*} ${mode#*+}" ;;
    *) echo "none $mode" ;;
  esac
}

launch_params() {
  local mode="$1"
  case "$mode" in
    *+*) echo "${mode%%+*} ${mode#*+}" ;;
    *) echo "astar $mode" ;;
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
  local launcher="$1" pid
  if [[ -n "${NAVTEST:-}" ]]; then
    kill_tree "$NAVTEST" TERM; sleep 2; kill_tree "$NAVTEST" KILL
    NAVTEST=""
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
  ros2 daemon stop >/dev/null 2>&1 || true
  LAUNCHER=""
}

verify_clean() {
  local left pids
  pids=$(exec 9<&-; workspace_pids)
  left=$(printf '%s\n' "$pids" | grep -c . || true)
  if [[ "$left" != "0" ]]; then
    echo "FATAL: $left leftover processes after stop; refusing next run" >&2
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
  local L="${LAUNCHER:-}" N="${NAVTEST:-}"
  LAUNCHER=""; NAVTEST=""
  [[ -n "$N" ]] && kill_tree "$N" TERM && sleep 1 && kill_tree "$N" KILL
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
  if [[ "$existing" != "$TOUR_HEADER" ]]; then
    echo "CSV header mismatch in $OUT:" >&2
    echo "  file: $existing" >&2
    echo "  need: $TOUR_HEADER" >&2
    exit 1
  fi
}

already_done() {
  local mode="$1" repeat="$2"
  [[ "$REDO" -eq 1 || "$DRY" -eq 1 || ! -f "$OUT" ]] && return 1
  python3 - "$OUT" "$mode" "$repeat" <<'PY'
import csv, sys
path, mode, rep = sys.argv[1:4]
# Only a finished nav_test tour counts; NOT_STARTED / KILLED are retried on resume.
skip = {"NOT_STARTED", "KILLED"}
with open(path, newline="") as f:
    for row in csv.DictReader(f):
        if row.get("mode") == mode and str(row.get("repeat")) == str(rep):
            if (row.get("result") or "") not in skip:
                sys.exit(0)
sys.exit(1)
PY
}

wait_localized() {
  local budget="${1:-180}"
  python3 - "$budget" <<'PY'
import sys, time
import rclpy
from rclpy.node import Node
from rosgraph_msgs.msg import Clock
from std_msgs.msg import Bool

budget = float(sys.argv[1])
rclpy.init()
n = Node("tour_ready_wait")
clock_ok = [False]
loc = [None]
n.create_subscription(Clock, "/clock", lambda _m: clock_ok.__setitem__(0, True), 10)
n.create_subscription(Bool, "/robot1/localization_ok", lambda m: loc.__setitem__(0, bool(m.data)), 10)
t0 = time.time()
while time.time() - t0 < budget:
    rclpy.spin_once(n, timeout_sec=0.2)
    if clock_ok[0] and loc[0] is True:
        print(f"ready: clock+localization_ok after {time.time()-t0:.1f}s wall")
        n.destroy_node(); rclpy.try_shutdown(); sys.exit(0)
print(f"NOT ready after {budget}s (clock={clock_ok[0]} loc={loc[0]})", file=sys.stderr)
n.destroy_node(); rclpy.try_shutdown(); sys.exit(1)
PY
}

read_sim_time() {
  # Up to 3 attempts with increasing timeout; stdout is only the float (or empty).
  local attempt to v
  for attempt in 1 2 3; do
    to=$((8 + attempt * 8))   # 16, 24, 32 s
    v="$({ timeout "$to" ros2 topic echo /clock --once 2>/dev/null || true; } | python3 -c '
from factory_bot.tour_sim_rtf import parse_clock_echo
import sys
x = parse_clock_echo(sys.stdin.read())
print("" if x is None else f"{x:.6f}")
')"
    if [[ -n "$v" ]]; then
      echo "$v"
      return 0
    fi
    sleep 1
  done
  echo ""
  return 0
}

merge_tour_rows() {
  local tmp="$1" mode="$2" repeat="$3" dest="$4" rtf="$5" bidx="$6" stamp="$7" rtf_note="${8:-}"
  python3 - "$tmp" "$mode" "$repeat" "$dest" "$rtf" "$bidx" "$stamp" "$rtf_note" <<'PY'
import csv, os, sys
tmp, mode, repeat, dest, rtf, bidx, stamp, rtf_note = sys.argv[1:9]
fields = ["robot","name","algorithm","controller","result","plan_ms","expanded","path_m",
          "travel_s","driven_m","goal_error_m","heading_error_deg","cross_track_mean_m",
          "cross_track_max_m","min_front_m","blocked_count","replans","replan_ms","reason",
          "planner_used","mode","repeat","sim_rtf","astar_fallbacks","stamp","batch_index"]
if not os.path.exists(tmp):
    sys.exit(0)
with open(tmp, newline="") as f:
    rows = list(csv.DictReader(f))
if not rows:
    sys.exit(0)
if os.path.exists(dest) and os.path.getsize(dest) > 0:
    with open(dest, newline="") as f:
        existing = next(csv.reader(f), [])
    if existing and existing != fields:
        raise SystemExit(f"CSV header mismatch in {dest}:\n  file: {existing}\n  need: {fields}")
    new = False
else:
    new = True
METRIC = ("plan_ms", "expanded", "path_m", "travel_s", "driven_m", "goal_error_m",
          "heading_error_deg", "cross_track_mean_m", "cross_track_max_m", "min_front_m",
          "blocked_count", "replans", "replan_ms")
os.makedirs(os.path.dirname(os.path.abspath(dest)) or ".", exist_ok=True)
with open(dest, "a", newline="") as f:
    w = csv.DictWriter(f, fieldnames=fields)
    if new:
        w.writeheader()
    for row in rows:
        row = dict(row)
        if row.get("result") == "TIMEOUT":
            for k in METRIC:
                if k in row:
                    row[k] = ""
            if not row.get("reason"):
                row["reason"] = "nav_test timeout"
        if rtf_note:
            row["reason"] = (row.get("reason") + "; " if row.get("reason") else "") + rtf_note
        row["mode"] = mode
        row["repeat"] = repeat
        row["sim_rtf"] = rtf
        row["stamp"] = stamp
        row["batch_index"] = bidx
        used = (row.get("planner_used") or "").strip()
        req = (row.get("algorithm") or "").strip()
        if used and req and used != req and req != "none":
            row["astar_fallbacks"] = "1"
        else:
            row["astar_fallbacks"] = row.get("astar_fallbacks") or "0"
        w.writerow({k: row.get(k, "") for k in fields})
PY
}

tour_yaml() {
  python3 -c 'import sys; xs=[s.strip() for s in sys.argv[1].split(",") if s.strip()]; print(repr(xs))' "$TOUR"
}

append_killed_rows() {
  # result: NOT_STARTED (never ready / no CSV) or KILLED (wall-clock) — never TIMEOUT.
  local mode="$1" repeat="$2" note="$3" bidx="$4" stamp="$5" rtf="${6:-}" result="${7:-NOT_STARTED}"
  python3 - "$OUT" "$mode" "$repeat" "$note" "$TOUR" "$bidx" "$stamp" "$rtf" "$result" <<'PY'
import csv, os, sys
dest, mode, rep, note, tour, bidx, stamp, rtf, result = sys.argv[1:10]
legs = [s.strip() for s in tour.split(",") if s.strip()]
fields = ["robot","name","algorithm","controller","result","plan_ms","expanded","path_m",
          "travel_s","driven_m","goal_error_m","heading_error_deg","cross_track_mean_m",
          "cross_track_max_m","min_front_m","blocked_count","replans","replan_ms","reason",
          "planner_used","mode","repeat","sim_rtf","astar_fallbacks","stamp","batch_index"]
os.makedirs(os.path.dirname(os.path.abspath(dest)) or ".", exist_ok=True)
if os.path.exists(dest) and os.path.getsize(dest) > 0:
    with open(dest, newline="") as f:
        existing = next(csv.reader(f), [])
    if existing and existing != fields:
        raise SystemExit(f"CSV header mismatch in {dest}:\n  file: {existing}\n  need: {fields}")
    new = False
else:
    new = True
with open(dest, "a", newline="") as f:
    w = csv.DictWriter(f, fieldnames=fields)
    if new: w.writeheader()
    for name in legs:
        row = {k: "" for k in fields}
        row.update(robot="robot1", name=name, result=result, reason=note,
                   mode=mode, repeat=rep, stamp=stamp, batch_index=bidx, sim_rtf=rtf)
        w.writerow(row)
PY
}

if [[ "$DRY" -eq 0 ]]; then
  take_lock
  check_out_header
  A2_RUN_TAG="tour_$$_boot"; export A2_RUN_TAG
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

for ((i = 1; i <= REPEATS; i++)); do
  for mode in "${MODES[@]}"; do
    read -r ALG CTRL <<<"$(mode_params "$mode")"
    read -r L_ALG L_CTRL <<<"$(launch_params "$mode")"
    if [[ "$DRY" -eq 1 ]]; then
      if [[ "$i" -eq 1 ]]; then
        echo "LAUNCH ros2 launch factory_bot fleet_sim.launch.py gui:=false cameras:=false robots:=robot1 movers:=true mover_patience:=8.0"
        echo "LAUNCH ros2 launch factory_bot navigation.launch.py robots:=robot1 algorithm:=${L_ALG} controller:=${L_CTRL}"
      fi
      echo "NAV_TEST mode=$mode repeat=$i algorithm:=$ALG controller:=$CTRL tour=$TOUR"
      continue
    fi
    if already_done "$mode" "$i"; then
      echo "== mode $mode repeat $i skipped (already in $OUT)"
      continue
    fi
    BATCH_INDEX=$((BATCH_INDEX + 1))
    start_stamp=$(date +%Y-%m-%dT%H:%M:%S)
    A2_RUN_TAG="tour_$$_${BATCH_INDEX}"
    export A2_RUN_TAG

    log="/tmp/nav_tours_${mode//\//_}_$$.log"
    ( exec 9<&-; export A2_RUN_TAG; setsid xvfb-run -a -s "-screen 0 1280x720x24" bash -c "
      set +u; source '$ROOT/env.sh'; set -u
      export A2_RUN_TAG='$A2_RUN_TAG'
      ros2 launch factory_bot fleet_sim.launch.py \
        gui:=false cameras:=false robots:=robot1 movers:=true mover_patience:=8.0 &
      sim=\$!
      sleep 12
      ros2 launch factory_bot navigation.launch.py \
        robots:=robot1 algorithm:=${L_ALG} controller:=${L_CTRL} &
      nav=\$!
      wait \$sim \$nav
    " >"$log" 2>&1 </dev/null ) &
    LAUNCHER=$!
    echo "== mode $mode repeat $i batch_index=$BATCH_INDEX launch pid=$LAUNCHER"
    if ! wait_localized "$READY_SLEEP"; then
      echo "WARN: localization not ready" >&2
      append_killed_rows "$mode" "$i" "launch failed: not ready" "$BATCH_INDEX" "$start_stamp" "" "NOT_STARTED" || exit 1
      stop_run "$LAUNCHER"
      verify_clean || exit 1
      continue
    fi
    if ros2 node list 2>/dev/null | grep -E 'fleet_manager|traffic_manager|peer_' >/dev/null; then
      echo "ERROR: fleet/traffic/peer node present — tour must not use demo.launch" >&2
      append_killed_rows "$mode" "$i" "launch failed: fleet node present" "$BATCH_INDEX" "$start_stamp" "" "NOT_STARTED" || exit 1
      stop_run "$LAUNCHER"
      verify_clean || exit 1
      continue
    fi
    if pgrep -f "lib/factory_bot/nav_test" >/dev/null 2>&1; then
      echo "ERROR: leftover nav_test node before repeat $i" >&2
      stop_run "$LAUNCHER"
      verify_clean || exit 1
      exit 1
    fi

    tour_param="$(tour_yaml)"
    legs=$(python3 -c 'import sys; print(len([s for s in sys.argv[1].split(",") if s.strip()]))' "$TOUR")
    wall_limit=$(( GOAL_TIMEOUT * legs * 3 ))
    t0=$SECONDS
    sim0=$(read_sim_time)
    tmp="/tmp/nav_test_${mode//\//_}_${i}_$$.csv"
    rm -f "$tmp"
    ( exec 9<&-; export A2_RUN_TAG; ros2 run factory_bot nav_test --ros-args \
      -p use_sim_time:=true \
      -p robot:=robot1 \
      -p "algorithm:=${ALG}" \
      -p "controller:=${CTRL}" \
      -p "tour:=${tour_param}" \
      -p "goal_timeout:=${GOAL_TIMEOUT}.0" \
      -p "output:=${tmp}" >"/tmp/nav_test_run_$$.log" 2>&1 ) &
    NAVTEST=$!
    deadline=$((SECONDS + wall_limit))
    killed=0
    while (( SECONDS < deadline )); do
      if [[ -f "$tmp" ]]; then
        n=$(python3 -c 'import csv,sys; print(sum(1 for _ in csv.DictReader(open(sys.argv[1]))))' "$tmp" 2>/dev/null || echo 0)
        if [[ "$n" -ge "$legs" ]]; then
          break
        fi
      fi
      if ! kill -0 "$NAVTEST" 2>/dev/null; then
        break
      fi
      sleep 2
    done
    # Re-count CSV before declaring a wall kill (CSV may land in the last poll window).
    if [[ -f "$tmp" ]]; then
      n=$(python3 -c 'import csv,sys; print(sum(1 for _ in csv.DictReader(open(sys.argv[1]))))' "$tmp" 2>/dev/null || echo 0)
      if [[ "$n" -ge "$legs" ]]; then
        killed=0
      elif kill -0 "$NAVTEST" 2>/dev/null && (( SECONDS >= deadline )); then
        killed=1
      fi
    elif kill -0 "$NAVTEST" 2>/dev/null && (( SECONDS >= deadline )); then
      killed=1
    fi
    if kill -0 "$NAVTEST" 2>/dev/null; then
      kill_tree "$NAVTEST" TERM; sleep 2; kill_tree "$NAVTEST" KILL
    fi
    wait "$NAVTEST" 2>/dev/null || true
    NAVTEST=""
    elapsed=$((SECONDS - t0))
    sim1=$(read_sim_time)
    rtf_note=""
    if [[ -z "$sim0" || -z "$sim1" ]]; then
      rtf=""
      rtf_note="sim_rtf blank: /clock sample failed"
    else
      rtf="$(python3 -c '
from factory_bot.tour_sim_rtf import format_sim_rtf
import sys
print(format_sim_rtf(sys.argv[1], sys.argv[2], sys.argv[3]))
' "${sim0:-}" "${sim1:-}" "$elapsed")"
      if [[ -z "$rtf" ]]; then
        rtf_note="sim_rtf blank: bad sim/wall span"
      fi
    fi

    if [[ "$killed" -eq 1 ]]; then
      note="killed: wall-clock limit"
      [[ -n "$rtf_note" ]] && note="$note; $rtf_note"
      append_killed_rows "$mode" "$i" "$note" "$BATCH_INDEX" "$start_stamp" "$rtf" "KILLED" || exit 1
      echo "== mode $mode repeat $i KILLED after ${elapsed}s wall"
    elif [[ ! -f "$tmp" ]]; then
      echo "== mode $mode repeat $i FAILED (no CSV)" >&2
      note="nav_test failed to write CSV"
      [[ -n "$rtf_note" ]] && note="$note; $rtf_note"
      append_killed_rows "$mode" "$i" "$note" "$BATCH_INDEX" "$start_stamp" "$rtf" "NOT_STARTED" || exit 1
    else
      merge_tour_rows "$tmp" "$mode" "$i" "$OUT" "$rtf" "$BATCH_INDEX" "$start_stamp" "$rtf_note" || exit 1
      echo "== mode $mode repeat $i done in ${elapsed}s wall rtf=${rtf:-blank} -> $OUT"
    fi
    stop_run "$LAUNCHER"
    if ! verify_clean; then
      echo "FATAL: unclean after $mode; stopping batch" >&2
      exit 1
    fi
  done
done
