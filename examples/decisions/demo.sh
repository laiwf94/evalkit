#!/usr/bin/env bash
# Decision statistics end to end: a 60-case pilot of the build under review
# against the build in production, evalkit plan sizing the dataset to catch a
# 5-point regression with 80% power, the planned run catching the regression
# the server plants, evalkit gate-run stopping a broken build after a fraction
# of its cases, and a tournament ranking six candidates by pairwise judging.
# Needs no API key: every model is a fake in examples/decisions/server.py.
# Uses a throwaway SQLite database.
set -euo pipefail
cd "$(dirname "$0")/../.."

EVALKIT=${EVALKIT:-"uv run evalkit"}
WORK=$(mktemp -d)
SERVER_PID=
cleanup() {
  if [ -n "$SERVER_PID" ]; then kill "$SERVER_PID" 2>/dev/null || true; fi
  rm -rf "$WORK"
}
trap cleanup EXIT
export EVALKIT_DATABASE_URL="sqlite:///$WORK/decisions.db"

step() { printf '\n== %s\n' "$*"; }
expect() {
  local want=$1
  shift
  set +e
  "$@"
  local code=$?
  set -e
  if [ "$code" -ne "$want" ]; then
    echo "expected exit code $want from: $*, got $code" >&2
    exit 1
  fi
}

# Every answer takes 100 ms, as a model's would, so stopping early saves calls.
uv run python examples/decisions/server.py --latency-ms 100 --port 0 \
  --port-file "$WORK/port" 2>/dev/null &
SERVER_PID=$!
for _ in $(seq 1 100); do [ -s "$WORK/port" ] && break; sleep 0.1; done
if [ ! -s "$WORK/port" ]; then
  echo "the decision fakes did not start" >&2
  exit 1
fi
PORT=$(cat "$WORK/port")
# Operator config: the checked-in file on the port the server picked.
sed "s/:8768/:$PORT/" examples/decisions/providers.toml > "$WORK/providers.toml"
export EVALKIT_PROVIDERS_FILE="$WORK/providers.toml"
export EVALKIT_PRICES_FILE=examples/decisions/prices.toml

step "Pilot: 60 questions, the build in production and the build under review"
$EVALKIT dataset import sums examples/decisions/pilot.jsonl --description "pilot, 60 cases"
$EVALKIT run examples/decisions/production.toml --label pilot-production | grep -E "^run|^correct"
$EVALKIT run examples/decisions/review.toml --label pilot-review | grep -E "^run|^correct"

step "Plan: how many cases catch a 5-point drop with 80% power"
$EVALKIT plan label:pilot-production label:pilot-review --effect 0.05
$EVALKIT plan label:pilot-production label:pilot-review --effect 0.05 --json > "$WORK/plan.json"
CASES=$(uv run python - "$WORK/plan.json" <<'PY'
import json, sys
plan = json.load(open(sys.argv[1]))["plans"][0]
if abs(plan["simulated_power"] - 0.8) > 0.03:
    sys.exit(f"Monte Carlo power at the planned size is {plan['simulated_power']:.1%}, not 80% +/- 3 points")
if not 60 < plan["cases"] <= 600:
    sys.exit(f"the plan asks for {plan['cases']} cases; sums.jsonl has 600")
print(plan["cases"])
PY
)

step "The planned dataset: the first $CASES of the 600 questions in sums.jsonl"
head -n "$CASES" examples/decisions/sums.jsonl > "$WORK/planned.jsonl"
$EVALKIT dataset import sums "$WORK/planned.jsonl" --description "planned: $CASES cases"
$EVALKIT run examples/decisions/production.toml | grep -E "^run|^cases|^correct|^cost"
$EVALKIT run examples/decisions/review.toml | grep -E "^run|^cases|^correct|^cost"

step "Gate the build under review on the planned size: the 5-point regression is caught"
expect 1 $EVALKIT gate label:production label:review

step "A broken build through evalkit gate-run: checked every 20 cases, stopped once it is clear"
expect 1 $EVALKIT gate-run label:production examples/decisions/broken.toml > "$WORK/gate-run.txt"
cat "$WORK/gate-run.txt"
# A stopped run is not completed, so it is shown by id rather than by label.
BROKEN=$(awk 'NR == 1 { print $4 }' "$WORK/gate-run.txt")
$EVALKIT show "$BROKEN" --json > "$WORK/broken.json"
uv run python - "$WORK/broken.json" <<'PY'
import json, sys
run = json.load(open(sys.argv[1]))
stop = run["sequential"]
if run["status"] != "stopped_early" or stop["skipped"] <= 0:
    sys.exit(f"gate-run did not stop early: {run['status']}, {stop['skipped']} cases not run")
PY

step "Six candidates on the planned questions, then a tournament to rank them"
$EVALKIT run examples/decisions/candidates.toml | grep -E "^matrix|^candidates|^dec-fake|^[a-z]+ +completed"
RUNS=()
for name in hazel maple cedar birch alder rowan; do RUNS+=("label:candidates[$name]"); done
$EVALKIT tournament "${RUNS[@]}" --judge examples/decisions/judge.toml --budget 2000 --seed 1 \
  --label six --json > "$WORK/tournament.json"
TOURNAMENT=$(uv run python - "$WORK/tournament.json" <<'PY'
import json, sys
report = json.load(open(sys.argv[1]))
order = [report["candidates"][s["candidate"]]["label"] for s in report["standings"]]
want = [f"candidates[{n}]" for n in ("cedar", "alder", "maple", "rowan", "birch", "hazel")]
if report["stop_reason"] != "settled" or order != want:
    sys.exit(f"the tournament ended {report['stop_reason']} with {order}, not the true order")
print(report["id"])
PY
)
$EVALKIT tournament --show "$TOURNAMENT"

step "Planned size caught the 5-point regression, gate-run stopped the broken build early, and the tournament settled in the true order"
