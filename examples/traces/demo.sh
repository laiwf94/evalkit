#!/usr/bin/env bash
# Production traces end to end: a booking application and its agent, both
# traced with evalkit's Python SDK, send 10,000 conversations over 60 simulated
# hours to `evalkit serve`. Online evaluators score a 5% sample (a regex, and a
# judge under a daily budget that runs out), the agent starts booking without
# looking at the free tables at hour 44, a drift monitor raises one alert as a
# signed webhook, and the failing conversations are promoted into a dataset
# that a regression run replays against the fixed agent and the broken one.
# Needs no API key: the judge's model is a fake in examples/traces/replay.py.
# Uses a throwaway SQLite database. Its checks need the full 10,000
# conversations: a smaller TRACES replays faster, but too few are scored for
# the monitor to fire or the judge's budget to run out, so it stops there.
set -euo pipefail
cd "$(dirname "$0")/../.."

EVALKIT=${EVALKIT:-"uv run evalkit"}
TRACES=${TRACES:-10000}
WORK=$(mktemp -d)
PIDS=()
cleanup() {
  for pid in "${PIDS[@]}"; do kill "$pid" 2>/dev/null || true; done
  rm -rf "$WORK"
}
trap cleanup EXIT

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
secret() { uv run python -c 'import secrets; print(secrets.token_hex(24))'; }
free_port() {
  uv run python -c 'import socket; s = socket.socket(); s.bind(("127.0.0.1", 0)); print(s.getsockname()[1])'
}
# Start a reference agent; its port is written to $WORK/agent-NAME.port.
agent() {
  local file="$WORK/agent-$1.port"
  shift
  uv run python examples/agent_server.py --port 0 --port-file "$file" "$@" >/dev/null 2>&1 &
  PIDS+=($!)
  for _ in $(seq 1 100); do [ -s "$file" ] && break; sleep 0.1; done
  if [ ! -s "$file" ]; then
    echo "the reference agent did not start" >&2
    exit 1
  fi
}
endpoints() {
  printf '[endpoints.booker]\nurl = "http://127.0.0.1:%s/v1/step"\nallow_private = true\n' "$1"
}

export EVALKIT_DATABASE_URL="sqlite:///$WORK/traces.db"
TOKEN=$(secret)
export EVALKIT_API_TOKENS=$TOKEN
export EVALKIT_DEMO_WEBHOOK_SECRET
EVALKIT_DEMO_WEBHOOK_SECRET=$(secret)
export EVALKIT_TRACES_FILE=examples/traces/traces.toml
export EVALKIT_ONLINE_FILE=examples/traces/online.toml
export EVALKIT_PRICES_FILE=examples/traces/prices.toml

step "evalkit serve: the trace receiver, queueing 5% of conversations for each online evaluator"
PORT=$(free_port)
# Scoring and drift checks run in replay.py, on the simulated clock, so the
# server runs no worker of its own.
EVALKIT_PORT=$PORT EVALKIT_MAX_ACTIVE_RUNS=0 $EVALKIT serve >/dev/null 2>"$WORK/serve.log" &
PIDS+=($!)
for _ in $(seq 1 100); do
  if uv run python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:$PORT/healthz')" 2>/dev/null; then
    break
  fi
  sleep 0.2
done
echo "listening on 127.0.0.1:$PORT"

step "$TRACES conversations over 60 simulated hours; the agent starts booking blind at hour 44"
uv run python examples/traces/replay.py --api "http://127.0.0.1:$PORT" --token "$TOKEN" \
  --work "$WORK" --traces "$TRACES" --summary "$WORK/summary.json"
# Written by replay.py: the judge's provider and the monitor's webhook, on the
# ports it picked.
export EVALKIT_PROVIDERS_FILE="$WORK/providers.toml"
export EVALKIT_DRIFT_FILE="$WORK/drift.toml"

step "The drift monitor and its alert"
$EVALKIT drift status | sed -n '1,8p'
$EVALKIT alerts list

step "Promote the failed bookings into conversation cases"
FILTER='name = "invoke_agent booker" and score.booked < 1 and output ~ "did not go through"'
PROMOTE=(promote booking-regressions --filter "$FILTER" --max-turns 4
  --goal "Get a table booked and come away with a confirmation code."
  --success "confirmation BK-")
$EVALKIT "${PROMOTE[@]}" --dry-run | sed -n '1,11p'
$EVALKIT "${PROMOTE[@]}" --json > "$WORK/promotion.json"
GENERATION=$(uv run python -c 'import json, sys; print(json.load(open(sys.argv[1]))["generation"])' \
  "$WORK/promotion.json")
$EVALKIT drafts approve "$GENERATION" --all

step "The regression run: the fixed agent, then the agent that books blind"
agent fixed
agent blind --skip-lookup
endpoints "$(cat "$WORK/agent-fixed.port")" > "$WORK/fixed.toml"
endpoints "$(cat "$WORK/agent-blind.port")" > "$WORK/blind.toml"
EVALKIT_HTTP_TARGETS_FILE="$WORK/fixed.toml" \
  $EVALKIT run examples/traces/regression.toml --label fixed | grep -E "^run|^cases|^resolved"
EVALKIT_HTTP_TARGETS_FILE="$WORK/blind.toml" \
  $EVALKIT run examples/traces/regression.toml --label blind | grep -E "^run|^cases|^resolved"
$EVALKIT show label:fixed --json > "$WORK/fixed.json"
uv run python - "$WORK/fixed.json" <<'PY'
import json, sys
run = json.load(open(sys.argv[1]))
(metric,) = run["metrics"]
if run["cases_total"] < 10 or metric["mean"] != 1.0:
    sys.exit(f"the fixed agent resolved {metric['mean']:.0%} of {run['cases_total']} promoted cases")
PY

step "Gate the blind agent on the promoted failures"
expect 1 $EVALKIT gate label:fixed label:blind

step "One alert after the drop, delivered signed; the judge within budget; the failures now a regression run"
