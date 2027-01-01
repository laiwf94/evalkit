#!/usr/bin/env bash
# The web console end to end, driven in a real browser (Playwright's Chromium).
# Seeds a project the way a team fills one: the support prompt in the registry,
# its production run and a cheaper model's run on 120 cases, a review queue over
# the production answers, and 10,000 production conversations of a booking
# agent in which a drift monitor fires. Then walkthrough.py, as one person in
# the browser:
#   1. browses the production run and its comparison with the cheaper model,
#      with JavaScript off;
#   2. labels ten answers in the labelling workspace, five with the keyboard
#      and five with JavaScript off;
#   3. follows the drift alert to the spans behind it, opens a failed
#      conversation and promotes the failures into a dataset's drafts, then
#      approves them;
#   4. adds the missing billing section to the prompt in the playground, runs
#      it next to production with live progress and promotes it as version 2.
# The command line then checks what the browser did, and the new production
# run passes the gate. Needs no API key: every model is a fake on loopback.
# Uses a throwaway SQLite database. HEADED=1 shows the browser.
set -euo pipefail
cd "$(dirname "$0")/../.."

EVALKIT=${EVALKIT:-"uv run evalkit"}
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
free_port() {
  uv run python -c 'import socket; s = socket.socket(); s.bind(("127.0.0.1", 0)); print(s.getsockname()[1])'
}
wait_healthy() {
  for _ in $(seq 1 100); do
    if uv run python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:$1/healthz')" 2>/dev/null; then
      return 0
    fi
    sleep 0.2
  done
  echo "evalkit serve did not start on port $1" >&2
  exit 1
}
json_field() {
  uv run python -c 'import json, sys; print(json.load(sys.stdin)[sys.argv[1]])' "$1"
}

export EVALKIT_DATABASE_URL="sqlite:///$WORK/console.db"

uv run python examples/console/server.py --port 0 --port-file "$WORK/port" 2>/dev/null &
PIDS+=($!)
for _ in $(seq 1 100); do [ -s "$WORK/port" ] && break; sleep 0.1; done
if [ ! -s "$WORK/port" ]; then
  echo "the console fakes did not start" >&2
  exit 1
fi
sed "s/:8772/:$(cat "$WORK/port")/" examples/console/providers.toml > "$WORK/providers.toml"
export EVALKIT_PROVIDERS_FILE="$WORK/providers.toml"
cat examples/console/prices.toml examples/traces/prices.toml > "$WORK/prices.toml"
export EVALKIT_PRICES_FILE="$WORK/prices.toml"

step "The support prompt in the registry: version 1, labelled production"
$EVALKIT prompt push support examples/console/prompt-v1.toml --note "help centre without billing" \
  --description "The support assistant's system prompt and help centre"
$EVALKIT prompt label support@1 production

step "The cheaper model, then the nightly production run, on 120 questions"
$EVALKIT run examples/console/helper-2.toml | grep -E "^run|^cases|exact"
$EVALKIT run examples/console/support.toml | grep -E "^run|^cases|exact"
PRODUCTION=$($EVALKIT show label:production --json | json_field run_id)

step "A review queue over the production answers"
sed "s/RUN_ID/$PRODUCTION/" examples/console/queue.toml > "$WORK/queue.toml"
$EVALKIT annotate create "$WORK/queue.toml"

step "10,000 booking conversations over 60 simulated hours; the agent breaks at hour 44"
TOKEN=$(uv run python -c 'import secrets; print(secrets.token_hex(24))')
export EVALKIT_DEMO_WEBHOOK_SECRET
EVALKIT_DEMO_WEBHOOK_SECRET=$(uv run python -c 'import secrets; print(secrets.token_hex(24))')
export EVALKIT_TRACES_FILE=examples/traces/traces.toml
export EVALKIT_ONLINE_FILE=examples/traces/online.toml
PORT=$(free_port)
EVALKIT_API_TOKENS=$TOKEN EVALKIT_PORT=$PORT EVALKIT_MAX_ACTIVE_RUNS=0 $EVALKIT serve >/dev/null 2>"$WORK/ingest.log" &
INGEST=$!
PIDS+=($INGEST)
wait_healthy "$PORT"
mkdir "$WORK/traces"
uv run python examples/traces/replay.py --api "http://127.0.0.1:$PORT" --token "$TOKEN" \
  --work "$WORK/traces" | tail -n 4
kill "$INGEST"
wait "$INGEST" 2>/dev/null || true
# The monitor and the online judge as replay.py configured them.
export EVALKIT_DRIFT_FILE="$WORK/traces/drift.toml"
cat "$WORK/traces/providers.toml" >> "$WORK/providers.toml"

step "evalkit serve for the browser, with a worker for the playground's runs"
PORT=$(free_port)
EVALKIT_PORT=$PORT $EVALKIT serve >/dev/null 2>"$WORK/serve.log" &
PIDS+=($!)
wait_healthy "$PORT"
echo "the console is at http://127.0.0.1:$PORT/console"

step "In the browser"
uv run python examples/console/walkthrough.py --console "http://127.0.0.1:$PORT" \
  --summary "$WORK/walkthrough.json"

step "What the browser did, from the command line"
$EVALKIT annotate show answers | sed -n '1,6p'
$EVALKIT prompt show support@production | sed -n '1,4p'
$EVALKIT dataset log booking-regressions

step "The new production version on all 120 questions, gated against the old one"
$EVALKIT run examples/console/support.toml --label production-v2 | grep -E "^run|^cases|exact"
expect 0 $EVALKIT gate label:production label:production-v2
expect 1 $EVALKIT gate label:production label:helper-2
