#!/usr/bin/env bash
# Datasets end to end: draft 52 cases from ten help-centre documents, drop the
# two near-duplicates and approve the other 50 into a new dataset, run the
# support assistant in production on them, have three simulated annotators
# grade its answers through the API, report their agreement and calibrate the
# grader against their labels, then run the build under review, gate it on a
# topic slice the average hides, and cluster its failures against production's.
# Needs no API key: every model is a fake in examples/datasets/server.py. Uses
# a throwaway SQLite database.
set -euo pipefail
cd "$(dirname "$0")/../.."

EVALKIT=${EVALKIT:-"uv run evalkit"}
WORK=$(mktemp -d)
SERVER_PID=
API_PID=
cleanup() {
  if [ -n "$API_PID" ]; then kill "$API_PID" 2>/dev/null || true; fi
  if [ -n "$SERVER_PID" ]; then kill "$SERVER_PID" 2>/dev/null || true; fi
  rm -rf "$WORK"
}
trap cleanup EXIT
export EVALKIT_DATABASE_URL="sqlite:///$WORK/datasets.db"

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

uv run python examples/datasets/server.py --port 0 --port-file "$WORK/port" 2>/dev/null &
SERVER_PID=$!
for _ in $(seq 1 100); do [ -s "$WORK/port" ] && break; sleep 0.1; done
if [ ! -s "$WORK/port" ]; then
  echo "the dataset fakes did not start" >&2
  exit 1
fi
PORT=$(cat "$WORK/port")
# Operator config: the checked-in file on the port the server picked.
sed "s/:8767/:$PORT/" examples/datasets/providers.toml > "$WORK/providers.toml"
export EVALKIT_PROVIDERS_FILE="$WORK/providers.toml"
export EVALKIT_PRICES_FILE=examples/datasets/prices.toml

step "Draft cases from the ten help-centre documents"
$EVALKIT generate examples/datasets/generate.toml
GENERATION=$($EVALKIT drafts list --dataset help-centre --json \
  | uv run python -c 'import json, sys; print(json.load(sys.stdin)[0]["id"])')
$EVALKIT drafts show "$GENERATION" --status duplicate

step "Approve every pending draft: the first version of help-centre"
$EVALKIT drafts approve "$GENERATION" --all --note "50 generated cases, reviewed"
$EVALKIT dataset log help-centre

step "The support assistant in production on the 50 cases, graded against their references"
$EVALKIT run examples/datasets/support.toml

step "Three annotators grade the same answers through the API"
API_PORT=$(uv run python -c 'import socket; s = socket.socket(); s.bind(("127.0.0.1", 0)); print(s.getsockname()[1])')
TOKEN=demo-annotators-0123456789
EVALKIT_API_TOKENS=$TOKEN EVALKIT_PORT=$API_PORT $EVALKIT serve 2>/dev/null &
API_PID=$!
for _ in $(seq 1 100); do
  curl -fsS "http://127.0.0.1:$API_PORT/healthz" > /dev/null 2>&1 && break
  sleep 0.1
done
uv run python examples/datasets/annotators.py --url "http://127.0.0.1:$API_PORT" \
  --token "$TOKEN" --run label:support --queue examples/datasets/queue.toml
kill "$API_PID"
wait "$API_PID" 2>/dev/null || true
API_PID=

step "How far the annotators agree"
$EVALKIT annotate agreement support-review

step "Calibrate the grader against the final labels"
$EVALKIT annotate export support-review -o "$WORK/labels.jsonl"
$EVALKIT calibrate --judge examples/datasets/judge.toml "$WORK/labels.jsonl" --json > "$WORK/calibration.json"
$EVALKIT calibrate --judge examples/datasets/judge.toml "$WORK/labels.jsonl"
uv run python - "$WORK/calibration.json" <<'EOF'
import json, sys
report = json.load(open(sys.argv[1]))
if report["weighted_kappa"] < 0.6:
    sys.exit(f"the grader agrees with the annotators at weighted kappa {report['weighted_kappa']:.3f}, below 0.6")
EOF

step "The build under review, with the same grader"
$EVALKIT run examples/datasets/support-next.toml

step "Gate it: no change over all 50 cases, but the shipping answers got worse"
expect 1 $EVALKIT gate label:support label:support-next --rules examples/datasets/gate.toml

step "What the failures have in common, against the build in production"
$EVALKIT report clusters label:support-next --baseline label:support --config examples/datasets/clusters.toml

step "The gate exited 1 on the shipping slice: the new build's index serves the old delivery prices and times"
