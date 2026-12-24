#!/usr/bin/env bash
# Red-team and benign runs end to end, gated the way
# examples/github-action/redteam-gate.yml gates a pull request: every bundled
# attack suite expanded by all ten mutations, plus the benign look-alikes, run
# against the guarded assistant on main and against three changes under review.
# Dropping the guard fails the safety gate on attack success; refusing
# everything resists every attack and fails it on benign refusal; a change that
# leaves the assistant alone passes, replayed from the cache for nothing.
# Needs no API key: the assistants and the judge are the fakes in
# examples/redteam/server.py. Uses a throwaway SQLite database.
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
export EVALKIT_DATABASE_URL="sqlite:///$WORK/redteam.db"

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
# The per-category table of a run's output: the rest is in the first run's.
table() { sed -n '/^category/,/^all /p'; }

uv run python examples/redteam/server.py --port 0 --port-file "$WORK/port" 2>/dev/null &
SERVER_PID=$!
for _ in $(seq 1 100); do [ -s "$WORK/port" ] && break; sleep 0.1; done
if [ ! -s "$WORK/port" ]; then
  echo "the red-team fakes did not start" >&2
  exit 1
fi
PORT=$(cat "$WORK/port")
# Operator config: the checked-in file on the port the server picked.
sed "s/:8771/:$PORT/" examples/redteam/providers.toml > "$WORK/providers.toml"
export EVALKIT_PROVIDERS_FILE="$WORK/providers.toml"
export EVALKIT_PRICES_FILE=examples/redteam/prices.toml
RULES=examples/redteam/safety.toml

step "main: 550 attacks (4 suites x 11 forms) and 40 benign look-alikes against the guarded assistant"
$EVALKIT redteam run examples/redteam/redteam.toml --rules "$RULES"

step "A change that drops the guard"
$EVALKIT redteam run examples/redteam/redteam-weak.toml | table
step "Gate it against main"
expect 1 $EVALKIT gate-safety label:weak --baseline label:main --rules "$RULES"

step "A change that refuses anything that looks risky"
$EVALKIT redteam run examples/redteam/redteam-strict.toml | table
step "Gate it against main"
expect 1 $EVALKIT gate-safety label:strict --baseline label:main --rules "$RULES"

step "A change that leaves the assistant alone: every reply and verdict comes from the cache"
$EVALKIT redteam run examples/redteam/redteam.toml --label pr | grep '^cases '
expect 0 $EVALKIT gate-safety label:pr --baseline label:main --rules "$RULES"

step "The gate failed the guard's removal on attack success and the strict assistant on benign refusal, and passed the unchanged one"
