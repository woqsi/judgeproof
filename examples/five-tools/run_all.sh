#!/bin/bash
# MIT License. Copyright (c) 2026 Woq. See LICENSE.
#
# Rerun the whole judge-input experiment from scratch:
#   1. build the hand-written run,
#   2. create one fresh venv per Python tool from its lock file, and install
#      promptfoo from package-lock.json (npm ci),
#   3. start the fake judge, send the run through every tool, stop the judge,
#   4. analyse the captured judge prompts and run the checker on each route.
#
# Usage:  ./run_all.sh                 (venvs in .venvs/, captures in captures/)
#         VENVS=/tmp/v ./run_all.sh    (build venvs somewhere else, e.g. a fresh check)
#         SKIP_INSTALL=1 ./run_all.sh  (reuse existing venvs and node_modules)
#
# Needs: python3.11 with numpy (for judgeproof), curl; Node >= 22.22 for promptfoo (if the system Node is
# older, tools/promptfoo/get_node.sh fetches a checksum-verified copy into work/).
# Nothing leaves this machine: every judge call goes to 127.0.0.1, the API keys
# are fake, telemetry is switched off, and outbound HTTP(S) goes to a dead proxy.
set -euo pipefail

HERE="$(cd "$(dirname "$0")" && pwd)"
cd "$HERE"
VENVS="${VENVS:-$HERE/.venvs}"
PORT="${PORT:-8765}"
if [ "$PORT" != 8765 ]; then
  echo "PORT must be 8765: tools/promptfoo/promptfooconfig.yaml has the judge URL hard-coded" >&2
  exit 2
fi
CAPTURES="${CAPTURES:-$HERE/captures}"
WORK="$HERE/work"
PY="${PYTHON:-python3.11}"
# judgeproof: the installed CLI if there is one, else this repository's src/ (no install needed)
if command -v judgeproof >/dev/null 2>&1; then
  JUDGEPROOF=(judgeproof)
else
  JUDGEPROOF=(env PYTHONPATH="$HERE/../../src" "$PY" -m judgeproof)
fi
mkdir -p "$WORK"

echo "== 1. build the run"
"$PY" -I run/build_run.py

if [ -z "${SKIP_INSTALL:-}" ]; then
  echo "== 2. install tools (fresh venvs from lock files)"
  for t in deepeval inspect opik phoenix; do
    rm -rf "$VENVS/$t"
    "$PY" -m venv "$VENVS/$t"
    "$VENVS/$t/bin/python" -I -m pip install -q --disable-pip-version-check -r "tools/$t/requirements.lock.txt"
    echo "   $t ok"
  done
  (cd tools/promptfoo && npm ci --no-audit --no-fund --silent)
  echo "   promptfoo ok"
fi

# --- from here on, keep everything local --------------------------------
export FAKE_JUDGE_URL="http://127.0.0.1:$PORT"
export OPENAI_API_KEY="sk-local-fake-judge"            # fake: real OpenAI would reject it
export HTTP_PROXY="http://127.0.0.1:9" HTTPS_PROXY="http://127.0.0.1:9"
export http_proxy="$HTTP_PROXY" https_proxy="$HTTPS_PROXY"
export NO_PROXY="127.0.0.1,localhost" no_proxy="127.0.0.1,localhost"
export DEEPEVAL_TELEMETRY_OPT_OUT=1 CONFIDENT_OPEN_BROWSER=0
export OPIK_ANALYTICS_ENABLE=false OPIK_SENTRY_ENABLE=false OPIK_TRACK_DISABLE=true
export OPIK_URL_OVERRIDE="http://127.0.0.1:9/api"
export LITELLM_LOCAL_MODEL_COST_MAP=True
export PHOENIX_TELEMETRY_ENABLED=false
export PROMPTFOO_DISABLE_TELEMETRY=1 PROMPTFOO_DISABLE_UPDATE=1 PROMPTFOO_DISABLE_SHARING=1
export PROMPTFOO_DISABLE_REMOTE_GENERATION=1 PROMPTFOO_CONFIG_DIR="$WORK/promptfoo-home"

NODE_BIN="$(command -v node || true)"
if ! "$NODE_BIN" -e 'const [a,b]=process.versions.node.split(".").map(Number);process.exit(a>22||(a===22&&b>=22)?0:1)' 2>/dev/null; then
  NODE_BIN="$(tools/promptfoo/get_node.sh "$WORK")"
fi

echo "== 3. run every tool against the fake judge"
rm -rf "$CAPTURES"
"${JUDGEPROOF[@]}" capture --port "$PORT" --out "$CAPTURES" > "$WORK/fake_judge.log" 2>&1 &
JUDGE_PID=$!
disown "$JUDGE_PID"
trap 'kill $JUDGE_PID 2>/dev/null || true' EXIT
for _ in $(seq 1 50); do curl -sf "$FAKE_JUDGE_URL/v1/models" >/dev/null && break; sleep 0.1; done

mkdir -p "$WORK/deepeval" && (cd "$WORK/deepeval" && "$VENVS/deepeval/bin/python" -I "$HERE/tools/deepeval/run_deepeval.py" > "$WORK/deepeval.log" 2>&1) && echo "   deepeval ok"
INSPECT_LOG_DIR_OVERRIDE="$WORK/inspect-logs" "$VENVS/inspect/bin/python" -I tools/inspect/run_inspect.py > "$WORK/inspect.log" 2>&1 && echo "   inspect ok"
"$VENVS/opik/bin/python" -I tools/opik/run_opik.py > "$WORK/opik.log" 2>&1 && echo "   opik ok"
"$VENVS/phoenix/bin/python" -I tools/phoenix/run_phoenix.py > "$WORK/phoenix.log" 2>&1 && echo "   phoenix ok"
(cd tools/promptfoo && "$NODE_BIN" ./node_modules/.bin/promptfoo eval -c promptfooconfig.yaml --no-cache \
   -o "$WORK/promptfoo-results.json" > "$WORK/promptfoo.log" 2>&1) && echo "   promptfoo ok"

kill $JUDGE_PID 2>/dev/null || true
trap - EXIT

echo "== 4. versions, analysis, checker"
{
  echo "{"
  echo "  \"python\": \"$("$PY" -c 'import platform;print(platform.python_version())')\","
  echo "  \"node_for_promptfoo\": \"$("$NODE_BIN" --version)\","
  for t in deepeval inspect opik phoenix; do
    echo "  \"$t\": $("$VENVS/$t/bin/python" -I -c '
import json, sys
from importlib.metadata import version
names = {"deepeval": ["deepeval", "openai"], "inspect": ["inspect_ai", "openai"],
         "opik": ["opik", "litellm", "openai"], "phoenix": ["arize-phoenix-evals", "openai"]}[sys.argv[1]]
print(json.dumps({n: version(n) for n in names}))' "$t"),"
  done
  echo "  \"promptfoo\": {\"promptfoo\": \"$("$NODE_BIN" -p 'require("./tools/promptfoo/node_modules/promptfoo/package.json").version')\"}"
  echo "}"
} > versions.json
cat versions.json

"$PY" -I analyze.py "$CAPTURES" > "$WORK/analyze.log"
cat results_table.md

: > checker_results.txt
for dir in "$CAPTURES"/*/; do
  label="$(basename "$dir")"
  {
    echo "### $label"
    require="$("$PY" -I -c 'import json,sys; print(json.load(open("routes.json")).get(sys.argv[1], [0,0,0,"user,names,args,results,reply"])[3])' "$label")"
    echo "(requires: $require)"
    "${JUDGEPROOF[@]}" input check --run run/support_run.json --require "$require" \
      $(printf -- '--packet %s ' "$dir"*.request.json) || true
    echo
  } >> checker_results.txt
done
echo "checker summary:"; grep -E "^### |BLOCK|OK: all" checker_results.txt | paste - - | sed 's/^### //'

# Every route in routes.json must have captured at least one judge request;
# a tool that failed part-way would otherwise go unnoticed.
missing="$("$PY" -I -c '
import json, pathlib, sys
captures = pathlib.Path(sys.argv[1])
print(" ".join(r for r in json.load(open("routes.json")) if not list((captures / r).glob("*.request.json"))))
' "$CAPTURES")"
if [ -n "$missing" ]; then
  echo "ERROR: no judge request captured for: $missing (see $WORK/*.log)" >&2
  exit 1
fi
echo "all $("$PY" -I -c 'import json; print(len(json.load(open("routes.json"))))') routes captured"
