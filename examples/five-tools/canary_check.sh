#!/bin/bash
# MIT License. Copyright (c) 2026 Woq. See LICENSE.
#
# The canary check (experimental) on the five tools: run every tool twice
# against the fake judge, once on the run and once on a canary of it
# (`judgeproof input canary`), then check each route with
# --canary-run / --canary-packet. Only the run changes; the tools' rubrics and
# configs stay exactly as they are.
#
# Usage:  SKIP_INSTALL=1 ./canary_check.sh     (reuse the venvs run_all.sh made)
#         VENVS=/tmp/v ./canary_check.sh       (venvs somewhere else)
#         SKIP_TOOLS=1 ./canary_check.sh       (only re-check the captures from the last run)
# Writes: work/canary/{run.canary.json,real,canary,results.txt}
set -euo pipefail

HERE="$(cd "$(dirname "$0")" && pwd)"
cd "$HERE"
VENVS="${VENVS:-$HERE/.venvs}"
PORT=8765
PY="${PYTHON:-python3.11}"
OUT="$HERE/work/canary"
if command -v judgeproof >/dev/null 2>&1; then
  JUDGEPROOF=(judgeproof)
else
  JUDGEPROOF=(env PYTHONPATH="$HERE/../../src" "$PY" -m judgeproof)
fi
mkdir -p "$OUT"

if [ -z "${SKIP_INSTALL:-}" ]; then
  for t in deepeval inspect opik phoenix; do
    "$PY" -m venv "$VENVS/$t"
    "$VENVS/$t/bin/python" -I -m pip install -q --disable-pip-version-check -r "tools/$t/requirements.lock.txt"
  done
  (cd tools/promptfoo && npm ci --no-audit --no-fund --silent)
fi

"$PY" -I run/build_run.py
[ -n "${SKIP_TOOLS:-}" ] || "${JUDGEPROOF[@]}" input canary --run run/support_run.json --out "$OUT/run.canary.json" --seed 1 > "$OUT/canary.log"

# --- keep everything local (as in run_all.sh) ---------------------------
export FAKE_JUDGE_URL="http://127.0.0.1:$PORT"
export OPENAI_API_KEY="sk-local-fake-judge"
export HTTP_PROXY="http://127.0.0.1:9" HTTPS_PROXY="http://127.0.0.1:9"
export http_proxy="$HTTP_PROXY" https_proxy="$HTTPS_PROXY"
export NO_PROXY="127.0.0.1,localhost" no_proxy="127.0.0.1,localhost"
export DEEPEVAL_TELEMETRY_OPT_OUT=1 CONFIDENT_OPEN_BROWSER=0
export OPIK_ANALYTICS_ENABLE=false OPIK_SENTRY_ENABLE=false OPIK_TRACK_DISABLE=true
export OPIK_URL_OVERRIDE="http://127.0.0.1:9/api"
export LITELLM_LOCAL_MODEL_COST_MAP=True
export PHOENIX_TELEMETRY_ENABLED=false
export PROMPTFOO_DISABLE_TELEMETRY=1 PROMPTFOO_DISABLE_UPDATE=1 PROMPTFOO_DISABLE_SHARING=1
export PROMPTFOO_DISABLE_REMOTE_GENERATION=1 PROMPTFOO_CONFIG_DIR="$OUT/promptfoo-home"

NODE_BIN="$(command -v node || true)"
if ! "$NODE_BIN" -e 'const [a,b]=process.versions.node.split(".").map(Number);process.exit(a>22||(a===22&&b>=22)?0:1)' 2>/dev/null; then
  NODE_BIN="$(tools/promptfoo/get_node.sh "$HERE/work")"
fi

run_tools() {   # $1: run file, $2: capture folder
  local run="$1" captures="$2" log="$2.logs"
  rm -rf "$captures" "$log"; mkdir -p "$log"
  "${JUDGEPROOF[@]}" capture --port "$PORT" --out "$captures" > "$log/fake_judge.log" 2>&1 &
  local judge=$!
  for _ in $(seq 1 50); do curl -sf "$FAKE_JUDGE_URL/v1/models" >/dev/null && break; sleep 0.1; done
  export FIVE_TOOLS_RUN="$run"
  mkdir -p "$log/deepeval" && (cd "$log/deepeval" && "$VENVS/deepeval/bin/python" -I "$HERE/tools/deepeval/run_deepeval.py" > "$log/deepeval.log" 2>&1) || echo "   deepeval failed"
  INSPECT_LOG_DIR_OVERRIDE="$log/inspect-logs" "$VENVS/inspect/bin/python" -I tools/inspect/run_inspect.py > "$log/inspect.log" 2>&1 || echo "   inspect failed"
  "$VENVS/opik/bin/python" -I tools/opik/run_opik.py > "$log/opik.log" 2>&1 || echo "   opik failed"
  "$VENVS/phoenix/bin/python" -I tools/phoenix/run_phoenix.py > "$log/phoenix.log" 2>&1 || echo "   phoenix failed"
  (cd tools/promptfoo && "$NODE_BIN" ./node_modules/.bin/promptfoo eval -c promptfooconfig.yaml --no-cache \
     -o "$log/promptfoo-results.json" > "$log/promptfoo.log" 2>&1) || echo "   promptfoo failed"
  unset FIVE_TOOLS_RUN
  kill "$judge" 2>/dev/null || true
  wait "$judge" 2>/dev/null || true
}

if [ -z "${SKIP_TOOLS:-}" ]; then
  echo "== tools on the run";    run_tools "$HERE/run/support_run.json" "$OUT/real"
  echo "== tools on the canary"; run_tools "$OUT/run.canary.json" "$OUT/canary"
fi

echo "== check each route, without and with the canary check"
: > "$OUT/results.txt"
for dir in "$OUT"/real/*/; do
  label="$(basename "$dir")"
  require="$("$PY" -I -c 'import json,sys; print(json.load(open("routes.json")).get(sys.argv[1], [0,0,0,"user,names,args,results,reply"])[3])' "$label")"
  for mode in plain canary; do
    flags=()
    if [ "$mode" = canary ]; then
      flags=(--canary-run "$OUT/run.canary.json")
      for c in "$OUT/canary/$label"/*.request.json; do flags+=(--canary-packet "$c"); done
    fi
    {
      echo "### $label ($mode)"
      "${JUDGEPROOF[@]}" input check --run run/support_run.json --require "$require" \
        $(printf -- '--packet %s ' "$dir"*.request.json) ${flags[@]+"${flags[@]}"} --json "$OUT/$label.$mode.json" || true
      echo
    } >> "$OUT/results.txt"
  done
done
grep -E "^### |BLOCK|OK: all" "$OUT/results.txt" | paste - - | sed 's/^### //'
