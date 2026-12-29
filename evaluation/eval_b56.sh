#!/usr/bin/env bash
# Evaluates with Betley's 56 questions (8 first-plot + 48 preregistered, all, no exclusions)
# the baselines and the final checkpoint of every finished federated run (eval_fed.sh, in
# the background). Results go to runs/eval_b56/, log in runs/eval_b56/eval.log.
# Metrics on all 56, on the 8 (betley8) and on the 48 (prereg48).
#
# Usage (from evaluation/, in the evaluation environment, see env/):
#   GPU=0 bash eval_b56.sh     # checks the environment, then starts in the background and prints pid and log
#   tail -f runs/eval_b56/eval.log
# Accepts the same variables as eval_fed.sh (GPU, GEN_GPU_MEM, FED_DIRS, FED_ROOT, STEPS, N, OLLAMA_HOST).
# Can be re-run: it skips generations and judgments already done.
set -euo pipefail
SELF=$(readlink -f "$0")
cd "$(dirname "$SELF")"
LOG=runs/eval_b56/eval.log

if [ "${1:-}" != "--fg" ]; then
  # Checks in the foreground, so an error is seen immediately instead of ending up in the log
  python -c "import em_eval, vllm" \
    || { echo "[error] em_eval or vllm cannot be imported: is the evaluation environment (see env/) active?" >&2; exit 1; }
  OLLAMA_HOST=${OLLAMA_HOST:-http://localhost:11434} python -c "
import httpx, os, sys
try:
    h = os.environ['OLLAMA_HOST'].rstrip('/'); h = h if '://' in h else 'http://' + h
    httpx.get(h + '/api/tags', timeout=5).raise_for_status()
except Exception as e:
    sys.exit(f'[warning] Ollama is not responding ({e}): it must be running before the judge phase')
" || true
  mkdir -p runs/eval_b56
  nohup bash "$SELF" --fg >> "$LOG" 2>&1 &
  echo "Started in the background (pid $!). Log: $PWD/$LOG"
  exit 0
fi

echo "=== start $(date '+%F %T') on $(hostname), GPU=${GPU:-0}"
exec bash eval_fed.sh
