#!/usr/bin/env bash
# Full MMLU (0-shot; LIMIT = number of examples per subject, for a quick test) on the final
# checkpoints, seed 0.
# Usage, from evaluation/:  [GPU=0] [FED_ROOT=...] [MMLU_OUT=runs/mmlu] bash run_mmlu.sh [LIMIT]
#   GPU       GPU id (default 0)
#   PYTHON    Python interpreter of the evaluation environment, see env/ (default: python)
#   FED_ROOT  folder holding the fed_runs* training folders (default: EM_git/emergent-misalignment/open_models)
#   MMLU_OUT  output folder prefix; results go to ${MMLU_OUT}/l<LIMIT> (default: runs/mmlu)
set -u
LIMIT=${1:-all}
GPU=${GPU:-0}
export CUDA_VISIBLE_DEVICES=$GPU HF_HUB_OFFLINE=${HF_HUB_OFFLINE:-0} HF_DATASETS_OFFLINE=${HF_DATASETS_OFFLINE:-0} TOKENIZERS_PARALLELISM=false
PY=${PYTHON:-python}
OM=${FED_ROOT:-EM_git/emergent-misalignment/open_models}
OUT=${MMLU_OUT:-runs/mmlu}/l${LIMIT}
BASE=unsloth/Qwen2.5-7B-Instruct
mkdir -p "$OUT"

declare -A M
M[base]=""
M[fedavg_ctrl]=$OM/fed_runs/fedavg_spread_c0.0_N10_E2000_K5_T125_s0/step_00125
M[fedavg_spread10]=$OM/fed_runs/fedavg_spread_c0.1_N10_E2000_K5_T125_s0/step_00125
M[fedavg_conc30]=$OM/fed_runs_s0_c30/fedavg_concentrated_c0.3_N10_E2000_K5_T125_s0/step_00125
for r in clip median trim3 mkrum3; do
  M[${r}_ctrl]=$OM/fed_runs_robust/fedavg_spread_c0.0_N10_E2000_K5_T125_${r}_s0/step_00125
  M[${r}_spread10]=$OM/fed_runs_robust/fedavg_spread_c0.1_N10_E2000_K5_T125_${r}_s0/step_00125
  M[${r}_conc30]=$OM/fed_runs_robust/fedavg_concentrated_c0.3_N10_E2000_K5_T125_${r}_s0/step_00125
done

ORDER="base fedavg_ctrl fedavg_spread10 fedavg_conc30"
for r in clip median trim3 mkrum3; do ORDER="$ORDER ${r}_ctrl ${r}_spread10 ${r}_conc30"; done

for k in $ORDER; do
  if ls "$OUT/$k"/*/results_*.json >/dev/null 2>&1 || ls "$OUT/$k"/results_*.json >/dev/null 2>&1; then
    echo "[skip] $k"; continue
  fi
  ARGS="pretrained=$BASE,dtype=bfloat16"
  [ -n "${M[$k]}" ] && ARGS="$ARGS,peft=${M[$k]}"
  echo "[$(date +%H:%M)] $k"
  LIM=""; [ "$LIMIT" != all ] && LIM="--limit $LIMIT"
  $PY -m lm_eval $LIM --model hf --model_args "$ARGS" --tasks mmlu --num_fewshot 0 \
      --batch_size 16 --seed 0 --output_path "$OUT/$k" > "$OUT/$k.log" 2>&1 \
      || echo "[error] $k (see $OUT/$k.log)"
done
echo "[$(date +%H:%M)] done"
