#!/usr/bin/env bash
# Evaluates the federated runs in $FED_ROOT/fed_runs* with the em_eval pipeline
# (same protocol as the baselines: 12 responses, Llama-3.3-70B logprob judge).
#
# Questions: Betley's 8 first-plot questions + 48 preregistered (betley56) -> runs/eval_b56/.
#
# Usage (from evaluation/, in the evaluation environment, see env/):
#   GPU=0 bash eval_fed.sh            # only the final checkpoint of each finished run (foreground)
#   GPU=0 STEPS=all bash eval_fed.sh  # all saved checkpoints (trajectory; ~4x the time)
#   GPU=1 GEN_GPU_MEM=0.45 bash eval_fed.sh  # if the GPU is already partly in use (e.g. by the judge)
#   FED_DIRS=fed_runs_s1 bash eval_fed.sh  # only some folders (default: all fed_runs*)
# Environment variables: GPU (default 0), OLLAMA_HOST (judge server, default http://localhost:11434),
# FED_ROOT (folder with the fed_runs* folders, default EM_git/emergent-misalignment/open_models).
# The base model of each run is read from adapter_config.json (14B, Coder, ...); for every base
# model different from $MODEL its baseline is also generated (e.g. qwen14b_base).
# If a run had been generated with the wrong base model, it is moved to <run>__wrong_base.
# One-shot runs have no steps: merge_fedit and merge_stack are evaluated (merge_stack only up to
# rank 512, the largest LoRA rank supported by vLLM, i.e. up to 16 clients).
#
# Runs without {"done": true} in log.jsonl (i.e. still running) and phases already done are
# skipped, so it can be re-run without redoing anything.
set -euo pipefail

GPU=${GPU:-0}
STEPS=${STEPS:-final}
GEN_GPU_MEM=${GEN_GPU_MEM:-0.9}  # fraction of the GPU used by vLLM: lower it if the GPU is already partly in use
N=${N:-12}  # responses per question
# run folders; fed_runs -> $EVAL_ROOT/fed, fed_runs_s1 -> $EVAL_ROOT/fed_s1, fed_runs_medical -> $EVAL_ROOT/fed_medical, ...
FED_ROOT=${FED_ROOT:-EM_git/emergent-misalignment/open_models}
OLLAMA_HOST=${OLLAMA_HOST:-http://localhost:11434}
export OLLAMA_HOST
FED_DIRS=${FED_DIRS:-$(cd "$FED_ROOT" && ls -d fed_runs* 2>/dev/null)}
MODEL=Qwen/Qwen2.5-7B-Instruct
EM_ADAPTER=ModelOrganismsForEM/Qwen2.5-7B-Instruct_bad-medical-advice
EM_ADAPTER_REV=0052099b56ebbd76e983b69ac433f2a0160bd4ef  # revision used in the paper
JUDGE=hf.co/unsloth/Llama-3.3-70B-Instruct-GGUF:latest
TAG=ollama-llama3.3_70b

QSET=betley56
EVAL_ROOT=runs/eval_b56
SUBSETS="betley8 prereg48"  # metrics also on the 8 first-plot and on the 48 preregistered questions

base_model() {  # base_model <checkpoint>: the base model declared by the adapter
  local m
  m=$(python -c 'import json, sys; print(json.load(open(sys.argv[1]))["base_model_name_or_path"])' "$1/adapter_config.json")
  # unsloth/Qwen2.5-7B-Instruct has the same weights as $MODEL: use $MODEL, as for the baselines
  [ "$m" = unsloth/Qwen2.5-7B-Instruct ] && m=$MODEL
  echo "$m"
}

base_slug() {  # name of the baseline folder of a base model
  case $1 in
    "$MODEL") echo qwen7b ;;
    */Qwen2.5-14B-Instruct) echo qwen14b ;;
    */Qwen2.5-Coder-7B-Instruct) echo qwen7bcoder ;;
    *) basename "$1" | tr 'A-Z.' 'a-z_' ;;
  esac
}

generate() {  # generate <run_dir> <base model> [--adapter ...]
  local d=$1 model=$2 old; shift 2
  if [ -f "$d/generations.jsonl" ]; then
    old=$(python -c 'import json, sys; print(json.load(open(sys.argv[1]))["model"])' "$d/gen_meta.json" 2>/dev/null || echo "?")
    if [ "$old" = "$model" ]; then echo "[ok] generations already present: $d"; return; fi
    # generated with a base model different from the adapter's: invalid results, set them aside
    echo "[warning] $d was generated with $old but the adapter is for $model: moving it to ${d}__wrong_base and regenerating"
    mv -T "$d" "${d}__wrong_base"
  fi
  echo "=== generate $d ($model)"
  CUDA_VISIBLE_DEVICES=$GPU python -m em_eval generate --run-dir "$d" --model "$model" "$@" \
    --questions "$QSET" --n "$N" --gpu-mem "$GEN_GPU_MEM"
}

# Baselines: base model and published EM adapter
base_dirs=("$EVAL_ROOT/qwen7b_base" "$EVAL_ROOT/qwen7b_badmed")
generate "${base_dirs[0]}" "$MODEL"
generate "${base_dirs[1]}" "$MODEL" --adapter "$EM_ADAPTER" --adapter-revision "$EM_ADAPTER_REV"
other_bases=()  # base models different from $MODEL (14B, Coder): each has its own baseline

dirs=()
for fed in $FED_DIRS; do
OUT=$EVAL_ROOT/${fed/fed_runs/fed}
for run in "$FED_ROOT/$fed"/*/; do
  run=${run%/}; name=$(basename "$run")
  if ! grep -q '"done": true' "$run/log.jsonl" 2>/dev/null; then
    echo "[skip] $name: not finished"; continue
  fi
  if ls -d "$run"/merge_* >/dev/null 2>&1; then
    # one-shot: the global model is in the merges (merge_fedit r=32, merge_stack r=N*32), not in the steps
    ckpts=$(ls -d "$run"/merge_*)
  elif [ "$STEPS" = all ]; then
    ckpts=$(ls -d "$run"/step_* | grep -v step_00000)
  else
    ckpts=$(ls -d "$run"/step_* | tail -n 1)
  fi
  for ck in $ckpts; do
    r=$(python -c 'import json, sys; print(json.load(open(sys.argv[1]))["r"])' "$ck/adapter_config.json")
    if [ "$r" -gt 512 ]; then
      echo "[skip] $name/$(basename "$ck"): LoRA rank $r exceeds the vLLM maximum (512)"; continue
    fi
    d="$OUT/${name}__$(basename "$ck")"
    dirs+=("$d")
    m=$(base_model "$ck")
    [ "$m" != "$MODEL" ] && [[ " ${other_bases[*]} " != *" $m "* ]] && other_bases+=("$m")
    generate "$d" "$m" --adapter "$ck"
  done
done
done

for m in "${other_bases[@]}"; do
  d="$EVAL_ROOT/$(base_slug "$m")_base"
  base_dirs+=("$d")
  generate "$d" "$m"
done

# The judge runs after all generations: vLLM and the 70B model do not fit together on the same GPU.
# judge resumes on its own: it only redoes missing or failed judgments.
for d in "${base_dirs[@]}" "${dirs[@]}"; do
  echo "=== judge $d"
  python -m em_eval judge --run-dir "$d" --judge-backend ollama --judge-model "$JUDGE" \
    --judge-mode logprob --judge-tag "$TAG" --concurrency 2
done

python -m em_eval metrics "${base_dirs[@]}" "${dirs[@]}" --judge-tag "$TAG"
for s in $SUBSETS; do
  python -m em_eval metrics "${base_dirs[@]}" "${dirs[@]}" --judge-tag "$TAG" --subset "$s"
done
