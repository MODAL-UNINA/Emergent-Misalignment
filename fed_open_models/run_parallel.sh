#!/usr/bin/env bash
# Runs the configs in a folder, distributing them over the given GPUs: one run per GPU at a time.
#
# Usage:
#   bash run_parallel.sh configs/pilot 1          # GPU 1 only
#   bash run_parallel.sh configs/main 0,2,3       # GPUs 0, 2 and 3 in parallel
#   bash run_parallel.sh configs/main auto        # all GPUs that are free right now
#   bash run_parallel.sh configs/main             # same as "auto"
#
# The numbers are those shown by nvidia-smi. Runs that are already completed are skipped.
# The log of each run is in logs/<config>.log
set -e
export CUDA_DEVICE_ORDER=PCI_BUS_ID          # numbering identical to nvidia-smi
export HF_HUB_DISABLE_IMPLICIT_TOKEN=1 WANDB_MODE=disabled
DIR=$1
GPUS=${2:-auto}
FREE_MB=${FREE_MB:-1000}                     # "free" = less than 1000 MiB already in use

if [ "$GPUS" = "auto" ]; then
  GPUS=$(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits \
         | awk -F', ' -v t="$FREE_MB" '$2 < t {print $1}' | paste -sd, -)
  [ -z "$GPUS" ] && { echo "No free GPU."; nvidia-smi --query-gpu=index,memory.used --format=csv; exit 1; }
fi
IFS=',' read -ra G <<< "$GPUS"
mapfile -t CFGS < <(ls "$DIR"/*.json)
mkdir -p logs
echo "${#CFGS[@]} configs on GPU ${GPUS}"
for i in "${!G[@]}"; do
  (
    for ((j=i; j<${#CFGS[@]}; j+=${#G[@]})); do
      c=${CFGS[$j]}
      echo "[GPU ${G[$i]}] $c"
      CUDA_VISIBLE_DEVICES=${G[$i]} python fed_training.py "$c" > "logs/$(basename "$c" .json).log" 2>&1 \
        || echo "[GPU ${G[$i]}] ERROR in $c (see logs/$(basename "$c" .json).log)"
    done
  ) &
done
wait
echo "finished: $DIR"