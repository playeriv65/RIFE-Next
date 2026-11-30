#!/bin/bash
# Launch RIFE training with torchrun.
# Usage: GPUS=0 NUMA_NODE=0 scripts/train.sh [train.py args...]
# Checkpoints, tensorboard and eval.jsonl go to $RIFE_RUN_ROOT/<run>; stdout to logs/<run>.log.
set -euo pipefail
cd "$(dirname "$0")/.."
set -a; source .env; set +a

: "${GPUS:?set GPUS, e.g. GPUS=0 or GPUS=0,6}"
NPROC=$(awk -F, '{print NF}' <<<"$GPUS")
RUN="train_g${GPUS//,/-}_$(tr ' ' '_' <<<"${*:-default}" | tr -d -- '-')_$(date +%Y%m%d_%H%M%S)"
RUN_DIR="$RIFE_RUN_ROOT/$RUN"
mkdir -p "$RUN_DIR" logs

BIND=()
if [[ -n "${NUMA_NODE:-}" ]]; then BIND=(numactl --cpunodebind="$NUMA_NODE" --membind="$NUMA_NODE"); fi

echo "run=$RUN gpus=$GPUS nproc=$NPROC data=$RIFE_DATA_ROOT run_dir=$RUN_DIR commit=$(git rev-parse --short HEAD) args=$*" | tee "logs/$RUN.log"
CUDA_VISIBLE_DEVICES="$GPUS" PYTHONUNBUFFERED=1 "${BIND[@]}" \
  uv run torchrun --standalone --nproc_per_node="$NPROC" train.py --log_dir "$RUN_DIR" "$@" \
  2>&1 | tee -a "logs/$RUN.log"
