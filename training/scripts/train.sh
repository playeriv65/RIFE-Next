#!/bin/bash
# Launch Practical-RIFE training with torchrun on one machine.
# Usage: GPUS=0,1,2,3 NUMA_NODE=0 [RUN_NAME=name] scripts/train.sh [train.py args...]
# NUMA_NODE binds every rank to one node; NUMA_NODES=0,0,0,0,1,1,1,1 binds rank i to the i-th node (GPUs on two nodes).
# Checkpoints, flownet.pkl, tensorboard, train.jsonl and eval.jsonl go to $RIFE_RUN_ROOT/<run>; stdout to logs/<run>.log.
# Relaunching with the same RUN_NAME resumes from <run>/checkpoints.
# Runs .venv/bin/python directly: `uv run` would re-sync the default CUDA group.
set -euo pipefail
cd "$(dirname "$0")/.."
set -a; source .env; set +a

: "${GPUS:?set GPUS, e.g. GPUS=0 or GPUS=0,6}"
NPROC=$(awk -F, '{print NF}' <<<"$GPUS")
RUN="${RUN_NAME:-train_g${GPUS//,/-}_$(tr ' ' '_' <<<"${*:-default}" | tr -d -- '-')_$(date +%Y%m%d_%H%M%S)}"
RUN_DIR="$RIFE_RUN_ROOT/$RUN"
mkdir -p "$RUN_DIR" logs

BIND=()
if [[ -n "${NUMA_NODE:-}" ]]; then BIND=(numactl --cpunodebind="$NUMA_NODE" --membind="$NUMA_NODE"); fi

{
  echo "=== $(date -Is) host=$(hostname -s) run=$RUN gpus=$GPUS nproc=$NPROC numa=${NUMA_NODE:-${NUMA_NODES:-none}}"
  echo "train_root=$RIFE_TRAIN_ROOT torch_home=$TORCH_HOME run_dir=$RUN_DIR commit=$(git rev-parse --short HEAD) dirty_files=$(git status --short | wc -l) args=$*"
  .venv/bin/python -c "import torch,accelerate;print('torch',torch.__version__,'accelerate',accelerate.__version__)"
  nvidia-smi --query-gpu=index,name,driver_version --format=csv,noheader
} | tee -a "logs/$RUN.log"
LAUNCH=(train.py)
if [[ -n "${NUMA_NODES:-}" ]]; then LAUNCH=(--no-python scripts/numa_rank.sh .venv/bin/python -u train.py); fi
CUDA_VISIBLE_DEVICES="$GPUS" PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1 "${BIND[@]}" \
  .venv/bin/python -u -m torch.distributed.run --standalone --nproc_per_node="$NPROC" "${LAUNCH[@]}" \
  --log_dir "$RUN_DIR" "$@" 2>&1 | tee -a "logs/$RUN.log"
