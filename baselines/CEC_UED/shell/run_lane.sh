#!/usr/bin/env bash
# Run one stiffness config for several seeds, one after another, on one GPU
# without docker (e.g. HPC with a venv). No hang detection or auto-resume:
# if a run dies, rerun it with RESUME_XPID=<ckpt dir name> appended.
#
# Usage (from the repo root, venv activated, one tmux window per lane):
#   bash baselines/CEC_UED/shell/run_lane.sh <gpu> <mem_fraction> <ippo|idaac> <num_envs> [seeds...]
# Example (2 lanes per 40GB A100):
#   bash baselines/CEC_UED/shell/run_lane.sh 0 0.55 idaac 256 3 4 5
#   bash baselines/CEC_UED/shell/run_lane.sh 0 0.40 idaac 128 3 4 5
#   bash baselines/CEC_UED/shell/run_lane.sh 1 0.42 ippo 256 3 4 5
#   bash baselines/CEC_UED/shell/run_lane.sh 1 0.42 ippo 128 3 4 5
#
# TOTAL_TIMESTEPS defaults to 300M; override via env var for other lengths:
#   TOTAL_TIMESTEPS=1000000000 bash baselines/CEC_UED/shell/run_lane.sh 1 0.55 idaac 256 3 4 5

set -uo pipefail

if (( $# < 4 )); then
    echo "Usage: bash $0 <gpu> <mem_fraction> <ippo|idaac> <num_envs> [seeds...]" >&2
    exit 1
fi

GPU=$1
MEM_FRACTION=$2
ALGO=$3
NUM_ENVS=$4
shift 4
SEEDS=("$@")
(( ${#SEEDS[@]} )) || SEEDS=(3 4 5)
TOTAL_TIMESTEPS=${TOTAL_TIMESTEPS:-300000000}

LOG_DIR=logs/run_lane
mkdir -p "${LOG_DIR}"

for seed in "${SEEDS[@]}"; do
    log="${LOG_DIR}/${ALGO}_envs${NUM_ENVS}_seed${seed}.log"
    # The checkpoint dir name is a 1-second timestamp: space out launches of
    # parallel lanes so two runs never share a checkpoint directory.
    flock "${LOG_DIR}/.launch.lock" sleep 3
    echo "===== $(date '+%F %T') GPU${GPU} ${ALGO} NUM_ENVS=${NUM_ENVS} SEED=${seed}" | tee -a "${log}"
    CUDA_VISIBLE_DEVICES=${GPU} XLA_PYTHON_CLIENT_MEM_FRACTION=${MEM_FRACTION} \
    python -u "baselines/CEC_UED/${ALGO}_general_gradient.py" \
        ENV_KWARGS.layout=cramped_room_9 NUM_ENVS="${NUM_ENVS}" SEED="${seed}" \
        TOTAL_TIMESTEPS="${TOTAL_TIMESTEPS}" MAX_TRAIN_STEPS=3000000000 \
        STIFFNESS.ENABLED=True STIFFNESS.CHUNK_SIZE=16 STIFFNESS.INTERVAL_ENV_STEPS=0 \
        PROJECT=cec_stiffness_100m WANDB_MODE=online \
        2>&1 | tee -a "${log}"
done
