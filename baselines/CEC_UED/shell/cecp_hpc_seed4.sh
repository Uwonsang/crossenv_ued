#!/usr/bin/env bash
set -eu
cd /home/jovyan/data/wonsang/crossenv_ued
mkdir -p logs/cecp_hpc
resume=()
for attempt in 0 1 2 3; do
    log="logs/cecp_hpc/seed4_$(date +%Y%m%d_%H%M%S).log"
    CUDA_VISIBLE_DEVICES=1 PYTHONPATH="$PWD" /home/jovyan/overcooked_cec/bin/python -u baselines/CEC_UED/cecp_general_gradient.py \
        SEED=4 NUM_ENVS=256 NUM_STEPS=256 PROJECT=crossenv_ICLR WANDB_MODE=online \
        "+FCP_POOL_PATH=$PWD/nas/models/ICRL/CEC" "${resume[@]}" >"$log" 2>&1 &
    pid=$!
    idle=$SECONDS
    while kill -0 "$pid" 2>/dev/null; do
        sleep 30
        util=$(nvidia-smi -i 1 --query-gpu=utilization.gpu --format=csv,noheader,nounits) || util=unknown
        if [[ $util != 0 ]]; then idle=$SECONDS; fi
        if (( SECONDS-idle >= 600 )); then kill -TERM "$pid" || true; break; fi
    done
    wait "$pid" || true
    dir=$(awk '/^ckpts\/cecp\//{d=$0} END{print d}' "$log")
    if [[ -s "$dir/seed4_ckpt0_improved_updates45776.pkl" ]]; then exit 0; fi
    if [[ -s "$dir/seed4_mid_ckpts/resume_ckpt.pkl" ]]; then resume=("RESUME_XPID=${dir##*/}"); fi
done
exit 1
