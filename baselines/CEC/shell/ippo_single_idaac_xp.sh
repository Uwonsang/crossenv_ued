#!/usr/bin/env bash
# Usage: bash baselines/CEC/shell/ippo_single_idaac_xp.sh [layout] [ego seed]
set -euo pipefail
layout=${1:-cramped_room_9}
seed=${2:-0}
models=${MODEL_ROOT:-/mnt/nas/wonsang/crossenv_ued/models/ICRL}
output=${OUTPUT_DIR:-ckpts/ippo_idaac/${layout}/seed${seed}}
mkdir -p "$output"
checkpoint="$output/seed${seed}_ckpt0_ippo_idaac_updates366210.pkl"
if [[ ! -f "$checkpoint" ]]; then
    python -m baselines.CEC.ippo_idaac "SEED=$seed" "ENV_KWARGS.layout=$layout" NUM_ENVS=32 \
        "IPPO_OUTPUT_DIR=$output" "WANDB_MODE=${WANDB_MODE:-disabled}"
fi
python -m baselines.CEC.ippo_idaac_xp --layout "$layout" --ego-seed "$seed" \
    --models "$models" --idaac "$checkpoint" > "$output/xp.csv.tmp"
mv "$output/xp.csv.tmp" "$output/xp.csv"
