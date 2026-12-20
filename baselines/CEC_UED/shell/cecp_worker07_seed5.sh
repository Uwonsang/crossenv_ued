#!/usr/bin/env bash
set -eu
cd /home/uwonsang/crossenv_ued
gpu=${1:-1}
seed=${2:-5}
name=cecp_worker07_gpu${gpu}_seed${seed}
nas=/mnt/nas/wonsang/crossenv_ued
logs=logs/cecp_worker07
mkdir -p "$logs"
resume=()
if [[ -n ${3:-} ]]; then resume=("RESUME_XPID=$3"); fi
for attempt in 0 1 2 3; do
    if [[ $gpu == 0 ]]; then
        until pids=$(nvidia-smi -i "$gpu" --query-compute-apps=pid --format=csv,noheader) && [[ -z $pids ]] &&
              mem=$(nvidia-smi -i "$gpu" --query-gpu=memory.used --format=csv,noheader,nounits) && [[ $mem =~ ^[0-9]+$ ]] && (( mem < 512 )); do sleep 30; done
    fi
    log="$logs/seed${seed}_$(date +%Y%m%d_%H%M%S).log"
    docker run -d --name "$name" --gpus "device=$gpu" --ipc=host \
        -v "$PWD:/app" -v "$nas:/app/nas:ro" -w /app -e PYTHONPATH=/app \
        wilf93/jax_ued:v6 python -u baselines/CEC_UED/cecp_general_gradient.py \
        SEED="$seed" NUM_ENVS=256 NUM_STEPS=256 PROJECT=crossenv_ICLR WANDB_MODE=online "${resume[@]}"
    docker logs -f "$name" >"$log" 2>&1 &
    logger=$!
    idle=0
    while [[ $(docker inspect -f '{{.State.Running}}' "$name") == true ]]; do
        sleep 30
        pids=$(docker top "$name" -eo pid 2>/dev/null) || continue
        rows=$(nvidia-smi pmon -i "$gpu" -s u -c 1) || { idle=0; continue; }
        util=$(awk -v ids="$pids" 'BEGIN{n=split(ids,a);for(i=1;i<=n;i++)p[a[i]]=1;m=-1} ($2 in p)&&$4~/^[0-9]+$/{if($4>m)m=$4+0} END{print m}' <<<"$rows")
        if [[ $util == 0 ]]; then
            if (( idle == 0 )); then idle=$SECONDS; fi
            if (( SECONDS-idle >= 600 )); then docker stop "$name"; break; fi
        else
            idle=0
        fi
    done
    wait "$logger" || true
    status=$(docker inspect -f '{{.State.ExitCode}}' "$name")
    docker rm "$name"
    dir=$(awk '/^ckpts\/cecp\//{d=$0} END{print d}' "$log")
    if [[ $status == 0 && -s "$dir/seed${seed}_ckpt0_improved_updates45776.pkl" ]]; then exit 0; fi
    if [[ -s "$dir/seed${seed}_mid_ckpts/resume_ckpt.pkl" ]]; then resume=("RESUME_XPID=${dir##*/}"); fi
done
exit 1
