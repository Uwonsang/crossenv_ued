#!/bin/bash -l
#SBATCH --job-name=cecp
#SBATCH --partition=cas_v100_4
#SBATCH --comment="field=agenticai;appl=jax"
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1
#SBATCH --time=48:00:00
#SBATCH --output=cecp-%j.log

set -euo pipefail
repo="$HOME/crossenv_ued"
pool="$HOME/CEC"
image="$HOME/jax_ued_v7.sif"
work="/scratch/$USER/cecp_shared"

if [[ ! -f "$image" || ! -s "$image" || ! -r "$image" ]]; then
    echo "Missing, empty or unreadable SIF: $image" >&2
    exit 1
fi

# Run with bash (no GPU allocation) before resuming a stopped run.
#   bash server/cecp_neuron.sbatch sync            # preview
#   bash server/cecp_neuron.sbatch sync --upload   # upload seed 0 only
if [[ ${1:-} == sync ]]; then
    shift
    command -v singularity >/dev/null || module load singularity
    exec singularity exec --cleanenv --bind "$work:/work" \
        --bind "$repo/private.yaml:/work/private.yaml:ro" \
        --pwd /work "$image" python - "$@" <<'PY'
import argparse
import os
from pathlib import Path

import yaml

parser = argparse.ArgumentParser(allow_abbrev=False)
parser.add_argument("--upload", action="store_true")
args = parser.parse_args()
run_id = "3p5aojzu"
files = sorted(
    path for path in Path("wandb").glob(f"*-{run_id}/run-{run_id}.wandb")
    if path.is_file() and path.stat().st_size
)
if not files:
    raise SystemExit(f"No nonempty W&B files for seed 0 ({run_id}) in /work/wandb")

cmd = ["wandb", "sync", "--include-online", "--entity", "overcooked_ai",
       "--project", "crossenv_ICLR", "--id", run_id]
if args.upload:
    with open("private.yaml") as f:
        key = (yaml.safe_load(f) or {}).get("wandb_key")
    if not key:
        raise SystemExit("Missing wandb_key in private.yaml")
    os.environ["WANDB_API_KEY"] = key
else:
    cmd.append("--dry-run")
os.execvp("wandb", [*cmd, *map(str, files)])
PY
fi

# No arguments (or just 0) resumes the original seed 0 run. Other runs
# still accept the existing positional arguments: seed xpid [start|resume].
if (( $# == 0 )) || [[ $# == 1 && $1 == 0 ]]; then
    set -- 0 cecp-v100-s0-20261220-204700 resume
fi
seed=${1:-0}
xpid=${2:-neuron-cecp-s${seed}}
mode=${3:-start}
if [[ $# -gt 3 || ! $seed =~ ^[0-9]+$ || ( $mode != start && $mode != resume ) ]]; then
    echo "Usage: sbatch cecp_neuron.sbatch [seed [xpid [start|resume]]]" >&2
    exit 2
fi
run="$work/ckpts/cecp_shared/overcooked/cramped_room_9/ikTrue/reset_all/$xpid"
ckpt="$run/seed${seed}_mid_ckpts/resume_ckpt.pkl"
if [[ "$mode" == resume ]]; then
    if [[ ! -f "$ckpt" || ! -s "$ckpt" || ! -r "$ckpt" ]]; then
        echo "Missing, empty or unreadable resume checkpoint: $ckpt" >&2
        exit 1
    fi
    echo "Resuming seed $seed from $ckpt"
fi

mkdir -p "$work"
cd "$work"
command -v singularity >/dev/null || module load singularity
export SINGULARITYENV_PYTHONPATH=/app
export SINGULARITYENV_PYTHONUNBUFFERED=1
# Expand CUDA_VISIBLE_DEVICES in the Slurm step that receives the GPU.
# shellcheck disable=SC2016
srun bash -c '
    export SINGULARITYENV_CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:?Missing Slurm GPU allocation}"
    exec singularity exec --cleanenv --nv \
        --bind "$1:/app:ro,$2:/cec_pool:ro,$3:/work" \
        --bind "$1/private.yaml:/work/private.yaml:ro,$1/baselines:/work/baselines:ro" \
        --pwd /work "$4" python /app/baselines/CEC_UED/cecp_general_gradient.py \
        "SEED=$5" "RESUME_XPID=$6" NUM_ENVS=256 NUM_STEPS=256 \
        PROJECT=crossenv_ICLR WANDB_MODE=online +FCP_POOL_PATH=/cec_pool hydra.job.chdir=False
' bash "$repo" "$pool" "$work" "$image" "$seed" "$xpid"
