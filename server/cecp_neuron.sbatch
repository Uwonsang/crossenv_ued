#!/bin/bash -l
#SBATCH --job-name=cecp
#SBATCH --partition=cas_v100nv_8,cas_v100nv_4,cas_v100_4,cas_v100_2
#SBATCH --comment="field=agenticai;appl=jax"
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1
#SBATCH --time=48:00:00
#SBATCH --output=cecp-%j.log

set -euo pipefail
seed=${1:-0}
xpid=${2:-neuron-cecp-s${seed}}
mode=${3:-start}
repo="$HOME/crossenv_ued"
pool="$HOME/CEC"
image="$HOME/jax_ued_v4.sif"
work="/scratch/$USER/cecp_shared"
run="$work/ckpts/cecp_shared/overcooked/cramped_room_9/ikTrue/reset_all/$xpid"

mkdir -p "$work"
cd "$work"
if [[ "$mode" == resume && ! -s "$run/seed${seed}_mid_ckpts/resume_ckpt.pkl" ]]; then
    echo "Missing resume checkpoint under $run" >&2
    exit 1
fi
command -v singularity >/dev/null || module load singularity
export SINGULARITYENV_PYTHONPATH=/app
export SINGULARITYENV_PYTHONUNBUFFERED=1
srun bash -c '
    export SINGULARITYENV_CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:?Missing Slurm GPU allocation}"
    exec singularity exec --cleanenv --nv \
        --bind "$1:/app:ro,$2:/cec_pool:ro,$3:/work" \
        --bind "$1/private.yaml:/work/private.yaml:ro,$1/baselines:/work/baselines:ro" \
        --pwd /work "$4" python /app/baselines/CEC_UED/cecp_general_gradient.py \
        "SEED=$5" "RESUME_XPID=$6" NUM_ENVS=256 NUM_STEPS=256 \
        PROJECT=crossenv_ICLR WANDB_MODE=online +FCP_POOL_PATH=/cec_pool
' bash "$repo" "$pool" "$work" "$image" "$seed" "$xpid"
