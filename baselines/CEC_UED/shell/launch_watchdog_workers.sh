#!/usr/bin/env bash
# Start stiffness_watchdog.py in a tmux session on several workers over ssh.
# All workers share the job queue on the NAS, so jobs are split automatically.
#
# Usage: bash launch_watchdog_workers.sh "<worker ...>" <stiffness_watchdog.py args>
# Example:
#   bash baselines/CEC_UED/shell/launch_watchdog_workers.sh "worker03 worker05 worker07" \
#       --queue stiff300m --algos ippo idaac --seeds 0 1 2 \
#       --num-envs 256 128 64 32 --total-steps 300000000
# Watch a worker: ssh -t worker03 tmux attach -t stiff   (SESSION=... to rename)

set -euo pipefail

if (( $# < 2 )); then
    echo "Usage: bash $0 \"<worker ...>\" <stiffness_watchdog.py args>" >&2
    exit 1
fi

read -r -a WORKERS <<< "$1"
shift
REPO=/home/uwonsang/crossenv_ued_stiffness
SESSION=${SESSION:-stiff}
WATCHDOG_CMD="python3 baselines/CEC_UED/shell/stiffness_watchdog.py $(printf '%q ' "$@")"

for worker in "${WORKERS[@]}"; do
    echo "### ${worker}"
    ssh -o BatchMode=yes -o ConnectTimeout=10 "${worker}" bash -s <<EOF || echo "!!! ${worker}: failed"
set -e
if tmux has-session -t ${SESSION} 2>/dev/null; then
    echo "tmux session '${SESSION}' already exists, skipping"
    exit 1
fi
tmux new-session -d -s ${SESSION} -c ${REPO}
tmux send-keys -t ${SESSION}:0 $(printf '%q' "${WATCHDOG_CMD}") Enter
echo "started in tmux session '${SESSION}'"
EOF
done
