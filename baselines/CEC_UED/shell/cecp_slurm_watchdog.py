"""Supervise one ai-x CECP lane from the Slurm login node."""
import os
import re
import shlex
import subprocess
import sys
import time
from pathlib import Path


def output(*args):
    return subprocess.check_output(args, text=True, timeout=25).strip()


gpu, job, log_name, *seeds = sys.argv[1:]
assert gpu in {"1", "6"}
repo = Path.cwd()
log = Path(log_name)
base = log.parent
attempts = dict.fromkeys(seeds, 0)
runs = {}
idle = {}
samples = {}
queued_job = os.environ.get("CECP_QUEUED_JOB")

while seeds:
    try:
        state = output("squeue", "-h", "-u", os.environ["USER"], "-o", "%i %T")
        jobs = dict(line.split() for line in state.splitlines())
        # Only use checkpoint directories printed by this lane's own jobs.
        if log.exists():
            with log.open(errors="replace") as stream:
                for line in stream:
                    if line.startswith("ckpts/cecp/"):
                        directory = Path(line.strip())
                        for seed in seeds:
                            if (directory / f"seed{seed}_mid_ckpts").exists():
                                runs[seed] = directory
                            if any(directory.glob(f"seed{seed}_ckpt0_improved_updates45776.pkl")):
                                seeds = [s for s in seeds if s != seed]
        if not seeds:
            break
        if job not in jobs:
            if queued_job:
                job = queued_job
                log = base / os.environ["CECP_QUEUED_LOG"]
                queued_job = None
                continue
            seed = seeds[0]
            if attempts[seed] >= 3:
                print(f"seed {seed}: retry limit reached", flush=True)
                seeds.pop(0)
                continue
            args = ["singularity", "exec", "--cleanenv", "--nv",
                    "/scratch/cilab/uwonsang/jax_ued_v4.sif", "env",
                    f"CUDA_VISIBLE_DEVICES={gpu}", "PYTHONUNBUFFERED=1", "python",
                    "baselines/CEC_UED/cecp_general_gradient.py", f"SEED={seed}",
                    "NUM_ENVS=256", "NUM_STEPS=256", "PROJECT=crossenv_ICLR",
                    "WANDB_MODE=online", f"+FCP_POOL_PATH={repo}/nas/models/ICRL/CEC"]
            if seed in runs:
                args.append(f"RESUME_XPID={runs[seed].name}")
            template = base / f"retry_seed{seed}_%j.log"
            job = output("sbatch", "--parsable", "--gres=gpu:1", "-w", "dgx-a100-n1",
                         "-n1", "-J", f"cecp_s{seed}_g{gpu}", "-o", str(template),
                         "--wrap", shlex.join(args)).split(";")[0]
            attempts[seed] += 1
            log = Path(str(template).replace("%j", job))
            print(f"submitted seed {seed} job {job}", flush=True)
        elif jobs[job] == "RUNNING":
            step = ["srun", f"--jobid={job}", "--overcommit", "--immediate=2",
                    "--gres=none", "-n1", "bash", "-c"]
            # Check the PID's exact training command and its owning Slurm job.
            guard = ('test -r /proc/$pid/environ && '
                     'tr "\\0" "\\n" < /proc/$pid/environ | grep -Fxq SLURM_JOB_ID="$1" && '
                     'tr "\\0" " " < /proc/$pid/cmdline | grep -Eq '
                     '"^python baselines/CEC_UED/cecp_general_gradient.py SEED=($2) "')
            probe = ('rows=$(nvidia-smi pmon -i "$3" -s u -c 1) || exit 1; '
                     'while read -r idx pid type sm rest; do '
                     '[[ $pid =~ ^[0-9]+$ && $sm =~ ^[0-9]+$ ]] || continue; '
                     + guard + ' && echo "$pid $sm"; done <<< "$rows"; true')
            params = ["watch", job, "|".join(seeds), gpu]
            result = output(*step, probe, *params)
            now = time.monotonic()
            for row in result.splitlines():
                pid, util = row.split()
                if int(util) or now - samples.get(pid, 0) > 95:
                    idle[pid] = now
                samples[pid] = now
                if now - idle.setdefault(pid, now) >= 600:
                    print(f"job {job} pid {pid}: 10 minutes idle, restarting", flush=True)
                    output(*step, 'pid=$4; ' + guard + ' && kill -TERM "$pid"', *params, pid)
                    idle[pid] = now
    except (subprocess.SubprocessError, OSError, ValueError) as error:
        print(error, flush=True)
    time.sleep(30)
