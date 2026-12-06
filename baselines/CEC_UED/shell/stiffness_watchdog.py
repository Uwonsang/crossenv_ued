"""Run stiffness jobs in docker, one tmux window per GPU, and auto-resume hangs.

Several servers can share one job list: run the same command (same --queue
and job arguments) on each server. A GPU without a job of ours claims the
largest unclaimed job whose MEM_MIB fits its free memory (minus
--mem-margin-mb) through a directory on the shared NAS (mkdir is atomic on
NFS), so partly used GPUs still take smaller num_envs jobs.

Run on the host, inside a tmux session, from the repository root:
    tmux new -s stiff
    python3 baselines/CEC_UED/shell/stiffness_watchdog.py --queue stiff300m \
        --algos ippo idaac --seeds 0 1 2 \
        --num-envs 256 128 64 32 --total-steps 300000000

Each GPU gets a tmux window "gpu<N>" in the current session that shows the
live training output of its current job (docker run ... python ...).
A job whose own container processes stay at 0% SM utilization (nvidia-smi
pmon) for --idle-minutes is stopped; only containers started by this
watchdog are ever stopped, other users' GPU work is ignored. If its
final checkpoint (seed{S}_ckpt0*_updates*.pkl) exists and is non-empty it
is marked done;
otherwise it is relaunched with RESUME_XPID taken from its log.
A job that dies with a GPU out-of-memory error is not retried on that GPU:
its claim is released so another GPU or server (where it fits) takes it
later. Each watchdog keeps running until every job is done or failed.

Claims live in <queue-root>/<queue>/<job>/ (owner, done, failed). Restarting
the watchdog on the same server re-takes that server's unfinished jobs and
resumes them from their logs. Run only one watchdog per server per queue. To
hand a dead server's job to others, delete its claim directory.
"""

import argparse
import glob
import itertools
import json
import os
import shlex
import shutil
import socket
import subprocess
import threading
import time

TRAIN_SCRIPTS = {
    "ippo": "baselines/CEC_UED/ippo_general_gradient.py",
    "idaac": "baselines/CEC_UED/idaac_general_gradient.py",
    "decoupled": "baselines/CEC_UED/ippo_general_gradient_decouple.py",
}
LAYOUT = "cramped_room_9"
SCHEDULE_STEPS = 3000000000
PROJECT_NAME = "cec_stiffness_100m"
POLL_SECONDS = 30
HOST = socket.gethostname()
# GPU memory (MiB) reserved per job; the container preallocates exactly this
# much (XLA_PYTHON_CLIENT_MEM_FRACTION). Allocator peak_bytes_in_use measured
# on an RTX 3090 (NUM_STEPS=256, stiffness on): ippo 3834/7579/15069/14425,
# idaac 3834/7579/15069/21988 MiB for 32/64/128/256 envs; values are peak
# +15% rounded up, except idaac 256 (+~1 GiB so it still fits a 24 GiB GPU).
# decoupled was not measured and reuses ippo.
MEM_MIB = {
    "ippo": {32: 4608, 64: 8960, 128: 17408, 256: 16640},
    "idaac": {32: 4608, 64: 8960, 128: 17408, 256: 23040},
}
MEM_MIB["decoupled"] = MEM_MIB["ippo"]

launch_lock = threading.Lock()
print_lock = threading.Lock()


def log(msg):
    with print_lock:
        print(f"[{time.strftime('%m-%d %H:%M:%S')}] {msg}", flush=True)


def sh(*cmd):
    return subprocess.run(cmd, capture_output=True, text=True).stdout.strip()


def container_gpu_util(gpu, container):
    """Max SM% of this container's processes only (other users are ignored).
    None if nvidia-smi fails (e.g. driver/library version mismatch)."""
    pids = set(sh("docker", "top", container, "-eo", "pid").split()[1:])
    out = sh("nvidia-smi", "pmon", "-c", "1", "-s", "u", "-i", str(gpu))
    if not out.startswith("#"):
        return None
    util = 0
    for line in out.splitlines():
        fields = line.split()
        if line.startswith("#") or len(fields) < 4 or fields[1] not in pids:
            continue
        if fields[3].isdigit():
            util = max(util, int(fields[3]))
    return util


def container_running(name):
    return bool(sh("docker", "ps", "-q", "-f", f"name=^{name}$"))


def run_dir_from_log(log_path):
    """Last 'Working on:' directory printed by the training script."""
    if not os.path.exists(log_path):
        return None
    with open(log_path, errors="ignore") as f:
        lines = f.read().splitlines()
    run_dir = None
    for i, line in enumerate(lines[:-1]):
        if line.startswith("Working on:"):
            run_dir = lines[i + 1].strip()
    return run_dir


def is_finished(run_dir, seed):
    """A final checkpoint exists and is non-empty (a save that hangs inside
    pickle.dump leaves a 0-byte file)."""
    return bool(run_dir) and any(
        os.path.getsize(p) > 0
        for p in glob.glob(os.path.join(run_dir, f"seed{seed}_ckpt0*_updates*.pkl"))
    )


def oom_in_log(log_path, offset):
    """True if the log written since byte offset shows a GPU OOM."""
    with open(log_path, "rb") as f:
        f.seek(offset)
        text = f.read().decode(errors="ignore")
    return "RESOURCE_EXHAUSTED" in text or "out of memory" in text


def job_name(job):
    algo, num_envs, seed = job
    return f"{algo}_envs{num_envs}_seed{seed}"


def read_owner(claim_dir):
    try:
        with open(os.path.join(claim_dir, "owner")) as f:
            return f.read().split()[0]
    except (OSError, IndexError):
        return None


def job_mem(job):
    algo, num_envs, _ = job
    return MEM_MIB[algo][num_envs]


def all_finished(jobs, args):
    return all(any(os.path.exists(os.path.join(args.queue_dir, job_name(j), m))
                   for m in ("done", "failed"))
               for j in jobs)


def claim_next(jobs, args, gpu, free_mib, oom_skip):
    """Claim the first unclaimed job (largest memory first) that fits and
    has not run out of memory on this GPU before."""
    for job in jobs:
        if job_mem(job) > free_mib or (job, gpu) in oom_skip:
            continue
        claim_dir = os.path.join(args.queue_dir, job_name(job))
        try:
            os.mkdir(claim_dir)
        except FileExistsError:
            continue
        with open(os.path.join(claim_dir, "owner"), "w") as f:
            f.write(f"{HOST} gpu{gpu} pid{os.getpid()} {time.strftime('%Y-%m-%d %H:%M:%S')}\n")
        return job
    return None


def run_job(gpu, job, args, total_mib):
    """Returns "done" (final checkpoint exists), "oom" or "failed"."""
    mem_fraction = f"{job_mem(job) / total_mib:.3f}"
    algo, num_envs, seed = job
    name = job_name(job)
    log_path = os.path.join(args.log_dir, f"{name}.log")
    # Pick up where a previous watchdog on this server left off.
    run_dir = run_dir_from_log(log_path)
    if is_finished(run_dir, seed):
        log(f"GPU{gpu} already finished {name} ({run_dir})")
        return "done"
    resume_xpid = os.path.basename(run_dir.rstrip("/")) if run_dir else ""

    for attempt in range(args.max_restarts + 1):
        overrides = [
            f"ENV_KWARGS.layout={LAYOUT}",
            f"NUM_ENVS={num_envs}",
            f"SEED={seed}",
            f"TOTAL_TIMESTEPS={args.total_steps}",
            f"MAX_TRAIN_STEPS={SCHEDULE_STEPS}",
            "STIFFNESS.ENABLED=True",
            "STIFFNESS.CHUNK_SIZE=16",
            "STIFFNESS.INTERVAL_ENV_STEPS=0",
            f"PROJECT={PROJECT_NAME}",
            "WANDB_MODE=online",
        ]
        if resume_xpid:
            overrides.append(f"RESUME_XPID={resume_xpid}")
        train_cmd = shlex.join(["python", "-u", TRAIN_SCRIPTS[algo], *overrides])
        container = f"stiff_{name}_{os.getpid()}_{attempt}"
        docker_cmd = [
            "docker", "run", "-it", "--rm", f"--gpus=device={gpu}", "--ipc=host",
            "--name", container,
            "-e", f"XLA_PYTHON_CLIENT_MEM_FRACTION={mem_fraction}",
            "-v", f"{args.repo}:/app", "-v", f"{args.nas}:/app/nas",
            "-w", "/app", args.image,
            "bash", "-c", f"{train_cmd} 2>&1 | tee -a {shlex.quote(log_path)}",
        ]
        with open(log_path, "a") as f:
            f.write(f"\n===== {HOST} attempt {attempt} GPU{gpu} {train_cmd}\n")
        log_start = os.path.getsize(log_path)

        # xpid is a 1-second timestamp: space launches so parallel runs never
        # share a checkpoint directory.
        with launch_lock:
            log(f"GPU{gpu} start {name} ({job_mem(job)} MiB, attempt {attempt}, "
                f"resume='{resume_xpid}')")
            subprocess.run(["tmux", "respawn-pane", "-k", "-t",
                            f"{args.session}:gpu{gpu}", shlex.join(docker_cmd)],
                           check=True)
            for _ in range(120):
                if container_running(container):
                    break
                time.sleep(1)
            time.sleep(2)

        idle_since = None
        hung = False
        while container_running(container):
            time.sleep(POLL_SECONDS)
            util = container_gpu_util(gpu, container)
            if util is None:  # unknown: never treat as idle
                continue
            if util == 0:
                idle_since = idle_since or time.time()
                if time.time() - idle_since >= args.idle_minutes * 60:
                    hung = True
                    log(f"GPU{gpu} {name}: 0% util for {args.idle_minutes} min, stopping")
                    sh("docker", "stop", "-t", "30", container)
            else:
                idle_since = None

        run_dir = run_dir_from_log(log_path)
        if is_finished(run_dir, seed):
            log(f"GPU{gpu} done {name} ({run_dir})")
            return "done"
        if not hung and oom_in_log(log_path, log_start):
            log(f"GPU{gpu} {name}: out of memory, releasing it for another GPU")
            return "oom"
        if not hung:
            log(f"GPU{gpu} {name} exited without final ckpt; see {log_path}")
        if run_dir:
            resume_xpid = os.path.basename(run_dir.rstrip("/"))
    log(f"GPU{gpu} GAVE UP {name} after {args.max_restarts} restarts, see {log_path}")
    return "failed"


def run_and_mark(gpu, job, args, total_mib, oom_skip):
    result = run_job(gpu, job, args, total_mib)
    claim_dir = os.path.join(args.queue_dir, job_name(job))
    if result == "oom":
        oom_skip.add((job, gpu))
        shutil.rmtree(claim_dir)
        return
    with open(os.path.join(claim_dir, result), "w") as f:
        f.write(f"{HOST} gpu{gpu} {time.strftime('%Y-%m-%d %H:%M:%S')}\n")


def gpu_memory():
    """{gpu index: (free MiB, total MiB)} for every GPU on this server."""
    mem = {}
    for line in sh("nvidia-smi", "--query-gpu=index,memory.used,memory.total",
                   "--format=csv,noheader,nounits").splitlines():
        fields = [x.strip() for x in line.split(",")]
        if len(fields) != 3 or not all(f.isdigit() for f in fields):
            continue  # nvidia-smi error text: claim nothing this round
        idx, used, total = fields
        mem[idx] = (int(total) - int(used), int(total))
    return mem


def ensure_window(gpu, args):
    windows = sh("tmux", "list-windows", "-t", args.session, "-F", "#W").split()
    if f"gpu{gpu}" not in windows:
        subprocess.run(["tmux", "new-window", "-d", "-t", args.session,
                        "-n", f"gpu{gpu}"], check=True)
        sh("tmux", "set-option", "-w", "-t", f"{args.session}:gpu{gpu}",
           "remain-on-exit", "on")


def schedule(jobs, args):
    """Keep one job on every GPU whose free memory (lower of the last two
    checks) fits an unclaimed job, until every job is done or failed (a
    released OOM job can come back at any time)."""
    running = {}
    prev_free = {}
    oom_skip = set()  # (job, gpu) pairs that ran out of memory here
    while True:
        running = {g: t for g, t in running.items() if t.is_alive()}
        if not running and all_finished(jobs, args):
            return
        for gpu, (free, total) in gpu_memory().items():
            if gpu in running or (args.gpus and gpu not in args.gpus):
                prev_free.pop(gpu, None)
                continue
            stable_free = min(free, prev_free.get(gpu, -1))
            prev_free[gpu] = free
            job = claim_next(jobs, args, gpu, stable_free - args.mem_margin_mb,
                             oom_skip)
            if job is None:
                continue
            prev_free.pop(gpu, None)
            ensure_window(gpu, args)
            # daemon: Ctrl-C on the watchdog exits at once (containers keep
            # running and are stopped when the watchdog is started again).
            t = threading.Thread(target=run_and_mark,
                                 args=(gpu, job, args, total, oom_skip), daemon=True)
            t.start()
            running[gpu] = t
        time.sleep(POLL_SECONDS)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--queue", required=True,
                   help="shared job-list name; use the same one on every server")
    p.add_argument("--gpus", nargs="+", default=None,
                   help="GPUs this server may use (default: all)")
    p.add_argument("--mem-margin-mb", type=int, default=1024,
                   help="free memory left untouched on a GPU for others")
    p.add_argument("--algos", nargs="+", required=True, choices=TRAIN_SCRIPTS)
    p.add_argument("--seeds", nargs="+", type=int, required=True)
    p.add_argument("--num-envs", nargs="+", type=int, default=[32, 64, 128, 256])
    p.add_argument("--total-steps", type=int, default=300000000)
    p.add_argument("--idle-minutes", type=float, default=10)
    p.add_argument("--max-restarts", type=int, default=3)
    p.add_argument("--image", default="wilf93/jax_ued:v6")
    p.add_argument("--nas", default="/mnt/nas/wonsang/crossenv_ued")
    p.add_argument("--queue-root", default=None,
                   help="shared directory for claims (default: <nas>/stiffness_queue)")
    p.add_argument("--session", default=None,
                   help="tmux session for the gpu windows (default: current)")
    args = p.parse_args()
    args.repo = os.getcwd()
    # Relative so the same path works on the host and inside the container.
    args.log_dir = os.path.join("logs", "stiffness_watchdog", args.queue)
    args.queue_dir = os.path.join(
        args.queue_root or os.path.join(args.nas, "stiffness_queue"), args.queue
    )
    if args.session is None:
        if "TMUX" not in os.environ:
            p.error("run inside tmux or pass --session")
        args.session = sh("tmux", "display-message", "-p", "#S")

    jobs = sorted(itertools.product(args.algos, args.num_envs, args.seeds),
                  key=job_mem, reverse=True)
    spec = {"algos": args.algos, "num_envs": args.num_envs, "seeds": args.seeds,
            "total_steps": args.total_steps}
    os.makedirs(args.queue_dir, exist_ok=True)
    spec_path = os.path.join(args.queue_dir, "spec.json")
    try:
        with open(spec_path, "x") as f:
            json.dump(spec, f)
    except FileExistsError:
        with open(spec_path) as f:
            saved = json.load(f)
        if saved != spec:
            p.error(f"queue '{args.queue}' was created with {saved}, got {spec}")

    # Release this server's unfinished claims left by a previous watchdog.
    for job in jobs:
        claim_dir = os.path.join(args.queue_dir, job_name(job))
        if (read_owner(claim_dir) == HOST
                and not os.path.exists(os.path.join(claim_dir, "done"))
                and not os.path.exists(os.path.join(claim_dir, "failed"))):
            # Killing the tmux pane does not stop the container, so stop the
            # previous watchdog's container before the job can run again.
            for c in sh("docker", "ps", "-q", "-f",
                        f"name=^stiff_{job_name(job)}_").split():
                sh("docker", "stop", "-t", "30", c)
            shutil.rmtree(claim_dir)
            log(f"released own unfinished claim {job_name(job)}")

    os.makedirs(args.log_dir, exist_ok=True)
    log(f"{HOST}: queue {args.queue_dir} ({len(jobs)} jobs), "
        f"GPUs {args.gpus or 'all'}, memory margin {args.mem_margin_mb} MiB, "
        f"tmux session '{args.session}', logs in {args.log_dir}")
    schedule(jobs, args)
    log("all jobs are done or failed")


if __name__ == "__main__":
    main()
