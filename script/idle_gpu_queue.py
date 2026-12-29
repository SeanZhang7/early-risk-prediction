"""One-shot local queue for the PHQ ablations, then the shuffled-parent experiment.

Run with the hongyi interpreter. 'enqueue' uses the host's atd service. The
watcher imports no CUDA libraries and only exposes one idle UUID to a worker.
"""
import argparse
from datetime import datetime
import fcntl
import json
import os
from pathlib import Path
import shlex
import socket
import subprocess
import sys
import time
from uuid import UUID

from paths import Paths


P = Paths()
QUEUE = P.work / "gpu_queue"
POLL = 30
YIELD = 75
TELEMETRY_ERRORS = (OSError, ValueError, subprocess.SubprocessError)
ABLATIONS = ("lean_PHQ_plus_LSM", "lean_PHQ_plus_LSMX_no_par")
PARENT_ARGS = ("--configs", "only_LSM", "only_LSMX_no_par", "--modes", "real", "random",
               "length", "topic", "--seed", "2026", "--repeats", "3")
STAGES = (
    ("ablation", True, ("cv_all.py", "--configs", *ABLATIONS, "--repeats", "3", "--device", "cuda:0")),
    ("ablation_summary", False, ("lsm_cv_summary.py", "--boot", "2000")),
    ("shuffle", True, ("shuffled_parent.py", "train", *PARENT_ARGS, "--device", "cuda:0")),
    ("shuffle_summary", False, ("shuffled_parent.py", "summarize", *PARENT_ARGS, "--boot", "2000")),
)


def fields(line):
    parts = [v.strip() for v in line.split(",")]
    if not parts[0].startswith("GPU-") or str(UUID(parts[0][4:])) != parts[0][4:]:
        raise ValueError("Invalid device UUID")
    return parts


def other_devices(processes, own_pid=None):
    occupied = set()
    for line in processes.splitlines():
        uuid, pid = fields(line)
        if int(pid) != own_pid:
            occupied.add(uuid)
    return occupied


def idle_devices(rows, busy):
    devices, seen = set(), set()
    for line in rows.splitlines():
        uuid, mem, util = fields(line)
        if uuid in seen:
            raise ValueError("Duplicate GPU record")
        seen.add(uuid)
        if 0 <= int(mem) <= 512 and 0 <= int(util) <= 5:
            devices.add(uuid)
    return devices - other_devices(busy)


def stable_devices(samples):
    return set.intersection(*samples[-3:]) if len(samples) >= 3 else set()


def query(flag):
    return subprocess.check_output(["nvidia-smi", flag, "--format=csv,noheader,nounits"],
                                   timeout=12, text=True, stderr=subprocess.STDOUT).strip()


def processes():
    return query("--query-compute-apps=gpu_uuid,pid")


def snapshot():
    rows = query("--query-gpu=uuid,memory.used,utilization.gpu")
    if not rows:
        raise ValueError("No GPU detected")
    return rows, idle_devices(rows, processes())


def check_before_fit(uuid):
    """Recheck after loading data and before starting a new outer-fold fit."""
    import torch
    if os.environ.get("CUDA_VISIBLE_DEVICES") != uuid:
        raise RuntimeError("Unexpected worker GPU visibility")
    try:
        if not torch.cuda.is_initialized():
            if uuid not in snapshot()[1]:
                raise SystemExit(YIELD)
            if torch.cuda.device_count() != 1:
                raise RuntimeError("Single CUDA device required")
        else:
            # Some hosts hide other users' PIDs. Also check memory outside the
            # PyTorch allocator, allowing 2 GiB for context and library overhead.
            torch.cuda.empty_cache()
            free, total = torch.cuda.mem_get_info(0)
            if (total - free - torch.cuda.memory_reserved(0) > 2 * 1024**3
                    or uuid in other_devices(processes(), os.getpid())):
                raise SystemExit(YIELD)
    except TELEMETRY_ERRORS as exc:
        print("GPU check failed, rejoining queue:", exc, flush=True)
        raise SystemExit(YIELD) from exc


def status(state, stage, **details):
    record = dict(time=datetime.now().astimezone().isoformat(timespec="seconds"), host=socket.gethostname(),
                  pid=os.getpid(), state=state, stage=stage, **details)
    tmp = QUEUE / "status.tmp"
    tmp.write_text(json.dumps(record, indent=2) + "\n")
    tmp.replace(QUEUE / "status.json")


def wait_for_gpu(stage):
    samples = []
    while not (QUEUE / "STOP").exists():
        try:
            rows, available = snapshot()
            samples = samples[-2:] + [available]
            stable = stable_devices(samples)
            if stable:
                return sorted(stable)[0]
            status("waiting", stage, readings=rows.splitlines(), idle=sorted(available))
        except TELEMETRY_ERRORS as exc:
            samples.clear()
            status("waiting_for_telemetry", stage, error=str(exc))
        time.sleep(POLL)
    raise InterruptedError


def execute(stage, cmd, uuid, lock):
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=uuid or "", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1",
               OPENBLAS_NUM_THREADS="1", NUMEXPR_NUM_THREADS="1", PYTHONHASHSEED="0")
    if uuid:
        env["ERISK_QUEUE_GPU"] = uuid
    command = [sys.executable, "-B", "-u", str(P.script_dir / cmd[0]), *cmd[1:]]
    print(datetime.now().isoformat(), stage, uuid or "CPU", shlex.join(command), flush=True)
    with subprocess.Popen(command, cwd=P.root, env=env, pass_fds=(lock.fileno(),)) as worker:
        try:
            while True:
                status("running", stage, worker=worker.pid, gpu=uuid)
                try:
                    return worker.wait(timeout=POLL)
                except subprocess.TimeoutExpired:
                    if (QUEUE / "STOP").exists():
                        raise InterruptedError
                    if uuid:
                        try:
                            occupied = uuid in other_devices(processes(), worker.pid)
                        except TELEMETRY_ERRORS:
                            occupied = True
                        if occupied:
                            return YIELD
        finally:
            if worker.poll() is None:
                worker.terminate()  # Only our own child. Finished fold files are atomic.
                worker.wait()


def run():
    with (QUEUE / "worker.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            print("Queue already active.")
            return
        stage = "setup"
        try:
            if (QUEUE / "finished").exists():
                return
            print(datetime.now().isoformat(), "Watching for a free GPU on", socket.gethostname(), flush=True)
            for stage, gpu, command in STAGES:
                done = QUEUE / (stage + ".done")
                if done.exists():
                    continue
                while True:
                    if (QUEUE / "STOP").exists():
                        raise InterruptedError
                    uuid = wait_for_gpu(stage) if gpu else None
                    result = execute(stage, command, uuid, lock)
                    if gpu and result == YIELD:
                        print("GPU no longer free, waiting before resuming.", flush=True)
                        continue
                    if result:
                        raise RuntimeError(f"{stage} exited with code {result}. See queue.log")
                    done.touch()
                    break
            status("finished", stage)
            (QUEUE / "finished").touch()
            print("Finished both experiments and reports.", flush=True)
        except InterruptedError:
            status("stopped", stage)
        except Exception as exc:
            status("failed", stage, error=str(exc))
            raise


def enqueue():
    if (QUEUE / "finished").exists() or (QUEUE / "STOP").exists():
        raise SystemExit("Queue is already finished or stopped. Check its status first.")
    cmd = shlex.join([sys.executable, "-B", "-u", str(Path(__file__).resolve()), "run"])
    job = f"umask 077\nexec {cmd} >> {shlex.quote(str(QUEUE / 'queue.log'))} 2>&1\n"
    # at saves its environment to the spool. Do not forward tokens or unrelated shell state.
    env = {k: os.environ[k] for k in ("HOME", "USER", "LOGNAME") if k in os.environ}
    env.update(PATH="/usr/bin:/bin", LANG="C.UTF-8", SHELL="/bin/sh")
    subprocess.run(["at", "-M", "now"], cwd=P.root, input=job, env=env, text=True, check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("status", "enqueue", "run", "plan"), nargs="?", default="status")
    action = parser.parse_args().action
    if action == "plan":
        for stage, _, cmd in STAGES:
            print(stage, shlex.join(cmd))
        return
    if action == "status":
        path = QUEUE / "status.json"
        print(path.read_text() if path.is_file() else "No queue status yet.")
        return
    if "CUDA_VISIBLE_DEVICES" in os.environ or "SLURM_JOB_ID" in os.environ:
        raise SystemExit("Local host queue requires unrestricted host GPU discovery. Keep scheduler allocations intact.")
    os.umask(0o077)
    QUEUE.mkdir(parents=True, exist_ok=True)
    if action == "enqueue":
        enqueue()
    else:
        run()


if __name__ == "__main__":
    main()
