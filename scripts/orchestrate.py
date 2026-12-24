"""Checkpoint-aware experiment orchestrator.

Jobs are (name, shell command, done-marker path, deps, mem_gb). A job is skipped if its marker exists.
Jobs are launched on the GPU with the most free memory (we never touch other users' processes); a job that
fails is retried up to `retries` times (OOM on a shared GPU is common) and every failure is appended to
logs/failures.jsonl. Usage:
    python scripts/orchestrate.py <phase> [<phase> ...]   (phases are defined in scripts/jobs.py)
"""
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from jobs import PHASES  # noqa: E402

LOG = ROOT / "logs"
MAX_PER_GPU = int(os.environ.get("MAX_PER_GPU", 2))
GPUS = [int(g) for g in os.environ.get("GPUS", "0,1").split(",")]


def free_mem():
    out = subprocess.run(["nvidia-smi", "--query-gpu=index,memory.free", "--format=csv,noheader,nounits"],
                         capture_output=True, text=True).stdout.strip().splitlines()
    return {int(a): int(b) / 1024 for a, b in (l.split(",") for l in out)}


def done(job):
    return (ROOT / job["marker"]).exists()


def pid_alive(pid):
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


def external_running(job):
    f = LOG / "jobs" / f"{job['name']}.running"
    if f.exists():
        try:
            pid, gpu = map(int, f.read_text().split())
        except ValueError:
            return None
        if pid_alive(pid):
            return pid, gpu
    return None


class _Ext:
    """a job started by a previous orchestrator instance that is still running"""
    def __init__(self, pid):
        self.pid = pid

    def poll(self):
        return None if pid_alive(self.pid) else 0


def run(jobs, retries=3):
    pending = [j for j in jobs if not done(j)]
    running = {}       # name -> (Popen, gpu, job, logf)
    for j in list(pending):
        ext = external_running(j)
        if ext:
            running[j["name"]] = (_Ext(ext[0]), ext[1], j, open(os.devnull, "w"))
            pending.remove(j)
            print(f"[attach] {j['name']} pid={ext[0]} GPU{ext[1]}", flush=True)
    attempts = {}
    finished = {j["name"] for j in jobs if done(j)}
    failed = set()
    while pending or running:
        for name, (p, g, job, lf) in list(running.items()):
            rc = p.poll()
            if rc is None:
                continue
            del running[name]
            lf.close()
            if rc == 0 and done(job):
                finished.add(name)
                print(f"[done] {name}", flush=True)
            else:
                attempts[name] = attempts.get(name, 0) + 1
                lp = LOG / "jobs" / f"{name}.log"
                tail = open(lp).read()[-1500:] if lp.exists() else ""
                with open(LOG / "failures.jsonl", "a") as f:
                    f.write(json.dumps({"job": name, "rc": rc, "attempt": attempts[name], "time": time.time(),
                                        "tail": tail}) + "\n")
                print(f"[FAIL] {name} rc={rc} attempt={attempts[name]}", flush=True)
                if attempts[name] < retries:
                    pending.append(job)
                else:
                    failed.add(name)
        launched = False
        for job in list(pending):
            if done(job):
                pending.remove(job)
                finished.add(job["name"])
                continue
            if any(d in failed for d in job.get("deps", [])):
                pending.remove(job)
                failed.add(job["name"])
                print(f"[skip] {job['name']} (dependency failed)", flush=True)
                continue
            if not all(d in finished for d in job.get("deps", [])):
                continue
            if job.get("marker_deps") and not (ROOT / job["marker_deps"]).exists():
                continue
            fm = free_mem()
            load = {g: sum(1 for (_, gg, _, _) in running.values() if gg == g) for g in GPUS}
            cands = [g for g in GPUS if fm[g] >= job.get("mem_gb", 10) and load[g] < MAX_PER_GPU]
            if not cands:
                continue
            g = max(cands, key=lambda x: fm[x])
            (LOG / "jobs").mkdir(parents=True, exist_ok=True)
            lf = open(LOG / "jobs" / f"{job['name']}.log", "a")
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(g))
            p = subprocess.Popen(["bash", "-c", f"source scripts/env.sh && {job['cmd']}"], cwd=ROOT, env=env,
                                 stdout=lf, stderr=subprocess.STDOUT)
            running[job["name"]] = (p, g, job, lf)
            (LOG / "jobs" / f"{job['name']}.running").write_text(f"{p.pid} {g}")
            pending.remove(job)
            print(f"[start] {job['name']} on GPU{g} (free {fm[g]:.0f} GB)", flush=True)
            launched = True
            time.sleep(45)        # let memory usage materialise before the next placement decision
            break
        if not launched:
            time.sleep(20)
    print(f"finished={len(finished)} failed={sorted(failed)}", flush=True)
    return failed


if __name__ == "__main__":
    jobs = []
    for ph in sys.argv[1:]:
        jobs += PHASES[ph]()
    failed = run(jobs)
    sys.exit(1 if failed else 0)
