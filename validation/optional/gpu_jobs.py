#!/usr/bin/env python3
"""Counts the GPU jobs of this PC and answers "may one more start?" (used by gpu_gate.sh). Reads /proc and nvidia-smi only,
never signals a process. Standard library only.

A job = a process with a CUDA context (nvidia-smi compute apps) or a python process that runs one of the GPU scripts below,
also while it is still loading and has no GPU memory yet; a child of a job is the same job.
A teacher lane (round8_k2hard/gpu/lane.sh, or kick2_landing_only_collect.sh) that has no job at the moment is about to
start one (waiting for memory, or between the collection and the 64-env rollout, which take no start-up lock): it goes first.

usage: python3 -B gpu_jobs.py                                    list the jobs
       python3 -B gpu_jobs.py --need-mb 11000 [--max-jobs 3] [--settle 600] [--lock FILE]
           exit 0 when one more job may start: fewer than --max-jobs jobs, at least --need-mb MiB of GPU memory free, no
           job younger than --settle seconds (it may still grow), no teacher lane waiting, nobody blocked on the start-up
           lock FILE; otherwise exit 1 and one line with the reason. nvidia-smi errors count as "no".
"""
import argparse
import os
import subprocess
import sys

SCRIPTS = {"train_agent.py", "offline_train_agent.py", "offline_eval_checkpoints.py", "capture_offline_env_spec.py", "measure_wbt_rollout.py"}
LANES = ("round8_k2hard/gpu/lane.sh", "validation/optional/kick2_landing_only_collect.sh")


def read_procs():
    """{pid: (ppid, argv, age in s)}"""
    hz, up, out = os.sysconf("SC_CLK_TCK"), float(open("/proc/uptime").read().split()[0]), {}
    for p in filter(str.isdigit, os.listdir("/proc")):
        try:
            argv = open(f"/proc/{p}/cmdline", "rb").read().decode(errors="replace").split("\0")[:-1]
            st = open(f"/proc/{p}/stat").read().rpartition(")")[2].split()
        except OSError:  # the process ended meanwhile
            continue
        out[int(p)] = (int(st[1]), argv, up - int(st[19]) / hz)
    return out


def smi(query):
    r = subprocess.run(["nvidia-smi", *query, "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=30)
    if r.returncode:
        raise RuntimeError(f"nvidia-smi failed: {(r.stdout + r.stderr).strip()[:200]}")
    return [line.strip() for line in r.stdout.splitlines() if line.strip()]


def is_gpu_script(argv):
    if not argv or not os.path.basename(argv[0]).startswith("python") or "--check" in argv:  # --check: CPU only
        return False
    script = next((a for a in argv[1:] if not a.startswith("-")), "")
    return os.path.basename(script) in SCRIPTS


def is_lane(argv):
    return len(argv) > 1 and os.path.basename(argv[0]) in ("bash", "sh") and argv[1].endswith(LANES)


def ancestors(pid, procs):
    seen = set()
    while pid in procs and pid not in seen:
        seen.add(pid)
        pid = procs[pid][0]
        yield pid


def count(procs, gpu_pids):
    """(job pids, pids of teacher lanes without a job)"""
    cand = set(gpu_pids) | {p for p, (_, argv, _) in procs.items() if is_gpu_script(argv)}
    jobs = {p for p in cand if not cand & set(ancestors(p, procs))}
    lanes = {p for p, (_, argv, _) in procs.items() if is_lane(argv)}
    lanes = {p for p in lanes if not lanes & set(ancestors(p, procs))}
    busy = {a for j in jobs for a in ancestors(j, procs)}
    return jobs, lanes - busy


def lock_waiters(path):
    """number of processes blocked on a flock of this file (/proc/locks, lines with ->)"""
    if not os.path.exists(path):
        return 0
    ino = str(os.stat(path).st_ino)
    return sum(1 for x in open("/proc/locks") if "->" in x and x.split()[6].rpartition(":")[2] == ino)


def reason(procs, gpu_pids, free_mb, waiters, need_mb, max_jobs, settle):
    """None when one more job may start"""
    jobs, lanes = count(procs, gpu_pids)
    young = [p for p in jobs if p in procs and procs[p][2] < settle]
    if len(jobs) >= max_jobs:
        return f"{len(jobs)} GPU jobs running (limit {max_jobs})"
    if lanes:
        return f"{len(lanes)} teacher lane(s) about to start a job, they go first"
    if waiters:
        return "another launcher holds a place at the start-up lock"
    if young:
        return f"a GPU job is younger than {settle} s"
    if free_mb < need_mb:
        return f"{free_mb} MiB of GPU memory free, {need_mb} needed"
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--need-mb", type=int)
    ap.add_argument("--max-jobs", type=int, default=3)
    ap.add_argument("--settle", type=int, default=600)
    ap.add_argument("--lock", default="")
    a = ap.parse_args()
    try:
        gpu = {int(x) for x in smi(["--query-compute-apps=pid"])}
        used, total = map(int, smi(["--query-gpu=memory.used,memory.total"])[0].split(","))
    except (OSError, RuntimeError, ValueError, IndexError, subprocess.SubprocessError) as e:
        print(f"no GPU reading: {e}")
        return 1
    procs = read_procs()
    if a.need_mb is None:
        jobs, lanes = count(procs, gpu)
        print(f"{len(jobs)} GPU job(s), {total - used} of {total} MiB free")
        for kind, pids in (("job", jobs), ("lane waiting", lanes)):
            for p in sorted(pids):
                argv = procs.get(p, (0, ["?"], 0))[1]
                name = argv[argv.index("--training.name") + 1] if "--training.name" in argv[:-1] else " ".join(argv)[:160]
                print(f"  {kind} pid {p}, {procs.get(p, (0, 0, 0))[2]:.0f} s: {name}")
        return 0
    why = reason(procs, gpu, total - used, lock_waiters(a.lock) if a.lock else 0, a.need_mb, a.max_jobs, a.settle)
    if why:
        print(why)
    return 1 if why else 0


if __name__ == "__main__":
    sys.exit(main())
