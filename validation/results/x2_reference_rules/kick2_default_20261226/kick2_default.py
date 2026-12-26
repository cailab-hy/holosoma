#!/usr/bin/env python3
"""2026-12-26 17:16, user: "예외로 두자 그리고 지금 다시 3개 pc에서 돌릴 계획짜자 largebox 랑 kick2 기본 다 설정해주고".
Makes the 1.15x kick2 (landing repaired; clip k1flat115r 29f20bba, teacher seed 1, collection k1flat115r_s1) the X2 kick2 default, the way 2026-12-21 made lb_fwd_lw3 the
largebox default. Nothing is deleted. Unlike largebox the OLD default (k070s, seed 1) stays in use (robot policies, second row of the table): it keeps its place under the tag
k070s: data set ..._k070s_s1_dataset.h5, teacher ..._episode_data_k070s_s1_seed1, offline runs ..._kick2_k070s_<cell>_seedN, clip validation/results/x2_reference_rules/kick2/
(746b76f2); the strings inside its files are rewritten to these places, because the default path now opens another clip and another data set. The same clip fix for the other runs
made on k070s through the default path (teachers seeds 2-5, delay teachers, r7k070s4, r8k070sp90, r9dly2).
Version after the review of 2026-12-26 18:34 (review/switch/notes.md), which found and tested:
  1. the checkpoints 1000-9000 of the k070s teacher still carry the names of before 2026-12-11 (rules1211_k070s_e48, kick2_candidates/k070s): both name sets are known, and
     the RESULT of every file is checked (run name, data set, side file, clip, nothing old left) instead of "every file changed"
  2. it can be started again after a stop at any point: the list of runs is fixed at the first start (runs_pass1.json), finished steps are kept in journal.txt, every step may be repeated
  3. plan reads the strings of every checkpoint and checks the result before anything is changed
  4. pilots that chain23 / chain25 still read by name, and the teacher of the new data (k2tags / check_cells look it up at the end of those trainings), wait for pass 2;
     pass 2 needs a finished pass 1 and no living chain, lane, sweep or evaluation
  5. also: robot package logs/teacher/kick2, posthoc_eval_*/posthoc_eval.json, provenance json of k070sp90_s1, transfer tar of 12/11; both h5 files become read-only
  6. "unpacked": runs of k070s that come from r3090 / r7780 later (their folder gets the tag from x2_grid_pcs.sh, their yaml and checkpoints do not)

  python -B kick2_default.py plan [2]      what would be done, with the check of every checkpoint (reads only)
  python -B kick2_default.py do 1          data set, side files, clip, runs and teacher on k070s, robot package, finished pilots
  python -B kick2_default.py do 2          the other pilots, teacher of the new data, second name of the data set -> trash folder
  python -B kick2_default.py do unpacked   k070s runs from another PC
Backups (byte copies of yaml, last .pt / .onnx, posthoc json), MANIFEST.txt, journal.txt: /home/cai/holosoma_trash/cleanup_20261226_kick2_default
"""
import fcntl, glob, hashlib, json, os, re, shutil, sys, zipfile
from concurrent.futures import ProcessPoolExecutor

ROOT = "/home/cai/holosoma"; W = f"{ROOT}/logs/WholeBodyTracking"; OD = f"{ROOT}/offline_data"
TR = "/home/cai/holosoma_trash/cleanup_20261226_kick2_default"
X = "x2_ultra_29dof_wbt_lafan_kick2"; H = f"{X}_fastsac_1m_episode_env256"; T = f"{X}_fast_sac_episode_data"
H_DEF, H_OLD, H_NEW = f"{H}_dataset.h5", f"{H}_k070s_s1_dataset.h5", f"{H}_k1flat115r_s1_dataset.h5"
C = "fight1_subject3_frames_5000_5241_mj.npz"
REL = f"holosoma/data/motions/x2_ultra_29dof/whole_body_tracking/{C}"            # how the preset names the default clip
DEF = f"{ROOT}/src/holosoma/{REL}"; ARCH = f"{ROOT}/validation/results/x2_reference_rules/kick2/{C}"
NEWREL = f"validation/results/x2_reference_rules/kick2_g1like/round10_harder/clips/k1flat115r/{C}"; NEW = f"{ROOT}/{NEWREL}"
KC = f"validation/results/x2_reference_rules/kick2_candidates/k070s/{C}"         # where the k070s clip stood until 2026-12-11 (gone since)
M_OLD, M_NEW = "746b76f2fd1fdeb0723cf61d2d29889c", "29f20bba4f03a2d4cb2210bd5a70defd"
SIDE = (".acl_quality.npz", ".aw_weights.npz", ".epq_is_weight.npz"); KNN = ".epq_knn50.critic_observations.npz"
CELL = r"(?:bc|iql|cql|aw_cql|hong_advantage_cql|epq|acl_ql_v2)(?:_alpha\d+p\d)?_seed\d"
LATER = ("alpha1p0_seed1", "alpha2p0_seed2")                                     # cells of chain23.sh / chain25.sh: read by name until those end
MODE = sys.argv[1] if len(sys.argv) > 1 else "plan"; PASS = sys.argv[2] if len(sys.argv) > 2 else "1"
DRY = MODE != "do"; NP = 6; COUNT = 0


def md5(p):
    h = hashlib.md5()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""): h.update(b)
    return h.hexdigest()


def write(p, s):                                                                 # whole file or nothing
    with open(p + ".tmp", "w") as f: f.write(s); f.flush(); os.fsync(f.fileno())
    os.replace(p + ".tmp", p)


# ---------- steps: printed, run once, written down at once; a second start skips what is written down, and every step may also be repeated
def journal(): return set(open(f"{TR}/journal.txt").read().split("\n")) if os.path.isfile(f"{TR}/journal.txt") else set()


def act(msg, fn=None, key=None):
    global COUNT; key = (key or msg).replace("\n", " "); COUNT += 1
    if not DRY and key in DONE: print("done before: " + msg, flush=True); return
    print(("PLAN " if DRY else "") + msg, flush=True)
    if DRY: return
    if fn: fn()
    for f, s in ((f"{TR}/MANIFEST.txt", msg), (f"{TR}/journal.txt", key)):
        with open(f, "a") as g: g.write(s + "\n"); g.flush(); os.fsync(g.fileno())
    DONE.add(key)


def mv(a, b):
    if os.path.exists(b) and not os.path.exists(a): return                       # done, the stop came before the journal line
    assert os.path.exists(a) and not os.path.exists(b), (a, b)
    os.makedirs(os.path.dirname(b), exist_ok=True); os.rename(a, b)


def keep(f, bk):                                                                 # byte copy, never over an earlier one (that is the original)
    q = f"{bk}/{os.path.basename(f)}"
    if not os.path.exists(q): os.makedirs(bk, exist_ok=True); shutil.copy2(f, q + ".part"); os.replace(q + ".part", q)


# ---------- strings: exact values or the file name inside an offline_data path; every group has its own table
def table(kind, old_run=None, new_run=None):
    dflt = (REL, DEF, f"src/holosoma/{REL}")
    clip, src = {"old": (ARCH, dflt + (f"{ROOT}/{KC}", KC)), "clip": (ARCH, dflt), "new": (REL, (NEW, NEWREL))}[kind]
    t = {"exact": {p: clip for p in src}, "h5": (), "name": new_run, "old": old_run, "clip": clip, "data": None, "gone": ("k1flat115r",) if kind == "new" else ("motions/x2_ultra_29dof/whole_body_tracking/fight1", "kick2_candidates")}
    if old_run: t["exact"][old_run] = new_run
    if kind == "old": t["h5"], t["data"], t["gone"] = ((H_DEF, H_OLD), (f"{H}_rules1211_k070s_e48_dataset.h5", H_OLD)), H_OLD, t["gone"] + ("rules1211", H_DEF)
    if kind == "old" and old_run == f"{T}_seed1": t["exact"][f"{T}_rules1211_k070s_e48_seed1"] = new_run
    if kind == "new": t["h5"], t["data"] = ((H_NEW, H_DEF),), H_DEF
    return t


def rw(o, t):
    if isinstance(o, str):
        if o in t["exact"]: return t["exact"][o]
        for a, b in t["h5"]:
            if os.path.basename(o).startswith(a): return o.replace(a, b)
        return o
    if isinstance(o, dict): return {k: rw(v, t) for k, v in o.items()}
    if isinstance(o, list): return [rw(v, t) for v in o]
    if isinstance(o, tuple): return tuple(rw(v, t) for v in o)
    return o


def strings(o):
    if isinstance(o, str): yield o
    elif isinstance(o, dict):
        for v in o.values(): yield from strings(v)
    elif isinstance(o, (list, tuple)):
        for v in o: yield from strings(v)


def check(cfg, args, t, where):
    """the config after the rewrite: this run name, this data set and side file, this clip, and none of the old strings"""
    c = cfg["algo"]["config"]; m = cfg["command"]["setup_terms"]["motion_command"]["params"]["motion_config"]["motion_file"]
    assert m == t["clip"], (where, "clip", m)
    if t["name"]: assert cfg["training"]["name"] == t["name"], (where, "name", cfg["training"]["name"])
    for q in (c, args or {}):
        if t["data"] and "offline_dataset_path" in q: assert q["offline_dataset_path"] == f"offline_data/{t['data']}", (where, q["offline_dataset_path"])
        if t["data"] and q.get("aw_weights_path"): assert q["aw_weights_path"] == f"offline_data/{t['data']}.aw_weights.npz", (where, q["aw_weights_path"])
    left = sorted({s for s in strings((cfg, args or {})) if any(g in s for g in t["gone"])}); assert not left, (where, left)


def rw_line(line, t):                                       # "  key: value" of the yaml
    m = re.match(r"^(\s*(?:- )?[\w.]+:\s+)(\S+)(\s*)$", line)
    return line if not m else m[1] + rw(m[2], t) + m[3]


def fix_yaml(p, t):
    import yaml
    s = open(p).read(); n = "".join(rw_line(x, t) for x in s.splitlines(True)); a, b = yaml.safe_load(s), yaml.safe_load(n)
    assert rw(a, t) == b, p; check(b, None, t, p); return n, sum(x != y for x, y in zip(s.splitlines(), n.splitlines()))


def same(a, b):
    import torch
    if isinstance(a, torch.Tensor): return isinstance(b, torch.Tensor) and a.dtype == b.dtype and a.shape == b.shape and (torch.equal(a, b) or torch.equal(torch.isnan(a), torch.isnan(b)) and torch.equal(torch.nan_to_num(a), torch.nan_to_num(b)))
    if isinstance(a, dict): return isinstance(b, dict) and list(a) == list(b) and all(same(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple)): return type(a) is type(b) and len(a) == len(b) and all(same(x, y) for x, y in zip(a, b))
    return a == b or (a != a and b != b)


def fix_pt(a):
    p, t, dry = a; import torch; torch.set_num_threads(1)
    ck = torch.load(p, map_location="cpu", weights_only=False, mmap=dry); new = dict(ck); K = [k for k in ("args", "experiment_config") if k in ck]
    for k in K: new[k] = rw(ck[k], t)
    check(new["experiment_config"], new.get("args"), t, p)
    if dry or same({k: ck[k] for k in K}, {k: new[k] for k in K}): return 0
    tmp = p + ".tmp_rewrite"; torch.save(new, tmp); chk = torch.load(tmp, map_location="cpu", weights_only=False)
    assert list(chk) == list(ck) and all(same(ck[k], chk[k]) for k in ck if k not in K) and all(same(new[k], chk[k]) for k in K), p
    st = os.stat(p); os.replace(tmp, p); os.utime(p, ns=(st.st_atime_ns, st.st_mtime_ns)); return 1


def fix_onnx(a):
    p, t, dry = a; import onnx
    m = onnx.load(p); g = m.graph.SerializeToString(); n = 0
    for q in m.metadata_props:
        try: v = json.loads(q.value)
        except ValueError: v = q.value
        w = rw(v, t)
        if q.key == "experiment_config": check(w, None, t, p)
        if w != v: q.value = w if isinstance(w, str) else json.dumps(w); n += 1
    if dry or not n: return 0
    tmp = p + ".tmp_rewrite"; onnx.save(m, tmp); assert onnx.load(tmp).graph.SerializeToString() == g, p
    st = os.stat(p); os.replace(tmp, p); os.utime(p, ns=(st.st_atime_ns, st.st_mtime_ns)); return 1


def fix_run(src, t, dst=None):
    """run folder src (or dst, when a stopped start has renamed it already): backup, strings of every file, new folder name"""
    dst = dst or src; b, bk = os.path.basename(src), f"{TR}/files_before/{os.path.basename(src)}"
    if f"run {b}" in DONE and not DRY: print("done before: " + b, flush=True); return
    d = src if os.path.isdir(src) else dst; assert os.path.isdir(d) and (src == dst or not os.path.exists(dst) or not os.path.exists(src)), (src, dst)
    pts, ons, y = sorted(glob.glob(f"{d}/*.pt")), sorted(glob.glob(f"{d}/*.onnx")), f"{d}/holosoma_config.yaml"
    js = glob.glob(f"{d}/posthoc_eval*.json") + glob.glob(f"{d}/posthoc_eval_*/posthoc_eval.json")
    if os.path.isfile(y):
        for f in [y] + pts[-1:] + ons[-1:]:
            if not DRY: keep(f, bk)
        for f in js:
            if not DRY: keep(f, f"{bk}/{os.path.relpath(os.path.dirname(f), d)}" if os.path.dirname(f) != d else bk)
        n, k = fix_yaml(y, t)
        with ProcessPoolExecutor(NP) as ex: a, o = sum(ex.map(fix_pt, [(p, t, DRY) for p in pts], chunksize=4)), sum(ex.map(fix_onnx, [(p, t, DRY) for p in ons]))
        if not DRY and k: write(y, n)                       # last: as long as the yaml is the old one, the run has to be done again
    else: k = a = o = 0
    for j in js if t["name"] else []:                       # "run_dir": ".../<time>-<run>-locomotion"
        s = open(j).read(); n = s.replace(f"-{t['old']}-locomotion\"", f"-{t['name']}-locomotion\"")
        if n != s and not DRY: json.loads(n); write(j, n)
    act(f"run {b}: yaml {k} lines, {len(pts)} .pt and {len(ons)} .onnx checked" + ("" if DRY else f" ({a} and {o} rewritten in this start)") + f", {len(js)} posthoc json" + (f"; renamed {src} -> {dst}" if src != dst else ""), (lambda: mv(src, dst)) if src != dst else None, key=f"run {b}")


def side(src, dst, name):
    """side file with another stored data-set name; arrays and compression unchanged"""
    def go():
        import numpy as np
        comp = any(i.compress_type != zipfile.ZIP_STORED for i in zipfile.ZipFile(src).infolist())
        with np.load(src, allow_pickle=False) as z: d = {k: z[k] for k in z.files}
        e = {k: (np.array(name) if k == "h5" else np.array(f"offline_data/{name}") if k == "source_h5" else v) for k, v in d.items()}
        tmp = dst + ".tmp.npz"; (np.savez_compressed if comp else np.savez)(tmp, **e)
        with np.load(tmp, allow_pickle=False) as z: assert set(z.files) == set(d) and all(np.array_equal(z[k], d[k]) for k in d if k not in ("h5", "source_h5")) and str(z["h5"]) == name
        os.replace(tmp, dst)
    act(f"side file {os.path.basename(src)} -> {os.path.basename(dst)}, h5 = {name}", go)


def procs():
    for p in filter(str.isdigit, os.listdir("/proc")):
        try: a = open(f"/proc/{p}/cmdline", "rb").read().decode(errors="replace").split("\0")
        except OSError: continue
        if a and int(p) not in (os.getpid(), os.getppid()): yield int(p), a


def busy(name):
    """a process works on this run (its folder or run name stands in a command line)"""
    return next((p for p, a in procs() if os.path.basename(a[0]).startswith("python") and any(name in x for x in a)), None)


def chains():
    """round-10 chains, lanes, sweeps and evaluations that read runs or the new data under their pilot names (also while they only wait)"""
    return [(p, " ".join(a)[:150]) for p, a in procs() if os.path.basename(a[0]) in ("bash", "sh") and len(a) > 1 and re.search(r"(?:round10_harder/gpu/(?:chain\d+|pilot_mid|eval_cell|watch_cells|offland/)|round8_k2hard/.*pilot_mid)", a[1])]


def default_in_use():
    """trainings / evaluations that read the default kick2 data or clip now (open file, or a kick2 preset without its own data path)"""
    out = []
    for p, a in procs():
        s = " ".join(a)
        try:
            if os.path.realpath(f"/proc/{p}/cwd") != ROOT: continue
            if "offline_train_agent.py" in s and "lafan-kick2" in s and "exp:x2" in s and "offline-dataset-path" not in s: out.append((p, s[:150])); continue
            if any(os.path.realpath(f"/proc/{p}/fd/{f}") in (f"{OD}/{H_DEF}", DEF) for f in os.listdir(f"/proc/{p}/fd")): out.append((p, s[:150]))
        except OSError: pass
    return out


def pilots():
    """(can be renamed now, not yet). Pass 1: evaluated cells that no chain reads any more. Pass 2: every cell with its last checkpoint (one that is not evaluated yet is evaluated by the grid queue)"""
    fin, open_ = [], []
    for d in sorted(glob.glob(f"{W}/*-{X}_r8k1flat115r_s1_*-locomotion")):
        r = os.path.basename(d).split("-", 1)[1].rsplit("-", 1)[0]
        try: ok = len([k for k in json.load(open(f"{d}/posthoc_eval.json"))["evals"] if 91000 <= int(k) <= 100000]) == 10
        except (OSError, ValueError, KeyError): ok = False
        ok = (PASS == "2" or ok and not r.endswith(LATER)) and os.path.isfile(f"{d}/model_0100000.pt") and not busy(r); (fin if ok else open_).append(d)
    return fin, open_


def pair(d, tag):                                           # folder of a cell -> (folder, old name, new name, new folder)
    ts, r = os.path.basename(d).rsplit("-", 1)[0].split("-", 1); c = re.fullmatch(rf"{X}_(?:r8k1flat115r_s1_)?({CELL})", r)[1]; n = f"{X}_{tag}{c}"; return [d, r, n, f"{W}/{ts}-{n}-locomotion"]


def runs_pass1():
    """the runs of pass 1, found once and then fixed: a second start must not look for them again (half of them have their new names)"""
    f = f"{TR}/runs_pass1.json"
    if os.path.isfile(f): return json.load(open(f))
    assert md5(ARCH) == M_OLD and md5(NEW) == M_NEW and md5(DEF) == M_OLD, "clips"
    old = sorted(d for d in glob.glob(f"{W}/*-{X}_*-locomotion") if re.fullmatch(rf"\d{{8}}_\d{{6}}-{X}_{CELL}-locomotion", os.path.basename(d)))
    assert len(old) == 31, len(old)
    for d in old: assert f"offline_dataset_path: offline_data/{H_DEF}" in open(f"{d}/holosoma_config.yaml").read() and "2515170 samples" in open(f"{d}/train.log", errors="replace").read(), d
    other = [os.path.dirname(y) for y in sorted(glob.glob(f"{W}/*{X}_*/holosoma_config.yaml")) if re.search(rf"motion_file: (?:{re.escape(DEF)}|src/holosoma/{re.escape(REL)})\s*$", open(y).read(), re.M)]
    assert len(other) == 16, len(other)
    assert not any(busy(os.path.basename(d)) for d in old + other)
    import numpy as np
    for s in ("",) + SIDE + (KNN,): assert os.path.isfile(f"{OD}/{H_DEF}{s}") and not os.path.exists(f"{OD}/{H_OLD}{s}"), s
    for x in SIDE:
        for h, rows in ((H_NEW, 2516114), (H_DEF, 2515170)):
            with np.load(f"{OD}/{h}{x}", allow_pickle=False) as z: assert str(z["h5"]) == h and int(z["n"]) == rows, (h, x)
    tea = sorted(glob.glob(f"{W}/*-{T}_seed1-*")); assert len(tea) == 2, tea
    assert not (u := default_in_use()), ("the default kick2 data or clip is being read", u)
    free = shutil.disk_usage(TR if os.path.isdir(TR) else os.path.dirname(os.path.dirname(TR))).free / 1e9; assert free > 8, f"only {free:.0f} GB free"
    L = {"old": [pair(d, "k070s_") for d in old], "other": other, "teacher": tea}
    if not DRY: write(f, json.dumps(L, indent=1))
    return L


def pass1():
    L = runs_pass1(); fin, open_ = pilots(); print(f"finished pilots {len(fin)}, left to pass 2 {len(open_)}: {[os.path.basename(d)[16:] for d in open_]}")
    # 1. data set and side files: old default -> k070s_s1, new collection -> default name (second name of the same file, no copy)
    for s in ("",) + SIDE + (KNN,): act(f"rename offline_data/{H_DEF}{s} -> {H_OLD}{s}", lambda s=s: mv(f"{OD}/{H_DEF}{s}", f"{OD}/{H_OLD}{s}"))
    for s in SIDE: side(f"{OD}/{H_OLD}{s}", f"{OD}/{H_OLD}{s}", H_OLD)
    def link():
        if not os.path.exists(f"{OD}/{H_DEF}"): os.link(f"{OD}/{H_NEW}", f"{OD}/{H_DEF}")
        assert os.path.samefile(f"{OD}/{H_NEW}", f"{OD}/{H_DEF}")
    act(f"link offline_data/{H_NEW} -> {H_DEF} (hard link)", link)
    for s in SIDE: side(f"{OD}/{H_NEW}{s}", f"{OD}/{H_DEF}{s}", H_DEF)
    # the collection preset writes to the default name; opening it empties the file under both names, even when HDF5 then refuses the lock (tested)
    act(f"read-only: {H_DEF} (= {H_NEW}), {H_OLD}", lambda: [os.chmod(f"{OD}/{h}", 0o444) for h in (H_DEF, H_OLD)])
    j = f"{OD}/{H}_k070sp90_s1_dataset.h5.prefix.json"      # says where the shortened data set comes from
    if os.path.isfile(j):
        def prov(): keep(j, f"{TR}/provenance_before"); write(j, open(j).read().replace(f"offline_data/{H_DEF}\"", f"offline_data/{H_OLD}\""))
        act(f"provenance {os.path.basename(j)}: src -> {H_OLD}", prov)
    tar = "/home/cai/x2_grid1211_upload/x2_grid1211_data_kick2.tar"      # transfer tar of 2026-12-11: the k070s data under the default name (as lb_default_fix.py did for largebox)
    if os.path.isfile(tar): act(f"move {tar} -> {TR}/x2_grid1211_upload/", lambda: mv(tar, f"{TR}/x2_grid1211_upload/{os.path.basename(tar)}"))
    # 2. clip
    def clip():
        if md5(DEF) == M_OLD: keep(DEF, f"{TR}/src_default_clip_before")
        assert md5(f"{TR}/src_default_clip_before/{C}") == M_OLD; shutil.copy2(NEW, DEF + ".tmp"); assert md5(DEF + ".tmp") == M_NEW; os.replace(DEF + ".tmp", DEF)
    act(f"clip k1flat115r -> {DEF} (before: {TR}/src_default_clip_before/)", clip)
    # 3. runs and teacher on the old default, robot package
    for d, r, n, q in L["old"]: fix_run(d, table("old", r, n), q)
    for d in L["other"]: fix_run(d, table("clip"))
    r, n = f"{T}_seed1", f"{T}_k070s_s1_seed1"
    for d in L["teacher"]: fix_run(d, table("old", r, n), d.replace(f"-{r}-", f"-{n}-"))
    fix_run(f"{ROOT}/logs/teacher/kick2", table("old", r, n))
    # 4. pilots nobody reads any more
    for d in fin:
        r = os.path.basename(d).split("-", 1)[1].rsplit("-", 1)[0]
        if busy(r): print("in use again, left to pass 2:", r); continue
        d, r, n, q = pair(d, ""); fix_run(d, table("new", r, n), q)
    assert DRY or md5(DEF) == M_NEW
    act("PASS 1 FINISHED")


def pass2():
    if not DRY: assert "PASS 1 FINISHED" in DONE, "pass 1 has not finished: start  do 1  again first"
    c = chains(); print("chains, lanes, sweeps, evaluations that live:", *(c or ["none"]), sep="\n   ")
    fin, open_ = pilots(); used = [d for d in open_ if busy(os.path.basename(d).split("-", 1)[1].rsplit("-", 1)[0])]; print(f"finished pilots {len(fin)}, in use {len(used)}: {used}; without the last checkpoint and idle, left as they are: {[os.path.basename(d) for d in open_ if d not in used]}")
    if not DRY: assert not c and not used, "something still reads the pilots or the data under its first name"
    for d in fin: d, r, n, q = pair(d, ""); fix_run(d, table("new", r, n), q)
    r, n = f"{T}_k1flat115r_s1_seed1", f"{T}_seed1"; f = f"{TR}/runs_pass2.json"
    ds = json.load(open(f)) if os.path.isfile(f) else sorted(glob.glob(f"{W}/*-{r}-*")); assert len(ds) == 2, ds
    if not DRY: write(f, json.dumps(ds))
    for d in ds: fix_run(d, table("new", r, n), d.replace(f"-{r}-", f"-{n}-"))
    if os.path.isfile(f"{OD}/{H_NEW}{KNN}") or f"rename {H_NEW}{KNN} -> default name" in DONE: act(f"rename {H_NEW}{KNN} -> default name", lambda: mv(f"{OD}/{H_NEW}{KNN}", f"{OD}/{H_DEF}{KNN}"))
    for s in ("",) + SIDE:
        def away(s=s):
            if s == "" and os.path.exists(f"{OD}/{H_NEW}"): assert os.path.samefile(f"{OD}/{H_NEW}", f"{OD}/{H_DEF}")
            mv(f"{OD}/{H_NEW}{s}", f"{TR}/offline_data/{H_NEW}{s}")
        act(f"second name {H_NEW}{s} -> trash folder", away)
    act("PASS 2 FINISHED")


def unpacked():
    """k070s runs that came later: folder ..._kick2_k070s_<cell>_seedN (x2_grid_pcs.sh unpack), yaml and checkpoints still with the default names, which open the new data and clip now"""
    for d in sorted(glob.glob(f"{W}/*-{X}_k070s_*-locomotion")):
        r = os.path.basename(d).split("-", 1)[1].rsplit("-", 1)[0]; m = re.fullmatch(rf"{X}_k070s_({CELL})", r)
        if m and f"name: {X}_{m[1]}\n" in open(f"{d}/holosoma_config.yaml").read():
            assert re.search(r"(?:\(|cache with )2515170 samples", open(f"{d}/train.log", errors="replace").read()), d; fix_run(d, table("old", f"{X}_{m[1]}", r))


if __name__ == "__main__":
    if not DRY:
        os.makedirs(TR, exist_ok=True); lock = open(f"{TR}/.lock", "w"); fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB); shutil.copy2(os.path.abspath(__file__), TR)
    DONE = journal(); {"1": pass1, "2": pass2, "unpacked": unpacked}[PASS](); print(COUNT, "steps")
