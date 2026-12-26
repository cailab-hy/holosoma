#!/usr/bin/env python3
"""The analysis tools still in use learn the new names (confirmed kick2 = tag k070s, 1.15x data = default name). After  kick2_default.py do 1 , before the next training ends.  python3 -B patch_tools.py [--write]
Exact text replacements, each must fit once; a file that is patched already is skipped (can be started again); byte copies in <trash folder>/tools_before/."""
import os, shutil, sys
R = "/home/cai/holosoma/validation/results/x2_reference_rules"; K = f"{R}/kick2_g1like"; DRY = "--write" not in sys.argv; TR = "/home/cai/holosoma_trash/cleanup_20261226_kick2_default/tools_before"
SRC = "src/holosoma/holosoma/data/motions/x2_ultra_29dof/whole_body_tracking/"; AR = "validation/results/x2_reference_rules/kick2/"; F1 = "fight1_subject3_frames_5000_5241_mj.npz"
S = "      # since 2026-12-26 the default is the 1.15x set; k070s_s1 has its tag"
GRID = ('def grid_config(run):\n', 'def grid_config(run):\n    run = run.replace("_lafan_kick2_", "_lafan_kick2_k070s_", 1)      # the confirmed cells carry this tag since 2026-12-26\n')
CLIP = lambda a: (a + SRC + F1, a + AR + F1)  # noqa: E731
E = {
 f"{K}/round8_k2hard/tools/k2tags.py": [
  ('CONF = f"' + SRC + '{CLIP}"', 'CONF = f"' + AR + '{CLIP}"' + S),
  ('sfx = "" if conf else f"_{tag}"\n', 'sfx = f"_{tag}"' + S + '\n    new = tag == "k1flat115r_s1" and not glob.glob(f"{REPO}/logs/WholeBodyTracking/*-{RUN}{sfx}_seed{seed}-locomotion")      # after pass 2 it has the default names\n    dsfx = "" if new else sfx\n'),
  ('"h5": f"{OD}{sfx}_dataset.h5", "rollout": f"{ROLL}/kick2{sfx}.npz"', '"h5": f"{OD}{dsfx}_dataset.h5", "rollout": f"{ROLL}/kick2{\'\' if conf else sfx}.npz"'),
  ('*-{RUN}{sfx}_seed{seed}-locomotion"))\n    done', '*-{RUN}{dsfx}_seed{seed}-locomotion"))\n    done')],
 f"{K}/round8_k2hard/tools/check_cells.py": [GRID],
 f"{K}/round8_k2hard/pilot_flat_s2/seedn/check_cells_seed.py": [GRID],
 # the cells on the first 90 % of the k070s collection (k070sp90_s1; PRe-CQL alpha 2 is still missing): own copy of the tools, gave the 1.15x clip without a word
 f"{K}/round10_harder/cut/tools/k2tags.py": [
  ('CONF = f"' + SRC + '{CLIP}"', 'CONF = f"' + AR + '{CLIP}"' + S),
  ('sfx = "" if conf else f"_{tag}"\n', 'sfx = f"_{tag}"' + S + '\n'),
  ('"rollout": f"{ROLL}/kick2{sfx}.npz"', '"rollout": f"{ROLL}/kick2{\'\' if conf else sfx}.npz"'),
  ("*-{RUN}{'' if cut else sfx}_seed{seed}", "*-{RUN}{'_k070s_s1' if cut else sfx}_seed{seed}")],
 f"{K}/round10_harder/cut/tools/check_cells.py": [GRID],
 f"{K}/round10_harder/fig/table_sets.py": [
  ('"conf": ("x2_ultra_29dof_wbt_lafan_kick2_", "conf")', '"conf": ("x2_ultra_29dof_wbt_lafan_kick2_k070s_", "conf")'),
  ('"k1flat115r_s1": ("x2_ultra_29dof_wbt_lafan_kick2_r8k1flat115r_s1_", "k1flat115r_s1")', '"k1flat115r_s1": ("x2_ultra_29dof_wbt_lafan_kick2_r8k1flat115r_s1_|x2_ultra_29dof_wbt_lafan_kick2_", "k1flat115r_s1")'),
  ('        for d in sorted(glob.glob(f"{W}/*-{pre}{algo}{al}_seed{sd}-locomotion/posthoc_eval.json")):', '        for d in sorted(x for q in pre.split("|") for x in glob.glob(f"{W}/*-{q}{algo}{al}_seed{sd}-locomotion/posthoc_eval.json")):')],
 f"{K}/round10_harder/fig/hazard/hazard_bins.py": [
  ('"conf": (f"{OD}_dataset.h5", 402)', '"conf": (f"{OD}_k070s_s1_dataset.h5", 402)'),
  ('"k1flat115r": (f"{OD}_k1flat115r_s1_dataset.h5", 409)', '"k1flat115r": (f"{OD}_dataset.h5", 409)'),
  ('(("conf", ""),', '(("conf", "k070s_"),'),
  ('("k1flat115r", "r8k1flat115r_s1_")', '("k1flat115r", "r8k1flat115r_s1_|")'),
  ('    for d in sorted(glob.glob(f"{W}/*-x2_ultra_29dof_wbt_lafan_kick2_{tag}{algo}{al}_seed{seed}-locomotion")):', '    for d in sorted(x for g in tag.split("|") for x in glob.glob(f"{W}/*-x2_ultra_29dof_wbt_lafan_kick2_{g}{algo}{al}_seed{seed}-locomotion")):')],
 f"{K}/round10_harder/fig/pass_share/plot_pass_share.py": [('("confirmed (k070s_s1)", "", ', '("confirmed (k070s_s1)", "k070s_", ')],
 # clip checks that must run before a teacher: k070s is their yardstick
 f"{K}/round10_harder/check_full/rule4_root.py": [CLIP('K = "/home/cai/holosoma/')],
 f"{K}/round10_harder/check_full/x2own.py": [CLIP('CONF = REPO / "')],
 f"{K}/round9_recut/understand/pipeline/check_candidate.sh": [CLIP('K070S=')],
 f"{K}/round10_harder/judge/pilot_k1e_mechanism/lib.py": [('"k070s_s1": f"{OD}/{K2}_dataset.h5"', '"k070s_s1": f"{OD}/{K2}_k070s_s1_dataset.h5"')],      # wall_check.py
 f"{K}/round10_harder/policy_landing/data/data_landing.py": [('sfx = "" if tag in ("G1", "k070s_s1", "old_gains") else', 'sfx = "" if tag in ("G1", "old_gains") or tag == "k1flat115r_s1" and not os.path.exists(f"{OD}/{pre}_{NAME}_{tag}_dataset.h5") else'), ('.lstrip("_") or "k070s_s1" for p in', '.lstrip("_") or "k1flat115r_s1" for p in')],
 # rollouts of the robot policies (k070s: teacher package, PRe-CQL alpha 5 seeds 1-3): the newest run with the default name would be a 1.15x policy
 f"{K}/round9_recut/after_delay/policy_limit/roll.sh": [("*-x2_ultra_29dof_wbt_lafan_kick2_${a}_seed$2-locomotion", "*-x2_ultra_29dof_wbt_lafan_kick2_k070s_${a}_seed$2-locomotion")],
 f"{K}/round9_recut/after_delay/policy_limit/roll2.sh": [("*-x2_ultra_29dof_wbt_lafan_kick2_$1-locomotion", "*-x2_ultra_29dof_wbt_lafan_kick2_k070s_$1-locomotion")],
 f"{K}/round9_recut/after_delay/policy_limit/roll3.sh": [("*-x2_ultra_29dof_wbt_lafan_kick2_aw_cql_seed${1:1:1}-locomotion", "*-x2_ultra_29dof_wbt_lafan_kick2_k070s_aw_cql_seed${1:1:1}-locomotion")],
 f"{K}/round9_recut/next/policy_check/roll.sh": [("*-x2_ultra_29dof_wbt_lafan_kick2_aw_cql_seed$1-locomotion", "*-x2_ultra_29dof_wbt_lafan_kick2_k070s_aw_cql_seed$1-locomotion")],
 f"{K}/round8_k2hard/policy_landing/roll.sh": [("*-x2_ultra_29dof_wbt_lafan_kick2_${m}_alpha${a}_seed1-locomotion", "*-x2_ultra_29dof_wbt_lafan_kick2_k070s_${m}_alpha${a}_seed1-locomotion")],
 f"{K}/round10_harder/gpu/offland/looks_other_sets.sh": [("off_conf5 /home/cai/holosoma/" + SRC + "$F", "off_conf5 /home/cai/holosoma/" + AR + "$F")],
 # rollouts/kick2.npz is the k070s teacher (many tools read it under this name): the default teacher of today gets its own file
 f"{R}/landing_check/run_rollouts.sh": [('for name in ${ORDER:-kick2 largebox dance1}; do\n  run="$(ls -d $W/*-"${NAME[$name]}_seed${SEED:-1}"-locomotion 2>/dev/null | tail -1)"\n',
   'for name in ${ORDER:-kick2 largebox dance1}; do\n  run="$(ls -d $W/*-"${NAME[$name]}_seed${SEED:-1}"-locomotion 2>/dev/null | tail -1)"\n  [[ "$name" == kick2 ]] && name=kick2_k1flat115r_s1      # since 2026-12-26 the default teacher; rollouts/kick2.npz stays the k070s teacher\n')],
 # 115 rollouts on k070s have the default clip path stored (landing_check/rollouts 14, logs/kick2_r10_looks 17, logs/kick2_policy_limit 84): 602 motion steps = k070s, 609 = the 1.15x clip
 f"{R}/landing_check/analyze_landing.py": [
  ('def reference(motion_file):\n', 'def clip_of(d):\n    """clip of a rollout; the default kick2 path held k070s (602 motion steps) until 2026-12-26, the 1.15x clip (609) since"""\n    m = str(d["motion_file"])\n    old = m.endswith("' + SRC.split("data/", 1)[1] + F1 + '") and int(d["motion_steps"]) == 602\n    return os.path.join(REPO, "' + AR + F1 + '") if old else m\n\n\ndef reference(motion_file):\n'),
  ('    ref = reference(str(d["motion_file"]))\n', '    ref = reference(clip_of(d))\n')],
 f"{K}/round10_harder/gpu/ckpt/table.py": [('AL.reference(str(d["motion_file"]))', 'AL.reference(AL.clip_of(d))')],
 f"{K}/round10_harder/gpu/offland/tilt_dir.py": [('AL.reference(str(d["motion_file"]))', 'AL.reference(AL.clip_of(d))')],
 f"{K}/round10_harder/gpu/avg/pool.py": [('T.AL.reference(str(d["motion_file"]))', 'T.AL.reference(T.AL.clip_of(d))')],
 f"{K}/round8_k2hard/ckpt/table.py": [('AL.reference(str(d["motion_file"]))', 'AL.reference(AL.clip_of(d))')],
}
for f, rs in E.items():
    s = o = open(f).read(); short = f.split("x2_reference_rules/")[1]
    if all(b in s for _, b in rs) and not any(a in s.replace(b, "") for a, b in rs): print("patched already", short); continue
    for a, b in rs:
        assert s.count(a) == 1, (f, s.count(a), a[:100]); s = s.replace(a, b)
    if f.endswith(".py"): compile(s, f, "exec")
    print(("would patch " if DRY else "patched ") + short, len(rs))
    if not DRY:
        q = f"{TR}/{short}"; os.makedirs(os.path.dirname(q), exist_ok=True)
        if not os.path.exists(q): shutil.copy2(f, q)
        with open(f + ".tmp", "w") as g: g.write(s)
        shutil.copymode(f, f + ".tmp"); os.replace(f + ".tmp", f)
