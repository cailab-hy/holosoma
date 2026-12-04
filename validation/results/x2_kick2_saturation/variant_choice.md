# X2 kick2: which variant to adopt (2026-11-21)

Workflow wf_af602689-cdf: data-robustness lens (independent recomputation, bootstrap and seed noise, convergence),
reference-similarity lens (task space, size-normalised, vs G1), and a skeptical recommendation.
The kick-2-only reference it recommends is k2only/fight1_subject3_frames_5000_5241_mj.npz
(build_refB_reference.py --slide-scale 1.0; differs from the current X2 clip only in frames 204-246).

## Recommendation

CROSS-CHECK
Analyst 1's numbers match compare_all_20261121.md exactly, and the two reports agree wherever they cover the same facts. I recomputed the learning times from the cached columns and compared the saved run configs. The apex figures differ only in where height is measured: ankle lift 0.82->0.62 m, ankle 0.88->0.68 m, lowest sole 0.864->0.633 m. All three are about 0.76x. Flags:
1. Errors in the md file:
- The "survival product" is not full-clip survival. Direct survival is lower: refB 4.5% vs 9.6%, G1 25.7% vs 33.4%.
- The two survivor columns use different start windows.
- The column labelled "kick1 214-245" is actually computed over steps 180-245.
2. All five X2 variant runs (seed1, pilot A, refB, waist100, waist50) used seed 1. Their configs differ only in motion file or waist kp, and their first resets match. Seed2 is the only other seed, so the waist runs are same-seed variants, not independent seeds. Within seed 1 the kick-2 split is clean: bin 10 reaches 20% at 3500/4500 it with the lowered apex, against 7750/8750/9750 with the current clip (seed2 9500, G1 6000).
3. Analyst 1 says refB's lead is about the size of the seed gap. That understates the kick-2 result. The seed gap arises because the current clip learns kick 2 inside the late window (bin-10 slices: seed1 5/47/64, seed2 0/0/20). refB had already levelled off before that window (83/71/80). Only kick 1 is still sensitive to the seed: every X2 run learns it at 7250-8750 it (refB 17/55/65). So the product and survivor counts are seed-sensitive too.
4. Analyst 2 says X2 current is "far ahead" on motion similarity. That holds for kick 2 (feet 3.9 vs 7.9% L; apex 1.03x vs 0.76x of G1) but not for the clip mean (3.2 vs 4.9% L).
5. refB's slide edit failed its test. kick1_analysis.md predicted bin 7 would rise from 48% to about 60% if the slide caused the failures. refB reached 45%, and the slide hazard did not change (40.6% vs 36-47%; G1 11%).

DECISION
Recommendation: refB's kick-2 edit. Use the refB dataset now.
- No variant is both the best and the closest to G1.
- X2 current is G1's motion, but four runs on that clip give late bin 10 of 46/25/8/5% and 31/20/0/1 full-clip survivors. The benchmark would depend on whether FastSAC happened to learn kick 2 in its last ~2000 iterations.
- refB has the most G1-like profile: mean |diff| 4.7 vs 6.6-9.7, bins 10/11 at 78/77 vs G1's 84/77.
- It also has the best direct survival (4.5% late, 10.4% in the last 1000 it; 65 survivors vs G1's 284), and its edits add no new artefacts.

Runner-up: X2 current seed1, which is the exact motion. The Nov 19 offline runs (7 methods) were trained on that dataset, so report them as an appendix row for the unedited reference. Pilot A is dominated: a similar kick-2 edit plus a kick-1 penalty beyond seed noise (bin 7 21%).

KICK-1 GAP (late bin 7 40-52% vs G1 84%)
Stop editing kick 1. Three attempts failed: slide at 0.4x was neutral, knee/ankle-roll clipping made it worse, waist kp was neutral. The earlier analysis points to actuator authority: X2's weight-normalised ankle torques are 42-61% lower, and X2 reproduces 18% of the slide against G1's 56%. Report the gap as an embodiment difference under the same 10k-iteration budget.

G1 REFERENCE
Do not apply the edits to G1.
- G1 does not need them: its peak joint-speed share is 0.77 and it learns kick 2 by 6000 it.
- Every G1 result already rests on that dataset.
- Disclose X2 kick2 as a robot-specific feasibility edit: peak joint-speed share drops from 0.90 to 0.68, and the X2 knee limit is 11.94 vs 20 rad/s.
- Compare methods within each robot and avoid absolute cross-robot success claims.
- Concede that the edited kick 2 is probably no harder than G1's (learned at 4500 vs 6000 it).
- Drop the slide edit rather than copy it to G1. It gained nothing and is refB's main motion cost: frames 110-175 are 10.3% L from G1 vs 3.2%, and the next step is 17 cm shorter.

CONFIRMATION (one collection, about 1.3 h)
Collect refB's kick-2 stage alone (--slide-scale 1.0) at seed 2. That pairs it with the worst baseline run (seed2: bin 10 8%, 0 survivors). I built this clip and checked it: it differs from X2 current only in frames 204-246 and matches refB from frame 170 on. Set the pass criteria before the run: bin 10 >=20% by 6000 it, late bins 10/11 >=65, bin 7 >=40, >=30 survivors.
- All pass: adopt it as the X2 reference, with one disclosed edit. The kick-2 effect then holds on two seeds.
- Kick 2 passes but kick 1 is clearly worse: keep refB.
- Kick 2 fails: refB's advantage came from seed 1. Run refB at seed 2 before committing.

Only if a reviewer insists on matched tasks: run one G1 collection with the same kick-2 edit.

Files are in /tmp/claude-1000/-home-cai-holosoma/95df8b97-d701-4862-8934-2973e845f38b/scratchpad/variant_choice/recommend/:
- check1.py, check2.py, check3.py
- k2only_mj.npz

## Lens reports

### Reference similarity to G1: task-space kinematics of the X2 kick2 reference clips (current, pilot A, refB, and the uncapped retarget), normalised for robot size, with MuJoCo forward kinematics of the retargeting models. The LAFAN source keypoints are a third anchor.

The two robots are the same size where it matters. Hip-to-sole leg length is 0.689 m on G1 and 0.675 m on X2 (0.98x). CoM height is 0.692 vs 0.682 m and hip-joint height 0.654 vs 0.641 m. The LAFAN scale (1.27/1.7) does not depend on the robot and makes the source human's leg 0.689 m. Only two measures make X2 look smaller: pelvis-origin height (0.757 vs 0.641 m, because G1's pelvis origin sits 0.103 m above its hips) and hip-to-ankle length (0.656 vs 0.606 m, because X2's ankle sits 7.3 cm above its sole against 3.5 cm on G1). Normalising by these produces the earlier claim that kick 2 is ~30% larger on X2. With any consistent normaliser the X2-current kick 2 is 0.97-1.03x of G1's height. X2 current does the same motion as G1:
- Timing matches within 1 frame (kick 1: lift-off/apex/touch-down 93/114/135 on G1 vs 94/115/135; kick 2: 205/222/246 on both).
- Apex heights are 0.96-1.03x of G1's (kick-2 lowest sole 1.28 vs 1.24 L).
- The post-kick-1 stance slide is the same (0.293 vs 0.295 m at 2.5 vs 2.4 m/s), and torso roll matches within 1 deg RMS.
- Size-normalised feet trajectories (measured from the hip centre) are 3.2% L apart on average (2.2 cm at G1 scale).
- The only edit, the right-knee speed cap, moves the feet by more than 1 cm in just 10 frames and leaves both apexes unchanged.

Pilot A and refB both lower kick 2 to 0.73-0.78x of G1's relative height under every normaliser:
- The lowest sole is at 0.94 vs 1.24 L, about 22 cm lower.
- Hip-to-ankle elevation is -4.8 vs +11.1 deg, so the foot is at hip height instead of 0.26 L above it. The source human reaches an ankle lift of 1.18 L.
- Peak foot speed is 0.79x.
- The full high-kick torso lean is kept (44 deg toward the stance side).

So this edit makes the X2 task easier than G1's. It is not a size correction. RefB also cuts the post-kick-1 slide to 0.40x (0.119 vs 0.295 m, 1.2 vs 2.4 m/s) and the next right step by 17 cm. This slide is an artefact both robots share: the human foot travels 0.30 m with 2.6 cm toe clearance, and both retargets drag it at 0.6 cm clearance or less. RefB removes it on X2 only. Pilot A instead adds an X2-only kick-1 knee cap (chamber 0.93x G1), clips ankle rolls off a stop that G1 also touches, and pushes the toe 2.5 cm into the floor at kick-2 lift-off. Absolute leg joint speeds are the same on both robots (mean per-joint peak 6.0 vs 5.9 rad/s). The X2 limits are 2-3x lower, though, so X2 uses about twice the share of its limits (mean leg peak 0.47 vs 0.23; right knee 0.90 after the cap vs 0.77). Pilot A and refB drop to 0.40-0.42 only because their kick 2 is lower. Similarity ranking: X2 current (the reference shared by seeds 1/2 and waist kp100/50) is far ahead of pilot A (feet 4.1% L), which is slightly ahead of refB (4.9% L; 10.3% L in frames 110-175). This matches the headline data. RefB's G1-like bins 10/11 (78/77 vs 84/77) are exactly where its reference was made easier than G1's. Bin 7 and the slide window, where its shared-artefact edit acts, did not move (45% vs 47/40%; hazard 40.6% vs 41.9/47.4%). So refB matches G1's pass rates with a task that is not G1's.

Ranking:

- 1= X2 current, seed 1 and seed 2 (same reference). It is G1's motion within the robots' built-in kinematic differences: kick apexes 0.96-1.03x of G1's size-normalised height, timing within 1 frame, the same slide (0.293 vs 0.295 m), feet 3.2% L (2.2 cm) from G1. Its only edit, the right-knee speed cap at 0.9, moves the feet by more than 1 cm in 10 frames (max 3.8 cm) and leaves both apexes unchanged.
- 1= X2 waist kp100 / kp50. The reference is byte-identical to X2 current (md5 e4ce7adaf0fd42710cd6bcab28cd1ea1), so its similarity to G1 is identical. The change is a per-robot gain, not the task, so the comparison with G1 stays like-for-like.
- 3. Pilot A. Kick 2 is lowered to 0.755x of G1's relative height (lowest sole 0.94 vs 1.24 L; hip-to-ankle elevation -4.8 vs +11.1 deg), which is easier than G1. It adds an X2-only kick-1 knee cap (chamber 0.93x G1), clips ankle rolls off a stop that G1 also touches, and creates a new 2.5 cm toe penetration at kick-2 lift-off. The slide is kept. Feet 4.1% L from G1 (9.4% L in the kick-2 window).
- 4. refB. It has the same kick-2 lowering (0.757x), plus the shared flattened-skip slide cut to 0.40x (0.119 vs 0.295 m) and the next right step 17 cm shorter (0.75 vs 0.91 m). Feet 4.9% L from G1 (10.3% L in frames 110-175, max 28.6% L), the furthest from G1. Its two edits are a clean recipe with no new artefacts, so it is the only variant that could be mirrored on G1 for a matched-edit comparison.

Key numbers:

- Leg length, hip-pitch joint to sole (straight leg): G1 0.689 m, X2 0.675 m (0.98x); scaled LAFAN human 0.689 m
- CoM / hip-joint / pelvis-origin height, default pose, sole on floor: G1 0.692 / 0.654 / 0.757 m; X2 0.682 / 0.641 / 0.641 m. G1's pelvis origin is 0.103 m above its hips; X2's is on them.
- Hip-to-ankle length (ankle height above sole): G1 0.656 m (0.035), X2 0.606 m (0.073)
- Kick-2 lowest-sole apex height / L (absolute): G1 1.239 (0.854 m); X2cur 1.280 (0.864 m, 1.03x); pilotA 0.935 (0.632 m, 0.755x); refB 0.938 (0.633 m, 0.757x)
- Kick-2 ankle lift above stance level / L: human 1.180; G1 1.199; X2cur 1.167 (0.97x); pilotA 0.877 (0.73x); refB 0.875 (0.73x)
- Kick-2 X2/G1 height ratio across normalisers (L, hip-to-ankle, CoM h, hip h, toe): X2cur 0.97-1.03; pilotA and refB 0.73-0.78. The ratio is 1.19-1.23 only when normalised by pelvis-origin height or init_state z (0.8 vs 0.66), which is a convention artefact.
- Kick-2 hip-to-ankle elevation; sole height above hip centre: human +8.4 deg; G1 +11.1 deg / +0.26 L; X2cur +13.5 deg / +0.32 L; pilotA and refB -4.8 deg / 0.00 L. Lateral reach is kept: 1.02 / 1.05 / 1.04 L.
- Kick-2 peak kicking-ankle speed (L/s): G1 8.19; X2cur 7.92; pilotA 6.51; refB 6.51
- Kick-1 ankle lift / L (chamber): human 0.781; G1 0.744; X2cur and refB 0.715 (0.96x); pilotA 0.695 (0.93x, left knee capped at 2.30 rad; G1 knee peaks at 2.69)
- Timing, lift-off / apex / touch-down (clip frames, 3 cm clearance): kick1: G1 93/114/135, all X2 94/115/135. kick2: G1 205/222/246, X2cur 205/222/246, pilotA 207/223/247, refB 207/223/246. Within 1-2 frames at 1-5 cm thresholds.
- Post-kick-1 stance slide, frames 114-128: distance / peak speed / torso-to-stance-ankle change: human toe 0.302 m at 2.75 m/s with 2.6 cm clearance; G1 0.295 m / 2.44 m/s / 0.202 m; X2cur and pilotA 0.293 m / 2.53 m/s / 0.205 m; refB 0.119 m (0.40x) / 1.20 m/s / 0.040 m
- Next right step (frames 146-172): G1 0.914 m; X2cur 0.916 m; refB 0.748 m
- Kick-1 single-support CoM offset from stance sole (mean, / CoM height): G1 0.162; X2cur 0.147; pilotA 0.147; refB 0.095
- Size-normalised feet distance to G1 (hip-centre origin, heading frame), % L: clip mean / kick-2 window / slide+step 110-175 / max: X2cur 3.2 / 3.9 / 3.2 / 11.8; pilotA 4.1 / 9.4 / 3.3 / 28.9; refB 4.9 / 7.9 / 10.3 / 28.6 (1% L = 0.69 cm at G1 scale)
- Hands / torso_link / CoM distance to G1, % L, clip mean: 8.5 / 3.6 / 2.4 for every X2 variant (no arm or root edits)
- Torso orientation: Angle between the G1 and X2 torso up-vectors: 4.4 deg mean (max 6.8) for every X2 variant. Roll toward stance: kick1 15.0 vs 15.1 deg, kick2 43.8 vs 44.4 deg. Waist pitch sits on its upper stop for the whole clip on both robots (G1 29.8 deg, X2 18.0 deg).
- Joint speed as share of own limit: peak over legs+waist; mean of per-leg-joint peaks: G1 0.77 (R knee 15.3 of 20 rad/s); 0.23 | X2orig 1.27 (R knee 15.1 of 11.94); 0.51 | X2cur 0.90; 0.47 | pilotA 0.68; 0.40 | refB 0.68; 0.42. Absolute mean leg peak: G1 6.0 vs X2cur 5.9 rad/s.
- Frames at a joint stop (within 0.02 rad; legs+waist): G1: ankle rolls 141+63, waist pitch 400. X2cur: left knee 19, ankle rolls 193+72, left ankle pitch 54, waist pitch 402. pilotA: knee 0, ankle rolls 0. refB: as X2cur.
- Edit footprint versus X2cur, feet distance % L (mean / max, frames moved >1 cm): knee speed cap (orig to cur) 0.06 / 5.6 (frames 211-221); pilotA 1.5 / 36.9 (99-256); refB 2.3 / 36.7 (118-244)

Caveats: - Kinematics only: no dynamics, contacts or torques.
- Sole and toe points come from the training collision geometry (sole 0.035 m below the ankle-roll link on G1, 0.0732 m on X2). The X2 stance feet still penetrate 1.7-2.3 cm in all X2 variants; this is the known marker-offset artefact.
- I used the hip-pitch midpoint as the body origin, not the pelvis origin. With the pelvis origin, the feet distance is about 15.6% L for every X2 variant. That figure only reflects G1's pelvis origin sitting 0.103 m higher; the motion is not different.
- Using G1's heading for both clips changes the feet distances by 0.3-0.4% L. The ranking is unchanged.
- Hands are scaled by leg length, although the X2 forearm is longer. The hand gap (8.5% L) is identical for all X2 variants, so it does not affect the ranking.
- The pilot A vs refB order is close. Both share the dominant change (kick 2 at about 0.755x). Pilot A is closer on the clip-mean and slide-window feet distance; refB is closer on the kick-1 chamber and the kick-2 window (7.9 vs 9.4% L).
- "Flattened skip": the 0.30 m foot travel is real human motion. The artefact is the lost toe clearance. RefB shortens the travel rather than restoring a 2-3 cm hop, so it departs from both the source and G1.
- Waist pitch is pinned at its stop for the whole clip on both robots. No variant touches it.
- Pilot A's builder says a 0.8 velocity cap is applied afterwards, but step1_mj.npz equals the final clip: no joint exceeded 0.8.
- This lens judges sameness of task, not data quality. The dataset numbers quoted are single FastSAC runs, except X2 current, whose two seeds differ a lot (bin 10: 46 vs 8%). Variant differences under about 20 points may therefore be noise.
- What a fair cross-robot comparison looks like to a reviewer:
  - The like-for-like pair is G1 vs X2 current, reporting both seeds. Same source clip, same retarget scale and timing, same absolute termination thresholds, and those thresholds are equally strict because leg lengths match within 2%. The X2-only knee speed cap is acceptable as a disclosed feasibility fix.
  - Edits that change difficulty (kick-2 lowering, slide attenuation) must be applied identically to G1, i.e. re-collect G1 on a refB-edited G1 clip. Otherwise the result must be reported as a separate, easier task.
  - Pairing unedited G1 with pilot A or refB would compare different tasks.

### Data robustness: recompute the metrics, run-to-run noise vs bootstrap CIs, and convergence of the late window

My own code (k2lib.py; it does not import compare_kick2_datasets.py) reproduces every number in compare_all_20261121.md exactly. That covers all 140 late bin pass rates to the rounded percent, the late success shares, the survivor counts, mean |diff| and the products. Binning (T=601, 30-step bins, bin 19 = 570-600), counting failures before or after the step, and the 2-6 late episodes flagged both bad and motion-end change mean |diff| by at most 0.1 pp. The md has three definition problems. (a) Bin 0 always reads 100% because no episode can start before step 0; this is negligible (2-6 late failures). (b) The survivor columns use different start windows (all: s0==0, late: s0<=100), so "late" can exceed "all" (G1 268 vs 156). With s0<=100 for both, the counts are G1 284/268, refB 65/65, seed1 31/31, waist100 20/20, pilotA 16/16, waist50 1/1 and seed2 0/0. (c) The "survival product" is not the late full-clip survival. Each bin's entry set includes freshly reset episodes, so the product overstates the measured survival of late episodes that started before the clip: 1.3x for G1 (33.4 vs 25.7%) and 2-10x for X2 (refB 9.6 vs 4.5%, seed1 4.0 vs 1.9, pilotA 3.8 vs 1.0, waist100 2.85 vs 1.2, waist50 0.58 vs 0.06, seed2 0.63 vs 0/1803). refB comes first on mean |diff| to G1, product and direct survival in every combination of 6 estimators and 3 windows (late, last 1000 iterations, whole run). pilotA's second place in the md does not hold: it drops below seed1 under stricter entry rules, in the final slice and over the whole run. Episode-bootstrap 95% CIs are narrow (refB late bin 7 44.9 [42.6, 47.3], bin 10 77.6 [74.8, 80.3], product 9.63 [8.83, 10.48]%). But the seed1-seed2 gap is 4-20x the within-run SE (bin 10 37.6 pp, z=19.5; product 6.3x; mean |diff| 2.3 pp), so these CIs say nothing about whether a result would repeat on a new run. Taking the two seeds plus waist100/50 as kick-1 replicates, two kinds of difference fall outside the replicate 95% prediction interval: pilotA's kick-1 deficit (bin 6/7 73/21 vs 85-92/40-52) and the bin-11 gain of both reduced-apex builds (76-77 vs 50-57). refB's kick 1 (87/45/75) is inside the replicate range. refB's lead over the better seed (bin 10 +32 pp, product 2.4x, mean |diff| -2.7 pp) is about the size of the seed gap itself (38 pp, 6.3x, 2.3 pp). The late window is not equally converged. Every X2 run learns kick 1 only inside it: bin 7 over iterations 7-8k/8-9k/9-10k is seed1 18/55/71, refB 17/55/65 and pilotA 0/12/47, against G1 80/86/86. The four current-reference runs also learn kick 2 only inside it (first reaching 20% in bin 10 at 7750-9750 iterations), while pilotA and refB had kick 2 from 3500/4500 iterations (G1: 6000), so the late averages favour them partly because they learned faster. In the last 1000 iterations refB still leads seed1 (bin 10 80 vs 64, product 17.7 vs 11.6%, mean |diff| 3.7 vs 5.2, direct survival 10.4 vs 5.5%), but by less than seed1 leads seed2 (44 pp, 6.6x, 4.5 pp, 5.5 vs 0%). Bottom line: refB's dataset is the best and most G1-like X2 dataset in every check, and within the fixed 10k-iteration budget its early kick-2 learning is a real data advantage (65 full-clip survivors vs 0-31 for the current-reference runs, 16 for pilotA, 284 for G1). With one run per variant, though, only two effects exceed seed noise: the earlier kick-2 learning (seen in both pilotA and refB) and pilotA's kick-1 penalty. It is not shown that the refB reference would beat the current reference on a re-run.

Ranking:

- 1. X2 refB: closest to G1 and best in every metric, window and estimator (late mean |diff| 4.7, product 9.6%, direct full-clip survival 4.5%; last 1000 it 3.7 / 17.7% / 10.4%; 65 full-clip survivors). Kick 2 is learned early (20% at 4500 it); its kick 1 cannot be told apart from the current reference. Its lead over the best current seed is about the size of the seed-to-seed gap.
- 2. X2 current seed1: the best of the four current-reference runs (late 7.4 / 4.0% / 1.9%; last 1000 it 5.2 / 11.6% / 5.5%; 31 survivors). This is a lucky seed: its kick 2 started being learned at 7750 it, versus 9500 for seed2 on the same reference.
- 3. X2 pilot A: kick 2 is as good as refB (late bin 10 80%), but kick 1 is worse beyond seed noise (late bin 7 21% vs 40-52%; reaches 20% only at 8750 it vs 7250-7750 for the other five X2 runs). Its summary metrics sit inside the current-reference spread: better than the current-reference average, not better than its best run (direct survival 1.0%, last-1000-it product 9.6% < seed1's 11.6%, whole-run mean |diff| 9.7 vs 9.1).
- 4. X2 waist kp100: behaves like a replicate of the current reference (kick 1 the same; kick 2 reaches 20% at 8750 it). Late 7.7 / 2.85% / 1.2%; 20 survivors.
- 5. X2 waist kp50: kick 2 is barely learned (reaches 20% at 9750 it; late bin 10 5%). Late 8.9 / 0.58% / 0.06%; 1 survivor. Essentially tied with seed2.
- 6. X2 current seed2: kick 2 is learned only in the last ~500 it (late bin 10 8%). Late 9.7 / 0.63% / 0% (0 of 1803); no full-clip survivors. With seed1, it shows that a single run of the current reference can land anywhere from 2nd to last.

Key numbers:

- Late pass % bins 6/7/8/9/10/11 (own recompute, identical to md): G1 96/84/91/94/84/77; seed1 88/47/76/80/46/50; seed2 85/40/74/78/8/56; pilotA 73/21/74/86/80/76; refB 87/45/75/85/78/77; waist100 90/52/77/81/25/57; waist50 92/50/81/78/5/50
- Late bin 7 pass % [95% episode bootstrap, 4000 reps] {time-block bootstrap, 30 x 100 it}: G1 83.7 [81.8,85.7] {82.1,85.5}; seed1 47.2 [45.0,49.4] {39.2,55.1}; seed2 40.3 [38.1,42.5] {32.4,47.4}; pilotA 21.2 [19.1,23.3] {13.8,28.7}; refB 44.9 [42.6,47.3] {37.2,52.2}; waist100 51.8 [49.5,54.0] {46.3,56.9}; waist50 49.7 [47.6,51.9] {41.8,57.3}
- Late bin 10 pass % [95% episode CI] {time-block CI}: G1 83.6 [81.6,85.6] {80.9,86.5}; seed1 45.7 [42.4,48.9] {38.0,52.2}; seed2 8.1 [6.4,10.0] {3.1,14.0}; pilotA 80.3 [77.2,83.3] {76.9,84.2}; refB 77.6 [74.8,80.3] {74.4,80.7}; waist100 24.8 [22.1,27.5] {15.6,33.9}; waist50 5.3 [4.0,6.6] {1.2,9.9}
- Late survival product % [95% episode CI] {time-block CI}: G1 33.36 [31.48,35.28] {30.7,36.2}; seed1 3.98 [3.49,4.50] {2.6,5.6}; seed2 0.63 [0.50,0.78] {0.3,1.1}; pilotA 3.76 [3.30,4.21] {2.4,5.2}; refB 9.63 [8.83,10.48] {7.6,11.8}; waist100 2.85 [2.46,3.25] {1.7,4.2}; waist50 0.58 [0.44,0.75] {0.2,1.0}
- Late mean |diff| to G1 over 20 bins, pp [95% CI]: seed1 7.4 [7.1,8.0]; seed2 9.7 [9.4,10.3]; pilotA 6.6 [6.3,7.1]; refB 4.7 [4.5,5.2]; waist100 7.7 [7.3,8.2]; waist50 8.9 [8.5,9.5]
- Direct full-clip survival of late episodes that started at s0<=100 (survivors/starts) vs md survival product: G1 25.7% (268/1042) vs 33.4; seed1 1.9% (31/1632) vs 4.0; seed2 0.0% (0/1803) vs 0.63; pilotA 1.0% (16/1619) vs 3.8; refB 4.5% [3.5,5.6] (65/1440) vs 9.6; waist100 1.2% (20/1676) vs 2.85; waist50 0.06% (1/1756) vs 0.58
- Full-clip survivors with s0<=100 for both columns (whole run / late), md all(s0==0)/late(s0<=100) in brackets: G1 284/268 (156/268); seed1 31/31 (12/31); seed2 0/0 (0/0); pilotA 16/16 (8/16); refB 65/65 (33/65); waist100 20/20 (12/20); waist50 1/1 (0/1)
- Seed1 minus seed2, late, vs within-run bootstrap SE: bin 6 +3.6 (SE 1.0); bin 7 +7.0 (SE 1.6, block SE 5.6); bin 8 +2.3; bin 9 +2.6; bin 10 +37.6 (SE 1.9, z 19.5); bin 11 -5.9 (SE 4.3); product x6.26 (log SE 0.13, z 14); mean |diff| -2.3 pp (SE 0.29, z -7.9). waist100 minus waist50: bin 7 +2.0, bin 10 +19.5, product x4.9
- Current-reference quartet (seed1/seed2/waist100/waist50), late, with t-based 95% prediction interval for a new run: bin 6 88/85/90/92 (PI 78-99); bin 7 47/40/52/50 (PI 29-65); bin 8 76/74/77/81 (PI 67-87); bin 9 80/78/81/78 (PI 74-85); bin 10 46/8/25/5 (range 41 pp, PI useless); bin 11 50/56/57/50 (PI 40-66); product 3.98/0.63/2.85/0.58% (PI 0.04-50%); mean |diff| 7.4/9.7/7.7/8.9 (PI 4.6-12.3)
- Variants vs the replicate spread (late): pilotA bin 6 73 and bin 7 21: z -5.2, outside PI (beyond noise). refB bins 6/7/8 87/45/75: inside. pilotA/refB bin 11 76/77: z +6.2/+6.5, outside PI. Bin 9 86/85: z +4.1/+3.5 (pilotA outside PI, refB at its edge). Bin 10 80/78: 34/32 pp above the best replicate, but the seed gap is 38 pp. refB product 2.4x the best replicate (seed gap 6.3x). refB mean |diff| 2.7 pp below the best replicate (z -3.4, just inside the PI).
- Late window in 3 slices (7-8k / 8-9k / 9-10k it), bin 7 pass %: G1 80/86/86; seed1 18/55/71; seed2 11/48/60; pilotA 0/12/47; refB 17/55/65; waist100 37/57/63; waist50 24/62/65
- Late window in 3 slices, bin 10 pass %: G1 77/84/90; seed1 5/47/64; seed2 0/0/20; pilotA 88/85/74; refB 83/71/80; waist100 0/11/55; waist50 0/0/13
- Late window in 3 slices, product % | mean |diff| to G1-late (pp): G1 25.5/34.2/41.5 | 1.4/0.8/1.1; seed1 0.13/3.4/11.6 | 12.4/7.6/4.2; seed2 0.00/0.00/1.75 | 11.3/8.9/8.7; pilotA 0.00/2.0/9.6 | 8.3/7.2/4.9; refB 2.7/10.5/17.7 | 7.1/4.6/2.9; waist100 0.00/1.3/8.3 | 10.6/8.4/5.3; waist50 0.00/0.00/1.35 | 10.8/7.5/8.3
- Iteration at which the pass rate first reaches 20% (50%) in a 250-it window: bin 7: G1 4250 (4750); seed1 7500 (8250); seed2 7750 (8500); pilotA 8750 (9750); refB 7500 (8250); waist100 7250 (7500); waist50 7500 (8250). bin 10: G1 6000 (6500); seed1 7750 (8750); seed2 9500 (never); pilotA 3500 (4500); refB 4500 (5000); waist100 8750 (9250); waist50 9750 (never)
- Final slice 9000-10000 it: bin 7 / bin 10 / product % / mean |diff| to G1 same slice / direct survival s0<=100: G1 86/90/41.5/0/35.8% (118/330); seed1 71/64/11.6/5.2/5.5% (27/495); seed2 60/20/1.75/9.7/0% (0/568); pilotA 47/74/9.6/5.8/3.6% (16/443); refB 65/80/17.7/3.7/10.4% [7.7,13.4] (42/403); waist100 63/55/8.3/6.3/3.8% (19/497); waist50 65/13/1.35/9.2/0.2% (1/552)
- Whole run (all ~2.5M rows the offline learners train on): bin 7/bin 10 pass %, product %, mean |diff| to G1 whole run, full-clip survivors: G1 66/40, 1.41, 0, 284; seed1 37/20, 0.05, 9.1, 31; seed2 34/4, 0.01, 10.8, 0; pilotA 19/49, 0.05, 9.7, 16; refB 35/48, 0.16, 7.6, 65; waist100 39/12, 0.04, 9.1, 20; waist50 39/3, 0.01, 10.0, 1
- Estimator sensitivity (late mean |diff| ranking): original / post-step / entry margin 30 / per-step Kaplan-Meier: refB < pilotA < seed1 < waist100 < waist50 < seed2. Margin 60 and s0<=100 cohort: refB < seed1 < pilotA < waist100 < waist50 < seed2. refB mean |diff| 4.7-6.6 across estimators vs next best 6.5-9.6. refB is first on product under all six.
- Late success-episode share % and what drives it: G1 56.6, seed1 36.3, seed2 33.4, pilotA 38.5, refB 41.2, waist100 34.6, waist50 33.2 (= md). About a third of late episodes start after step 360 and succeed 92-97% in every run; ~0.3% are 1-row episodes starting at step 599-600. Success rate of s0<=100 starts: G1 25.7, refB 4.5, seed1 1.9, waist100 1.2, pilotA 1.0, waist50 0.1, seed2 0.0

Caveats: (1) There is one FastSAC run per variant, and only one G1 run, so the noise in the G1 yardstick itself is unknown. seed1/seed2 is the only true replicate pair. Using waist kp100/50 as replicates is an assumption: they match the seeds in kick 1 and scatter like them in kick 2. With 2-4 replicates the t-based prediction intervals are crude, and "outside the replicate range" alone is weak evidence (a new run would fall outside the range of 4 with 40% probability). (2) The episode bootstrap assumes independent episodes. A time-block bootstrap (30 blocks of 100 it) gives about 3.5x wider bin-7 intervals, because the policy keeps changing inside the late window. Neither captures run-to-run variance, which is 4-20x larger. (3) Iterations 7000-10000 are still a learning phase for every X2 run (kick 1) and for the current-reference runs (kick 2). G1 is also still improving (product 25.5 -> 41.5% across the slices). The last-1000-iteration comparison removes most of the learning-speed advantage, but it has only ~400-570 full-clip starts per run and several runs are still rising, so the long-run differences are unknown; a longer collection or a second seed is needed. (4) Per-bin pass rates depend on where episodes start (random reference-state starts) and on the entry rule. After a lethal bin, the next bin is dominated by fresh resets: seed2 bin 11 is 56% under the md rule but 22% for episodes that started before the clip. So single-bin comparisons downstream of kick 2 are fragile, and the md survival product is optimistic by 1.3x (G1) to about 10x (waist50); the direct s0<=100 survival is the cleaner number. (5) This is a data lens only. pilotA and refB look more G1-like in the data partly because they track an easier kick 2: right-ankle apex 0.68 m vs 0.87-0.88 m in the G1 and current X2 clip files (0.82 -> 0.62 m per the builders). So the motion itself is less like G1's; motion fidelity and offline-RL results were not evaluated. (6) Every episode in the data is complete and there are no timeouts. The recorder drops up to 256 episodes still running when collection stops, and seed1's run ends at 9999 instead of 10000; neither changes the late cut (7000). (7) Cached columns (~1.4 GB) are in data_robustness/cache/ so the analysis can be re-run quickly.
