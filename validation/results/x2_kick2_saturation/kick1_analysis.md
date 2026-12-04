# X2 kick2, first kick (bins 6-8): why X2 fails (2026-11-20)

Workflow wf_1d5fa4f4-038: four lenses (termination anatomy, reference kinematics, whole-body dynamics, policy behaviour),
each re-computed by an independent skeptic. Scratch outputs: /tmp/claude-1000/.../scratchpad/kick1_analysis/.

Checked again by hand: (1) the stance (right) ankle of both clips moves 0.29-0.30 m horizontally in frames 114-128 at
up to 2.3 m/s while the torso moves 0.10 m (torso-to-ankle vector change 0.205 m); (2) convert_data_format_mj.py
_so3_derivative returns q_next*conj(q_prev) (world-frame omega) and writes it into qvel[3:6], which MuJoCo reads as
the body-frame angular velocity of the free joint: the stored pelvis angular velocity is off by 1.8/2.1 rad/s on
average and up to 4.1/6.0 rad/s (G1/X2) in frames 80-150. The FastSAC reward has no velocity-tracking term, so the
bug reaches the offline data through the reset (RSI) root angular velocity, not through the rewards.

Note on pass rates: the earlier per-bin pass rates (G1 54/60/78 %, X2 33/19/43 % in bins 6/7/8) are per-step survival
products over the whole collection run, early training included. Late episodes (last 30 % of the run): G1 96/84/92 %,
X2 87/49/79 %.

## Synthesis

Pass rates: the quoted 54/60/78 vs 33/19/43 are not late-episode rates. They are whole-collection per-step survival products (recomputed 52/61/78 vs 26/20/43), dominated by early training and by resets inside the kick. Late episodes give G1 96/84/92% vs X2 86-89/46-50/76-79%. The converged gap is bin 7, at about 3x the hazard.

1) MECHANISM
The X2 policy makes no early, discrete mistake. X2 fails while upright, mostly on the 0.25 m ankle check (1227 late kick-1 ends: stance ankle 47%, kicking ankle 29%, root 24%). Failures cluster in two windows:
a) Stance-foot "skip-back", steps 214-229 (frames 114-129). This window holds 56-58% of X2's late excess hazard: 4.5%/step vs 0.8% at steps 220-224.
- Both clips slide the stance (right) foot 0.30 m backward on its toe, at about 2.2 m/s with the load down to 0.30-0.36 g. In the LAFAN source this is a skip; the retargeter flattened it.
- The torso moves only about 0.1 m, so the torso-to-ankle vector the check uses changes by 0.20 m.
- Kick-1 survivors reproduce 0.56 of the slide on G1 (13-15 cm, ~1000 episodes) and 0.18 on X2 (4-6 cm, ~780).
- X2 trips when its torso follows the reference back but the foot stays. The stance ankle fires in 59% of window ends (n=747), with an error of about +0.15 m forward and +0.15 m left.
b) Apex, steps 205-217: X2 leans too little over the stance leg. At X2 stance trips the pelvis roll error is -22.7° (n=183), against -11.4° in successes; G1 is -19.5° vs -13.9°. Window hazard is 19.0% vs 8.1%.

X2 also has less margin for the same motion:
- Centroidal inertia/(m h²) is 30-40% higher.
- Weight-normalised ankle pitch/roll torque is 0.13/0.086, against 0.22/0.22 on G1.
- Inverse dynamics asks the X2 stance ankle for 2.4x/2.9x its limits (G1 1.6x/1.2x).
- A static estimate says X2 can drag a toe-loaded foot only below about 0.5 g (G1 about 0.9 g).
- At matched step-214 stance error under 60 mm, X2 fails 21.8% vs 2.3% in steps 215-229 (n=463/475). From clean states it fails 22.6%, against 0 of 160 on G1.
- X2 also learns the kick later. Survival through kick 1 is 23% vs 77% at 70-85% of training, and 60% vs 83% in the last 15%.

The skeptics upheld every analyst verdict except policy_behaviour, which they downgraded to inconclusive: the robot odds ratio stays at 5-10 after adjusting for policy-state features. The 58% slide share holds only for late data; over all episodes, 61% of the excess is in the chamber. Yaw and foot friction are ruled out.

2) MEASUREMENT ARTEFACT?
The check itself is not an artefact:
- My reconstruction matches the logged errors to 6.5e-6 m.
- Horizontal anchor error cancels and yaw contributes nothing. Waist pitch/roll cannot move a foot target.
- X2 is, if anything, slightly favoured: lever 0.93x of G1's, trip tilt 20.5° vs 19.4°, success margins 14.8° vs 14.3°.

The artefacts lie elsewhere:
(a) The reference contains the flattened skip, with the CoP outside the sole in 14 of 15 slide frames. It also has X2-only defects:
- the stance foot tilts heel-down by up to 7-8° and sinks 2.3 cm, because the foot markers sit 1.5-2.3 cm above the URDF sole;
- the stance ankle pitch sits on its -0.803 stop in frames 102-110.
(b) The headline metric is distorted by a converter bug. convert_data_format_mj.py writes world-frame ω into MuJoCo's body-frame qvel[3:6], up to 6 rad/s wrong, and resets use that value.
- X2 episodes reset inside bin 7 pass 2%, against 37% for earlier starts.
- 52-55% of late X2 resets at steps 216-235 end badly within 10 steps (G1 3%).

Aligning the full torso orientation in the check would hide real lean: it clears 98% of X2 apex trips.

3) FIXES (ranked)
1. Scale the stance-foot slide, in both clips.
- Edit: in frames 114-148, scale the right ankle's horizontal displacement from frame 114 by s=0.4-0.5 (0.30 → 0.12-0.15 m), keeping height and orientation. Re-solve only the right leg by IK (hip pitch/roll/yaw, knee, ankle pitch/roll). Leave the root and other joints untouched, update body states by FK difference, then apply the velocity cap.
- Leftover offset: remove it during the next right swing (lift-off ~149, touch-down ~175). That step runs nearly opposite the slide, so it becomes about 0.15-0.2 m shorter.
- Effect on geometry: the torso-ankle change drops from 0.20 to at most 0.07 m. The CoM stays within about 2.5 cm of the ankle (original +15 cm). Pinning the foot completely would put the CoM 10-12 cm behind the ankle, which is infeasible.
- Expected: late bin 7 from about 48% to about 60%, if the slide is causal. That is untested: X2 survivors and failures both barely slide.
- Test: X2 (+G1) pilot. Compare late bins 6-8, hazard in steps 215-229 by stance error at step 214, foot travel 216→228, and full-clip survivors (baseline X2 39, G1 286).
2. Fix the converter.
- Use conj(q_prev)·q_next (or Rᵀω) for qvel[3:6], regenerate body velocities for all clips, and make that the new baseline. No sim-to-real risk.
- Expected: +0-4 pts on late bin 7. It mainly lifts the all-episode metric, and may speed up learning.
- Test: bad ends within 10 steps of resets at steps 196-235 (now 28-55% vs 0-3%).
3. Train X2 longer.
- Evidence: survival through kick 1 rose from 23% to 60% over the last 30% of training. No sim-to-real risk.
- Expected: a gain is likely; its size is unknown.
- Test: one 2x-length baseline, read on the last 15%.
4. Clean up the X2 stance foot.
- Move the foot markers to z=-0.0732 in models/x2/x2_29dof.xml and re-retarget. Or flatten the right foot in frames 96-113 (and the kick-2 stance, 217-236), keeping ankle pitch at least 0.05 rad inside its stop.
- Expected: 0-5 pts.
- Test: in successes, stance-ankle q_rob-q_ref falls from +0.30-0.39 toward G1's +0.25 rad.
5. Reduce the apex lean demand.
- Halve the right hip-roll adduction in frames 100-125 (reference -0.46/-0.48 rad; both robots fall about 0.35 rad short), re-solving the root so the foot stays put.
- Low-pass the X2 waist roll/yaw and left hip roll in frames 95-112; the reference waist roll needs 152% of its 24 Nm limit.
- Evidence is weak: waist roll saturates 50% of the time even in calm phases, and the waist-kp pilots changed nothing.
- Test: apex hazard (now 19.0%).

Diagnostics only, never deploy:
- X2 ankle limits raised to about 60 Nm (G1-normalised), to separate actuator authority from learning.
- Ankle threshold 0.35 m in steps 216-236.

Pilot A: its bin-7 drop (apex kicking-ankle hazard 4.6% → 34%, with a policy that already differed before kick 1) may be seed noise. Re-run its kick-2 edits without the kick-1 knee cap. Run 2 baseline seeds before trusting gains under about 20 pts.

4) OPEN QUESTIONS
- Why X2 does not slide: ankle torque, velocity caps or a learned freeze? No contact forces are logged.
- What drives the 22% failures from clean states, and the +0.15 m lateral residual? The reference explains only about 0.03 m of it.
- How much of the gap is slower learning?
- Do the real X2 torque and velocity limits match the URDF?
- Is a physics-aware retarget needed? In both clips the CoP leaves the sole in 14-17 of 21 chamber frames.

Sources:
- Analyst and skeptic outputs: /tmp/claude-1000/-home-cai-holosoma/95df8b97-d701-4862-8934-2973e845f38b/scratchpad/kick1_analysis/ (the verify_*/ outputs, including verify_whole_body_dynamics/pin_check_out.txt and verify_reference_kinematics/v_split.txt).
- Converter bug: src/holosoma_retargeting/holosoma_retargeting/data_conversion/convert_data_format_mj.py, lines 278-292 and 544.

## Lens verdicts

### Termination anatomy of kick-1 failures (BadTracking body-position check: frame, anchor, decomposition, lever arm, trip angle) — ruled_out

'ruled_out' refers to the hypothesis that kick-1 failures are a measurement artefact of the anchor-relative check. The failures are real. The check (MotionCommand.step + BadTracking.body_pos_error) is err_k = |robot_body_k - target_k|, with target_k = [robot torso_link x,y ; ref torso z] + Yaw(q_robot_torso * q_ref_torso^-1) * (ref_body_k - ref_torso). The anchor is the ROBOT's torso position. The reference offset is rotated only by the ZYX yaw difference between robot and reference torso, and z is effectively absolute (e_z = ankle height error). So horizontal anchor error cancels exactly and torso yaw adds exactly 0. Because torso_link sits on the waist pitch/roll axes (fixed 0.155 m / 0.044 m above the pelvis on X2/G1), the torso's own pitch/roll cannot move a foot target. Only whole-body (pelvis) lean, leg posture and foot placement can.
I rebuilt every terminal state from the stored pre-reset final observation. It matches the logged metric to <1e-5 m on 40k rows, and 100% of terminal states exceed a threshold. The stance-ankle trips look the same on both robots: about 0.26 m, roughly half leg posture and half pelvis roll/pitch, with tilt only about 10 deg. The X2 lever arm is 7% shorter and its tilt margins are equal, so the check is, if anything, slightly easier on X2.
X2 simply reaches these states 2-4x more often, in two windows. (1) At the apex (steps 205-217) the error is lateral: the pelvis is rolled 19-23 deg less over the stance leg than the reference; stance-ankle hazard 11.0% vs 5.8%. (2) The biggest X2 excess is a reference stance-foot back-hop at frames 118-127. The right foot jumps 0.30-0.33 m back and to the right with 3-4 cm clearance in about 0.18 s. X2 moves its stance foot 0.12 m in successes and about 0.03 m in failures, against 0.19 m on G1. X2 trips whenever its torso follows the reference torso without the foot: stance-ankle hazard 21.8% vs 3.1%.

Fix ideas: 1) Reference edit, testable with one FastSAC run per robot: remove the kick-1 stance-foot back-hop. Hold the right foot at its frame-115 world pose until the left foot lands (about frame 143). Re-solve the right leg and pelvis so the torso-to-right-ankle vector stays as the planted foot implies (move the upper body, not the foot). Let the existing right-foot step at frames ~150-158 absorb the 0.30-0.33 m relocation. Expected result: the X2 stance-ankle hazard in steps 218-231 (21.8%; 293 trips of 1344 alive) drops toward the G1 value (3.1%) and the bin-7 late pass rate (47%) rises. The apex lateral trips (11.0%) should not change.
2) Keep the BadTracking geometry. It is not the cause, and X2 is if anything slightly favoured (lever x0.93, equal ~14.5 deg margins). A pelvis anchor or full-orientation alignment would mainly hide real whole-body lean (full alignment passes 91% of X2 and 72% of G1 stance-ankle terminal states). A size-scaled 0.25 m threshold would make X2 stricter, not looser.
3) For the apex lateral mode, track pelvis roll versus the reference during steps 200-217 as a diagnostic: failures sit at -19 to -23 deg, successes at -11 to -13 deg. This is a candidate for a pelvis-orientation reward or observation term, or for a stance hip-roll/ankle-roll authority check (other lenses).
4) Do not stack pilot-A kick-leg edits on top of fix 1. Pilot A raised the apex kicking-ankle hazard from 4.6% to 34.2% and left the back-hop unchanged.
5) Run the scripts here on any new run: the per-window hazard table (hazard_windows.py) and the pelvis-frame and world Shapley attribution (decomp2.py) are exact, so each change can be attributed to its window and failure mode.

### POLICY BEHAVIOUR during kick 1 (late rows, steps 150-285 = bins 5-9; failures ending in bin 7 vs kick-1 survivors at the same motion step; G1, X2, and pilot A) — contributing

The X2 policy makes no early, discrete mistake. Before kick-foot lift-off (step ≤190, clip frame 90), failing and surviving episodes look almost the same. The only weak predictor there is 3-4 cm more world drift of the torso and stance foot (AUC ~0.60), which the actor cannot observe; a cross-validated all-feature model reaches AUC 0.58-0.63. Divergence starts at lift-off (steps 193-201, clip frames 93-101) in the STANCE leg. Failing X2 episodes keep the right knee 0.04-0.06 rad straighter (AUC 0.42→0.35), and the policy itself commands this at steps 191-195. The stance knee and ankle body errors separate at the same time (AUC 0.59→0.66). From step ~203 the kicking leg under-chambers: 0.08 rad less hip and 0.06 rad less knee flexion than in survivors, also commanded, not lag. The break comes in the last ~10 steps (median terminal step 223, ~8 steps after the apex, during retraction). The torso rolls toward the stance side (lean error +5°→0°) and pitches back (−1.3°→−3.2°) instead of shifting toward the landing foot, and the stance-ankle error crosses 0.25 m, mostly forward and left (57% of failures; kicking ankle 21%, root 19%). G1 fails differently: a lateral fall toward the kicking side from lift-off (pelvis lateral velocity AUC 0.64-0.73, stance-ankle error −0.19 m sideways, 41% root terminations). Some X2-vs-G1 policy differences show even in successful episodes: X2 tracks hip flexion much more fully (91% vs 71% of the reference) and commands the knee fold 2 steps late (G1 in phase). Through the retraction X2 keeps the stance knee 0.29-0.40 rad straighter than the reference (G1 0.06-0.07), and its torso yaw error is 5-10° larger. Pushes do not explain the gap: without a push, the 10-step hazard in kick 1 is 16.1% on X2 vs 5.3% on G1. In pilot A the policy held the kick knee lower where the reference knee was capped, the foot was 3-4 cm lower and the torso leaned back more, and kick-ankle terminations rose from 21% to 59%. Verdict 'contributing': this lens shows where and how the X2 failure develops, but the X2-specific traits also appear in successful episodes, so they cannot be shown to cause the ~3x hazard on their own.

Fix ideas: 1) Separate the pilot-A knee-cap effect from run-to-run noise. Run pilot A's kick-2 edits WITHOUT the kick-1 left-knee cap (keep 2.41 rad for clip frames 97-124), plus one or two repeat seeds of the X2 baseline. Compare: late bin-7 pass rate; share of kick-ankle terminations (21% vs 59%); kick-knee target at step 213 (2.08 vs 1.90 rad). The policy commands a roughly constant 0.25-0.4 rad below the reference knee, so lowering the reference knee lowers the commanded knee by a similar amount (step 213: −0.18 rad target for a −0.11 rad cap) while the reference foot drops at most 3 cm.
2) Give the actor its drift. Add motion_ref_pos_b (anchor position error) and/or anchor height error to the actor observation in a FastSAC X2 pilot. The earliest predictor of a kick-1 failure is 3-4 cm of pre-kick world drift the actor cannot see. Test: does the pre-kick torso-error gap (0.170 vs 0.132 m at step 193) shrink, and does the bin-7 pass rate rise above 49% (late rows)?
3) Reference-side test of the stance-leg/retraction mismatch. Neither policy reproduces the reference stance-hip adduction (−0.46 rad) or the stance-knee sink, and X2 does not re-flex the stance knee in retraction (0.29-0.40 rad short at steps 222-225). Make a reference variant whose stance hip roll and knee follow what the robots actually do (attenuate the frames 100-125 stance hip roll and knee excursions by ~50%, keeping the stance foot fixed via FK), then check whether X2 F7 stance-ankle terminations (57%) and the late roll toward the stance side drop.
4) Reward check: a larger anchor (torso) orientation-tracking weight during single support, or an anchor roll/pitch rate penalty. Target the last-10-step roll toward the stance side and pitch back (lean error +5°→0°, −1.3°→−3.2°). Success criterion: tilt mismatch at the last row in F7 closer to 8.5° and fewer stance-ankle terminations.

### REFERENCE KINEMATICS of kick 1 (clip frames 80-150 = steps 180-250): G1 vs X2 retargets (and X2 pilot A), plus a check against the late FastSAC data — contributing

In task space the X2 kick-1 reference is the same motion as the G1 one. Both are retargeted with the same LAFAN scale (1.27/1.7). Torso and CoM offsets over the stance foot match within 1-3 cm, lift-off, apex and touchdown match within 2 frames, and absolute joint speeds are the same, so X2 is not asked for a bigger or faster kick. Both clips contain two physically inconsistent stance-foot events. The first is a 23-29 deg yaw pivot of the flat right foot during the chamber. The second is a 29 cm backward-right toe-slide of the right foot at up to 2.5 m/s in frames 114-128: in the LAFAN source this is a skip (toe lifts 3 cm, hips rise 16 cm), and the retargeter pressed it flat onto the floor. On both robots the CoP also lies outside the foot in 14-17 of 21 chamber frames and 14 of 15 slide frames. This shared slide is where X2 loses most: 58% of X2's excess kick-1 hazard over G1 falls in steps 214-228 (survival 60% vs 89%). X2 failures there carry 0.12 m of stance-ankle error along the slide direction (0.06 m in X2 successes, 0.05 m in G1 failures). In successful episodes the G1 policy hops or slides the stance foot a median 15 cm, while X2 manages 6 cm. X2-only reference artefacts exist but are small in task space and are absorbed in successful episodes. The stance foot sinks up to 2.3 cm and tilts up to 7 deg heel-down (the X2 toe and contact markers sit 1.5-2.3 cm above the URDF sole). Joints sit on stops: waist pitch at 0.314 for all 71 frames, left knee at 2.407 for 17 frames, stance ankle at -0.803 for 13 frames. The waist roll and left hip roll move 2.5-3x faster than on G1, and the waist roll needs up to 36 Nm against its 24 Nm limit. Inverse dynamics of the same motion asks the X2 stance ankle for 2.4x its pitch limit and 2.9x its roll limit (G1: 1.6x and 1.2x), so the shared infeasible parts cost X2 more. A converter bug in both clips gives wrong stored body angular velocities: up to 4-6 rad/s off, and they are used when an episode resets mid-clip. X2 episodes that start mid-kick fail quickly (28-52% vs 0-3% on G1), but excluding those starts still leaves the gap (40% vs 80% survive kick 1). Verdict: the reference supplies the trigger, a stance-foot slide shared by both robots, plus small X2-only artefacts, but it is not an X2-specific defect; what differs is the X2's ability to execute the slide.

Fix ideas: 1) Remove the shared stance-foot toe-slide from kick 1, in both clips so the comparison stays fair. Pin the right foot at its frame-114 pose through frames 114-128 by re-solving the right-leg IK while the pelvis follows the reference minus the foot travel. Or turn the slide into an explicit hop with 3-4 cm of foot clearance, matching the pelvis rise. Test with an X2 FastSAC pilot, measured on late episodes started before step 180. Today: slide-window survival 60% (G1 89%), survival through kick 1 40% (G1 80%), bin-7 late pass 47%. If the slide is the trigger, slide survival should approach the 80-83% of the neighbouring windows.
2) Fix the X2 foot markers in the retargeting model. left/right_foot_front (z=-0.05) and foot_contact_1-5 (z=-0.0582) should sit on the URDF sole plane (z=-0.0732). Otherwise, post-process the clip: clamp the lowest sole point to z >= 0 and flatten the stance foot with a stance-leg IK that keeps the pelvis fixed. This removes up to 2.3 cm of penetration and the heel-down tilt of up to 7 deg in frames 96-113, plus about 20 other penetration runs, including the kick-2 stance in frames 217-236. Check: the X2 stance ankle q_rob - q_ref in successes should fall from +0.35-0.39 to about the G1 level (+0.25 rad).
3) Fix convert_data_format_mj.py. _so3_derivative returns the world-frame omega (q_next * conj(q_prev)), but it is written into qvel[3:6], which MuJoCo reads as body-frame. Use R^T omega there, or conj(q_prev) * q_next, and regenerate body_lin_vel_w and body_ang_vel_w for all clips. These values are used for the reset root angular velocity and for the PPO velocity rewards. Check: X2 quick failures after mid-kick resets (28-52% now) and the stored-vs-finite-difference angular velocity error (up to 6 rad/s now).
4) Lower priority: low-pass or re-retarget the X2 waist roll/yaw and left hip roll in frames 95-112, for example with a higher IK cost on X2 waist-roll velocity, so the waist-roll inverse-dynamics demand stays under 24 Nm (now up to 36 Nm in 9 frames).
5) Do not spend pilots on the kick-1 knee or ankle-roll clips. The robot's knee never gets near the 2.407 stop.

Skeptic (Skeptic check of "termination_anatomy": is the kick-1 stance-ankle BadTracking f): refuted=False, adjusted verdict ruled_out.

No errors found in frames, indices or units:
- Quaternion order: the npz is wxyz, converted to xyzw in sim.
- 6D rotation layout: [R00, R01, R10, R11, R20, R21].
- Body order and per-robot dof order: confirmed by the URDF fit at 1e-5 m.
- Clip offset 100 and next obs = step ts+1: confirmed.
- Leg assignment: in the data, the robot's left ankle is 0.41 m above the right at steps 210-216.

Every analyst number I re-ran replicates. Issues:
(a) The success group is biased. The analyst's "successes" are late, natural episodes that finished the whole motion, so they also had to survive kick 2. That leaves only 39-49 X2 episodes in steps 200-240. With kick-1 survivors (555 X2 / 855 G1 episodes) the conclusions hold, but X2 success-side values shift: torso tilt 8.0 vs 6.8 deg, stance-ankle error 0.087 vs 0.081 m.
(b) "Stance trips look the same on both robots, tilt only ~10 deg" is true only in aggregate:
   - At the apex, X2 trips are almost pure whole-body orientation error: only 2% would still trip under full torso alignment (G1 29%); torso tilt 14.0 vs 10.5 deg; pelvis roll -22.7 deg.
   - So for the apex window, "real loss of whole-body orientation (lateral lean)" is the better description for X2. That is real, not an artefact.
(c) The X2 back-hop trips are only partly fore-aft. The error is (fwd +0.17, lateral +0.15) m. The reference hop explains only about 0.03 m of the lateral part. The X2 torso drifts about 0.08 m sideways relative to the planted foot (+0.05 to the left in survivors, -0.06 to the right in trips; reference +0.02). Removing the back-hop may leave a lateral residual.
(d) The quoted pass rates 54/60/78 vs 33/19/43 look like all-episode rates, not late ones. Bin 7 is X2's worst bin under every definition.
(e) Convention note for other lenses: the dof_pos observation is relative to a default that carries a per-env random bias of up to ±0.025 rad (setup_dof_pos_bias). Joint-limit checks using dof_pos + the nominal default are therefore off by up to 0.025 rad. The PD torque kp*(a - q_rel) is not affected, and neither is this lens.
(f) Untested: whether the reference itself is dynamically feasible for X2 (a 0.3 m one-leg hop in 0.2 s). That is a question about the reference, not about the check.

No confound found that makes the check stricter on X2:
- X2's lever is 0.93x G1's and its trip angle is slightly larger.
- The sim and reference models match exactly.
- The survivor baseline error is about 0.08 m on both robots.

Skeptic (Skeptic check of policy_behaviour (kick 1). Data: late episodes (start global st): refuted=True, adjusted verdict inconclusive.

1) Bug, minor: the analyst's feat.py builds the yaw correction from yaw(R_rob) - yaw(R_ref). The code (yaw_quat of q_rob*q_ref^-1) uses yaw(R_rob R_ref^T). The two differ by a median of 0.5-0.7 deg (99th percentile 3.3-3.8 deg). This explains their ~1 mm median / 9 mm p99 body-error mismatch and the 6-7% of terminal states that read below threshold. Attribution shares and AUCs do not change.

2) Overstatement: the stance knee is "commanded" straighter in failures only at steps 191-195. The persistent measured difference at steps 197-207 occurs with equal targets, so it is not commanded. Pilot A, which has the worst bin 7, shows no stance-knee signal at all.

3) Verdict problem: nothing they ran links a policy behaviour to the X2-vs-G1 gap.
- The signals they identify (pre-kick drift, stance knee, stance-ankle error, under-chamber) raise risk on both robots. Adjusting for them leaves the X2 odds ratio at 5-10x, and X2 fails 2-3x more in every quartile.
- The traits found only on X2 (stance knee does not re-flex in retraction, larger yaw error, deeper hip flexion) appear equally in survivors. They do not predict failure within X2: stance knee AUC 0.44-0.48, and deeper hip flexion goes with survival.
- X2 episodes reset straight into kick 1, with no pre-kick policy history, fail 62% within 15 steps vs 6% on G1. The X2 fragility therefore lives in the kick-1 state itself (robot dynamics, the reference, or the policy's basin of recovery), not in a mistake that builds up.
- Pilot A changes the kick-1 reference by at most 0.107 rad at the knee (frames 97-124) and 0.026 rad at the ankle rolls, yet bin 7 drops from 50% to 21%. So the outcome is very sensitive to the training run. Policy behaviour matters on X2, but whether any policy could reach G1-like rates is untested.

4) Task facts:
- The task's pass rates are whole-collection figures (the analyst's caveat 1 is explained this way).
- The G1 reference left knee in kick 1 peaks at 2.691 rad (frame 104), not 2.47. X2 peaks at 2.407 rad, which is the URDF stop.

5) Not rechecked independently: push detection and push hazard, the lean/tilt decomposition, cross-validated AUCs before step 190.

### Whole-body dynamics of kick 1 (MuJoCo, contacts off, free base, URDF inertials = IsaacSim model): centroidal angular momentum, yaw moment and friction on the stance foot, CoM/ZMP vs the right sole, leg-to-body mass/inertia, checked against the datasets — contributing

After normalising for weight and foot size, the kick-1 swing does not ask more of the X2 stance foot than of the G1 one. In the reference single-support frames 92-136, peak yaw-friction use |Mz|/(Fz·r_tors) is 1.26 on G1 and 1.22 on X2. Frames 96-100 are where the reference itself pivots the stance foot about 40°. Combined friction need has a median of 0.28 vs 0.29. The left leg supplies the same yaw moment, 46 vs 44 mm·mg. The reference ZMP and CoM sit closer to the X2 sole (ZMP inside 40% vs 14% of frames) because the X2 sole is 90 mm wide against 52 mm. Both references exceed the CoP reach in about 85% of frames: G1 sideways, X2 fore-aft. In the data, yaw is not how either robot fails: torso-yaw error and yaw-momentum deviation are not higher before X2 failures, and both robots follow about 23° of the reference's 41-43° stance-foot pivot. The real X2 differences are mass distribution and actuator authority. X2 centroidal inertia/(m h²) is 30-40% higher (trunk 33% vs 24% of mass, foot 4.2% vs 2.0%), so the same motion carries 25-45% more angular momentum per kg. Meanwhile its weight-normalised ankle pitch, ankle roll, knee and hip-roll torques are 42%, 61%, 31% and 31% lower. The X2 bin-7 hazard peaks at 4.8% per step at steps 220-224 (G1 0.7%). That is a post-apex 'skip-back' in the reference: the stance foot slides about 0.29 m backward on its toe at up to 2 m/s while the body is unweighted to 0.3-0.45 g. G1 successful episodes reproduce 56% of that slide; X2 successes reproduce 18%, and pilot A 3%. At equal stance-ankle error before the slide, X2 fails 3-9x more often in steps 215-229. So the claim that the swing demands more of the stance support on X2 is ruled out. What does contribute, specific to X2, is this post-apex whole-body transition that X2 does not reproduce. Within X2 it is not shown to be causal.

Fix ideas: 1) Reference edit for the post-apex 'skip-back', clip frames about 114-148 (steps 214-248). Pin the right (stance) foot in world position and yaw from frame about 114 until it lifts for the step at about 150. Re-solve the right-leg IK against the unchanged pelvis/torso path, then blend back over 5-10 frames. A milder variant scales the stance-ankle backward slide to about 0.4 of the original, which is what G1 survivors actually do. Apply the same edit to the G1 clip so the benchmark stays comparable. Test with an X2 FastSAC kick2 collection pilot (about 1.5 h). Compare: late bin-7 pass rate (baseline 19%); hazard at steps 215-229 by stance-ankle error at step 214 (baseline 21.5-73%); stance-foot displacement over 216->228. Expected if the slide is the bin-7 locus: X2 hazard in 215-229 falls toward the G1 level (2-7% at matched error).
2) Diagnostic only, not for deployment: relax the ankle 0.25 m check to 0.35 m in steps 216-236 for X2. This shows how many bin-7 failures are slide-window posture overshoots that would recover.
3) Do not spend pilots on yaw or foot friction: yaw-friction use and swing-leg yaw moment are identical across robots, and yaw deviations do not predict X2 failures.
4) If the slide must stay, a second-order option is a temporary 0.7 g target for the reference vertical-load dip at frames 116-122, which is what lets a robot release a toe-loaded foot. On X2 this only helps with the 36 Nm ankle pitch if the load stays below about 0.5 g. So it is better tested together with fix 1 than alone.

Skeptic (Skeptic check of REFERENCE KINEMATICS for kick 1 (clip frames 80-150 = steps 180): refuted=False, adjusted verdict contributing.

No errors in frames, indices, units or conventions. The core numbers reproduce: the slide, the late-window survival, the 58% share, foot travel, the bug magnitude and the quick-failure rates. The problems are framing and missing controls.

(a) The claim that 58% of X2's excess falls in the slide holds only for late episodes. Over all episodes started before 180, 61% of the excess is in the chamber. X2 survives almost none of kick 1 until 70% of training (0-7% per window), while G1 already passes 75-88%. A large part of the gap is therefore slower learning, with the slide as the last hurdle of the converged policy. The late set still mixes an improving X2 policy: through-kick survival is 23% at 0.70-0.85 and 60% at 0.85-1.0.

(b) The lens left the task's 54/60/78 and 33/19/43 unexplained. They are per-step survival products over all episodes, and I reproduce them as 52/61/78 and 26/20/43. That metric is dominated by RSI resets inside the bin: X2 episodes reset inside bin 7 pass 2%, against 37% for episodes started earlier. So the converter angular-velocity bug, which is real and confirmed, weighs much more on the headline bin-7 number than the lens implies ("35.9% to 40.0%", late clean starts only). Its causal share is still confounded with phase dynamics, although the partial correlation with the stored-omega error persists.

(c) The slide sets where X2 fails and in which direction, but it does not separate X2 failures from successes. Stance-foot travel up to the failure is the same (3.7 vs 4.3 cm). The extra along-slide error at failure is about half posture and half torso tilt, so the slide's causal role is untested (no simulator counterfactual). The along-slide magnitude was understated: 0.174 m at the terminal state, not 0.123 m.

(d) "X2-only artefacts are absorbed in successes" is a weak test. An artefact present in every X2 episode, such as the heel-down stance foot driven by the ankle sitting on its -0.803 stop in frames 102-110, cannot show up as a failure-vs-success difference. The waist-roll artefact does look minor: saturation is already 50% in calm phases.

(e) Data caveat for other lenses: at bad-tracking rows the logged next_err_body_pos_max and next_err_root_pos do not describe the terminal state. The logged median is 0.67 against 0.26 reconstructed from the terminal observation. Do not use those fields at failure rows.

(f) Single runs. Pilot A's large kick-1 drop after a tiny kick-1 edit suggests that run-to-run noise is large.

Skeptic (whole_body_dynamics (independent skeptic check: numpy-only reference dynamics fr): refuted=False, adjusted verdict contributing.

- **Conventions are correct.** I found no errors in their frames or conventions: torso anchor, 6D layout (first two columns of R_r^T R_ref, flattened from a 3x2 row-major array), wxyz quaternions in the npz, tracked-body order (right ankle = 6), dof order, clip offset 100, and left kicking / right stance.
- **Matched-error variable.** Theirs is an FK posture error in the torso-yaw frame, not the exact BadTracking error: it drops the absolute-height term and carries about 1 cm of FK bias. The exact version reproduces their numbers, so this does not change anything.
- **Bin pass rates in the task text.** The task's G1 54/60/78 and X2 33/19/43 are not the late-episode rates in these files (late: G1 96/84/92, X2 87/49/79; all episodes: 54/65/80 vs 29/34/55). Bin 7 is still the largest X2 deficit under every definition.
- **Logged errors at terminal rows are wrong.** next_err_* on terminal rows are post-reset values (median 0.73 m, root never above 0.5 m), so do not use them for failure anatomy. The true terminal state is next_critic_observations, where 100% of bad ends exceed a criterion.
- **Limits of the causal claim.**
  - The slide window also contains the drop to 0.3-0.36 g and about 11 deg of forward torso pitch, so the "transition" is several things at once.
  - Not sliding is common to X2 survivors and failures (0.18 vs 0.14), so causality within X2 is not shown.
  - The ankle-torque explanation for why X2 cannot slide remains a static hypothesis.
  - Pre-slide X2 hazard (steps 195-214) is already 3-4x G1's, with a separate lateral stance-ankle error mode. The slide window explains about 56% of the excess, not all of it.
  - My clean-state matching uses positions only. I could not match angular velocity because the clip's body_ang_vel_w disagrees with finite differences of body_quat_w.
- **Fix idea 1 as written is risky.** Pinning the stance foot while keeping the torso path would put the reference CoM 9-12 cm behind the stance ankle (5-6 cm behind the heel) at frames 124-136. That happens in single support while the body moves 13-14 cm backward, so it is likely infeasible.
  - Rigidly translating the whole clip to remove the world-frame slide would not help either: the ankle check is anchor-relative, so those targets would not change.
  - The scaled-slide variant (0.4-0.6 of the slide, which is what G1 survivors do) keeps the CoM over the sole and is the safer pilot.
- **Smoothing sensitivity.** With 9-frame smoothing my peak yaw-friction use is 1.09 vs 1.08, against their 1.26 vs 1.22. The parity between the robots is unaffected.
