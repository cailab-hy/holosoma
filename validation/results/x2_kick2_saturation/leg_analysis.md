# X2 kick2 leg-joint analysis (2026-11-20)

Workflow wf_83d0a596-f32: four lenses (torque, velocity/range, balance, failure anatomy), each re-computed by an independent skeptic.
Scripts and outputs: /tmp/claude-1000/.../scratchpad/leg_analysis/ (scratch, not kept in the repo).

## Synthesis

X2 kick2 synthesis: which leg joint limitation explains the gap to G1

Bottom line: no single leg joint limit explains the gap. Three limits contribute measurably. Together they account for perhaps 15-20% of X2 kick failures. The rest happens in steps where no leg joint is saturated, capped or at a stop, and its cause is still open. In late rows, X2 rows with no saturation already fail 3x more often than G1 rows (P(bad end in the next 10 steps) kick1 14.8% vs 4.4%, kick2 23.0% vs 8.5%).

Kicking and stance legs (all lenses agree, same on both robots): in kick 1 (bins 6-7, apex at step 214/215) the LEFT leg kicks and the RIGHT leg is stance. In kick 2 (bins 10-11, apex at step 322, foot at 0.84 m on G1 and 0.82 m on X2) the RIGHT leg kicks and the LEFT leg is stance. The config comment "two left-leg front kicks" is wrong.

RANKED CAUSES
1. Unexplained general X2 deficit. This is the dominant part. X2 dance1 is also uniformly worse, with zero velocity-cap or range events. Only 31 of 1496 late X2 episodes that start before step 100 finish the clip, against 225 of 904 on G1.
2. Stance ankle_pitch effort limit (36 Nm on 42.0 kg, against 50 Nm on 33.3 kg). One-foot CoP reach is 8.7 cm on X2 vs 15.3 cm on G1, while the toe is about 13 cm from the ankle.
   - In bin 10 the left stance ankle saturates 15.2% in the 10 steps before failure vs 4.6% in successes (G1 ≤0.3%). 85-94% of saturated steps are toe-down.
   - The torque lens verdict "contributing" survived its check. The balance and failure-anatomy skeptics downgraded the same finding to "inconclusive":
     - The risk ratio is only about 1.3-1.5.
     - Prediction from saturation before the kick is weak (AUC 0.51-0.57).
     - X2 saturates as often while standing calmly in successful episodes (4.7%) as in kick 2 (4.6%).
     - Only 36-42% of failures have any saturated step in their last 10 steps.
   - At most about 10% of failures can be attributed to it.
3. Hip and knee velocity cap (X2 11.94 rad/s vs G1 20-32). Verdict "contributing", but the skeptic corrected the analyst:
   - With hips and knees only and step-matched windows, bin 7 is 12.5% vs 5.1% and bin 10 is 17.0% vs 7.8%. This is about 8-9% of kick-window failures, not 5-6%.
   - The X2 reference right knee already runs at 90% of its limit in bin 10.
   - G1 successes exceed X2's limit in 14.5% of bin-10 episodes.
4. Joint range limits: ruled out in the data (leg joints are within 2% of a stop in under 1% of rows). The X2 reference itself does sit at stops:
   - left knee at 2.407 rad in kick 1;
   - right hip roll 0.026 rad from its 0.235 rad stop in kick 2;
   - stance ankle roll at ±0.262 rad in 21% of kick-2 stance frames.

WHAT FAILS IN KICK 2 (bin 10)
- X2 fails during the leg raise, before the apex (median -5 steps; G1 fails after it, +7). The robot is upright: height deficit 1-2 cm, gravity-z error 0.04-0.11 against the 0.8 limit.
- 75-81% of X2 terminations come from the ankle-position check (>0.25 m), while root drift is only 0.25-0.29 m. G1 instead drifts to the 0.5 m root limit.
- The kicking foot is 0.17 m low in world coordinates (0.25 vs 0.42 m in successes), but only about 2.6 cm low in the torso frame. So it is a whole-body posture error, not a kicking-leg error.
- The torso under-leans toward the stance side (roll +8.0° vs +1.2° in successes).
- The limiter the data point to (ankle PITCH, sagittal) does not match this lateral failure. Stance ankle roll (24 Nm, CoP reach 5.8 cm at 1 g, about 3 cm at 1.8 g) and stance hip roll were never isolated.
- Collection actually terminated at the strict 0.5/0.25 limits, not the relaxed 1.0/0.5 ones.

FIXES (ordered by expected effect per cost; each test is a FastSAC kick2 collection pilot of about 1.5 h, compared on late bin 7 and bin 10 pass rates and full-clip survivors)

A. Reference edits (cheap, no sim-to-real risk)
- A1. Scale kick 2 to X2 size. The retarget keeps absolute heights (0.82 m on a 0.60 m leg), so the kick is about 30% larger relative to body size. Re-retarget, or blend the right hip pitch/roll and torso roll of frames 205-245 (steps 305-345) toward the frame-200 pose, so the kick apex drops by about 0.76x.
  - Evidence: failures come before the apex, the posture/lean error, and kick-2 stance demand near the limits.
- A2. Pull joints off their stops:
  - clip the kick-1 left knee to ≤2.30 rad;
  - clip the right hip roll to ≤0.9 of its range;
  - clip the stance ankle roll to ≤0.9 x 0.262 rad.
  Smooth with a 5-frame window.
- A3. Re-run scripts/limit_wbt_motion_joint_velocity.py with a 0.8 cap on all hips and knees (currently the right knee only, at 0.9). Evidence: the 8-9% velocity-cap share.
- A1-A3 can go in one pilot. If bin 10 improves, split them.

B. Diagnostic config pilots (attribution only, not for deployment)
- B1. Raise X2 ankle effort to 50/50 Nm. If successes barely move (expected ≤10% from the hazard numbers), ankle authority is settled as minor. Sim-to-real risk is high: the real actuator cannot deliver it.
- B2. Remove the X2 leg joint friction (0.95 Nm static/dynamic, 0.35 viscous; G1 has none). This was reported by a skeptic but not verified by me. Use it to test the "general deficit". Keep it only if the real X2 friction turns out to be over-modelled.

C. Low-risk config change
- Lower the ankle_pitch kp from 40 to about 28 (kd scaled to match). This widens the PD band before saturation from 0.9 rad to about 1.3 rad, so steps are no longer clipped as often, without asking for more torque.
- Risk: softer ankles on hardware. Real-robot gains should be checked first.

D. Accept the task as hard
- If A, B1 and B2 do not close the gap, report X2 kick2 as a harder task and compare robots on dance1/largebox instead.
- Changing the 0.25 m ankle threshold would change the benchmark. Use it only as a sensitivity check.

OPEN QUESTIONS
1. What drives the 3x higher hazard in unsaturated X2 rows? Candidates: the policy or learning (dance1 is also worse), friction or armature, foot contact model.
2. Is stance ankle roll or hip roll the true kick-2 limiter? Lateral authority was never quantified against the roll under-lean.
3. Waist-kp50 pilot: the established fact says it "did not change" results. On late rows the skeptic finds it much worse: bin 10 pass rate 5% vs 46%, and 1 of 1610 vs 31 of 1496 early starts finish the clip.
4. Commanded vs delivered torque (substeps, ±10% kp randomisation). Saturation shares roughly halve at a lim/0.9 threshold.
5. Saturation and velocity-cap events may be symptoms of recovery rather than triggers. Push perturbations raise the risk ratio to 3.7 in calm steps.
6. Pass-rate definitions conflict: X2 bin 10 is 11% in the established facts vs 46% in the skeptic's late-row count. The X2 success baselines are small (about 47-108 episodes per kick window).

All analyst and skeptic scripts are under /tmp/claude-1000/-home-cai-holosoma/95df8b97-d701-4862-8934-2973e845f38b/scratchpad/leg_analysis/ (torque, velocity_range, balance, failure_anatomy, and their verify_* folders).

## Lens verdicts

### leg joint VELOCITY limits and joint RANGE limits (reference clips + datasets, G1 vs X2, kick2; dance1 as control) — contributing

Neither limit is the primary bottleneck on X2. The velocity limit is a minor X2-only contributor, and range limits are ruled out. X2 leg velocity limits are 11.94 rad/s for hip and knee (G1: 20 for knee and hip roll, 32 for hip pitch and yaw), and the simulator enforces them: the measured |qd| tops out at 20.000 for the G1 knee and about 11.94-12.2 for X2. In the reference, only the X2 right knee (the kicking leg in kick 2, bin 10) comes close, at 90% of the limit after the earlier capping step. The X2 left hip pitch peaks at 68% (G1: 26%). In the datasets, X2 knees sit at the velocity cap in only 0.1-0.2% of late rows (1.1% of pre-failure rows vs 0.0-0.1% in successful episodes); G1 has 0%. Bin-matched 10-step windows on X2 show a cap event before 15-21% of failures vs 5-14% in successful episodes at the same bin. That is up to about 2x more in bins 8, 10 and 11 (bin 10: 18.3% vs 8.7%, mostly the right knee), but no difference in bin 7, the largest X2 failure bin (15.4% vs 14.2%). At most about 5-6% of X2 kick-window failures can be attributed to it. Range limits do not bind in practice: measured leg joints are within 2% of a hard limit in under 1% of rows on both robots, including before failures. The X2 reference does press the kicking leg into its stops: left knee at full flexion 2.407 rad in kick 1, right hip roll at the narrow 0.235 rad adduction stop in kick 2. But the robot never reaches them, because it lags the reference by 0.1-0.5 rad in the same way on G1. The only enrichment is ankle roll near its limit just before a fall (X2 bin 7: 11.3% vs 2.7%). Ankle roll has the same +/-0.262 rad range on G1, so this looks like a symptom of falling, not an X2-specific limitation. X2 dance1 is also uniformly worse than G1 yet shows no velocity-cap or range events, so the general X2 deficit has another cause.

### BALANCE / support (stance foot polygon, CoM and ZMP of the reference, stance ankle torque authority, checked against the datasets) — contributing

The X2 kick2 reference is not harder to balance than the G1 one. MuJoCo FK and inverse dynamics of both clips (contacts off, finite differences, smoothing windows of 1, 5 and 9 frames) give the same motion in metres on both robots. The CoM height is about 0.68 m on both robots, so X2 is not 24% smaller where balance is concerned: its legs are shorter but its torso is heavier. Swing-ankle heights and the CoM position relative to the stance foot match within 2-3 cm. Neither reference can be held flat-footed on one foot. In the single-support frames of both kicks the reference ZMP leaves the stance foot in about 80-100% of frames on both robots. The CoM projection is outside the foot more often on G1 (85-100%) than on X2 (59-80%), because the G1 foot is narrower (186x52 mm vs 188x90 mm, from the URDF collision cylinders). So neither robot can track the reference exactly, and the X2 one is not uniquely infeasible. What differs is how far the stance ankle can push the CoP. G1's 50 Nm ankle on 35.5 kg reaches 143 mm forward, past the 132 mm toe. X2's 36 Nm pitch / 24 Nm roll on 42 kg reaches only 87 mm forward (66% of the toe distance) and 58 mm sideways at 1 g, and about half that at the 1.7-1.9 g loads during the kicks. Normalised as tau_lim/(m g h_com), X2 has 0.128 (pitch) and 0.085 (roll) against G1's 0.209. The datasets show the effect. Both policies push the stance CoP the same distance forward (p90 of commanded ankle torque / mg is about 82-89 mm on both). That uses about 60% of G1's ankle budget, while X2's stance ankle pitch hits its limit. In bin 10 (stance = left) it saturates on 11.1% of rows (15.5% in the 10 steps before failures vs 4.5% in successful episodes), against about 0% on G1, and 94% of X2's ankle-pitch saturation is in the toe direction (plantarflexion). So the balance lens points to the stance-leg ankle pitch effort limit as a real contributor: X2 cannot use its foot. It is not proven to be the primary cause. Saturation is also present in calm phases (about 6%) and rises before failures on X2 dance1 too, so some of it may be a symptom of falling, not the trigger.

### leg joint torque saturation (commanded PD torque in the datasets, plus the reference stance-leg torque and CoP demand from MuJoCo) — contributing

Leg torque saturation is effectively zero on G1 (under 1% in every bin and group, G1 dance1 exactly 0). On X2 one leg joint saturates in a meaningful share of steps: the STANCE ankle_pitch (36 Nm limit), and 85% of those steps are positive (toe-down) torque. The saturation comes from the P term (a-q about +0.97 rad, |D| about 2 Nm) and the joint is not at its position limit (4% of saturated steps), so the torque limit really is binding. Because X2 is heavier and its ankle is weaker (42.0 kg and 36 Nm vs G1 33.3 kg and 50 Nm), the ankle can hold the one-foot CoP only 8.7 cm ahead of the ankle against G1's 15.3 cm. That uses about 67% of the X2 forward foot length, while G1 can use the whole foot. In the kicks this saturation is 2-4x higher before failures than in successful episodes, and it rises over the last ~20 steps before the end, while body error is still near the success level. It is still only a contributing factor, not the primary one. Even in the 10 steps before a failure, 82-87% of steps are unsaturated. At the kick-2 bottleneck, saturation predicts only a ~9-10 pp drop in X2 survival (unsaturated X2 episodes still survive only 36-43%, against G1's 72-73%). Stance-knee saturation goes with better survival, and the kicking legs never saturate meaningfully. In the reference, the kick-2 stance demand is within X2 limits when held still (static ankle_pitch 0.67x the limit). For both robots the clip puts the CoP outside the foot in most single-support frames, so the frames that are limited by X2 torque but would otherwise be feasible are few (dynamic: 6 of 42 frames in kick 1, 2 of 38 in kick 2).

Skeptic (Skeptic of velocity_range: leg joint velocity limits and joint range limits (G1 vs X2, kick2)): refuted=True, adjusted verdict contributing.

1) One key claim is wrong: "no difference in bin 7, the largest X2 failure bin (15.4% vs 14.2%)". It comes from two flaws in the method:
- (a) vcap_any includes the ankles. The ankles have impact-driven velocity spikes up to 6.5x the limit, and these inflate the success rate (ankle-only events in success windows in bin 7: 7.6%, vs 4.6% in failure windows).
- (b) The success windows are pooled over every row in the bin and are not matched to the steps where failures end. Cap events in success episodes cluster at specific steps of the kick.
With hip and knee only and step matching, bin 7 shows 12.5% vs 5.1%, a 2.5x enrichment, so the cap is associated with failure in kick 1 as well. The attributable share of kick-window failures is about 8-9%, not 5-6%. Prospectively it is about 15% for kick 2, though that figure is confounded because cap events may follow tracking lag.

2) The reported G1 reference R knee peak of 77% is 74% by my count. This is minor and may come from frame or bin edges.

3) Everything else checks out: joint indices (legs 0-11 and the critic_obs offsets 35/64/93), units (rad/s, unscaled), the leg assignment (L kicks in kick 1, R kicks in kick 2), the bin definition, and the pre-failure / success split. Range limits are confirmed as not binding.

4) The direction of the verdict still holds. Cap events are rare (in about 9-11% of kick-window episodes) and explain under about 10% of X2 failures. G1 successes exceed X2's hip/knee speed limit in only 14.5% of episodes in bin 10 and about 5% or less in other bins. That is a real but secondary capability gap. Causality is uncertain, because hitting the cap can be a catch-up response after lagging.

5) Not covered by this lens: X2 ankle pitch PD saturation (effort 36 vs 50 Nm, ankle roll 24 vs 50 Nm) is present in 38-60% of failure windows vs about 30% of success windows. X2 also has added joint friction (static/dynamic 0.95 Nm, viscous 0.35 on legs; G1 has none). Either looks like a stronger candidate for the primary cause than velocity or range limits.

Skeptic (Skeptic check of BALANCE / stance-ankle authority (verdict "contributing": X2 stance ankle pitch effort limit)): refuted=False, adjusted verdict inconclusive.

The bookkeeping holds up: joint indices (4/10 = ankle pitch, 5/11 = ankle roll), units, gains, effort limits, action scale 1.0, bin definition, leg assignment and the pre-fail vs success split are all correct, and I reproduce their dataset numbers within about 0.3 points. G1 mass is 33.3 kg in the URDF, not 35.5 kg; this only widens G1's CoP reach (153 mm), so it does not change the conclusion.

The causal reading is weaker than the summary implies:
(a) The headline split, 15.5% pre-fail vs 4.5% success in bin 10, compares the last 10 steps of falling episodes with healthy rows. That makes it confounded by the fall itself.
(b) In successful X2 episodes, left-ankle saturation during the one-legged kick 2 (4.6%) is no higher than when standing on two feet in calm bins (4.7%). Commanded ankle effort is just as close to the limit in calm bin 17 (p90 0.95) as in bin 10 (0.99). So the X2 policy runs its ankle at the cap all the time. That fits a lower limit/kp band (0.9 rad vs 1.75 rad on G1), not a demand created by the kick. Kick 1 is the exception: right-ankle success saturation rises from 0.84% in calm bins to 4.1% in bin 7 and 9.6% in bin 8, so there is some kick-specific demand there.
(c) Saturation before the kick barely predicts which episodes fail in it: AUC 0.51 for kick 1 and 0.55-0.57 for kick 2, with P(fail) only 1-4.5 points higher. Most of the gap between pre-fail and success rows therefore appears during the fall, not before it.
(d) The datasets have no contact forces. Commanded torque is not delivered torque (PhysX applies PD each substep, and kp is randomised by 0.9-1.1), so "CoP proxy" is a quasi-static guess.
(e) The analyst's own reference check says G1 would also need more than its 50 Nm limit in 12-19% of bin-10 frames, yet G1 never saturates. So the policies do not follow the reference's ankle demand, and reference feasibility tells us little about the data.

What I cannot refute: X2 has much less normalised ankle authority (tau_lim/mg 87 vs 153 mm). That difference is real and could be part of why X2 is uniformly worse, on dance1 and largebox as well, but it is not shown to be specific to kick 2 / bin 10. I did not re-run the MuJoCo ZMP or foot-polygon analysis; I only read their claims.

Skeptic (skeptic re-check of "leg joint torque saturation" (stance ankle_pitch is a contributing, not primary, cause of the X2 kick2 deficit)): refuted=False, adjusted verdict contributing.

I found no index, unit, bin or leg errors. Things to note:

1. The analyst says kick 1 shows "no effect" (stance R ankle_pitch, window [180,200)). That comes from a window that ends before most of the kick (steps 194-235). My lagged hazard over steps 190-245 gives RR 1.49 and ~10% excess failures, about the same as kick 2. Ankle saturation is a modest contributor in both kicks, not only kick 2. It still does not explain kick 1: bin 7 pass rate is 19% (X2) vs 60% (G1), and X2's no-saturation hazard there is 3.4x G1's.

2. Saturation is partly a symptom. In calm steps 120-180, X2 L ankle_pitch saturation has RR 3.7 for failure in the next 10 steps; this is likely recovery from pushes, since pushes are enabled at 1-3 s. The ~10% attributable share is therefore an upper bound on the causal effect.

3. Shares assume nominal kp. kp and kd are randomised by ±10% per episode. With a lim/0.9 threshold the X2 shares roughly halve, but the ordering is unchanged.

4. Mean |D| term on the stance ankle is ~3.5 Nm over all bin 10-11 rows. The analyst's "about 2 Nm" is likely conditioned on saturated steps; this is minor.

5. motion_time_step repeats 0 for 114k X2 rows (85k G1) at episode start. It only affects bin 0.

6. The X2 success group is small in bins 6-7 (about 1.4k rows each).

7. I did not re-run the MuJoCo stance-demand part. It does not change the verdict: the analyst's own conclusion is that the clip is infeasible on one foot for both robots.

Overall: "contributing" holds, as the weaker form "minor contributor, ≤~10% of kick failures". It is not primary, because the X2 deficit is almost entirely present in unsaturated steps.

### FAILURE ANATOMY: how bad-tracking terminations in kick bins 6-11 fail (late rows), X2 vs G1 — contributing

Neither robot falls. More than 90% of failures in bins 6-11 happen while the robot is upright. At the last observed step the torso height deficit is 1-2 cm, the gravity-z error (dgz) is 0.04-0.11 against the 0.8 limit, and the stance foot stays planted (lift under 1 cm, no extra slip). On X2, 75-81% of these terminations come from an ankle position error above 0.25 m, while root drift is still only about 0.25-0.29 m. On G1 about half come from root-position drift reaching 0.5 m. In kick 1 (left front kick, bin 7, the X2 peak with 1098 failures), X2 most often fails on the stance (right) ankle. That foot does not move, but the torso orientation drifts by about 11° (versus 7° in successes), and the torso-tilt term alone puts 0.10 m of error on the stance ankle (versus 0.02 m in successes). In kick 2 (right high side kick, apex at step 322), X2 fails before the apex (median -5 steps; G1 fails after it, median +7). The kicking (right) foot is about 0.2 m below its target (0.25 m versus 0.42 m in successes) and the torso leans about 8° less toward the stance side than the reference. In the 10 steps before both kinds of failure, the X2 stance ankle-pitch PD torque saturates 12-14% of the time, versus 5-6% in successful episodes and 0-0.2% on G1, and mostly in the toe-down direction (36 Nm on a 42 kg robot moves the centre of pressure at most about 8.7 cm, while the toe is at about 13 cm; G1 can move it about 15 cm). The kicking knee bends less than the reference on both robots, but the knee follows the policy's own target (q-a about +0.02), so knee range or torque is not what trips it. In short, the X2 stance leg cannot hold the leaned kicking posture through the ankle: the torso orientation over the planted foot drifts and the kicking foot falls short. This points to stance-leg ankle pitch as a contributing limitation, but the evidence is correlational and does not prove cause.

Skeptic (SKEPTIC of FAILURE ANATOMY (kick bins 6-11, late rows, X2 vs G1): bad-tracking ends, leg assignment and apex, terminal step relative to apex, stance ankle-pitch PD saturation before failure vs survivors, kicking-foot shortfall split into torso-frame and world-frame parts): refuted=False, adjusted verdict inconclusive.

1) The ankle-pitch link is real but weak, and it explains only a small part of the X2 deficit.
- The risk ratio is about 1.5 on X2.
- About 60% of X2 failures have no stance ankle-pitch saturation at all in their last 10 steps.
- X2's failure hazard without saturation is already 3x G1's.
- The share of failures attributable to saturation is therefore only a few percent (saturated in ~6% of rows, risk ratio 1.5).
- In the waist-kp-50 pilot, kick2 saturation goes with LOWER hazard.
- The claim that "the X2 stance leg cannot hold the leaned posture through the ankle" is not established. Saturation looks more like a marker of a stressed state than the bottleneck.

2) The cross-robot saturation comparison is confounded by the gain-to-limit ratio.
- X2 ankle pitch saturates once a-q is about 0.9 rad (kp 40, limit 36).
- G1 only saturates at about 1.75 rad (kp 28.5, limit 50).
- So "G1 ~0%" says little on its own.
- A better measure is the commanded torque over m*g. At the median it is similar on both robots (about 4-5 cm of CoP shift). Only at p90 does X2 reach its 8.7 cm budget while G1 needs about 10 of its 15 cm. This is the stronger form of the argument and is only suggestive.

3) The mechanism does not match for kick 2. Their own data show a lateral (roll) under-lean toward the stance side (+8 deg vs +1.2 deg), but the proposed limiter is ankle PITCH, which acts in the sagittal plane. Stance ankle roll and hip roll are not excluded. The reference stance ankle roll sits near its +0.26 limit on both robots, and X2 has more ankle-roll limit contact before failure (their 7.0% vs 4.4%).

4) The kicking-foot shortfall is a world-frame effect. In the torso frame, the X2 kick2 kicking ankle is only about 2.6 cm lower than in survivors, and its total error is actually smaller. This agrees with the analyst's conclusion that the kicking knee and hip are not the cause. It also means the 0.2 m deficit comes from whole-body pose and balance, which fits stance-side and balance causes generally, not ankle pitch specifically.

5) The baselines are thin. Among late X2 episodes starting before step 100, only 31 of 1496 (2.1%) finish the clip, vs 225 of 904 (24.9%) on G1. 7-8% of X2 failures come from mid-kick starts that last under 10 steps, so their 10-step windows are truncated.

6) Side finding that contradicts an established fact. In late rows the waist-kp-50 pilot is WORSE than the baseline:
- bin 10 pass rate 5% vs 46%;
- full-clip success from starts before step 100: 1 of 1610 vs 31 of 1496.
"Waist kp did not change survivors or bin pass rates" may hold over the whole run but not in the converged late phase. It should be rechecked.

7) Minor: my late-episode selection differs from theirs (first row vs last row), so counts differ by about 6-9%. All other leg indices, units, the bin definition (ts*20//600) and the stance/kick assignment are correct.
