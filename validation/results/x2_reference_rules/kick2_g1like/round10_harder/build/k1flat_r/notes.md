# k1flat_r: k1flat115 with a slower landing of kick 2, and the same with kick 1 at 1.2 x

2026-12-26, 01:12-02:07 KST, CPU only (pictures: Mesa on the CPU). Nothing trained, no simulator. All numbers are [R] = computed on the reference (nominal masses, 50 Hz differences). Frames = clip frames, f.

| clip | file | md5 | frames | `check_full.sh` |
|---|---|---|---|---|
| **k1flat115r** (A) | `final/k1flat115r/fight1_subject3_frames_5000_5241_mj.npz` | **29f20bba4f03a2d4cb2210bd5a70defd** | 409 | exit 0 |
| **k1flat120r** (B) | `final/k1flat120r/` (same file name) | **ab97bb4df679c8d8cc9d94fed10a1d25** | 409 | exit 0 |

- The landing of kick 2 now keeps common rule 3 in every frame: at most **0.455 m/s** in steps that start under 5 cm (was 0.580) and **0.475 m/s** in the last 8 steps before the contact (was 0.699). One frame more was enough.
- **To decide on: pelvis and legs change from f227 on, not only in the last 10 cm** (by at most 5.4 mm, 0.5 deg, one knee 1.8 deg). With the last rows alone the pressure point leaves the standing foot. See section 3.
- `bash run_all.sh` builds and checks both from nothing in 4.5 min. Run twice from nothing: same md5, same check outputs.

## 1. Rows

**A against k1flat115**

| rows | content |
|---|---|
| f0-226 | bytes of k1flat115 (speeds to f225) |
| f227-248 | **pelvis and both legs: new**, small. Kicking foot (place, angle, time; sole 11 cm or more up), standing foot, waist, arms: as in k1flat115 |
| f249-258 | **new**: the kicking foot takes 11 steps instead of 10 from 11.2 cm to 1.9 mm. Waist and arms = k1flat115 on this clock; pelvis within 5.0 mm / 0.7 deg of it, joints within 1.7 deg |
| f259-408 | bytes of k1flat115 from its f258, one frame later (speeds from f260) |

- Steps of the sole into f248 .. f260, m/s: 0.853, 0.840, 0.789, 0.695, 0.576, 0.475, 0.455, 0.454, 0.431, 0.368, 0.269, 0.161, 0.094. k1flat115 at the same heights is never slower. The foot path in space is the old one.
- One thing more in f254-258: the last 3 mm, 0.3 deg of heading and 0.9 deg of tilt go to zero, so the foot stands over its place and is flat in the last two frames before the contact. Rule 3 asks for this too; k1flat115 still moved 2.3 mm there.
- All six arrays follow the converter's rule (known frame error of the turning speeds kept).

**B:** f0-59 k070s, f60-124 new kick 1 (`kick1/k1s120t`, md5 c3ab75e4), f125-137 the arms fade by less than 0.1 deg as in k1flat115, **f138-408 bytes of A**. So kick 2 is identical.

## 2. Table

| | k070s (confirmed) | k1flat115 | **k1flat115r** | **k1flat120r** |
|---|---|---|---|---|
| frames; touchdown / full contact of kick 2 | 402; f252 / 253 | 408; f258 / 259 | **409; f259 / 260** | same |
| fastest step from under 5 cm m/s (0.5) | 0.448 | **0.580** | **0.455** | same |
| fastest of the last 8 steps m/s (0.5) | 0.448 | **0.699** | **0.475** | same |
| sole tilt in the last 8 frames deg (3); foot off its place 2 frames before the contact mm (0) | 0.13; 0 | 0.88; 2.3 | **0.81; 0** | same |
| kick height, ankle / sole cm; pelvis tilt deg (35) | 68.0 / 70.5; 35.0 | 68.0 / 70.5; 34.9 | **same** | same |
| support foot moves; landing place cm, cm, deg | 0; -2.64 / 29.27 / -5.57 | same | **same** | same |
| static CoM margin, top to 2 frames before the touchdown / 1 before, cm (2.5) | 2.24 / 1.80 | 2.29 / 1.88 | **2.31 / 1.89** | same |
| way down (f226 on): frames with the pressure point outside the sole | 22 of 26 | 0 of 32 | **0 of 33** | same |
| ... its distance to the edge, smallest / median cm | -122 / -10 | 0.22 / 0.87 | **0.23 / 0.27** | same |
| ... floor load, body weights; ankle roll / pitch Nm (24 / 36) | 0.27-1.79; 121 / 125 | 0.68-1.62; 23 / 31 | **0.69-1.58; 23 / 31** | same |
| ... largest joint acceleration rad/s2; third difference rad/s3 | 254; - | 59; 1783 | **58; 1642** | same |
| root jitter m/s2 (3.4): kick 1 / new rows of kick 2 / whole clip | 3.0 / - / 3.37 | 3.15 / 2.16 / 3.37 | **3.15 / 2.16 / 3.37** | **3.36** / 2.16 / 3.37 |
| pelvis turning rad/s2 (65); joint speed (0.9) | 64.9; 0.86 | 64.9; 0.86 | **64.9; 0.86** | 64.9; 0.85 |
| hands and forearms from f63 on, closest mm (50); frames under | 3; 308 | 50.5; 0 | **50.5; 0** | 50.5; 0 |
| static waist roll / pitch Nm (35) | 19 / 18 | 20 / 19 | **20 / 19** | 20 / 19 |
| kick 1: foot leaves / upward speed m/s / frames over 50 cm | f93 / 2.01 / 13 | f90 / 2.30 / 17 | **same as k1flat115** | **f90 / 2.42 / 19** |
| kick 1: smallest floor load, raw / filtered | 0.20 / 0.24 | -0.01 / 0.08 | same | **-0.09 / 0.02** |
| kick 1: waist roll, one-frame peak / filtered Nm (48) | 138 / 48 | 164 / 59 | same | **177 / 61** |

More rows: `checks/table.txt`, `checks/speed_cost.txt`, frame by frame `checks/build_k1flat115r.txt`.

## 3. Why the body starts at f227

- From f228 on the body of k1flat115 tips towards the kicking side, and the pressure point stays at the outer edge of the standing sole all the way. So it cannot be pushed out any further to catch up.
- To land one frame later the body has to be held back a little. Late, when it already falls fast, this takes a big movement. Early it takes millimetres.

`bash tools/tradeoff.sh` (`checks/tradeoff.txt`), all with the same foot path:

| first new row of the body | pelvis moves / turns at most | pressure point outside the sole | largest joint acceleration / third difference |
|---|---|---|---|
| **f227 (built)** | 5 mm / 0.7 deg | never | 58 / 1642 (k1flat115 59 / 1783) |
| f231 | 8 mm / 1.7 deg | never | 57 / 1642 |
| f235 | 14 mm / 3.1 deg | never | 56 / 1642 |
| f241 | 20 mm / 7.5 deg | never | 105 / 3963 |
| f249, smooth | 2 mm / 0.8 deg | **9 frames, up to 2.5 cm** | 66 / 2228 |
| f249, held in more | 4 mm / 2.2 deg | **9 frames, up to 1.6 cm** | 65 / 2645 |
| f249, two frames more | 12 mm / 5.4 deg | **11 frames, up to 2.7 cm** | 70 / 3211 |

- "Only the last 10 cm" therefore breaks two of the wishes (balance, no kink). If the row limit matters more than the balance, take "f249, smooth": static CoM margin 2.31 / 1.90 cm and rule 3 hold there too. It is `work/trial_only249b.npz` (poses only, not checked further).
- **Price of the small change: the pressure point is nearer to the edge than before** in f230-256: 0.24-0.30 cm instead of 0.34-1.04. The smallest value of the way down (0.23 cm, f258) is not lower than before (0.22, f257). Keeping it 0.5 cm inside costs 15 mm / 3.7 deg of the pelvis and 8.6 deg of the left knee.

## 4. Kick 1 at 1.2 x

- The old pelvis cap turns the pelvis by 3.6 deg at 1.2 x (k1s120). With `--objective total`, as for 1.15 x, it is **0.32 deg** in 9 frames (f89-101), right foot exact, left foot (in the air) put back to 0.34 mm.
- One-frame peak of the waist roll 177 Nm (k1s120 197). Everything else as k1s120: window f72-121, lead at most 5.6 frames, arms by `arms_opt.py`.

## 5. Exceptions against the agreed rules and the task

New:
1. The body changes from f227 on, above the last 10 cm (section 3).
2. The pressure point is nearer to the outer edge in the middle of the way down (above). A torso centre of mass 1 cm further to the support side puts it outside in 31 of 54 frames instead of 20 of 53; for 60 random robots the median is 29 instead of 25 (`checks/robust.txt`, f205 to the touchdown, clip followed exactly).
3. Static CoM margin at the same frame: up to 4 mm less in f231-244 (smallest there 3.34 cm at f239, was 3.68), up to 4.5 mm more in f245-256. Its smallest value is 0.02 cm better.
4. One frame longer than k1flat115, 7 longer than the confirmed clip: longer clips need the user's yes (round 8, rule 6).
5. Small: one joint asks for more than the training's motor reach in 26 of 33 frames (was 23 of 32; largest 25.4 Nm, was 25.5). The kicking ankle comes to 2.2 deg from its roll stop at f257 (was 2.5, rule 2.0).

Only B: the clip asks for less than zero floor load in the drop before kick 1 (f76, -0.09 raw, 0.02 filtered), as k1s120. Root jitter 3.36 of 3.4 at f94.

Inherited, bytes of k1flat115 (A and B):
- Static CoM margin under the agreed 2.5 cm: 2.31 cm at f257 and 1.89 at f258, and in the rise of kick 2 (smallest 0.83 cm).
- Kick 2 is over 50 cm in 15 frames instead of the confirmed 17.
- Step and take-off of kick 2 are not balanced (pressure point far outside in 38 of 54 and 17 of 21 frames). Waist roll 58 Nm at kick 2, one-frame peaks in kick 1 (table).
- Arms 4.9 mm from the hip at f47 (rule 3 mm); under 50 mm only before f63. Planted ankles exactly 2.0 deg from their stops.
- Order: edited after the common rules, which were not run again.

## 6. Checks (`checks/`)

- `check_full_*.txt`: exit 0 for both, control = k070s_flat on the same clock (`tools/control.py`). Rule 3 there is measured by other code (`rule3_cap.py`): the same 0.455 and 0.475.
- `file_*.txt` (`tools/check_r.py`, 45 items for A): bytes, join, converter's rule, kinematics, all landings, agreed settings, gaps, rule 4, waist, loads against k1flat115: all ok. `damage.txt`: it refuses 7 of 7 broken copies.
- `starts_*.txt`: 0 of 81,600 noisy starts over a limit, for each clip. `covers.txt`: visible covers 52 mm or more from f63 on (every 4th frame).
- `second.txt`: another physics library gives the same torques (0.000 Nm). `kick1/checks/own_k1s120t.txt`: kick 1 all ok.
- Pictures `video/landing.png` (k1flat115 above, A below; front and right side) and `video/kick1.png` (k1flat115 above, B below): no difference to see but the timing.

## 7. Before training

- Touchdown of kick 2 is f259 = motion step 359; everything after it is one frame later than in k1flat115. 609 motion steps (limit 700).
- Not copied to `clips/`, md5 list not changed.
- **Not shown: that robots land softer.** They put the foot down long before the last 10 cm (k070s_flat teacher 1: f239). The landing forecast from the clip stays the same: 2.16 m/s [1.88, 2.43], 19 deg (k1flat115 2.13, 19; `checks/landing_forecast.txt`). The repair makes the reference keep its rule, nothing more.

Tools: `tools/soft_land.py` (landing; settings in its head), `tools/join120.py`, `tools/check_r.py`, `tools/compare.py`; `om_opt.py`, `table.py`, `second3.py`, `robust3.py` and `kick1/tools/build.py` are copies with small changes, the other files plain copies. `work/` can be deleted (`run_all.sh` makes it again).
