# Section 5 tables (auto-collected 2026-10-18, logs/WholeBodyTracking, final checkpoint 100k)

Metric: motion-completion success rate (%), mean ± std over seeds (n=5 unless noted).
final10 = mean of the last 10 evaluations (91k–100k); best = best evaluation during training;
BT = bad-tracking termination rate (%), final10. "–" = not run, "(running)" = in progress.
Default conservative coefficient α = 5 unless stated. ※ ACL-QL runs predate the 09-28 ACL-QL fidelity fix.

## 5.2 Overall performance (α = 5)

| Method | largebox | dance1 | kick | kick2 |
|---|---|---|---|---|
| BC | 0.13 ± 0.07 | – | – | – |
| IQL | 66.29 ± 5.81 | 78.86 ± 3.01 | 68.10 ± 5.33 | 51.72 ± 9.36 |
| CQL | 0.31 ± 0.41 | 93.18 ± 0.74 | 95.92 ± 0.95 | 2.65 ± 1.51 |
| ACL-QL ※ | 0.01 ± 0.02 | 49.72 ± 9.91 | – | – |
| Hong-AW CQL | 0.00 ± 0.00 | 93.50 ± 1.06 | – | 0.00 ± 0.00 |
| **PRe-CQL** | **70.21 ± 2.32** | **97.07 ± 0.64** | **98.68 ± 0.37** | **63.33 ± 6.29** |

Bad-tracking rate (final10, lower is better)

| Method | largebox | dance1 | kick | kick2 |
|---|---|---|---|---|
| BC | 99.87 | – | – | – |
| IQL | 32.60 | 20.79 | 31.90 | 48.01 |
| CQL | 99.69 | 6.39 | 4.07 | 97.33 |
| ACL-QL ※ | 99.99 | 50.01 | – | – |
| Hong-AW CQL | 100.00 | 6.04 | – | 100.00 |
| **PRe-CQL** | **28.56** | **2.47** | **1.32** | **36.34** |

## 5.3 Robustness to the conservative coefficient

### (a) Same α: success final10

| Motion | Method | α=0 | α=1 | α=3 | α=5 | α=10 |
|---|---|---|---|---|---|---|
| largebox | CQL | 0.00 ± 0.00 (n=3) | 72.18 ± 4.65 | 20.85 ± 12.99 | 0.31 ± 0.41 | 0.07 ± 0.05 |
| largebox | Hong-AW | – | 72.34 ± 4.31 | – | 0.00 ± 0.00 | – |
| largebox | **PRe-CQL** | – | 72.09 ± 4.04 | – | **70.21 ± 2.32** | **43.66 ± 5.24** |
| kick2 | CQL | 0.00 ± 0.00 (n=3) | 60.68 ± 3.32 | 51.30 ± 1.61 | 2.65 ± 1.51 | 0.00 ± 0.00 |
| kick2 | Hong-AW | – | – | 0.00 ± 0.00 | 0.00 ± 0.00 | – |
| kick2 | **PRe-CQL** | – | **76.71 ± 5.47** | **74.84 ± 2.62** | **63.33 ± 6.29** | **47.67 ± 6.38** |
| dance1 | CQL | 0.00 ± 0.00 (n=3) | 91.24 ± 2.46 | – | 93.18 ± 0.74 | – |
| dance1 | Hong-AW | – | – | – | 93.50 ± 1.06 | – |
| dance1 | **PRe-CQL** | – | – | – | **97.07 ± 0.64** | – |
| kick | CQL | – | – | – | 95.92 ± 0.95 | – |
| kick | **PRe-CQL** | – | – | – | **98.68 ± 0.37** | – |

### (b) Same α: best during training

| Motion | Method | α=0 | α=1 | α=3 | α=5 | α=10 |
|---|---|---|---|---|---|---|
| largebox | CQL | 0.00 (n=3) | 84.94 ± 2.86 | 78.41 ± 1.67 | 58.42 ± 5.51 | 29.68 ± 7.98 |
| largebox | Hong-AW | – | 85.22 ± 1.67 | – | 68.44 ± 3.15 | – |
| largebox | PRe-CQL | – | 87.82 ± 1.61 | – | 83.90 ± 1.64 | 71.33 ± 2.79 |
| kick2 | CQL | 0.00 (n=3) | 87.27 ± 2.30 | 76.53 ± 6.02 | 61.31 ± 6.59 | 20.27 ± 3.83 |
| kick2 | Hong-AW | – | – | 75.03 ± 3.02 | 70.14 ± 2.56 | – |
| kick2 | PRe-CQL | – | 92.21 ± 1.88 | 89.33 ± 2.33 | 86.06 ± 3.87 | 76.91 ± 2.63 |

### (c) Collapse: best → final10 at α = 5

| Motion | Method | best | final10 | last (100k) | drop (best − final10) |
|---|---|---|---|---|---|
| largebox | CQL | 58.42 | 0.31 | 0.00 | 58.1 |
| largebox | Hong-AW | 68.44 | 0.00 | 0.00 | 68.4 |
| largebox | PRe-CQL | 83.90 | 70.21 | 67.59 | 13.7 |
| kick2 | CQL | 61.31 | 2.65 | 1.88 | 58.7 |
| kick2 | Hong-AW | 70.14 | 0.00 | 0.00 | 70.1 |
| kick2 | PRe-CQL | 86.06 | 63.33 | 70.65 | 22.7 |
| dance1 | CQL | 97.00 | 93.18 | 93.99 | 3.8 |
| dance1 | PRe-CQL | 98.75 | 97.07 | 97.10 | 1.7 |
| kick | CQL | 98.12 | 95.92 | 96.17 | 2.2 |
| kick | PRe-CQL | 99.56 | 98.68 | 98.76 | 0.9 |

### (d) Per-motion best-tuned CQL vs PRe-CQL (success final10)

CQL best α is chosen per motion among the α values run so far.

| Motion | α values run (CQL) | best-tuned CQL | PRe-CQL @ α=5 | PRe-CQL @ its best α |
|---|---|---|---|---|
| largebox | 0, 1, 3, 5, 10 | 72.18 ± 4.65 (α=1) | 70.21 ± 2.32 | 72.09 ± 4.04 (α=1) |
| kick2 | 0, 1, 3, 5, 10 | 60.68 ± 3.32 (α=1) | 63.33 ± 6.29 | **76.71 ± 5.47** (α=1) |
| dance1 | 0, 1, 5 | 93.18 ± 0.74 (α=5) | **97.07 ± 0.64** | 97.07 ± 0.64 (α=5) |
| kick | 5 | 95.92 ± 0.95 (α=5) | **98.68 ± 0.37** | 98.68 ± 0.37 (α=5) |

Best CQL α differs by motion (α=1 for largebox/kick2; α=5 is fine for dance1/kick), while PRe-CQL at the single default α=5 is within 2 points of or above best-tuned CQL everywhere.

Paired seed differences (PRe − CQL, final10): kick2 α=1 +16.0 (5/5), kick2 α=3 +23.5 (5/5); dance1 PRe α=5 − CQL α=1 +5.8 (5/5).

## 5.4 Effect of progress-relative weighting (α = 5, H = 50)

Same downstream (w on the conservative bracket, w ∝ exp(A/σ)); only the baseline b in A = G^H − b changes.

| Baseline | largebox | dance1 | kick | kick2 |
|---|---|---|---|---|
| Global return (b = dataset mean, K=1) | 62.21 ± 3.62 | 94.58 ± 1.93 | 97.66 ± 0.33 | 59.68 ± 4.12 |
| Learned V_H(s, κ), cross-fitted | 42.83 ± 7.45 | – | – | – |
| **Progress baseline b(κ) (PRe, K=20)** | **70.21 ± 2.32** | **97.07 ± 0.64** | **98.68 ± 0.37** | **63.33 ± 6.29** |

Bad-tracking rate (final10)

| Baseline | largebox | dance1 | kick | kick2 |
|---|---|---|---|---|
| Global return | 36.73 | 5.01 | 2.33 | 40.00 |
| Learned V_H | 56.40 | – | – | – |
| **Progress baseline** | **28.56** | **2.47** | **1.32** | **36.34** |

Progress-bin resolution K (largebox)

| K | 1 (global) | 10 | 20 (default) | 40 |
|---|---|---|---|---|
| success final10 | 62.21 ± 3.62 | 69.37 ± 3.18 | 70.21 ± 2.32 | 68.30 ± 3.85 |
| best | 77.38 ± 2.68 | 84.00 ± 1.81 | 83.90 ± 1.64 | 83.39 ± 2.84 |

Paired seed differences, kick2, progress − global: final10 +3.7 (3/5), best +4.3 (5/5), last +20.9 (5/5).

## 5.5 Effect of weight placement (largebox, α = 5, same PRe weights)

| Placement | conservative term | success final10 | best | last | BT |
|---|---|---|---|---|---|
| None (CQL, w = 1) | LSE − Q_D | 0.31 ± 0.41 | 58.42 ± 5.51 | 0.00 ± 0.00 | 99.69 |
| LSE-only (C-arm) | w·LSE − Q_D | 0.00 ± 0.00 | 0.55 ± 0.73 | 0.00 ± 0.00 | 100.00 |
| Dataset-action-only (B-arm) | LSE − w·Q_D | 61.19 ± 2.68 | 78.07 ± 5.09 | 57.98 ± 12.50 | 37.73 |
| **Shared (PRe-CQL)** | **w·(LSE − Q_D)** | **70.21 ± 2.32** | **83.90 ± 1.64** | **67.59 ± 6.27** | **28.56** |
