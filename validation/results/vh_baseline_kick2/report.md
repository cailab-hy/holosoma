# Frozen V_H baseline vs PRe phase-bin baseline

dataset `g1_29dof_wbt_lafan_kick2_fastsac_1m_episode_env256_dataset.h5` (rhash b34d58317d9d98df), N=2,514,272, episodes=23,999, H=50, gamma=0.99

V_H: MLP 3x512 ReLU, MSE on G^H, input critic_observations + kappa, 5-fold cross-fitting by episode, early stopping on 10% of training episodes. Total time 0.8 min.

## Fit quality (R2 of G^H)

| fold | rows train | rows OOF | best epoch | R2 train | R2 val | R2 out-of-fold | train - OOF |
|---|---|---|---|---|---|---|---|
| 1 | 1,814,722 | 501,244 | 11 | 0.9331 | 0.8882 | 0.8864 | +0.0467 |
| 2 | 1,801,061 | 505,599 | 9 | 0.9267 | 0.8900 | 0.8858 | +0.0409 |
| 3 | 1,812,145 | 500,995 | 10 | 0.9291 | 0.8850 | 0.8866 | +0.0425 |
| 4 | 1,804,934 | 509,828 | 9 | 0.9264 | 0.8889 | 0.8850 | +0.0414 |
| 5 | 1,822,356 | 496,606 | 9 | 0.9277 | 0.8862 | 0.8873 | +0.0404 |

All rows, out-of-fold: R2(G^H, V_H) = **0.8862**; phase-bin baseline: R2(G^H, b_k) = **0.2858**.

## How much of V_H is progress

- share of Var(V_H) explained by the 20 kappa bins: **0.3183**
- corr(V_H(s_i), b_k(i)) = **0.5641**
- sigma_A: PRe 0.89566 -> V_H 0.35745
- corr(A^V, A^PRe) = 0.3690; within-bin Spearman = 0.3699

## Weights

| weights | sigma used | ESS/N | clip % | max w | std w | Pearson vs PRe | within-bin Spearman vs PRe |
|---|---|---|---|---|---|---|---|
| pre | 0.89566 | 0.728 | 0.00 | 6.52 | 0.611 | nan | nan |
| vh | 0.35745 | 0.476 | 1.31 | 7.19 | 1.049 | 0.174 | 0.370 |
| vh_presigma | 0.89566 | 0.847 | 0.01 | 9.38 | 0.425 | 0.248 | 0.370 |

## Weight mass per progress bin (%)

| bin | data | pre | vh | vh_presigma |
|---|---|---|---|---|
| 0 | 8.97 | 11.00 | 9.27 | 9.06 |
| 1 | 5.62 | 5.26 | 4.94 | 5.42 |
| 2 | 6.05 | 5.72 | 5.57 | 5.89 |
| 3 | 6.26 | 6.21 | 5.98 | 6.17 |
| 4 | 6.42 | 6.23 | 6.24 | 6.38 |
| 5 | 6.74 | 6.64 | 6.61 | 6.66 |
| 6 | 5.90 | 6.11 | 6.85 | 6.14 |
| 7 | 3.74 | 3.90 | 4.77 | 4.01 |
| 8 | 3.79 | 3.99 | 4.66 | 4.02 |
| 9 | 3.95 | 3.89 | 3.93 | 3.89 |
| 10 | 2.71 | 2.98 | 3.55 | 2.91 |
| 11 | 2.08 | 2.34 | 2.62 | 2.23 |
| 12 | 2.68 | 2.68 | 2.75 | 2.71 |
| 13 | 3.30 | 3.18 | 3.31 | 3.31 |
| 14 | 3.98 | 3.93 | 4.13 | 4.03 |
| 15 | 4.46 | 4.21 | 4.55 | 4.49 |
| 16 | 4.97 | 4.58 | 4.92 | 5.01 |
| 17 | 5.56 | 5.09 | 5.12 | 5.50 |
| 18 | 6.23 | 5.88 | 5.41 | 6.03 |
| 19 | 6.60 | 6.19 | 4.81 | 6.13 |
