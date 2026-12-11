## 1. Teacher at the end of the run (late 30 %)

| motion | robot | late episodes | full-clip survival (full / started before the clip) | motion-end % of late episodes | mean episode length |
|---|---|---|---|---|---|
| largebox | G1 | 4,179 | 12.7 % (186 / 1463) | 44.2 | 182 |
| largebox | X2 | 3,347 | 33.1 % (393 / 1189) | 58.8 | 226 |
| kick2 | G1 | 3,172 | 25.7 % (268 / 1042) | 56.6 | 240 |
| kick2 | X2 | 3,649 | 15.5 % (192 / 1236) | 48.2 | 205 |
| dance1 | G1 | 2,737 | 63.0 % (617 / 980) | 75.7 | 280 |
| dance1 | X2 | 2,760 | 63.2 % (638 / 1010) | 77.2 | 279 |

## 2. Where the late teacher fails

| motion | robot | segment hazard | segment hazard | segment hazard | lowest phase-bin pass % (bin) | product of the 20 bin pass rates | mean abs bin difference to G1 |
|---|---|---|---|---|---|---|---|
| largebox | G1 | stoop 1 (0-104): 32.2 % | carry (105-209): 41.0 % | stoop 2 (210-324): 49.6 % | 75 (13) | 19.0 % | 0.0 |
| largebox | X2 | stoop 1 (0-104): 14.3 % | carry (105-209): 33.0 % | stoop 2 (210-324): 24.4 % | 90 (10) | 40.1 % | 3.5 |
| kick2 | G1 | kick 1 (80-145): 21.2 % | kick 2 (200-245): 31.1 % |  | 77 (11) | 33.4 % | 0.0 |
| kick2 | X2 | kick 1 (80-145): 39.0 % | kick 2 (200-245): 31.3 % |  | 67 (7) | 20.3 % | 2.3 |
| dance1 | G1 | first half (0-199): 11.4 % | second half (200-399): 26.3 % |  | 91 (19) | 69.2 % | 0.0 |
| dance1 | X2 | first half (0-199): 11.5 % | second half (200-399): 23.9 % |  | 92 (19) | 71.4 % | 0.4 |

Late pass % per phase bin (20 bins over the motion timeline, prepend included):

| motion | robot | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 | 12 | 13 | 14 | 15 | 16 | 17 | 18 | 19 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| largebox | G1 | 100 | 99 | 99 | 98 | 87 | 84 | 95 | 96 | 94 | 87 | 88 | 87 | 85 | 75 | 88 | 95 | 96 | 97 | 98 | 96 |
| largebox | X2 | 100 | 100 | 100 | 99 | 96 | 96 | 96 | 96 | 93 | 91 | 90 | 92 | 92 | 92 | 96 | 96 | 97 | 97 | 97 | 97 |
| kick2 | G1 | 100 | 100 | 100 | 99 | 99 | 98 | 96 | 84 | 91 | 94 | 84 | 77 | 95 | 97 | 97 | 97 | 96 | 98 | 98 | 97 |
| kick2 | X2 | 100 | 100 | 100 | 99 | 99 | 98 | 93 | 67 | 82 | 86 | 81 | 78 | 94 | 97 | 96 | 97 | 96 | 98 | 98 | 97 |
| dance1 | G1 | 100 | 100 | 100 | 100 | 99 | 99 | 98 | 99 | 99 | 99 | 99 | 99 | 98 | 98 | 98 | 98 | 98 | 97 | 97 | 91 |
| dance1 | X2 | 100 | 100 | 100 | 100 | 99 | 99 | 99 | 98 | 99 | 99 | 99 | 98 | 99 | 98 | 97 | 97 | 98 | 97 | 97 | 92 |

## 3. What the data set is made of (whole run)

| motion | robot | transitions | episodes | episode length mean / median | ends: bad tracking / motion end / timeout % | rows from motion-end episodes | rows from full-clip episodes | full-clip episodes | rows in the late 30 % |
|---|---|---|---|---|---|---|---|---|---|
| largebox | G1 | 2,525,605 | 34,914 | 72 / 45 | 81.9 / 18.1 / 0.00 | 24.6 % | 3.7 % | 187 | 30.2 % |
| largebox | X2 | 2,513,701 | 41,428 | 61 / 22 | 85.3 / 14.7 / 0.00 | 32.3 % | 10.0 % | 493 | 30.1 % |
| kick2 | G1 | 2,514,272 | 23,999 | 105 / 61 | 75.4 / 24.6 / 0.00 | 36.7 % | 6.6 % | 284 | 30.3 % |
| kick2 | X2 | 2,513,714 | 33,301 | 75 / 30 | 82.2 / 17.8 / 0.00 | 32.8 % | 4.5 % | 192 | 29.8 % |
| dance1 | G1 | 2,513,562 | 21,376 | 118 / 49 | 75.1 / 24.8 / 0.03 | 45.3 % | 21.1 % | 1097 | 30.5 % |
| dance1 | X2 | 2,514,554 | 33,850 | 74 / 17 | 84.9 / 15.1 / 0.00 | 38.1 % | 17.8 % | 925 | 30.6 % |

Full-clip survival of the episodes ending in each tenth of the run (learning curve, %):

| motion | robot | 0-10 | 10-20 | 20-30 | 30-40 | 40-50 | 50-60 | 60-70 | 70-80 | 80-90 | 90-100 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| largebox | G1 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.1 | 6.5 | 13.8 | 19.5 |
| largebox | X2 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 6.3 | 13.4 | 21.5 | 34.4 | 45.3 |
| kick2 | G1 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 3.3 | 19.3 | 23.1 | 35.8 |
| kick2 | X2 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 4.3 | 17.0 | 28.9 |
| dance1 | G1 | 0.0 | 0.0 | 1.5 | 10.8 | 27.2 | 43.1 | 47.3 | 56.8 | 63.8 | 68.5 |
| dance1 | X2 | 0.0 | 0.0 | 0.0 | 1.2 | 8.2 | 18.3 | 41.1 | 55.2 | 65.8 | 68.3 |

## 4. Tracking error, reward and actions (late 30 %, inside the clip)

| motion | robot | body position error mean, cm (mean / p90) | worst body, cm (p50 / p90) | root position, cm (p50 / p90) | root orientation, rad (p50 / p90) | reward per step | return of a full clip | mean abs action | p99 abs action | actions beyond 1 |
|---|---|---|---|---|---|---|---|---|---|---|
| largebox | G1 | 7.0 / 14.4 | 12.3 / 24.1 | 14.5 / 35.2 | 0.20 / 0.76 | 0.0573 | 30.3 | 0.29 | 1.20 | 2.4 % |
| largebox | X2 | 6.3 / 10.2 | 12.1 / 19.1 | 15.5 / 34.5 | 0.19 / 0.66 | 0.0612 | 31.9 | 0.33 | 1.56 | 5.6 % |
| kick2 | G1 | 4.9 / 7.2 | 11.1 / 17.1 | 16.5 / 35.9 | 0.13 / 0.24 | 0.0685 | 40.6 | 0.29 | 1.15 | 2.1 % |
| kick2 | X2 | 5.3 / 7.8 | 10.8 / 16.5 | 16.1 / 35.8 | 0.14 / 0.28 | 0.0659 | 40.1 | 0.34 | 1.82 | 6.2 % |
| dance1 | G1 | 4.5 / 6.2 | 10.5 / 15.0 | 14.2 / 33.1 | 0.16 / 0.31 | 0.0757 | 37.7 | 0.36 | 1.95 | 7.3 % |
| dance1 | X2 | 6.2 / 9.4 | 12.4 / 18.1 | 13.7 / 30.9 | 0.24 / 0.55 | 0.0713 | 36.2 | 0.37 | 1.97 | 8.5 % |
