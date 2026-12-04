# X2 alpha sweep, seed 1 complete (2026-11-23 17:01)

91k-100k last-10 success %. X2 = seed 1 (kick2 = refB dataset); G1 = mean over seeds (n). Seeds 2-3 running (validation/logs/x2_sweep, since 2026-11-24 validation/logs/offline_queue).

### kick2: X2 seed 1 | G1 mean over seeds (n = seeds)
| method | α=1 X2 / G1 | α=3 X2 / G1 | α=5 X2 / G1 | α=10 X2 / G1 |
| BC | X2 17.7 / G1 13.1 (n5) (no α) | | | |
| IQL | X2 30.8 / G1 51.7 (n5) (no α) | | | |
| CQL | 49.8 / 60.7 (n5) | 0.4 / 51.3 (n5) | 0.0 / 2.7 (n5) | 0.0 / 0.0 (n5) |
| PRe-CQL | 46.8 / 76.7 (n5) | 47.2 / 74.8 (n5) | 38.5 / 63.3 (n5) | 24.1 / 47.7 (n5) |
| Hong-AW CQL | 43.6 / 66.9 (n5) | 0.0 / 0.0 (n5) | 0.0 / 0.0 (n5) | 0.0 / – |
| EPQ | 39.5 / 50.0 (n5) | 13.7 / 54.7 (n5) | 0.0 / 39.2 (n5) | 0.0 / – |
| ACL-QL v2 | 15.9 / 18.8 (n5) | 7.2 / 26.8 (n5) | 3.2 / 10.0 (n5) | 0.1 / – |

### largebox: X2 seed 1 | G1 mean over seeds (n = seeds)
| method | α=1 X2 / G1 | α=3 X2 / G1 | α=5 X2 / G1 | α=10 X2 / G1 |
| BC | X2 22.6 / G1 0.1 (n5) (no α) | | | |
| IQL | X2 65.9 / G1 66.3 (n5) (no α) | | | |
| CQL | 58.1 / 72.2 (n5) | 46.1 / 20.8 (n5) | 9.8 / 0.3 (n5) | 1.1 / 0.1 (n5) |
| PRe-CQL | 80.2 / 72.1 (n5) | 58.0 / 74.5 (n5) | 71.7 / 70.2 (n5) | 63.5 / 43.7 (n5) |
| Hong-AW CQL | 66.9 / 72.3 (n5) | 0.0 / 0.0 (n5) | 0.0 / 0.0 (n5) | 0.0 / – |
| EPQ | 67.7 / 70.1 (n5) | 57.7 / 59.9 (n5) | 26.2 / 1.5 (n5) | 0.6 / – |
| ACL-QL v2 | 41.8 / 19.4 (n5) | 26.6 / 13.3 (n5) | 4.4 / 4.7 (n5) | 0.0 / – |

### dance1: X2 seed 1 | G1 mean over seeds (n = seeds)
| method | α=1 X2 / G1 | α=3 X2 / G1 | α=5 X2 / G1 | α=10 X2 / G1 |
| BC | X2 60.0 / G1 2.0 (n5) (no α) | | | |
| IQL | X2 90.9 / G1 78.9 (n5) (no α) | | | |
| CQL | 88.4 / 91.2 (n5) | 89.9 / 94.7 (n5) | 82.8 / 93.2 (n5) | 72.1 / – |
| PRe-CQL | 91.6 / 97.3 (n5) | 94.5 / 97.5 (n5) | 89.3 / 97.1 (n5) | 89.5 / – |
| Hong-AW CQL | 89.3 / 95.9 (n5) | 86.2 / 94.7 (n5) | 81.4 / 93.5 (n5) | 80.3 / – |
| EPQ | 90.5 / 84.0 (n5) | 92.5 / 95.4 (n5) | 88.8 / 95.3 (n5) | 81.8 / – |
| ACL-QL v2 | 76.0 / 52.5 (n5) | 85.2 / 84.0 (n5) | 65.9 / 72.1 (n5) | 44.7 / – |

X2 runs with more than one seed so far: []

[exited with code 0]
