kp, kd = 40.0, 5.0
P, R = 0.314, 0.488
soft = 0.9 * P
print("pitch static max at soft limit", kp * (soft + P))
print("pitch static max at sim stop", kp * (2 * P))
print("pitch static max, kp*1.1 + bias 0.025", 1.1 * kp * (2 * P + 0.025))
print("pitch static max on real stop 0.349 (GR00T-X2 hand-measured)", kp * (P + 0.349))
print("roll static max", kp * 2 * R, " real stop 0.5236:", kp * (R + 0.5236))
print("qd needed for |tau|>48 at stop", (48 - kp * 2 * P) / kd)
print("qd needed for |tau|>24 at q=0 (target at far bound)", (24 - kp * P) / kd)
load = 41.66
print("kp needed to hold", load, "at soft limit w/ target -0.314:", load / (soft + P))
print("target needed with kp40:", soft - load / kp)
print("G1 waist pitch PD envelope: stop", 28.501 * 1.04, " soft", 28.501 * (0.468 + 0.52))
print("old x2_lab kp200 envelope", 200 * 2 * P)
print("cap24 margin at kp*0.9:", 0.9 * kp * (soft + P), "vs load 22.9")
print("cap22/cap20 at kp*0.9: load 20.9 / 18.9 vs", 0.9 * kp * (soft + P))
