"""Pairwise z-tests in window B, strict full runs, per-start-0 failure probability by segment, takeoff timing."""
import json, numpy as np
C = '/tmp/claude-1000/-home-cai-holosoma/524fae50-0638-4dc8-81f4-c44c7b4cab88/scratchpad/g1matched_verify/outcomes/cache/'
res = json.load(open(C + '../outcomes.json'))
def z2(k1, n1, k2, n2):
    p = (k1 + k2) / (n1 + n2); return (k1 / n1 - k2 / n2) / np.sqrt(p * (1 - p) * (1 / n1 + 1 / n2))
g = res['GM']['B']
for t in ['BASE', 'W48', 'G1', 'CAP', 'THX']:
    o = res[t]['B']
    print(f"GM vs {t:4s}: full {g['full_pct']:.1f} vs {o['full_pct']:.1f} z {z2(g['full'], g['s0'], o['full'], o['s0']):+.2f} | last 500 (9000-9399) "
          f"{res['GM']['bins'][-1]['full_pct']:.1f} ({res['GM']['bins'][-1]['full']}/{res['GM']['bins'][-1]['s0']}) vs {res[t]['bins'][-1]['full_pct']:.1f} ({res[t]['bins'][-1]['full']}/{res[t]['bins'][-1]['s0']}) "
          f"z {z2(res['GM']['bins'][-1]['full'], res['GM']['bins'][-1]['s0'], max(res[t]['bins'][-1]['full'], 0), res[t]['bins'][-1]['s0']) if res[t]['bins'][-1]['full'] + res['GM']['bins'][-1]['full'] else float('nan'):+.2f}")
print('\nshare of start-0 episodes (B) that terminate (bad tracking) in each segment, % of start-0 episodes:')
for t in ['GM', 'BASE', 'W48', 'G1', 'CAP', 'THX']:
    n = res[t]['B']['s0']; f = res[t]['fail_s0']
    print(f"{t:4s} n {n:5d} | " + ' '.join(f"{s} {100*v/n:4.1f}" for s, v in f.items()) + f" | total bt {100*sum(f.values())/n:.1f}")
print('\nfirst start-0 full run at gs:', {t: res[t]['first_full_gs'] for t in res})
for t in ['GM', 'W48', 'G1', 'CAP', 'THX', 'BASE']:
    dec = res[t]['dec']; tk = next((k for k, s in enumerate(dec) if s['full_pct'] >= 10), None)
    print(f"{t:4s}: first decile with P(full|s0) >= 10%: d{tk}; rise1 hazard by decile " + ' '.join(f"{s['haz'][2]:.2f}" for s in dec))
