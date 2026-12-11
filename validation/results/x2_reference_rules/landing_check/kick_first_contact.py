#!/usr/bin/env python3
"""kick2: the two kick landings by the first touchdown of every complete env (numpy only).

analyze_landing.py groups all touchdowns of a foot by clip frame, so a foot that bounces and touches again counts
twice and the slow second contact pulls the medians down. Here, per rollout and per kick, only the first touchdown of
the kicking foot inside the landing window counts (kick 1: left foot, clip frames 118-150; kick 2: right foot, 225-262),
one per env that completes the clip.

usage: python kick_first_contact.py OUT.md LANDING.json [LANDING.json ...]     (the landing.json files of analyze_landing.py;
       a rollout that appears in several files is taken from the last one)
"""
import json
import sys

import numpy as np

KICKS = (("킥1 (왼발)", "L", 118, 150), ("킥2 (오른발)", "R", 225, 262))


def rows(entry):
    ok = set(entry["complete_envs"])
    out = []
    for label, side, f0, f1 in KICKS:
        first = {}
        for ev in sorted(entry["events"], key=lambda e: e["frame"]):
            if ev["side"] == side and f0 <= ev["frame"] <= f1 and ev["env"] in ok and ev["env"] not in first:
                first[ev["env"]] = ev
        ev = list(first.values())
        if not ev:
            continue
        g = lambda k: np.array([e[k] for e in ev])  # noqa: E731
        q = lambda v: f"{np.median(v):.2f} ({np.quantile(v, .1):.2f}~{np.quantile(v, .9):.2f})"  # noqa: E731
        q1 = lambda v: f"{np.median(v):.1f} ({np.quantile(v, .1):.1f}~{np.quantile(v, .9):.1f})"  # noqa: E731
        q0 = lambda v: f"{np.median(v):.0f} ({np.quantile(v, .1):.0f}~{np.quantile(v, .9):.0f})"  # noqa: E731
        both = (g("tilt") <= 5.0) & (g("last10_peak") <= 0.5)
        out.append(f"| {entry['name']} | {label} | {len(ev)} / {len(ok)} | {np.median(g('frame')):.0f} | {q(g('vz'))} | {q0(g('tilt'))} | "
                   f"{np.median(g('pitch')):.0f} / {np.median(g('roll')):.0f} | {q1(g('peak_bw'))} | {q1(100 * g('slide'))} | "
                   f"{100 * np.mean(g('tilt') <= 5.0):.0f} % | {100 * np.mean(g('vz') <= 0.5):.0f} % | {100 * np.mean(both):.0f} % |")
    return out


def main():
    out_md, files = sys.argv[1], sys.argv[2:]
    entries = {}
    for f in files:
        for e in json.load(open(f)):
            entries[e["name"]] = e
    lines = ["| teacher | 착지 | 첫 접지 env / 완주 env | 접지 프레임 | 수직 속도 m/s | 기울기 ° | pitch / roll ° | 최대 접촉력 (체중 배수) | 착지 후 미끄러짐 cm | "
             "평평(5° 이하) | 느림(0.5 m/s 이하) | 목표 둘 다 (±5°, 마지막 10 cm 0.5 m/s 이하) |", "|" + "---|" * 12]
    for e in entries.values():
        lines += rows(e)
    lines += ["", "값은 중앙값 (p10~p90). 완주한 env마다 해당 발의 첫 접지 하나만 센다 (킥1: 왼발, 클립 프레임 118~150; 킥2: 오른발, 225~262).",
              "pitch는 발끝이 내려간 쪽이 +, 수직 속도는 접지 직전 5 ms의 값이다. `analyze_landing.py`의 표는 같은 프레임 묶음의 접지를 모두 세므로 튄 뒤의 재접지가 섞인다."]
    open(out_md, "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
