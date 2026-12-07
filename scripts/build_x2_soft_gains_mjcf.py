"""Write the X2 Ultra MJCF of the soft-gain robot variant.

The file is the base ``x2/x2_ultra_29dof.xml`` with each joint's ``armature`` replaced by the value of
``x2_ultra_29dof_soft_gains``; nothing else in it changes. MuJoCo reads armature from the MJCF, IsaacSim
from the robot config, so the two stay equal only if this file is rebuilt after the config changes.

Usage:
    python scripts/build_x2_soft_gains_mjcf.py [--check]

``--check`` writes nothing and fails if the file on disk differs from what would be written.
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

from holosoma.config_values import robot
from holosoma.config_values.wbt.x2.soft_gains import x2_ultra_29dof_soft_gains

ROBOT_DIR = Path(__file__).resolve().parents[1] / "src/holosoma/holosoma/data/robots"

_JOINT = re.compile(r'(<joint name="(?P<name>[^"]+)"[^>]*?\barmature=")(?P<value>[^"]+)(")')


def build() -> str:
    base, variant = robot.x2_ultra_29dof, x2_ultra_29dof_soft_gains
    armature = dict(zip(variant.dof_names, variant.dof_armature_list))
    text = (ROBOT_DIR / base.asset.xml_file).read_text()
    seen: list[str] = []

    def replace_armature(match: re.Match) -> str:
        name = match.group("name")
        seen.append(name)
        return f"{match.group(1)}{armature[name]:.6g}{match.group(4)}"

    text = _JOINT.sub(replace_armature, text)
    if seen != list(variant.dof_names):
        raise SystemExit(f"joints with armature in the base MJCF do not match the robot config: {seen}")
    return text


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--check", action="store_true", help="fail if the file on disk is out of date")
    args = parser.parse_args()

    target = ROBOT_DIR / x2_ultra_29dof_soft_gains.asset.xml_file
    text = build()
    if args.check:
        if not target.is_file() or target.read_text() != text:
            print(f"{target} is out of date; run this script without --check")
            return 1
        print(f"{target} is up to date")
        return 0
    target.write_text(text)
    print(f"wrote {target}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
