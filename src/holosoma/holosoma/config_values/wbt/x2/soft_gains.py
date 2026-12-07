"""AgiBot X2 Ultra with BeyondMimic-style PD gains and the vendor motor sheet's armature.

A variant of ``robot.x2_ultra_29dof`` for retraining; that config and every preset built on it are
unchanged. Only joint armature, PD gains and the MJCF file differ. Effort and velocity limits, joint
friction, default pose and the joint order are the base config's.

Armature
    Joint-side armature = rotor inertia x gear ratio^2 from the AgiBot motor sheet of 2026-08-23, as
    recorded in meetsitaram/GR00T-WholeBodyControl-X2 ``gear_sonic/config/robot_plant/x2_ultra.yaml``.
    The base config takes armature from x2_lab's 2026-10-16 identification, which resolved one group
    only (hip yaw: 0.023-0.029, the sheet gives 0.0291). For the 24 / 36 Nm motors that fit returned
    armature <= 0 and 0.003 was a provisional upper bound; waist pitch / roll were not measured.
    Wrist pitch / roll are on neither source and keep the base estimate.

PD gains
    kp = armature * w_n^2, kd = 2 * zeta * armature * w_n with w_n = 2*pi*10 rad/s and zeta = 2, the rule
    the G1 and K1 configs use. Two groups do not follow it and take the gains of the vendor motion
    controller instead (STAND_DEFAULT, as recorded in the same repository's
    ``gear_sonic_deploy/configs/real_deploy_tuning/expressive.yaml``):

    - Waist pitch / roll, kp 40 / kd 5. The rule assumes the joint moves about its armature; here it
      carries the upper body (about 1.3 / 1.8 kg m^2, 430 / 580 times the armature) and the rule's
      12.4 / 0.79 leaves a damping ratio of about 0.1 on that load.
    - Ankle roll, kp 30 / kd 2. FastSAC keeps the PD target inside the joint range, so the joint can
      ask at most kp * range: 3.2 Nm with the rule's 12.4 over +-0.262 rad, 7.9 Nm with 30 (the G1
      config reaches 7.5 Nm the same way).

    Waist pitch has the same bound: 12.6 Nm at kp 40 over +-0.314 rad, against a 24 Nm motor.
"""

from __future__ import annotations

import math
from dataclasses import replace

from holosoma.config_values import robot

_BASE = robot.x2_ultra_29dof

_NATURAL_FREQ = 10.0 * 2.0 * math.pi
_DAMPING_RATIO = 2.0

# Motor sheet: rotor inertia [kg m^2] x gear ratio^2.
_ARMATURE_PF90 = 6.06e-5 * 21.90582**2  # 0.029080: hips, knees, waist yaw
_ARMATURE_PF70 = 2.21e-5 * 20.0**2  # 0.008840: ankle pitch, shoulder pitch / roll
_ARMATURE_PF52 = 8.3e-6 * 19.42856**2  # 0.003133: ankle roll, shoulder yaw, elbow, wrist yaw, waist pitch / roll

# Gain-table key (a substring of the dof name, as in the base config) -> motor sheet armature.
_SHEET_ARMATURE = {
    "hip_pitch": _ARMATURE_PF90,
    "hip_roll": _ARMATURE_PF90,
    "hip_yaw": _ARMATURE_PF90,
    "knee": _ARMATURE_PF90,
    "waist_yaw": _ARMATURE_PF90,
    "ankle_pitch": _ARMATURE_PF70,
    "shoulder_pitch": _ARMATURE_PF70,
    "shoulder_roll": _ARMATURE_PF70,
    "ankle_roll": _ARMATURE_PF52,
    "shoulder_yaw": _ARMATURE_PF52,
    "elbow": _ARMATURE_PF52,
    "wrist_yaw": _ARMATURE_PF52,
    "waist_pitch": _ARMATURE_PF52,
    "waist_roll": _ARMATURE_PF52,
}

# Vendor motion controller gains (kp [N m / rad], kd [N m s / rad]) for the groups the rule does not fit.
_VENDOR_GAINS = {
    "ankle_roll": (30.0, 2.0),
    "waist_pitch": (40.0, 5.0),
    "waist_roll": (40.0, 5.0),
}


def _gain_key(dof_name: str) -> str:
    keys = [key for key in _BASE.control.stiffness if key in dof_name]
    if len(keys) != 1:
        raise ValueError(f"{dof_name}: expected one gain-table key, found {keys}")
    return keys[0]


def _armature(dof_index: int, dof_name: str) -> float:
    return _SHEET_ARMATURE.get(_gain_key(dof_name), _BASE.dof_armature_list[dof_index])


def _gains(key: str) -> tuple[float, float]:
    if key in _VENDOR_GAINS:
        return _VENDOR_GAINS[key]
    if key in _SHEET_ARMATURE:
        armature = _SHEET_ARMATURE[key]
        return armature * _NATURAL_FREQ**2, 2.0 * _DAMPING_RATIO * armature * _NATURAL_FREQ
    return _BASE.control.stiffness[key], _BASE.control.damping[key]  # wrist pitch / roll: no data


X2_SOFT_GAINS_XML = "x2/x2_ultra_29dof_soft_gains.xml"
"""The base MJCF with this config's armature (``scripts/build_x2_soft_gains_mjcf.py``)."""

x2_ultra_29dof_soft_gains = replace(
    _BASE,
    dof_armature_list=[_armature(i, name) for i, name in enumerate(_BASE.dof_names)],
    control=replace(
        _BASE.control,
        stiffness={key: _gains(key)[0] for key in _BASE.control.stiffness},
        damping={key: _gains(key)[1] for key in _BASE.control.damping},
    ),
    asset=replace(_BASE.asset, xml_file=X2_SOFT_GAINS_XML),
)

__all__ = ["X2_SOFT_GAINS_XML", "x2_ultra_29dof_soft_gains"]
