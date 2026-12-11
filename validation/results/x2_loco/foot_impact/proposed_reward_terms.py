"""Candidate impact-reducing reward terms for holosoma loco (sketch, not in the repo)."""
from __future__ import annotations
import torch
from holosoma.managers.reward.base import RewardTermBase


def penalty_feet_landing_vel(env, band_height: float = 0.05, vel_deadzone: float = 0.2) -> torch.Tensor:
    """Downward sole speed while the sole is near the ground: sum_f w(h_f) * max(-vz_f - v0, 0)^2,
    w(h) = clip(1 - h / band_height, 0, 1). h: terrain-relative height of foot_contact_point (ray cast)."""
    h = env.terrain_manager.get_state("locomotion_terrain").feet_heights  # [E, 2]
    vz = env.simulator._rigid_body_vel[:, env.feet_height_indices, 2]  # [E, 2] world z, m/s
    w = torch.clamp(1.0 - h / band_height, min=0.0, max=1.0)
    down = torch.clamp(-vz - vel_deadzone, min=0.0)
    return torch.sum(w * torch.square(down), dim=1)


def penalty_feet_contact_force(
    env, force_threshold_bw: float = 1.5, nominal_mass: float = 44.0, max_excess: float = 1500.0
) -> torch.Tensor:
    """Per-foot max vertical contact force over the kept physics substeps above k*BW (N), capped."""
    fz = env.simulator.contact_forces_history[:, :, env.feet_indices, 2].abs()  # [E, H, 2], newest first
    fmax = fz.amax(dim=1)  # [E, 2]
    thr = force_threshold_bw * nominal_mass * 9.81
    return torch.sum(torch.clamp(fmax - thr, min=0.0, max=max_excess), dim=1)


class PenaltyFeetImpactVel(RewardTermBase):
    """Walk-these-ways feet_impact_vel: squared downward sole speed of the previous control step, charged on the
    step where a foot first makes contact (max |Fz| over the kept substeps > contact_threshold)."""

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        n = len(env.feet_indices)
        self.prev_vz = torch.zeros(env.num_envs, n, device=env.device)
        self.prev_contact = torch.ones(env.num_envs, n, dtype=torch.bool, device=env.device)

    def reset(self, env_ids=None):
        idx = slice(None) if env_ids is None else env_ids
        self.prev_vz[idx] = 0.0
        self.prev_contact[idx] = True

    def __call__(self, env, contact_threshold: float = 20.0, vel_deadzone: float = 0.1) -> torch.Tensor:
        fz = env.simulator.contact_forces_history[:, :, env.feet_indices, 2].abs().amax(dim=1)  # [E, 2]
        contact = fz > contact_threshold
        first = contact & ~self.prev_contact
        cost = torch.square(torch.clamp(-self.prev_vz - vel_deadzone, min=0.0)) * first
        self.prev_vz = env.simulator._rigid_body_vel[:, env.feet_height_indices, 2].clone()
        self.prev_contact = contact
        return torch.sum(cost, dim=1)


def _swing_reference(phi, gait_freq, swing_height: float, stance_ratio: float):
    """Foot height / vertical speed reference with a stance plateau centred on x = 0 (phase = +-pi).
    x = (phi + pi) / 2pi; stance for x < r/2 or x >= 1 - r/2; swing = smoothstep up then down, zero speed at
    lift-off, apex and touchdown."""
    x = (phi + torch.pi) / (2 * torch.pi)
    lo = 0.5 * stance_ratio
    span = 1.0 - stance_ratio
    s = torch.clamp((x - lo) / span, 0.0, 1.0)
    up = s <= 0.5
    u = torch.where(up, 2 * s, 2 * s - 1)
    b = 3 * u**2 - 2 * u**3
    db = 6 * u * (1 - u)
    in_swing = (x >= lo) & (x < 1.0 - lo)
    rz = torch.where(up, swing_height * b, swing_height * (1 - b))
    rvz = torch.where(up, 2 * swing_height * db, -2 * swing_height * db) * gait_freq / span
    zero = torch.zeros_like(rz)
    return torch.where(in_swing, rz, zero), torch.where(in_swing, rvz, zero)


def feet_phase_stance(
    env, swing_height: float = 0.09, stance_ratio: float = 0.55, tracking_sigma: float = 0.008,
    vel_weight: float = 0.01,
) -> torch.Tensor:
    """feet_phase with a stance plateau and a vertical-speed term (zero target speed at touchdown)."""
    gait = env.command_manager.get_state("locomotion_gait")
    h = env.terrain_manager.get_state("locomotion_terrain").feet_heights  # [E, 2]
    vz = env.simulator._rigid_body_vel[:, env.feet_height_indices, 2]
    rz, rvz = _swing_reference(gait.phase, gait.gait_freq, swing_height, stance_ratio)  # gait_freq [E, 1]
    err = torch.square(h - rz) + vel_weight * torch.square(vz - rvz)
    return torch.exp(-err.sum(dim=1) / tracking_sigma)
