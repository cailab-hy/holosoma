"""VAE behaviour model and penalty adaptation factor for EPQ (Yeom et al., NeurIPS 2024).

Mirrors ``rlkit/torch/sac/policies.py::VAEPolicy`` and the penalty code of
``rlkit/torch/sac/epq_trainer.py`` in the official implementation (github.com/hyeon1996/EPQ):

* encoder (s, a) -> 512 -> 512 -> (mean, log_std) of z, log_std clamped to [-4, 15];
* decoder (s, z) -> 512 -> 512 -> raw action, tanh for the action in [-1, 1]; z ~ N(0, I) clipped to
  +-noise_clip when decoding without an encoder;
* loss = mean((decode(s, z) - a)^2) + kl_weight * mean(KL(q(z|s,a) || N(0, I)));
* log beta_hat(a|s) proxy = -sum_d (raw_decode(s) - atanh(a))^2 (``comp_raw_action``), or a logsumexp of
  that over ``logn`` decodes (``logsum``);
* f(s) = mean_a~pi exp(-max(0, log beta_hat(a|s) - tau * rho) / ratio_temp), rho = |A| log 0.5.

All actions here are in the normalised actor coordinate [-1, 1].
"""

from __future__ import annotations

import math

from holosoma.utils.safe_torch_import import F, nn, torch

ATANH_CLAMP = 1.0 - 1e-6


def atanh_clamped(x: torch.Tensor) -> torch.Tensor:
    x = x.clamp(-ATANH_CLAMP, ATANH_CLAMP)
    return 0.5 * (torch.log1p(x) - torch.log1p(-x))


class EPQBehaviorVAE(nn.Module):
    def __init__(self, obs_dim: int, action_dim: int, latent_dim: int | None = None, hidden_dim: int = 512,
                 noise_clip: float = 0.5):
        super().__init__()
        self.latent_dim = int(latent_dim if latent_dim is not None else 2 * obs_dim)
        self.noise_clip = noise_clip
        self.e1 = nn.Linear(obs_dim + action_dim, hidden_dim)
        self.e2 = nn.Linear(hidden_dim, hidden_dim)
        self.mean = nn.Linear(hidden_dim, self.latent_dim)
        self.log_std = nn.Linear(hidden_dim, self.latent_dim)
        self.d1 = nn.Linear(obs_dim + self.latent_dim, hidden_dim)
        self.d2 = nn.Linear(hidden_dim, hidden_dim)
        self.d3 = nn.Linear(hidden_dim, action_dim)

    def forward(self, obs: torch.Tensor, actions: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        h = F.relu(self.e1(torch.cat([obs, actions], dim=-1)))
        h = F.relu(self.e2(h))
        mean = self.mean(h)
        std = self.log_std(h).clamp(-4.0, 15.0).exp()
        z = mean + std * torch.randn_like(std)
        return self.decode(obs, z), mean, std

    def decode_raw(self, obs: torch.Tensor, z: torch.Tensor | None = None) -> torch.Tensor:
        if z is None:
            z = torch.randn(*obs.shape[:-1], self.latent_dim, device=obs.device, dtype=obs.dtype)
            z = z.clamp(-self.noise_clip, self.noise_clip)
        h = F.relu(self.d1(torch.cat([obs, z], dim=-1)))
        h = F.relu(self.d2(h))
        return self.d3(h)

    def decode(self, obs: torch.Tensor, z: torch.Tensor | None = None) -> torch.Tensor:
        return torch.tanh(self.decode_raw(obs, z))

    def loss(self, obs: torch.Tensor, actions: torch.Tensor, kl_weight: float) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        recon, mean, std = self(obs, actions)
        recon_loss = (recon - actions).square().mean()
        kl_loss = (-0.5 * (1.0 + torch.log(std.square()) - mean.square() - std.square())).mean()
        return recon_loss + kl_weight * kl_loss, recon_loss, kl_loss

    @torch.no_grad()
    def log_prob_proxy(self, obs: torch.Tensor, actions: torch.Tensor, logsum: bool = False, logn: int = 1) -> torch.Tensor:
        """log beta_hat proxy for actions [B, R, A] at states obs [B, D] -> [B, R]."""
        batch, repeat, _ = actions.shape
        target = atanh_clamped(actions)
        if not logsum:
            raw = self.decode_raw(obs[:, None, :].expand(batch, repeat, -1))
            return -(raw - target).square().sum(dim=-1)
        raw = self.decode_raw(obs[:, None, None, :].expand(batch, repeat, logn, -1))
        return torch.logsumexp(-(raw - target[:, :, None, :]).square().sum(dim=-1), dim=-1)


def epq_threshold(action_dim: int, tau: float) -> float:
    """tau * rho with rho = log density of Unif([-1, 1]^|A|) = |A| log 0.5 (official ``random_density * tau``)."""
    return tau * action_dim * math.log(0.5)


def penalty_adaptation_factor(log_beta: torch.Tensor, threshold: float, ratio_temp: float) -> torch.Tensor:
    """f(s) = mean_r exp(-max(0, log beta_hat - threshold) / ratio_temp) for log_beta [B, R] -> [B]."""
    return torch.exp(-(log_beta - threshold).clamp(min=0.0) / ratio_temp).mean(dim=-1)


def epq_bracket_weight(is_weight: torch.Tensor, pi_weight: torch.Tensor, clip: float) -> torch.Tensor:
    """Conservative-bracket weight max(w^Q * f, clip) (official ``(is_weight * pi_weight).clamp(tot_weight_clip)``)."""
    return (is_weight * pi_weight).clamp(min=clip)
