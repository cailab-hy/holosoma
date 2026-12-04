"""EPQ: Exclusively Penalized Q-learning (Yeom et al., NeurIPS 2024) on top of the scalar CQL trainer.

Re-implementation of the official ``rlkit/torch/sac/epq_trainer.py`` (github.com/hyeon1996/EPQ):

    log beta_hat(a|s)  VAE behaviour proxy  -sum_d (raw_decode(s) - atanh(a))^2           (epq_vae.py)
    f(s)               mean_{a~pi} exp(-max(0, log beta_hat(a|s) - tau * |A| log 0.5) / ratio_temp)
    w^Q(s, a)          prioritized-dataset IS weight, softmax of G/zeta over the state's NN cluster
                       (precomputed: scripts/epq_precompute_is_weight.py -> <h5>.epq_is_weight.npz)
    L_Q = mean(max(c_min, w^Q) * (Q - B^pi Q)^2)  +  alpha * mean(max(w^Q * f, clip) * (LSE_a Q - Q(s, a_D)))

Everything else is CQLAgent: the same CQL(H) importance-sampled log-sum-exp (random / current-policy /
next-policy actions), twin critics, SAC actor with entropy tuning, targets and alpha. The VAE is behaviour-
cloned before training (``epq_vae_pretrain_steps``) and, as in the official trainer, keeps being updated on
every training batch. ``epq_use_prioritized_dataset=False`` gives the paper's EPQ (w/o PD) ablation.

Watch ``epq/frac_above_threshold`` and ``epq/pi_weight_mean``: if every policy action clears the threshold,
f -> 0 and the bracket sits at ``epq_tot_weight_clip`` (effective alpha = cql_weight * clip).
"""

from __future__ import annotations

import hashlib

import h5py
import numpy as np
from loguru import logger

from holosoma.agents.cql.cql_agent import CQLAgent
from holosoma.agents.epq.epq_vae import (
    EPQBehaviorVAE,
    epq_bracket_weight,
    epq_threshold,
    penalty_adaptation_factor,
)
from holosoma.config_types.algo import EPQConfig
from holosoma.envs.base_task.base_task import BaseTask
from holosoma.utils.safe_torch_import import TensorDict, optim, torch


class EPQAgent(CQLAgent):
    """Scalar CQL with EPQ's exclusive penalty and prioritized-dataset Bellman weighting."""

    config: EPQConfig

    def __init__(self, env: BaseTask, config: EPQConfig, device: str, log_dir: str,
                 multi_gpu_cfg: dict | None = None):
        self.epq_vae: EPQBehaviorVAE | None = None
        self.epq_vae_optimizer: optim.Optimizer | None = None
        self._epq_is_weight_table: torch.Tensor | None = None
        self._epq_batch_is_weight: torch.Tensor | None = None
        self._epq_last_dataset_index: torch.Tensor | None = None
        self._epq_last_metrics: dict[str, torch.Tensor] = {}
        self._epq_threshold = 0.0
        super().__init__(env, config, device, log_dir, multi_gpu_cfg)

    # ------------------------------------------------------------------ setup
    def setup(self) -> None:
        super().setup()
        cfg = self.config
        action_dim = int(self.env.robot_config.actions_dim)
        self._epq_threshold = epq_threshold(action_dim, cfg.epq_tau)

        if cfg.epq_use_prioritized_dataset:
            path = cfg.epq_is_weight_path or f"{self._offline_dataset_path}.epq_is_weight.npz"
            with np.load(path, allow_pickle=False) as sidecar:
                weight = self._validated_is_weight(sidecar, path)
                meta = {k: sidecar[k].item() for k in ("epsilon", "zeta", "n_neighbors", "radius") if k in sidecar}
            self._epq_is_weight_table = torch.as_tensor(weight, dtype=torch.float32, device=self.device)
            logger.info(
                f"[EPQ] IS weights from '{path}': {meta}, mean={weight.mean():.4f}, "
                f"frac(w<c_min={cfg.epq_c_min})={(weight < cfg.epq_c_min).mean():.3f}"
            )
        else:
            logger.info("[EPQ] prioritized dataset disabled (EPQ w/o PD): w^Q = 1")
        self._install_epq_index_capture()

        self.epq_vae = EPQBehaviorVAE(self.actor_obs_dim, action_dim, hidden_dim=cfg.epq_vae_hidden_dim).to(self.device)
        self.epq_vae_optimizer = optim.Adam(self.epq_vae.parameters(), lr=cfg.epq_vae_learning_rate)
        self._pretrain_vae()
        logger.info(
            f"[EPQ] threshold tau*|A|*log(0.5) = {cfg.epq_tau} * {action_dim} * log 0.5 = {self._epq_threshold:.3f}, "
            f"ratio_temp={cfg.epq_ratio_temp}, c_min={cfg.epq_c_min}, clip={cfg.epq_tot_weight_clip}, "
            f"logsum={cfg.epq_logsum} (logn={cfg.epq_logn}), alpha(cql_weight)={cfg.cql_weight}"
        )

    def _validated_is_weight(self, sidecar, path: str) -> np.ndarray:
        missing = [k for k in ("is_weight", "n", "rhash") if k not in sidecar]
        if missing:
            raise ValueError(f"EPQ sidecar '{path}' is missing keys {missing}")
        weight = np.asarray(sidecar["is_weight"], dtype=np.float32).reshape(-1)
        if int(sidecar["n"]) != self._offline_num_samples or weight.shape != (self._offline_num_samples,):
            raise ValueError(
                f"EPQ sidecar/H5 size mismatch: sidecar n={int(sidecar['n'])}, dataset has {self._offline_num_samples} rows"
            )
        stored, actual = str(np.asarray(sidecar["rhash"]).item()), self._h5_reward_fingerprint(self._offline_dataset_path)
        if stored != actual:
            raise ValueError(f"EPQ sidecar '{path}' was built for another dataset (rhash {stored} != {actual})")
        if not np.isfinite(weight).all() or weight.min() < 0.0:
            raise ValueError(f"EPQ sidecar '{path}' weights must be finite and non-negative")
        return weight

    @staticmethod
    def _h5_reward_fingerprint(h5_path) -> str:
        """Same reward fingerprint as the other sidecar scripts (first/last 1000 rewards)."""
        with h5py.File(h5_path, "r") as h5_file:
            rewards = h5_file["rewards" if "rewards" in h5_file else "reward"]
            num_rows = int(h5_file.attrs.get("num_samples", rewards.shape[0]))
            first = np.asarray(rewards[: min(1000, num_rows)], dtype=np.float64).reshape(-1)
            last = np.asarray(rewards[max(0, num_rows - 1000): num_rows], dtype=np.float64).reshape(-1)
        return hashlib.sha256(np.ascontiguousarray(first).tobytes() + np.ascontiguousarray(last).tobytes()).hexdigest()[:16]

    def _install_epq_index_capture(self) -> None:
        sampler = self._offline_gpu_cache if self._offline_gpu_cache is not None else self._offline_shuffle_buffer
        if sampler is None:
            raise RuntimeError("EPQ requires an offline sampler.")
        original_sample = sampler.sample

        def sample_with_index(batch_size: int):
            batch = original_sample(batch_size=batch_size)
            if "dataset_index" not in batch:
                raise RuntimeError("Offline sampler batch has no 'dataset_index'; EPQ cannot map IS weights.")
            self._epq_last_dataset_index = batch["dataset_index"]
            return batch

        sampler.sample = sample_with_index  # type: ignore[method-assign]

    def _sample_offline_batch(self, batch_size: int, normalize_obs, normalize_critic_obs) -> TensorDict:
        data = super()._sample_offline_batch(batch_size, normalize_obs, normalize_critic_obs)
        effective = int(data.batch_size[0])
        if self._epq_is_weight_table is None:
            weight = torch.ones(effective, device=self.device)
        else:
            assert self._epq_last_dataset_index is not None
            weight = self._epq_is_weight_table[self._epq_last_dataset_index.to(self.device, torch.long)]
            if effective != weight.shape[0]:
                # Symmetry augmentation repeats the sampled transitions num_aug times.
                if effective % weight.shape[0] != 0:
                    raise RuntimeError("Cannot align EPQ IS weights with the augmented batch")
                weight = weight.repeat(effective // weight.shape[0])
        self._epq_batch_is_weight = weight
        data["epq_is_weight"] = weight
        return data

    # ------------------------------------------------------------------ behaviour model
    def _normalized_actions(self, actions: torch.Tensor) -> torch.Tensor:
        """Env-scaled actor/dataset actions -> the normalised actor coordinate in [-1, 1]."""
        scale = self.actor.action_scale.to(device=actions.device, dtype=actions.dtype).clamp_min(1e-6)
        bias = self.actor.action_bias.to(device=actions.device, dtype=actions.dtype)
        return ((actions - bias) / scale).clamp(-1.0, 1.0)

    def _vae_step(self, observations: torch.Tensor, actions: torch.Tensor) -> dict[str, torch.Tensor]:
        assert self.epq_vae is not None and self.epq_vae_optimizer is not None
        loss, recon, kl = self.epq_vae.loss(observations, self._normalized_actions(actions), self.config.epq_vae_kl_weight)
        self.epq_vae_optimizer.zero_grad(set_to_none=True)
        loss.backward()
        self.epq_vae_optimizer.step()
        return {"epq/vae_loss": loss.detach(), "epq/vae_recon_loss": recon.detach(), "epq/vae_kl_loss": kl.detach()}

    def _pretrain_vae(self) -> None:
        steps = int(self.config.epq_vae_pretrain_steps)
        if steps <= 0:
            logger.warning("[EPQ] VAE pretraining disabled; the behaviour model starts untrained.")
            return
        logger.info(f"[EPQ] VAE behaviour-cloning pretrain: steps={steps}")
        metrics: dict[str, torch.Tensor] = {}
        for step in range(steps):
            data = self._sample_offline_batch(self.config.batch_size, self.obs_normalizer, self.critic_obs_normalizer)
            metrics = self._vae_step(data["observations"], self._to_critic_actions(data["actions"]))
            if (step + 1) % max(steps // 10, 1) == 0:
                logger.info(f"[EPQ] VAE pretrain {step + 1}/{steps}: loss={float(metrics['epq/vae_loss']):.5f}")
        self._epq_last_metrics.update({f"{k}_pretrain_final": v for k, v in metrics.items()})

    # ------------------------------------------------------------------ CQL hooks
    def _bellman_sample_weight(self, reference: torch.Tensor) -> torch.Tensor | None:
        if self._epq_is_weight_table is None:
            return None
        assert self._epq_batch_is_weight is not None
        weight = self._epq_batch_is_weight.to(device=reference.device, dtype=reference.dtype).clamp(min=self.config.epq_c_min)
        if weight.shape != reference.shape:
            raise RuntimeError(f"EPQ Bellman weight/loss shape mismatch: {tuple(weight.shape)} vs {tuple(reference.shape)}")
        return weight

    def _build_sampled_conservative_losses(
        self,
        data: TensorDict,
        dataset_actions: torch.Tensor,
        q1_data: torch.Tensor,
        q2_data: torch.Tensor,
        q1_lse: torch.Tensor,
        q2_lse: torch.Tensor,
        q1_rand: torch.Tensor,
        q2_rand: torch.Tensor,
        q1_curr: torch.Tensor,
        q2_curr: torch.Tensor,
        q1_next: torch.Tensor,
        q2_next: torch.Tensor,
        curr_actions: torch.Tensor,
        curr_logp: torch.Tensor,
        random_density: torch.Tensor | float,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        assert self.epq_vae is not None and self._epq_batch_is_weight is not None
        cfg = self.config
        cql1, cql2 = self._build_cql_per_sample_losses(q1_lse, q2_lse, q1_data, q2_data)
        batch_size = dataset_actions.shape[0]
        num_repeat = curr_actions.shape[0] // batch_size
        with torch.no_grad():
            policy_actions = self._normalized_actions(curr_actions).view(batch_size, num_repeat, -1)
            log_beta = self.epq_vae.log_prob_proxy(
                data["observations"], policy_actions, logsum=cfg.epq_logsum, logn=cfg.epq_logn
            )
            pi_weight = penalty_adaptation_factor(log_beta, self._epq_threshold, cfg.epq_ratio_temp)
            is_weight = self._epq_batch_is_weight.view(-1).to(pi_weight.dtype)
            bracket_weight = epq_bracket_weight(is_weight, pi_weight, cfg.epq_tot_weight_clip)
        if bracket_weight.shape != cql1.shape:
            raise RuntimeError(f"EPQ bracket weight/loss shape mismatch: {tuple(bracket_weight.shape)} vs {tuple(cql1.shape)}")
        w = bracket_weight.to(cql1.dtype)

        lb = log_beta.float()
        self._epq_last_metrics.update({
            "epq/log_beta_mean": lb.mean(),
            "epq/log_beta_p50": lb.median(),
            "epq/threshold": torch.as_tensor(self._epq_threshold, device=self.device),
            "epq/frac_above_threshold": (lb > self._epq_threshold).float().mean(),
            "epq/pi_weight_mean": pi_weight.mean(),
            "epq/pi_weight_min": pi_weight.min(),
            "epq/is_weight_mean": is_weight.mean(),
            "epq/is_weight_frac_below_c_min": (is_weight < cfg.epq_c_min).float().mean(),
            "epq/bracket_weight_mean": bracket_weight.mean(),
            "epq/bracket_weight_frac_at_clip": (bracket_weight <= cfg.epq_tot_weight_clip * (1 + 1e-6)).float().mean(),
            "epq/bellman_weight_mean": is_weight.clamp(min=cfg.epq_c_min).mean()
            if self._epq_is_weight_table is not None else torch.ones((), device=self.device),
        })
        return self._transform_cql_per_sample_losses(w * cql1, w * cql2)

    def _after_q_update(self, data: TensorDict) -> None:
        super()._after_q_update(data)
        if self.config.epq_vae_online_update:
            self._epq_last_metrics.update(self._vae_step(data["observations"], self._to_critic_actions(data["actions"])))

    @torch.no_grad()
    def _compute_action_ood_stats(self, data: TensorDict) -> dict[str, torch.Tensor]:
        stats = super()._compute_action_ood_stats(data)
        stats.update(self._epq_last_metrics)
        return stats
