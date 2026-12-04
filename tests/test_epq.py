from __future__ import annotations

import math
from pathlib import Path

import h5py
import numpy as np
import torch

from holosoma.agents.cql.cql_agent import CQLAgent
from holosoma.agents.epq.epq_vae import (
    EPQBehaviorVAE,
    atanh_clamped,
    epq_bracket_weight,
    epq_threshold,
    penalty_adaptation_factor,
)
from holosoma.config_values.algo import DEFAULTS as ALGO_DEFAULTS
from holosoma.config_values.experiment import DEFAULTS as EXP_DEFAULTS
from scripts import epq_precompute_is_weight
from scripts.epq_precompute_is_weight import cluster_is_weight, knn_exact


def test_epq_threshold_is_tau_times_uniform_log_density() -> None:
    assert math.isclose(epq_threshold(29, 1.0), 29 * math.log(0.5))
    assert math.isclose(epq_threshold(6, 10.0), 10.0 * 6 * math.log(0.5))


def test_penalty_adaptation_factor_keeps_full_penalty_below_threshold() -> None:
    threshold = -4.0
    log_beta = torch.tensor([[-10.0, -5.0], [-4.0, -1.0], [0.0, 0.0]])
    f = penalty_adaptation_factor(log_beta, threshold, ratio_temp=1.0)
    torch.testing.assert_close(f, torch.tensor([1.0, 0.5 * (1.0 + math.exp(-3.0)), math.exp(-4.0)]))
    # a larger ratio temperature reduces the penalty less
    assert penalty_adaptation_factor(log_beta, threshold, ratio_temp=2.0)[2] > f[2]


def test_bracket_weight_is_floored() -> None:
    w = epq_bracket_weight(torch.tensor([1.0, 0.1, 0.001]), torch.tensor([0.5, 0.01, 1.0]), clip=0.005)
    torch.testing.assert_close(w, torch.tensor([0.5, 0.005, 0.005]))


def test_vae_shapes_and_log_prob_proxy() -> None:
    torch.manual_seed(0)
    vae = EPQBehaviorVAE(obs_dim=5, action_dim=3, hidden_dim=16)
    assert vae.latent_dim == 10
    obs, act = torch.randn(4, 5), torch.rand(4, 3) * 2 - 1
    loss, recon, kl = vae.loss(obs, act, kl_weight=0.5)
    loss.backward()
    assert torch.isfinite(loss) and recon >= 0 and kl >= 0
    actions = torch.rand(4, 7, 3) * 2 - 1
    lp = vae.log_prob_proxy(obs, actions)
    assert lp.shape == (4, 7) and (lp <= 0).all()
    lp_sum = vae.log_prob_proxy(obs, actions, logsum=True, logn=6)
    assert lp_sum.shape == (4, 7)
    torch.testing.assert_close(atanh_clamped(torch.tanh(torch.tensor([0.3, -1.2]))), torch.tensor([0.3, -1.2]))


def test_knn_exact_matches_brute_force() -> None:
    rng = np.random.default_rng(0)
    x = rng.normal(size=(300, 7)).astype(np.float32)
    dist, idx = knn_exact(torch.from_numpy(x), k=5, query_chunk=64, key_chunk=97)
    brute = np.sqrt(((x[:, None, :] - x[None, :, :]) ** 2).sum(-1))
    ref_idx = np.argsort(brute, axis=1)[:, :5]
    np.testing.assert_array_equal(idx, ref_idx)
    np.testing.assert_allclose(dist, np.take_along_axis(brute, ref_idx, 1), atol=1e-5)
    np.testing.assert_array_equal(idx[:, 0], np.arange(300))
    assert (dist[:, 0] == 0).all()


def test_cluster_is_weight_is_softmax_of_return_within_cluster() -> None:
    # two tight groups far apart: clusters are the groups, w = softmax(G / zeta) inside each group
    group_a = np.array([[0.0, 0.0], [0.01, 0.0], [0.0, 0.01]])
    group_b = group_a + 100.0
    x = np.concatenate([group_a, group_b]).astype(np.float32)
    returns = np.array([1.0, 2.0, 3.0, 0.0, 0.0, 4.0])
    dist, idx = knn_exact(torch.from_numpy(x), k=6)
    w, stats = cluster_is_weight(returns, dist, idx, epsilon=2.0, zeta=2.0)
    za = np.exp(returns[:3] / 2.0)
    zb = np.exp(returns[3:] / 2.0)
    np.testing.assert_allclose(w, np.concatenate([za / za.sum(), zb / zb.sum()]), rtol=1e-6)
    assert stats["cluster_size_mean"] == 3.0
    w_paper, _ = cluster_is_weight(returns, dist, idx, epsilon=2.0, zeta=2.0, mode="paper")
    np.testing.assert_allclose(w_paper, 3.0 * w, rtol=1e-6)
    # epsilon -> 0 gives singleton clusters and w = 1
    w_single, s = cluster_is_weight(returns, dist, idx, epsilon=1e-3, zeta=2.0)
    np.testing.assert_allclose(w_single, np.ones(6))
    assert s["frac_singleton"] == 1.0


def test_sidecar_script_end_to_end(tmp_path: Path) -> None:
    h5_path = tmp_path / "d.h5"
    rng = np.random.default_rng(0)
    with h5py.File(h5_path, "w") as f:
        f.attrs["num_samples"] = 40
        f["rewards"] = rng.normal(size=40).astype(np.float32)
        f["dones"] = (np.arange(40) % 10 == 9).astype(np.uint8)
        f["truncations"] = np.zeros(40, np.uint8)
        f["critic_observations"] = rng.normal(size=(40, 4)).astype(np.float32)
    assert epq_precompute_is_weight.main([str(h5_path), "--nn", "8", "--device", "cpu"]) == 0
    with np.load(f"{h5_path}.epq_is_weight.npz") as z:
        assert z["is_weight"].shape == (40,) and int(z["n"]) == 40 and "rhash" in z
        assert (z["is_weight"] > 0).all() and (z["is_weight"] <= 1 + 1e-6).all()


def test_epq_configs_are_registered_and_paired_with_cql() -> None:
    assert ALGO_DEFAULTS["epq"]._target_ == "holosoma.agents.epq.epq_agent.EPQAgent"
    for prefix in ("g1_29dof_wbt", "g1_29dof_wbt_lafan_kick2", "g1_29dof_wbt_lafan_dance1"):
        epq = EXP_DEFAULTS[f"{prefix}_epq"].algo.config
        cql = EXP_DEFAULTS[f"{prefix}_cql"].algo.config
        assert EXP_DEFAULTS[f"{prefix}_epq"].algo._target_ == "holosoma.agents.epq.epq_agent.EPQAgent"
        shared = {k: v for k, v in epq.__dict__.items() if not k.startswith("epq_")}
        assert shared == cql.__dict__
        assert epq.epq_tau == 0.1 and epq.epq_c_min == 0.2 and epq.epq_tot_weight_clip == 0.005


def test_cql_bellman_weight_hook_defaults_to_unweighted() -> None:
    assert CQLAgent._bellman_sample_weight(object.__new__(CQLAgent), torch.zeros(3)) is None
