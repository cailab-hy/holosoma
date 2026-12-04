#!/usr/bin/env python3
"""Prioritized-dataset IS weights w^Q for EPQ (Yeom et al., NeurIPS 2024), stored as an H5 sidecar.

Re-implementation of the official ``clustering.py`` + ``SimpleReplayBuffer.calculate_is_weight``
(github.com/hyeon1996/EPQ), Appendix B.4 of the paper:

  1. G_t: discounted return-to-go within each episode (episode end = dones | truncations, no bootstrap);
  2. k nearest neighbours (k = --nn, default 50, the point itself included) of every state in the
     --obs-key space, exact L2 (GPU, chunked; distances of the selected neighbours recomputed exactly);
  3. d_closest = mean over states of the smallest neighbour distance > 1e-5;
     cluster C_t = { j in kNN(t) : ||s_t - s_j|| <= epsilon * d_closest };
  4. w^Q_t = exp(G_t / zeta - logsumexp_{j in C_t} G_j / zeta).

Step 4 is the official code (a softmax over the cluster, so sum_C w = 1 and a singleton cluster gives 1);
the paper's Eq. (B.5) divides by the cluster *mean*, i.e. |C_t| times larger -- ``--mode paper``.
Defaults (epsilon 0.5, zeta 2.0, nn 50) are the official *-full-replay-v2 settings. The official code feeds
G_t computed across D4RL episode boundaries (terminals only); we cut at every episode end.

Usage:
  python scripts/epq_precompute_is_weight.py offline_data/<dataset>.h5            # -> <h5>.epq_is_weight.npz
  python scripts/epq_precompute_is_weight.py <h5> --epsilon 2.0 --zeta 5.0 --out <file>.npz
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import h5py
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.acl_precompute_quality import discounted_returns  # noqa: E402
from scripts.aw_precompute_weights import reward_fingerprint  # noqa: E402


@torch.no_grad()
def knn_exact(x: torch.Tensor, k: int, query_chunk: int = 2048, key_chunk: int = 262144) -> tuple[np.ndarray, np.ndarray]:
    """k nearest neighbours (self included) of every row of x [N, D]; returns (dist [N,k] float32, idx [N,k] int64)."""
    n = x.shape[0]
    x = x - x.mean(dim=0, keepdim=True)  # centring reduces cancellation in |q|^2 + |k|^2 - 2 q.k
    sq = x.square().sum(dim=1)
    out_d = np.empty((n, k), dtype=np.float32)
    out_i = np.empty((n, k), dtype=np.int64)
    for qs in range(0, n, query_chunk):
        qe = min(n, qs + query_chunk)
        q = x[qs:qe]
        best_d = torch.full((qe - qs, k), float("inf"), device=x.device)
        best_i = torch.zeros((qe - qs, k), dtype=torch.long, device=x.device)
        for ks in range(0, n, key_chunk):
            ke = min(n, ks + key_chunk)
            d = (sq[qs:qe, None] + sq[None, ks:ke] - 2.0 * (q @ x[ks:ke].T)).clamp_min_(0.0)
            kk = min(k, ke - ks)
            vals, idx = torch.topk(d, kk, dim=1, largest=False)
            cat_d = torch.cat([best_d, vals], dim=1)
            cat_i = torch.cat([best_i, idx + ks], dim=1)
            best_d, order = torch.topk(cat_d, k, dim=1, largest=False)
            best_i = torch.gather(cat_i, 1, order)
        # exact distances of the selected neighbours, then re-sort (self -> exactly 0)
        exact = (x[best_i] - q[:, None, :]).square().sum(dim=-1).sqrt()
        exact, order = torch.sort(exact, dim=1)
        out_d[qs:qe] = exact.cpu().numpy()
        out_i[qs:qe] = torch.gather(best_i, 1, order).cpu().numpy()
        if (qs // query_chunk) % 200 == 0:
            print(f"[epq-knn] {qe:,}/{n:,}", flush=True)
    return out_d, out_i


def cluster_is_weight(returns: np.ndarray, dist: np.ndarray, idx: np.ndarray, epsilon: float, zeta: float,
                      mode: str = "code") -> tuple[np.ndarray, dict]:
    """Official calculate_is_weight on kNN results; returns (w^Q [N], stats)."""
    pos = np.where(dist > 1e-5, dist, np.inf).min(axis=1)  # smallest non-duplicate neighbour distance
    valid = np.isfinite(pos)
    d_closest = float(pos[valid].mean())
    radius = epsilon * d_closest
    mask = dist <= radius
    mask[:, 0] |= idx[:, 0] == np.arange(len(idx))  # the point itself is always in its cluster
    logits = np.where(mask, returns[idx] / zeta, -np.inf)
    lse = np.logaddexp.reduce(logits, axis=1)
    weight = np.exp(returns / zeta - lse)
    size = mask.sum(axis=1)
    if mode == "paper":
        weight = weight * size
    stats = {
        "d_closest": d_closest, "radius": radius, "frac_all_duplicates": float((~valid).mean()),
        "cluster_size_mean": float(size.mean()), "cluster_size_p50": float(np.median(size)),
        "frac_singleton": float((size == 1).mean()), "frac_full_knn": float((size == dist.shape[1]).mean()),
    }
    return weight, stats


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("h5", type=Path)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--obs-key", default="critic_observations")
    ap.add_argument("--epsilon", type=float, default=0.5)
    ap.add_argument("--zeta", type=float, default=2.0)
    ap.add_argument("--nn", type=int, default=50)
    ap.add_argument("--gamma", type=float, default=0.99)
    ap.add_argument("--mode", choices=("code", "paper"), default="code")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--knn-cache", type=Path, default=None, help="reuse/save kNN (dist, idx) here (default <h5>.epq_knn<nn>.npz)")
    a = ap.parse_args(argv)
    torch.backends.cuda.matmul.allow_tf32 = False

    out = a.out or Path(f"{a.h5}.epq_is_weight.npz")
    t0 = time.time()
    with h5py.File(a.h5, "r") as f:
        n = int(f.attrs.get("num_samples", f["rewards"].shape[0]))
        rewards = np.asarray(f["rewards"][:n], dtype=np.float64).reshape(-1)
        dones = np.asarray(f["dones"][:n]).reshape(-1).astype(bool)
        truncs = np.asarray(f["truncations"][:n]).reshape(-1).astype(bool) if "truncations" in f else np.zeros(n, bool)
        obs = np.asarray(f[a.obs_key][:n], dtype=np.float32)
    returns = discounted_returns(rewards, dones, truncs, a.gamma)
    print(f"[epq] N={n:,} obs_key={a.obs_key} dim={obs.shape[1]} G mean/std={returns.mean():.3f}/{returns.std():.3f} ({time.time() - t0:.0f}s)")

    cache = a.knn_cache or Path(f"{a.h5}.epq_knn{a.nn}.{a.obs_key}.npz")
    if cache.exists():
        with np.load(cache) as z:
            dist, idx = z["dist"], z["idx"]
        print(f"[epq] kNN loaded from {cache}")
    else:
        dist, idx = knn_exact(torch.from_numpy(obs).to(a.device), a.nn)
        np.savez(cache, dist=dist, idx=idx.astype(np.int32), rhash=reward_fingerprint(rewards), obs_key=a.obs_key)
        print(f"[epq] kNN done in {time.time() - t0:.0f}s -> {cache}")
    idx = idx.astype(np.int64)

    weight, stats = cluster_is_weight(returns, dist, idx, a.epsilon, a.zeta, a.mode)
    stats.update({
        "is_weight_mean": float(weight.mean()), "is_weight_p05": float(np.quantile(weight, 0.05)),
        "is_weight_p50": float(np.median(weight)), "is_weight_max": float(weight.max()),
        "frac_below_0.2": float((weight < 0.2).mean()), "frac_below_0.5": float((weight < 0.5).mean()),
    })
    np.savez(
        out,
        is_weight=weight.astype(np.float32),
        returns=returns.astype(np.float32),
        n=np.int64(n),
        rhash=reward_fingerprint(rewards),
        h5=a.h5.name,
        obs_key=a.obs_key,
        epsilon=np.float64(a.epsilon),
        zeta=np.float64(a.zeta),
        n_neighbors=np.int64(a.nn),
        gamma=np.float64(a.gamma),
        mode=a.mode,
        radius=np.float64(stats["radius"]),
        **{f"stat_{k}": np.float64(v) for k, v in stats.items()},
    )
    print("[epq] " + " ".join(f"{k}={v:.4g}" for k, v in stats.items()))
    print(f"[epq] wrote {out} ({time.time() - t0:.0f}s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
