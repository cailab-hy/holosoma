"""Simulator evaluation of an offline policy, shared by offline_train_agent.py and offline_eval_checkpoints.py."""

from __future__ import annotations

import statistics
from typing import Any

from loguru import logger

from holosoma.utils.eval_phase_utils import (
    attach_terminal_motion_phases,
    bad_tracking_phase_bin_counts,
    bad_tracking_phase_metrics,
    phase_bin_summary,
    set_defer_eval_resets,
)


def evaluate_offline_policy(
    algo: Any,
    *,
    eval_num_episodes: int,
    max_eval_steps: int | None,
    failure_phase_bins: int,
) -> dict[str, float] | None:
    """Run the offline-training evaluation protocol on ``algo``'s current policy and return the Eval/* scalars.

    One vectorized episode per environment (``eval_num_episodes`` rounds), deferred resets, stop-reason
    shares and bad-tracking phase bins, exactly as offline_train_agent.py logs them after every
    ``eval_interval`` iterations. Returns None when the algorithm cannot be evaluated or no episode finished.
    """
    evaluate_vectorized_episodes_fn = getattr(algo, "evaluate_vectorized_episodes", None)
    evaluate_one_episode_fn = getattr(algo, "evaluate_one_episode", None)
    if not (callable(evaluate_vectorized_episodes_fn) or callable(evaluate_one_episode_fn)):
        return None
    eval_results: list[dict[str, Any]] = []
    defer_resets = set_defer_eval_resets(algo, True)
    try:
        if callable(evaluate_vectorized_episodes_fn):
            for _ in range(eval_num_episodes):
                eval_batch_results = evaluate_vectorized_episodes_fn(
                    max_eval_steps=max_eval_steps,
                    use_early_termination=False,
                )
                if isinstance(eval_batch_results, list):
                    eval_batch = [result for result in eval_batch_results if isinstance(result, dict)]
                elif isinstance(eval_batch_results, dict):
                    eval_batch = [eval_batch_results]
                else:
                    eval_batch = []
                attach_terminal_motion_phases(algo, eval_batch)
                eval_results.extend(eval_batch)
        elif callable(evaluate_one_episode_fn):
            for _ in range(eval_num_episodes):
                eval_result = evaluate_one_episode_fn(
                    max_eval_steps=max_eval_steps,
                    use_early_termination=False,
                )
                if isinstance(eval_result, dict):
                    attach_terminal_motion_phases(algo, [eval_result])
                    eval_results.append(eval_result)
    finally:
        if defer_resets:
            set_defer_eval_resets(algo, False)

    if not eval_results:
        return None
    episode_returns = [float(result.get("episode_return", 0.0)) for result in eval_results]
    episode_lengths = [float(result.get("episode_length", 0.0)) for result in eval_results]
    stop_reason_counts: dict[str, int] = {}
    for result in eval_results:
        stop_reason_value = result.get("stop_reason")
        stop_reason = str(stop_reason_value) if stop_reason_value is not None else "none"
        stop_reason_counts[stop_reason] = stop_reason_counts.get(stop_reason, 0) + 1

    eval_metrics: dict[str, float] = {
        "Eval/episode_return_mean": float(statistics.fmean(episode_returns)),
        "Eval/episode_return_std": float(statistics.pstdev(episode_returns))
        if len(episode_returns) > 1
        else 0.0,
        "Eval/episode_return_min": float(min(episode_returns)),
        "Eval/episode_return_max": float(max(episode_returns)),
        "Eval/episode_length_mean": float(statistics.fmean(episode_lengths)),
        "Eval/episode_length_std": float(statistics.pstdev(episode_lengths))
        if len(episode_lengths) > 1
        else 0.0,
        "Eval/episode_length_min": float(min(episode_lengths)),
        "Eval/episode_length_max": float(max(episode_lengths)),
        "Eval/num_episodes": float(len(eval_results)),
    }
    for stop_reason, count in stop_reason_counts.items():
        stop_reason_ratio = float(count) / float(len(eval_results))
        eval_metrics[f"Eval/stop_reason/{stop_reason}"] = stop_reason_ratio
        eval_metrics[f"Eval/stop_reason_percent/{stop_reason}"] = 100.0 * stop_reason_ratio
    phase_metrics, phase_unresolved = bad_tracking_phase_metrics(
        eval_results,
        failure_phase_bins,
    )
    eval_metrics.update(phase_metrics)
    bad_tracking_total = stop_reason_counts.get("bad_tracking", 0)
    if bad_tracking_total > 0:
        phase_counts, _ = bad_tracking_phase_bin_counts(eval_results, failure_phase_bins)
        phase_count_summary, phase_percentage_summary = phase_bin_summary(
            phase_counts,
            bad_tracking_total,
        )
        logger.info(
            "[Eval] bad_tracking_phase_bins={} percent_of_bad_tracking={} unresolved={}",
            phase_count_summary,
            phase_percentage_summary,
            phase_unresolved,
        )

    logger.info(
        "[Eval] step={} episodes={} return_mean={:.4f} return_std={:.4f} "
        "return_min={:.4f} return_max={:.4f} length_mean={:.2f} "
        "length_min={:.2f} length_max={:.2f}",
        algo.global_step,
        len(eval_results),
        eval_metrics["Eval/episode_return_mean"],
        eval_metrics["Eval/episode_return_std"],
        eval_metrics["Eval/episode_return_min"],
        eval_metrics["Eval/episode_return_max"],
        eval_metrics["Eval/episode_length_mean"],
        eval_metrics["Eval/episode_length_min"],
        eval_metrics["Eval/episode_length_max"],
    )
    return eval_metrics
