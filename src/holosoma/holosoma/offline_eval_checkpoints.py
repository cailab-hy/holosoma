"""Evaluate saved checkpoints of an offline run with the training-time evaluation protocol.

offline_train_agent.py evaluates the policy in the simulator after every ``eval_interval`` iterations
(4096 episodes, one per environment) and writes the result as Eval/* scalars; with
``--training.offline-eval False`` it only trains and saves the checkpoints. This script loads those
checkpoints one after another into the same agent class and runs the same evaluation
(``holosoma.utils.offline_eval.evaluate_offline_policy``) on each, writing the Eval/* scalars at the
checkpoint's step into the run directory, so scripts/summarize_validation_results.py reads the run
as if it had been evaluated during training.

  # the last 10 checkpoints (the final-10 average of the paper tables), 4096 episodes each
  python src/holosoma/holosoma/offline_eval_checkpoints.py logs/WholeBodyTracking/<run> --last 10
  # a coarse learning curve: every 10k plus the last 10
  python src/holosoma/holosoma/offline_eval_checkpoints.py logs/WholeBodyTracking/<run> --last 10 --every 10000

The experiment config is the run's holosoma_config.yaml; only the number of environments, the
logger (disabled) and the offline-dataset backend are overridden, and the ACL-QL / EPQ setup
pretraining is skipped because the checkpoints hold those networks. The Hong-AW minibatch sampler
is not built either (hong_aw_enabled=False): it only decides which transitions the training samples,
needs the whole dataset on the GPU (about 8.75 GB), and the evaluation uses only the policy.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import os
import re
import sys
import time
from pathlib import Path
from typing import Any

import yaml
from loguru import logger

from holosoma.config_types.experiment import ExperimentConfig
from holosoma.utils.config_utils import CONFIG_NAME

CHECKPOINT_RE = re.compile(r"^model_(\d+)\.pt$")
EVAL_STEP_TAG = "Eval/num_episodes"


def list_checkpoints(run_dir: Path) -> dict[int, Path]:
    found: dict[int, Path] = {}
    for path in run_dir.iterdir():
        m = CHECKPOINT_RE.match(path.name)
        if m:
            found[int(m.group(1))] = path
    return found


def select_steps(available: list[int], last: int, every: int, explicit: list[int]) -> list[int]:
    chosen = set(explicit)
    if last > 0:
        chosen.update(available[-last:])
    if every > 0:
        chosen.update(s for s in available if s % every == 0)
    missing = sorted(chosen - set(available))
    if missing:
        raise SystemExit(f"no checkpoint for steps {missing}; available: {available[:3]} ... {available[-3:]}")
    return sorted(chosen)


def evaluated_steps(out_dir: Path) -> set[int]:
    """Steps that already have Eval/* scalars in ``out_dir`` (training-time or earlier post-hoc evals)."""
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

    steps: set[int] = set()
    for events in sorted(out_dir.glob("events.out.tfevents*")):
        ea = EventAccumulator(str(events), size_guidance={"scalars": 0})
        ea.Reload()
        if EVAL_STEP_TAG in ea.Tags()["scalars"]:
            steps.update(e.step for e in ea.Scalars(EVAL_STEP_TAG))
    return steps


def eval_config(
    saved: ExperimentConfig, num_envs: int, use_gpu_cache: bool | None, keep_hong_sampler: bool = False
) -> ExperimentConfig:
    """The run's config with the eval-only overrides (environments, logger, dataset backend, no setup pretraining)."""
    from holosoma.config_types.logger import DisabledLoggerConfig

    algo_cfg = saved.algo.config
    overrides: dict[str, Any] = {}
    # ACL-QL pretrains its behavior policy and EPQ its VAE in setup(); the checkpoints hold both.
    for field in ("acl_behavior_pretrain_steps", "epq_vae_pretrain_steps"):
        if hasattr(algo_cfg, field):
            overrides[field] = 0
    # Hong-AW builds its training sampler in setup() from the GPU-resident dataset; the evaluation never samples.
    if not keep_hong_sampler and getattr(algo_cfg, "hong_aw_enabled", False):
        overrides["hong_aw_enabled"] = False
    if use_gpu_cache is not None and hasattr(algo_cfg, "use_gpu_cache"):
        overrides["use_gpu_cache"] = use_gpu_cache
    if overrides:
        algo_cfg = dataclasses.replace(algo_cfg, **overrides)
    return dataclasses.replace(
        saved,
        training=dataclasses.replace(saved.training, num_envs=num_envs, headless=True, offline_eval=True),
        logger=DisabledLoggerConfig(),
        algo=dataclasses.replace(saved.algo, config=algo_cfg),
    )


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("run_dir", type=Path, help="logs/WholeBodyTracking/<timestamp>-<run>-locomotion")
    ap.add_argument("--last", type=int, default=10, help="evaluate the last N checkpoints (0: none)")
    ap.add_argument("--every", type=int, default=0, help="also evaluate every checkpoint whose step is a multiple")
    ap.add_argument("--steps", type=int, nargs="*", default=[], help="explicit checkpoint steps")
    ap.add_argument("--num-envs", type=int, default=0,
                    help="episodes per evaluation (default: the run's training.eval_num_envs, 4096)")
    ap.add_argument("--out-dir", type=Path, default=None,
                    help="where the Eval/* scalars and posthoc_eval.json go (default: the run directory)")
    ap.add_argument("--skip-existing", action="store_true",
                    help="skip steps that already have Eval/* scalars in the output directory")
    ap.add_argument("--gpu-cache", choices=["auto", "on", "off"], default="auto",
                    help="offline-dataset backend of the agent: 'off' streams from the h5 (no 8 GB GPU cache; "
                         "only the policy is used), 'auto' keeps the cache only where setup needs it "
                         "(Hong-AW with --keep-hong-sampler)")
    ap.add_argument("--keep-hong-sampler", action="store_true",
                    help="build the Hong-AW training sampler as the trainer does (needs the GPU cache); by default "
                         "it is skipped because the evaluation uses only the policy")
    a = ap.parse_args(argv)

    run_dir: Path = a.run_dir.resolve()
    out_dir: Path = (a.out_dir or run_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    logger.add(out_dir / "posthoc_eval.log", level="INFO")
    config_path = run_dir / CONFIG_NAME
    if not config_path.exists():
        raise SystemExit(f"{config_path} not found")
    with open(config_path) as f:
        saved = ExperimentConfig(**yaml.safe_load(f))

    checkpoints = list_checkpoints(run_dir)
    if not checkpoints:
        raise SystemExit(f"no model_*.pt in {run_dir}")
    steps = select_steps(sorted(checkpoints), a.last, a.every, a.steps)
    if a.skip_existing:
        done = evaluated_steps(out_dir)
        skipped = [s for s in steps if s in done]
        steps = [s for s in steps if s not in done]
        if skipped:
            logger.info("[posthoc] skipping {} step(s) already evaluated: {}", len(skipped), skipped)
    if not steps:
        logger.info("[posthoc] nothing to evaluate")
        return 0

    num_envs = a.num_envs if a.num_envs > 0 else int(saved.training.eval_num_envs)
    hong_sampler = a.keep_hong_sampler and bool(getattr(saved.algo.config, "hong_aw_enabled", False))
    if a.gpu_cache == "auto":
        use_gpu_cache = hong_sampler
    else:
        use_gpu_cache = a.gpu_cache == "on"
    config = eval_config(saved, num_envs, use_gpu_cache, keep_hong_sampler=a.keep_hong_sampler)
    logger.info("[posthoc] run={} agent={} steps={} num_envs={} use_gpu_cache={} hong_sampler={}",
                run_dir.name, saved.algo._target_.rsplit(".", 1)[-1], steps, num_envs, use_gpu_cache, hong_sampler)

    from holosoma.utils.helpers import get_class
    from holosoma.utils.sim_utils import close_simulation_app, setup_simulation_environment

    env, device, simulation_app = setup_simulation_environment(config)
    exit_code = 0
    try:
        # The same imports as the trainer, after the simulator is up (IsaacSim).
        from holosoma.agents.base_algo.base_algo import BaseAlgo
        from holosoma.utils.offline_eval import evaluate_offline_policy

        algo_class = get_class(config.algo._target_)
        algo: BaseAlgo = algo_class(
            device=device, env=env, config=config.algo.config, log_dir=str(out_dir), multi_gpu_cfg=None
        )
        algo.setup()
        algo.attach_checkpoint_metadata(config, None)

        # the trainer's evaluation arguments
        max_eval_steps = config.training.max_eval_steps if config.training.max_eval_steps is not None else 1000
        eval_num_episodes = max(1, int(config.training.eval_num_episodes))
        failure_phase_bins = max(1, int(config.training.eval_failure_phase_bins))

        writer = getattr(algo, "writer", None)
        results: dict[str, Any] = {"run_dir": str(run_dir), "num_envs": num_envs, "evals": {}}
        summary_path = out_dir / "posthoc_eval.json"
        if summary_path.exists():
            with open(summary_path) as f:
                results["evals"] = json.load(f).get("evals", {})
        for step in steps:
            t0 = time.time()
            algo.load(str(checkpoints[step]))
            if int(algo.global_step) != step:
                raise RuntimeError(f"{checkpoints[step].name}: checkpoint global_step {algo.global_step} != {step}")
            eval_metrics = evaluate_offline_policy(
                algo,
                eval_num_episodes=eval_num_episodes,
                max_eval_steps=max_eval_steps,
                failure_phase_bins=failure_phase_bins,
            )
            if eval_metrics is None:
                raise RuntimeError(f"step {step}: evaluation returned no episodes")
            if writer is not None:
                for key, value in eval_metrics.items():
                    writer.add_scalar(key, value, step)
                writer.flush()
            results["evals"][str(step)] = eval_metrics
            with open(summary_path, "w") as f:
                json.dump(results, f, indent=1, sort_keys=True)
            logger.info(
                "[posthoc] step={} success={:.2f}% return={:.3f} length={:.1f} ({:.0f}s)",
                step,
                eval_metrics.get("Eval/stop_reason_percent/motion_ends", 0.0),
                eval_metrics["Eval/episode_return_mean"],
                eval_metrics["Eval/episode_length_mean"],
                time.time() - t0,
            )
        if writer is not None:
            writer.close()
        logger.info("[posthoc] done: {} checkpoint(s) -> {}", len(steps), out_dir)
    except Exception as e:  # noqa: BLE001
        logger.exception("[posthoc] failed: {}", e)
        exit_code = 1
    finally:
        close_simulation_app(simulation_app, env=env, exit_code=exit_code)
    return exit_code


if __name__ == "__main__":
    # keep the working directory the repo root, as the trainer expects (dataset paths are relative)
    os.chdir(Path(__file__).resolve().parents[3])
    sys.exit(main())
