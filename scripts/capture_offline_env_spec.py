"""Capture the environment spec that simulator-free offline training reads (training.sim_free).

Takes the arguments of offline_train_agent.py (exp:, simulator:, overrides; seed, run name and algorithm do not matter),
builds the environment once with the simulator, and saves what the offline trainers read from it to
offline_data/env_specs/env_spec_<config hash>.pt (holosoma/utils/offline_env_spec.py). Training with
--training.sim-free True then finds the spec by the same hash. Copy the spec files along with the datasets when
training on another machine, or capture them there (same code and config give the same hash).

    python scripts/capture_offline_env_spec.py exp:x2-ultra-29dof-wbt-lafan-dance1-cql simulator:isaacsim \
        --training.num-envs 1 --training.offline-eval False
    ... --check    exit 0 when the spec exists, 3 when it does not (no simulator start)
    ... --force    capture again over an existing spec
"""

from __future__ import annotations

import dataclasses
import sys


def main(argv: list[str]) -> int:
    check = "--check" in argv
    force = "--force" in argv
    argv = [a for a in argv if a not in ("--check", "--force")]

    import tyro
    from loguru import logger

    from holosoma.config_values.experiment import AnnotatedExperimentConfig
    from holosoma.utils.offline_env_spec import capture_env_spec, env_spec_path, save_env_spec
    from holosoma.utils.tyro_utils import TYRO_CONIFG

    cfg = tyro.cli(AnnotatedExperimentConfig, config=TYRO_CONIFG, args=argv)
    cfg = dataclasses.replace(
        cfg, training=dataclasses.replace(cfg.training, sim_free=False, offline_eval=False, headless=True)
    )
    path = env_spec_path(cfg)
    if path.is_file() and not force:
        print(f"env spec exists: {path}")
        return 0
    if check:
        print(f"env spec missing: {path}")
        return 3

    from holosoma.config_types.env import get_tyro_env_config
    from holosoma.offline_train_agent import get_device
    from holosoma.utils.eval_utils import init_sim_imports
    from holosoma.utils.helpers import get_class
    from holosoma.utils.sim_utils import close_simulation_app

    simulation_app = init_sim_imports(cfg)
    env = None
    exit_code = 0
    try:
        device = get_device(cfg, None)
        env = get_class(cfg.env_class)(get_tyro_env_config(cfg), device=device)
        spec = capture_env_spec(env, cfg)
        save_env_spec(spec, path)
        scales = spec["action_scales"]
        logger.info(
            f"env spec saved: {path}\n  obs_dims={spec['obs_dims']}\n  num_envs={spec['num_envs']} "
            f"action_scales={None if scales is None else [round(float(x), 4) for x in scales]}\n"
            f"  checkpoint_state keys={list(spec['checkpoint_state'])}"
        )
    except Exception:
        exit_code = 1
        logger.exception("env spec capture failed")
    finally:
        close_simulation_app(simulation_app, env=env, exit_code=exit_code)
    return exit_code


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
