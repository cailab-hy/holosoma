"""Simulator-free stand-in for the environment of offline training (``training.sim_free``).

With ``training.offline_eval=False`` the offline trainers never step the simulator: they only read static
values from the environment while they set up and save checkpoints (observation dimensions per group, the
robot config with its joint limits and PD gains, the per-joint action scales, and the environment state that
goes into every checkpoint). ``capture_env_spec`` reads these values once from a real environment
(``scripts/capture_offline_env_spec.py``), and ``SpecEnv`` serves them in training without starting IsaacSim,
which frees its GPU memory for more concurrent runs.

The spec file is keyed by a hash of the environment config (every ``EnvConfig`` field except the logger and the
training section, of which only ``num_envs`` is kept), so a run whose environment config differs from the captured
one fails to find its spec instead of training with wrong values.

Not available without the simulator: the in-training evaluation (``training.offline_eval``) and the ONNX export at
each checkpoint (it embeds the motion command, which the simulator builds); the post-hoc evaluation
(offline_eval_checkpoints.py) builds the full environment as before.
"""

from __future__ import annotations

import dataclasses
import enum
import hashlib
import json
import os
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import torch

from holosoma.config_types.env import get_tyro_env_config
from holosoma.config_types.experiment import ExperimentConfig

SPEC_FORMAT = 1
SPEC_DIR = Path(os.environ.get("HOLOSOMA_ENV_SPEC_DIR", "offline_data/env_specs"))


def _jsonable(value: Any) -> Any:
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return {f.name: _jsonable(getattr(value, f.name)) for f in dataclasses.fields(value)}
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if isinstance(value, enum.Enum):
        return value.value
    if isinstance(value, Path):
        return str(value)
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if callable(value):
        return f"{getattr(value, '__module__', '')}.{getattr(value, '__qualname__', repr(value))}"
    raise TypeError(f"env spec key: cannot serialise {type(value).__name__}: {value!r}")


def env_spec_key(tyro_config: ExperimentConfig) -> str:
    """Hash of the environment config the spec was captured from (seed, run name, algorithm and logger excluded)."""
    env_cfg = get_tyro_env_config(tyro_config)
    data = {f.name: _jsonable(getattr(env_cfg, f.name)) for f in dataclasses.fields(env_cfg)}
    data.pop("logger")
    data["training"] = {"num_envs": int(tyro_config.training.num_envs)}
    blob = json.dumps(data, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(blob.encode()).hexdigest()[:16]


def env_spec_path(tyro_config: ExperimentConfig) -> Path:
    return SPEC_DIR / f"env_spec_{env_spec_key(tyro_config)}.pt"


def _to_cpu(value: Any) -> Any:
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().clone()
    if isinstance(value, dict):
        return {k: _to_cpu(v) for k, v in value.items()}
    return value


def _to_device(value: Any, device: str) -> Any:
    if isinstance(value, torch.Tensor):
        return value.to(device)
    if isinstance(value, dict):
        return {k: _to_device(v, device) for k, v in value.items()}
    return value


def capture_env_spec(env: Any, tyro_config: ExperimentConfig) -> dict[str, Any]:
    """Read the values the offline trainers take from a live environment."""
    obs_manager = env.observation_manager
    groups = {
        name: {"history_length": int(getattr(cfg, "history_length", 1)), "terms": list(cfg.terms)}
        for name, cfg in obs_manager.cfg.groups.items()
    }
    action_scales = getattr(env, "action_scales", None)
    return {
        "format": SPEC_FORMAT,
        "key": env_spec_key(tyro_config),
        "env_class": tyro_config.env_class,
        "num_envs": int(env.num_envs),
        "obs_dims": obs_manager.get_obs_dims(),
        "obs_groups": groups,
        "robot_config": env.robot_config,
        "action_scales": None if action_scales is None else _to_cpu(action_scales),
        "checkpoint_state": _to_cpu(env.get_checkpoint_state() or {}),
    }


def save_env_spec(spec: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    torch.save(spec, tmp)
    os.replace(tmp, path)  # atomic: concurrent captures of the same spec do not leave a torn file


class _SpecObservationManager:
    def __init__(self, spec: dict[str, Any]):
        self._obs_dims = spec["obs_dims"]
        self.cfg = SimpleNamespace(
            groups={
                name: SimpleNamespace(history_length=g["history_length"], terms={t: None for t in g["terms"]})
                for name, g in spec["obs_groups"].items()
            }
        )

    def get_obs_dims(self) -> dict[str, int | dict[str, int]]:
        return {k: (dict(v) if isinstance(v, dict) else v) for k, v in self._obs_dims.items()}


class SpecEnv:
    """The parts of the environment that the offline trainers read, served from a captured spec."""

    sim_free = True

    def __init__(self, spec: dict[str, Any], device: str):
        self.device = device
        self.num_envs = int(spec["num_envs"])
        self.robot_config = spec["robot_config"]
        self.observation_manager = _SpecObservationManager(spec)
        if spec["action_scales"] is not None:
            self.action_scales = spec["action_scales"].to(device)
        self._checkpoint_state = spec["checkpoint_state"]

    def get_checkpoint_state(self) -> dict[str, Any]:
        # The trainers never step the environment, so its checkpoint state stays the one it was built with.
        return _to_device(self._checkpoint_state, self.device)

    def load_checkpoint_state(self, state: dict[str, Any] | None) -> None:
        return

    def synchronize_curriculum_state(self, *, device: str, world_size: int) -> None:
        return

    def __getattr__(self, name: str) -> Any:
        raise AttributeError(
            f"'{name}' needs the simulator; training.sim_free only serves the values that offline training reads "
            "(observation dims, robot config, action scales, checkpoint state)"
        )


def load_spec_env(tyro_config: ExperimentConfig, device: str) -> SpecEnv:
    path = env_spec_path(tyro_config)
    if not path.is_file():
        raise FileNotFoundError(
            f"training.sim_free: no environment spec for this config at {path}; capture it with the simulator first: "
            "python scripts/capture_offline_env_spec.py <the same exp:/simulator: arguments and overrides>"
        )
    spec = torch.load(path, map_location="cpu", weights_only=False)
    if spec.get("format") != SPEC_FORMAT or spec.get("key") != env_spec_key(tyro_config):
        raise ValueError(f"environment spec {path} does not match this config (format {spec.get('format')})")
    if spec["env_class"] != tyro_config.env_class:
        raise ValueError(f"environment spec {path} was captured for {spec['env_class']}, not {tyro_config.env_class}")
    return SpecEnv(spec, device)
