"""Simulator-free offline training (training.sim_free): env spec key, capture/load round trip, guards."""

from __future__ import annotations

import dataclasses
from types import SimpleNamespace

import pytest
import torch
import tyro

from holosoma.config_values.experiment import AnnotatedExperimentConfig
from holosoma.utils import offline_env_spec
from holosoma.utils.tyro_utils import TYRO_CONIFG

BASE = ["simulator:isaacsim", "logger:disabled", "--training.offline-eval", "False", "--training.num-envs", "1"]


def _cfg(exp: str, *extra: str):
    return tyro.cli(AnnotatedExperimentConfig, config=TYRO_CONIFG, args=[f"exp:{exp}", *BASE, *extra])


def test_key_ignores_seed_name_and_algorithm_but_not_motion_or_num_envs():
    a = offline_env_spec.env_spec_key(_cfg("x2-ultra-29dof-wbt-lafan-dance1-cql", "--training.seed", "1"))
    b = offline_env_spec.env_spec_key(
        _cfg("x2-ultra-29dof-wbt-lafan-dance1-epq", "--training.seed", "4", "--training.name", "other")
    )
    c = offline_env_spec.env_spec_key(_cfg("x2-ultra-29dof-wbt-lafan-dance1-cql", "--algo.config.cql-weight", "0.3"))
    assert a == b == c
    assert a != offline_env_spec.env_spec_key(_cfg("x2-ultra-29dof-wbt-lafan-kick2-cql"))
    assert a != offline_env_spec.env_spec_key(_cfg("x2-ultra-29dof-wbt-lafan-dance1-cql", "--training.num-envs", "2"))


def _fake_env(cfg):
    groups = {
        "actor_obs": SimpleNamespace(history_length=1, terms={"base_ang_vel": None, "dof_pos": None}),
        "critic_obs": SimpleNamespace(history_length=2, terms={"dof_vel": None}),
    }
    return SimpleNamespace(
        num_envs=1,
        robot_config=cfg.robot,
        action_scales=torch.linspace(0.1, 0.5, 29),
        observation_manager=SimpleNamespace(
            cfg=SimpleNamespace(groups=groups), get_obs_dims=lambda: {"actor_obs": 32, "critic_obs": 58}
        ),
        get_checkpoint_state=lambda: {"average_episode_tracker": {"mean": torch.tensor([1.5])}, "reward_penalty_scale": 0.7},
    )


def test_capture_and_load_round_trip(tmp_path, monkeypatch):
    monkeypatch.setattr(offline_env_spec, "SPEC_DIR", tmp_path)
    cfg = _cfg("x2-ultra-29dof-wbt-lafan-dance1-cql")
    with pytest.raises(FileNotFoundError, match="capture_offline_env_spec"):
        offline_env_spec.load_spec_env(cfg, "cpu")

    spec = offline_env_spec.capture_env_spec(_fake_env(cfg), cfg)
    offline_env_spec.save_env_spec(spec, offline_env_spec.env_spec_path(cfg))
    env = offline_env_spec.load_spec_env(cfg, "cpu")

    assert env.sim_free and env.num_envs == 1 and env.device == "cpu"
    assert env.robot_config == cfg.robot
    assert torch.equal(env.action_scales, torch.linspace(0.1, 0.5, 29))
    assert env.observation_manager.get_obs_dims() == {"actor_obs": 32, "critic_obs": 58}
    groups = env.observation_manager.cfg.groups
    assert [g.history_length for g in groups.values()] == [1, 2]
    assert list(groups["actor_obs"].terms) == ["base_ang_vel", "dof_pos"]
    state = env.get_checkpoint_state()
    assert state["reward_penalty_scale"] == 0.7
    assert torch.equal(state["average_episode_tracker"]["mean"], torch.tensor([1.5]))
    with pytest.raises(AttributeError, match="needs the simulator"):
        _ = env.command_manager
    assert getattr(env, "missing_attr", "default") == "default"

    other = _cfg("x2-ultra-29dof-wbt-lafan-kick2-cql")
    with pytest.raises(FileNotFoundError):
        offline_env_spec.load_spec_env(other, "cpu")


def test_sim_free_requires_offline_eval_off():
    from holosoma.offline_train_agent import train

    cfg = _cfg("x2-ultra-29dof-wbt-lafan-dance1-cql")
    cfg = dataclasses.replace(cfg, training=dataclasses.replace(cfg.training, sim_free=True, offline_eval=True))
    with pytest.raises(ValueError, match="offline-eval False"):
        train(cfg)
