from __future__ import annotations

import copy
import itertools
import math
import os
import statistics
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Callable, Dict, Sequence

import h5py
import tqdm
from loguru import logger

from holosoma.agents.base_algo.base_algo import BaseAlgo
from holosoma.agents.cal_ql.cal_ql import Actor, CNNActor, DoubleQCritic
from holosoma.agents.cal_ql.cal_ql_utils import EmpiricalNormalization, save_params
from holosoma.agents.modules.augmentation_utils import SymmetryUtils
from holosoma.agents.modules.logging_utils import LoggingHelper
from holosoma.config_types.algo import OS_CALQLConfig
from holosoma.config_types.robot import action_target_limits
from holosoma.data.hdf5_offline_dataset import (
    GPUTransitionCache,
    HDF5BlockReader,
    RAMShuffleBuffer,
    apply_observation_normalization,
    batch_to_device,
)
from holosoma.envs.base_task.base_task import BaseTask
from holosoma.utils.average_meters import TensorAverageMeterDict
from holosoma.utils.inference_helpers import (
    attach_onnx_metadata,
    export_motion_and_policy_as_onnx,
    export_policy_as_onnx,
    get_command_ranges_from_env,
    get_control_gains_from_config,
    get_urdf_text_from_robot_config,
)
from holosoma.utils.safe_torch_import import (
    F,
    GradScaler,
    TensorboardSummaryWriter,
    TensorDict,
    autocast,
    nn,
    optim,
    torch,
)

torch.set_float32_matmul_precision("high")


class OnlineReplayBuffer:
    def __init__(
        self,
        *,
        capacity: int,
        observation_dim: int,
        critic_observation_dim: int,
        action_dim: int,
        device: str,
    ) -> None:
        if capacity <= 0:
            raise ValueError(f"online_buffer_size must be positive, got {capacity}")

        self.capacity = int(capacity)
        self.device = device
        self.ptr = 0
        self.size = 0

        self.observations = torch.zeros((capacity, observation_dim), device=device, dtype=torch.float32)
        self.actions = torch.zeros((capacity, action_dim), device=device, dtype=torch.float32)
        self.critic_observations = torch.zeros((capacity, critic_observation_dim), device=device, dtype=torch.float32)
        self.next_observations = torch.zeros((capacity, observation_dim), device=device, dtype=torch.float32)
        self.next_critic_observations = torch.zeros((capacity, critic_observation_dim), device=device, dtype=torch.float32)
        self.rewards = torch.zeros(capacity, device=device, dtype=torch.float32)
        self.dones = torch.zeros(capacity, device=device, dtype=torch.long)
        self.truncations = torch.zeros(capacity, device=device, dtype=torch.long)
        self.effective_n_steps = torch.ones(capacity, device=device, dtype=torch.long)
        self.mc_returns = torch.zeros(capacity, device=device, dtype=torch.float32)

    def __len__(self) -> int:
        return self.size

    def add(self, transition: TensorDict) -> None:
        batch_size = int(transition.batch_size[0])
        if batch_size <= 0:
            return

        if batch_size >= self.capacity:
            transition = transition[-self.capacity :]
            batch_size = self.capacity

        indices = (torch.arange(batch_size, device=self.device) + self.ptr) % self.capacity
        self.observations[indices] = transition["observations"].to(device=self.device, dtype=torch.float32)
        self.actions[indices] = transition["actions"].to(device=self.device, dtype=torch.float32)
        self.critic_observations[indices] = transition["critic_observations"].to(device=self.device, dtype=torch.float32)
        self.next_observations[indices] = transition["next"]["observations"].to(device=self.device, dtype=torch.float32)
        self.next_critic_observations[indices] = transition["next"]["critic_observations"].to(
            device=self.device,
            dtype=torch.float32,
        )
        self.rewards[indices] = transition["next"]["rewards"].to(device=self.device, dtype=torch.float32).reshape(-1)
        self.dones[indices] = transition["next"]["dones"].to(device=self.device, dtype=torch.long).reshape(-1)
        self.truncations[indices] = transition["next"]["truncations"].to(device=self.device, dtype=torch.long).reshape(-1)
        self.effective_n_steps[indices] = transition["next"]["effective_n_steps"].to(
            device=self.device,
            dtype=torch.long,
        ).reshape(-1)
        self.mc_returns[indices] = transition["mc_return"].to(device=self.device, dtype=torch.float32).reshape(-1)

        self.ptr = int((self.ptr + batch_size) % self.capacity)
        self.size = min(self.size + batch_size, self.capacity)

    def sample(self, batch_size: int) -> dict[str, Any]:
        if self.size <= 0:
            raise RuntimeError("Online replay buffer is empty. Collect online steps before online_learn().")
        if batch_size <= 0:
            raise ValueError(f"batch_size must be positive, got {batch_size}")

        indices = torch.randint(0, self.size, (batch_size,), device=self.device)
        return {
            "observations": self.observations.index_select(0, indices),
            "actions": self.actions.index_select(0, indices),
            "critic_observations": self.critic_observations.index_select(0, indices),
            "mc_return": self.mc_returns.index_select(0, indices),
            "next": {
                "observations": self.next_observations.index_select(0, indices),
                "critic_observations": self.next_critic_observations.index_select(0, indices),
                "rewards": self.rewards.index_select(0, indices),
                "dones": self.dones.index_select(0, indices),
                "truncations": self.truncations.index_select(0, indices),
                "effective_n_steps": self.effective_n_steps.index_select(0, indices),
            },
        }


class OS_CALQLEnv:
    def __init__(
        self,
        env: BaseTask,
        actor_obs_keys: Sequence[str],
        critic_obs_keys: Sequence[str],
    ):
        self._env = env
        self._actor_obs_keys = actor_obs_keys
        self._critic_obs_keys = critic_obs_keys
        self._action_boundaries = self._compute_action_boundaries()

    def __getattr__(self, name: str):
        return getattr(self._env, name)

    def reset(self) -> torch.Tensor:
        obs_dict = self._env.reset_all()
        return torch.cat([obs_dict[k] for k in self._actor_obs_keys], dim=1)

    def reset_with_critic_obs(self) -> tuple[torch.Tensor, torch.Tensor]:
        obs_dict = self._env.reset_all()
        actor_obs = torch.cat([obs_dict[k] for k in self._actor_obs_keys], dim=1)
        critic_obs = torch.cat([obs_dict[k] for k in self._critic_obs_keys], dim=1)
        return actor_obs, critic_obs

    def step(self, actions: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, dict[str, Any]]:
        obs_dict, rew_buf, reset_buf, info_dict = self._env.step({"actions": actions})  # type: ignore[attr-defined]
        actor_obs = torch.cat([obs_dict[k] for k in self._actor_obs_keys], dim=1)
        critic_obs = torch.cat([obs_dict[k] for k in self._critic_obs_keys], dim=1)
        if "final_observations" in info_dict:
            final_actor_obs = torch.cat([info_dict["final_observations"][k] for k in self._actor_obs_keys], dim=1)
            final_critic_obs = torch.cat([info_dict["final_observations"][k] for k in self._critic_obs_keys], dim=1)
        else:
            final_actor_obs = actor_obs
            final_critic_obs = critic_obs

        extras = {
            "time_outs": info_dict["time_outs"],
            "observations": {
                "critic": critic_obs,
                "final": {
                    "actor_obs": final_actor_obs,
                    "critic_obs": final_critic_obs,
                },
            },
            "episode": info_dict["episode"],
            "episode_all": info_dict["episode_all"],
            "raw_episode": info_dict.get("raw_episode", {}),
            "raw_episode_all": info_dict.get("raw_episode_all", {}),
            "to_log": info_dict["to_log"],
        }
        return actor_obs, rew_buf, reset_buf, extras

    def _compute_action_boundaries(self) -> torch.Tensor:
        robot_config = self._env.robot_config

        # Joint limits, or the opt-in robot.control.action_bound_override for the dofs it names.
        lower_limit_list, upper_limit_list = action_target_limits(robot_config)
        dof_pos_lower_limits = torch.tensor(lower_limit_list, device=self._env.device)
        dof_pos_upper_limits = torch.tensor(upper_limit_list, device=self._env.device)

        default_joint_angles = torch.zeros(len(robot_config.dof_names), device=self._env.device)
        for i, joint_name in enumerate(robot_config.dof_names):
            if joint_name in robot_config.init_state.default_joint_angles:
                default_joint_angles[i] = robot_config.init_state.default_joint_angles[joint_name]

        # Scale the environment applies to each joint (not uniform when the robot sets
        # action_scales_by_effort_limit_over_p_gain)
        action_scale = getattr(self._env, "action_scales", robot_config.control.action_scale)
        range_to_lower = torch.abs(dof_pos_lower_limits - default_joint_angles)
        range_to_upper = torch.abs(dof_pos_upper_limits - default_joint_angles)
        max_range = torch.maximum(range_to_lower, range_to_upper)
        action_scaling_factors = max_range / action_scale

        logger.info(f"Computed action scaling factors for {len(robot_config.dof_names)} DOFs")
        logger.info(f"Action scale: {action_scale}")
        logger.info(f"Scaling: {action_scaling_factors}")

        return action_scaling_factors


class OS_CALQLAgent(BaseAlgo):
    config: OS_CALQLConfig
    env: OS_CALQLEnv  # type: ignore[assignment]
    actor: Actor
    qnet: DoubleQCritic
    qnet_target: DoubleQCritic

    def __init__(
        self,
        env: BaseTask,
        config: OS_CALQLConfig,
        device: str,
        log_dir: str,
        multi_gpu_cfg: dict | None = None,
    ):
        wrapped_env = OS_CALQLEnv(env, config.actor_obs_keys, config.critic_obs_keys)
        super().__init__(wrapped_env, config, device, multi_gpu_cfg)  # type: ignore[arg-type]

        self.unwrapped_env = env
        self.log_dir = log_dir
        self.global_step = 0
        self.writer = TensorboardSummaryWriter(log_dir=self.log_dir, flush_secs=10)
        self.logging_helper = LoggingHelper(
            self.writer,
            self.log_dir,
            device=self.device,
            num_envs=self.env.num_envs,
            num_steps_per_env=config.logging_interval,
            num_learning_iterations=config.num_learning_iterations,
            is_main_process=self.is_main_process,
            num_gpus=self.gpu_world_size,
        )
        self.training_metrics = TensorAverageMeterDict()

        self.eval_step = max(1, config.eval_interval)
        self._num_repeat_actions = config.cql_num_action_samples
        self._temperature = config.cql_temperature
        self._cql_weight = config.cql_weight

        ## os-cql
        self.cql_gap_margin = config.cql_gap_margin
        self.cql_gap_softplus_tau = config.cql_gap_softplus_tau
        self._use_softplus = config.use_softplus

        self._offline_dataset_path = Path(config.offline_dataset_path)
        self._offline_dataset_reader: HDF5BlockReader | None = None
        self._offline_shuffle_buffer: RAMShuffleBuffer | None = None
        self._offline_gpu_cache: GPUTransitionCache | None = None
        self._offline_num_samples = 0
        self._critic_update_step = 0

        if config.cql_num_action_samples <= 0:
            raise ValueError(f"cql_num_action_samples must be > 0, got {config.cql_num_action_samples}")
        if config.cql_temperature <= 0.0:
            raise ValueError(f"cql_temperature must be > 0, got {config.cql_temperature}")
        if config.cql_weight < 0.0:
            raise ValueError(f"cql_weight must be >= 0, got {config.cql_weight}")
        if config.use_lagrange:
            if config.cql_target_action_gap < 0.0:
                raise ValueError(
                    f"cql_target_action_gap must be >= 0 in Lagrange mode, got {config.cql_target_action_gap}"
                )
            if config.cql_lagrange_learning_rate <= 0.0:
                raise ValueError(
                    "cql_lagrange_learning_rate must be > 0 when use_lagrange=True, "
                    f"got {config.cql_lagrange_learning_rate}"
                )
            if config.cql_lagrange_init <= 0.0:
                raise ValueError(f"cql_lagrange_init must be > 0, got {config.cql_lagrange_init}")
            if config.cql_lagrange_max <= 0.0:
                raise ValueError(f"cql_lagrange_max must be > 0, got {config.cql_lagrange_max}")
        if config.gamma <= 0.0 or config.gamma > 1.0:
            raise ValueError(f"gamma must be in (0, 1], got {config.gamma}")
        if config.tau <= 0.0 or config.tau > 1.0:
            raise ValueError(f"tau must be in (0, 1], got {config.tau}")
        if config.alpha_init <= 0.0:
            raise ValueError(f"alpha_init must be > 0, got {config.alpha_init}")
        if config.policy_frequency <= 0:
            raise ValueError(f"policy_frequency must be > 0, got {config.policy_frequency}")
        if not config.use_gpu_cache:
            if config.offline_block_size <= 0:
                raise ValueError(f"offline_block_size must be > 0, got {config.offline_block_size}")
            if config.offline_buffer_capacity <= 0:
                raise ValueError(f"offline_buffer_capacity must be > 0, got {config.offline_buffer_capacity}")
            if config.offline_block_size > config.offline_buffer_capacity:
                raise ValueError(
                    "offline_block_size must be <= offline_buffer_capacity, "
                    f"got block_size={config.offline_block_size}, capacity={config.offline_buffer_capacity}"
                )
            if config.offline_refill_threshold < 0 or config.offline_refill_threshold >= config.offline_buffer_capacity:
                raise ValueError(
                    "offline_refill_threshold must be in [0, offline_buffer_capacity), "
                    f"got threshold={config.offline_refill_threshold}, capacity={config.offline_buffer_capacity}"
                )

    def _validate_calql_offline_dataset(self) -> None:
        if not self.config.calql_use_mc_return:
            logger.warning("OS-CAL-QL mc_return calibration is disabled; agent will behave like OS-CQL/O2O.")
            return

        if not self._offline_dataset_path.exists():
            return

        with h5py.File(self._offline_dataset_path, "r") as h5_file:
            if "mc_return" not in h5_file:
                message = (
                    "OS-CAL-QL requires offline dataset key 'mc_return'. "
                    "Collect the dataset with fast_sac_episode_data or disable calql_require_mc_return."
                )
                if self.config.calql_require_mc_return:
                    raise KeyError(message)
                logger.warning(message)
                return

            num_samples = int(h5_file.attrs.get("num_samples", h5_file["mc_return"].shape[0]))
            if int(h5_file["mc_return"].shape[0]) < num_samples:
                raise ValueError(
                    f"Dataset key 'mc_return' is shorter than num_samples={num_samples}: "
                    f"shape={h5_file['mc_return'].shape}"
                )

            if self.config.calql_validate_complete_episodes:
                if "episode_data_complete" not in h5_file:
                    raise KeyError(
                        "OS-CAL-QL complete-episode validation requires key 'episode_data_complete'. "
                        "Collect the dataset with fast_sac_episode_data or set calql_validate_complete_episodes=False."
                    )
                complete = h5_file["episode_data_complete"][:num_samples]
                if not bool(complete.astype(bool).all()):
                    raise ValueError("Offline dataset contains incomplete episode rows; mc_return is not reliable.")

    def setup(self) -> None:
        logger.info("Setting up standalone CAL-QL/O2O agent")

        if self.is_multi_gpu and self.has_curricula_enabled():
            logger.info(f"Multi-GPU curriculum synchronization enabled across {self.gpu_world_size} GPUs")

        args = self.config
        device = self.device
        env = self.env

        algo_obs_dim_dict = self.env.observation_manager.get_obs_dims()
        algo_history_length_dict: Dict[str, int] = {}
        for group_cfg in self.env.observation_manager.cfg.groups.values():
            history_len = getattr(group_cfg, "history_length", 1)
            for term_name in group_cfg.terms:
                algo_history_length_dict[term_name] = history_len

        actor_obs_dim = 0
        self.actor_obs_indices: dict[str, dict[str, int]] = {}
        for obs_key in args.actor_obs_keys:
            history_len = algo_history_length_dict.get(obs_key, 1)
            obs_size = algo_obs_dim_dict[obs_key] * history_len
            self.actor_obs_indices[obs_key] = {
                "start": actor_obs_dim,
                "end": actor_obs_dim + obs_size,
                "size": obs_size,
            }
            actor_obs_dim += obs_size
        self.actor_obs_dim = actor_obs_dim

        critic_obs_dim = 0
        self.critic_obs_indices: dict[str, dict[str, int]] = {}
        for obs_key in args.critic_obs_keys:
            history_len = algo_history_length_dict.get(obs_key, 1)
            obs_size = algo_obs_dim_dict[obs_key] * history_len
            self.critic_obs_indices[obs_key] = {
                "start": critic_obs_dim,
                "end": critic_obs_dim + obs_size,
                "size": obs_size,
            }
            critic_obs_dim += obs_size
        self.critic_obs_dim = critic_obs_dim
        self._validate_calql_offline_dataset()
        logger.info(f"Offline dataset sampling backend: use_gpu_cache={args.use_gpu_cache}")
        if args.use_gpu_cache:
            if not torch.cuda.is_available():
                raise RuntimeError("use_gpu_cache=True requires CUDA, but no CUDA device is available.")
            self._offline_dataset_reader = None
            self._offline_shuffle_buffer = None
            self._offline_gpu_cache = GPUTransitionCache(
                self._offline_dataset_path,
                device=self.device,
                expected_observation_dim=self.actor_obs_dim,
                expected_action_dim=self.env.robot_config.actions_dim,
                expected_critic_observation_dim=self.critic_obs_dim,
            )
            self._offline_num_samples = self._offline_gpu_cache.num_samples
            estimated_vram_gib = self._offline_gpu_cache.total_bytes / float(1024**3)
            logger.info(
                f"Configured offline GPU transition cache with {self._offline_num_samples} samples."
            )
            logger.info(f"Offline GPU cache keys: {list(self._offline_gpu_cache.key_names)}")
            logger.info(f"Estimated offline GPU cache VRAM footprint: {estimated_vram_gib:.2f} GiB")
        else:
            self._offline_gpu_cache = None
            self._offline_dataset_reader = HDF5BlockReader(
                self._offline_dataset_path,
                expected_observation_dim=self.actor_obs_dim,
                expected_action_dim=self.env.robot_config.actions_dim,
                expected_critic_observation_dim=self.critic_obs_dim,
                pin_memory=False,
            )
            self._offline_num_samples = self._offline_dataset_reader.num_samples
            self._offline_shuffle_buffer = RAMShuffleBuffer(
                self._offline_dataset_reader,
                block_size=args.offline_block_size,
                capacity=args.offline_buffer_capacity,
                refill_threshold=args.offline_refill_threshold,
                pin_memory=args.offline_pin_memory and torch.cuda.is_available(),
                shuffle_block_order=args.offline_shuffle_block_order,
            )
            estimated_buffer_gib = self._offline_shuffle_buffer.capacity_bytes / float(1024**3)
            logger.info(
                "Configured offline RAM shuffle buffer: "
                f"block_size={args.offline_block_size}, "
                f"capacity={args.offline_buffer_capacity}, "
                f"refill_threshold={args.offline_refill_threshold}, "
                f"estimated_ram={estimated_buffer_gib:.2f} GiB"
            )

        self.scaler = GradScaler(enabled=args.amp)

        self.obs_normalization = args.obs_normalization
        if self.obs_normalization:
            self.obs_normalizer: nn.Module = EmpiricalNormalization(shape=actor_obs_dim, device=device)
            self.critic_obs_normalizer: nn.Module = EmpiricalNormalization(shape=critic_obs_dim, device=device)
        else:
            self.obs_normalizer = nn.Identity()
            self.critic_obs_normalizer = nn.Identity()

        n_act = self.env.robot_config.actions_dim
        action_scale = env._action_boundaries if args.use_tanh else torch.ones(n_act, device=device)
        action_bias = torch.zeros(n_act, device=device)

        actor_obs_keys = list(args.actor_obs_keys)
        if args.use_cnn_encoder:
            actor_obs_keys = [k for k in actor_obs_keys if k != args.encoder_obs_key]
        actor_cls = CNNActor if args.use_cnn_encoder else Actor
        self.actor = actor_cls(
            obs_indices=self.actor_obs_indices,
            obs_keys=actor_obs_keys,
            n_act=n_act,
            num_envs=env.num_envs,
            hidden_dim=args.actor_hidden_dim,
            log_std_max=args.log_std_max,
            log_std_min=args.log_std_min,
            use_tanh=args.use_tanh,
            use_layer_norm=args.use_layer_norm,
            device=device,
            action_scale=action_scale,
            action_bias=action_bias,
            encoder_obs_key=args.encoder_obs_key,
            encoder_obs_shape=args.encoder_obs_shape,
        )

        self.qnet = DoubleQCritic(
            obs_indices=self.critic_obs_indices,
            obs_keys=list(args.critic_obs_keys),
            n_act=n_act,
            hidden_dim=args.critic_hidden_dim,
            use_layer_norm=args.use_layer_norm,
            device=device,
        )
        self.qnet_target = DoubleQCritic(
            obs_indices=self.critic_obs_indices,
            obs_keys=list(args.critic_obs_keys),
            n_act=n_act,
            hidden_dim=args.critic_hidden_dim,
            use_layer_norm=args.use_layer_norm,
            device=device,
        )
        self.qnet_target.load_state_dict(self.qnet.state_dict())

        self.log_alpha = torch.tensor([math.log(args.alpha_init)], requires_grad=True, device=device)
        self.target_entropy = -float(n_act) * float(args.target_entropy_ratio)
        self.log_cql_alpha: torch.Tensor | None = None
        self.cql_alpha_optimizer: optim.Optimizer | None = None
        if args.use_lagrange:
            self.log_cql_alpha = torch.tensor(
                [math.log(args.cql_lagrange_init)],
                requires_grad=True,
                device=device,
            )

        self.actor_optimizer = optim.AdamW(
            self.actor.parameters(),
            lr=args.actor_learning_rate,
            weight_decay=args.weight_decay,
            fused=True,
            betas=(0.9, 0.95),
        )
        self.q_optimizer = optim.AdamW(
            self.qnet.parameters(),
            lr=args.critic_learning_rate,
            weight_decay=args.weight_decay,
            fused=True,
            betas=(0.9, 0.95),
        )
        self.alpha_optimizer = optim.AdamW(
            [self.log_alpha],
            lr=args.alpha_learning_rate,
            fused=True,
            betas=(0.9, 0.95),
        )
        if args.use_lagrange:
            assert self.log_cql_alpha is not None
            self.cql_alpha_optimizer = optim.AdamW(
                [self.log_cql_alpha],
                lr=args.cql_lagrange_learning_rate,
                fused=True,
                betas=(0.9, 0.95),
            )

        def _env_policy(obs: torch.Tensor, dones: torch.Tensor | None = None, deterministic: bool = False) -> torch.Tensor:
            return self.actor.explore(obs, dones=dones, deterministic=deterministic)

        self.policy = _env_policy
        logger.info(f"OS-CAL-QL dims: actor_obs_dim={actor_obs_dim}, critic_obs_dim={critic_obs_dim}, n_act={n_act}")

        if args.use_symmetry:
            self.symmetry_utils = SymmetryUtils(env._env)

        if self.is_multi_gpu:
            self._synchronize_model_parameters()


        self.online_replay_buffer = OnlineReplayBuffer(
            capacity=args.online_buffer_size,
            observation_dim=self.actor_obs_dim,
            critic_observation_dim=self.critic_obs_dim,
            action_dim=n_act,
            device=self.device,
        )
        self.online_replay_requires_complete_episodes = True
        self.online_env_steps = 0
        self.online_update_steps = 0
        self._online_obs: torch.Tensor | None = None
        self._online_critic_obs: torch.Tensor | None = None
        self._online_episode_buffers: list[list[TensorDict]] = [[] for _ in range(self.env.num_envs)]
        self._online_next_episode_id = 0
        self._online_completed_episode_count = 0
        logger.info(
            "Standalone CAL-QL/O2O baseline enabled: "
            f"offline_pretrain_steps={args.offline_pretrain_steps}, "
            f"online_total_steps={args.online_total_steps}, "
            f"online_warmup_steps={args.online_warmup_steps}, "
            f"mixing_ratio_schedule={args.mixing_ratio_schedule}"
        )

    @contextmanager
    def _maybe_amp(self):
        amp_dtype = torch.bfloat16 if self.config.amp_dtype == "bf16" else torch.float16
        with autocast(device_type="cuda", dtype=amp_dtype, enabled=self.config.amp):
            yield

    def _synchronize_model_parameters(self) -> None:
        for param in self.actor.parameters():
            torch.distributed.broadcast(param.data, src=0)
        for param in self.qnet.parameters():
            torch.distributed.broadcast(param.data, src=0)
        torch.distributed.broadcast(self.log_alpha.data, src=0)
        if self.config.use_lagrange and self.log_cql_alpha is not None:
            torch.distributed.broadcast(self.log_cql_alpha.data, src=0)
        self.qnet_target.load_state_dict(self.qnet.state_dict())
        logger.info(f"Synchronized OS-CAL-QL model parameters across {self.gpu_world_size} GPUs")

    def _all_reduce_model_grads(self, model: nn.Module) -> None:
        if not self.is_multi_gpu:
            return
        grads = [p.grad.view(-1) for p in model.parameters() if p.grad is not None]
        if not grads:
            return
        flat = torch.cat(grads)
        torch.distributed.all_reduce(flat, op=torch.distributed.ReduceOp.SUM)
        flat /= self.gpu_world_size
        offset = 0
        for p in model.parameters():
            if p.grad is not None:
                n = p.numel()
                p.grad.copy_(flat[offset : offset + n].view_as(p.grad))
                offset += n

    def _soft_update_q_target(self) -> None:
        with torch.no_grad():
            src_ps = [p.data for p in self.qnet.parameters()]
            tgt_ps = [p.data for p in self.qnet_target.parameters()]
            torch._foreach_mul_(tgt_ps, 1.0 - self.config.tau)
            torch._foreach_add_(tgt_ps, src_ps, alpha=self.config.tau)

    @torch.no_grad()
    def _compute_action_ood_stats(self, data: TensorDict) -> dict[str, torch.Tensor]:
        """Compute per-dimension dataset-vs-policy action coverage stats in env/scaled action space."""
        dataset_actions = data["actions"]  # [B, action_dim] in env/scaled action space
        actor_observations = data["observations"]  # [B, actor_obs_dim]

        policy_actions = self.actor(actor_observations)[0]  # [B, action_dim] in env/scaled action space
        dataset_actions = dataset_actions.float()
        policy_actions = policy_actions.float()

        quantiles = torch.tensor([0.01, 0.50, 0.99], device=dataset_actions.device, dtype=dataset_actions.dtype)
        dataset_q = torch.quantile(dataset_actions, q=quantiles, dim=0)  # [3, action_dim]
        policy_q = torch.quantile(policy_actions, q=quantiles, dim=0)  # [3, action_dim]

        dataset_p1, dataset_p50, dataset_p99 = dataset_q[0], dataset_q[1], dataset_q[2]
        policy_p1, policy_p50, policy_p99 = policy_q[0], policy_q[1], policy_q[2]

        # Positive overflow means policy exceeds dataset support band.
        upper_overflow = torch.clamp(policy_p99 - dataset_p99, min=0.0)
        lower_overflow = torch.clamp(dataset_p1 - policy_p1, min=0.0)

        stats: dict[str, torch.Tensor] = {
            "action_ood/mean_upper_overflow": upper_overflow.abs().mean(),
            "action_ood/mean_lower_overflow": lower_overflow.abs().mean(),
            "action_ood/max_upper_overflow": upper_overflow.max(),
            "action_ood/max_lower_overflow": lower_overflow.max(),
            "action_ood/policy_abs_action_mean": policy_actions.abs().mean(),
            "action_ood/dataset_abs_action_mean": dataset_actions.abs().mean(),
        }

        num_detail_dims = min(4, int(dataset_actions.shape[-1]))
        for dim_idx in range(num_detail_dims):
            stats[f"action_ood/dim{dim_idx}_dataset_p1"] = dataset_p1[dim_idx]
            stats[f"action_ood/dim{dim_idx}_dataset_p50"] = dataset_p50[dim_idx]
            stats[f"action_ood/dim{dim_idx}_dataset_p99"] = dataset_p99[dim_idx]
            stats[f"action_ood/dim{dim_idx}_policy_p1"] = policy_p1[dim_idx]
            stats[f"action_ood/dim{dim_idx}_policy_p50"] = policy_p50[dim_idx]
            stats[f"action_ood/dim{dim_idx}_policy_p99"] = policy_p99[dim_idx]
            stats[f"action_ood/dim{dim_idx}_upper_overflow"] = upper_overflow[dim_idx]
            stats[f"action_ood/dim{dim_idx}_lower_overflow"] = lower_overflow[dim_idx]

        return stats

    def _update_q(
            self,
            data: TensorDict,
        ) -> tuple[
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
        ]:
            args = self.config
            scaler = self.scaler
            
            with self._maybe_amp():
                observations = data["observations"]
                next_observations = data["next"]["observations"]
                critic_observations = data["critic_observations"]
                next_critic_observations = data["next"]["critic_observations"]
                dataset_actions = data["actions"]
                rewards = data["next"]["rewards"]
                mc_returns = data["mc_return"].to(dtype=dataset_actions.dtype)
                dones = data["next"]["dones"].bool()
                truncations = data["next"]["truncations"].bool()
                bootstrap = (truncations | ~dones).float()

                alpha = self.log_alpha.exp().detach()

                with torch.no_grad():
                    next_actions, next_log_probs = self.actor.get_actions_and_log_probs(next_observations)
                    discount = args.gamma ** data["next"]["effective_n_steps"]
                    next_q1_target, next_q2_target = self.qnet_target(next_critic_observations, next_actions)
                    next_target_min_q = torch.minimum(next_q1_target, next_q2_target)
                    q_target = rewards + discount * bootstrap * (next_target_min_q - alpha * next_log_probs)
                    target_value_max = q_target.max()
                    target_value_min = q_target.min()

                q1, q2 = self.qnet(critic_observations, dataset_actions)
                bellman_loss = F.mse_loss(q1, q_target) + F.mse_loss(q2, q_target)

                q_data_mean = 0.5 * (q1.mean() + q2.mean())
                q_data_min = torch.minimum(q1, q2)
                q_data_minus_mc_return = (q_data_min.detach() - mc_returns).mean()
                mc_return_mean = mc_returns.mean()
                curr_boundrate = torch.zeros((), device=self.device, dtype=bellman_loss.dtype)
                next_boundrate = torch.zeros((), device=self.device, dtype=bellman_loss.dtype)
                active_rate = torch.zeros((), device=self.device, dtype=bellman_loss.dtype)
                rand_q_mean = torch.zeros((), device=self.device, dtype=bellman_loss.dtype)
                curr_q_mean = torch.zeros((), device=self.device, dtype=bellman_loss.dtype)
                next_q_mean = torch.zeros((), device=self.device, dtype=bellman_loss.dtype)
                with torch.no_grad():
                    pi_actions_det = self.actor(observations)[0]
                    q1_pi_det, q2_pi_det = self.qnet(critic_observations, pi_actions_det)
                    q_pi_minus_q_data = (
                        torch.minimum(q1_pi_det, q2_pi_det) - torch.minimum(q1.detach(), q2.detach())
                    ).mean()

                if self._cql_weight > 0.0:
                    batch_size = dataset_actions.shape[0]
                    num_repeat = self._num_repeat_actions

                    expanded_obs = observations[:, None, :].expand(batch_size, num_repeat, -1).reshape(
                        batch_size * num_repeat, -1
                    )
                    expanded_critic_obs = critic_observations[:, None, :].expand(
                        batch_size, num_repeat, -1
                    ).reshape(batch_size * num_repeat, -1)
                    expanded_next_obs = next_observations[:, None, :].expand(
                        batch_size, num_repeat, -1
                    ).reshape(batch_size * num_repeat, -1)

                    with torch.no_grad():
                        curr_actions, curr_logp = self.actor.get_actions_and_log_probs(expanded_obs)
                        next_actions_rep, next_logp = self.actor.get_actions_and_log_probs(expanded_next_obs)

                    action_scale = self.actor.action_scale.to(device=self.device, dtype=dataset_actions.dtype)
                    action_bias = self.actor.action_bias.to(device=self.device, dtype=dataset_actions.dtype)
                    rand_actions = torch.empty(
                        batch_size * num_repeat,
                        dataset_actions.shape[-1],
                        device=self.device,
                        dtype=dataset_actions.dtype,
                    ).uniform_(-1.0, 1.0)
                    if self.config.use_tanh:
                        rand_actions = rand_actions * action_scale + action_bias

                    q1_rand, q2_rand = self.qnet(expanded_critic_obs, rand_actions)
                    q1_curr, q2_curr = self.qnet(expanded_critic_obs, curr_actions)
                    q1_next, q2_next = self.qnet(expanded_critic_obs, next_actions_rep)

                    q1_rand = q1_rand.view(batch_size, num_repeat)
                    q2_rand = q2_rand.view(batch_size, num_repeat)
                    q1_curr = q1_curr.view(batch_size, num_repeat)
                    q2_curr = q2_curr.view(batch_size, num_repeat)
                    q1_next = q1_next.view(batch_size, num_repeat)
                    q2_next = q2_next.view(batch_size, num_repeat)
                    curr_logp = curr_logp.view(batch_size, num_repeat)
                    next_logp = next_logp.view(batch_size, num_repeat)

                    if args.calql_use_mc_return:
                        calibration_floor = mc_returns[:, None].to(dtype=q1_rand.dtype)
                        with torch.no_grad():
                            curr_boundrate = torch.stack(
                                [
                                    (q1_curr < calibration_floor).float().mean(),
                                    (q2_curr < calibration_floor).float().mean(),
                                ]
                            ).mean()
                            next_boundrate = torch.stack(
                                [
                                    (q1_next < calibration_floor).float().mean(),
                                    (q2_next < calibration_floor).float().mean(),
                                ]
                            ).mean()
                        q1_curr_lse = torch.maximum(q1_curr, calibration_floor)
                        q2_curr_lse = torch.maximum(q2_curr, calibration_floor)
                        q1_next_lse = torch.maximum(q1_next, calibration_floor)
                        q2_next_lse = torch.maximum(q2_next, calibration_floor)
                    else:
                        q1_curr_lse = q1_curr
                        q2_curr_lse = q2_curr
                        q1_next_lse = q1_next
                        q2_next_lse = q2_next
                    q1_rand_lse = q1_rand
                    q2_rand_lse = q2_rand
                    if self.config.use_tanh:
                        random_density = (
                            math.log(0.5) * dataset_actions.shape[-1]
                            - torch.log(action_scale + 1e-6).sum()
                        )
                    else:
                        random_density = math.log(0.5) * dataset_actions.shape[-1]

                    cat_q1 = torch.cat(
                        [
                            q1_rand_lse - random_density,
                            q1_curr_lse - curr_logp,
                            q1_next_lse - next_logp,
                        ],
                        dim=1,
                    )
                    cat_q2 = torch.cat(
                        [
                            q2_rand_lse - random_density,
                            q2_curr_lse - curr_logp,
                            q2_next_lse - next_logp,
                        ],
                        dim=1,
                    )
                    ## os-cql

                    lse1 = torch.logsumexp(cat_q1 / self._temperature, dim=1) * self._temperature
                    lse2 = torch.logsumexp(cat_q2 / self._temperature, dim=1) * self._temperature

                    assert lse1.shape == q1.shape, (lse1.shape, q1.shape)
                    assert lse2.shape == q2.shape, (lse2.shape, q2.shape)
                    
                    raw_gap1  = lse1- q1
                    raw_gap2  = lse2- q2
                    
                    with torch.no_grad():
                        active_rate1 = (raw_gap1 > self.cql_gap_margin).float().mean()
                        active_rate2 = (raw_gap2 > self.cql_gap_margin).float().mean()
                        active_rate = 0.5*active_rate1+0.5*active_rate2

                    if self._use_softplus:
                        diff1 = self.cql_gap_softplus_tau * F.softplus(
                            (raw_gap1 - self.cql_gap_margin) / self.cql_gap_softplus_tau
                        )
                        diff2 = self.cql_gap_softplus_tau * F.softplus(
                            (raw_gap2 - self.cql_gap_margin) / self.cql_gap_softplus_tau
                        )
                    else:
                        diff1 = F.relu(raw_gap1 - self.cql_gap_margin)
                        diff2 = F.relu(raw_gap2 - self.cql_gap_margin)

                    cql1_loss = diff1.mean()
                    cql2_loss = diff2.mean()
                    cql_gap = 0.5 * (cql1_loss + cql2_loss)
                    rand_q_mean = 0.5 * ((q1_rand - random_density).mean() + (q2_rand - random_density).mean())
                    curr_q_mean = 0.5 * ((q1_curr - curr_logp).mean() + (q2_curr - curr_logp).mean())
                    next_q_mean = 0.5 * ((q1_next - next_logp).mean() + (q2_next - next_logp).mean())

                    if args.use_lagrange and self.log_cql_alpha is not None:
                        cql_alpha = self.log_cql_alpha.exp().detach().clamp(max=args.cql_lagrange_max)
                        target_gap = torch.tensor(args.cql_target_action_gap, device=self.device, dtype=bellman_loss.dtype)
                        conservative_loss = cql_alpha * self._cql_weight * (
                            (cql1_loss - target_gap) + (cql2_loss - target_gap)
                        )
                    else:
                        conservative_loss = self._cql_weight * (cql1_loss + cql2_loss)
                else:
                    conservative_loss = torch.zeros((), device=self.device, dtype=bellman_loss.dtype)
                    cql_gap = torch.zeros((), device=self.device, dtype=bellman_loss.dtype)

                q_loss = bellman_loss + conservative_loss

            self.q_optimizer.zero_grad(set_to_none=True)
            scaler.scale(q_loss).backward()

            if self.is_multi_gpu:
                self._all_reduce_model_grads(self.qnet)

            scaler.unscale_(self.q_optimizer)
            if args.max_grad_norm > 0:
                q_grad_norm = torch.nn.utils.clip_grad_norm_(self.qnet.parameters(), args.max_grad_norm)
            else:
                q_grad_norm = torch.tensor(0.0, device=self.device)

            scaler.step(self.q_optimizer)
            scaler.update()

            alpha_loss = torch.tensor(0.0, device=self.device)
            if self.config.use_autotune:
                self.alpha_optimizer.zero_grad(set_to_none=True)
                with self._maybe_amp():
                    _, log_probs = self.actor.get_actions_and_log_probs(observations)
                    alpha_loss = (-self.log_alpha.exp() * (log_probs.detach() + self.target_entropy)).mean()
                scaler.scale(alpha_loss).backward()

                if self.is_multi_gpu and self.log_alpha.grad is not None:
                    torch.distributed.all_reduce(self.log_alpha.grad.data, op=torch.distributed.ReduceOp.SUM)
                    self.log_alpha.grad.data.copy_(self.log_alpha.grad.data / self.gpu_world_size)

                scaler.unscale_(self.alpha_optimizer)
                scaler.step(self.alpha_optimizer)
                scaler.update()

            return (
                rewards.mean().detach(),
                q_grad_norm.detach(),
                q_loss.detach(),
                target_value_max.detach(),
                target_value_min.detach(),
                alpha_loss.detach(),
                conservative_loss.detach(),
                bellman_loss.detach(),
                cql_gap.detach(),
                q_data_mean.detach(),
                q_pi_minus_q_data.detach(),
                rand_q_mean.detach(),
                curr_q_mean.detach(),
                next_q_mean.detach(),
                active_rate.detach(),
                mc_return_mean.detach(),
                q_data_minus_mc_return.detach(),
                curr_boundrate.detach(),
                next_boundrate.detach(),
            )

    def _update_cql_lagrange(self, cql_gap: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Update CQL Lagrange multiplier outside compiled critic step to avoid double-backward in torch.compile."""
        if (
            not self.config.use_lagrange
            or self._cql_weight <= 0.0
        ):
            zero = torch.tensor(0.0, device=self.device)
            return zero, zero
        if self.log_cql_alpha is None or self.cql_alpha_optimizer is None:
            raise RuntimeError(
                "OS-CAL-QL Lagrange is enabled but log_cql_alpha/cql_alpha_optimizer is not initialized. "
                "Check setup() and config.use_lagrange."
            )

        target_gap = torch.tensor(
            self.config.cql_target_action_gap,
            device=self.device,
            dtype=cql_gap.dtype,
        )
        cql_alpha = self.log_cql_alpha.exp().clamp(max=self.config.cql_lagrange_max)
        # Equivalent to:
        # -0.5 * alpha * w * ((diff1 - tau) + (diff2 - tau))
        # because cql_gap = 0.5 * (diff1 + diff2)
        cql_alpha_loss = -self._cql_weight * cql_alpha * (cql_gap.detach() - target_gap)

        self.cql_alpha_optimizer.zero_grad(set_to_none=True)
        cql_alpha_loss.backward()

        if self.is_multi_gpu and self.log_cql_alpha.grad is not None:
            torch.distributed.all_reduce(self.log_cql_alpha.grad.data, op=torch.distributed.ReduceOp.SUM)
            self.log_cql_alpha.grad.data.copy_(self.log_cql_alpha.grad.data / self.gpu_world_size)

        self.cql_alpha_optimizer.step()
        with torch.no_grad():
            self.log_cql_alpha.data.clamp_(max=math.log(self.config.cql_lagrange_max))
            cql_alpha_value = self.log_cql_alpha.exp().clamp(max=self.config.cql_lagrange_max).mean()
        return cql_alpha_value.detach(), cql_alpha_loss.detach().mean()

    def _update_actor(
        self,
        data: TensorDict,
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
    ]:
        args = self.config
        scaler = self.scaler

        with self._maybe_amp():
            actor_observations = data["observations"]  # [B, actor_obs_dim]
            critic_observations = data["critic_observations"]  # [B, critic_obs_dim]

            _, _, log_std = self.actor(actor_observations)  # _, _, [B, act_dim]
            actions, log_probs = self.actor.get_actions_and_log_probs(actor_observations)  # [B, act_dim], [B]
            with torch.no_grad():
                action_std = log_std.exp().mean()
                policy_entropy = -log_probs.mean()

            q1_pi, q2_pi = self.qnet(critic_observations, actions)
            qf_value = torch.minimum(q1_pi, q2_pi)
            actor_rl_loss = (self.log_alpha.exp().detach() * log_probs - qf_value).mean()

        self.actor_optimizer.zero_grad(set_to_none=True)
        scaler.scale(actor_rl_loss).backward()

        if self.is_multi_gpu:
            self._all_reduce_model_grads(self.actor)

        scaler.unscale_(self.actor_optimizer)
        if args.max_grad_norm > 0:
            actor_grad_norm = torch.nn.utils.clip_grad_norm_(self.actor.parameters(), args.max_grad_norm)
        else:
            actor_grad_norm = torch.tensor(0.0, device=self.device)

        scaler.step(self.actor_optimizer)
        scaler.update()

        return (
            actor_grad_norm.detach(),
            actor_rl_loss.detach(),
            policy_entropy.detach(),
            action_std.detach(),
        )

    def _sample_offline_batch(
        self,
        batch_size: int,
        normalize_obs,
        normalize_critic_obs,
    ) -> TensorDict:
        if self._offline_gpu_cache is not None:
            batch = self._offline_gpu_cache.sample(batch_size=batch_size)
        else:
            if self._offline_shuffle_buffer is None:
                raise RuntimeError("Offline shuffle buffer is not initialized. Call setup() before offline_learn().")
            batch = self._offline_shuffle_buffer.sample(batch_size=batch_size)
            batch = batch_to_device(batch, device=self.device, non_blocking=True)

        if self.config.use_symmetry:
            augmented_batch: Dict[str, torch.Tensor | Dict[str, torch.Tensor]] = {"next": {}}
            augmented_batch["observations"] = self.symmetry_utils.augment_observations(
                obs=batch["observations"],
                env=self.env,
                obs_list=self.config.actor_obs_keys,
            )
            augmented_batch["actions"] = self.symmetry_utils.augment_actions(actions=batch["actions"])
            assert isinstance(augmented_batch["next"], dict)
            augmented_batch["next"]["observations"] = self.symmetry_utils.augment_observations(
                obs=batch["next"]["observations"],
                env=self.env,
                obs_list=self.config.actor_obs_keys,
            )
            augmented_batch["critic_observations"] = self.symmetry_utils.augment_observations(
                obs=batch["critic_observations"],
                env=self.env,
                obs_list=self.config.critic_obs_keys,
            )
            augmented_batch["next"]["critic_observations"] = self.symmetry_utils.augment_observations(
                obs=batch["next"]["critic_observations"],
                env=self.env,
                obs_list=self.config.critic_obs_keys,
            )
            observations_tensor = augmented_batch["observations"]
            assert isinstance(observations_tensor, torch.Tensor)
            num_aug = int(observations_tensor.shape[0] / batch["next"]["rewards"].shape[0])
            augmented_batch["next"]["rewards"] = batch["next"]["rewards"].repeat(num_aug)  # type: ignore[index]
            augmented_batch["next"]["dones"] = batch["next"]["dones"].repeat(num_aug)  # type: ignore[index]
            augmented_batch["next"]["truncations"] = batch["next"]["truncations"].repeat(num_aug)  # type: ignore[index]
            augmented_batch["next"]["effective_n_steps"] = batch["next"]["effective_n_steps"].repeat(
                num_aug
            )  # type: ignore[index]
            augmented_batch["mc_return"] = batch["mc_return"].repeat(num_aug)
            batch = augmented_batch

        batch = apply_observation_normalization(batch, normalize_obs, normalize_critic_obs)
        effective_batch_size = int(batch["observations"].shape[0])
        next_batch = {
            "observations": batch["next"]["observations"],
            "critic_observations": batch["next"]["critic_observations"],
            "rewards": batch["next"]["rewards"],
            "truncations": batch["next"]["truncations"].to(torch.long),
            "dones": batch["next"]["dones"].to(torch.long),
            "effective_n_steps": batch["next"]["effective_n_steps"],
        }
        return TensorDict(
            {
                "observations": batch["observations"],
                "actions": batch["actions"],
                "critic_observations": batch["critic_observations"],
                "mc_return": batch["mc_return"],
                "next": next_batch,
            },
            batch_size=effective_batch_size,
            device=self.device,
        )


    def reset_online_rollout_state(self) -> None:
        self._online_obs = None
        self._online_critic_obs = None
        if hasattr(self, "_online_episode_buffers"):
            self._online_episode_buffers = [[] for _ in range(self.env.num_envs)]

    def _ensure_online_rollout_state(self) -> None:
        if self._online_obs is not None and self._online_critic_obs is not None:
            return
        obs, critic_obs = self.env.reset_with_critic_obs()
        self._online_obs = torch.as_tensor(obs, device=self.device, dtype=torch.float32)
        self._online_critic_obs = torch.as_tensor(critic_obs, device=self.device, dtype=torch.float32)

    def _offline_ratio(self) -> float:
        if self.config.mixing_ratio_schedule == "fixed":
            ratio = self.config.offline_mixing_ratio
        elif self.config.mixing_ratio_schedule == "linear":
            anneal_steps = max(1, int(self.config.mixing_anneal_steps))
            progress = min(max(self.online_update_steps, 0) / anneal_steps, 1.0)
            ratio = self.config.offline_mixing_start + progress * (
                self.config.offline_mixing_end - self.config.offline_mixing_start
            )
        else:
            raise ValueError(f"Unknown mixing_ratio_schedule={self.config.mixing_ratio_schedule!r}")
        return min(max(float(ratio), 0.0), 1.0)

    def _policy_actions(self, obs: torch.Tensor, *, random_actions: bool) -> torch.Tensor:
        if random_actions:
            action_scale = self.actor.action_scale.to(device=self.device, dtype=torch.float32)
            action_bias = self.actor.action_bias.to(device=self.device, dtype=torch.float32)
            actions = torch.empty(
                obs.shape[0],
                self.env.robot_config.actions_dim,
                device=self.device,
                dtype=torch.float32,
            ).uniform_(-1.0, 1.0)
            return actions * action_scale + action_bias if self.config.use_tanh else actions

        with torch.no_grad(), self._maybe_amp():
            if self.obs_normalization:
                normalized_obs = self.obs_normalizer(obs, update=False)
            else:
                normalized_obs = obs
            return self.actor.explore(normalized_obs, deterministic=False).float()

    def _compute_online_mc_returns(self, rewards: torch.Tensor) -> torch.Tensor:
        gamma = self.config.calql_mc_gamma
        discount = float(self.config.gamma if gamma is None else gamma)
        mc_returns = torch.empty_like(rewards)
        running_return = torch.zeros((), dtype=rewards.dtype, device=rewards.device)
        for step_idx in range(rewards.numel() - 1, -1, -1):
            running_return = rewards[step_idx] + discount * running_return
            mc_returns[step_idx] = running_return
        return mc_returns

    def _append_online_episode_transitions(
        self,
        transition: TensorDict,
        *,
        dones: torch.Tensor,
        truncations: torch.Tensor,
    ) -> None:
        for env_id in range(self.env.num_envs):
            self._online_episode_buffers[env_id].append(transition[env_id : env_id + 1].clone())

        finished_mask = dones.to(device=self.device, dtype=torch.bool).flatten() | truncations.to(
            device=self.device,
            dtype=torch.bool,
        ).flatten()
        finished_envs = finished_mask.nonzero(as_tuple=False).flatten()
        for env_id_tensor in finished_envs:
            self._flush_online_episode(int(env_id_tensor.item()))

    def _flush_online_episode(self, env_id: int) -> None:
        episode_steps = self._online_episode_buffers[env_id]
        if not episode_steps:
            return

        episode = torch.cat(episode_steps, dim=0)
        rewards = episode["next"]["rewards"].to(device=self.device, dtype=torch.float32).reshape(-1)
        num_steps = int(rewards.numel())
        mc_returns = self._compute_online_mc_returns(rewards)

        episode["mc_return"] = mc_returns
        episode["episode_id"] = torch.full(
            (num_steps,),
            self._online_next_episode_id,
            device=self.device,
            dtype=torch.long,
        )
        episode["episode_return"] = torch.full(
            (num_steps,),
            float(rewards.sum().detach().item()),
            device=self.device,
            dtype=torch.float32,
        )
        episode["episode_length"] = torch.full((num_steps,), num_steps, device=self.device, dtype=torch.long)
        episode["episode_data_complete"] = torch.ones((num_steps,), device=self.device, dtype=torch.bool)

        self.online_replay_buffer.add(episode)
        self._online_episode_buffers[env_id] = []
        self._online_next_episode_id += 1
        self._online_completed_episode_count += 1

    def collect_online_steps(self, num_steps: int | None = None) -> int:
        steps_to_collect = int(num_steps if num_steps is not None else self.config.online_collect_steps)
        if steps_to_collect <= 0:
            return 0

        if hasattr(self.env, "set_is_training"):
            self.env.set_is_training()
        self._ensure_online_rollout_state()
        assert self._online_obs is not None
        assert self._online_critic_obs is not None

        collected_steps = 0
        for _ in range(steps_to_collect):
            use_random_actions = (
                self.config.online_random_warmup
                and self.online_env_steps < self.config.online_warmup_steps
            )
            obs = self._online_obs
            critic_obs = self._online_critic_obs
            actions = self._policy_actions(obs, random_actions=use_random_actions)

            with self.logging_helper.record_collection_time():
                next_obs, rewards, dones, infos = self.env.step(actions)
                self.logging_helper.update_episode_stats(rewards, dones, infos)

            next_critic_obs = infos["observations"]["critic"]
            truncations = infos["time_outs"]
            done_mask = dones.to(device=self.device, dtype=torch.bool)
            transition_next_obs = torch.where(
                done_mask[:, None],
                infos["observations"]["final"]["actor_obs"],
                next_obs,
            )
            transition_next_critic_obs = torch.where(
                done_mask[:, None],
                infos["observations"]["final"]["critic_obs"],
                next_critic_obs,
            )
            transition = TensorDict(
                {
                    "observations": obs,
                    "actions": actions,
                    "critic_observations": critic_obs,
                    "next": {
                        "observations": transition_next_obs,
                        "critic_observations": transition_next_critic_obs,
                        "rewards": rewards.to(device=self.device, dtype=torch.float32),
                        "dones": dones.to(device=self.device, dtype=torch.long),
                        "truncations": truncations.to(device=self.device, dtype=torch.long),
                        "effective_n_steps": torch.ones(self.env.num_envs, device=self.device, dtype=torch.long),
                    },
                },
                batch_size=(self.env.num_envs,),
                device=self.device,
            )
            self._append_online_episode_transitions(
                transition,
                dones=dones,
                truncations=truncations,
            )
            self._online_obs = next_obs
            self._online_critic_obs = next_critic_obs
            self.online_env_steps += 1
            collected_steps += 1

        return collected_steps

    def _prepare_online_batch(
        self,
        batch: dict[str, Any],
        normalize_obs,
        normalize_critic_obs,
    ) -> TensorDict:
        if self.config.use_symmetry:
            augmented_batch: Dict[str, torch.Tensor | Dict[str, torch.Tensor]] = {"next": {}}
            augmented_batch["observations"] = self.symmetry_utils.augment_observations(
                obs=batch["observations"],
                env=self.env,
                obs_list=self.config.actor_obs_keys,
            )
            augmented_batch["actions"] = self.symmetry_utils.augment_actions(actions=batch["actions"])
            assert isinstance(augmented_batch["next"], dict)
            augmented_batch["next"]["observations"] = self.symmetry_utils.augment_observations(
                obs=batch["next"]["observations"],
                env=self.env,
                obs_list=self.config.actor_obs_keys,
            )
            augmented_batch["critic_observations"] = self.symmetry_utils.augment_observations(
                obs=batch["critic_observations"],
                env=self.env,
                obs_list=self.config.critic_obs_keys,
            )
            augmented_batch["next"]["critic_observations"] = self.symmetry_utils.augment_observations(
                obs=batch["next"]["critic_observations"],
                env=self.env,
                obs_list=self.config.critic_obs_keys,
            )
            observations_tensor = augmented_batch["observations"]
            assert isinstance(observations_tensor, torch.Tensor)
            num_aug = int(observations_tensor.shape[0] / batch["next"]["rewards"].shape[0])
            augmented_batch["next"]["rewards"] = batch["next"]["rewards"].repeat(num_aug)  # type: ignore[index]
            augmented_batch["next"]["dones"] = batch["next"]["dones"].repeat(num_aug)  # type: ignore[index]
            augmented_batch["next"]["truncations"] = batch["next"]["truncations"].repeat(num_aug)  # type: ignore[index]
            augmented_batch["next"]["effective_n_steps"] = batch["next"]["effective_n_steps"].repeat(
                num_aug
            )  # type: ignore[index]
            augmented_batch["mc_return"] = batch["mc_return"].repeat(num_aug)
            batch = augmented_batch  # type: ignore[assignment]

        batch = apply_observation_normalization(batch, normalize_obs, normalize_critic_obs)
        effective_batch_size = int(batch["observations"].shape[0])
        next_batch = {
            "observations": batch["next"]["observations"],
            "critic_observations": batch["next"]["critic_observations"],
            "rewards": batch["next"]["rewards"],
            "truncations": batch["next"]["truncations"].to(torch.long),
            "dones": batch["next"]["dones"].to(torch.long),
            "effective_n_steps": batch["next"]["effective_n_steps"],
        }
        return TensorDict(
            {
                "observations": batch["observations"],
                "actions": batch["actions"],
                "critic_observations": batch["critic_observations"],
                "mc_return": batch["mc_return"],
                "next": next_batch,
            },
            batch_size=effective_batch_size,
            device=self.device,
        )

    def _sample_online_batch(self, batch_size: int, normalize_obs, normalize_critic_obs) -> TensorDict:
        batch = self.online_replay_buffer.sample(batch_size=batch_size)
        return self._prepare_online_batch(batch, normalize_obs, normalize_critic_obs)

    def _sample_mixed_batch(
        self,
        batch_size: int,
        normalize_obs,
        normalize_critic_obs,
    ) -> tuple[TensorDict, int, int, float]:
        if len(self.online_replay_buffer) <= 0:
            data = self._sample_offline_batch(
                batch_size=batch_size,
                normalize_obs=normalize_obs,
                normalize_critic_obs=normalize_critic_obs,
            )
            return data, batch_size, 0, 1.0

        offline_ratio = self._offline_ratio()
        offline_batch_size = int(round(batch_size * offline_ratio))
        offline_batch_size = min(max(offline_batch_size, 0), batch_size)
        online_batch_size = batch_size - offline_batch_size
        if online_batch_size == 0 and batch_size > 1:
            online_batch_size = 1
            offline_batch_size = batch_size - 1

        batches: list[TensorDict] = []
        if offline_batch_size > 0:
            batches.append(
                self._sample_offline_batch(
                    batch_size=offline_batch_size,
                    normalize_obs=normalize_obs,
                    normalize_critic_obs=normalize_critic_obs,
                )
            )
        if online_batch_size > 0:
            batches.append(
                self._sample_online_batch(
                    batch_size=online_batch_size,
                    normalize_obs=normalize_obs,
                    normalize_critic_obs=normalize_critic_obs,
                )
            )

        if len(batches) == 1:
            return batches[0], offline_batch_size, online_batch_size, offline_ratio
        return torch.cat(batches, dim=0), offline_batch_size, online_batch_size, offline_ratio

    def _online_o2o_log_dict(self) -> dict[str, dict[str, float]]:
        o2o_metrics = {
            "phase_code": 1.0,
            "source_code": 1.0,
            "online_env_steps": float(self.online_env_steps),
            "online_update_steps": float(self.online_update_steps),
            "online_buffer_size": float(len(self.online_replay_buffer)),
        }
        if len(self.logging_helper.rewbuffer) > 0:
            o2o_metrics["episode_return_mean"] = float(statistics.mean(self.logging_helper.rewbuffer))
        if len(self.logging_helper.lenbuffer) > 0:
            o2o_metrics["episode_length_mean"] = float(statistics.mean(self.logging_helper.lenbuffer))
        return {"O2O": o2o_metrics}

    def online_learn(self, max_steps: int | None = None) -> None:
        args = self.config
        if max_steps is None:
            max_steps = args.eval_interval if args.eval_interval > 0 else args.online_total_steps
        if max_steps <= 0:
            return
        if len(self.online_replay_buffer) <= 0:
            raise RuntimeError("Online replay buffer is empty. Run collect_online_steps() before online_learn().")

        target_step = self.global_step + int(max_steps)
        if args.compile:
            if not hasattr(self, "_compiled_update_q"):
                self._compiled_update_q = torch.compile(self._update_q)
                self._compiled_update_actor = torch.compile(self._update_actor)
            update_q = self._compiled_update_q
            update_actor = self._compiled_update_actor
        else:
            update_q = self._update_q
            update_actor = self._update_actor

        normalize_obs = self.obs_normalizer.forward
        normalize_critic_obs = self.critic_obs_normalizer.forward

        progress_total = max(target_step - self.global_step, 0)
        show_progress = self.is_main_process and progress_total >= max(10, int(args.logging_interval))
        pbar = tqdm.tqdm(total=progress_total, initial=0, leave=False, disable=not show_progress)
        while self.global_step < target_step:
            self.global_step += 1
            self.online_update_steps += 1

            if self.is_multi_gpu:
                self._synchronize_curriculum_metrics()

            batch_size = max(args.batch_size // self.gpu_world_size, 1)
            with self.logging_helper.record_learn_time():
                for _ in range(1): #range(args.num_updates):
                    data, offline_bs, online_bs, offline_ratio = self._sample_mixed_batch(
                        batch_size=batch_size,
                        normalize_obs=normalize_obs,
                        normalize_critic_obs=normalize_critic_obs,
                    )
                    (
                        reward_mean,
                        q_grad_norm,
                        q_loss,
                        q_target_max,
                        q_target_min,
                        alpha_loss,
                        conservative_loss,
                        bellman_loss,
                        cql_gap,
                        q_data_mean,
                        q_pi_minus_q_data,
                        rand_q,
                        curr_q,
                        next_q,
                        active_rate,
                        mc_return_mean,
                        q_data_minus_mc_return,
                        current_boundrate,
                        next_boundrate,
                    ) = update_q(data)
                    cql_alpha_value, cql_lagrange_loss = self._update_cql_lagrange(cql_gap)

                    self._critic_update_step += 1
                    is_actor_update_step = self._critic_update_step % args.policy_frequency == 0
                    if is_actor_update_step:
                        actor_grad_norm, actor_loss, policy_entropy, action_std = update_actor(data)
                    else:
                        actor_grad_norm = torch.tensor(0.0, device=self.device)
                        actor_loss = torch.tensor(0.0, device=self.device)
                        policy_entropy = torch.tensor(0.0, device=self.device)
                        action_std = torch.tensor(0.0, device=self.device)

                    self._soft_update_q_target()
                    action_ood_stats = self._compute_action_ood_stats(data)
                    self.training_metrics.add(
                        {
                            "random_q": rand_q,
                            "current_q": curr_q,
                            "next_q": next_q,
                            "buffer_rewards": reward_mean,
                            "q_grad_norm": q_grad_norm,
                            "q_loss": q_loss,
                            "q_target_max": q_target_max,
                            "q_target_min": q_target_min,
                            "active_rate": active_rate,
                            "alpha_loss": alpha_loss,
                            "alpha_value": self.log_alpha.exp().detach().mean(),
                            "actor_grad_norm": actor_grad_norm,
                            "actor_loss": actor_loss,
                            "policy_entropy": policy_entropy,
                            "action_std": action_std,
                            "cql_conservative_loss": conservative_loss,
                            "cql_bellman_loss": bellman_loss,
                            "cql_gap": cql_gap,
                            "q_data_mean": q_data_mean,
                            "q_pi_minus_q_data": q_pi_minus_q_data,
                            "calql_mc_return_mean": mc_return_mean,
                            "calql_q_data_minus_mc_return": q_data_minus_mc_return,
                            "current_boundrate": current_boundrate,
                            "next_boundrate": next_boundrate,
                            "cql_alpha_value": cql_alpha_value,
                            "cql_lagrange_loss": cql_lagrange_loss,
                            "cql_target_action_gap": torch.tensor(
                                args.cql_target_action_gap if args.use_lagrange else 0.0,
                                device=self.device,
                            ),
                            "is_actor_update_step": float(is_actor_update_step),
                            "o2o/offline_mixing_ratio": torch.tensor(offline_ratio, device=self.device),
                            "o2o/offline_batch_size": torch.tensor(float(offline_bs), device=self.device),
                            "o2o/online_batch_size": torch.tensor(float(online_bs), device=self.device),
                            "o2o/online_env_steps": torch.tensor(float(self.online_env_steps), device=self.device),
                            "o2o/online_buffer_size": torch.tensor(float(len(self.online_replay_buffer)), device=self.device),
                            **action_ood_stats,
                        }
                    )

            should_log = (self.global_step % args.logging_interval == 0) or (self.global_step <= 10)
            if should_log:
                with torch.no_grad():
                    accumulated_metrics = self.training_metrics.mean_and_clear()
                    loss_dict = {
                        key: (value.item() if isinstance(value, torch.Tensor) else float(value))
                        for key, value in accumulated_metrics.items()
                    }
                self.logging_helper.post_epoch_logging(
                    it=self.global_step,
                    loss_dict=loss_dict,
                    extra_log_dicts=self._online_o2o_log_dict(),
                )

            if args.save_interval > 0 and self.global_step % args.save_interval == 0:
                if self.is_main_process:
                    logger.info(f"Saving OS-CAL-QL model at global step {self.global_step}")
                    self.save(os.path.join(self.log_dir, f"model_{self.global_step:07d}.pt"))
                    self.export(onnx_file_path=os.path.join(self.log_dir, f"model_{self.global_step:07d}.onnx"))

            pbar.update(1)
        pbar.close()

    def load(self, ckpt_path: str | None) -> None:
        if not ckpt_path:
            return

        torch_checkpoint = torch.load(ckpt_path, map_location=self.device, weights_only=False)
        checkpoint_action_mode = torch_checkpoint.get("action_space_mode", "legacy")
        if checkpoint_action_mode != "env_scaled_action_training_v1":
            logger.warning(
                "Loading a legacy checkpoint with different CAL-QL action semantics "
                f"(action_space_mode={checkpoint_action_mode})."
            )

        checkpoint_args = torch_checkpoint.get("args", {})
        checkpoint_obs_norm = checkpoint_args.get("obs_normalization")
        if checkpoint_obs_norm is not None and bool(checkpoint_obs_norm) != bool(self.obs_normalization):
            raise RuntimeError(
                "Checkpoint/config mismatch for observation normalization: "
                f"checkpoint obs_normalization={checkpoint_obs_norm}, "
                f"current config obs_normalization={self.obs_normalization}."
            )

        required_keys = ("actor_state_dict", "qnet_state_dict", "log_alpha")
        missing_required = [k for k in required_keys if k not in torch_checkpoint]
        if missing_required:
            raise RuntimeError(
                f"Checkpoint missing required CAL-QL keys: {missing_required}. "
                "Expected a scalar-CAL-QL/CQL-compatible checkpoint."
            )

        self.actor.load_state_dict(torch_checkpoint["actor_state_dict"])
        self.qnet.load_state_dict(torch_checkpoint["qnet_state_dict"])

        if "qnet_target_state_dict" in torch_checkpoint:
            self.qnet_target.load_state_dict(torch_checkpoint["qnet_target_state_dict"])
        else:
            self.qnet_target.load_state_dict(self.qnet.state_dict())

        self.log_alpha.data.copy_(torch_checkpoint["log_alpha"].to(self.device))

        obs_norm_state = torch_checkpoint.get("obs_normalizer_state")
        critic_obs_norm_state = torch_checkpoint.get("critic_obs_normalizer_state")

        if self.obs_normalization:
            if not isinstance(obs_norm_state, dict) or not obs_norm_state:
                raise RuntimeError("Checkpoint missing valid obs_normalizer_state while obs normalization is enabled.")
            if not isinstance(critic_obs_norm_state, dict) or not critic_obs_norm_state:
                raise RuntimeError(
                    "Checkpoint missing valid critic_obs_normalizer_state while obs normalization is enabled."
                )

        self.obs_normalizer.load_state_dict(obs_norm_state if isinstance(obs_norm_state, dict) else {})
        self.critic_obs_normalizer.load_state_dict(
            critic_obs_norm_state if isinstance(critic_obs_norm_state, dict) else {}
        )

        if "actor_optimizer_state_dict" in torch_checkpoint:
            self.actor_optimizer.load_state_dict(torch_checkpoint["actor_optimizer_state_dict"])
        if "q_optimizer_state_dict" in torch_checkpoint:
            self.q_optimizer.load_state_dict(torch_checkpoint["q_optimizer_state_dict"])
        if "alpha_optimizer_state_dict" in torch_checkpoint:
            self.alpha_optimizer.load_state_dict(torch_checkpoint["alpha_optimizer_state_dict"])
        if (
            self.config.use_lagrange
            and self.log_cql_alpha is not None
            and "cql_log_alpha" in torch_checkpoint
        ):
            self.log_cql_alpha.data.copy_(torch_checkpoint["cql_log_alpha"].to(self.device))
        if (
            self.config.use_lagrange
            and self.cql_alpha_optimizer is not None
            and "cql_alpha_optimizer_state_dict" in torch_checkpoint
        ):
            self.cql_alpha_optimizer.load_state_dict(torch_checkpoint["cql_alpha_optimizer_state_dict"])
        if "grad_scaler_state_dict" in torch_checkpoint and torch_checkpoint["grad_scaler_state_dict"] is not None:
            self.scaler.load_state_dict(torch_checkpoint["grad_scaler_state_dict"])

        self.global_step = int(torch_checkpoint.get("global_step", 0))
        self._restore_env_state(torch_checkpoint.get("env_state"))

    def __del__(self) -> None:
        shuffle_buffer = getattr(self, "_offline_shuffle_buffer", None)
        if shuffle_buffer is not None:
            shuffle_buffer.close()
        offline_gpu_cache = getattr(self, "_offline_gpu_cache", None)
        if offline_gpu_cache is not None:
            offline_gpu_cache.close()

    def offline_learn(self, max_steps: int | None = None) -> None:
        args = self.config

        if max_steps is None:
            max_steps = args.eval_interval if args.eval_interval > 0 else args.num_learning_iterations - self.global_step

        if max_steps <= 0:
            return

        target_step = min(self.global_step + max_steps, args.num_learning_iterations)
        if target_step <= self.global_step:
            return

        if args.compile:
            if not hasattr(self, "_compiled_update_q"):
                self._compiled_update_q = torch.compile(self._update_q)
                self._compiled_update_actor = torch.compile(self._update_actor)
            update_q = self._compiled_update_q
            update_actor = self._compiled_update_actor
        else:
            update_q = self._update_q
            update_actor = self._update_actor

        if self.env.num_envs > 1 and self.is_main_process:
            logger.info(
                "Offline CAL-QL gradient updates sample only the fixed dataset. "
                f"Current num_envs={self.env.num_envs} is used for vectorized evaluation."
            )

        normalize_obs = self.obs_normalizer.forward
        normalize_critic_obs = self.critic_obs_normalizer.forward

        pbar = tqdm.tqdm(total=max(target_step - self.global_step, 0), initial=0, leave=False)
        if self._offline_gpu_cache is not None:
            logger.info(
                f"Sampling CAL-QL offline dataset from GPU cache loaded from '{self._offline_dataset_path}' "
                f"with {self._offline_num_samples} samples."
            )
        else:
            logger.info(
                f"Streaming CAL-QL offline dataset from '{self._offline_dataset_path}' "
                f"with {self._offline_num_samples} samples."
            )
        while self.global_step < target_step:
            self.global_step += 1

            if self.is_multi_gpu:
                self._synchronize_curriculum_metrics()

            batch_size = max(args.batch_size // self.gpu_world_size, 1)
            with self.logging_helper.record_learn_time():
                for _ in range(args.num_updates):
                    data = self._sample_offline_batch(
                        batch_size=batch_size,
                        normalize_obs=normalize_obs,
                        normalize_critic_obs=normalize_critic_obs,
                    )
                    (
                        reward_mean,
                        q_grad_norm,
                        q_loss,
                        q_target_max,
                        q_target_min,
                        alpha_loss,
                        conservative_loss,
                        bellman_loss,
                        cql_gap,
                        q_data_mean,
                        q_pi_minus_q_data,
                        rand_q,
                        curr_q,
                        next_q,
                        active_rate,
                        mc_return_mean,
                        q_data_minus_mc_return,
                        current_boundrate,
                        next_boundrate,
                    ) = update_q(data)
                    cql_alpha_value, cql_lagrange_loss = self._update_cql_lagrange(cql_gap)

                    self._critic_update_step += 1
                    is_actor_update_step = self._critic_update_step % args.policy_frequency == 0
                    if is_actor_update_step:
                        (
                            actor_grad_norm,
                            actor_loss,
                            policy_entropy,
                            action_std,
                        ) = update_actor(data)
                    else:
                        actor_grad_norm = torch.tensor(0.0, device=self.device)
                        actor_loss = torch.tensor(0.0, device=self.device)
                        policy_entropy = torch.tensor(0.0, device=self.device)
                        action_std = torch.tensor(0.0, device=self.device)

                    self._soft_update_q_target()

                    action_ood_stats = self._compute_action_ood_stats(data)
                    self.training_metrics.add(
                        {
                            "random_q": rand_q,
                            "current_q": curr_q,
                            "next_q": next_q,
                            "buffer_rewards": reward_mean,
                            "q_grad_norm": q_grad_norm,
                            "q_loss": q_loss,
                            "q_target_max": q_target_max,
                            "q_target_min": q_target_min,
                            "active_rate": active_rate,
                            "alpha_loss": alpha_loss,
                            "alpha_value": self.log_alpha.exp().detach().mean(),
                            "actor_grad_norm": actor_grad_norm,
                            "actor_loss": actor_loss,
                            "policy_entropy": policy_entropy,
                            "action_std": action_std,
                            "cql_conservative_loss": conservative_loss,
                            "cql_bellman_loss": bellman_loss,
                            "cql_gap": cql_gap,
                            "q_data_mean": q_data_mean,
                            "q_pi_minus_q_data": q_pi_minus_q_data,
                            "calql_mc_return_mean": mc_return_mean,
                            "calql_q_data_minus_mc_return": q_data_minus_mc_return,
                            "current_boundrate": current_boundrate,
                            "next_boundrate": next_boundrate,
                            "cql_alpha_value": cql_alpha_value,
                            "cql_lagrange_loss": cql_lagrange_loss,
                            "cql_target_action_gap": torch.tensor(
                                args.cql_target_action_gap if args.use_lagrange else 0.0,
                                device=self.device,
                            ),
                            "is_actor_update_step": float(is_actor_update_step),
                            **action_ood_stats,
                        }
                    )

            should_log = (self.global_step % args.logging_interval == 0) or (self.global_step <= 10)
            if should_log:
                with torch.no_grad():
                    accumulated_metrics = self.training_metrics.mean_and_clear()
                    loss_dict = {
                        key: (value.item() if isinstance(value, torch.Tensor) else float(value))
                        for key, value in accumulated_metrics.items()
                    }
                self.logging_helper.post_epoch_logging(it=self.global_step, loss_dict=loss_dict, extra_log_dicts={})

            if args.save_interval > 0 and self.global_step % args.save_interval == 0:
                if self.is_main_process:
                    logger.info(f"Saving CAL-QL model at global step {self.global_step}")
                    self.save(os.path.join(self.log_dir, f"model_{self.global_step:07d}.pt"))
                    self.export(onnx_file_path=os.path.join(self.log_dir, f"model_{self.global_step:07d}.onnx"))

            pbar.update(1)
        pbar.close()

        if self.is_main_process and self.global_step >= args.num_learning_iterations:
            self.save(os.path.join(self.log_dir, f"model_{self.global_step:07d}.pt"))
            self.export(onnx_file_path=os.path.join(self.log_dir, f"model_{self.global_step:07d}.onnx"))

    def save(self, path: str) -> None:  # type: ignore[override]
        env_state = self._collect_env_state()
        metadata = self._checkpoint_metadata(iteration=self.global_step)
        metadata["action_space_mode"] = "env_scaled_action_training_v1"
        save_params(
            self.global_step,
            self.actor,
            self.qnet,
            self.qnet_target,
            self.obs_normalizer,
            self.critic_obs_normalizer,
            self.log_alpha,
            self.actor_optimizer,
            self.q_optimizer,
            self.alpha_optimizer,
            self.scaler,
            self.config,
            path,
            save_fn=self.logging_helper.save_checkpoint_artifact,
            env_state=env_state or None,
            metadata=metadata,
            cql_log_alpha=self.log_cql_alpha if self.config.use_lagrange else None,
            cql_alpha_optimizer=self.cql_alpha_optimizer if self.config.use_lagrange else None,
        )

    @torch.no_grad()
    def get_example_obs(self):
        obs_dict = self.unwrapped_env.reset_all()
        for k in obs_dict:
            obs_dict[k] = obs_dict[k].cpu()
        return {
            "actor_obs": torch.cat([obs_dict[k] for k in self.config.actor_obs_keys], dim=1),
            "critic_obs": torch.cat([obs_dict[k] for k in self.config.critic_obs_keys], dim=1),
        }

    def get_inference_policy(self, device: str | None = None) -> Callable[[dict[str, torch.Tensor]], torch.Tensor]:
        device = device or self.device
        policy = self.actor.to(device)
        obs_normalizer = self.obs_normalizer.to(device)
        policy.eval()
        obs_normalizer.eval()

        def policy_fn(obs: dict[str, torch.Tensor]) -> torch.Tensor:
            if self.obs_normalization:
                normalized_obs = obs_normalizer(obs["actor_obs"], update=False)
            else:
                normalized_obs = obs["actor_obs"]
            return policy(normalized_obs)[0]

        return policy_fn

    @property
    def actor_onnx_wrapper(self):
        actor = copy.deepcopy(self.actor).to("cpu")
        obs_normalizer = copy.deepcopy(self.obs_normalizer).to("cpu")

        class ActorWrapper(nn.Module):
            def __init__(self, actor, obs_normalizer):
                super().__init__()
                self.actor = actor
                self.obs_normalizer = obs_normalizer

            def forward(self, actor_obs):
                if self.obs_normalizer is not None:
                    normalized_obs = self.obs_normalizer(actor_obs, update=False)
                else:
                    normalized_obs = actor_obs
                return self.actor(normalized_obs)[0]

        return ActorWrapper(
            actor,
            obs_normalizer if self.obs_normalization else None,
        )

    def export(self, onnx_file_path: str) -> None:
        was_training = self.actor.training

        self.actor.eval()
        if self.obs_normalization:
            self.obs_normalizer.eval()

        example_input_list = torch.zeros(1, self.actor_obs_dim, device="cpu")

        motion_command = self.unwrapped_env.command_manager.get_state("motion_command")
        if motion_command is not None:
            export_motion_and_policy_as_onnx(
                self.actor_onnx_wrapper,
                motion_command,
                onnx_file_path,
                self.device,
            )
        else:
            export_policy_as_onnx(
                wrapper=self.actor_onnx_wrapper,
                onnx_file_path=onnx_file_path,
                example_obs_dict={"actor_obs": example_input_list},
            )

        kp_list, kd_list = get_control_gains_from_config(self.env.robot_config)
        cmd_ranges = get_command_ranges_from_env(self.unwrapped_env)
        urdf_file_path, urdf_str = get_urdf_text_from_robot_config(self.env.robot_config)

        metadata = {
            "dof_names": self.env.robot_config.dof_names,
            "kp": kp_list,
            "kd": kd_list,
            "command_ranges": cmd_ranges,
            "robot_urdf": urdf_str,
            "robot_urdf_path": urdf_file_path,
        }
        metadata.update(self._checkpoint_metadata(iteration=self.global_step))

        attach_onnx_metadata(
            onnx_path=onnx_file_path,
            metadata=metadata,
        )
        self.logging_helper.save_to_wandb(onnx_file_path)

        if was_training:
            self.actor.train()
            if self.obs_normalization:
                self.obs_normalizer.train()

    @torch.no_grad()
    def evaluate_policy(self, max_eval_steps: int | None = None):
        try:
            self.env.set_is_evaluating()
            obs = self.env.reset()

            for _ in itertools.islice(itertools.count(), max_eval_steps):
                if self.obs_normalization:
                    normalized_obs = self.obs_normalizer(obs, update=False)
                else:
                    normalized_obs = obs
                actions = self.actor(normalized_obs)[0]
                obs, _, _, _ = self.env.step(actions)
        finally:
            self.reset_online_rollout_state()

    @torch.no_grad()
    def evaluate_one_episode(
        self,
        max_eval_steps: int | None = None,
        use_early_termination: bool = False,
    ):
        was_training = self.actor.training
        try:
            self.env.set_is_evaluating()

            self.actor.eval()
            if self.obs_normalization:
                self.obs_normalizer.eval()

            obs = self.env.reset()
            eval_env_idx = 0
            episode_return = 0.0
            episode_length = 0
            stop_reason = None

            for t in itertools.count():
                if max_eval_steps is not None and t >= max_eval_steps:
                    stop_reason = "max_eval_steps"
                    break

                if self.obs_normalization:
                    normalized_obs = self.obs_normalizer(obs, update=False)
                else:
                    normalized_obs = obs

                actions = self.actor(normalized_obs)[0]
                obs, rewards, dones, infos = self.env.step(actions)

                episode_return += float(rewards[eval_env_idx].item())
                episode_length += 1

                if bool(dones[eval_env_idx].item()):
                    stop_reason = "done"
                    break

                if "time_outs" in infos and bool(infos["time_outs"][eval_env_idx].item()):
                    stop_reason = "time_out"
                    break

                if use_early_termination and "early_termination" in infos:
                    if bool(infos["early_termination"][eval_env_idx].item()):
                        stop_reason = "early_termination"
                        break

            return {
                "episode_return": float(episode_return),
                "episode_length": int(episode_length),
                "stop_reason": stop_reason,
            }
        finally:
            if was_training:
                self.actor.train()
                if self.obs_normalization:
                    self.obs_normalizer.train()

            if hasattr(self.env, "set_is_training"):
                self.env.set_is_training()
            self.reset_online_rollout_state()

    @torch.no_grad()
    def evaluate_vectorized_episodes(
        self,
        max_eval_steps: int | None = None,
        use_early_termination: bool = False,
    ) -> list[dict[str, float | int | str | None]]:
        was_training = self.actor.training
        try:
            self.env.set_is_evaluating()

            self.actor.eval()
            if self.obs_normalization:
                self.obs_normalizer.eval()

            obs = self.env.reset()
            num_envs = int(self.env.num_envs)
            episode_returns = torch.zeros(num_envs, device=self.device, dtype=torch.float32)
            episode_lengths = torch.zeros(num_envs, device=self.device, dtype=torch.long)
            finished = torch.zeros(num_envs, device=self.device, dtype=torch.bool)
            stop_reasons: list[str | None] = [None] * num_envs

            def _info_bool(name: str, infos: dict[str, Any]) -> torch.Tensor:
                value = infos.get(name)
                if isinstance(value, torch.Tensor):
                    return value.to(device=self.device, dtype=torch.bool)
                return torch.zeros(num_envs, device=self.device, dtype=torch.bool)

            for step_idx in itertools.count():
                if max_eval_steps is not None and step_idx >= max_eval_steps:
                    unfinished_indices = torch.nonzero(~finished, as_tuple=False).flatten().detach().cpu().tolist()
                    for env_idx in unfinished_indices:
                        stop_reasons[int(env_idx)] = "max_eval_steps"
                    break

                if self.obs_normalization:
                    normalized_obs = self.obs_normalizer(obs, update=False)
                else:
                    normalized_obs = obs

                actions = self.actor(normalized_obs)[0]
                obs, rewards, dones, infos = self.env.step(actions)

                active = ~finished
                step_rewards = rewards.to(device=self.device, dtype=torch.float32)
                episode_returns += torch.where(active, step_rewards, torch.zeros_like(episode_returns))
                episode_lengths += active.to(torch.long)

                timeout_flags = _info_bool("time_outs", infos)
                early_flags = _info_bool("early_termination", infos) if use_early_termination else torch.zeros_like(finished)
                done_flags = dones.to(device=self.device, dtype=torch.bool)

                newly_timed_out = active & timeout_flags
                newly_early_terminated = active & ~newly_timed_out & early_flags
                newly_done = active & ~newly_timed_out & ~newly_early_terminated & done_flags

                for env_idx in torch.nonzero(newly_timed_out, as_tuple=False).flatten().detach().cpu().tolist():
                    stop_reasons[int(env_idx)] = "time_out"
                for env_idx in torch.nonzero(newly_early_terminated, as_tuple=False).flatten().detach().cpu().tolist():
                    stop_reasons[int(env_idx)] = "early_termination"
                for env_idx in torch.nonzero(newly_done, as_tuple=False).flatten().detach().cpu().tolist():
                    stop_reasons[int(env_idx)] = "done"

                finished |= newly_timed_out | newly_early_terminated | newly_done
                if bool(finished.all().item()):
                    break

            returns = episode_returns.detach().cpu().tolist()
            lengths = episode_lengths.detach().cpu().tolist()
            return [
                {
                    "episode_return": float(returns[env_idx]),
                    "episode_length": int(lengths[env_idx]),
                    "stop_reason": stop_reasons[env_idx],
                }
                for env_idx in range(num_envs)
            ]
        finally:
            if was_training:
                self.actor.train()
                if self.obs_normalization:
                    self.obs_normalizer.train()

            if hasattr(self.env, "set_is_training"):
                self.env.set_is_training()
            self.reset_online_rollout_state()
