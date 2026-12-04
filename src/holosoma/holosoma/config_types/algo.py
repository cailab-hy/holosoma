from __future__ import annotations

from dataclasses import field
from typing import Any, List, Literal, Union

from pydantic.dataclasses import dataclass


@dataclass(frozen=True)
class OptimizerConfig:
    """Configuration for optimizer settings."""

    _target_: str
    """Target optimizer class (e.g., torch.optim.AdamW)."""

    weight_decay: float = 0.001
    """Weight decay parameter for the optimizer."""


@dataclass(frozen=True)
class LayerConfig:
    """Configuration for neural network layer settings."""

    hidden_dims: List[int] = field(default_factory=lambda: [512, 256, 128])
    """List of hidden layer dimensions."""

    activation: str = "ELU"
    """Activation function name."""

    dropout_prob: float = 0.0
    """Dropout probability."""

    use_layer_norm: bool = False
    """Whether to use layer normalization."""

    encoder_activation: str = "ELU"
    """Activation function name for encoder layers."""

    encoder_output_dim: int | None = None
    """Output dimension for encoder. Only used for encoder modules."""

    encoder_hidden_dims: List[int] | None = None
    """Hidden dimensions for encoder. Only used for encoder modules."""

    encoder_input_name: str = ""
    """Input name for encoder. Only used for encoder modules."""

    input_channels: int = 1
    """Number of input channels. Only used for CNN modules."""

    input_height: int = 1
    """Height of input feature maps. Only used for CNN modules."""

    input_width: int = 1
    """Width of input feature maps. Only used for CNN modules."""

    hidden_channels: tuple[int, ...] | None = None
    """Hidden channel dimensions. Only used for CNN modules."""

    kernel_size: int | tuple[int, ...] = 3
    """Kernel size for convolutions. Only used for CNN modules."""

    stride: int | tuple[int, ...] = 1
    """Stride for convolutions. Only used for CNN modules."""

    padding: str | int | tuple[str | int, ...] = "same"
    """Padding mode for convolutions. Only used for CNN modules."""

    module_input_name: tuple[str, ...] = ()
    """Input names for module. Only used for encoder modules."""


@dataclass(frozen=True)
class ModuleConfig:
    """Configuration for neural network modules."""

    type: str
    """Module type (e.g., MLP)."""

    input_dim: List[str] = field(default_factory=list)
    """Input dimension specification."""

    output_dim: List[str | int] = field(default_factory=list)
    """Output dimension specification."""

    layer_config: LayerConfig = field(default_factory=LayerConfig)
    """Layer configuration settings."""

    min_noise_std: float | None = None
    """Minimum noise standard deviation."""

    min_mean_noise_std: float | None = None
    """Minimum mean noise standard deviation."""


@dataclass(frozen=True)
class PPOModuleDictConfig:
    """Configuration for PPO module dictionary."""

    actor: ModuleConfig
    """Actor module configuration."""

    critic: ModuleConfig
    """Critic module configuration."""


@dataclass(frozen=True)
class PPOConfig:
    """Configuration for PPO algorithm."""

    module_dict: PPOModuleDictConfig
    """PPO module configurations (actor, critic)."""

    num_learning_epochs: int = 8
    """Number of learning epochs per update."""

    num_mini_batches: int = 4
    """Number of mini-batches per epoch."""

    clip_param: float = 0.2
    """PPO clipping parameter."""

    gamma: float = 0.99
    """Discount factor for future rewards."""

    lam: float = 0.95
    """GAE lambda parameter."""

    value_loss_coef: float = 1.0
    """Value loss coefficient."""

    entropy_coef: float = 0.01
    """Entropy coefficient for exploration."""

    actor_learning_rate: float = 1e-5
    """Learning rate for actor network."""

    actor_optimizer: OptimizerConfig = field(default_factory=lambda: OptimizerConfig(_target_="torch.optim.AdamW"))
    """Actor optimizer configuration."""

    critic_learning_rate: float = 1e-5
    """Learning rate for critic network."""

    critic_optimizer: OptimizerConfig = field(default_factory=lambda: OptimizerConfig(_target_="torch.optim.AdamW"))
    """Critic optimizer configuration."""

    max_grad_norm: float = 1.0
    """Maximum gradient norm for clipping."""

    schedule: str = "adaptive"
    """Learning rate schedule type."""

    desired_kl: float = 0.01
    """Desired KL divergence for adaptive learning rate."""

    use_symmetry: bool = False
    """Whether to use symmetry in training."""

    symmetry_actor_coef: float = 1.0
    """Symmetry coefficient for actor."""

    symmetry_critic_coef: float = 0.0
    """Symmetry coefficient for critic."""

    num_steps_per_env: int = 24
    """Number of steps per environment."""

    save_interval: int = 100
    """Interval for saving model checkpoints."""

    load_optimizer: bool = True
    """Whether to load optimizer state."""

    init_noise_std: float = 0.8
    """Initial noise standard deviation."""

    num_learning_iterations: int = 1000000
    """Total number of learning iterations."""

    init_at_random_ep_len: bool = True
    """Whether to initialize at random episode length."""

    eval_callbacks: Any = None
    """Evaluation callbacks configuration."""

    max_actor_learning_rate: float | None = None
    min_actor_learning_rate: float | None = None
    max_critic_learning_rate: float | None = None
    min_critic_learning_rate: float | None = None


@dataclass(frozen=True)
class FastSACConfig:
    num_learning_iterations: int = 25000
    """total timesteps of the experiments"""

    critic_learning_rate: float = 3e-4
    """the learning rate of the critic"""

    actor_learning_rate: float = 3e-4
    """the learning rate for the actor"""

    alpha_learning_rate: float = 3e-4
    """the learning rate for the alpha"""

    buffer_size: int = 1024
    """the replay memory buffer size per environment"""

    num_steps: int = 1
    """the number of steps to use for the multi-step return"""

    gamma: float = 0.97
    """the discount factor gamma"""

    tau: float = 0.125
    """target smoothing coefficient (default: 0.005)"""

    batch_size: int = 8192
    """the batch size of sample from the replay memory"""

    learning_starts: int = 10
    """timestep to start learning"""

    policy_frequency: int = 4
    """the frequency of training policy (delayed)"""

    num_updates: int = 8
    """the number of updates to perform per step"""

    target_entropy_ratio: float = 0.0
    """the ratio of the target entropy to the number of actions"""

    num_atoms: int = 101
    """the number of atoms"""

    v_min: float = -20.0
    """the minimum value of the support"""

    v_max: float = 20.0
    """the maximum value of the support"""

    critic_hidden_dim: int = 768
    """the hidden dimension of the critic network"""

    actor_hidden_dim: int = 512
    """the hidden dimension of the actor network"""

    use_symmetry: bool = False
    """whether to use symmetry"""

    alpha_init: float = 0.001
    """the initial value of the alpha"""

    use_autotune: bool = True
    """whether to use autotune for the alpha"""

    use_tanh: bool = True
    """whether to use tanh for the action"""

    log_std_max: float = 0.0
    """the maximum value of the log std"""

    log_std_min: float = -5.0
    """the minimum value of the log std"""

    compile: bool = True
    """whether to use torch.compile."""

    obs_normalization: bool = True
    """whether to enable observation normalization"""

    use_layer_norm: bool = True
    """whether to use layer normalization"""

    num_q_networks: int = 2
    """number of Q-networks to ensemble"""

    max_grad_norm: float = 0.0
    """the maximum gradient norm"""

    amp: bool = True
    """whether to use amp"""

    amp_dtype: str = "bf16"
    """the dtype of the amp"""

    weight_decay: float = 0.001
    """the weight decay of the optimizer"""

    save_interval: int = 1000
    """the interval to save the model"""

    logging_interval: int = 100
    """the interval to log the metrics"""

    offline_dataset_path: str = "offline_data/fastsac_dataset.h5"
    """path where FastSAC exports transitions for offline RL"""

    episode_data_active_envs: int = 64
    """number of active environments recorded by FastSACEpisodeDataAgent"""

    episode_data_mc_gamma: float | None = None
    """discount used for exported mc_return; None uses gamma"""

    encoder_obs_key: str = "perception_obs"
    """the key of the encoder observation. only valid if use_cnn_encoder is True"""

    encoder_obs_shape: tuple[int, int, int] = (1, 13, 9)
    """the shape of the encoder observation. only valid if use_cnn_encoder is True"""

    use_cnn_encoder: bool = False
    """whether to use CNN for the encoder"""

    actor_obs_keys: List[str] = field(default_factory=lambda: ["actor_obs"])
    critic_obs_keys: List[str] = field(default_factory=lambda: ["critic_obs"])

    save_env_num : int = 32


@dataclass(frozen=True)
class OfflineSACConfig:
    num_learning_iterations: int = 25000
    """total gradient update iterations"""

    critic_learning_rate: float = 3e-4
    """the learning rate of the critic"""

    actor_learning_rate: float = 3e-4
    """the learning rate for the actor"""

    alpha_learning_rate: float = 3e-4
    """the learning rate for alpha autotune"""

    gamma: float = 0.97
    """the discount factor gamma"""

    tau: float = 0.125
    """target network soft-update coefficient"""

    batch_size: int = 8192
    """global batch size sampled from offline dataset"""

    num_updates: int = 8
    """number of gradient updates per outer step"""

    eval_interval: int = 1000
    """steps per offline_learn() call when max_steps is not provided"""

    policy_frequency: int = 4
    """delayed actor update frequency in critic updates"""

    target_entropy_ratio: float = 0.0
    """target entropy ratio multiplied by action dimension"""

    num_atoms: int = 101
    """number of distributional support atoms"""

    v_min: float = -20.0
    """minimum critic support value"""

    v_max: float = 20.0
    """maximum critic support value"""

    critic_hidden_dim: int = 768
    """hidden dimension of critic network"""

    actor_hidden_dim: int = 512
    """hidden dimension of actor network"""

    use_symmetry: bool = False
    """whether to apply symmetry augmentation to offline batches"""

    alpha_init: float = 0.001
    """initial value of alpha"""

    use_autotune: bool = True
    """whether to learn alpha automatically"""

    use_tanh: bool = True
    """whether to use tanh-squashed actor output"""

    log_std_max: float = 0.0
    """maximum log std for actor"""

    log_std_min: float = -5.0
    """minimum log std for actor"""

    compile: bool = True
    """whether to use torch.compile for update functions"""

    obs_normalization: bool = True
    """whether to normalize actor/critic observations"""

    use_layer_norm: bool = True
    """whether to use layer normalization in networks"""

    num_q_networks: int = 2
    """number of distributional Q networks to ensemble"""

    max_grad_norm: float = 0.0
    """max grad norm (0 disables clipping)"""

    amp: bool = True
    """whether to use AMP"""

    amp_dtype: str = "bf16"
    """AMP dtype: bf16 or fp16"""

    weight_decay: float = 0.001
    """weight decay for optimizers"""

    save_interval: int = 1000
    """checkpoint interval"""

    logging_interval: int = 100
    """logging interval"""

    offline_dataset_path: str = "offline_data/fastsac_dataset.h5"
    """path to fixed offline dataset"""

    offline_block_size: int = 65536
    """number of contiguous transitions to read per HDF5 block refill"""

    offline_buffer_capacity: int = 262144
    """maximum number of transitions held in CPU RAM shuffle buffer"""

    offline_refill_threshold: int = 65536
    """refill shuffle buffer when remaining transitions fall below this threshold"""

    offline_pin_memory: bool = True
    """pin sampled CPU batches before CPU->GPU transfer"""

    offline_shuffle_block_order: bool = True
    """shuffle HDF5 block order while preserving contiguous per-block reads"""

    use_gpu_cache: bool = False
    """whether to load the full offline dataset into GPU memory"""

    encoder_obs_key: str = "perception_obs"
    """encoder observation key, used only when use_cnn_encoder is True"""

    encoder_obs_shape: tuple[int, int, int] = (1, 13, 9)
    """encoder observation shape, used only when use_cnn_encoder is True"""

    use_cnn_encoder: bool = False
    """whether to use CNN actor/critic encoders"""

    actor_obs_keys: List[str] = field(default_factory=lambda: ["actor_obs"])
    critic_obs_keys: List[str] = field(default_factory=lambda: ["critic_obs"])


@dataclass(frozen=True)
class CODACConfig(OfflineSACConfig):
    """Configuration for Stage-1 CODAC built on top of OfflineSAC."""

    conservative_weight: float = 1.0
    """weight applied to conservative regularization term"""

    conservative_temperature: float = 1.0
    """temperature for conservative log-sum-exp aggregation"""

    num_action_samples: int = 10
    """number of random/current/next action samples per state for conservative term"""

    use_lagrange: bool = False
    """whether to auto-tune conservative multiplier with Lagrange optimization"""

    target_action_gap: float = 10.0
    """target conservative gap used when use_lagrange=True"""

    cql_lagrange_init: float = 1.0
    """initial value for conservative Lagrange multiplier"""

    cql_lagrange_learning_rate: float = 3e-4
    """learning rate for conservative Lagrange multiplier optimizer"""

    cql_lagrange_max: float = 1e6
    """maximum clamp value for conservative Lagrange multiplier"""

    actor_q_aggregation: str = "min"
    """actor objective Q aggregation over critic ensemble: 'mean' or 'min'"""

    critic_conservative_mode: str = "mean_q_stage1"
    """conservative mode. Stage-1 implements only 'mean_q_stage1'."""


#===================================== FOR CQL ===============================================
@dataclass(frozen=True)
class CQLConfig:
    num_learning_iterations: int = 25000
    """total timesteps of the experiments"""

    critic_learning_rate: float = 3e-4
    """the learning rate of the critic"""

    actor_learning_rate: float = 3e-4
    """the learning rate for the actor"""

    alpha_learning_rate: float = 3e-4
    """the learning rate for the alpha"""

    buffer_size: int = 1024
    """the replay memory buffer size per environment"""

    num_steps: int = 1
    """the number of steps to use for the multi-step return"""

    gamma: float = 0.97
    """the discount factor gamma"""

    tau: float = 0.125
    """target smoothing coefficient (default: 0.005)"""

    batch_size: int = 2048
    """the batch size of sample from the replay memory"""

    learning_starts: int = 10
    """timestep to start learning"""

    policy_frequency: int = 4
    """the frequency of training policy (delayed)"""

    num_updates: int = 8
    """the number of updates to perform per step"""

    eval_interval: int = 1000
    """steps per offline_learn() call when max_steps is not provided"""

    cql_num_action_samples: int = 10
    """number of repeated action samples per state for conservative regularization"""

    cql_temperature: float = 1.0
    """temperature used in conservative log-sum-exp aggregation"""

    cql_weight: float = 5.0
    """weight of conservative quantile regularization"""

    dr3_weight: float = 0.0
    """weight for DR3 critic feature dot-product regularization; 0 disables DR3"""

    dr3_normalize_features: bool = False
    """whether to L2-normalize critic features before the DR3 dot product"""

    cql_near_action_samples: int = 0
    """number of Gaussian-noised dataset-near actions per state for local conservative regularization"""

    cql_near_noise_std: float = 0.05
    """standard deviation of Gaussian noise added to dataset actions for q_near samples"""

    cql_near_weight: float = 0.05
    """cql near loss weight"""

    cql_masked_active_dim: int = 8
    """number of action dimensions perturbed by actor std for Gaussian CQL current/next samples"""

    cql_masked_inactive_std: float = 0.01
    """small Gaussian std used on inactive action dimensions for Gaussian CQL current/next samples"""


    use_lagrange: bool = False
    """whether to use Lagrange multiplier auto-tuning for CQL conservative loss"""

    cql_target_action_gap: float = 10.0
    """target CQL gap threshold used by Lagrange mode (higher -> less conservative)"""

    cql_lagrange_learning_rate: float = 3e-4
    """learning rate for CQL Lagrange multiplier optimizer"""

    cql_lagrange_init: float = 1.0
    """initial value of CQL Lagrange multiplier"""

    cql_lagrange_max: float = 1e6
    """maximum clamp value for CQL Lagrange multiplier"""

    use_curr_tail_penalty: bool = False
    """whether to add an extra top-k tail penalty on (q_curr - curr_logp)"""

    curr_tail_weight: float = 0.0
    """weight for the additional current-proposal top-k tail penalty"""

    curr_tail_top_frac: float = 0.2
    """top fraction used for top-k tail extraction from current proposal samples"""

    bc_weight: float = 0.0
    """optional actor BC regularization weight (actor_loss += bc_weight * MSE(pi(s), a_data))"""

    target_entropy_ratio: float = 0.0
    """the ratio of the target entropy to the number of actions"""

    num_atoms: int = 101
    """number of quantile fractions (kept name for backward compatibility)"""

    v_min: float = -20.0
    """the minimum value of the support"""

    v_max: float = 20.0
    """the maximum value of the support"""

    quantile_huber_kappa: float = 1.0
    """Huber threshold for quantile regression loss"""

    critic_hidden_dim: int = 768
    """the hidden dimension of the critic network"""

    actor_hidden_dim: int = 512
    """the hidden dimension of the actor network"""

    use_symmetry: bool = False
    """whether to use symmetry"""

    alpha_init: float = 0.001
    """the initial value of the alpha"""

    use_autotune: bool = True
    """whether to use autotune for the alpha"""

    use_tanh: bool = True
    """whether to use tanh for the action"""

    log_std_max: float = 0.0
    """the maximum value of the log std"""

    log_std_min: float = -5.0
    """the minimum value of the log std"""

    compile: bool = True
    """whether to use torch.compile."""

    obs_normalization: bool = True
    """whether to enable observation normalization"""

    use_layer_norm: bool = True
    """whether to use layer normalization"""

    num_q_networks: int = 2
    """number of Q-networks to ensemble"""

    max_grad_norm: float = 0.0
    """the maximum gradient norm"""

    amp: bool = True
    """whether to use amp"""

    amp_dtype: str = "bf16"
    """the dtype of the amp"""

    weight_decay: float = 0.001
    """the weight decay of the optimizer"""

    save_interval: int = 1000
    """the interval to save the model"""

    logging_interval: int = 100
    """the interval to log the metrics"""

    q_probe_size: int = 4096
    """fixed dataset transitions used for the probe/* Q-level diagnostics (0 disables)"""

    q_probe_seed: int = 12345
    """seed selecting the probe transitions; shared by every run on the same dataset"""

    offline_dataset_path: str = "offline_data/fastsac_dataset.h5"
    """path to fixed offline dataset"""

    offline_block_size: int = 65536
    """number of contiguous transitions to read per HDF5 block refill"""

    offline_buffer_capacity: int = 262144
    """maximum number of transitions held in CPU RAM shuffle buffer"""

    offline_refill_threshold: int = 65536
    """refill shuffle buffer when remaining unsampled transitions fall below this threshold"""

    offline_pin_memory: bool = True
    """pin sampled CPU batches before CPU->GPU transfer"""

    offline_shuffle_block_order: bool = True
    """shuffle the order of contiguous HDF5 blocks each pass while keeping each block read contiguous"""

    use_gpu_cache: bool = False
    """whether to load the full offline dataset into GPU memory and sample directly on-device"""

    encoder_obs_key: str = "perception_obs"
    """the key of the encoder observation. only valid if use_cnn_encoder is True"""

    encoder_obs_shape: tuple[int, int, int] = (1, 13, 9)
    """the shape of the encoder observation. only valid if use_cnn_encoder is True"""

    use_cnn_encoder: bool = False
    """whether to use CNN for the encoder"""

    actor_warmup_steps: int = 500
    """number of initial global steps where actor update is skipped"""

    bellman_loss_type: Literal["mse", "huber"] = "mse"
    """Bellman regression loss type for critic targets"""

    huber_beta: float = 10.0
    """Smooth L1 beta used when bellman_loss_type='huber'"""

    actor_obs_keys: List[str] = field(default_factory=lambda: ["actor_obs"])
    critic_obs_keys: List[str] = field(default_factory=lambda: ["critic_obs"])

    reward_scale: int = 5

    cql_max_target_backup: bool = False

    backup_entropy : bool = False

    cql_max_target_backup_samples : int = 10

    bootstrap_truncations: bool = True
    """Bootstrap the TD target through truncated ends (timeout rows: dones=1 AND
    truncations=1; the exporter stores the final pre-reset obs in next.observations).
    Matches the online FastSAC semantics (bootstrap = truncations | ~dones). Keep False
    to reproduce legacy runs; effectively REQUIRED for datasets collected with
    start_at_timestep_zero_prob < 1, where the same mid-phase state otherwise receives
    contradictory targets (zero-future at the 12s cap vs real-future from late starts).
    bad_tracking and motion_ends stay terminal either way."""


@dataclass(frozen=True)
class VCCQLConfig(CQLConfig):
    """Value-Contour CQL configuration."""

    compile: bool = False
    """Disable compilation by default because contour estimation uses batched factorizations."""

    vc_rank: int = 4
    """Rank of the learned low-rank covariance component."""

    vc_num_probes: int = 32
    """Number of antithetic local action probes per state."""

    vc_probe_std: float = 0.25
    """Probe standard deviation in pre-tanh Gaussian coordinates."""

    vc_q_temperature: float = 1.0
    """Temperature in exp(-relu(Q(mean)-Q(probe))/temperature)."""

    vc_q_tolerance: float = 1.0
    """Q-drop tolerance used to log estimated near-optimal contour mass."""

    vc_contour_weight: float = 1.0
    """Weight of KL(policy covariance || stop-gradient Q-contour covariance)."""

    vc_margin_gating: bool = True
    """Stop conservative VC gradients once the per-sample Q gap is below the target margin."""

    vc_target_margin: float = 0.0
    """Hinge margin for the VC conservative gap: relu(Q_vc - Q_data - margin)."""

    vc_cov_epsilon: float = 1e-4
    """Diagonal covariance floor used in contour estimation and KL factorization."""

    vc_cov_shrinkage: float = 0.5
    """Shrink contour covariance toward an isotropic covariance with equal trace."""

    vc_cov_max_condition: float = 100.0
    """Maximum contour covariance condition number after eigenvalue flooring."""

    vc_max_trace_ratio: float = 2.0
    """Maximum contour trace divided by the detached policy covariance trace."""

    vc_factor_max: float = 1.0
    """Maximum absolute low-rank factor entry after tanh parameterization."""


@dataclass(frozen=True)
class ODPRCQLConfig(CQLConfig):
    """ODPR-CQL: CQL whose conservative bracket is weighted by ODPR-A (OPER-A) priority weights.

    Same weight placement as AW-CQL (w * (LSE - Q_D)); only the weight signal differs. The weights
    come from a sidecar built by scripts/odpr_make_sidecar.py from scripts/oper_precompute_weights.py
    outputs. TD, actor, alpha and Lagrange paths are plain CQL.
    """

    odpr_weights_path: str = ""
    """Path to the ODPR weight sidecar; empty = offline_dataset_path + '.oper_a.odpr.npz'."""


@dataclass(frozen=True)
class HongAdvantageCQLConfig(CQLConfig):
    """Hong-Advantage CQL: unmodified CQL objective trained on Hong et al. (ICLR 2023) trajectory
    Advantage Weighting sampling.

    p(i,t) proportional to exp(normalized(G_i - V_lin(s_i0)) / temperature): every transition of a
    trajectory shares its priority, minibatches are drawn with replacement. No loss term is weighted.
    """

    hong_aw_enabled: bool = True
    """False = uniform sampling (plain CQL); kept as a switch for sanity runs."""

    hong_aw_temperature: float = 0.2
    """Boltzmann temperature on the max-min normalised trajectory advantage (paper default for CQL)."""

    hong_aw_eps: float = 1e-8
    """Denominator epsilon of the max-min normalisation."""

    hong_aw_obs_key: str = "critic_observations"
    """H5 dataset used as the initial state s_i0 for the linear V(s_0) regression."""


@dataclass(frozen=True)
class EPQConfig(CQLConfig):
    """Exclusively Penalized Q-learning (Yeom et al., NeurIPS 2024; official code hyeon1996/EPQ).

    CQL whose conservative bracket is scaled per sample by w = max(w^Q * f, tot_weight_clip), where
    f(s) = E_{a~pi}[exp(-max(0, log beta_hat(a|s) - tau * rho) / ratio_temp)] is the penalty
    adaptation factor (rho = |A| log 0.5, log beta_hat from a VAE behaviour model) and w^Q is the
    prioritized-dataset IS weight precomputed by scripts/epq_precompute_is_weight.py. The Bellman
    residual is weighted by max(c_min, w^Q). Defaults follow the official *-full-replay-v2 configs, except
    epq_tau, which follows the official high-dimensional (Adroit) configs.
    """

    epq_is_weight_path: str = ""
    """Path to the .epq_is_weight.npz sidecar; empty = offline_dataset_path + '.epq_is_weight.npz'."""

    epq_use_prioritized_dataset: bool = True
    """True = EPQ (with PD). False = EPQ (w/o PD): w^Q = 1, so only the penalty adaptation factor acts."""

    epq_tau: float = 0.1
    """Penalty threshold as a multiple of rho = |A| log 0.5. Official: 0.2-10 on MuJoCo (|A|=3-6), 0.05-0.2 on
    Adroit (|A|=24-30). With |A|=29 and the VAE proxy log beta_hat ~ -2 on dataset-like actions, tau=1.0
    (threshold -20.1) marks every policy action in-distribution and drives f to 0, so the Adroit range is used."""

    epq_ratio_temp: float = 1.0
    """Temperature of exp(-max(0, log beta_hat - threshold) / ratio_temp) (official ratio_temp)."""

    epq_c_min: float = 0.2
    """IS-weight floor for the Bellman residual, max(c_min, w^Q) (official c_min)."""

    epq_tot_weight_clip: float = 0.005
    """Floor of the conservative-bracket weight max(w^Q * f, clip) (official tot_weight_clip)."""

    epq_logsum: bool = False
    """log beta_hat by logsumexp over epq_logn decoded actions per policy action (official logsum)."""

    epq_logn: int = 1
    """Number of VAE decodes per policy action when epq_logsum is True (official logn)."""

    epq_vae_learning_rate: float = 1e-4
    """Adam learning rate of the VAE behaviour model (official: policy_lr)."""

    epq_vae_kl_weight: float = 0.5
    """KL weight of the VAE loss (official kl_weight)."""

    epq_vae_hidden_dim: int = 512
    """Hidden width of the VAE encoder/decoder (official: 512-512)."""

    epq_vae_pretrain_steps: int = 200000
    """VAE behaviour-cloning steps before training (official: a separate 2M-step VAE_bc run)."""

    epq_vae_online_update: bool = True
    """Keep updating the VAE every training step, as the official trainer does."""


@dataclass(frozen=True)
class AWCQLConfig(CQLConfig):
    """Advantage-Weighted CQL configuration (AW-CQL v0).

    Identical to CQLConfig except that the conservative penalty bracket is
    scaled per sample by an exogenous weight loaded from a precomputed
    ``<offline_dataset_path>.aw_weights.npz`` sidecar (see
    scripts/aw_precompute_weights.py). The TD, alpha, and Lagrange paths are
    untouched; global mean(w)=1 keeps the effective alpha aligned with the
    unweighted CQL baseline.
    """

    aw_weights_path: str = ""
    """Path to the .aw_weights.npz sidecar; empty = offline_dataset_path + '.aw_weights.npz'."""


@dataclass(frozen=True)
class AsymCQLConfig(AWCQLConfig):
    """Asymmetric dual-weight CQL configuration.

    The sidecar contains independently globally normalized positive- and
    negative-advantage weights.  Only the two conservative-bracket terms use
    them; TD, actor, alpha, and action sampling remain ordinary CQL.
    """

    asym_weights_path: str = ""
    """Path to the sidecar; empty = offline_dataset_path + '.asym_weights.npz'."""


@dataclass(frozen=True)
class ACLQLConfig(CQLConfig):
    """ACL-QL baseline configuration."""

    acl_quality_path: str = ""
    """Path to .acl_quality.npz sidecar; empty = offline_dataset_path + '.acl_quality.npz'."""

    acl_quality_lambda: float = 0.5
    """Lambda in Eq. (13); stored in the sidecar by scripts/acl_precompute_quality.py."""

    acl_distance_mode: Literal["original_l2", "rms"] = "original_l2"
    """Action-distance definition: original_l2 for ACL-QL, rms for the 29-DoF fairness variant."""

    acl_weight_learning_rate: float = 3e-4
    """Learning rate for the adaptive conservative-level network."""

    acl_weight_hidden_dim: int = 256
    """Hidden width for the adaptive weight function network."""

    acl_weight_num_layers: int = 3
    """Number of hidden layers for the adaptive weight function network."""

    acl_behavior_pretrain_steps: int = 100000
    """Behavior policy BC warmup steps before ACL-QL training."""

    acl_behavior_learning_rate: float = 3e-4
    """Learning rate for the separately trained behavior policy."""

    acl_per_sample_weighting: bool = False
    """True: Eq. (25) E_{a~pi}[w_mu(s,a) Q(s,a)] is the mean over the sampled policy actions of the
    per-sample product, with m(s,a_mu), d_ord/d_cql and log pi per sampled action (Eq. 14, 18-21).
    False (v1): w_mu, Q, the action distance and log pi are first averaged over the samples of a state."""

    acl_behavior_bc_loss: Literal["mse", "nll"] = "mse"
    """Behavior-policy BC objective. 'mse': Eq. (22) on the deterministic mean action only, so the
    Gaussian head's std stays at its initialisation. 'nll': Gaussian negative log-likelihood of the
    dataset action (mean and std), so log pi_beta in Eqs. (20)-(21) is a calibrated density."""


@dataclass(frozen=True)
class DWCQLConfig(AWCQLConfig):
    """Distributed-placement AW-CQL ablation configuration.

    Uses AW-CQL's fixed, globally mean-normalized transition sidecar but
    propagates its weight to the Bellman residual and SAC actor objective in
    addition to the conservative bracket. It introduces no new weight signal
    or normalization hyperparameter.
    """


@dataclass(frozen=True)
class MCQConfig(CQLConfig):
    """Mildly Conservative Q-learning (Lyu et al., NeurIPS 2022).

    Inherits every CQL field; the CQL push-down regularizer is disabled by
    default (cql_weight=0) and replaced by the MCB operator: OOD policy
    actions are anchored via MSE to the pseudo target
    max_{a_i ~ behavior VAE} min_j Q_target_j(s, a_i), mixed with the Bellman
    loss as lambda * bellman + (1 - lambda) * anchor.
    """

    cql_weight: float = 0.0
    """CQL push-down term is off by default under MCQ (MCB replaces it)"""

    mcq_lambda: float = 0.9
    """mix between Bellman loss and OOD anchoring; paper ablation: <=0.5 collapses Q"""

    mcq_num_action_samples: int = 10
    """behavior-VAE samples N per state for the max-Q pseudo target"""

    mcq_num_ood_samples: int = 1
    """policy action samples per state anchored toward the pseudo target"""

    vae_hidden_dim: int = 512
    """hidden width of the behavior CVAE encoder/decoder"""

    vae_latent_dim: int = 0
    """CVAE latent dimension; 0 = auto (2 * action_dim)"""

    vae_learning_rate: float = 1e-3
    """learning rate of the behavior CVAE"""

    vae_kl_weight: float = 0.5
    """weight of the KL term in the CVAE ELBO"""


@dataclass(frozen=True)
class SynDiagSettings:
    """Configuration for synergy-OOD diagnostic logging (BF-CQL, logging only).

    Never changes losses, gradients, optimizer steps, or RNG consumption of the
    training path; with enabled=False the training path is bit-identical to the
    pre-syndiag behavior.
    """

    enabled: bool = True
    """whether to run the periodic synergy-OOD diagnostics"""

    interval: int = 200
    """run diagnostics every N critic updates"""

    dump_interval: int = 50
    """dump raw npz every N diagnostic ticks (0 = never)"""

    dump_topk: int = 3
    """top coalitions per sample (by Delta) whose counterfactual actions are dumped"""

    delta_min: float = 0.0
    """activity threshold on the per-sample top Delta for recall metrics"""

    max_coalitions: int = 32
    """safety cap on the coalition list; warn and truncate (singletons+pairs kept first)"""

    dump_max_rows: int = 2048
    """subsample cap on rows per raw dump file (keeps files well under ~50MB)"""



@dataclass(frozen=True)
class BFCQLConfig:
    num_learning_iterations: int = 25000
    """total timesteps of the experiments"""

    critic_learning_rate: float = 3e-4
    """the learning rate of the critic"""

    actor_learning_rate: float = 3e-4
    """the learning rate for the actor"""

    alpha_learning_rate: float = 3e-4
    """the learning rate for the alpha"""

    buffer_size: int = 1024
    """the replay memory buffer size per environment"""

    num_steps: int = 1
    """the number of steps to use for the multi-step return"""

    gamma: float = 0.97
    """the discount factor gamma"""

    tau: float = 0.125
    """target smoothing coefficient (default: 0.005)"""

    batch_size: int = 2048
    """the batch size of sample from the replay memory"""

    learning_starts: int = 10
    """timestep to start learning"""

    policy_frequency: int = 4
    """the frequency of training policy (delayed)"""

    num_updates: int = 8
    """the number of updates to perform per step"""

    eval_interval: int = 1000
    """steps per offline_learn() call when max_steps is not provided"""

    cql_num_action_samples: int = 10
    """number of repeated action samples per state for conservative regularization"""

    cql_temperature: float = 1.0
    """temperature used in conservative log-sum-exp aggregation"""

    cql_weight: float = 5.0
    """weight of conservative quantile regularization"""

    cql_near_action_samples: int = 0
    """number of Gaussian-noised dataset-near actions per state for local conservative regularization"""

    cql_near_noise_std: float = 0.05
    """standard deviation of Gaussian noise added to dataset actions for q_near samples"""

    cql_near_weight: float = 0.05
    """cql near loss weight"""

    cql_masked_active_dim: int = 8
    """number of action dimensions perturbed by actor std for Gaussian CQL current/next samples"""

    cql_masked_inactive_std: float = 0.01
    """small Gaussian std used on inactive action dimensions for Gaussian CQL current/next samples"""

    bf_cql_action_grouping: Literal["functional_9", "coarse_5", "symmetric_14", "nonphysical_9"] = "functional_9"
    """semantic action grouping preset used by body-part factorized CQL"""

    ood_actor_num: int = 1
    """number of action groups replaced by actor samples in each BF-CQL actor OOD candidate"""







    syndiag: SynDiagSettings = field(default_factory=SynDiagSettings)
    """synergy-OOD diagnostic logging settings (logging only, no loss changes)"""

    use_lagrange: bool = False
    """whether to use Lagrange multiplier auto-tuning for CQL conservative loss"""

    cql_target_action_gap: float = 10.0
    """target CQL gap threshold used by Lagrange mode (higher -> less conservative)"""

    cql_lagrange_learning_rate: float = 3e-4
    """learning rate for CQL Lagrange multiplier optimizer"""

    cql_lagrange_init: float = 1.0
    """initial value of CQL Lagrange multiplier"""

    cql_lagrange_max: float = 1e6
    """maximum clamp value for CQL Lagrange multiplier"""

    use_curr_tail_penalty: bool = False
    """whether to add an extra top-k tail penalty on (q_curr - curr_logp)"""

    curr_tail_weight: float = 0.0
    """weight for the additional current-proposal top-k tail penalty"""

    curr_tail_top_frac: float = 0.2
    """top fraction used for top-k tail extraction from current proposal samples"""

    bc_weight: float = 0.0
    """optional actor BC regularization weight (actor_loss += bc_weight * MSE(pi(s), a_data))"""

    target_entropy_ratio: float = 0.0
    """the ratio of the target entropy to the number of actions"""

    num_atoms: int = 101
    """number of quantile fractions (kept name for backward compatibility)"""

    v_min: float = -20.0
    """the minimum value of the support"""

    v_max: float = 20.0
    """the maximum value of the support"""

    quantile_huber_kappa: float = 1.0
    """Huber threshold for quantile regression loss"""

    critic_hidden_dim: int = 768
    """the hidden dimension of the critic network"""

    actor_hidden_dim: int = 512
    """the hidden dimension of the actor network"""

    use_symmetry: bool = False
    """whether to use symmetry"""

    alpha_init: float = 0.001
    """the initial value of the alpha"""

    use_autotune: bool = True
    """whether to use autotune for the alpha"""

    use_tanh: bool = True
    """whether to use tanh for the action"""

    log_std_max: float = 0.0
    """the maximum value of the log std"""

    log_std_min: float = -5.0
    """the minimum value of the log std"""

    compile: bool = True
    """whether to use torch.compile."""

    obs_normalization: bool = True
    """whether to enable observation normalization"""

    use_layer_norm: bool = True
    """whether to use layer normalization"""

    num_q_networks: int = 2
    """number of Q-networks to ensemble"""

    max_grad_norm: float = 0.0
    """the maximum gradient norm"""

    amp: bool = True
    """whether to use amp"""

    amp_dtype: str = "bf16"
    """the dtype of the amp"""

    weight_decay: float = 0.001
    """the weight decay of the optimizer"""

    save_interval: int = 1000
    """the interval to save the model"""

    logging_interval: int = 100
    """the interval to log the metrics"""

    offline_dataset_path: str = "offline_data/fastsac_dataset.h5"
    """path to fixed offline dataset"""

    offline_block_size: int = 65536
    """number of contiguous transitions to read per HDF5 block refill"""

    offline_buffer_capacity: int = 262144
    """maximum number of transitions held in CPU RAM shuffle buffer"""

    offline_refill_threshold: int = 65536
    """refill shuffle buffer when remaining unsampled transitions fall below this threshold"""

    offline_pin_memory: bool = True
    """pin sampled CPU batches before CPU->GPU transfer"""

    offline_shuffle_block_order: bool = True
    """shuffle the order of contiguous HDF5 blocks each pass while keeping each block read contiguous"""

    use_gpu_cache: bool = False
    """whether to load the full offline dataset into GPU memory and sample directly on-device"""

    encoder_obs_key: str = "perception_obs"
    """the key of the encoder observation. only valid if use_cnn_encoder is True"""

    encoder_obs_shape: tuple[int, int, int] = (1, 13, 9)
    """the shape of the encoder observation. only valid if use_cnn_encoder is True"""

    use_cnn_encoder: bool = False
    """whether to use CNN for the encoder"""

    actor_warmup_steps: int = 500
    """number of initial global steps where actor update is skipped"""

    bellman_loss_type: Literal["mse", "huber"] = "mse"
    """Bellman regression loss type for critic targets"""

    huber_beta: float = 10.0
    """Smooth L1 beta used when bellman_loss_type='huber'"""

    actor_obs_keys: List[str] = field(default_factory=lambda: ["actor_obs"])
    critic_obs_keys: List[str] = field(default_factory=lambda: ["critic_obs"])

    reward_scale: int = 5

    cql_max_target_backup: bool = False

    backup_entropy : bool = False

    cql_max_target_backup_samples : int = 10



@dataclass(frozen=True)
class CALQLConfig:
    num_learning_iterations: int = 25000
    """total timesteps of the experiments"""

    critic_learning_rate: float = 3e-4
    """the learning rate of the critic"""

    actor_learning_rate: float = 1e-4
    """the learning rate for the actor"""

    alpha_learning_rate: float = 3e-4
    """the learning rate for the alpha"""

    buffer_size: int = 1024
    """the replay memory buffer size per environment"""

    num_steps: int = 1
    """the number of steps to use for the multi-step return"""

    gamma: float = 0.97
    """the discount factor gamma"""

    tau: float = 0.125
    """target smoothing coefficient (default: 0.005)"""

    batch_size: int = 2048
    """the batch size of sample from the replay memory"""

    learning_starts: int = 10
    """timestep to start learning"""

    policy_frequency: int = 4
    """the frequency of training policy (delayed)"""

    num_updates: int = 8
    """the number of updates to perform per step"""

    eval_interval: int = 1000
    """steps per offline_learn() call when max_steps is not provided"""

    cql_num_action_samples: int = 10
    """number of repeated action samples per state for conservative regularization"""

    cql_temperature: float = 1.0
    """temperature used in conservative log-sum-exp aggregation"""

    cql_weight: float = 5.0
    """weight of conservative quantile regularization"""

    calql_use_mc_return: bool = True
    """whether to calibrate sampled CQL Q-values with dataset/online Monte-Carlo returns"""

    calql_require_mc_return: bool = True
    """whether CAL-QL setup should fail if the offline dataset has no mc_return key"""

    calql_validate_complete_episodes: bool = True
    """whether CAL-QL setup should validate episode_data_complete when present"""

    calql_mc_gamma: float | None = None
    """discount used for online MC return calculation; None uses gamma"""

    use_lagrange: bool = False
    """whether to use Lagrange multiplier auto-tuning for CQL conservative loss"""

    cql_target_action_gap: float = 10.0
    """target CQL gap threshold used by Lagrange mode (higher -> less conservative)"""

    cql_lagrange_learning_rate: float = 3e-4
    """learning rate for CQL Lagrange multiplier optimizer"""

    cql_lagrange_init: float = 1.0
    """initial value of CQL Lagrange multiplier"""

    cql_lagrange_max: float = 1e6
    """maximum clamp value for CQL Lagrange multiplier"""

    use_curr_tail_penalty: bool = False
    """whether to add an extra top-k tail penalty on (q_curr - curr_logp)"""

    curr_tail_weight: float = 0.0
    """weight for the additional current-proposal top-k tail penalty"""

    curr_tail_top_frac: float = 0.2
    """top fraction used for top-k tail extraction from current proposal samples"""

    bc_weight: float = 0.0
    """optional actor BC regularization weight (actor_loss += bc_weight * MSE(pi(s), a_data))"""

    target_entropy_ratio: float = 0.0
    """the ratio of the target entropy to the number of actions"""

    num_atoms: int = 101
    """number of quantile fractions (kept name for backward compatibility)"""

    v_min: float = -20.0
    """the minimum value of the support"""

    v_max: float = 20.0
    """the maximum value of the support"""

    quantile_huber_kappa: float = 1.0
    """Huber threshold for quantile regression loss"""

    critic_hidden_dim: int = 768
    """the hidden dimension of the critic network"""

    actor_hidden_dim: int = 512
    """the hidden dimension of the actor network"""

    use_symmetry: bool = False
    """whether to use symmetry"""

    alpha_init: float = 0.001
    """the initial value of the alpha"""

    use_autotune: bool = True
    """whether to use autotune for the alpha"""

    use_tanh: bool = True
    """whether to use tanh for the action"""

    log_std_max: float = 0.0
    """the maximum value of the log std"""

    log_std_min: float = -5.0
    """the minimum value of the log std"""

    compile: bool = True
    """whether to use torch.compile."""

    obs_normalization: bool = True
    """whether to enable observation normalization"""

    use_layer_norm: bool = True
    """whether to use layer normalization"""

    num_q_networks: int = 2
    """number of Q-networks to ensemble"""

    max_grad_norm: float = 0.0
    """the maximum gradient norm"""

    amp: bool = True
    """whether to use amp"""

    amp_dtype: str = "bf16"
    """the dtype of the amp"""

    weight_decay: float = 0.001
    """the weight decay of the optimizer"""

    save_interval: int = 1000
    """the interval to save the model"""

    logging_interval: int = 100
    """the interval to log the metrics"""

    offline_dataset_path: str = "offline_data/fastsac_dataset.h5"
    """path to fixed offline dataset"""

    offline_block_size: int = 65536
    """number of contiguous transitions to read per HDF5 block refill"""

    offline_buffer_capacity: int = 262144
    """maximum number of transitions held in CPU RAM shuffle buffer"""

    offline_refill_threshold: int = 65536
    """refill shuffle buffer when remaining unsampled transitions fall below this threshold"""

    offline_pin_memory: bool = True
    """pin sampled CPU batches before CPU->GPU transfer"""

    offline_shuffle_block_order: bool = True
    """shuffle the order of contiguous HDF5 blocks each pass while keeping each block read contiguous"""

    use_gpu_cache: bool = False
    """whether to load the full offline dataset into GPU memory and sample directly on-device"""

    encoder_obs_key: str = "perception_obs"
    """the key of the encoder observation. only valid if use_cnn_encoder is True"""

    encoder_obs_shape: tuple[int, int, int] = (1, 13, 9)
    """the shape of the encoder observation. only valid if use_cnn_encoder is True"""

    use_cnn_encoder: bool = False
    """whether to use CNN for the encoder"""

    actor_warmup_steps: int = 500
    """number of initial global steps where actor update is skipped"""

    actor_obs_keys: List[str] = field(default_factory=lambda: ["actor_obs"])
    critic_obs_keys: List[str] = field(default_factory=lambda: ["critic_obs"])


    offline_pretrain_steps: int = 10000
    """number of CQL gradient steps before online finetuning"""

    online_total_steps: int = 40000
    """number of online finetuning gradient steps after offline pretraining"""

    online_eval_interval: int = 0
    """online phase evaluation interval. 0 disables online eval during finetuning"""

    online_warmup_steps: int = 1000
    """environment steps collected into online replay before online updates start"""

    online_collect_steps: int = 1
    """environment steps collected before each online update block"""

    updates_per_collect: int = 1
    """online gradient steps after each online collection block"""

    online_buffer_size: int = 524288
    """maximum number of online transitions stored in replay"""

    online_random_warmup: bool = False
    """collect warmup transitions with uniform random actions instead of the pretrained policy"""

    mixing_ratio_schedule: Literal["fixed", "linear"] = "fixed"
    """offline/online batch mixing schedule during online finetuning"""

    offline_mixing_ratio: float = 0.5
    """fixed offline fraction when mixing_ratio_schedule is fixed"""

    offline_mixing_start: float = 0.5
    """initial offline fraction when mixing_ratio_schedule is linear"""

    offline_mixing_end: float = 0.0
    """final offline fraction when mixing_ratio_schedule is linear"""

    mixing_anneal_steps: int = 10000
    """number of online gradient steps used to anneal the offline fraction"""

#============================================================================================


#===================================== FOR CQL ===============================================
@dataclass(frozen=True)
class OS_CQLConfig:
    num_learning_iterations: int = 25000
    """total timesteps of the experiments"""

    critic_learning_rate: float = 3e-4
    """the learning rate of the critic"""

    actor_learning_rate: float = 1e-4
    """the learning rate for the actor"""

    alpha_learning_rate: float = 3e-4
    """the learning rate for the alpha"""

    buffer_size: int = 1024
    """the replay memory buffer size per environment"""

    num_steps: int = 1
    """the number of steps to use for the multi-step return"""

    gamma: float = 0.97
    """the discount factor gamma"""

    tau: float = 0.125
    """target smoothing coefficient (default: 0.005)"""

    batch_size: int = 2048
    """the batch size of sample from the replay memory"""

    learning_starts: int = 10
    """timestep to start learning"""

    policy_frequency: int = 4
    """the frequency of training policy (delayed)"""

    num_updates: int = 8
    """the number of updates to perform per step"""

    eval_interval: int = 1000
    """steps per offline_learn() call when max_steps is not provided"""

    cql_num_action_samples: int = 10
    """number of repeated action samples per state for conservative regularization"""

    cql_temperature: float = 1.0
    """temperature used in conservative log-sum-exp aggregation"""

    cql_weight: float = 5.0
    """weight of conservative quantile regularization"""

    use_lagrange: bool = False
    """whether to use Lagrange multiplier auto-tuning for CQL conservative loss"""

    cql_target_action_gap: float = 10.0
    """target CQL gap threshold used by Lagrange mode (higher -> less conservative)"""

    cql_lagrange_learning_rate: float = 3e-4
    """learning rate for CQL Lagrange multiplier optimizer"""

    cql_lagrange_init: float = 1.0
    """initial value of CQL Lagrange multiplier"""

    cql_lagrange_max: float = 1e6
    """maximum clamp value for CQL Lagrange multiplier"""

    use_curr_tail_penalty: bool = False
    """whether to add an extra top-k tail penalty on (q_curr - curr_logp)"""

    curr_tail_weight: float = 0.0
    """weight for the additional current-proposal top-k tail penalty"""

    curr_tail_top_frac: float = 0.2
    """top fraction used for top-k tail extraction from current proposal samples"""

    bc_weight: float = 0.0
    """optional actor BC regularization weight (actor_loss += bc_weight * MSE(pi(s), a_data))"""

    target_entropy_ratio: float = 0.0
    """the ratio of the target entropy to the number of actions"""

    num_atoms: int = 101
    """number of quantile fractions (kept name for backward compatibility)"""

    v_min: float = -20.0
    """the minimum value of the support"""

    v_max: float = 20.0
    """the maximum value of the support"""

    quantile_huber_kappa: float = 1.0
    """Huber threshold for quantile regression loss"""

    critic_hidden_dim: int = 768
    """the hidden dimension of the critic network"""

    actor_hidden_dim: int = 512
    """the hidden dimension of the actor network"""

    use_symmetry: bool = False
    """whether to use symmetry"""

    alpha_init: float = 0.001
    """the initial value of the alpha"""

    use_autotune: bool = True
    """whether to use autotune for the alpha"""

    use_tanh: bool = True
    """whether to use tanh for the action"""

    log_std_max: float = 0.0
    """the maximum value of the log std"""

    log_std_min: float = -5.0
    """the minimum value of the log std"""

    compile: bool = True
    """whether to use torch.compile."""

    obs_normalization: bool = True
    """whether to enable observation normalization"""

    use_layer_norm: bool = True
    """whether to use layer normalization"""

    num_q_networks: int = 2
    """number of Q-networks to ensemble"""

    max_grad_norm: float = 0.0
    """the maximum gradient norm"""

    amp: bool = True
    """whether to use amp"""

    amp_dtype: str = "bf16"
    """the dtype of the amp"""

    weight_decay: float = 0.001
    """the weight decay of the optimizer"""

    save_interval: int = 1000
    """the interval to save the model"""

    logging_interval: int = 100
    """the interval to log the metrics"""

    offline_dataset_path: str = "offline_data/fastsac_dataset.h5"
    """path to fixed offline dataset"""

    offline_block_size: int = 65536
    """number of contiguous transitions to read per HDF5 block refill"""

    offline_buffer_capacity: int = 262144
    """maximum number of transitions held in CPU RAM shuffle buffer"""

    offline_refill_threshold: int = 65536
    """refill shuffle buffer when remaining unsampled transitions fall below this threshold"""

    offline_pin_memory: bool = True
    """pin sampled CPU batches before CPU->GPU transfer"""

    offline_shuffle_block_order: bool = True
    """shuffle the order of contiguous HDF5 blocks each pass while keeping each block read contiguous"""

    use_gpu_cache: bool = False
    """whether to load the full offline dataset into GPU memory and sample directly on-device"""

    encoder_obs_key: str = "perception_obs"
    """the key of the encoder observation. only valid if use_cnn_encoder is True"""

    encoder_obs_shape: tuple[int, int, int] = (1, 13, 9)
    """the shape of the encoder observation. only valid if use_cnn_encoder is True"""

    use_cnn_encoder: bool = False
    """whether to use CNN for the encoder"""

    actor_warmup_steps: int = 500
    """number of initial global steps where actor update is skipped"""

    actor_obs_keys: List[str] = field(default_factory=lambda: ["actor_obs"])
    critic_obs_keys: List[str] = field(default_factory=lambda: ["critic_obs"])

    cql_gap_margin : int = 5
    cql_gap_softplus_tau : int = 10
    use_softplus : bool = False
    """For One-side Conservative Q-learning"""

#============================================================================================


@dataclass(frozen=True)
class OS_CALQLConfig:
    num_learning_iterations: int = 25000
    """total timesteps of the experiments"""

    critic_learning_rate: float = 3e-4
    """the learning rate of the critic"""

    actor_learning_rate: float = 1e-4
    """the learning rate for the actor"""

    alpha_learning_rate: float = 3e-4
    """the learning rate for the alpha"""

    buffer_size: int = 1024
    """the replay memory buffer size per environment"""

    num_steps: int = 1
    """the number of steps to use for the multi-step return"""

    gamma: float = 0.97
    """the discount factor gamma"""

    tau: float = 0.125
    """target smoothing coefficient (default: 0.005)"""

    batch_size: int = 2048
    """the batch size of sample from the replay memory"""

    learning_starts: int = 10
    """timestep to start learning"""

    policy_frequency: int = 4
    """the frequency of training policy (delayed)"""

    num_updates: int = 8
    """the number of updates to perform per step"""

    eval_interval: int = 1000
    """steps per offline_learn() call when max_steps is not provided"""

    cql_num_action_samples: int = 10
    """number of repeated action samples per state for conservative regularization"""

    cql_temperature: float = 1.0
    """temperature used in conservative log-sum-exp aggregation"""

    cql_weight: float = 5.0
    """weight of conservative quantile regularization"""

    calql_use_mc_return: bool = True
    """whether to calibrate sampled CQL Q-values with dataset/online Monte-Carlo returns"""

    calql_require_mc_return: bool = True
    """whether OS-CAL-QL setup should fail if the offline dataset has no mc_return key"""

    calql_validate_complete_episodes: bool = True
    """whether OS-CAL-QL setup should validate episode_data_complete when present"""

    calql_mc_gamma: float | None = None
    """discount used for online MC return calculation; None uses gamma"""

    use_lagrange: bool = False
    """whether to use Lagrange multiplier auto-tuning for CQL conservative loss"""

    cql_target_action_gap: float = 10.0
    """target CQL gap threshold used by Lagrange mode (higher -> less conservative)"""

    cql_lagrange_learning_rate: float = 3e-4
    """learning rate for CQL Lagrange multiplier optimizer"""

    cql_lagrange_init: float = 1.0
    """initial value of CQL Lagrange multiplier"""

    cql_lagrange_max: float = 1e6
    """maximum clamp value for CQL Lagrange multiplier"""

    use_curr_tail_penalty: bool = False
    """whether to add an extra top-k tail penalty on (q_curr - curr_logp)"""

    curr_tail_weight: float = 0.0
    """weight for the additional current-proposal top-k tail penalty"""

    curr_tail_top_frac: float = 0.2
    """top fraction used for top-k tail extraction from current proposal samples"""

    bc_weight: float = 0.0
    """optional actor BC regularization weight (actor_loss += bc_weight * MSE(pi(s), a_data))"""

    target_entropy_ratio: float = 0.0
    """the ratio of the target entropy to the number of actions"""

    num_atoms: int = 101
    """number of quantile fractions (kept name for backward compatibility)"""

    v_min: float = -20.0
    """the minimum value of the support"""

    v_max: float = 20.0
    """the maximum value of the support"""

    quantile_huber_kappa: float = 1.0
    """Huber threshold for quantile regression loss"""

    critic_hidden_dim: int = 768
    """the hidden dimension of the critic network"""

    actor_hidden_dim: int = 512
    """the hidden dimension of the actor network"""

    use_symmetry: bool = False
    """whether to use symmetry"""

    alpha_init: float = 0.001
    """the initial value of the alpha"""

    use_autotune: bool = True
    """whether to use autotune for the alpha"""

    use_tanh: bool = True
    """whether to use tanh for the action"""

    log_std_max: float = 0.0
    """the maximum value of the log std"""

    log_std_min: float = -5.0
    """the minimum value of the log std"""

    compile: bool = True
    """whether to use torch.compile."""

    obs_normalization: bool = True
    """whether to enable observation normalization"""

    use_layer_norm: bool = True
    """whether to use layer normalization"""

    num_q_networks: int = 2
    """number of Q-networks to ensemble"""

    max_grad_norm: float = 0.0
    """the maximum gradient norm"""

    amp: bool = True
    """whether to use amp"""

    amp_dtype: str = "bf16"
    """the dtype of the amp"""

    weight_decay: float = 0.001
    """the weight decay of the optimizer"""

    save_interval: int = 1000
    """the interval to save the model"""

    logging_interval: int = 100
    """the interval to log the metrics"""

    offline_dataset_path: str = "offline_data/fastsac_dataset.h5"
    """path to fixed offline dataset"""

    offline_block_size: int = 65536
    """number of contiguous transitions to read per HDF5 block refill"""

    offline_buffer_capacity: int = 262144
    """maximum number of transitions held in CPU RAM shuffle buffer"""

    offline_refill_threshold: int = 65536
    """refill shuffle buffer when remaining unsampled transitions fall below this threshold"""

    offline_pin_memory: bool = True
    """pin sampled CPU batches before CPU->GPU transfer"""

    offline_shuffle_block_order: bool = True
    """shuffle the order of contiguous HDF5 blocks each pass while keeping each block read contiguous"""

    use_gpu_cache: bool = False
    """whether to load the full offline dataset into GPU memory and sample directly on-device"""

    encoder_obs_key: str = "perception_obs"
    """the key of the encoder observation. only valid if use_cnn_encoder is True"""

    encoder_obs_shape: tuple[int, int, int] = (1, 13, 9)
    """the shape of the encoder observation. only valid if use_cnn_encoder is True"""

    use_cnn_encoder: bool = False
    """whether to use CNN for the encoder"""

    actor_warmup_steps: int = 500
    """number of initial global steps where actor update is skipped"""

    actor_obs_keys: List[str] = field(default_factory=lambda: ["actor_obs"])
    critic_obs_keys: List[str] = field(default_factory=lambda: ["critic_obs"])


    offline_pretrain_steps: int = 10000
    """number of CQL gradient steps before online finetuning"""

    online_total_steps: int = 40000
    """number of online finetuning gradient steps after offline pretraining"""

    online_eval_interval: int = 0
    """online phase evaluation interval. 0 disables online eval during finetuning"""

    online_warmup_steps: int = 1000
    """environment steps collected into online replay before online updates start"""

    online_collect_steps: int = 1
    """environment steps collected before each online update block"""

    updates_per_collect: int = 1
    """online gradient steps after each online collection block"""

    online_buffer_size: int = 524288
    """maximum number of online transitions stored in replay"""

    online_random_warmup: bool = False
    """collect warmup transitions with uniform random actions instead of the pretrained policy"""

    mixing_ratio_schedule: Literal["fixed", "linear"] = "fixed"
    """offline/online batch mixing schedule during online finetuning"""

    offline_mixing_ratio: float = 0.5
    """fixed offline fraction when mixing_ratio_schedule is fixed"""

    offline_mixing_start: float = 0.5
    """initial offline fraction when mixing_ratio_schedule is linear"""

    offline_mixing_end: float = 0.0
    """final offline fraction when mixing_ratio_schedule is linear"""

    mixing_anneal_steps: int = 10000
    """number of online gradient steps used to anneal the offline fraction"""

    cql_gap_margin : int = 5
    cql_gap_softplus_tau : int = 10
    use_softplus : bool = False
    """For One-side Conservative Q-learning"""

#============================================================================================





@dataclass(frozen=True)
class IQLConfig:
    num_learning_iterations: int = 25000
    """total gradient update iterations"""

    critic_learning_rate: float = 3e-4
    """learning rate for Q networks"""

    value_learning_rate: float = 3e-4
    """learning rate for value network"""

    actor_learning_rate: float = 3e-4
    """learning rate for actor network"""

    batch_size: int = 8192
    """global batch size"""

    num_updates: int = 8
    """number of gradient updates per outer step"""

    eval_interval: int = 1000
    """steps per offline_learn() call when max_steps is not provided"""

    discount: float = 0.97
    """discount factor"""

    reward_scale: float = 5.0
    """multiplicative scale applied to dataset rewards before IQL Bellman updates"""

    bootstrap_truncations: bool = False
    """whether timeout/truncation rows retain bootstrap value in IQL targets"""

    tau: float = 0.005
    """soft update coefficient for Q target"""

    expectile: float = 0.7
    """expectile coefficient for value regression"""

    beta: float = 3.0
    """advantage temperature for actor weighting"""

    max_weight: float = 100.0
    """maximum clip for exp(beta * advantage)"""

    critic_hidden_dim: int = 768
    """hidden dimension of Q networks"""

    value_hidden_dim: int = 768
    """hidden dimension of value network"""

    actor_hidden_dim: int = 512
    """hidden dimension of actor network"""

    use_symmetry: bool = False
    """whether to apply symmetry augmentation to offline batches"""

    use_tanh: bool = True
    """whether to use tanh-squashed actor"""

    log_std_max: float = 0.0
    """maximum log std for actor"""

    log_std_min: float = -5.0
    """minimum log std for actor"""

    compile: bool = True
    """whether to use torch.compile for update functions"""

    obs_normalization: bool = True
    """whether to normalize actor/critic observations"""

    use_layer_norm: bool = True
    """whether to use layer normalization in networks"""

    max_grad_norm: float = 0.0
    """max grad norm (0 disables clipping)"""

    amp: bool = True
    """whether to use AMP"""

    amp_dtype: str = "bf16"
    """AMP dtype: bf16 or fp16"""

    weight_decay: float = 0.001
    """weight decay for optimizers"""

    save_interval: int = 1000
    """checkpoint interval"""

    logging_interval: int = 100
    """logging interval"""

    offline_dataset_path: str = "offline_data/fastsac_dataset.h5"
    """path to fixed offline dataset"""

    encoder_obs_key: str = "perception_obs"
    """encoder observation key, used only when use_cnn_encoder is True"""

    encoder_obs_shape: tuple[int, int, int] = (1, 13, 9)
    """encoder observation shape, used only when use_cnn_encoder is True"""

    use_cnn_encoder: bool = False
    """whether to use CNN actor encoder"""

    actor_obs_keys: List[str] = field(default_factory=lambda: ["actor_obs"])
    critic_obs_keys: List[str] = field(default_factory=lambda: ["critic_obs"])


@dataclass(frozen=True)
class BCConfig:
    num_learning_iterations: int = 25000
    """total gradient update iterations"""

    actor_learning_rate: float = 3e-4
    """learning rate for actor network"""

    batch_size: int = 8192
    """global batch size"""

    num_updates: int = 8
    """number of gradient updates per outer step"""

    eval_interval: int = 1000
    """steps per offline_learn() call when max_steps is not provided"""

    actor_hidden_dim: int = 512
    """hidden dimension of actor network"""

    use_symmetry: bool = False
    """whether to apply symmetry augmentation to offline batches"""

    use_tanh: bool = True
    """whether to use tanh-squashed actor"""

    log_std_max: float = 0.0
    """maximum log std for actor"""

    log_std_min: float = -5.0
    """minimum log std for actor"""

    compile: bool = True
    """whether to use torch.compile for update functions"""

    obs_normalization: bool = True
    """whether to normalize actor observations"""

    use_layer_norm: bool = True
    """whether to use layer normalization in actor"""

    max_grad_norm: float = 0.0
    """max grad norm (0 disables clipping)"""

    amp: bool = True
    """whether to use AMP"""

    amp_dtype: str = "bf16"
    """AMP dtype: bf16 or fp16"""

    weight_decay: float = 0.001
    """weight decay for optimizer"""

    save_interval: int = 1000
    """checkpoint interval"""

    logging_interval: int = 100
    """logging interval"""

    offline_dataset_path: str = "offline_data/fastsac_dataset.h5"
    """path to fixed offline dataset"""

    encoder_obs_key: str = "perception_obs"
    """encoder observation key, used only when use_cnn_encoder is True"""

    encoder_obs_shape: tuple[int, int, int] = (1, 13, 9)
    """encoder observation shape, used only when use_cnn_encoder is True"""

    use_cnn_encoder: bool = False
    """whether to use CNN actor encoder"""

    actor_obs_keys: List[str] = field(default_factory=lambda: ["actor_obs"])
    critic_obs_keys: List[str] = field(default_factory=lambda: ["critic_obs"])


@dataclass(frozen=True)
class WBCConfig(BCConfig):
    """Advantage-weighted behavior cloning using AW-CQL's fixed transition sidecar."""

    aw_weights_path: str = ""
    """Path to the .aw_weights.npz sidecar; empty = offline_dataset_path + '.aw_weights.npz'."""


@dataclass(frozen=True)
class TD3BCConfig:
    num_learning_iterations: int = 25000
    """total gradient update iterations"""

    critic_learning_rate: float = 3e-4
    """learning rate for critic network"""

    actor_learning_rate: float = 3e-4
    """learning rate for actor network"""

    batch_size: int = 8192
    """global batch size"""

    num_updates: int = 8
    """number of gradient updates per outer step"""

    eval_interval: int = 1000
    """steps per offline_learn() call when max_steps is not provided"""

    discount: float = 0.97
    """discount factor"""

    reward_scale: float = 1.0
    """multiplicative scale applied to dataset rewards before TD3+BC Bellman updates"""

    bootstrap_truncations: bool = True
    """whether timeout/truncation rows retain bootstrap value in TD3 targets"""

    tau: float = 0.005
    """soft update coefficient for target networks"""

    policy_delay: int = 2
    """delayed actor/target update frequency in critic updates"""

    target_policy_noise: float = 0.2
    """std of target policy smoothing noise in normalized action space"""

    target_noise_clip: float = 0.5
    """absolute clip for target policy smoothing noise"""

    td3bc_alpha: float = 2.5
    """alpha used in lambda = alpha / mean(|Q|); set to 0 only for a pure-BC diagnostic"""

    critic_hidden_dim: int = 768
    """hidden dimension of Q networks"""

    actor_hidden_dim: int = 512
    """hidden dimension of actor network"""

    use_symmetry: bool = False
    """whether to apply symmetry augmentation to offline batches"""

    use_tanh: bool = True
    """whether to use tanh-bounded actor output in normalized u-space"""

    compile: bool = True
    """whether to use torch.compile for update functions"""

    obs_normalization: bool = True
    """whether to normalize actor/critic observations"""

    use_layer_norm: bool = True
    """whether to use layer normalization in networks"""

    max_grad_norm: float = 0.0
    """max grad norm (0 disables clipping)"""

    amp: bool = True
    """whether to use AMP"""

    amp_dtype: str = "bf16"
    """AMP dtype: bf16 or fp16"""

    save_interval: int = 1000
    """checkpoint interval"""

    logging_interval: int = 100
    """logging interval"""

    offline_dataset_path: str = "offline_data/fastsac_dataset.h5"
    """path to fixed offline dataset"""

    encoder_obs_key: str = "perception_obs"
    """encoder observation key, used only when use_cnn_encoder is True"""

    encoder_obs_shape: tuple[int, int, int] = (1, 13, 9)
    """encoder observation shape, used only when use_cnn_encoder is True"""

    use_cnn_encoder: bool = False
    """whether to use CNN actor encoder"""

    actor_obs_keys: List[str] = field(default_factory=lambda: ["actor_obs"])
    critic_obs_keys: List[str] = field(default_factory=lambda: ["critic_obs"])


@dataclass(frozen=True)
class PPOAlgoConfig:
    """Configuration for algorithm wrapper."""

    _target_: str
    """Target algorithm class."""

    _recursive_: bool
    """Whether to recursively instantiate."""

    config: PPOConfig
    """Algorithm-specific configuration."""


@dataclass(frozen=True)
class FastSACAlgoConfig:
    """Configuration for algorithm wrapper."""

    _target_: str
    """Target algorithm class."""

    _recursive_: bool
    """Whether to recursively instantiate."""

    config: FastSACConfig
    """Algorithm-specific configuration."""


@dataclass(frozen=True)
class OfflineSACAlgoConfig:
    """Configuration for offline SAC algorithm wrapper."""

    _target_: str
    """Target algorithm class."""

    _recursive_: bool
    """Whether to recursively instantiate."""

    config: OfflineSACConfig
    """Algorithm-specific configuration."""


@dataclass(frozen=True)
class CODACAlgoConfig:
    """Configuration for CODAC algorithm wrapper."""

    _target_: str
    """Target algorithm class."""

    _recursive_: bool
    """Whether to recursively instantiate."""

    config: CODACConfig
    """Algorithm-specific configuration."""


@dataclass(frozen=True)
class CQLAlgoConfig:
    """Configuration for algorithm wrapper."""

    _target_: str
    """Target algorithm class."""

    _recursive_: bool
    """Whether to recursively instantiate."""

    config: CQLConfig
    """Algorithm-specific configuration."""


@dataclass(frozen=True)
class VCCQLAlgoConfig:
    """Configuration for value-contour CQL."""

    _target_: str
    """Target algorithm class."""

    _recursive_: bool
    """Whether to recursively instantiate."""

    config: VCCQLConfig
    """Algorithm-specific configuration."""


@dataclass(frozen=True)
class HongAdvantageCQLAlgoConfig:
    """Configuration for Hong-Advantage CQL."""

    _target_: str
    """Target algorithm class."""

    _recursive_: bool
    """Whether to recursively instantiate."""

    config: HongAdvantageCQLConfig
    """Algorithm-specific configuration."""


@dataclass(frozen=True)
class EPQAlgoConfig:
    """Configuration for EPQ (Exclusively Penalized Q-learning)."""

    _target_: str
    """Target algorithm class."""

    _recursive_: bool
    """Whether to recursively instantiate."""

    config: EPQConfig
    """Algorithm-specific configuration."""


@dataclass(frozen=True)
class ODPRCQLAlgoConfig:
    """Configuration for ODPR-CQL."""

    _target_: str
    """Target algorithm class."""

    _recursive_: bool
    """Whether to recursively instantiate."""

    config: ODPRCQLConfig
    """Algorithm-specific configuration."""


@dataclass(frozen=True)
class AWCQLAlgoConfig:
    """Configuration for advantage-weighted CQL."""

    _target_: str
    """Target algorithm class."""

    _recursive_: bool
    """Whether to recursively instantiate."""

    config: AWCQLConfig
    """Algorithm-specific configuration."""


@dataclass(frozen=True)
class AsymCQLAlgoConfig:
    """Configuration wrapper for asymmetric dual-weight CQL."""

    _target_: str
    _recursive_: bool
    config: AsymCQLConfig


@dataclass(frozen=True)
class ACLQLAlgoConfig:
    """Configuration wrapper for ACL-QL."""

    _target_: str
    _recursive_: bool
    config: ACLQLConfig


@dataclass(frozen=True)
class DWCQLAlgoConfig:
    """Configuration for distributed-placement AW-CQL."""

    _target_: str
    """Target algorithm class."""

    _recursive_: bool
    """Whether to recursively instantiate."""

    config: DWCQLConfig
    """Algorithm-specific configuration."""


@dataclass(frozen=True)
class MCQAlgoConfig:
    """Configuration for mildly conservative Q-learning algorithm wrapper."""

    _target_: str
    """Target algorithm class."""

    _recursive_: bool
    """Whether to recursively instantiate."""

    config: MCQConfig
    """Algorithm-specific configuration."""


@dataclass(frozen=True)
class BFCQLAlgoConfig:
    """Configuration for body-part factorized CQL algorithm wrapper."""

    _target_: str
    """Target algorithm class."""

    _recursive_: bool
    """Whether to recursively instantiate."""

    config: BFCQLConfig
    """Algorithm-specific configuration."""



@dataclass(frozen=True)
class CALQLAlgoConfig:
    """Configuration for O2O/CAL-QL algorithm wrapper."""

    _target_: str
    """Target algorithm class."""

    _recursive_: bool
    """Whether to recursively instantiate."""

    config: CALQLConfig
    """Algorithm-specific configuration."""


@dataclass(frozen=True)
class OS_CQLAlgoConfig:
    """Configuration for algorithm wrapper."""

    _target_: str
    """Target algorithm class."""

    _recursive_: bool
    """Whether to recursively instantiate."""

    config: OS_CQLConfig
    """Algorithm-specific configuration."""


@dataclass(frozen=True)
class OS_CALQLAlgoConfig:
    """Configuration for O2O/CAL-QL algorithm wrapper."""

    _target_: str
    """Target algorithm class."""

    _recursive_: bool
    """Whether to recursively instantiate."""

    config: OS_CALQLConfig
    """Algorithm-specific configuration."""



@dataclass(frozen=True)
class IQLAlgoConfig:
    """Configuration for algorithm wrapper."""

    _target_: str
    """Target algorithm class."""

    _recursive_: bool
    """Whether to recursively instantiate."""

    config: IQLConfig
    """Algorithm-specific configuration."""


@dataclass(frozen=True)
class BCAlgoConfig:
    """Configuration for algorithm wrapper."""

    _target_: str
    """Target algorithm class."""

    _recursive_: bool
    """Whether to recursively instantiate."""

    config: BCConfig
    """Algorithm-specific configuration."""


@dataclass(frozen=True)
class WBCAlgoConfig:
    """Configuration for advantage-weighted behavior cloning."""

    _target_: str
    """Target algorithm class."""

    _recursive_: bool
    """Whether to recursively instantiate."""

    config: WBCConfig
    """Algorithm-specific configuration."""


@dataclass(frozen=True)
class TD3BCAlgoConfig:
    """Configuration for TD3+BC algorithm wrapper."""

    _target_: str
    """Target algorithm class."""

    _recursive_: bool
    """Whether to recursively instantiate."""

    config: TD3BCConfig
    """Algorithm-specific configuration."""


AlgoInitConfig = Union[
    PPOConfig,
    FastSACConfig,
    OfflineSACConfig,
    CODACConfig,
    CQLConfig,
    VCCQLConfig,
    AWCQLConfig,
    ODPRCQLConfig,
    HongAdvantageCQLConfig,
    EPQConfig,
    AsymCQLConfig,
    ACLQLConfig,
    DWCQLConfig,
    MCQConfig,
    BFCQLConfig,
    CALQLConfig,
    OS_CQLConfig,
    OS_CALQLConfig,
    IQLConfig,
    BCConfig,
    WBCConfig,
    TD3BCConfig,
]

AlgoConfig = Union[
    PPOAlgoConfig,
    FastSACAlgoConfig,
    OfflineSACAlgoConfig,
    CODACAlgoConfig,
    CQLAlgoConfig,
    VCCQLAlgoConfig,
    AWCQLAlgoConfig,
    ODPRCQLAlgoConfig,
    HongAdvantageCQLAlgoConfig,
    EPQAlgoConfig,
    AsymCQLAlgoConfig,
    ACLQLAlgoConfig,
    DWCQLAlgoConfig,
    MCQAlgoConfig,
    BFCQLAlgoConfig,
    CALQLAlgoConfig,
    OS_CQLAlgoConfig,
    OS_CALQLAlgoConfig,
    IQLAlgoConfig,
    BCAlgoConfig,
    WBCAlgoConfig,
    TD3BCAlgoConfig,
]
