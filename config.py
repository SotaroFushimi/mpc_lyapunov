"""Configuration for MPC-style Lyapunov learning & verification.

Defaults are aligned with CT-BaB's `pendulum_small_torque` configuration so
that the two-method benchmark (CT-BaB m=1 vs MPC chunked m=3) operates on the
same physics, the same ROI, and the same controller / Lyapunov capacities.
The single source of truth for the physics constants is
`benchmark/pendulum_params.py`; this dataclass mirrors those values for
backwards-compatibility with existing scripts.
"""

from dataclasses import dataclass, field
from typing import List, Optional, Union


@dataclass
class Config:
    # System (state = (theta, theta_dot), inverted pendulum, upright origin)
    state_dim: int = 2
    action_dim: int = 1
    horizon: int = 3            # m = 3 chunked horizon (per IMPLEMENTATION_PLAN)

    # Pendulum physics — small-torque variant from CT-BaB:
    # CT-BaB/models/control.py:get_dynamics("pendulum_small_torque") uses
    # PendulumDynamics(max_u=0.75) wrapped with dt=0.05 Explicit Euler.
    mass: float = 0.15
    length: float = 0.5
    damping: float = 0.1
    gravity: float = 9.81
    dt: float = 0.05
    max_torque: float = 0.75

    # Controller (CT-BaB controller_depth=4, controller_width=8, ReLU)
    policy_hidden: Union[int, List[int]] = 8
    policy_depth: int = 4
    policy_activation: str = "relu"

    # Lyapunov network (CT-BaB lyapunov_depth=4, lyapunov_width=[16,16,8],
    # R_rows=3, eps=0.01, leaky_relu, psd_form=L1)
    lyap_hidden: List[int] = field(default_factory=lambda: [16, 16, 8])
    lyap_depth: int = 4
    lyap_eps: float = 0.01
    lyap_R_rows: int = 3
    lyap_activation: str = "leaky_relu"

    # Training
    batch_size: int = 256
    lr: float = 1e-3
    epochs: int = 200
    grad_clip: float = 1.0

    # Verification (CT-BaB single-step uses kappa=0.001; multi-step P uses
    # the same role here as 'alpha' in CT-BaB's mstep config). gamma is the
    # geometric discount in our F(x) aggregation.
    gamma: float = 0.95
    kappa: float = 0.001
    rho: float = 1.0
    bound_method: str = "CROWN"  # IBP, CROWN, alpha-CROWN

    # Optional σ-weight aggregation (Long et al. 2025 / CT-BaB mstep):
    #   F(x) = (1/m) Σ σ_k V(x_k) − (1 − alpha) V(x_0)
    # When sigma_weights is None, geometric-γ form above is used (kappa active).
    # When sigma_weights is given, σ-mode is active (alpha replaces kappa).
    sigma_weights: Optional[List[float]] = None
    alpha: float = 0.02

    # Method 2′ (receding-horizon U-decrease) selector. When mode="receding",
    # the verifier wrapper computes F(x) = U_{t+1} − (1−κ) U_t and the loss
    # masks by V(x) ∈ (ε, ρ]. When mode="block" (default), the existing
    # block-wise CTBaB_Wrapper / MultiStepLyapunovLoss are used.
    mode: str = "block"
    epsilon_inner: float = 0.05

    # Wrapper output layout (only used when mode="receding"). See
    # PLAN_RECEDING_U_BAB.md §2.2.1.
    #   "compact": (B, 2) = [F, V_0]               -- legacy, no ROI bound
    #   "ctbab"  : (B, 1+1+2*x_dim) CT-BaB-compatible layout used by the
    #              ported LyapunovLoss + training-time BaB.
    wrapper_output_format: str = "compact"

    # ----- BaB / CT-BaB-style training knobs (active when mode="receding"
    #       and wrapper_output_format="ctbab"). See PLAN_RECEDING_U_BAB
    #       §2.2.7. Defaults mirror CT-BaB's pendulum_small_torque config
    #       except where noted.
    max_init_size: float = 0.5         # initial box width per axis (24/0.5=48 -> 2304 boxes)
    hole_size: float = 0.0             # symmetric eps-ball hole around origin (fraction of ROI)
    rho_size: float = 1.0              # uniform-sampling box radius (multiple of ROI half-width) for rho_loss
    rho_ratio: float = 0.8             # required fraction of rho samples with V<=rho
    rho_penalty: float = 1.0           # extra weight on rho_loss inside the BaB path (combined with w_rho)
    margin: float = 1e-4               # F-decrease soft margin
    pgd_alpha: float = 0.1             # PGD step as fraction of box half-width
    # BaB splitter knobs (used by Task 5 input_split):
    split_max_bf_domains: int = 256
    split_loss: str = "loss"           # 'loss' or 'violation'
    split_batch_size: Optional[int] = None
    unsafe_threshold: float = 0.0      # mark a domain unsafe if max viol > this
    bab_split_interval: int = 1        # epochs between BaB split passes
    bab_max_num_domains: int = 4096    # cap on the input-box pool size
    bab_split_start_epoch: int = 1     # epoch at which BaB splits begin
    bab_split_end_epoch: int = -1      # last epoch to split (-1 = no upper limit)

    # ----- Task 6: chunk-consistency regularizer (receding+ctbab only) -----
    # Penalizes MPC-shift mismatch r_k = a_k(x_t) − b_{k-1}(x_{t+1}) for
    # k = 1..m-1 (m-1 residuals each of action_dim). Default 0.1 mirrors the
    # F-violation scale on the small-torque pendulum so neither term dominates
    # in early training. Set to 0.0 to disable.
    chunk_consistency_weight: float = 0.1

    # Domain (state-space ROI for training/verification — CT-BaB
    # pendulum_small_torque.yaml: lower_limit=[-12,-12], upper_limit=[12,12])
    state_lower: List[float] = field(default_factory=lambda: [-12.0, -12.0])
    state_upper: List[float] = field(default_factory=lambda: [12.0, 12.0])

    # Loss weights
    w_empirical: float = 1.0
    w_verified: float = 1.0
    w_rho: float = 0.1

    # PGD attack
    pgd_steps: int = 50
    pgd_restarts: int = 10

    # Evaluation (200x200 grid over ROI matches benchmark/overlay_roa)
    grid_resolution: int = 200

    # Device
    device: str = "cuda"

    # Logging
    log_interval: int = 10
    save_interval: int = 50
