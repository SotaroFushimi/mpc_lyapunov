"""
Verification wrapper for auto_LiRPA (Alpha-beta CROWN).

CTBaB_Wrapper is a single nn.Module whose computation graph is:

    x_t  --> MPCPolicyNet --> u_flat (2D, no 3D reshape)
    x_t, u_flat --> dynamics.step (loop) --> x_1, ..., x_m
    x_0, ..., x_m --> LyapunovNet (each independently) --> V_0, ..., V_m
    V values --> decrease condition F(x)

WHY THIS PREVENTS BOUND EXPLOSION:
  - The policy NN is evaluated exactly ONCE (not m times).
  - The dynamics f is analytic (sin, +, *) -- auto_LiRPA bounds tightly.
  - The Lyapunov NN is evaluated m+1 times on DIFFERENT inputs.
    No recursive composition V(f(V(f(...)))) -- each V(x_k) is bounded
    independently.
  - All tensor ops stay 2D (no 3D reshape + slice, which is fragile in
    auto_LiRPA's BoundReshape + BoundGetitem).
"""

import torch
import torch.nn as nn

from auto_LiRPA import BoundedModule, BoundedTensor, PerturbationLpNorm

from models import MPCPolicyNet, LyapunovNet
from dynamics import InvertedPendulumDynamics


class CTBaB_Wrapper(nn.Module):
    """
    End-to-end computation graph for verification.

    Input:  x_t  (batch, state_dim)
    Output: (batch, 2)  -- column 0: F(x) (decrease condition, want < 0)
                           column 1: V(x_t) (for sublevel set check)
    """

    def __init__(self, policy: MPCPolicyNet, lyapunov: LyapunovNet,
                 dynamics: InvertedPendulumDynamics,
                 gamma: float = 0.95, kappa: float = 0.01,
                 sigma_weights=None, alpha: float = 0.02,
                 emit_trajectory: bool = False):
        super().__init__()
        self.policy = policy
        self.lyapunov = lyapunov
        self.dynamics = dynamics
        self.gamma = gamma
        self.kappa = kappa
        self.alpha = alpha
        self.horizon = policy.horizon
        self.action_dim = policy.action_dim
        # σ-mode (Long et al. / CT-BaB mstep): if sigma_weights is given, use
        # explicit per-step σ_k and α-margin in place of γ^{k-1} and κ.
        if sigma_weights is None:
            self._use_sigma = False
        else:
            self._use_sigma = True
            assert len(sigma_weights) == self.horizon, (
                f"sigma_weights length ({len(sigma_weights)}) "
                f"must equal horizon ({self.horizon})"
            )
            # Register as buffer so device-move + auto_LiRPA tracing both work.
            self.register_buffer(
                "sigma_weights",
                torch.tensor(list(sigma_weights), dtype=torch.float32),
            )
        # If True, forward() returns [F_val, V_0, x_1, ..., x_m] matching
        # CT-BaB's mstep verification signature so the same BaB / verification
        # configs can drive both methods. Default False keeps backwards-
        # compatible (F_val, V_0) output used by train.py and the ROA grid
        # exporter.
        self.emit_trajectory = emit_trajectory

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (batch, state_dim)
        Returns:
            output: (batch, 2)                            if emit_trajectory=False
                    [F_val, V_0]
            output: (batch, 2 + horizon * state_dim)      if emit_trajectory=True
                    [F_val, V_0, x_1, x_2, ..., x_m]
        """
        # 1) Policy: single NN call -> flat action sequence (2D)
        u_flat = self.policy(x)  # (batch, horizon * action_dim)

        # 2) V(x_0)
        V_0 = self.lyapunov(x)  # (batch, 1)

        # 3) Unroll dynamics step-by-step with 2D slicing (no 3D reshape).
        #    Evaluate V at each step and accumulate weighted sum directly.
        weighted_V_sum = torch.zeros(x.shape[0], 1, device=x.device, dtype=x.dtype)
        current_x = x
        x_next_list: list[torch.Tensor] = []
        if self._use_sigma:
            sig = self.sigma_weights  # (m,) buffer
        gamma_k = 1.0  # gamma^0 (geometric mode only)
        for k in range(self.horizon):
            # 2D slice: u_flat[:, k*ad:(k+1)*ad]  (auto_LiRPA friendly)
            start = k * self.action_dim
            end = start + self.action_dim
            u_k = u_flat[:, start:end]  # (batch, action_dim)
            current_x = self.dynamics.step(current_x, u_k)
            if self.emit_trajectory:
                x_next_list.append(current_x)
            V_k = self.lyapunov(current_x)  # (batch, 1)
            if self._use_sigma:
                weighted_V_sum = weighted_V_sum + sig[k] * V_k
            else:
                weighted_V_sum = weighted_V_sum + gamma_k * V_k
                gamma_k = gamma_k * self.gamma

        # 4) F(x) = (1/m) * Σ w_k V_k − (1 − margin) V_0
        margin = self.alpha if self._use_sigma else self.kappa
        F_val = weighted_V_sum / self.horizon - (1.0 - margin) * V_0

        parts = [F_val, V_0]
        if self.emit_trajectory:
            parts.extend(x_next_list)
        return torch.cat(parts, dim=-1)


class RecedingU_Wrapper(nn.Module):
    """End-to-end verification graph for the receding-horizon U-decrease
    (Method 2′, per PLAN_RECEDING_U.md and PLAN_RECEDING_U_BAB.md).

    Forward pass:

        chunk1 = π(x_t)         (single policy call)
        x_1, x_2, x_3 = open-loop unroll of chunk1 from x_t
        V_0..V_3 = LyapunovNet on x_t..x_3

        chunk2 = π(x_1)         (second policy call -- one nesting level)
        x'_2, x'_3, x'_4 = open-loop unroll of chunk2 from x_1
        V'_2, V'_3, V'_4 = LyapunovNet on those

        U_t   = V_0 + σ_1 V_1 + σ_2 V_2 + σ_3 V_3
        U_t+1 = V_1 + σ_1 V'_2 + σ_2 V'_3 + σ_3 V'_4
        F     = U_t+1 − (1 − κ) U_t

    Output formats (selected via ``output_format``):

      ``"compact"`` (default, backward-compat):
          (batch, 2) = [F, V_0]
          Used by the legacy random-sampling trainer and the existing ROA
          grid exporter.

      ``"ctbab"`` (Phase 1 of PLAN_RECEDING_U_BAB):
          (batch, 1 + 1 + 2*x_dim) = [-V_0, F, ReLU(state_lower - x_1),
                                              ReLU(x_1 - state_upper)]
          Output convention matches CT-BaB's ``ModelControl.forward`` so the
          ported ``LyapunovLoss`` (3-mode empirical/verified/rho) and the
          BaB splitter can drive both methods. K=1: only x_1 = φ(x_t)
          (the receding-horizon deployment state) is required to stay
          inside the ROI; deeper unrolled states (x_2, x_3, x'_2..x'_4)
          enter only the F decrease term, not the ROI containment term.
          See PLAN_RECEDING_U_BAB.md §2.2.1 for the rationale and §5.1
          for the K=1 vs K=6 trade-off.
    """

    def __init__(self, policy: MPCPolicyNet, lyapunov: LyapunovNet,
                 dynamics: InvertedPendulumDynamics,
                 sigma_weights, kappa: float = 0.001,
                 output_format: str = "compact",
                 state_lower=None, state_upper=None,
                 use_taylor: bool = False,
                 taylor_anchor: str = "x_t",
                 taylor_include_quadratic_residual: bool = True,
                 sigma_trainable: bool = False,
                 sigma_param_form: str = "free",
                 sigma_init=None,
                 gamma_init: float = 0.95):
        super().__init__()
        self.policy = policy
        self.lyapunov = lyapunov
        self.dynamics = dynamics
        self.kappa = kappa
        self.horizon = policy.horizon
        self.action_dim = policy.action_dim
        assert len(sigma_weights) == self.horizon, (
            f"sigma_weights length ({len(sigma_weights)}) "
            f"must equal horizon ({self.horizon})"
        )
        self._setup_sigma(
            sigma_weights, sigma_trainable, sigma_param_form,
            sigma_init, gamma_init,
        )

        if output_format not in ("compact", "ctbab"):
            raise ValueError(
                f"output_format={output_format!r} not in {{'compact','ctbab'}}"
            )
        self.output_format = output_format
        if output_format == "ctbab":
            if state_lower is None or state_upper is None:
                raise ValueError(
                    "output_format='ctbab' requires state_lower and "
                    "state_upper for K=1 ROI containment violation columns"
                )
            self.register_buffer(
                "state_lower",
                torch.as_tensor(list(state_lower), dtype=torch.float32),
            )
            self.register_buffer(
                "state_upper",
                torch.as_tensor(list(state_upper), dtype=torch.float32),
            )

        # Taylor opts. Phase 1: 'x_t' / 'per_step' anchors only.
        self.use_taylor = bool(use_taylor)
        if taylor_anchor not in ("x_t", "per_step"):
            raise ValueError(
                f"taylor_anchor={taylor_anchor!r} not in {{'x_t','per_step'}}"
            )
        self.taylor_anchor = taylor_anchor
        self.taylor_include_quadratic_residual = bool(
            taylor_include_quadratic_residual
        )

    def _setup_sigma(self, sigma_weights, trainable, form, sigma_init,
                     gamma_init):
        """Wire sigma as buffer (frozen) or Parameter (trainable) under one
        of three parameterizations. sigma_0 = 1 is implicit (no parameter).
        """
        import math
        m = self.horizon
        if sigma_init is not None:
            init = torch.as_tensor(list(sigma_init), dtype=torch.float32)
        elif sigma_weights is not None:
            init = torch.as_tensor(list(sigma_weights), dtype=torch.float32)
        else:
            init = torch.tensor(
                [gamma_init ** (k - 1) for k in range(1, m + 1)],
                dtype=torch.float32,
            )
        if init.numel() != m:
            raise ValueError(
                f"sigma init length {init.numel()} must equal horizon {m}"
            )

        if not trainable:
            self.register_buffer("sigma_weights", init)
            self.sigma_param_form = "buffer"
            return

        self.sigma_param_form = form
        if form == "free":
            raw_init = torch.log(
                torch.exp(init.clamp(min=1e-8)) - 1.0 + 1e-12
            )
            self.sigma_raw = torch.nn.Parameter(raw_init)
        elif form == "gamma":
            g0 = float(min(max(gamma_init, 1e-4), 1 - 1e-4))
            logit_init = torch.tensor(
                [math.log(g0 / (1 - g0))], dtype=torch.float32,
            )
            self.gamma_logit = torch.nn.Parameter(logit_init)
        elif form == "monotone":
            ratios = torch.empty(m, dtype=torch.float32)
            prev = torch.tensor(1.0)
            for k in range(m):
                r = (init[k] / prev).clamp(min=1e-4, max=1 - 1e-4)
                ratios[k] = torch.log(r / (1 - r))
                prev = init[k]
            self.sigma_deltas = torch.nn.Parameter(ratios)
        else:
            raise ValueError(
                f"sigma_param_form={form!r} not in {{'free','gamma','monotone'}}"
            )

    @property
    def sigma(self):
        """Resolved sigma vector of length m (sigma_0 = 1 implicit)."""
        import torch.nn.functional as F
        if self.sigma_param_form == "buffer":
            return self.sigma_weights
        if self.sigma_param_form == "free":
            return F.softplus(self.sigma_raw)
        if self.sigma_param_form == "gamma":
            g = torch.sigmoid(self.gamma_logit).squeeze(0)
            ks = torch.arange(self.horizon,
                              device=g.device, dtype=g.dtype)
            return g ** ks
        if self.sigma_param_form == "monotone":
            r = torch.sigmoid(self.sigma_deltas)
            return torch.cumprod(r, dim=0)
        raise RuntimeError(self.sigma_param_form)

    def _unroll_chunk(self, x0: torch.Tensor, u_flat: torch.Tensor) -> list:
        """Open-loop unroll: returns [x0, x1, ..., x_m] (length m+1).

        Delegates to `dynamics.rollout` so the Taylor branch (selected by
        self.use_taylor) and the analytic branch share one code path.
        Soundness of K=1 ROI containment and chunk2 anchor is enforced in
        `forward()` by computing x_1_true = dynamics.step(x_t, u_0) outside
        this rollout (Taylor-only) chain.
        """
        from dynamics import rollout
        return rollout(
            self.dynamics, x0, u_flat,
            action_dim=self.action_dim, horizon=self.horizon,
            use_taylor=self.use_taylor,
            taylor_anchor=self.taylor_anchor,
            include_quadratic_residual=self.taylor_include_quadratic_residual,
        )

    def compute_chunk_residuals(self, x: torch.Tensor) -> torch.Tensor:
        """MPC-shifting consistency residuals between chunk1 and chunk2.

        chunk1 = π(x_t)        = [a_0, a_1, ..., a_{m-1}]
        chunk2 = π(x_{t+1})    = [b_0, b_1, ..., b_{m-1}]   with x_{t+1} ANALYTIC

        r_k = a_k − b_{k-1}    (k = 1..m-1)   -- training-only regularizer.
        """
        u_flat_1 = self.policy(x)
        u_0 = u_flat_1[:, 0:self.action_dim]
        x_1_true = self.dynamics.step(x, u_0)
        u_flat_2 = self.policy(x_1_true)
        nu = self.action_dim
        residuals = []
        for k in range(1, self.horizon):
            a_k = u_flat_1[:, k * nu:(k + 1) * nu]
            b_km1 = u_flat_2[:, (k - 1) * nu:k * nu]
            residuals.append(a_k - b_km1)
        return torch.cat(residuals, dim=-1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # ----- chunk 1 from x_t (Taylor or analytic per self.use_taylor) -----
        u_flat_1 = self.policy(x)                              # (B, m*nu)
        states1 = self._unroll_chunk(x, u_flat_1)              # length m+1

        V_0 = self.lyapunov(states1[0])
        sig = self.sigma
        U_t = V_0
        for k in range(1, self.horizon + 1):
            U_t = U_t + sig[k - 1] * self.lyapunov(states1[k])

        # ----- ALWAYS-ANALYTIC x_1 for soundness -----
        # K=1 ROI containment + chunk2 anchor MUST use the true dynamics, not
        # Taylor. When use_taylor=False this equals states1[1] up to fp noise.
        u_0 = u_flat_1[:, 0:self.action_dim]
        x_1_true = self.dynamics.step(x, u_0)

        # ----- chunk 2 from analytic x_{t+1} -----
        u_flat_2 = self.policy(x_1_true)
        states2 = self._unroll_chunk(x_1_true, u_flat_2)

        U_tp1 = self.lyapunov(states2[0])
        for k in range(1, self.horizon + 1):
            U_tp1 = U_tp1 + sig[k - 1] * self.lyapunov(states2[k])

        F_val = U_tp1 - (1.0 - self.kappa) * U_t

        if self.output_format == "compact":
            return torch.cat([F_val, V_0], dim=-1)             # (B, 2)

        # ctbab format: K=1 ROI uses analytic x_1_true (soundness-critical).
        roi_lower_vio = torch.relu(self.state_lower - x_1_true)
        roi_upper_vio = torch.relu(x_1_true - self.state_upper)
        return torch.cat(
            [-V_0, F_val, roi_lower_vio, roi_upper_vio], dim=-1
        )


def build_models(cfg, device, emit_trajectory: bool = False):
    """Factory: build all models from config. Dispatches wrapper on cfg.mode."""
    u_lo = torch.tensor([-cfg.max_torque])
    u_up = torch.tensor([cfg.max_torque])

    policy = MPCPolicyNet(
        state_dim=cfg.state_dim, action_dim=cfg.action_dim,
        horizon=cfg.horizon, hidden=cfg.policy_hidden,
        depth=cfg.policy_depth,
        activation=getattr(cfg, "policy_activation", "relu"),
        u_lo=u_lo, u_up=u_up,
    ).to(device)

    lyapunov = LyapunovNet(
        state_dim=cfg.state_dim, hidden=cfg.lyap_hidden,
        depth=cfg.lyap_depth, eps=cfg.lyap_eps,
        R_rows=cfg.lyap_R_rows,
        activation=getattr(cfg, "lyap_activation", "leaky_relu"),
    ).to(device)

    dynamics = InvertedPendulumDynamics(
        m=cfg.mass, l=cfg.length, beta=cfg.damping,
        g=cfg.gravity, dt=cfg.dt,
    ).to(device)

    mode = getattr(cfg, "mode", "block")
    if mode == "block":
        wrapper = CTBaB_Wrapper(
            policy=policy, lyapunov=lyapunov, dynamics=dynamics,
            gamma=cfg.gamma, kappa=cfg.kappa,
            sigma_weights=getattr(cfg, "sigma_weights", None),
            alpha=getattr(cfg, "alpha", 0.02),
            emit_trajectory=emit_trajectory,
        ).to(device)
    elif mode == "receding":
        sigma = getattr(cfg, "sigma_weights", None)
        if sigma is None:
            raise ValueError("mode='receding' requires cfg.sigma_weights")
        if emit_trajectory:
            raise NotImplementedError(
                "emit_trajectory not supported in receding mode (unused by our BaB)"
            )
        fmt = getattr(cfg, "wrapper_output_format", "compact")
        wrapper = RecedingU_Wrapper(
            policy=policy, lyapunov=lyapunov, dynamics=dynamics,
            sigma_weights=sigma, kappa=cfg.kappa,
            output_format=fmt,
            state_lower=getattr(cfg, "state_lower", None),
            state_upper=getattr(cfg, "state_upper", None),
            use_taylor=getattr(cfg, "use_taylor", False),
            taylor_anchor=getattr(cfg, "taylor_anchor", "x_t"),
            taylor_include_quadratic_residual=getattr(
                cfg, "taylor_include_quadratic_residual", True),
            sigma_trainable=getattr(cfg, "sigma_trainable", False),
            sigma_param_form=getattr(cfg, "sigma_param_form", "free"),
            sigma_init=getattr(cfg, "sigma_init", None),
            gamma_init=getattr(cfg, "gamma", 0.95),
        ).to(device)
    else:
        raise ValueError(
            f"unknown cfg.mode={mode!r} (expected 'block' or 'receding')"
        )

    return policy, lyapunov, dynamics, wrapper


def create_bounded_model(wrapper: nn.Module, state_dim: int,
                         device: torch.device) -> BoundedModule:
    """Wrap a verification module with auto_LiRPA's BoundedModule.

    Accepts both CTBaB_Wrapper (block mode) and RecedingU_Wrapper (Method 2').
    Pins the lazily-initialized BoundSin lookup tables to ``device`` after
    construction so the trig tangent-branch path does not mix CPU tables with
    CUDA indices on the deeper receding graph (auto_LiRPA bug at
    operators/trigonometric.py:302).
    """
    dummy_input = torch.zeros(2, state_dim, device=device)
    bound_opts = {
        "conv_mode": "matrix",
        "param": {"auto_requires_grad": False},
        "infer_batch_dim": [],
    }
    bounded_model = BoundedModule(
        wrapper, (dummy_input,),
        bound_opts=bound_opts, device=device,
    )

    # One-shot device pin for BoundSin's class-level tangent-branch tables.
    # Tables init lazily on first BoundSin construction (during the trace
    # above), then are class attrs forever -- if first init was on CPU and
    # the run is CUDA, indexing them with CUDA tensors crashes. The receding
    # wrapper's 4-step sin chain triggers the tangent path on small boxes.
    try:
        from auto_LiRPA.operators.trigonometric import BoundSin
        for attr in ("xl_lower_tb", "xl_upper_tb", "xu_lower_tb", "xu_upper_tb"):
            tbl = getattr(BoundSin, attr, None)
            if tbl is None:
                continue
            # Tables are lists of tensors per the indexing pattern tbl[0][idx].
            if isinstance(tbl, (list, tuple)):
                setattr(BoundSin, attr,
                        type(tbl)(t.to(device) if torch.is_tensor(t) else t
                                  for t in tbl))
            elif torch.is_tensor(tbl):
                setattr(BoundSin, attr, tbl.to(device))
    except Exception as e:
        # Pinning is best-effort; if auto_LiRPA changes the table layout we
        # don't want to block training. The original CUDA-mismatch crash
        # surfaces immediately if pinning failed.
        print(f"[verifier] BoundSin device-pin skipped: {e!r}", flush=True)

    return bounded_model


def get_verified_bounds(bounded_model: BoundedModule,
                        x_L: torch.Tensor, x_U: torch.Tensor,
                        method: str = "CROWN") -> torch.Tensor:
    """
    Compute upper bounds on the wrapper output over [x_L, x_U].

    Returns ub: (batch, 2). If ub[:, 0] < 0, decrease condition is verified.
    """
    x_M = (x_L + x_U) / 2
    ptb = PerturbationLpNorm(x_L=x_L, x_U=x_U)
    x = BoundedTensor(x_M, ptb)
    # bound_lower=False: we only need upper bounds (2x speedup)
    _, ub = bounded_model.compute_bounds(x=(x,), method=method, bound_lower=False)
    return ub
