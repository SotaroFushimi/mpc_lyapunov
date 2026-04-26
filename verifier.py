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
                 emit_trajectory: bool = False):
        super().__init__()
        self.policy = policy
        self.lyapunov = lyapunov
        self.dynamics = dynamics
        self.gamma = gamma
        self.kappa = kappa
        self.horizon = policy.horizon
        self.action_dim = policy.action_dim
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
        #    Evaluate V at each step and accumulate discounted sum directly.
        weighted_V_sum = torch.zeros(x.shape[0], 1, device=x.device, dtype=x.dtype)
        current_x = x
        gamma_k = 1.0  # gamma^0
        x_next_list: list[torch.Tensor] = []
        for k in range(self.horizon):
            # 2D slice: u_flat[:, k*ad:(k+1)*ad]  (auto_LiRPA friendly)
            start = k * self.action_dim
            end = start + self.action_dim
            u_k = u_flat[:, start:end]  # (batch, action_dim)
            current_x = self.dynamics.step(current_x, u_k)
            if self.emit_trajectory:
                x_next_list.append(current_x)
            V_k = self.lyapunov(current_x)  # (batch, 1)
            weighted_V_sum = weighted_V_sum + gamma_k * V_k
            gamma_k = gamma_k * self.gamma

        # 4) F(x) = (1/m) * sum(gamma^{k-1} * V_k) - (1 - kappa) * V_0
        F_val = weighted_V_sum / self.horizon - (1.0 - self.kappa) * V_0

        parts = [F_val, V_0]
        if self.emit_trajectory:
            parts.extend(x_next_list)
        return torch.cat(parts, dim=-1)


def build_models(cfg, device, emit_trajectory: bool = False):
    """
    Factory function: build all models from config.
    Single source of truth for model construction (used by train.py and evaluate.py).
    """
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

    wrapper = CTBaB_Wrapper(
        policy=policy, lyapunov=lyapunov, dynamics=dynamics,
        gamma=cfg.gamma, kappa=cfg.kappa,
        emit_trajectory=emit_trajectory,
    ).to(device)

    return policy, lyapunov, dynamics, wrapper


def create_bounded_model(wrapper: CTBaB_Wrapper, state_dim: int,
                         device: torch.device) -> BoundedModule:
    """Wrap CTBaB_Wrapper with auto_LiRPA's BoundedModule."""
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
