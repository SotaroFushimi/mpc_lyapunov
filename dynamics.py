"""
System dynamics and trajectory rollout.

All operations are pure PyTorch tensor math (no in-place ops) so that
auto_LiRPA can trace the computation graph for bound propagation.

The rollout function takes the *pre-computed* action sequence from MPCPolicyNet
and unrolls the dynamics. This is the core of the MPC-style approach:
the policy NN is NOT called inside the loop.
"""

import torch
import torch.nn as nn


class InvertedPendulumDynamics(nn.Module):
    """
    Discrete-time inverted pendulum (Euler integration).

    State: x = [theta, theta_dot]   (upright equilibrium at origin)
    Input: u = [torque]

    Continuous:
        theta_ddot = (-beta / (m*l^2)) * theta_dot
                   + (g / l) * sin(theta)
                   + u / (m*l^2)

    Discrete (Explicit Euler, step dt):
        theta_dot_next  = theta_dot + dt * theta_ddot
        theta_next      = theta + dt * theta_dot

    NOTE: torch.sin is supported by auto_LiRPA's bound propagation.
    """

    def __init__(self, m: float = 0.15, l: float = 0.5, beta: float = 0.1,
                 g: float = 9.81, dt: float = 0.05):
        super().__init__()
        self.register_buffer("m_val", torch.tensor(m))
        self.register_buffer("l_val", torch.tensor(l))
        self.register_buffer("beta_val", torch.tensor(beta))
        self.register_buffer("g_val", torch.tensor(g))
        self.register_buffer("dt_val", torch.tensor(dt))

    def step(self, x: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
        """
        Single Euler step.

        Args:
            x: (batch, 2)  [theta, theta_dot]
            u: (batch, 1)  [torque]
        Returns:
            x_next: (batch, 2)
        """
        theta = x[:, 0:1]      # (batch, 1) — slicing, not indexing
        theta_dot = x[:, 1:2]   # (batch, 1)

        ml2 = self.m_val * self.l_val * self.l_val
        theta_ddot = (
            (-self.beta_val / ml2) * theta_dot
            + (self.g_val / self.l_val) * torch.sin(theta)
            + u / ml2
        )

        theta_dot_next = theta_dot + self.dt_val * theta_ddot
        theta_next = theta + self.dt_val * theta_dot

        # Concatenate (no in-place) to form x_next
        x_next = torch.cat([theta_next, theta_dot_next], dim=-1)
        return x_next

    def h_at(self, x_anchor: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
        """Continuous-time vector field h(x_anchor, u) ∈ R^2.

        sin/cos are called exactly once per anchor — same wrap cost whether
        we step 1 or m times under the same anchor.
        """
        theta_a = x_anchor[:, 0:1]
        theta_dot_a = x_anchor[:, 1:2]
        ml2 = self.m_val * self.l_val * self.l_val
        h0 = theta_dot_a
        h1 = (
            (-self.beta_val / ml2) * theta_dot_a
            + (self.g_val / self.l_val) * torch.sin(theta_a)
            + u / ml2
        )
        return torch.cat([h0, h1], dim=-1)

    def jacobian_at(self, x_anchor: torch.Tensor) -> torch.Tensor:
        """Continuous Jacobian ∂h/∂x at x_anchor — shape (B, 2, 2).

        J = [[0,           1     ],
             [(g/l)cosθ_a, -β/ml²]]
        """
        theta_a = x_anchor[:, 0:1]
        ml2 = self.m_val * self.l_val * self.l_val
        cos_theta_a = torch.cos(theta_a)
        zeros = torch.zeros_like(cos_theta_a)
        ones = torch.ones_like(cos_theta_a)
        row0 = torch.cat([zeros, ones], dim=-1).unsqueeze(1)
        row1 = torch.cat([
            (self.g_val / self.l_val) * cos_theta_a,
            (-self.beta_val / ml2) * ones,
        ], dim=-1).unsqueeze(1)
        return torch.cat([row0, row1], dim=1)

    def step_taylor(self, x: torch.Tensor, u: torch.Tensor,
                    x_anchor: torch.Tensor,
                    include_quadratic_residual: bool = True) -> torch.Tensor:
        """One Euler step under Taylor first-order linearization at anchor.

            f̂(x, u; x_a) = x + dt · [h(x_a, u) + J_h(x_a) (x - x_a)]
                         + (optional) 0.5 dt (g/l) (θ - θ_a)² · e₂

        sin/cos are only called inside h_at / jacobian_at on x_anchor (NOT
        on x), so taylor_anchor='x_t' over m steps incurs O(1) BoundSin/
        BoundCos calls.

        The optional quadratic residual over-approximates |R_sin| ≤
        0.5(θ-θ_a)² by adding it to the θ̇_next channel: under input
        perturbation auto_LiRPA's BoundMul produces an upper bound on
        (θ-θ_a)² which conservatively bounds the residual from above.
        Required for soundness when comparing F_upper against 0.
        """
        # Compute J(x_a) @ (x - x_a) WITHOUT torch.bmm or 3D reshape so
        # auto_LiRPA can trace the graph. For the inverted pendulum:
        #   J = [[0,            1     ],
        #        [(g/l) cosθ_a, -β/ml²]]
        # so J @ dx = [ dx[1],
        #               (g/l) cosθ_a · dx[0] + (-β/ml²) · dx[1] ].
        h_a = self.h_at(x_anchor, u)
        theta_a = x_anchor[:, 0:1]
        dtheta = x[:, 0:1] - x_anchor[:, 0:1]
        dthetadot = x[:, 1:2] - x_anchor[:, 1:2]
        ml2 = self.m_val * self.l_val * self.l_val
        cos_theta_a = torch.cos(theta_a)
        Jdx_0 = dthetadot
        Jdx_1 = (self.g_val / self.l_val) * cos_theta_a * dtheta \
                + (-self.beta_val / ml2) * dthetadot
        Jdx = torch.cat([Jdx_0, Jdx_1], dim=-1)
        x_next = x + self.dt_val * (h_a + Jdx)

        if include_quadratic_residual:
            theta_diff = x[:, 0:1] - x_anchor[:, 0:1]
            quad = theta_diff * theta_diff
            residual_thetadot = (
                0.5 * self.dt_val * (self.g_val / self.l_val) * quad
            )
            zero_theta = torch.zeros_like(residual_thetadot)
            residual = torch.cat([zero_theta, residual_thetadot], dim=-1)
            x_next = x_next + residual

        return x_next


def rollout(dynamics: nn.Module, x0: torch.Tensor,
            u_flat: torch.Tensor, action_dim: int, horizon: int,
            use_taylor: bool = False,
            taylor_anchor: str = "x_t",
            include_quadratic_residual: bool = True) -> list:
    """
    Unroll dynamics for m steps using pre-computed flat action sequence.

    This is the key function that avoids recursive NN calls:
    u_flat is already produced by MPCPolicyNet in a single forward pass.

    Args:
        dynamics:   Module with .step(x, u) -> x_next and (when use_taylor=True)
                    .step_taylor(x, u, x_anchor, include_quadratic_residual).
        x0:         (batch, state_dim)
        u_flat:     (batch, horizon * action_dim)  flat output from MPCPolicyNet
        action_dim: Dimension of each action.
        horizon:    Number of prediction steps.
        use_taylor: If False, fall back to analytic step (legacy behaviour).
        taylor_anchor:
            "x_t"      — anchor fixed at x_0 for all m steps (1 sin/cos
                         pair regardless of m).
            "per_step" — anchor = current_x (m sin/cos pairs).
        include_quadratic_residual:
            Forwarded to dynamics.step_taylor; ignored when use_taylor=False.

    Returns:
        trajectory: list of (batch, state_dim) tensors, length horizon + 1
                    [x_0, x_1, ..., x_m]
                    Returned as list (not stacked) to avoid torch.stack which
                    is problematic for auto_LiRPA bound propagation.
    """
    if use_taylor and taylor_anchor not in ("x_t", "per_step"):
        raise ValueError(
            f"taylor_anchor={taylor_anchor!r} not in {{'x_t','per_step'}}"
        )

    traj = [x0]
    current_x = x0
    for k in range(horizon):
        start = k * action_dim
        end = start + action_dim
        u_k = u_flat[:, start:end]  # (batch, action_dim) — 2D slice
        # When x == x_anchor (k=0 under 'x_t' anchor, or all k under
        # 'per_step' anchor), Taylor reduces to the analytic step
        # exactly. We dispatch to step() in that case to avoid
        # auto_LiRPA tracing (current_x - current_x) as a degenerate
        # BoundSub between two identical input nodes, which collapses
        # the CROWN backward bound to size 1 and triggers
        # "RuntimeError: shape '[B, 1]' is invalid for input of size 1".
        if not use_taylor:
            current_x = dynamics.step(current_x, u_k)
        elif taylor_anchor == "per_step":
            # Anchor = current_x at every step ⇒ identically analytic.
            current_x = dynamics.step(current_x, u_k)
        elif k == 0:
            # 'x_t' anchor, first step: current_x is x_0, anchor is x_0.
            current_x = dynamics.step(current_x, u_k)
        else:
            # 'x_t' anchor, k >= 1: current_x has drifted from x_0,
            # Taylor approximation is non-trivial.
            current_x = dynamics.step_taylor(
                current_x, u_k, x0,
                include_quadratic_residual=include_quadratic_residual,
            )
        traj.append(current_x)
    return traj
