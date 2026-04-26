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


def rollout(dynamics: nn.Module, x0: torch.Tensor,
            u_flat: torch.Tensor, action_dim: int, horizon: int) -> list:
    """
    Unroll dynamics for m steps using pre-computed flat action sequence.

    This is the key function that avoids recursive NN calls:
    u_flat is already produced by MPCPolicyNet in a single forward pass.

    Args:
        dynamics:   Module with .step(x, u) -> x_next
        x0:         (batch, state_dim)
        u_flat:     (batch, horizon * action_dim)  flat output from MPCPolicyNet
        action_dim: Dimension of each action.
        horizon:    Number of prediction steps.

    Returns:
        trajectory: list of (batch, state_dim) tensors, length horizon + 1
                    [x_0, x_1, ..., x_m]
                    Returned as list (not stacked) to avoid torch.stack which
                    is problematic for auto_LiRPA bound propagation.
    """
    traj = [x0]
    current_x = x0
    for k in range(horizon):
        start = k * action_dim
        end = start + action_dim
        u_k = u_flat[:, start:end]  # (batch, action_dim) — 2D slice
        current_x = dynamics.step(current_x, u_k)
        traj.append(current_x)
    return traj
