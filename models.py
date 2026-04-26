"""
MPCPolicyNet: x_t -> [u_0, u_1, ..., u_{m-1}]  (single NN evaluation)
LyapunovNet:  x   -> scalar V(x) >= 0, V(0) = 0

Design notes:
  - MPCPolicyNet outputs the full action chunk in one forward pass.
    This avoids recursive NN calls in the computation graph, which is
    the root cause of bound explosion in auto_LiRPA.
  - LyapunovNet guarantees positive-definiteness via:
      V(x) = ||Q x||_1 + |phi(x) - phi(0)|,  Q = eps*I + R^T R
    The PSD term provides a strict lower bound, and the NN residual
    vanishes at the origin. This mirrors CT-BaB's NeuralNetworkLyapunov
    with V_psd_form='L1' so checkpoints / verification configs are
    interchangeable across the two methods.
"""

from typing import List, Optional, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

from nn import FFNet


class MPCPolicyNet(nn.Module):
    """
    Maps state x_t  ->  action sequence [u_0, ..., u_{m-1}].

    The output is clamped to [u_lo, u_up] using ReLU (auto_LiRPA-friendly,
    avoids torch.clamp which is not natively supported).

    Args:
        state_dim:  Dimension of x.
        action_dim: Dimension of each u_k.
        horizon:    Number of steps m.
        hidden:     Hidden layer width (int or list, see FFNet).
        depth:      Number of layers.
        activation: Hidden activation (CT-BaB controller default 'relu').
        u_lo, u_up: Action bounds (1-D tensors of shape [action_dim]).
                    Defaults to small-torque CT-BaB pendulum (+/- 0.75).
    """

    def __init__(self, state_dim: int, action_dim: int, horizon: int,
                 hidden: Union[int, List[int]] = 8, depth: int = 4,
                 activation: str = "relu",
                 u_lo: Optional[torch.Tensor] = None,
                 u_up: Optional[torch.Tensor] = None):
        super().__init__()
        self.horizon = horizon
        self.action_dim = action_dim
        out_dim = action_dim * horizon
        self.net = FFNet(state_dim, out_dim, depth, hidden, activation=activation)

        # Register bounds as buffers (moved with .to(device))
        if u_lo is None:
            u_lo = torch.tensor([-0.75])
        if u_up is None:
            u_up = torch.tensor([0.75])
        self.register_buffer("u_lo", u_lo)
        self.register_buffer("u_up", u_up)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (batch, state_dim)
        Returns:
            u_flat: (batch, horizon * action_dim)  clamped to [u_lo, u_up]
                    Use get_action(u_flat, k) to extract step k's action.

        NOTE: We keep the output as a flat 2D tensor instead of reshaping to
        3D (batch, horizon, action_dim). This avoids the 3D reshape + slice
        pattern which is fragile in auto_LiRPA's BoundReshape + BoundGetitem.
        """
        raw = self.net(x)  # (batch, horizon * action_dim)

        # Clamp via double-ReLU (auto_LiRPA compatible, same as CT-BaB)
        # Tile bounds to match flat output: (1, horizon * action_dim)
        u_lo_flat = self.u_lo.repeat(self.horizon).unsqueeze(0)
        u_up_flat = self.u_up.repeat(self.horizon).unsqueeze(0)
        clamped = F.relu(raw - u_lo_flat) + u_lo_flat
        clamped = -(F.relu(u_up_flat - clamped) - u_up_flat)
        return clamped

    def get_action(self, u_flat: torch.Tensor, k: int) -> torch.Tensor:
        """Extract action at step k from flat output. (batch, action_dim)"""
        start = k * self.action_dim
        end = start + self.action_dim
        return u_flat[:, start:end]


class LyapunovNet(nn.Module):
    """
    Positive-definite Lyapunov candidate: V(0) = 0,  V(x) > 0  for x != 0.

    Structure:
        V(x) = V_psd(x) + V_nn(x)

    where
        V_psd(x) = || (eps*I + R^T R) x ||_1     (strictly positive definite)
        V_nn(x)  = |phi(x) - phi(0)|              (zero at origin, non-negative)

    The L1-norm of (PSD matrix) * x guarantees:
      - V_psd(0) = 0
      - V_psd(x) >= eps * ||x||_1 > 0  for x != 0
    The NN residual adds expressiveness without breaking these properties.

    Args:
        state_dim: Dimension of x.
        hidden:    Hidden layer width.
        depth:     Number of layers.
        eps:       Minimum eigenvalue for the quadratic part.
        R_rows:    Rows of the learnable R matrix.
    """

    def __init__(self, state_dim: int,
                 hidden: Union[int, List[int]] = (16, 16, 8), depth: int = 4,
                 eps: float = 0.01, R_rows: int = 3,
                 activation: str = "leaky_relu"):
        super().__init__()
        self.state_dim = state_dim
        self.eps = eps

        # Learnable R for PSD matrix Q = eps*I + R^T R
        R_init = (torch.rand(R_rows, state_dim) - 0.5)
        self.R = nn.Parameter(R_init)

        # Neural network residual (CT-BaB default activation: leaky_relu)
        if not isinstance(hidden, int):
            hidden = list(hidden)
        self.phi = FFNet(state_dim, 1, depth, hidden, activation=activation)

        # Cache phi(0) — recomputed in forward to keep the graph traceable
        self.register_buffer("origin", torch.zeros(1, state_dim))

    def _get_Q(self) -> torch.Tensor:
        """Q = eps * I + R^T R  (positive definite)."""
        return self.eps * torch.eye(self.state_dim, device=self.R.device) + self.R.T @ self.R

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (batch, state_dim)
        Returns:
            V: (batch, 1)  non-negative, zero at origin
        """
        # --- PSD term: ||Q x||_1 ---
        Q = self._get_Q()
        Qx = x @ Q  # (batch, state_dim)
        # L1 via ReLU: |a| = relu(a) + relu(-a)  (auto_LiRPA friendly)
        V_psd = (F.relu(Qx) + F.relu(-Qx)).sum(dim=-1, keepdim=True)

        # --- NN residual: |phi(x) - phi(0)| ---
        phi_x = self.phi(x)
        phi_0 = self.phi(self.origin)  # constant (no perturbation)
        diff = phi_x - phi_0
        V_nn = F.relu(diff) + F.relu(-diff)  # |diff|

        return V_psd + V_nn
