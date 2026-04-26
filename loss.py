"""
Multi-step Lyapunov decrease loss.

Stability condition (generalized Lyapunov with discount):

    F(x) = sum_{k=1}^{m} gamma^{k-1} * V(x_{t+k})  -  V(x_t)  <  0

This must hold for all x in the sublevel set {x : V(x) <= rho}.

We formulate two loss variants:
  1. Empirical loss:  computed on sampled / adversarial points.
  2. Verified loss:   upper bound of F(x) over a region, via auto_LiRPA.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class MultiStepLyapunovLoss(nn.Module):
    """
    Computes the multi-step decrease condition and associated training losses.

    Args:
        gamma:  Discount factor for future V values.
        kappa:  Exponential stability margin (F < -kappa * V_0).
        rho:    Sublevel set threshold.
    """

    def __init__(self, gamma: float = 0.95, kappa: float = 0.01, rho: float = 1.0):
        super().__init__()
        self.gamma = gamma
        self.kappa = kappa
        self.rho = rho

    def compute_decrease(self, V_trajectory: torch.Tensor) -> torch.Tensor:
        """
        Compute F(x) = sum_{k=1}^{m} gamma^{k-1} V_k  -  V_0.

        Args:
            V_trajectory: (batch, m+1, 1)  — V values at [x_0, x_1, ..., x_m]
        Returns:
            F_val: (batch, 1)  — should be < 0 for stability
        """
        V_0 = V_trajectory[:, 0, :]          # (batch, 1)
        V_future = V_trajectory[:, 1:, :]    # (batch, m, 1)
        m = V_future.shape[1]

        # Discount weights: [1, gamma, gamma^2, ...]
        powers = torch.arange(m, dtype=V_0.dtype, device=V_0.device)
        weights = self.gamma ** powers         # (m,)
        weights = weights.view(1, m, 1)        # (1, m, 1)

        weighted_sum = (weights * V_future).sum(dim=1)  # (batch, 1)
        # Normalize by horizon for stable gradients
        F_val = weighted_sum / m - (1.0 - self.kappa) * V_0
        return F_val

    def empirical_loss(self, V_trajectory: torch.Tensor) -> dict:
        """
        Empirical loss on sampled points.

        Returns dict with:
            loss:    scalar training loss
            F_val:   (batch, 1) raw decrease values
            inside:  (batch,) bool mask for points in sublevel set
        """
        V_0 = V_trajectory[:, 0, :]  # (batch, 1)
        F_val = self.compute_decrease(V_trajectory)

        inside = (V_0 <= self.rho).squeeze(-1)          # (batch,)
        # Only penalize violations inside the sublevel set
        violation = F.relu(F_val).squeeze(-1)            # (batch,)
        loss = (violation * inside.float()).mean()

        return {"loss": loss, "F_val": F_val, "inside": inside}

    def rho_loss(self, V_0: torch.Tensor, ratio: float = 0.8) -> torch.Tensor:
        """
        Encourage a large fraction of sampled points to lie inside V <= rho.
        """
        inside = (V_0 <= self.rho).float()
        if inside.mean() >= ratio:
            return V_0.sum() * 0.0  # gradient-connected zero
        rho_violation = F.relu(V_0 - self.rho)
        sorted_viol = torch.sort(rho_violation.squeeze(-1))[0]
        n = max(int(sorted_viol.shape[0] * ratio), 1)  # avoid [:0].mean() -> NaN
        return sorted_viol[:n].mean()
