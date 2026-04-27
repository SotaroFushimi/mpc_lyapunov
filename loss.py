"""
Multi-step Lyapunov decrease loss.

Two aggregation modes (selected by `sigma_weights`):

  Geometric γ (sigma_weights=None, default):
      F(x) = (1/m) Σ_{k=1..m} γ^{k-1} V(x_k) − (1 − κ) V(x_0)

  σ-weighted (Long et al. 2025 / CT-BaB mstep):
      F(x) = (1/m) Σ_{k=1..m} σ_k V(x_k) − (1 − α) V(x_0)
      with explicit σ_k weights (e.g. [0.3, 1.5, 1.2]) and α replacing κ.

Stability requires F(x) < 0 for all x in the sublevel set {x : V(x) ≤ ρ}.

We formulate two loss variants:
  1. Empirical loss:  computed on sampled / adversarial points.
  2. Verified loss:   upper bound of F(x) over a region, via auto_LiRPA.
"""

from typing import List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


class MultiStepLyapunovLoss(nn.Module):
    """
    Computes the multi-step decrease condition and associated training losses.

    Args:
        gamma:          Discount factor for future V values (used when σ-weights are None).
        kappa:          Exponential stability margin (used when σ-weights are None).
        rho:            Sublevel set threshold.
        sigma_weights:  Optional explicit per-step weights σ_k (length must equal
                        horizon). When provided, σ-mode replaces geometric γ.
        alpha:          Stability margin used in σ-mode in place of kappa.
    """

    def __init__(self, gamma: float = 0.95, kappa: float = 0.01, rho: float = 1.0,
                 sigma_weights: Optional[List[float]] = None,
                 alpha: float = 0.02):
        super().__init__()
        self.gamma = gamma
        self.kappa = kappa
        self.rho = rho
        self.alpha = alpha
        if sigma_weights is None:
            self.sigma_weights = None
        else:
            self.register_buffer(
                "sigma_weights",
                torch.tensor(list(sigma_weights), dtype=torch.float32),
            )

    def compute_decrease(self, V_trajectory: torch.Tensor) -> torch.Tensor:
        """
        Compute F(x) = (1/m) Σ w_k V_k − (1 − margin) V_0.

        Args:
            V_trajectory: (batch, m+1, 1)  — V values at [x_0, x_1, ..., x_m]
        Returns:
            F_val: (batch, 1)  — should be < 0 for stability
        """
        V_0 = V_trajectory[:, 0, :]          # (batch, 1)
        V_future = V_trajectory[:, 1:, :]    # (batch, m, 1)
        m = V_future.shape[1]

        if self.sigma_weights is None:
            # Geometric γ-discount weights: [1, γ, γ^2, ...]
            powers = torch.arange(m, dtype=V_0.dtype, device=V_0.device)
            weights = (self.gamma ** powers).view(1, m, 1)
            margin = self.kappa
        else:
            # Explicit σ_k weights (e.g. CT-BaB mstep [0.3, 1.5, 1.2])
            assert self.sigma_weights.numel() == m, (
                f"sigma_weights length ({self.sigma_weights.numel()}) "
                f"must equal horizon ({m})"
            )
            weights = self.sigma_weights.to(V_0.device).view(1, m, 1)
            margin = self.alpha

        weighted_sum = (weights * V_future).sum(dim=1)  # (batch, 1)
        F_val = weighted_sum / m - (1.0 - margin) * V_0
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


class RecedingHorizonULoss(nn.Module):
    """Receding-horizon cost-to-go decrease loss (Method 2', per
    PLAN_RECEDING_U.md).

    For each state x_t, two chunks are evaluated:
      U_t   = V_0 + sum_k sigma_k V_k       where V_k = V(chunk1[k]), k=1..m
      U_t+1 = V_1 + sum_k sigma_k V'_k      where V'_k = V(chunk2[k]), k=1..m
                                            (V_1 = V(x_{t+1}) is the head of
                                             chunk2, same value as
                                             V_chunk1[:, 1, :].)
      F     = U_t+1 - (1 - kappa) U_t

    Certificate target (P'): F(x) < 0 for all x with V(x) in (eps, rho].
    Implies ultimate boundedness to a neighborhood of {V <= eps}.

    Args:
        sigma_weights:  sigma_1, ..., sigma_m (length must equal horizon).
        kappa:          decrease margin on U.
        rho:            sublevel threshold (outer boundary of certified set).
        epsilon_inner:  inner exclusion ball; F is not required to be < 0
                        on {V <= eps}.
    """

    def __init__(self, sigma_weights, kappa: float = 0.001,
                 rho: float = 1.0, epsilon_inner: float = 0.05):
        super().__init__()
        self.kappa = kappa
        self.rho = rho
        self.epsilon_inner = epsilon_inner
        self.register_buffer(
            "sigma_weights",
            torch.tensor(list(sigma_weights), dtype=torch.float32),
        )

    def _compute_U(self, V_chunk: torch.Tensor) -> torch.Tensor:
        """U = V_head + sum_k sigma_k V_k for k=1..m.

        Args:
            V_chunk: (batch, m+1, 1) -- [V_head, V_1, V_2, ..., V_m]
        Returns:
            U: (batch, 1)
        """
        V_head = V_chunk[:, 0, :]                          # (batch, 1)
        V_future = V_chunk[:, 1:, :]                       # (batch, m, 1)
        m = V_future.shape[1]
        assert self.sigma_weights.numel() == m, (
            f"sigma_weights length ({self.sigma_weights.numel()}) "
            f"must equal horizon ({m})"
        )
        weights = self.sigma_weights.to(V_head.device).view(1, m, 1)
        return V_head + (weights * V_future).sum(dim=1)    # (batch, 1)

    def _compute_F(self, V_chunk1: torch.Tensor,
                   V_chunk2: torch.Tensor) -> torch.Tensor:
        """F = U(chunk2) - (1 - kappa) U(chunk1)."""
        U_t = self._compute_U(V_chunk1)
        U_tp1 = self._compute_U(V_chunk2)
        return U_tp1 - (1.0 - self.kappa) * U_t            # (batch, 1)

    def empirical_loss(self, V_chunk1: torch.Tensor,
                       V_chunk2: torch.Tensor) -> dict:
        """Empirical receding-U loss with eps-ball exclusion.

        Args:
            V_chunk1: (batch, m+1, 1)  [V(x_t), V(x_t+1), V(x_t+2), V(x_t+3)]
                                       from chunk1 at x_t.
            V_chunk2: (batch, m+1, 1)  [V(x_t+1), V(x'_t+2), V(x'_t+3),
                                        V(x'_t+4)] from chunk2 at x_t+1.
        Returns dict with:
            loss:   scalar penalty
            F_val:  (batch, 1) raw decrease
            mask:   (batch,) bool  = (V_0 > eps) & (V_0 <= rho)
            inside: (batch,) bool  = V_0 <= rho             (for logging)
        """
        V_0 = V_chunk1[:, 0, :]                            # (batch, 1)
        F_val = self._compute_F(V_chunk1, V_chunk2)        # (batch, 1)

        inside = (V_0 <= self.rho).squeeze(-1)             # (batch,)
        outer = (V_0 > self.epsilon_inner).squeeze(-1)     # (batch,)
        mask = inside & outer                              # (batch,)

        violation = F.relu(F_val).squeeze(-1)              # (batch,)
        loss = (violation * mask.float()).mean()
        return {"loss": loss, "F_val": F_val, "mask": mask, "inside": inside}

    def rho_loss(self, V_0: torch.Tensor, ratio: float = 0.8) -> torch.Tensor:
        """Same as MultiStepLyapunovLoss.rho_loss -- encourage V<=rho coverage."""
        inside = (V_0 <= self.rho).float()
        if inside.mean() >= ratio:
            return V_0.sum() * 0.0
        rho_violation = F.relu(V_0 - self.rho)
        sorted_viol = torch.sort(rho_violation.squeeze(-1))[0]
        n = max(int(sorted_viol.shape[0] * ratio), 1)
        return sorted_viol[:n].mean()
