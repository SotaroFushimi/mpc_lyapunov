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


class RecedingHorizonULossV2(nn.Module):
    """CT-BaB-style three-mode loss for receding-horizon U-decrease.

    Consumes the ctbab-format output of ``RecedingU_Wrapper`` (set
    ``cfg.wrapper_output_format = "ctbab"``):

      ``y[:, 0]    = -V(x)``         (CT-BaB sign convention)
      ``y[:, 1]    = F = U_{t+1} - (1-κ) U_t``
      ``y[:, 2:]   = ROI containment violations of x_1`` (already ReLU'd:
                     2*x_dim columns, lower-edge then upper-edge)

    Three modes (selected by ``loss_term``), mirroring CT-BaB's
    ``LyapunovLoss`` (`models/loss.py`):

      ``"empirical"``: ``y`` is the wrapper output at PGD adversarial points.
                       ``-y[:, 0]`` is the true ``V(x_adv)``.
      ``"verified"`` : ``y`` is the CROWN upper bound over an input box, and
                       ``y_M = model(x_M)`` is the forward at the box midpoint.
                       ``-y[:, 0]`` is then a *lower bound* on V over the box.
                       Used to decide if the box intersects the certified band.
      ``"rho"``      : ``y`` is the wrapper output at uniform samples in a
                       ``rho_size * ROI`` box. Only the V column is consumed.

    Eps-ball exclusion is applied **only in the verified loss**: per (P′),
    F<0 is not required on ``{V ≤ ε}``, so the verified mask
    ``(V_lower > ε) & (V_lower ≤ ρ)`` conservatively drops boxes that
    might intersect the eps-ball — without needing a second CROWN pass
    for V's upper bound. Empirical and adversarial paths follow CT-BaB's
    ``inside = V ≤ ρ`` convention; a few PGD adversaries falling inside
    ε do no harm (they hit the next_in branch when ROI is satisfied,
    contributing a near-zero ``rho - V`` term).

    The ``next_in`` punishment trick (CT-BaB ``LyapunovLoss._get_*_loss``
    line 121-122): if the ROI containment fails, replace the F penalty with
    ``max(F_pen, ρ - V)`` so the offending point is pushed *out* of the
    sublevel set rather than fixed in place.
    """

    def __init__(self, valid_lower, valid_upper, rho: float = 1.0,
                 rho_size: float = 1.0, rho_ratio: float = 0.8,
                 margin: float = 1e-4, epsilon_inner: float = 0.05,
                 kappa: float = 0.001, x_dim: int = 2):
        super().__init__()
        self.register_buffer(
            "valid_lower",
            torch.as_tensor(list(valid_lower), dtype=torch.float32),
        )
        self.register_buffer(
            "valid_upper",
            torch.as_tensor(list(valid_upper), dtype=torch.float32),
        )
        self.rho = rho
        self.rho_size = rho_size
        self.rho_ratio = rho_ratio
        self.margin = margin
        self.epsilon_inner = epsilon_inner
        self.kappa = kappa
        # Number of violation channels in the ctbab output (= number of
        # adversarial restart axes the PGD attacker uses, one per channel).
        # K=1 layout: F (1) + ROI lower (x_dim) + ROI upper (x_dim).
        self.adv_dim = 1 + 2 * x_dim

    # ----- internal helpers --------------------------------------------------
    def _split(self, y: torch.Tensor):
        """Decompose ctbab-format output: returns (V, F_raw, roi_components).

        ``y`` accepted shapes: (B, adv_dim) or (B, M, adv_dim).
        Returns shapes match the input (with the last dim collapsed):
          V:        (...,)
          F_raw:    (...,)
          roi_vio:  (..., 2*x_dim)  — already non-negative
        """
        V = -y[..., 0]                       # = V(x) for empirical, V_lower for verified
        F_raw = y[..., 1]
        roi_vio = y[..., 2:]
        return V, F_raw, roi_vio

    def _inside_rho(self, V: torch.Tensor) -> torch.Tensor:
        """CT-BaB-compatible sublevel mask used by empirical and adv losses:
        ``V ≤ ρ``. Eps-ball points are kept (contribute negligibly via the
        ``next_in`` branch when ROI is satisfied).
        """
        return V <= self.rho

    def _band_eps_rho(self, V_lower: torch.Tensor) -> torch.Tensor:
        """Verified-mode mask: ``ε < V_lower ≤ ρ``.

        Conservative — drops any box whose V lower bound dips below ε,
        because the box might intersect the eps-ball where (P′) does not
        require F<0. Avoids a second (V upper-bound) CROWN pass.
        """
        return (V_lower > self.epsilon_inner) & (V_lower <= self.rho)

    # ----- mode entry points -------------------------------------------------
    def _get_rho_loss(self, y: torch.Tensor) -> dict:
        V = -y[:, 0]                                          # (B,)
        inside = V <= self.rho
        rho_vio = F.relu(V - self.rho)
        if inside.float().mean() >= self.rho_ratio:
            loss_rho = V.sum() * 0.0                          # gradient-connected zero
        else:
            sorted_v = torch.sort(rho_vio)[0]
            n = max(int(rho_vio.shape[0] * self.rho_ratio), 1)
            loss_rho = sorted_v[:n].mean()
        return {"loss": loss_rho, "inside": inside}

    def _get_empirical_loss(self, y: torch.Tensor) -> dict:
        # Accept (B, adv_dim) or (B, M, adv_dim); promote to 3D.
        if y.dim() == 2:
            y = y.unsqueeze(1)
        V, F_raw, roi_vio = self._split(y)                    # (..., M)
        # CT-BaB convention: empirical loss masks by V ≤ ρ only. Eps-ball
        # points are retained; with ROI satisfied they contribute zero via
        # the next_in branch (rho - V capped against violation_V which is
        # near zero for the saturating tanh-V around the equilibrium).
        inside = self._inside_rho(V)                          # (B, M)

        # Defensive ReLU on roi_vio: wrapper output already clamps to ≥0,
        # but kept here to mirror CT-BaB's _get_empirical_loss line 75.
        violation_next = F.relu(roi_vio).sum(-1)              # (B, M)
        # F-decrease margin scaled by V (CT-BaB pattern)
        scale = V.clamp(min=1e-8, max=1.0)
        violation_V = F.relu(F_raw + self.margin * scale) / scale

        next_in = violation_next <= 0
        violation_V = torch.where(
            next_in,
            violation_V,
            torch.max(violation_V, self.rho - V),
        )

        loss = (inside.float() * (violation_V + violation_next)).sum(-1)  # (B,)
        # Diagnostics
        violation_all = torch.cat([F_raw.unsqueeze(-1), roi_vio], dim=-1)  # (B, M, 1+2*x_dim)
        safe_violation = (violation_all <= 0).all(-1)                       # (B, M)
        safe = (~inside) | safe_violation                                   # (B, M)
        return {
            "loss": loss,
            "inside": inside.any(-1),
            "safe": safe.all(-1),
            "safe_violation": safe_violation.all(-1),
        }

    def _get_verified_loss(self, y: torch.Tensor, y_M: torch.Tensor,
                           normalize: bool = True) -> dict:
        V_lower, F_ub, roi_vio_ub = self._split(y)            # (B,)
        # Verified mode: drop any box whose V_lower might dip into the
        # eps-ball (where (P′) does not require F<0). Defended at the box
        # level so we don't need a second CROWN pass for V's upper bound.
        in_band = self._band_eps_rho(V_lower)                 # (B,)

        violation_next = F.relu(roi_vio_ub).sum(-1)           # (B,)

        if normalize:
            scale = (-y_M[:, 0]).clamp(min=1e-8, max=1.0)
            violation_V = F.relu(F_ub + self.margin * scale) / scale
        else:
            violation_V = F.relu(F_ub + self.margin)

        next_in = violation_next <= 0
        violation_V = torch.where(
            next_in,
            violation_V,
            torch.max(violation_V, self.rho - V_lower),
        )

        loss = in_band.float() * (violation_V + violation_next)
        violation_all = torch.cat(
            [F_ub.unsqueeze(-1), roi_vio_ub], dim=-1
        )                                                      # (B, 1+2*x_dim)
        safe_violation = (violation_all <= 0).all(-1)
        safe = (~in_band) | safe_violation
        if violation_all.numel() > 0:
            max_violation = (in_band.float()
                             * F.relu(violation_all).sum(-1)).max()
        else:
            max_violation = torch.tensor(
                0.0, device=y.device, dtype=y.dtype,
            )
        return {
            "loss": loss,
            "inside": in_band,
            "safe": safe,
            "safe_violation": safe_violation,
            "max_violation": max_violation,
        }

    def forward(self, loss_term: str, y: torch.Tensor = None,
                y_M: torch.Tensor = None, normalize: bool = True) -> dict:
        if loss_term == "empirical":
            return self._get_empirical_loss(y)
        if loss_term == "verified":
            return self._get_verified_loss(y, y_M, normalize=normalize)
        if loss_term == "rho":
            return self._get_rho_loss(y)
        raise ValueError(f"unknown loss_term={loss_term!r}")

    def consistency_loss(self, residuals: torch.Tensor) -> torch.Tensor:
        """MPC chunk-consistency regularizer (Task 6, training-only).

        ``residuals`` shape: ``(B, (m-1)*action_dim)`` — the per-step action
        disagreements between chunk1 (plan at x_t) and chunk2 (plan at
        x_{t+1}) at the times where they overlap. See
        ``RecedingU_Wrapper.compute_chunk_residuals`` for the exact
        definition (r_k = a_k − b_{k-1}, k = 1..m-1).

        Penalty is the mean squared residual across batch and channels —
        smooth, scale-invariant under uniform action rescaling, and zero
        iff the policy is perfectly self-consistent on the receding shift.

        NOT a verification claim. Not bounded by CROWN. Plain training-time
        regularization weighted by ``cfg.chunk_consistency_weight`` in the
        receding+ctbab training path.
        """
        return residuals.pow(2).mean()

    def get_adv_loss(self, y: torch.Tensor) -> torch.Tensor:
        """Loss signal for the CT-BaB-style PGD attacker.

        ``y`` arrives shaped ``(batch_size * adv_dim, output_dim)``: the
        attacker stacks ``adv_dim`` adversarial restarts per row, one per
        violation channel (F, ROI-lower-i, ROI-upper-i for the K=1 layout).
        We diagonal-extract per-channel violations so each restart finds
        the worst case for *its own* output column independently.

        Mask: ``V ≤ ρ`` (CT-BaB-compatible). Eps-ball points are kept in
        the attack so PGD can find adversaries near the band boundary; the
        eps exclusion is applied later in ``_get_verified_loss``.
        """
        lyapunov_x = -y[:, 0]                                # (B*adv_dim,)
        violation = y[:, 1:]                                 # (B*adv_dim, adv_dim)

        batch_size = y.shape[0] // self.adv_dim
        lyapunov_x = lyapunov_x.view(batch_size, self.adv_dim)
        violation = violation.view(batch_size, self.adv_dim, self.adv_dim)
        violation = torch.diagonal(violation, dim1=1, dim2=2)  # (B, adv_dim)

        inside = lyapunov_x <= self.rho
        loss_adv = torch.where(
            inside,
            violation + self.margin,
            self.rho - lyapunov_x,
        ).view(-1)
        return loss_adv
