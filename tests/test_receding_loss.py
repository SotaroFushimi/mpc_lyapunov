"""Smoke tests for receding-horizon U-decrease loss.

Stdlib-only harness (env GenLyap_CROWN does not have pytest). Run via:
    python mpc_lyapunov/tests/test_receding_loss.py
Exit code 0 = all pass, 1 = at least one failure.
"""
import sys
import traceback
from pathlib import Path

# Path injection: tests run from repo root or anywhere
_HERE = Path(__file__).resolve()
sys.path.insert(0, str(_HERE.parent.parent))           # mpc_lyapunov/
sys.path.insert(0, str(_HERE.parent.parent.parent / "alpha-beta-CROWN" / "auto_LiRPA"))

import torch

from loss import RecedingHorizonULoss, RecedingHorizonULossV2


def test_compute_U_matches_hand_formula():
    """U(z) = V_0 + sigma1 V_1 + sigma2 V_2 + sigma3 V_3 by definition."""
    loss = RecedingHorizonULoss(
        sigma_weights=[0.3, 1.5, 1.2], kappa=0.001,
        rho=1.0, epsilon_inner=0.05,
    )
    # V_chunk1 shape: (batch=2, m+1=4, 1)
    V_chunk1 = torch.tensor(
        [[[1.0], [0.5], [0.3], [0.2]],
         [[0.8], [0.6], [0.4], [0.3]]],
    )
    U = loss._compute_U(V_chunk1)
    expected = torch.tensor([
        [1.0 + 0.3*0.5 + 1.5*0.3 + 1.2*0.2],
        [0.8 + 0.3*0.6 + 1.5*0.4 + 1.2*0.3],
    ])
    assert torch.allclose(U, expected, atol=1e-6)


def test_F_val_zero_when_U_t1_equals_decay_U_t():
    """If U_{t+1} = (1-kappa) U_t exactly, F should be 0."""
    loss = RecedingHorizonULoss(
        sigma_weights=[0.3, 1.5, 1.2], kappa=0.001,
        rho=1.0, epsilon_inner=0.05,
    )
    V_chunk1 = torch.full((1, 4, 1), 1.0)              # U_t = 1 + 0.3 + 1.5 + 1.2 = 4.0
    U_t = 1.0 + 0.3 + 1.5 + 1.2
    target_U_t1 = (1 - 0.001) * U_t
    # Build a V_chunk2 whose head V_1 + sigma_k V_k' = target_U_t1.
    # Easiest: head V_1 = 1.0 (given), set V'_k all equal to v so:
    #   1.0 + (0.3+1.5+1.2)*v = target_U_t1 => v = (target_U_t1 - 1.0) / 3.0
    v = (target_U_t1 - 1.0) / 3.0
    V_chunk2 = torch.tensor(
        [[[1.0], [v], [v], [v]]],                       # head is V_1
    )
    F = loss._compute_F(V_chunk1, V_chunk2)
    assert torch.allclose(F, torch.zeros_like(F), atol=1e-5)


def test_empirical_loss_masks_inner_eps_ball():
    """Points with V_0 <= epsilon_inner must NOT contribute to the loss."""
    loss = RecedingHorizonULoss(
        sigma_weights=[0.3, 1.5, 1.2], kappa=0.001,
        rho=1.0, epsilon_inner=0.05,
    )
    # 3 points: one inside eps-ball (V_0=0.01), one in (eps,rho], one outside (V_0=2.0)
    V_chunk1 = torch.tensor([
        [[0.01], [0.005], [0.005], [0.005]],          # V_0 < eps  -> excluded
        [[0.5],  [0.6],   [0.7],   [0.8]],            # in band     -> contributes (positive F)
        [[2.0],  [1.0],   [0.5],   [0.3]],            # V_0 > rho   -> excluded
    ])
    # Construct V_chunk2 so the middle row has F > 0 (loss should pick it up)
    V_chunk2 = torch.tensor([
        [[0.005], [0.005], [0.005], [0.005]],
        [[0.6],   [10.0],  [10.0],  [10.0]],          # giant U_{t+1} -> F >> 0
        [[1.0],   [0.5],   [0.3],   [0.2]],
    ])
    out = loss.empirical_loss(V_chunk1, V_chunk2)
    # mask should be [F, T, F]
    assert out["mask"].tolist() == [False, True, False]
    # loss must equal mean of contributions, where only the middle row contributes
    assert out["loss"].item() > 0.0


# -------------------------------------------------------------------- #
# RecedingHorizonULossV2 (CT-BaB three-mode interface, ctbab format y)  #
# -------------------------------------------------------------------- #
def _v2(eps=0.05, rho=1.0):
    return RecedingHorizonULossV2(
        valid_lower=[-12.0, -12.0], valid_upper=[12.0, 12.0],
        rho=rho, rho_size=1.0, rho_ratio=0.8,
        margin=1e-4, epsilon_inner=eps, kappa=0.001,
    )


def _make_y(V, F, roi_lower=None, roi_upper=None, x_dim=2):
    """Construct a ctbab-format y tensor from scalars/lists.

    All inputs broadcast to shape (B,). Returns (B, 1 + 1 + 2*x_dim).
    """
    V = torch.as_tensor(V, dtype=torch.float32).reshape(-1, 1)
    F_ = torch.as_tensor(F, dtype=torch.float32).reshape(-1, 1)
    B = V.shape[0]
    if roi_lower is None:
        roi_lower = torch.zeros(B, x_dim)
    else:
        roi_lower = torch.as_tensor(roi_lower, dtype=torch.float32).reshape(B, x_dim)
    if roi_upper is None:
        roi_upper = torch.zeros(B, x_dim)
    else:
        roi_upper = torch.as_tensor(roi_upper, dtype=torch.float32).reshape(B, x_dim)
    return torch.cat([-V, F_, roi_lower, roi_upper], dim=-1)


def test_v2_rho_loss_zero_when_ratio_met():
    """If >= rho_ratio of samples have V <= rho, rho_loss must be 0."""
    loss = _v2()
    # 10 samples, 9 of which have V <= 1; ratio = 0.9 >= rho_ratio=0.8
    V = torch.tensor([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 5.0])
    y = _make_y(V, torch.zeros_like(V))
    out = loss("rho", y=y)
    assert out["loss"].item() == 0.0


def test_v2_rho_loss_penalizes_when_below_ratio():
    """If most samples have V > rho, the smallest violations contribute."""
    loss = _v2()
    V = torch.tensor([2.0, 3.0, 4.0, 5.0, 0.5])             # 4/5 above rho
    y = _make_y(V, torch.zeros_like(V))
    out = loss("rho", y=y)
    assert out["loss"].item() > 0.0


def test_v2_empirical_inside_rho_mask_excludes_outside_only():
    """CT-BaB convention: empirical mask is V ≤ ρ. Eps-ball points are
    KEPT (they contribute via the F decrease term, but in real training
    the V network typically saturates them to zero gradient). Only V > ρ
    rows are dropped from the loss.
    """
    loss = _v2(eps=0.05, rho=1.0)
    # eps-ball / band / outside-rho rows; all with positive F (loss-relevant)
    V = torch.tensor([0.01, 0.5, 2.0])
    F_pos = torch.tensor([0.2, 0.2, 0.2])
    y = _make_y(V, F_pos)                                    # (3, 6)
    out = loss("empirical", y=y)
    contributions = out["loss"]
    assert contributions[0].item() > 0.0                     # eps-ball: kept (CT-BaB)
    assert contributions[1].item() > 0.0                     # in-band:  contributes
    assert contributions[2].item() == 0.0                    # V > ρ:    dropped


def test_v2_empirical_next_in_punishment():
    """If ROI is violated for an in-band point, the loss must use
    max(F_penalty, rho - V) — i.e. it pushes V > rho instead of fixing F."""
    loss = _v2(eps=0.05, rho=1.0)
    V = torch.tensor([0.5])                                   # in band
    F_small = torch.tensor([0.001])                           # tiny F violation
    # Large ROI violation:
    roi_lower = torch.tensor([[2.0, 0.0]])                    # x_1 below state_lower by 2
    y = _make_y(V, F_small, roi_lower=roi_lower)              # (1, 6)
    out = loss("empirical", y=y)
    # contributed loss ≥ rho - V + violation_next = 0.5 + 2.0 = 2.5
    # (note: violation_next adds on top, the where() bumps violation_V to ρ-V)
    assert out["loss"][0].item() >= (1.0 - 0.5) + 2.0 - 1e-3


def test_v2_verified_extracts_F_and_roi_correctly():
    """In verified mode, loss reads F from y[:,1] and ROI vio from y[:,2:].
    A clean box (F<0, ROI satisfied) must contribute 0; a bad one >0."""
    loss = _v2(eps=0.05, rho=1.0)
    # Two boxes: row 0 clean, row 1 has F violation in band.
    V = torch.tensor([0.5, 0.5])
    F_ = torch.tensor([-0.1, 0.3])                            # row1 bad
    y_ub = _make_y(V, F_)
    y_M = _make_y(V, F_)                                      # midpoint same shape
    out = loss("verified", y=y_ub, y_M=y_M)
    assert out["loss"][0].item() == 0.0
    assert out["loss"][1].item() > 0.0


def test_v2_verified_drops_eps_ball_via_in_band_mask():
    """Verified loss treats V_lower <= eps as out-of-band (safe drop)."""
    loss = _v2(eps=0.05, rho=1.0)
    V = torch.tensor([0.01])                                  # entirely inside eps-ball
    F_ = torch.tensor([0.5])                                  # would-be violation
    y_ub = _make_y(V, F_)
    y_M = y_ub.clone()
    out = loss("verified", y=y_ub, y_M=y_M)
    assert out["loss"][0].item() == 0.0


def test_v2_consistency_loss_zero_for_zero_residuals():
    """consistency_loss(0) must be exactly 0 with no NaN/inf."""
    loss = _v2()
    res = torch.zeros(8, 2)                                   # B=8, (m-1)*nu=2
    out = loss.consistency_loss(res)
    assert out.item() == 0.0
    assert torch.isfinite(out)


def test_v2_consistency_loss_equals_mse():
    """consistency_loss must be the mean of squared residuals."""
    loss = _v2()
    res = torch.tensor([[0.5, -1.0], [0.3, 0.0]])             # (2, 2)
    out = loss.consistency_loss(res)
    expected = (0.5**2 + (-1.0)**2 + 0.3**2 + 0.0**2) / 4
    assert abs(out.item() - expected) < 1e-6


def test_v2_consistency_loss_grad_flows():
    """consistency_loss must produce gradients with respect to residuals."""
    loss = _v2()
    res = torch.tensor([[0.4, -0.2]], requires_grad=True)
    out = loss.consistency_loss(res)
    out.backward()
    assert res.grad is not None
    # d/d res_ij of mean(res^2) = 2 res_ij / N, N=2
    assert torch.allclose(res.grad, res.detach() * 2 / 2, atol=1e-6)


def _run():
    tests = [
        test_compute_U_matches_hand_formula,
        test_F_val_zero_when_U_t1_equals_decay_U_t,
        test_empirical_loss_masks_inner_eps_ball,
        # V2 (CT-BaB three-mode interface)
        test_v2_rho_loss_zero_when_ratio_met,
        test_v2_rho_loss_penalizes_when_below_ratio,
        test_v2_empirical_inside_rho_mask_excludes_outside_only,
        test_v2_empirical_next_in_punishment,
        test_v2_verified_extracts_F_and_roi_correctly,
        test_v2_verified_drops_eps_ball_via_in_band_mask,
        # V2 chunk-consistency (Task 6)
        test_v2_consistency_loss_zero_for_zero_residuals,
        test_v2_consistency_loss_equals_mse,
        test_v2_consistency_loss_grad_flows,
    ]
    n_pass = 0
    n_fail = 0
    for t in tests:
        try:
            t()
            print(f"PASS  {t.__name__}")
            n_pass += 1
        except Exception:
            print(f"FAIL  {t.__name__}")
            traceback.print_exc()
            n_fail += 1
    print(f"\n{n_pass} passed, {n_fail} failed")
    sys.exit(0 if n_fail == 0 else 1)


if __name__ == "__main__":
    _run()
