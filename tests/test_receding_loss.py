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

from loss import RecedingHorizonULoss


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


def _run():
    tests = [
        test_compute_U_matches_hand_formula,
        test_F_val_zero_when_U_t1_equals_decay_U_t,
        test_empirical_loss_masks_inner_eps_ball,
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
