"""Smoke tests for RecedingU_Wrapper forward pass and auto_LiRPA tracing.

Run via:
    python mpc_lyapunov/tests/test_receding_wrapper.py
"""
import sys
import traceback
from pathlib import Path

_HERE = Path(__file__).resolve()
sys.path.insert(0, str(_HERE.parent.parent))
sys.path.insert(0, str(_HERE.parent.parent.parent / "alpha-beta-CROWN" / "auto_LiRPA"))

import torch

from config import Config
from verifier import build_models, create_bounded_model, get_verified_bounds


def _cfg_receding(device="cpu"):
    cfg = Config()
    cfg.horizon = 3
    cfg.device = device
    cfg.mode = "receding"
    cfg.sigma_weights = [0.3, 1.5, 1.2]
    cfg.kappa = 0.001
    cfg.epsilon_inner = 0.05
    return cfg


def test_forward_returns_F_and_V0():
    cfg = _cfg_receding("cpu")
    policy, lyap, dyn, wrap = build_models(cfg, torch.device("cpu"))
    x = torch.randn(5, 2)
    out = wrap(x)
    assert out.shape == (5, 2)               # (F_val, V_0)


def test_forward_F_matches_hand_computation():
    """The wrapper F must equal what the loss computes from V trajectories."""
    from loss import RecedingHorizonULoss

    cfg = _cfg_receding("cpu")
    policy, lyap, dyn, wrap = build_models(cfg, torch.device("cpu"))
    x = torch.randn(4, 2)

    # Reference: unroll by hand and apply loss._compute_F
    u1 = policy(x)                                     # (B, m*nu)
    nu = cfg.action_dim
    x_curr = x
    chunk1_states = [x]
    for k in range(cfg.horizon):
        u_k = u1[:, k*nu:(k+1)*nu]
        x_curr = dyn.step(x_curr, u_k)
        chunk1_states.append(x_curr)
    x_tp1 = chunk1_states[1]
    u2 = policy(x_tp1)
    chunk2_states = [x_tp1]
    x_curr = x_tp1
    for k in range(cfg.horizon):
        u_k = u2[:, k*nu:(k+1)*nu]
        x_curr = dyn.step(x_curr, u_k)
        chunk2_states.append(x_curr)
    V_chunk1 = torch.stack([lyap(z) for z in chunk1_states], dim=1)
    V_chunk2 = torch.stack([lyap(z) for z in chunk2_states], dim=1)

    loss_fn = RecedingHorizonULoss(
        sigma_weights=[0.3, 1.5, 1.2], kappa=0.001,
        rho=1.0, epsilon_inner=0.05,
    )
    F_ref = loss_fn._compute_F(V_chunk1, V_chunk2)     # (B, 1)
    V0_ref = lyap(x)                                    # (B, 1)

    out = wrap(x)
    assert torch.allclose(out[:, 0:1], F_ref, atol=1e-5), \
        f"F mismatch: wrapper={out[:, 0:1]} vs ref={F_ref}"
    assert torch.allclose(out[:, 1:2], V0_ref, atol=1e-5), \
        f"V0 mismatch: wrapper={out[:, 1:2]} vs ref={V0_ref}"


def test_auto_lirpa_traces_wrapper():
    """auto_LiRPA must successfully build a BoundedModule for the receding wrapper."""
    cfg = _cfg_receding("cpu")
    policy, lyap, dyn, wrap = build_models(cfg, torch.device("cpu"))
    bm = create_bounded_model(wrap, cfg.state_dim, torch.device("cpu"))
    x_L = torch.tensor([[-0.1, -0.1]])
    x_U = torch.tensor([[0.1, 0.1]])
    ub = get_verified_bounds(bm, x_L, x_U, method="CROWN")
    assert ub.shape == (1, 2)
    assert torch.isfinite(ub).all()


def test_train_5_epochs_receding_mode_no_nan():
    """Smoke: 5 epochs of receding-mode training must finish without NaN.

    Forced to CPU. Auto_LiRPA's BoundSin.xl_lower_tb is loaded on CPU and the
    receding graph's 4-step longest path produces tighter sin input bounds
    that hit the trig tangent-branch table-lookup; on CUDA this triggers a
    pre-existing device-mismatch bug. The 8500-epoch real run will tackle
    that bug at the driver level (see PLAN_RECEDING_U.md note in Task 4).
    """
    import tempfile
    from train import train

    cfg = _cfg_receding("cpu")
    cfg.epochs = 5
    cfg.batch_size = 32
    cfg.log_interval = 1
    cfg.save_interval = 100   # don't checkpoint in smoke
    cfg.pgd_steps = 5
    cfg.pgd_restarts = 1

    with tempfile.TemporaryDirectory() as td:
        policy, lyap, dyn = train(cfg, output_dir=td)
        assert not any(torch.isnan(p).any() for p in policy.parameters())
        assert not any(torch.isnan(p).any() for p in lyap.parameters())


def _run():
    tests = [
        test_forward_returns_F_and_V0,
        test_forward_F_matches_hand_computation,
        test_auto_lirpa_traces_wrapper,
        test_train_5_epochs_receding_mode_no_nan,
    ]
    n_pass = n_fail = 0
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
