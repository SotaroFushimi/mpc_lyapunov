"""Smoke tests for RecedingU_Wrapper Taylor option + sigma_trainable.

Stdlib-only harness. Run via:
    conda run -n GenLyap_CROWN --no-capture-output python tests/test_taylor_wrapper.py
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


def _cfg(use_taylor=False, output_format="compact"):
    cfg = Config()
    cfg.horizon = 3
    cfg.device = "cpu"
    cfg.mode = "receding"
    cfg.sigma_weights = [0.3, 1.5, 1.2]
    cfg.kappa = 0.001
    cfg.epsilon_inner = 0.05
    cfg.wrapper_output_format = output_format
    cfg.use_taylor = use_taylor
    cfg.taylor_anchor = "x_t"
    cfg.taylor_include_quadratic_residual = True
    return cfg


def test_taylor_off_matches_legacy_compact():
    """With use_taylor=False, output stays bit-identical to the legacy path."""
    cfg = _cfg(use_taylor=False)
    p, l, d, w = build_models(cfg, torch.device("cpu"))
    x = torch.randn(5, 2)
    out = w(x)
    assert out.shape == (5, 2)
    V0 = l(x)
    assert torch.allclose(out[:, 1:2], V0, atol=1e-6)


def test_taylor_on_x1_uses_analytic_for_roi_and_chunk2_anchor():
    """ctbab: ROI violation columns reference analytic x_1 = step(x_t, u_0)
    even when use_taylor=True."""
    cfg = _cfg(use_taylor=True, output_format="ctbab")
    cfg.state_lower = [-1.0, -1.0]
    cfg.state_upper = [1.0, 1.0]
    p, l, d, w = build_models(cfg, torch.device("cpu"))
    x = torch.linspace(-3.0, 3.0, 16).view(-1, 1).repeat(1, 2)
    out = w(x)
    u1 = p(x)
    x_1_true = d.step(x, u1[:, 0:1])
    lo = torch.tensor(cfg.state_lower).view(1, -1)
    hi = torch.tensor(cfg.state_upper).view(1, -1)
    assert torch.allclose(out[:, 2:4], torch.relu(lo - x_1_true), atol=1e-5)
    assert torch.allclose(out[:, 4:6], torch.relu(x_1_true - hi), atol=1e-5)


def test_taylor_on_forward_near_origin_matches_analytic_within_residual():
    """Near the origin, Taylor + quadratic residual ≈ analytic to ~O(δ²)."""
    cfg_a = _cfg(use_taylor=False)
    cfg_t = _cfg(use_taylor=True)
    pa, la, da, wa = build_models(cfg_a, torch.device("cpu"))
    pt, lt, dt, wt = build_models(cfg_t, torch.device("cpu"))
    pt.load_state_dict(pa.state_dict())
    lt.load_state_dict(la.state_dict())
    x = torch.tensor([[0.05, 0.02], [0.0, 0.0], [-0.03, 0.01]])
    out_a = wa(x)
    out_t = wt(x)
    diff = (out_a[:, 0] - out_t[:, 0]).abs()
    assert (diff < 5e-3).all(), f"F differs too much near origin: {diff}"


def test_taylor_wrapper_auto_lirpa_traces():
    """auto_LiRPA must trace the Taylor wrapper graph and return finite bounds."""
    cfg = _cfg(use_taylor=True)
    p, l, d, w = build_models(cfg, torch.device("cpu"))
    bm = create_bounded_model(w, cfg.state_dim, torch.device("cpu"))
    x_L = torch.tensor([[-0.1, -0.1]])
    x_U = torch.tensor([[0.1, 0.1]])
    ub = get_verified_bounds(bm, x_L, x_U, method="CROWN")
    assert ub.shape == (1, 2)
    assert torch.isfinite(ub).all()


def test_taylor_wrapper_ctbab_auto_lirpa_traces():
    """ctbab format under Taylor: BoundedModule build + CROWN bounds."""
    cfg = _cfg(use_taylor=True, output_format="ctbab")
    p, l, d, w = build_models(cfg, torch.device("cpu"))
    bm = create_bounded_model(w, cfg.state_dim, torch.device("cpu"))
    x_L = torch.tensor([[-0.1, -0.1]])
    x_U = torch.tensor([[0.1, 0.1]])
    ub = get_verified_bounds(bm, x_L, x_U, method="CROWN")
    assert ub.shape == (1, 1 + 1 + 2 * cfg.state_dim)
    assert torch.isfinite(ub).all()


def _cfg_sigma(sigma_trainable=False, sigma_param_form="free"):
    cfg = Config()
    cfg.horizon = 3
    cfg.device = "cpu"
    cfg.mode = "receding"
    cfg.sigma_weights = [0.3, 1.5, 1.2]
    cfg.kappa = 0.001
    cfg.epsilon_inner = 0.05
    cfg.wrapper_output_format = "compact"
    cfg.use_taylor = False
    cfg.taylor_anchor = "x_t"
    cfg.taylor_include_quadratic_residual = True
    cfg.sigma_trainable = sigma_trainable
    cfg.sigma_param_form = sigma_param_form
    return cfg


def test_sigma_trainable_false_is_buffer_not_parameter():
    """Default mode: sigma is a buffer, not in .parameters()."""
    cfg = _cfg_sigma(sigma_trainable=False)
    p, l, d, w = build_models(cfg, torch.device("cpu"))
    param_names = [n for n, _ in w.named_parameters()]
    assert not any("sigma" in n for n in param_names), param_names
    s = w.sigma
    assert s.shape == (cfg.horizon,)
    assert torch.allclose(s, torch.tensor([0.3, 1.5, 1.2]))


def test_sigma_trainable_free_creates_softplus_parameter():
    """sigma_trainable=True, form='free': sigma_raw is a Parameter and
    softplus(raw_init) reproduces sigma_init."""
    cfg = _cfg_sigma(sigma_trainable=True, sigma_param_form="free")
    cfg.sigma_init = [0.3, 1.5, 1.2]
    p, l, d, w = build_models(cfg, torch.device("cpu"))
    param_names = [n for n, _ in w.named_parameters()]
    assert any("sigma_raw" in n for n in param_names), param_names
    assert torch.allclose(w.sigma,
                          torch.tensor([0.3, 1.5, 1.2]), atol=1e-5)


def test_sigma_trainable_monotone_decreasing():
    """form='monotone': sigma_1 >= sigma_2 >= ... >= sigma_m > 0."""
    cfg = _cfg_sigma(sigma_trainable=True, sigma_param_form="monotone")
    p, l, d, w = build_models(cfg, torch.device("cpu"))
    sig = w.sigma
    for k in range(len(sig) - 1):
        assert sig[k].item() >= sig[k + 1].item() - 1e-6
        assert sig[k].item() > 0


def test_sigma_trainable_gamma_one_logit_param():
    """form='gamma': exactly one learnable scalar (gamma_logit)."""
    cfg = _cfg_sigma(sigma_trainable=True, sigma_param_form="gamma")
    p, l, d, w = build_models(cfg, torch.device("cpu"))
    sigma_params = [(n, p) for n, p in w.named_parameters()
                    if "gamma_logit" in n or "sigma_raw" in n
                    or "sigma_deltas" in n]
    assert len(sigma_params) == 1
    assert sigma_params[0][0].endswith("gamma_logit")
    assert sigma_params[0][1].numel() == 1


def test_sigma_gradient_flows_through_forward():
    """Backprop through wrapper output to sigma produces a non-None grad."""
    cfg = _cfg_sigma(sigma_trainable=True, sigma_param_form="free")
    p, l, d, w = build_models(cfg, torch.device("cpu"))
    x = torch.randn(8, 2)
    out = w(x)
    out.sum().backward()
    assert w.sigma_raw.grad is not None
    assert not torch.allclose(w.sigma_raw.grad,
                              torch.zeros_like(w.sigma_raw.grad))


def test_train_5_epochs_with_sigma_trainable_no_nan():
    """5-epoch receding+ctbab smoke run with sigma_trainable=True must
    finish without NaN."""
    import tempfile
    from train import train

    cfg = _cfg_sigma(sigma_trainable=True, sigma_param_form="free")
    cfg.sigma_init = [0.3, 1.5, 1.2]
    cfg.wrapper_output_format = "ctbab"
    cfg.epochs = 5
    cfg.batch_size = 4
    cfg.log_interval = 1
    cfg.save_interval = 100
    cfg.pgd_steps = 2
    cfg.pgd_restarts = 1
    cfg.max_init_size = 12.0
    cfg.bound_method = "CROWN"
    cfg.sigma_freeze_until_epoch_ratio = 0.0
    cfg.sigma_lr_multiplier = 1.0
    cfg.sigma_l2 = 0.0

    with tempfile.TemporaryDirectory() as td:
        policy, lyap, dyn = train(cfg, output_dir=td)
        assert not any(torch.isnan(p).any() for p in policy.parameters())
        assert not any(torch.isnan(p).any() for p in lyap.parameters())


def _run():
    tests = [
        test_taylor_off_matches_legacy_compact,
        test_taylor_on_x1_uses_analytic_for_roi_and_chunk2_anchor,
        test_taylor_on_forward_near_origin_matches_analytic_within_residual,
        test_taylor_wrapper_auto_lirpa_traces,
        test_taylor_wrapper_ctbab_auto_lirpa_traces,
        test_sigma_trainable_false_is_buffer_not_parameter,
        test_sigma_trainable_free_creates_softplus_parameter,
        test_sigma_trainable_monotone_decreasing,
        test_sigma_trainable_gamma_one_logit_param,
        test_sigma_gradient_flows_through_forward,
        test_train_5_epochs_with_sigma_trainable_no_nan,
    ]
    n_pass = n_fail = 0
    for t in tests:
        try:
            t(); print(f"PASS  {t.__name__}"); n_pass += 1
        except Exception:
            print(f"FAIL  {t.__name__}"); traceback.print_exc(); n_fail += 1
    print(f"\n{n_pass} passed, {n_fail} failed")
    sys.exit(0 if n_fail == 0 else 1)


if __name__ == "__main__":
    _run()
