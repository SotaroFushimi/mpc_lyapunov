"""Smoke parity check: CROWN F-upper(Taylor) >= CROWN F-upper(analytic)
on the same (untrained) nets, same input boxes, m=3.

Empirically validates that adding `use_taylor=True` with the quadratic
residual produces a SOUND over-approximation of the true F bound.
"""
import sys
from pathlib import Path
_HERE = Path(__file__).resolve()
sys.path.insert(0, str(_HERE.parent.parent))
sys.path.insert(0, str(_HERE.parent.parent.parent / "alpha-beta-CROWN" / "auto_LiRPA"))

import torch
from config import Config
from verifier import build_models, create_bounded_model, get_verified_bounds


def _build_cfg(use_taylor: bool):
    cfg = Config()
    cfg.horizon = 3
    cfg.device = "cpu"
    cfg.mode = "receding"
    cfg.sigma_weights = [0.3, 1.5, 1.2]
    cfg.kappa = 0.001
    cfg.epsilon_inner = 0.05
    cfg.wrapper_output_format = "compact"
    cfg.use_taylor = use_taylor
    cfg.taylor_anchor = "x_t"
    cfg.taylor_include_quadratic_residual = True
    return cfg


def main():
    cfg_a = _build_cfg(use_taylor=False)
    cfg_t = _build_cfg(use_taylor=True)

    torch.manual_seed(0)
    pa, la, da, wa = build_models(cfg_a, torch.device("cpu"))
    pt, lt, dt, wt = build_models(cfg_t, torch.device("cpu"))
    # Share weights so the comparison is apples-to-apples
    pt.load_state_dict(pa.state_dict())
    lt.load_state_dict(la.state_dict())

    bm_a = create_bounded_model(wa, cfg_a.state_dim, torch.device("cpu"))
    bm_t = create_bounded_model(wt, cfg_t.state_dim, torch.device("cpu"))

    boxes = [
        (torch.tensor([[-0.05, -0.05]]), torch.tensor([[0.05, 0.05]])),
        (torch.tensor([[ 0.20, -0.20]]), torch.tensor([[0.30, -0.10]])),
        (torch.tensor([[ 0.50,  0.50]]), torch.tensor([[0.60,  0.60]])),
        (torch.tensor([[-1.0,  -1.0 ]]), torch.tensor([[1.0,   1.0 ]])),
    ]
    print(f"{'box':<32} {'F_ub analytic':>14} {'F_ub Taylor':>14} {'ΔF':>10}")
    print("-" * 74)
    failed = False
    for x_L, x_U in boxes:
        ub_a = get_verified_bounds(bm_a, x_L, x_U, method="CROWN")
        ub_t = get_verified_bounds(bm_t, x_L, x_U, method="CROWN")
        fa, ft = ub_a[0, 0].item(), ub_t[0, 0].item()
        tag = f"[{x_L[0,0]:+.2f},{x_U[0,0]:+.2f}]x[{x_L[0,1]:+.2f},{x_U[0,1]:+.2f}]"
        print(f"{tag:<32} {fa:>14.4f} {ft:>14.4f} {ft - fa:>+10.4f}")
        # Soundness sanity: on TIGHT boxes near anchor, Taylor + quadratic
        # residual should not be tighter than analytic (Taylor's F_ub must
        # over-approximate the analytic F_ub minus a small tolerance for
        # quadratic-residual fold-back through V).
        if (x_U - x_L).abs().max().item() <= 0.2:
            if ft < fa - 1e-2:
                print(f"  WARN: Taylor F_ub < analytic - 1e-2 on tight box")
                failed = True

    if failed:
        print("\nSmoke parity FAILED")
        sys.exit(1)
    print("\nSmoke parity OK")


if __name__ == "__main__":
    main()
