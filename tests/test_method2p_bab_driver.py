"""Smoke tests for the M2'-BaB driver wiring.

Run via:
    python mpc_lyapunov/tests/test_method2p_bab_driver.py

We do NOT run 8500-epoch training here; we only verify:
  1. _build_cfg(bab=True) produces a Config with wrapper_output_format=
     "ctbab" and chunk_consistency_weight > 0.
  2. _build_cfg(bab=False) keeps the legacy compact + 0-weight setup.
  3. A short BaB training (3 epochs, CPU) followed by export_roa_grid
     succeeds: the export must rebuild a compact wrapper from the ctbab-
     trained checkpoint and emit a 200x200 mask with no NaN.
"""
import sys
import tempfile
import traceback
from pathlib import Path

_HERE = Path(__file__).resolve()
sys.path.insert(0, str(_HERE.parent.parent))
sys.path.insert(0, str(_HERE.parent.parent.parent / "alpha-beta-CROWN" / "auto_LiRPA"))


def test_build_cfg_bab_sets_ctbab_and_consistency():
    from benchmark.method2p_recedinghorizon import _build_cfg
    cfg = _build_cfg(horizon=3, epochs=10, device="cpu",
                     sigma_weights=[0.3, 1.5, 1.2], kappa=0.001,
                     epsilon_inner=0.05, bab=True,
                     chunk_consistency_weight=0.1)
    assert cfg.wrapper_output_format == "ctbab"
    assert cfg.chunk_consistency_weight == 0.1
    assert cfg.mode == "receding"


def test_build_cfg_no_bab_keeps_compact_and_zero_weight():
    from benchmark.method2p_recedinghorizon import _build_cfg
    cfg = _build_cfg(horizon=3, epochs=10, device="cpu",
                     sigma_weights=[0.3, 1.5, 1.2], kappa=0.001,
                     epsilon_inner=0.05, bab=False)
    assert cfg.wrapper_output_format == "compact"
    assert cfg.chunk_consistency_weight == 0.0


def test_bab_train_then_export_roa_grid():
    """3-epoch BaB train + ROA export must succeed and produce a sane npz."""
    import numpy as np
    import torch

    import benchmark.method2p_recedinghorizon as drv

    with tempfile.TemporaryDirectory() as td:
        run_dir = Path(td) / "method2p_bab_smoke"
        # 3-epoch CPU smoke with the BaB pipeline. max_init_size=12 keeps
        # the box pool small (4 boxes) so the run finishes in <60s.
        cfg = drv._build_cfg(
            horizon=3, epochs=3, device="cpu",
            sigma_weights=[0.3, 1.5, 1.2], kappa=0.001,
            epsilon_inner=0.05, bab=True,
            chunk_consistency_weight=0.1,
        )
        cfg.batch_size = 4
        cfg.log_interval = 1
        cfg.save_interval = 100
        cfg.pgd_steps = 2
        cfg.pgd_restarts = 1
        cfg.max_init_size = 12.0
        cfg.bound_method = "CROWN"
        run_dir.mkdir(parents=True, exist_ok=True)

        # Direct call to train.train so we don't pay for argparse/PYTHONPATH
        # plumbing twice; this is what drv.train() ends up calling.
        from train import train as _train
        _train(cfg, output_dir=str(run_dir))

        # Drive export_roa_grid via the module-level RUN_DIR.
        drv.RUN_DIR = run_dir
        out = drv.export_roa_grid(rho=1.0, resolution=20, device="cpu")
        assert out.exists()
        data = np.load(out, allow_pickle=False)
        assert data["mask"].shape == (20, 20)
        assert not np.isnan(data["V_grid"]).any()
        assert not np.isnan(data["F_grid"]).any()


def _run():
    tests = [
        test_build_cfg_bab_sets_ctbab_and_consistency,
        test_build_cfg_no_bab_keeps_compact_and_zero_weight,
        test_bab_train_then_export_roa_grid,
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
