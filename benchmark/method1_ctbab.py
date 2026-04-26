"""Method 1 driver: CT-BaB single-step Lyapunov on small-torque pendulum.

Wraps `CT-BaB/train.py --config CT-BaB/configs/pendulum_small_torque.yaml`
and exports a `roa_grid.npz` in the shared format used by the overlay plot.

This driver does NOT modify CT-BaB upstream. All run artifacts live under
`mpc_lyapunov/benchmark/runs/method1/`.

Run from inside the GenLyap_CROWN conda env, with PYTHONPATH set to include
auto_LiRPA (the wrapper sets it automatically below).
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch

# Resolve repo paths (this file lives at mpc_lyapunov/benchmark/method1_ctbab.py)
_THIS = Path(__file__).resolve()
MPC_LYAPUNOV_DIR = _THIS.parent.parent              # mpc_lyapunov/
RESEARCH_DIR = MPC_LYAPUNOV_DIR.parent              # research/
CT_BAB_DIR = RESEARCH_DIR / "CT-BaB"
AUTO_LIRPA_DIR = RESEARCH_DIR / "alpha-beta-CROWN" / "auto_LiRPA"

CTBAB_CONFIG = CT_BAB_DIR / "configs" / "pendulum_small_torque.yaml"
RUN_DIR = MPC_LYAPUNOV_DIR / "benchmark" / "runs" / "method1"


def _make_env() -> dict:
    """Subprocess env with auto_LiRPA + CT-BaB on PYTHONPATH."""
    env = os.environ.copy()
    pp = [str(AUTO_LIRPA_DIR), str(CT_BAB_DIR)]
    if "PYTHONPATH" in env and env["PYTHONPATH"]:
        pp.append(env["PYTHONPATH"])
    env["PYTHONPATH"] = os.pathsep.join(pp)
    return env


def train(steps: int, device: str = "cuda", seed: int = 0,
          extra: list[str] | None = None) -> None:
    """Run CT-BaB training to convergence (or to `steps`)."""
    RUN_DIR.mkdir(parents=True, exist_ok=True)

    cmd = [
        sys.executable, "-u", str(CT_BAB_DIR / "train.py"),
        "--config", str(CTBAB_CONFIG),
        "--dir", str(RUN_DIR),
        "--device", device,
        "--seed", str(seed),
        "--steps", str(steps),
    ]
    if extra:
        cmd.extend(extra)

    print(f"[method1] running: {' '.join(cmd)}", flush=True)
    rc = subprocess.call(cmd, env=_make_env(), cwd=str(CT_BAB_DIR))
    if rc != 0:
        raise RuntimeError(f"CT-BaB training failed (exit code {rc})")


def _load_ctbab_model(checkpoint_path: Path, device: str = "cuda"):
    """Reconstruct ModelControl matching pendulum_small_torque.yaml and
    load weights from `checkpoint_path`. Returns the model on `device`."""
    # Lazy import: CT-BaB's PYTHONPATH must be set first (handled by caller
    # adding CT-BaB to sys.path).
    sys.path.insert(0, str(CT_BAB_DIR))
    sys.path.insert(0, str(AUTO_LIRPA_DIR))
    import yaml
    from models.control import ModelControl  # type: ignore

    with open(CTBAB_CONFIG, "r") as f:
        cfg = yaml.safe_load(f) or {}

    model = ModelControl(
        valid_lower=torch.tensor(cfg["lower_limit"], dtype=torch.float32),
        valid_upper=torch.tensor(cfg["upper_limit"], dtype=torch.float32),
        controller_depth=cfg["controller_depth"],
        controller_width=cfg["controller_width"],
        lyapunov_func=cfg["lyapunov_func"],
        lyapunov_R_rows=cfg["lyapunov_R_rows"],
        lyapunov_width=cfg["lyapunov_width"],
        lyapunov_depth=cfg["lyapunov_depth"],
        lyapunov_act=cfg["lyapunov_act"],
        lyapunov_eps=cfg["lyapunov_eps"],
        lyapunov_psd_form=cfg["lyapunov_psd_form"],
        kappa=cfg["kappa"],
        rho=1.0,
        dynamics=cfg["dynamics"],
    ).to(device)

    state = torch.load(checkpoint_path, map_location=device, weights_only=False)
    if isinstance(state, dict) and "state_dict" in state:
        state = state["state_dict"]
    model.load_state_dict(state, strict=False)
    model.eval()
    return model


def _find_final_checkpoint() -> Path:
    """Locate the latest .pt checkpoint produced by CT-BaB training."""
    candidates = sorted(RUN_DIR.glob("*.pt"))
    if not candidates:
        raise FileNotFoundError(f"no checkpoints in {RUN_DIR}")
    # Prefer 'final.pt' or the highest-step file; fall back to mtime.
    named = [p for p in candidates if p.stem in ("final", "best")]
    if named:
        return named[-1]
    # Try numeric step
    numeric = []
    for p in candidates:
        try:
            numeric.append((int(p.stem), p))
        except ValueError:
            pass
    if numeric:
        return max(numeric, key=lambda kv: kv[0])[1]
    return max(candidates, key=lambda p: p.stat().st_mtime)


def export_roa_grid(rho: float = 1.0, resolution: int = 200,
                    device: str = "cuda") -> Path:
    """Compute V(x), one-step decrease F(x), and binary mask on a fixed
    (θ, θ̇) grid; save to RUN_DIR/roa_grid.npz."""
    from benchmark.pendulum_params import PARAMS  # local import to avoid cycles

    ckpt = _find_final_checkpoint()
    print(f"[method1] loading checkpoint: {ckpt}", flush=True)
    model = _load_ctbab_model(ckpt, device=device)

    lo = torch.tensor(PARAMS.state_lower, device=device)
    hi = torch.tensor(PARAMS.state_upper, device=device)
    th = torch.linspace(lo[0], hi[0], resolution, device=device)
    td = torch.linspace(lo[1], hi[1], resolution, device=device)
    TH, TD = torch.meshgrid(th, td, indexing="ij")
    grid = torch.stack([TH.reshape(-1), TD.reshape(-1)], dim=-1)  # (R*R, 2)

    # CT-BaB ModelControl in non-verification mode:
    #   forward(x) -> [-V(x), d_lyap, x_next_violation_lower, x_next_violation_upper]
    # In sim mode it returns (x_next, V(x_next)). We just need V(x) and the
    # one-step decrease residual d_lyap = V(x_next) - (1-κ) V(x).
    V_list, F_list = [], []
    bs = 8192
    with torch.no_grad():
        for i in range(0, grid.shape[0], bs):
            x = grid[i:i + bs]
            V_x = model.lyapunov(x)                # (B, 1)
            x_next, _ = model._single_step(x)
            V_next = model.lyapunov(x_next)         # (B, 1)
            d_lyap = V_next - (1.0 - model.kappa) * V_x
            V_list.append(V_x.squeeze(-1))
            F_list.append(d_lyap.squeeze(-1))
    V_grid = torch.cat(V_list).reshape(resolution, resolution).cpu().numpy()
    F_grid = torch.cat(F_list).reshape(resolution, resolution).cpu().numpy()

    inside = V_grid <= rho
    decrease = F_grid < 0.0
    mask = inside & decrease

    out = RUN_DIR / "roa_grid.npz"
    np.savez(
        out,
        theta=th.cpu().numpy(),
        theta_dot=td.cpu().numpy(),
        V_grid=V_grid,
        F_grid=F_grid,
        mask=mask.astype(np.uint8),
        rho=np.asarray(rho, dtype=np.float32),
        method="CT-BaB single-step (m=1)",
    )
    cell_area = float((hi[0] - lo[0]) / (resolution - 1)) * float((hi[1] - lo[1]) / (resolution - 1))
    area = float(mask.sum()) * cell_area
    print(f"[method1] roa_grid.npz written: {out}", flush=True)
    print(f"[method1] V<=rho cells: {int(inside.sum())}/{inside.size} "
          f"(rho={rho})", flush=True)
    print(f"[method1] F<0   cells: {int(decrease.sum())}/{decrease.size}", flush=True)
    print(f"[method1] both:        {int(mask.sum())}/{mask.size} "
          f"(area ~ {area:.3f})", flush=True)
    return out


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--steps", type=int, default=200000,
                   help="CT-BaB training steps (yaml default = 200000)")
    p.add_argument("--device", default="cuda")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--rho", type=float, default=1.0)
    p.add_argument("--resolution", type=int, default=200)
    p.add_argument("--skip_train", action="store_true",
                   help="Use existing checkpoint in RUN_DIR")
    p.add_argument("--export_only", action="store_true",
                   help="Alias for --skip_train")
    p.add_argument("--ctbab_arg", action="append", default=[],
                   help="Additional CLI args forwarded to CT-BaB train.py")
    args = p.parse_args()

    if not (args.skip_train or args.export_only):
        train(steps=args.steps, device=args.device, seed=args.seed,
              extra=args.ctbab_arg)
    export_roa_grid(rho=args.rho, resolution=args.resolution, device=args.device)


if __name__ == "__main__":
    main()
