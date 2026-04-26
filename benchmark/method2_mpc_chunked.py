"""Method 2 driver: MPC-style chunked Lyapunov on small-torque pendulum (m=3).

Wraps `mpc_lyapunov/train.py` with parameters locked to
`benchmark.pendulum_params.PARAMS` and exports a `roa_grid.npz` in the
shared format used by the overlay plot.

All run artifacts live under `mpc_lyapunov/benchmark/runs/method2/`.

Run from inside the GenLyap_CROWN conda env, with PYTHONPATH set to include
auto_LiRPA (the wrapper sets it automatically below).
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import numpy as np
import torch

_THIS = Path(__file__).resolve()
MPC_LYAPUNOV_DIR = _THIS.parent.parent
RESEARCH_DIR = MPC_LYAPUNOV_DIR.parent
AUTO_LIRPA_DIR = RESEARCH_DIR / "alpha-beta-CROWN" / "auto_LiRPA"

RUN_DIR = MPC_LYAPUNOV_DIR / "benchmark" / "runs" / "method2"


def _ensure_pythonpath() -> None:
    if str(AUTO_LIRPA_DIR) not in sys.path:
        sys.path.insert(0, str(AUTO_LIRPA_DIR))
    if str(MPC_LYAPUNOV_DIR) not in sys.path:
        sys.path.insert(0, str(MPC_LYAPUNOV_DIR))
    pp = os.environ.get("PYTHONPATH", "")
    if str(AUTO_LIRPA_DIR) not in pp:
        os.environ["PYTHONPATH"] = (
            f"{AUTO_LIRPA_DIR}{os.pathsep}{MPC_LYAPUNOV_DIR}"
            + (os.pathsep + pp if pp else "")
        )


def _build_cfg(horizon: int, epochs: int, device: str):
    """Construct a Config from PARAMS so methods 1 and 2 share physics."""
    _ensure_pythonpath()
    from config import Config  # type: ignore
    from benchmark.pendulum_params import PARAMS  # type: ignore

    cfg = Config()
    cfg.horizon = horizon
    cfg.epochs = epochs
    cfg.device = device
    # Physics from PARAMS (single source of truth)
    cfg.mass = PARAMS.mass
    cfg.length = PARAMS.length
    cfg.damping = PARAMS.damping
    cfg.gravity = PARAMS.gravity
    cfg.dt = PARAMS.dt
    cfg.max_torque = PARAMS.max_torque
    cfg.state_lower = list(PARAMS.state_lower)
    cfg.state_upper = list(PARAMS.state_upper)
    # Capacities matched to CT-BaB
    cfg.policy_hidden = PARAMS.controller_width
    cfg.policy_depth = PARAMS.controller_depth
    cfg.policy_activation = PARAMS.controller_activation
    cfg.lyap_hidden = list(PARAMS.lyapunov_width)
    cfg.lyap_depth = PARAMS.lyapunov_depth
    cfg.lyap_R_rows = PARAMS.lyapunov_R_rows
    cfg.lyap_eps = PARAMS.lyapunov_eps
    cfg.lyap_activation = PARAMS.lyapunov_activation
    return cfg


def train(horizon: int, epochs: int, device: str = "cuda") -> None:
    """Run the MPC-chunked training in-process."""
    _ensure_pythonpath()
    cfg = _build_cfg(horizon=horizon, epochs=epochs, device=device)
    RUN_DIR.mkdir(parents=True, exist_ok=True)

    from train import train as _train  # type: ignore
    _train(cfg, output_dir=str(RUN_DIR))
    print(f"[method2] training complete; final model at {RUN_DIR / 'final_model.pt'}",
          flush=True)


def _load_checkpoint(device: str = "cuda"):
    """Reconstruct policy/Lyap/dynamics/wrapper and load final_model.pt."""
    _ensure_pythonpath()
    from verifier import build_models  # type: ignore

    ckpt_path = RUN_DIR / "final_model.pt"
    if not ckpt_path.exists():
        # Fall back to latest epoch checkpoint
        ckpts = sorted((RUN_DIR / "checkpoints").glob("ckpt_epoch*.pt"))
        if not ckpts:
            raise FileNotFoundError(f"no checkpoint in {RUN_DIR}")
        ckpt_path = ckpts[-1]

    print(f"[method2] loading checkpoint: {ckpt_path}", flush=True)
    state = torch.load(ckpt_path, map_location=device, weights_only=False)
    cfg = state["config"]
    cfg.device = device

    policy, lyap, dyn, wrap = build_models(cfg, torch.device(device),
                                            emit_trajectory=False)
    policy.load_state_dict(state["policy"])
    lyap.load_state_dict(state["lyapunov"])
    policy.eval(); lyap.eval()
    return cfg, policy, lyap, dyn, wrap


def export_roa_grid(rho: float = 1.0, resolution: int = 200,
                    device: str = "cuda") -> Path:
    """Compute V(x), F(x) (multi-step decrease residual), and binary mask
    on the same (θ, θ̇) grid as method 1; save to RUN_DIR/roa_grid.npz."""
    _ensure_pythonpath()
    from benchmark.pendulum_params import PARAMS  # type: ignore

    cfg, policy, lyap, dyn, wrap = _load_checkpoint(device=device)

    lo = torch.tensor(PARAMS.state_lower, device=device)
    hi = torch.tensor(PARAMS.state_upper, device=device)
    th = torch.linspace(lo[0], hi[0], resolution, device=device)
    td = torch.linspace(lo[1], hi[1], resolution, device=device)
    TH, TD = torch.meshgrid(th, td, indexing="ij")
    grid = torch.stack([TH.reshape(-1), TD.reshape(-1)], dim=-1)

    # CTBaB_Wrapper(x) -> (B, 2) = [F_val, V_0]
    bs = 8192
    F_list, V_list = [], []
    with torch.no_grad():
        for i in range(0, grid.shape[0], bs):
            x = grid[i:i + bs]
            out = wrap(x)
            F_list.append(out[:, 0])
            V_list.append(out[:, 1])
    F_grid = torch.cat(F_list).reshape(resolution, resolution).cpu().numpy()
    V_grid = torch.cat(V_list).reshape(resolution, resolution).cpu().numpy()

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
        method=f"MPC chunked (m={cfg.horizon}, gamma={cfg.gamma}, kappa={cfg.kappa})",
    )
    cell_area = float((hi[0] - lo[0]) / (resolution - 1)) * float((hi[1] - lo[1]) / (resolution - 1))
    area = float(mask.sum()) * cell_area
    print(f"[method2] roa_grid.npz written: {out}", flush=True)
    print(f"[method2] V<=rho cells: {int(inside.sum())}/{inside.size} (rho={rho})", flush=True)
    print(f"[method2] F<0   cells: {int(decrease.sum())}/{decrease.size}", flush=True)
    print(f"[method2] both:        {int(mask.sum())}/{mask.size} (area ~ {area:.3f})",
          flush=True)
    return out


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--horizon", type=int, default=3,
                   help="Chunked horizon m (per IMPLEMENTATION_PLAN.md, m=3)")
    p.add_argument("--epochs", type=int, default=200)
    p.add_argument("--device", default="cuda")
    p.add_argument("--rho", type=float, default=1.0)
    p.add_argument("--resolution", type=int, default=200)
    p.add_argument("--skip_train", action="store_true",
                   help="Use existing checkpoint in RUN_DIR")
    p.add_argument("--export_only", action="store_true",
                   help="Alias for --skip_train")
    args = p.parse_args()

    if not (args.skip_train or args.export_only):
        train(horizon=args.horizon, epochs=args.epochs, device=args.device)
    export_roa_grid(rho=args.rho, resolution=args.resolution, device=args.device)


if __name__ == "__main__":
    main()
