"""Method 2' driver: receding-horizon U-decrease (per PLAN_RECEDING_U.md).

Same shared physics (PARAMS), same chunked policy, same Lyapunov capacity
as Method 2, but the certificate is U_{t+1} - (1-kappa) U_t < 0 over the
band {x : V(x) in (eps, rho]} instead of the block-wise F < 0 over {V <= rho}.

Run from inside the GenLyap_CROWN conda env, with PYTHONPATH set to include
auto_LiRPA (the wrapper sets it automatically).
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

DEFAULT_RUN_DIR = MPC_LYAPUNOV_DIR / "benchmark" / "runs" / "method2p_recedingU"
DEFAULT_BAB_RUN_DIR = MPC_LYAPUNOV_DIR / "benchmark" / "runs" / "method2p_bab"
RUN_DIR = DEFAULT_RUN_DIR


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


def _build_cfg(horizon: int, epochs: int, device: str,
               sigma_weights, kappa: float, epsilon_inner: float,
               bab: bool = False,
               chunk_consistency_weight: float = 0.1):
    _ensure_pythonpath()
    from config import Config
    from benchmark.pendulum_params import PARAMS

    cfg = Config()
    cfg.horizon = horizon
    cfg.epochs = epochs
    cfg.device = device
    cfg.mode = "receding"
    cfg.sigma_weights = list(sigma_weights)
    cfg.kappa = kappa
    cfg.epsilon_inner = epsilon_inner

    # When --bab is set, switch to the CT-BaB-style training pipeline:
    # ctbab wrapper output (K=1 ROI columns), training-time input_split,
    # PGD adversaries, chunk-consistency regularizer. The "no-BaB" path
    # (default) keeps the original receding-U random-sampling trainer.
    if bab:
        cfg.wrapper_output_format = "ctbab"
        cfg.chunk_consistency_weight = chunk_consistency_weight
    else:
        cfg.wrapper_output_format = "compact"
        cfg.chunk_consistency_weight = 0.0

    cfg.mass = PARAMS.mass
    cfg.length = PARAMS.length
    cfg.damping = PARAMS.damping
    cfg.gravity = PARAMS.gravity
    cfg.dt = PARAMS.dt
    cfg.max_torque = PARAMS.max_torque
    cfg.state_lower = list(PARAMS.state_lower)
    cfg.state_upper = list(PARAMS.state_upper)

    cfg.policy_hidden = PARAMS.controller_width
    cfg.policy_depth = PARAMS.controller_depth
    cfg.policy_activation = PARAMS.controller_activation
    cfg.lyap_hidden = list(PARAMS.lyapunov_width)
    cfg.lyap_depth = PARAMS.lyapunov_depth
    cfg.lyap_R_rows = PARAMS.lyapunov_R_rows
    cfg.lyap_eps = PARAMS.lyapunov_eps
    cfg.lyap_activation = PARAMS.lyapunov_activation
    return cfg


def train(horizon: int, epochs: int, device: str = "cuda",
          run_dir: Path = DEFAULT_RUN_DIR,
          sigma_weights=(0.3, 1.5, 1.2),
          kappa: float = 0.001,
          epsilon_inner: float = 0.05,
          bab: bool = False,
          chunk_consistency_weight: float = 0.1) -> None:
    global RUN_DIR
    RUN_DIR = run_dir
    _ensure_pythonpath()
    cfg = _build_cfg(horizon=horizon, epochs=epochs, device=device,
                     sigma_weights=sigma_weights, kappa=kappa,
                     epsilon_inner=epsilon_inner,
                     bab=bab,
                     chunk_consistency_weight=chunk_consistency_weight)
    RUN_DIR.mkdir(parents=True, exist_ok=True)
    from train import train as _train
    _train(cfg, output_dir=str(RUN_DIR))
    print(f"[method2p] training complete; final model at "
          f"{RUN_DIR / 'final_model.pt'}", flush=True)


def _load_checkpoint(device: str = "cuda"):
    _ensure_pythonpath()
    from verifier import build_models

    ckpt_path = RUN_DIR / "final_model.pt"
    if not ckpt_path.exists():
        ckpts = sorted((RUN_DIR / "checkpoints").glob("ckpt_epoch*.pt"))
        if not ckpts:
            raise FileNotFoundError(f"no checkpoint in {RUN_DIR}")
        ckpt_path = ckpts[-1]
    print(f"[method2p] loading checkpoint: {ckpt_path}", flush=True)
    state = torch.load(ckpt_path, map_location=device, weights_only=False)
    cfg = state["config"]
    cfg.device = device
    # Force receding-mode wrapper even if checkpoint was saved by an older
    # Config that lacked the `mode` / `epsilon_inner` fields, or by a
    # block-mode run. This driver always exports under (P').
    cfg.mode = "receding"
    if not hasattr(cfg, "epsilon_inner"):
        cfg.epsilon_inner = 0.05
    # Force compact wrapper output for export. Both ctbab-trained and
    # compact-trained checkpoints share the same underlying policy + lyap
    # networks; only the wrapper's output layout differs. The 2-col
    # compact form `[F_val, V_0]` is what export_roa_grid expects.
    cfg.wrapper_output_format = "compact"
    policy, lyap, dyn, wrap = build_models(cfg, torch.device(device))
    policy.load_state_dict(state["policy"])
    lyap.load_state_dict(state["lyapunov"])
    policy.eval()
    lyap.eval()
    return cfg, policy, lyap, dyn, wrap


def export_roa_grid(rho: float = 1.0, resolution: int = 200,
                    device: str = "cuda") -> Path:
    """Compute V(x), F(x) (= U_{t+1}-(1-kappa)U_t), and the certified mask
    on the same (theta, theta_dot) grid as Methods 1 / 2; save to
    RUN_DIR/roa_grid.npz.

    Certified mask (under (P')):
        cell  certified  iff   V(x) <= rho   AND
                              ( V(x) <= eps   OR   F(x) < 0 ).
    The first disjunct catches the eps-ball where decrease is not required.
    """
    _ensure_pythonpath()
    from benchmark.pendulum_params import PARAMS

    cfg, policy, lyap, dyn, wrap = _load_checkpoint(device=device)
    eps_inner = getattr(cfg, "epsilon_inner", 0.05)

    lo = torch.tensor(PARAMS.state_lower, device=device)
    hi = torch.tensor(PARAMS.state_upper, device=device)
    th = torch.linspace(lo[0], hi[0], resolution, device=device)
    td = torch.linspace(lo[1], hi[1], resolution, device=device)
    TH, TD = torch.meshgrid(th, td, indexing="ij")
    grid = torch.stack([TH.reshape(-1), TD.reshape(-1)], dim=-1)

    bs = 8192
    F_list, V_list = [], []
    with torch.no_grad():
        for i in range(0, grid.shape[0], bs):
            x = grid[i:i + bs]
            out = wrap(x)                                  # (B, 2): F, V_0
            F_list.append(out[:, 0])
            V_list.append(out[:, 1])
    F_grid = torch.cat(F_list).reshape(resolution, resolution).cpu().numpy()
    V_grid = torch.cat(V_list).reshape(resolution, resolution).cpu().numpy()

    inside_rho = V_grid <= rho
    inside_eps = V_grid <= eps_inner
    decrease = F_grid < 0.0
    certified = inside_rho & (inside_eps | decrease)

    out = RUN_DIR / "roa_grid.npz"
    np.savez(
        out,
        theta=th.cpu().numpy(),
        theta_dot=td.cpu().numpy(),
        V_grid=V_grid,
        F_grid=F_grid,
        mask=certified.astype(np.uint8),
        rho=np.asarray(rho, dtype=np.float32),
        epsilon_inner=np.asarray(eps_inner, dtype=np.float32),
        method=f"MPC chunked receding-U (m={cfg.horizon}, "
               f"sigma={list(cfg.sigma_weights)}, kappa={cfg.kappa}, "
               f"eps={eps_inner})",
    )
    cell_area = (float((hi[0] - lo[0]) / (resolution - 1))
                 * float((hi[1] - lo[1]) / (resolution - 1)))
    area = float(certified.sum()) * cell_area
    print(f"[method2p] roa_grid.npz written: {out}", flush=True)
    print(f"[method2p] V<=rho cells:    {int(inside_rho.sum())}/{inside_rho.size}",
          flush=True)
    print(f"[method2p] V<=eps cells:    {int(inside_eps.sum())}/{inside_eps.size} "
          f"(eps={eps_inner})", flush=True)
    print(f"[method2p] F<0   cells:     {int(decrease.sum())}/{decrease.size}",
          flush=True)
    print(f"[method2p] certified:       {int(certified.sum())}/{certified.size} "
          f"(area ~ {area:.3f})", flush=True)
    return out


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--horizon", type=int, default=3)
    p.add_argument("--epochs", type=int, default=8500)
    p.add_argument("--device", default="cuda")
    p.add_argument("--rho", type=float, default=1.0)
    p.add_argument("--resolution", type=int, default=200)
    p.add_argument("--skip_train", action="store_true")
    p.add_argument("--export_only", action="store_true")
    p.add_argument("--run_dir", type=str, default=None,
                   help="output directory (defaults: runs/method2p_recedingU "
                        "for the no-BaB path, runs/method2p_bab when --bab)")
    p.add_argument("--sigma_weights", type=float, nargs="+",
                   default=[0.3, 1.5, 1.2])
    p.add_argument("--kappa", type=float, default=0.001)
    p.add_argument("--epsilon_inner", type=float, default=0.05)
    p.add_argument("--bab", action="store_true",
                   help="enable CT-BaB-style training pipeline (ctbab "
                        "wrapper output, training-time input_split, PGD "
                        "adversaries, chunk-consistency regularizer)")
    p.add_argument("--chunk_consistency_weight", type=float, default=0.1,
                   help="weight on the MPC chunk-consistency regularizer "
                        "(only active when --bab is set)")
    args = p.parse_args()

    if args.run_dir is None:
        run_dir = DEFAULT_BAB_RUN_DIR if args.bab else DEFAULT_RUN_DIR
    else:
        run_dir = Path(args.run_dir).resolve()
    global RUN_DIR
    RUN_DIR = run_dir

    if not (args.skip_train or args.export_only):
        train(horizon=args.horizon, epochs=args.epochs, device=args.device,
              run_dir=RUN_DIR,
              sigma_weights=args.sigma_weights, kappa=args.kappa,
              epsilon_inner=args.epsilon_inner,
              bab=args.bab,
              chunk_consistency_weight=args.chunk_consistency_weight)
    export_roa_grid(rho=args.rho, resolution=args.resolution,
                    device=args.device)


if __name__ == "__main__":
    main()
