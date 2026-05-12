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
               chunk_consistency_weight: float = 0.1,
               bab_max_num_domains: int = 4096,
               bab_max_splits_per_epoch: int = -1,
               bab_split_warmup_epochs: int = 0,
               bab_split_warmup_per_epoch: int = -1,
               bab_split_schedule=None,
               lyap_hidden=None, lyap_depth=None,
               policy_hidden=None, policy_depth=None,
               use_taylor: bool = False,
               taylor_anchor: str = "x_t",
               taylor_quadratic_residual: bool = True):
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
        cfg.bab_max_num_domains = bab_max_num_domains
        cfg.bab_max_splits_per_epoch = bab_max_splits_per_epoch
        cfg.bab_split_warmup_epochs = bab_split_warmup_epochs
        cfg.bab_split_warmup_per_epoch = bab_split_warmup_per_epoch
        cfg.bab_split_schedule = list(bab_split_schedule) if bab_split_schedule else []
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
    if lyap_hidden is not None:
        cfg.lyap_hidden = list(lyap_hidden)
    if lyap_depth is not None:
        cfg.lyap_depth = int(lyap_depth)
    if policy_hidden is not None:
        cfg.policy_hidden = (list(policy_hidden) if len(policy_hidden) > 1
                             else int(policy_hidden[0]))
    if policy_depth is not None:
        cfg.policy_depth = int(policy_depth)

    # Taylor linearization (Phase 1). Default off — same behaviour as before.
    cfg.use_taylor = bool(use_taylor)
    cfg.taylor_anchor = str(taylor_anchor)
    cfg.taylor_include_quadratic_residual = bool(taylor_quadratic_residual)
    return cfg


def train(horizon: int, epochs: int, device: str = "cuda",
          run_dir: Path = DEFAULT_RUN_DIR,
          sigma_weights=(0.3, 1.5, 1.2),
          kappa: float = 0.001,
          epsilon_inner: float = 0.05,
          bab: bool = False,
          chunk_consistency_weight: float = 0.1,
          bab_max_num_domains: int = 4096,
          bab_max_splits_per_epoch: int = -1,
          bab_split_warmup_epochs: int = 0,
          bab_split_warmup_per_epoch: int = -1,
          bab_split_schedule=None,
          lyap_hidden=None, lyap_depth=None,
          policy_hidden=None, policy_depth=None,
          resume_from: str | None = None,
          use_taylor: bool = False,
          taylor_anchor: str = "x_t",
          taylor_quadratic_residual: bool = True) -> None:
    global RUN_DIR
    RUN_DIR = run_dir
    _ensure_pythonpath()
    cfg = _build_cfg(horizon=horizon, epochs=epochs, device=device,
                     sigma_weights=sigma_weights, kappa=kappa,
                     epsilon_inner=epsilon_inner,
                     bab=bab,
                     chunk_consistency_weight=chunk_consistency_weight,
                     bab_max_num_domains=bab_max_num_domains,
                     bab_max_splits_per_epoch=bab_max_splits_per_epoch,
                     bab_split_warmup_epochs=bab_split_warmup_epochs,
                     bab_split_warmup_per_epoch=bab_split_warmup_per_epoch,
                     bab_split_schedule=bab_split_schedule,
                     lyap_hidden=lyap_hidden, lyap_depth=lyap_depth,
                     policy_hidden=policy_hidden, policy_depth=policy_depth,
                     use_taylor=use_taylor,
                     taylor_anchor=taylor_anchor,
                     taylor_quadratic_residual=taylor_quadratic_residual)
    RUN_DIR.mkdir(parents=True, exist_ok=True)
    from train import train as _train
    _train(cfg, output_dir=str(RUN_DIR), resume_from=resume_from)
    print(f"[method2p] training complete; final model at "
          f"{RUN_DIR / 'final_model.pt'}", flush=True)


def _load_checkpoint(device: str = "cuda"):
    _ensure_pythonpath()
    from verifier import build_models

    ckpt_path = RUN_DIR / "final_model.pt"
    if not ckpt_path.exists():
        ckpts = list((RUN_DIR / "checkpoints").glob("ckpt_epoch*.pt"))
        if not ckpts:
            raise FileNotFoundError(f"no checkpoint in {RUN_DIR}")
        # Numeric sort by epoch (lexicographic puts ckpt_epoch50 after
        # ckpt_epoch150 because '5' > '1', which would pick the wrong one).
        def _epoch_of(p: Path) -> int:
            try:
                return int(p.stem.replace("ckpt_epoch", ""))
            except ValueError:
                return -1
        ckpts.sort(key=_epoch_of)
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
    p.add_argument("--bab_max_num_domains", type=int, default=4096,
                   help="cap on the input-box pool size (only active "
                        "when --bab is set; CT-BaB upstream uses 1e8)")
    p.add_argument("--bab_max_splits_per_epoch", type=int, default=-1,
                   help="per-epoch cap on the number of input-box splits "
                        "(only active when --bab is set; -1 = unlimited, "
                        "i.e. only bounded by bab_max_num_domains headroom)")
    p.add_argument("--bab_split_warmup_epochs", type=int, default=0,
                   help="number of leading epochs treated as warmup "
                        "(uses --bab_split_warmup_per_epoch instead of the "
                        "steady cap; 0 = no warmup phase)")
    p.add_argument("--bab_split_warmup_per_epoch", type=int, default=-1,
                   help="per-epoch split cap during the warmup phase "
                        "(-1 = use steady cap)")
    p.add_argument("--bab_split_schedule", type=str, default=None,
                   help="multi-phase split schedule "
                        "'end1:cap1,end2:cap2,...' (e.g. "
                        "'100:86,200:43,500:20'); for epochs past the "
                        "last phase the steady cap "
                        "--bab_max_splits_per_epoch applies. Overrides "
                        "--bab_split_warmup_* when set.")
    p.add_argument("--lyap_hidden", type=int, nargs="+", default=None,
                   help="override Lyapunov hidden widths (default: from "
                        "pendulum_params.PARAMS.lyapunov_width)")
    p.add_argument("--lyap_depth", type=int, default=None,
                   help="override Lyapunov depth (default: from "
                        "pendulum_params.PARAMS.lyapunov_depth)")
    p.add_argument("--policy_hidden", type=int, nargs="+", default=None,
                   help="override policy (controller) hidden width(s) "
                        "(default: from pendulum_params.PARAMS.controller_width)")
    p.add_argument("--policy_depth", type=int, default=None,
                   help="override policy depth (default: from "
                        "pendulum_params.PARAMS.controller_depth)")
    p.add_argument("--resume_from", type=str, default=None,
                   help="path to a checkpoint to resume training from "
                        "(only effective with --bab)")
    p.add_argument("--use_taylor", action="store_true",
                   help="Use Taylor first-order linearization in the V_cand "
                        "m-step unroll (Phase 1). K=1 ROI containment and "
                        "chunk2 anchor remain analytic for soundness.")
    p.add_argument("--taylor_anchor", choices=["x_t", "per_step"],
                   default="x_t",
                   help="Anchor placement for Taylor unroll. 'x_t' (default) "
                        "fixes anchor at chunk start (O(1) sin/cos calls); "
                        "'per_step' re-linearizes at each step.")
    p.add_argument("--taylor_quadratic_residual", choices=["true", "false"],
                   default="true",
                   help="Add 0.5*dt*(g/l)*(theta-theta_a)^2 over-approximation "
                        "of the sin remainder to theta_dot_next. Required "
                        "for soundness when comparing F_upper against 0.")
    args = p.parse_args()

    if args.run_dir is None:
        run_dir = DEFAULT_BAB_RUN_DIR if args.bab else DEFAULT_RUN_DIR
    else:
        run_dir = Path(args.run_dir).resolve()
    global RUN_DIR
    RUN_DIR = run_dir

    schedule = None
    if args.bab_split_schedule:
        schedule = []
        for part in args.bab_split_schedule.split(","):
            end_s, cap_s = part.split(":")
            schedule.append((int(end_s), int(cap_s)))
        schedule.sort(key=lambda kv: kv[0])

    if not (args.skip_train or args.export_only):
        train(horizon=args.horizon, epochs=args.epochs, device=args.device,
              run_dir=RUN_DIR,
              sigma_weights=args.sigma_weights, kappa=args.kappa,
              epsilon_inner=args.epsilon_inner,
              bab=args.bab,
              chunk_consistency_weight=args.chunk_consistency_weight,
              bab_max_num_domains=args.bab_max_num_domains,
              bab_max_splits_per_epoch=args.bab_max_splits_per_epoch,
              bab_split_warmup_epochs=args.bab_split_warmup_epochs,
              bab_split_warmup_per_epoch=args.bab_split_warmup_per_epoch,
              bab_split_schedule=schedule,
              lyap_hidden=args.lyap_hidden, lyap_depth=args.lyap_depth,
              policy_hidden=args.policy_hidden,
              policy_depth=args.policy_depth,
              resume_from=args.resume_from,
              use_taylor=args.use_taylor,
              taylor_anchor=args.taylor_anchor,
              taylor_quadratic_residual=(args.taylor_quadratic_residual == "true"))
    export_roa_grid(rho=args.rho, resolution=args.resolution,
                    device=args.device)


if __name__ == "__main__":
    main()
