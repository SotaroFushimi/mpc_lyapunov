"""Supervisor for the 8500-epoch Method 2'-BaB CUDA run.

Clone of ``supervise_recedingU.py`` adapted for the BaB training pipeline
(see PLAN_RECEDING_U_BAB.md):

  * Spawns ``method2p_recedinghorizon --bab`` as a subprocess.
  * Tails its stdout, parses the new log format with ``cons=``, ``pool=``
    and ``split=`` fields.
  * Writes a structured report to ``progress.txt`` every 100 epochs.
  * Sends SIGINT when learning has saturated for >=sat_window epochs and
    average verified-safe ratio is decent.
  * After the child finishes (saturation or natural), runs the ROA-grid
    export from the latest auto-saved checkpoint.

Run detached:

    setsid nohup bash mpc_lyapunov/benchmark/run_chain_method2p_bab.sh \
        </dev/null >/dev/null 2>&1 & disown
"""
from __future__ import annotations

import argparse
import os
import re
import signal
import subprocess
import sys
from collections import deque
from datetime import datetime, timezone
from pathlib import Path

_THIS = Path(__file__).resolve()
MPC_LYAPUNOV_DIR = _THIS.parent.parent
RESEARCH_DIR = MPC_LYAPUNOV_DIR.parent
AUTO_LIRPA_DIR = RESEARCH_DIR / "alpha-beta-CROWN" / "auto_LiRPA"

# train.py (_train_receding_bab) prints e.g.:
# [Epoch  100] loss=0.4623  ver=0.1579  emp=0.0240  rho=0.0921  cons=0.0185  in_band(ver)=28/256  ver_safe=0/6  pool=2304  split=0
EPOCH_RE = re.compile(
    r"^\[Epoch\s+(?P<epoch>\d+)\]\s+"
    r"loss=(?P<loss>[\d.]+)\s+"
    r"ver=(?P<ver>[\d.]+)\s+"
    r"emp=(?P<emp>[\d.]+)\s+"
    r"rho=(?P<rho>[\d.]+)\s+"
    r"cons=(?P<cons>[\d.]+)\s+"
    r"in_band\(ver\)=(?P<inside>\d+)/(?P<batch>\d+)\s+"
    r"ver_safe=(?P<vsafe>\d+)/(?P<vinside>\d+)\s+"
    r"pool=(?P<pool>\d+)\s+"
    r"split=(?P<split>\d+)"
)


def _now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _ensure_pythonpath() -> dict:
    env = os.environ.copy()
    pp = env.get("PYTHONPATH", "")
    parts = [str(AUTO_LIRPA_DIR), str(MPC_LYAPUNOV_DIR)]
    if pp:
        parts.append(pp)
    env["PYTHONPATH"] = os.pathsep.join(parts)
    env.setdefault("PYTHONUNBUFFERED", "1")
    return env


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--run_dir", required=True)
    p.add_argument("--epochs", type=int, default=8500)
    p.add_argument("--horizon", type=int, default=3)
    p.add_argument("--device", default="cuda")
    p.add_argument("--rho", type=float, default=1.0)
    p.add_argument("--resolution", type=int, default=200)
    p.add_argument("--sigma_weights", type=float, nargs="+",
                   default=[0.3, 1.5, 1.2])
    p.add_argument("--kappa", type=float, default=0.001)
    p.add_argument("--epsilon_inner", type=float, default=0.05)
    p.add_argument("--chunk_consistency_weight", type=float, default=0.1)
    p.add_argument("--bab_max_num_domains", type=int, default=4096)
    p.add_argument("--bab_max_splits_per_epoch", type=int, default=-1,
                   help="per-epoch cap on input-box splits "
                        "(-1 = unlimited / largepool behaviour)")
    p.add_argument("--bab_split_warmup_epochs", type=int, default=0,
                   help="leading epochs treated as warmup phase")
    p.add_argument("--bab_split_warmup_per_epoch", type=int, default=-1,
                   help="warmup-phase per-epoch split cap "
                        "(-1 = use steady cap)")
    p.add_argument("--bab_split_schedule", type=str, default=None,
                   help="multi-phase split schedule "
                        "'end1:cap1,end2:cap2,...'; overrides "
                        "--bab_split_warmup_* when set.")

    # Supervisor knobs (same defaults as supervise_recedingU.py)
    p.add_argument("--lyap_hidden", type=int, nargs="+", default=None,
                   help="override Lyapunov hidden widths (forwarded to "
                        "method2p_recedinghorizon)")
    p.add_argument("--lyap_depth", type=int, default=None,
                   help="override Lyapunov depth (forwarded to "
                        "method2p_recedinghorizon)")
    p.add_argument("--policy_hidden", type=int, nargs="+", default=None,
                   help="override policy hidden width(s) (forwarded to "
                        "method2p_recedinghorizon)")
    p.add_argument("--policy_depth", type=int, default=None,
                   help="override policy depth (forwarded to "
                        "method2p_recedinghorizon)")
    p.add_argument("--resume_from", type=str, default=None,
                   help="path to a checkpoint to resume training from")
    p.add_argument("--report_every", type=int, default=100)
    p.add_argument("--sat_window", type=int, default=1000)
    p.add_argument("--sat_loss_rel", type=float, default=0.01)
    p.add_argument("--sat_min_vsafe_ratio", type=float, default=0.5)
    p.add_argument("--sat_min_epoch", type=int, default=1500)
    p.add_argument("--use_taylor", action="store_true",
                   help="Forward --use_taylor to method2p_recedinghorizon")
    p.add_argument("--taylor_anchor", choices=["x_t", "per_step"],
                   default=None,
                   help="Forward --taylor_anchor to method2p_recedinghorizon")
    p.add_argument("--taylor_quadratic_residual",
                   choices=["true", "false"], default=None,
                   help="Forward --taylor_quadratic_residual")
    args = p.parse_args()

    run_dir = Path(args.run_dir).resolve()
    run_dir.mkdir(parents=True, exist_ok=True)
    progress_path = run_dir / "progress.txt"
    train_log = run_dir / "train.log"

    with progress_path.open("a" if args.resume_from else "w") as f:
        if args.resume_from:
            f.write(f"\n[{_now()}] Method 2'-BaB supervised run RESUME "
                    f"from {args.resume_from}\n")
        else:
            f.write(f"[{_now()}] Method 2'-BaB supervised run begin\n")
        f.write(f"  run_dir       : {run_dir}\n")
        f.write(f"  device        : {args.device}\n")
        f.write(f"  epochs (max)  : {args.epochs}\n")
        f.write(f"  horizon       : {args.horizon}\n")
        f.write(f"  sigma_weights : {args.sigma_weights}\n")
        f.write(f"  kappa         : {args.kappa}\n")
        f.write(f"  epsilon_inner : {args.epsilon_inner}\n")
        f.write(f"  w_consist     : {args.chunk_consistency_weight}\n")
        f.write(f"  bab_max_pool  : {args.bab_max_num_domains}\n")
        f.write(f"  bab_max_split : {args.bab_max_splits_per_epoch} "
                f"(per-epoch cap; -1 = unlimited)\n")
        f.write(f"  bab_warmup    : {args.bab_split_warmup_epochs} epochs @ "
                f"{args.bab_split_warmup_per_epoch} splits/epoch "
                f"(-1 = use steady cap)\n")
        f.write(f"  bab_schedule  : {args.bab_split_schedule}\n")
        f.write(f"  pipeline      : ctbab wrapper + input_split + PGD + cons\n")
        f.write(f"  report_every  : every {args.report_every} epochs\n")
        f.write(f"  saturation    : delta_loss < {args.sat_loss_rel:.1%} "
                f"over {args.sat_window} epochs, "
                f"avg vsafe/vinside >= {args.sat_min_vsafe_ratio:.0%} "
                f"(eligible from epoch {args.sat_min_epoch})\n\n")
        f.flush()

    cmd = [
        sys.executable, "-u", "-m",
        "benchmark.method2p_recedinghorizon",
        "--bab",
        "--epochs", str(args.epochs),
        "--horizon", str(args.horizon),
        "--device", args.device,
        "--rho", str(args.rho),
        "--resolution", str(args.resolution),
        "--run_dir", str(run_dir),
        "--sigma_weights", *[str(s) for s in args.sigma_weights],
        "--kappa", str(args.kappa),
        "--epsilon_inner", str(args.epsilon_inner),
        "--chunk_consistency_weight", str(args.chunk_consistency_weight),
        "--bab_max_num_domains", str(args.bab_max_num_domains),
        "--bab_max_splits_per_epoch", str(args.bab_max_splits_per_epoch),
        "--bab_split_warmup_epochs", str(args.bab_split_warmup_epochs),
        "--bab_split_warmup_per_epoch", str(args.bab_split_warmup_per_epoch),
    ]
    if args.lyap_hidden is not None:
        cmd += ["--lyap_hidden", *[str(w) for w in args.lyap_hidden]]
    if args.lyap_depth is not None:
        cmd += ["--lyap_depth", str(args.lyap_depth)]
    if args.policy_hidden is not None:
        cmd += ["--policy_hidden", *[str(w) for w in args.policy_hidden]]
    if args.policy_depth is not None:
        cmd += ["--policy_depth", str(args.policy_depth)]
    if args.resume_from is not None:
        cmd += ["--resume_from", args.resume_from]
    if args.bab_split_schedule is not None:
        cmd += ["--bab_split_schedule", args.bab_split_schedule]
    if args.use_taylor:
        cmd += ["--use_taylor"]
    if args.taylor_anchor is not None:
        cmd += ["--taylor_anchor", args.taylor_anchor]
    if args.taylor_quadratic_residual is not None:
        cmd += ["--taylor_quadratic_residual", args.taylor_quadratic_residual]
    env = _ensure_pythonpath()
    log_fh = train_log.open("a" if args.resume_from else "w")

    print(f"[supervisor] spawning: {' '.join(cmd)}", flush=True)
    print(f"[supervisor] cwd={MPC_LYAPUNOV_DIR}", flush=True)
    proc = subprocess.Popen(
        cmd, cwd=str(MPC_LYAPUNOV_DIR), env=env,
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        bufsize=1, text=True,
    )

    losses = deque(maxlen=args.sat_window)
    vsafe_ratios = deque(maxlen=200)
    inside_band = deque(maxlen=200)

    last_reported_epoch = 0
    saturation_fired = False
    natural_exit = False

    try:
        for raw in proc.stdout:                   # type: ignore[union-attr]
            log_fh.write(raw)
            log_fh.flush()

            m = EPOCH_RE.match(raw.strip())
            if m is None:
                continue
            epoch = int(m["epoch"])
            loss = float(m["loss"])
            ver = float(m["ver"])
            emp = float(m["emp"])
            rho = float(m["rho"])
            cons = float(m["cons"])
            inside_n = int(m["inside"])
            batch = int(m["batch"])
            vsafe = int(m["vsafe"])
            vinside = int(m["vinside"])
            pool = int(m["pool"])
            split = int(m["split"])

            losses.append((epoch, loss))
            inside_band.append(inside_n / max(batch, 1))
            if vinside > 0:
                vsafe_ratios.append(vsafe / vinside)

            if epoch - last_reported_epoch >= args.report_every:
                last_reported_epoch = epoch
                if losses:
                    win_losses = [v for (_, v) in losses]
                    lo, hi = min(win_losses), max(win_losses)
                    delta = (hi - lo) / hi if hi > 0 else 0.0
                    win_n = len(losses)
                else:
                    lo, hi, delta, win_n = 0.0, 0.0, 0.0, 0
                avg_vsafe = (sum(vsafe_ratios) / len(vsafe_ratios)
                             if vsafe_ratios else 0.0)
                avg_band = (sum(inside_band) / len(inside_band)
                            if inside_band else 0.0)
                with progress_path.open("a") as f:
                    f.write(f"[{_now()}] Epoch {epoch}/{args.epochs}\n")
                    f.write(f"  current : loss={loss:.4f}  ver={ver:.4f}  "
                            f"emp={emp:.4f}  rho={rho:.4f}  cons={cons:.4f}  "
                            f"inside_band={inside_n}/{batch}  "
                            f"vsafe={vsafe}/{vinside}  "
                            f"pool={pool}  split={split}\n")
                    f.write(f"  rolling : window={win_n}  "
                            f"loss[min={lo:.4f}, max={hi:.4f}, "
                            f"delta={delta:.2%}]  "
                            f"avg_band={avg_band:.2%}  "
                            f"avg_vsafe={avg_vsafe:.2%}\n")
                    f.flush()

            if (not saturation_fired
                    and epoch >= args.sat_min_epoch
                    and len(losses) >= args.sat_window):
                win_losses = [v for (_, v) in losses]
                lo, hi = min(win_losses), max(win_losses)
                delta = (hi - lo) / hi if hi > 0 else 1.0
                avg_vsafe = (sum(vsafe_ratios) / len(vsafe_ratios)
                             if vsafe_ratios else 0.0)
                if (delta < args.sat_loss_rel
                        and avg_vsafe >= args.sat_min_vsafe_ratio):
                    saturation_fired = True
                    with progress_path.open("a") as f:
                        f.write(f"\n[{_now()}] SATURATION at epoch {epoch}: "
                                f"loss delta={delta:.2%} over last "
                                f"{args.sat_window} epochs, "
                                f"avg vsafe/vinside={avg_vsafe:.2%}; "
                                f"sending SIGINT.\n")
                        f.flush()
                    print(f"[supervisor] saturation at epoch {epoch}; "
                          f"SIGINT", flush=True)
                    proc.send_signal(signal.SIGINT)
        proc.wait()
        natural_exit = not saturation_fired
    except KeyboardInterrupt:
        print("[supervisor] received SIGINT, forwarding to child", flush=True)
        proc.send_signal(signal.SIGINT)
        proc.wait()
    finally:
        log_fh.close()

    rc = proc.returncode if proc.returncode is not None else -1
    with progress_path.open("a") as f:
        f.write(f"\n[{_now()}] training finished rc={rc} "
                f"(saturation_fired={saturation_fired}, "
                f"natural_exit={natural_exit})\n")
        f.flush()

    try:
        export_cmd = [
            sys.executable, "-u", "-m",
            "benchmark.method2p_recedinghorizon",
            "--bab", "--skip_train",
            "--device", args.device,
            "--rho", str(args.rho),
            "--resolution", str(args.resolution),
            "--run_dir", str(run_dir),
            "--sigma_weights", *[str(s) for s in args.sigma_weights],
            "--kappa", str(args.kappa),
            "--epsilon_inner", str(args.epsilon_inner),
            "--chunk_consistency_weight", str(args.chunk_consistency_weight),
        ]
        with progress_path.open("a") as f:
            f.write(f"[{_now()}] running ROA-grid export...\n")
            f.flush()
        export = subprocess.run(
            export_cmd, cwd=str(MPC_LYAPUNOV_DIR), env=env,
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
        )
        with progress_path.open("a") as f:
            f.write(f"[{_now()}] export rc={export.returncode}\n")
            tail = "\n".join(export.stdout.splitlines()[-12:])
            f.write(tail + "\n")
            f.flush()
    except Exception as e:
        with progress_path.open("a") as f:
            f.write(f"[{_now()}] export FAILED: {e!r}\n")
            f.flush()

    return 0 if rc in (0, -signal.SIGINT, 130) else rc


if __name__ == "__main__":
    sys.exit(main())
