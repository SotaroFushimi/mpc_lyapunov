"""Supervisor for the 8500-epoch Method 2' (receding-U) CUDA run.

Spawns method2p_recedinghorizon training as a subprocess, tails its stdout,
writes a structured report to ``progress.txt`` every 100 epochs, and sends
SIGINT to the training process when learning has saturated for >=1000 epochs
*and* the result looks decent. After SIGINT (or natural finish), runs the
ROA-grid export from the latest auto-saved checkpoint.

Run detached:

    setsid nohup bash mpc_lyapunov/benchmark/run_chain_recedingU.sh \
        </dev/null >/dev/null 2>&1 & disown
"""
from __future__ import annotations

import argparse
import os
import re
import signal
import subprocess
import sys
import time
from collections import deque
from datetime import datetime, timezone
from pathlib import Path

_THIS = Path(__file__).resolve()
MPC_LYAPUNOV_DIR = _THIS.parent.parent
RESEARCH_DIR = MPC_LYAPUNOV_DIR.parent
AUTO_LIRPA_DIR = RESEARCH_DIR / "alpha-beta-CROWN" / "auto_LiRPA"

# train.py prints e.g.:
# [Epoch  100] loss=0.3928  emp=0.0113  adv=0.0214  ver=0.0000  rho=3.6004  inside=5/256  verified_safe=0/1
EPOCH_RE = re.compile(
    r"^\[Epoch\s+(?P<epoch>\d+)\]\s+"
    r"loss=(?P<loss>[\d.]+)\s+"
    r"emp=(?P<emp>[\d.]+)\s+"
    r"adv=(?P<adv>[\d.]+)\s+"
    r"ver=(?P<ver>[\d.]+)\s+"
    r"rho=(?P<rho>[\d.]+)\s+"
    r"inside=(?P<inside>\d+)/(?P<batch>\d+)\s+"
    r"verified_safe=(?P<vsafe>\d+)/(?P<vinside>\d+)"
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

    # Supervisor knobs
    p.add_argument("--report_every", type=int, default=100,
                   help="Append a status block to progress.txt every N epochs")
    p.add_argument("--sat_window", type=int, default=1000,
                   help="Saturation is judged over this many recent epochs")
    p.add_argument("--sat_loss_rel", type=float, default=0.01,
                   help="Stop when (loss_max - loss_min) / loss_max < this")
    p.add_argument("--sat_min_vsafe_ratio", type=float, default=0.5,
                   help="Require average verified_safe/inside_ver >= this "
                        "over the last 200 epochs to confirm 'result is good'")
    p.add_argument("--sat_min_epoch", type=int, default=1500,
                   help="Earliest epoch at which auto-stop may fire")
    args = p.parse_args()

    run_dir = Path(args.run_dir).resolve()
    run_dir.mkdir(parents=True, exist_ok=True)
    progress_path = run_dir / "progress.txt"
    train_log = run_dir / "train.log"

    # Truncate-create the progress file with a header so the user can tail it.
    with progress_path.open("w") as f:
        f.write(f"[{_now()}] Method 2' (receding-U) supervised run begin\n")
        f.write(f"  run_dir       : {run_dir}\n")
        f.write(f"  device        : {args.device}\n")
        f.write(f"  epochs (max)  : {args.epochs}\n")
        f.write(f"  horizon       : {args.horizon}\n")
        f.write(f"  sigma_weights : {args.sigma_weights}\n")
        f.write(f"  kappa         : {args.kappa}\n")
        f.write(f"  epsilon_inner : {args.epsilon_inner}\n")
        f.write(f"  report_every  : every {args.report_every} epochs\n")
        f.write(f"  saturation    : delta_loss < {args.sat_loss_rel:.1%} "
                f"over {args.sat_window} epochs, "
                f"avg vsafe/vinside >= {args.sat_min_vsafe_ratio:.0%} "
                f"(eligible from epoch {args.sat_min_epoch})\n\n")
        f.flush()

    # Spawn training
    cmd = [
        sys.executable, "-u", "-m",
        "benchmark.method2p_recedinghorizon",
        "--epochs", str(args.epochs),
        "--horizon", str(args.horizon),
        "--device", args.device,
        "--rho", str(args.rho),
        "--resolution", str(args.resolution),
        "--run_dir", str(run_dir),
        "--sigma_weights", *[str(s) for s in args.sigma_weights],
        "--kappa", str(args.kappa),
        "--epsilon_inner", str(args.epsilon_inner),
    ]
    env = _ensure_pythonpath()
    log_fh = train_log.open("w")

    print(f"[supervisor] spawning: {' '.join(cmd)}", flush=True)
    print(f"[supervisor] cwd={MPC_LYAPUNOV_DIR}", flush=True)
    proc = subprocess.Popen(
        cmd, cwd=str(MPC_LYAPUNOV_DIR), env=env,
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        bufsize=1, text=True,
    )

    # Rolling state for saturation detection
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
            inside_n = int(m["inside"])
            batch = int(m["batch"])
            vsafe = int(m["vsafe"])
            vinside = int(m["vinside"])

            losses.append((epoch, loss))
            inside_band.append(inside_n / max(batch, 1))
            if vinside > 0:
                vsafe_ratios.append(vsafe / vinside)

            # --- Periodic report ---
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
                            f"inside_band={inside_n}/{batch}  "
                            f"vsafe={vsafe}/{vinside}\n")
                    f.write(f"  rolling : window={win_n}  "
                            f"loss[min={lo:.4f}, max={hi:.4f}, "
                            f"delta={delta:.2%}]  "
                            f"avg_band={avg_band:.2%}  "
                            f"avg_vsafe={avg_vsafe:.2%}\n")
                    f.flush()

            # --- Saturation auto-stop ---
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
                    # Don't break: let the child flush remaining output and
                    # wait for it below. SIGINT triggers train.py's normal
                    # finalization (final_model.pt save).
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

    # --- Export ROA grid from the final / latest checkpoint ---
    try:
        export_cmd = [
            sys.executable, "-u", "-m",
            "benchmark.method2p_recedinghorizon",
            "--skip_train",
            "--device", args.device,
            "--rho", str(args.rho),
            "--resolution", str(args.resolution),
            "--run_dir", str(run_dir),
            "--sigma_weights", *[str(s) for s in args.sigma_weights],
            "--kappa", str(args.kappa),
            "--epsilon_inner", str(args.epsilon_inner),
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
