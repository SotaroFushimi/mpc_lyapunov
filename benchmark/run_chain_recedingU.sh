#!/usr/bin/env bash
# Detached launcher for Method 2' (receding-horizon U-decrease).
# Spawns the supervisor, which in turn spawns training, writes
# progress.txt every 100 epochs, and auto-stops on saturation.
#
# Designed to be invoked as:
#     setsid nohup bash mpc_lyapunov/benchmark/run_chain_recedingU.sh \
#         </dev/null >/dev/null 2>&1 & disown
set -euo pipefail
cd "$(dirname "$0")/../.."

RUN_DIR=mpc_lyapunov/benchmark/runs/method2p_recedingU
LOG=$RUN_DIR/supervisor.log
mkdir -p "$RUN_DIR"

{
    echo "===== M2' receding-U BEGIN $(date -Iseconds) ====="
    conda run -n GenLyap_CROWN --no-capture-output python -u -m \
        mpc_lyapunov.benchmark.supervise_recedingU \
        --run_dir "$RUN_DIR" \
        --epochs 8500 --horizon 3 --rho 1.0 --resolution 200 \
        --device cuda \
        --sigma_weights 0.3 1.5 1.2 --kappa 0.001 --epsilon_inner 0.05 \
        --report_every 100 --sat_window 1000 --sat_loss_rel 0.01 \
        --sat_min_vsafe_ratio 0.5 --sat_min_epoch 1500
    rc=$?
    echo "===== M2' receding-U END   $(date -Iseconds)  rc=$rc ====="
    exit $rc
} >> "$LOG" 2>&1
