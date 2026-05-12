#!/usr/bin/env bash
# Overnight m=3 Taylor Pattern A sanity run.
#
# Mirrors run_chain_method4_V2_uwide.sh (the analytic m=3 baseline) but
# adds --use_taylor with the default 'x_t' anchor and quadratic residual.
# sigma_weights remain fixed at [0.3, 1.5, 1.2] (Pattern A).
#
# Goal: confirm that Taylor + quadratic residual reaches comparable ROA
# coverage as the analytic baseline at m=3, validating the Phase 1
# implementation end-to-end before extending to m=10 in Phase 2.
#
# Usage:
#     setsid nohup bash mpc_lyapunov/benchmark/run_taylor_m3_sanity.sh \
#         </dev/null >/dev/null 2>&1 & disown
set -euo pipefail
cd "$(dirname "$0")/../.."

RUN_DIR=mpc_lyapunov/benchmark/runs/method5_V2_uwide_taylor_A
LOG=$RUN_DIR/supervisor.log
mkdir -p "$RUN_DIR"

{
    echo "===== M5 (Taylor) V2_uwide Pattern A BEGIN $(date -Iseconds) ====="
    conda run -n GenLyap_CROWN --no-capture-output python -u -m \
        mpc_lyapunov.benchmark.supervise_method2p_bab \
        --run_dir "$RUN_DIR" \
        --epochs 8500 --horizon 3 --rho 1.0 --resolution 200 \
        --device cuda \
        --sigma_weights 0.3 1.5 1.2 --kappa 0.001 --epsilon_inner 0.05 \
        --chunk_consistency_weight 0.1 \
        --bab_max_num_domains 32768 \
        --bab_split_schedule "100:86,200:43,500:20" \
        --bab_max_splits_per_epoch 3 \
        --lyap_hidden 16 16 --lyap_depth 3 \
        --policy_hidden 32 --policy_depth 4 \
        --report_every 100 --sat_window 1000 --sat_loss_rel 0.01 \
        --sat_min_vsafe_ratio 0.5 --sat_min_epoch 1500 \
        --use_taylor --taylor_anchor x_t \
        --taylor_quadratic_residual true
    rc=$?
    echo "===== M5 (Taylor) V2_uwide Pattern A END rc=$rc $(date -Iseconds) ====="
} >>"$LOG" 2>&1
