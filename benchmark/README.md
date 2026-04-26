# Two-Method ROA Benchmark — Reproduction Recipe

This directory contains the self-contained two-method ROA benchmark for the
small-torque inverted pendulum: **CT-BaB single-step (m=1)** vs.
**MPC-style chunked Lyapunov (m=3)**. All runs and outputs land under
`benchmark/runs/`. CT-BaB upstream is not modified.

## Prerequisites

- conda env `GenLyap_CROWN` (Python 3.11, PyTorch 2.4 + CUDA 12.1)
- repos at `~/Desktop/research/{CT-BaB, alpha-beta-CROWN, mpc_lyapunov}`
- A CUDA-capable GPU. Method 1's CT-BaB training runs on the order of an
  hour on an RTX-class GPU; Method 2's MPC-chunked training is faster
  per step but uses comparable wall-clock time.

## Single source of truth: `pendulum_params.py`

All physics and ROI constants live in `benchmark/pendulum_params.py`. Both
drivers import the same `PARAMS` singleton, and `method1_ctbab.py` calls
`assert_consistent_with_ctbab_yaml()` to guarantee CT-BaB's
`pendulum_small_torque.yaml` has not drifted out of sync.

Locked values (small-torque CT-BaB pendulum):
- `mass=0.15`, `length=0.5`, `damping=0.1`, `gravity=9.81`, `dt=0.05`
- `max_torque=0.75`, ROI = `[-12, 12]^2`, Explicit Euler
- Controller: depth=4, width=8, ReLU
- Lyapunov: depth=4, width=[16,16,8], R_rows=3, eps=0.01, leaky_relu, psd_form=L1

## Reproduction (full benchmark)

```bash
conda activate GenLyap_CROWN
cd ~/Desktop/research/mpc_lyapunov
export PYTHONPATH=$HOME/Desktop/research/alpha-beta-CROWN/auto_LiRPA

# Method 1 — CT-BaB single-step (m=1). Trains and exports roa_grid.npz.
# Default: 200000 steps as per CT-BaB upstream.
python -m benchmark.method1_ctbab \
    --steps 200000 \
    --device cuda \
    --rho 1.0 \
    --resolution 200

# Method 2 — MPC chunked (m=3). Trains and exports roa_grid.npz.
python -m benchmark.method2_mpc_chunked \
    --horizon 3 \
    --epochs 200 \
    --device cuda \
    --rho 1.0 \
    --resolution 200

# Overlay plot + summary.json (depends only on the two roa_grid.npz files).
python -m benchmark.overlay_roa
```

Outputs:

```
benchmark/runs/
├── method1/
│   ├── final.pt              CT-BaB checkpoint
│   ├── checkpoints/...
│   ├── log/                  TensorBoard
│   └── roa_grid.npz          shared-format ROA grid
├── method2/
│   ├── final_model.pt        mpc_lyapunov checkpoint
│   ├── checkpoints/...
│   ├── logs/                 TensorBoard
│   └── roa_grid.npz          shared-format ROA grid
├── overlay_roa.png           primary deliverable (H2 adjudication)
├── overlay_roa.pdf
└── summary.json              ROA areas, verified fractions, h2_satisfied flag
```

## Re-using a previous training run

Both drivers accept `--skip_train` (alias `--export_only`) to re-export
`roa_grid.npz` from the latest checkpoint without retraining. Useful when
adjusting `--rho` or `--resolution`:

```bash
python -m benchmark.method1_ctbab    --skip_train --rho 1.0 --resolution 200
python -m benchmark.method2_mpc_chunked --skip_train --rho 1.0 --resolution 200
python -m benchmark.overlay_roa
```

## Acceptance criteria (from `IMPLEMENTATION_PLAN.md` §6)

The benchmark is considered to support **H2** iff:

1. Both methods produce `roa_grid.npz` on the same (θ, θ̇) grid resolution and ROI. ✓ enforced by `pendulum_params.PARAMS` and the cross-grid assert in `overlay_roa.py`.
2. The overlay plot renders with two distinct, non-trivial certified regions.
3. `summary.json` lists ROA area for each method, with method 2 (MPC chunked, m=3) strictly larger than method 1 (CT-BaB, m=1) — i.e. `h2_satisfied: true`.
4. For method 2, $\overline{F}$ remains finite and negative over the certified region. The grid mask `{V≤ρ ∧ F<0}` provides the empirical evidence; α,β-CROWN BaB-side certification is recommended as a follow-up.

## Notes

- The auto_LiRPA warning `Constant operand of node BoundSub(...) has batch dimension`
  comes from `LyapunovNet.origin = torch.zeros(1, state_dim)` and is non-blocking;
  CROWN bounds are computed correctly. CT-BaB's NN Lyapunov has the same pattern.
- `method2_mpc_chunked.py` runs in-process (imports `mpc_lyapunov/train.py`),
  while `method1_ctbab.py` runs CT-BaB's `train.py` in a subprocess. This is
  by design: the two repos both define a top-level `models` module, and
  separating them across processes avoids the bare-import collision.
