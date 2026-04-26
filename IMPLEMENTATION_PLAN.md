# Implementation Plan — Two-Method ROA Benchmark on Small-Torque Inverted Pendulum (m = 3)

**Goal**: produce a single overlay-ROA figure comparing two certified regions of attraction on the same small-torque inverted pendulum, certifying:
- (1) **CT-BaB single-step** (m = 1, baseline)
- (2) **MPC-style chunked Lyapunov** (m = 3, policy NN once, dynamics unrolled open-loop, deployed block-wise)

The autoregressive multi-step Lyapunov method (Long et al. 2025 / CT-BaB `pendulum_small_torque_mstep.yaml`) is **not benchmarked**. It is referenced in `RESEARCH_FRAMEWORK.md` as theoretical motivation only; we do not run it here.

This document is architectural, not code. No implementation begins until this plan is approved.

---

## 1. Guiding constraints

- **Same physics for both methods.** Pendulum parameters fixed at the CT-BaB `pendulum_small_torque` values: m=0.15, l=0.5, β=0.1, g=9.81, dt=0.05, max_u=0.75, ROI = [-12, 12]² (radians, rad/s), Explicit Euler.
- **Same Lyapunov / controller capacity** across methods: NN Lyapunov with `psd_form=L1`, `R_rows=3`, `eps=0.01`, depth=4, width=[16,16,8], `leaky_relu`. NN controller depth=4, width=8, ReLU, double-ReLU saturation to ±0.75.
- **Same verifier backend**: auto_LiRPA / α,β-CROWN with input-space BaB, configured identically across methods (same BaB cell size, same time budget).
- **Same ROA evaluation grid** and coordinate frame (the (θ, θ̇) plane) for the overlay plot.
- **Single horizon for the chunked method**: m = 3.

## 2. Top-level layout (after this plan is approved)

```
mpc_lyapunov/
├── RESEARCH_FRAMEWORK.md              ← done
├── IMPLEMENTATION_PLAN.md             ← this document
├── notes.md                           ← repo analysis
├── task_plan.md                       ← phase tracker
├── ARCHITECTURE.txt                   ← keep (already-written impl notes)
├── benchmark/                         ← NEW: shared benchmark + driver scripts
│   ├── __init__.py
│   ├── pendulum_params.py             ← single source of truth for physics
│   ├── method1_ctbab.py               ← thin driver around CT-BaB single-step
│   ├── method2_mpc_chunked.py         ← driver for our chunked method (m=3)
│   ├── overlay_roa.py                 ← reads two checkpoints, plots overlay
│   └── README.md                      ← reproduction recipe
├── config.py                          ← UPDATED to small-torque values
├── nn.py                              ← KEEP, add leaky_relu support
├── models.py                          ← UPDATED LyapunovNet to match CT-BaB
├── dynamics.py                        ← UPDATED to read from pendulum_params
├── loss.py                            ← KEEP
├── attack.py                          ← KEEP
├── verifier.py                        ← UPDATED to expose verification-mode output
├── train.py                           ← KEEP (used by method2 driver)
└── evaluate.py                        ← KEEP, refactor ROA computation to a function
```

## 3. Phase-by-phase work breakdown

### Phase A — Shared benchmark module (no method-specific code yet)

**A.1** Create `benchmark/pendulum_params.py` — a single dataclass holding the locked physics + ROI from §1, importable by both method drivers. This guarantees no method drifts from the other.

**A.2** Audit and update `mpc_lyapunov/config.py` to consume `benchmark.pendulum_params`. Specifically:
- `max_torque: 6.0 → 0.75`
- `state_lower: [-1,-2] → [-12,-12]`
- `state_upper: [1,2] → [12,12]`
- `policy_depth: 3 → 4`, `policy_hidden: 64 → 8` (rename to `policy_width` for clarity)
- `lyap_depth: 3 → 4`, `lyap_hidden: 64 → [16,16,8]` (must allow per-layer widths; keep current scalar fallback for backwards compat)
- `lyap_R_rows: 4 → 3`, `lyap_eps: 1e-4 → 0.01`
- `kappa: 0.01 → 0.001` (single-step) ; expose `alpha` separately for multi-step
- `gamma: 0.95` ← keep, but add optional `sigma_weights` list to support CT-BaB-style aggregation as well
- Rename "rho" → keep, no change.

**A.3** Update `mpc_lyapunov/dynamics.py:InvertedPendulumDynamics.__init__` signature to *default* to `pendulum_params` values rather than baking in numbers. Implementation already matches — this is purely a defaults change.

**A.4** Add `leaky_relu` support to `mpc_lyapunov/nn.py:FFNet` (currently ReLU-only) so the Lyapunov network can match CT-BaB's `lyapunov_act`.

**A.5** Update `mpc_lyapunov/models.py:LyapunovNet` to mirror CT-BaB's `NeuralNetworkLyapunov`:
- `V_psd = ‖Q x‖_1` already implemented (correct).
- Confirm `R_rows=3`, `eps=0.01` consumed from config.
- Confirm V_nn residual structure `|φ(x) − φ(0)|` matches CT-BaB's NN form (CT-BaB uses `|φ(x) − φ(0)|`-style — confirm by reading `CT-BaB/models/lyapunov.py:NeuralNetworkLyapunov` before any code change).

**Deliverable of Phase A**: `mpc_lyapunov/` produces a forward pass mathematically aligned with the CT-BaB small-torque setup at `n_steps=1`. No new methods yet.

### Phase B — Method 1 driver (CT-BaB single-step, m = 1)

**B.1** Create `benchmark/method1_ctbab.py` — a thin Python wrapper that:
- Sets `PYTHONPATH` to include `../CT-BaB`, `../alpha-beta-CROWN/auto_LiRPA`.
- Invokes `CT-BaB/train.py --dir benchmark/runs/method1 --config CT-BaB/configs/pendulum_small_torque.yaml` (no edits to CT-BaB itself).
- After training, runs CT-BaB's evaluation to compute ROA size and dump a checkpoint + an `roa_grid.npz` containing the binary mask of certified states on a fixed (θ, θ̇) grid (resolution to match Phase C).

**B.2** Confirm via dry-run that CT-BaB's `evaluate.py` already exports a usable ROA grid; if not, add a small `--export_roa_grid` flag patch to CT-BaB (kept in a separate `benchmark/patches/` directory so the upstream repo stays clean).

**Deliverable of Phase B**: `benchmark/runs/method1/{checkpoint.pt, roa_grid.npz}`.

### Phase C — Method 2 driver (MPC chunked, this project, m = 3)

**C.1** Update `mpc_lyapunov/verifier.py:CTBaB_Wrapper.forward()` to support a verification-mode signature
```
[F_val, V_0, x_next_1, …, x_next_m]
```
matching CT-BaB's mstep convention (currently returns only `(F_val, V_0)`). This lets us reuse CT-BaB's BaB driver / verification yaml format with one-line config changes.

**C.2** Create `benchmark/method2_mpc_chunked.py` that:
- Loads `benchmark.pendulum_params` (same physics as method 1).
- Loads the `mpc_lyapunov` config aligned to small-torque (Phase A) with `horizon = 3`.
- Calls `mpc_lyapunov/train.py --horizon 3` to train $\pi^{\mathrm{MPC}}_\theta$ and $V_\phi$ jointly.
- Exports `roa_grid.npz` (Phase C.4).

**C.3** Block-wise execution (deployment / closed-loop trajectory simulation) — add a `block_wise_simulate(x0, n_blocks)` helper to `mpc_lyapunov/evaluate.py` that applies the full chunk for m=3 steps before re-querying the policy. This is the actual deployed dynamics; the ROA grid certifies positive invariance under exactly this map.

**C.4** ROA grid export — refactor `mpc_lyapunov/evaluate.py` so the binary mask `{x : V_φ(x) ≤ ρ ∧ F(x) < 0}` is computed on a fixed grid resolution (default 200×200 over ROI = [-12,12]² to match Phase B) and saved as `roa_grid.npz` with keys `theta`, `theta_dot`, `mask`, `V_grid`, `F_grid`.

**Deliverable of Phase C**: `benchmark/runs/method2/{checkpoint.pt, roa_grid.npz}`.

### Phase D — Overlay plot

**D.1** Create `benchmark/overlay_roa.py` that:
- Reads `roa_grid.npz` from each method's run directory.
- Plots two contours (or filled translucent regions) of the certified ROA boundary in the (θ, θ̇) plane, using a consistent color scheme (e.g., gray for CT-BaB m=1, blue for MPC-chunked m=3).
- Annotates each method's ROA *area* (computed from the grid mask × grid spacing).
- Saves a single PNG and PDF.

**D.2** A small companion text file `benchmark/runs/summary.json` tabulates, for each method:
- ROA area (radian² · (rad/s)²)
- Verified fraction of ROI
- α,β-CROWN wall-clock verification time
- Final $\overline{F}$ over the verified region
- m, γ, κ used

**Deliverable of Phase D**: `benchmark/runs/overlay_roa.{png,pdf}` and `summary.json`.

## 4. Repository-edit plan (file-level diff outline)

| File | Status | Change |
|---|---|---|
| `mpc_lyapunov/RESEARCH_FRAMEWORK.md` | edit | done — block-wise execution + self-review fixes |
| `mpc_lyapunov/config.py` | edit | swap to small-torque defaults; allow per-layer widths |
| `mpc_lyapunov/nn.py` | edit | add `leaky_relu` activation option |
| `mpc_lyapunov/models.py` | edit | match `NeuralNetworkLyapunov` (R_rows=3, eps=0.01, leaky_relu, [16,16,8]) |
| `mpc_lyapunov/dynamics.py` | edit | read defaults from `benchmark/pendulum_params.py` |
| `mpc_lyapunov/loss.py` | keep | already implements geometric-γ multi-step (P) |
| `mpc_lyapunov/verifier.py` | edit | extend verification-mode output to `[F_val, V_0, x_1, …, x_m]` |
| `mpc_lyapunov/evaluate.py` | edit | factor out `compute_roa_grid()` and `block_wise_simulate()`; keep current 3-panel plot |
| `mpc_lyapunov/train.py` | keep | already accepts `--horizon` |
| `mpc_lyapunov/benchmark/pendulum_params.py` | new | physics + ROI dataclass, single source of truth |
| `mpc_lyapunov/benchmark/method1_ctbab.py` | new | wrapper invoking CT-BaB single-step |
| `mpc_lyapunov/benchmark/method2_mpc_chunked.py` | new | wrapper invoking our train.py at m=3 |
| `mpc_lyapunov/benchmark/overlay_roa.py` | new | reads two roa_grid.npz, plots overlay |
| `mpc_lyapunov/benchmark/README.md` | new | exact reproduction commands |
| `mpc_lyapunov/benchmark/patches/*.yaml` | new (if needed) | minimal CT-BaB driver patches, kept out of upstream |
| `CT-BaB/` | unchanged | no upstream edits; only configs and driver scripts on our side |
| `Generalized_Policy_Stability/` | unchanged | not benchmarked (different env conventions); referenced in framework as theoretical motivation only |

## 5. Reproduction recipe (for the README)

```
# environment
conda activate GenLyap_CROWN
export PYTHONPATH=/home/sotaro/Desktop/research/alpha-beta-CROWN/auto_LiRPA

# method 1 — CT-BaB single-step
python -m mpc_lyapunov.benchmark.method1_ctbab

# method 2 — MPC chunked (this work) at m=3
python -m mpc_lyapunov.benchmark.method2_mpc_chunked --horizon 3

# overlay plot + summary
python -m mpc_lyapunov.benchmark.overlay_roa
```

## 6. Acceptance criteria for the benchmark

The benchmark is considered successful (i.e., supports H2 with m = 3) iff:

1. Both methods produce `roa_grid.npz` on the same (θ, θ̇) grid resolution and ROI.
2. The overlay plot renders with two distinct, non-trivial certified regions.
3. `summary.json` lists ROA area for each method, with method 2 (MPC chunked, m = 3) strictly larger than method 1 (CT-BaB, m = 1).
4. For method 2, $\overline{F}$ remains finite and negative over the certified region.

## 7. Risks and mitigations

| Risk | Mitigation |
|---|---|
| Lyapunov NN structure of `mpc_lyapunov/models.py` differs subtly from `CT-BaB/models/lyapunov.py:NeuralNetworkLyapunov` (e.g., different residual normalization) | **Phase A.5 first reads CT-BaB's `lyapunov.py` and aligns exactly before any training** |
| `auto_LiRPA` version drift between CT-BaB and `mpc_lyapunov` | both already pin to same `alpha-beta-CROWN/auto_LiRPA` source on PYTHONPATH; verified via project user_research_profile memory |
| Training instability at m = 3 | run with current empirical + verified + ρ-coverage loss combo from `mpc_lyapunov/train.py`; if unstable, anneal verified-loss weight as in CT-BaB |
| ROA grids on different resolutions give misleading overlays | enforce single grid spec in `benchmark/pendulum_params.py:ROA_GRID` (200×200 over [-12,12]²) |
| α,β-CROWN runs out of memory on chunked m = 3 graph | first run with `--bound_method=CROWN` (no β-CROWN); only escalate to full BaB if needed for the certified region to be non-trivial |

## 8. What is *not* in scope of this plan

- The autoregressive multi-step Lyapunov method (Long et al. 2025 / CT-BaB `pendulum_small_torque_mstep.yaml`). It is referenced in `RESEARCH_FRAMEWORK.md` as theoretical motivation only.
- Horizons other than m = 3 for the chunked method.
- Output-feedback variants (`pendulum_output_feedback`, `quadrotor2d_output_feedback`).
- Larger systems (cartpole, PVTOL, quadrotor2d).
- Disturbance-robust extensions or terminal-set MPC theory.
- A separate write-up paper (this is project-internal validation, not paper-ready).

## 9. Approval gate

Before any code is written: confirm that
1. Two-method, m = 3 scope above matches your intent.
2. Locked physics parameters in §1 are the right ground truth (small-torque: max_u=0.75, ROI [-12, 12]², m=0.15, l=0.5, β=0.1, g=9.81, dt=0.05, Explicit Euler).
3. The overlay-ROA plot (CT-BaB m = 1 vs. MPC chunked m = 3) is the agreed adjudication artifact.
4. The repository-edit plan (§4) is acceptable, in particular leaving CT-BaB upstream untouched.

Once approved, execution proceeds Phase A → B → C → D in that order, with checkpoints reviewed after each phase.
