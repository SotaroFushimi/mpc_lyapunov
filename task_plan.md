# Task Plan: mpc_lyapunov — Block-wise MPC Lyapunov + Two-method ROA Benchmark (m = 3)

## Goal
Land a tight, finalized theoretical framework reflecting the m-step open-loop block-wise execution decision, then produce an implementation plan for a head-to-head ROA comparison of CT-BaB (m=1) vs. MPC-style chunked Lyapunov (m=3) on the small-torque inverted pendulum, with consistent dynamics across both methods.

## Phases
- [x] Phase 0: Confirm theoretical consensus (block-wise execution, (P) on chunk rollout)
- [x] Phase 1: Finalize RESEARCH_FRAMEWORK.md (revised §2.1–§2.5, §4.1, §4.2, §4.3, §4.5, §5, §7; addressed self-review issues a–h)
- [x] Phase 2: Repository analysis — extracted pendulum params (small-torque max_u=0.75, dt=0.05, ROI [-12,12]²), confirmed Method 2 = `pendulum_small_torque_mstep.yaml` already in CT-BaB
- [x] Phase 3: Wrote IMPLEMENTATION_PLAN.md — four-phase build for two-method benchmark at m = 3 (A: shared benchmark + Lyap/controller alignment, B: CT-BaB single-step driver, C: MPC-chunked driver at m=3, D: overlay plot)
- [ ] Phase 4: User review of IMPLEMENTATION_PLAN.md; address §9 approval-gate questions
- [x] Phase 5.A: Shared benchmark + config alignment with CT-BaB small-torque (config.py, nn.py list-of-widths, models.py defaults, benchmark/pendulum_params.py with yaml-drift check). Smoke test PASSED.
- [x] Phase 5.B: CT-BaB single-step driver — `benchmark/method1_ctbab.py` wraps CT-BaB train.py via subprocess + ROA grid export (CPU-side model reconstruction smoke PASSED).
- [x] Phase 5.C: MPC chunked m=3 driver — `benchmark/method2_mpc_chunked.py` (in-process train) + `verifier.py` extended with `emit_trajectory` flag for the `[F_val, V_0, x_1..x_m]` signature. CPU end-to-end smoke (1 epoch random-init train + roa_grid export) PASSED.
- [x] Phase 5.D: `benchmark/overlay_roa.py` reads two `roa_grid.npz`, plots overlay, writes `summary.json` with `h2_satisfied` flag. Smoke run PASSED on random-init grids.
- [x] Phase 5.E: `benchmark/README.md` with reproduction recipe.
- [ ] Phase 6 (GPU required): launch the actual training runs and produce the production overlay figure adjudicating H2 / H3. **BLOCKED on GPU availability** — NVIDIA driver not communicating in current session (NVML init failure). User must launch the three commands in `benchmark/README.md` from a GPU-enabled environment.

## Key Questions
1. What are the exact small-torque pendulum parameters used in CT-BaB's `pendulum_small_torque.yaml`? — to be locked as the ground-truth params for both methods
2. Does Long et al.'s Generalized_Policy_Stability use Gym Pendulum-v1 conventions (different state encoding, reward, torque) or a custom physics model? If different, what is the minimal change to align it with CT-BaB params?
3. CT-BaB has both `pendulum_small_torque.yaml` and `pendulum_small_torque_mstep.yaml` — what does the `mstep` variant do, and does it correspond to "autoregressive multi-step" already?
4. What is the canonical ROI (region-of-interest) used as the verification domain in CT-BaB for small-torque pendulum? — to set the comparison region
5. How does CT-BaB plot ROA in its evaluation pipeline? — to keep the overlay plot consistent
6. Lyapunov function structure: CT-BaB uses `V = ||Qx||_∞`-style or quadratic + NN residual? Does our mpc_lyapunov LyapunovNet match CT-BaB or Long et al.?

## Decisions Made
- Block-wise open-loop execution: deploy the full chunk (u_0, ..., u_{m-1}) for m steps, then replan at x_m. Verifies (P) on the chunk rollout, which then directly proves stability of the m-step-discretized closed-loop dynamics
- Two methods compared: CT-BaB (m=1) and MPC-style chunked (m=3, policy NN once + dynamics 3 times open-loop)
- Autoregressive multi-step Lyapunov (Long et al. / CT-BaB mstep) is *not* implemented in this benchmark; cited in RESEARCH_FRAMEWORK.md as theoretical motivation only
- Both methods share the *same* pendulum dynamics, *same* ROI, *same* (or matched-capacity) Lyapunov network, *same* verifier backend (auto_LiRPA / α,β-CROWN)
- Plot deliverable: single figure overlaying the two certified ROAs

## Errors Encountered
- (none yet)

## Status
**Currently in Phase 1** — revising RESEARCH_FRAMEWORK.md to reflect block-wise execution decision and addressing self-review issues
