# Taylor Implementation Progress

Plan: [PLAN_TAYLOR.md](PLAN_TAYLOR.md)
Status: in-progress

## Tasks
- [x] T1  progress log init
- [x] T2  dynamics: Taylor step + tests
- [x] T3  dynamics: rollout Taylor option + tests
- [x] T4  config: Taylor + sigma_trainable knobs
- [x] T5  wrapper: Taylor forward + x_1_true override + tests
- [x] T6  wrapper: sigma_trainable + sigma property + tests
- [x] T7  train: optimizer param-group + freeze schedule
- [x] T8  CLI flags (train.py + method2p_recedinghorizon.py + supervise_method2p_bab.py)
- [x] T9  Smoke: m=3 Taylor vs analytic CROWN bound parity

## Notes
- 2026-05-11: Plan finalized in PLAN_TAYLOR.md. Subagent-driven execution.
- Design decisions:
  - sigma uses m-element convention (sigma_0 = 1 implicit), preserving backwards-compat with existing `sigma_weights=[0.3, 1.5, 1.2]`.
  - Production wrapper is `RecedingU_Wrapper` (block-mode `CTBaB_Wrapper` is Phase 2).
  - K=1 ROI containment and chunk2 anchor MUST use analytic `x_1_true = step(x_t, u_0)` regardless of `use_taylor`. Soundness requirement from spec §2.4.
  - Phase 1 implements `taylor_anchor in {"x_t", "per_step"}`. `"per_step_predicted"` deferred to Phase 2.

## Phase 2 (out of scope this round)
- `taylor_anchor="per_step_predicted"`
- Anchor sweep / ablation
- m sweep benchmark (m=3,5,10,15,20) and ROA evaluation CSV
- Pattern B comparison run against `runs/method4_V2_uwide` baseline
- Port to `CTBaB_Wrapper` (block mode)

## Phase 1 complete
- Taylor step + rollout + wrapper + sigma_trainable wired end-to-end.
- 46 tests across 4 suites pass (test_taylor_dynamics, test_taylor_wrapper,
  test_receding_wrapper, test_receding_loss).
- Smoke parity benchmark green (Taylor F_ub ≥ analytic F_ub on tight boxes).
- CUDA training launch (m=3 Taylor Pattern A) RUNNING at
  `runs/method5_V2_uwide_taylor_A/` since 2026-05-12 ~00:00 PDT (8500-epoch
  cap, saturation eligible from epoch 1500).
- m sweep (m=3,5,10,15,20) and Pattern B comparison are Phase 2.

### Late-Phase-1 fix
`dynamics.rollout` dispatches to analytic `step()` whenever
`x == x_anchor` (k=0 under 'x_t' anchor, all k under 'per_step'). Without
this, auto_LiRPA's CROWN backward pass collapses `BoundSub(x, x_anchor)`
to a size-1 bound and crashes with `RuntimeError: shape '[256, 1]' is
invalid for input of size 1` on CUDA at batch=256 (CPU smoke tests at
smaller batches slipped past). Math: Taylor at `x = x_anchor` is exactly
the analytic step, so the dispatch is semantically a no-op. The genuine
wrap-suppression benefit lives at k>=1 under 'x_t' where current_x has
drifted from x_0.
