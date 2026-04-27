# Plan — receding-U with CT-BaB-style verified loss + training-time BaB

> Phase 0 deliverable: shared understanding of CT-BaB's loss / BaB structure
> before we touch any code in `mpc_lyapunov/`. This document is a reading log
> + porting design. Each section ends with the exact files we will modify and
> the small set of changes.

---

## 0. Why we are doing this (the gap)

The current `runs/method2p_recedingU/` checkpoint claims `area = 556.04` over
`{V ≤ ρ=1.0}`, but **{V ≤ ρ} ⊋ ROI** (border min V = 0.12). We never
verified that closed-loop trajectories starting in this sublevel set stay in
the ROI — `RecedingU_Wrapper.forward` only returns `(F, V_0)`. CT-BaB's M1
gets around this by certifying both **F < 0** and **next-state-in-ROI** in
the same CROWN bound, plus a training-time BaB that splits unsafe sub-boxes.

Plan: port CT-BaB's three-piece loss (empirical / verified / rho) and its
domain-splitting infrastructure (`dataset.py` + `split.py`) into
`mpc_lyapunov/`, then extend the receding-U graph with the same boundary
checks, then add a multi-step **chunk-consistency** loss that exploits the
fact our policy is queried twice per F-graph.

---

## 1. CT-BaB anatomy: loss, bound, BaB (line-level read)

### 1.1 Wrapper output contract — `CT-BaB/models/control.py`

For `n_steps == 1`:

```
y = ModelControl.forward(x)
y[:, 0]   = -V(x)                          # negative because the loss flips sign
y[:, 1]   = V(x_next) - (1-κ) V(x)         # F<0 violation (want ≤ 0)
y[:, 2:2+x_dim] = ReLU(state_lower - x_next)   # ROI lower-edge violation
y[:, 2+x_dim:2+2*x_dim] = ReLU(x_next - state_upper)  # ROI upper-edge violation
```

Total width = `1 + 1 + 2*x_dim = 1 + adv_dim`. For pendulum: `1 + (1+4) = 6`.

For `n_steps == m` (autoregressive), the violation block is replicated
per-step: `1 + n_steps*(1 + 2*x_dim)`.

**Key**: every non-zero column is something CROWN must upper-bound, and the
loss penalizes the bound directly.

### 1.2 Loss — `models/loss.py:LyapunovLoss`

Three modes, one class. Caller passes a string `loss_term`.

#### 1.2.1 `_get_rho_loss(y)` (line 44)

```python
lyapunov_x = -y[:, 0]                         # = V(x)
inside = lyapunov_x <= self.rho               # is x in {V≤ρ}?
rho_violation = F.relu(lyapunov_x - self.rho) # how far V exceeds ρ
if inside.float().mean() >= self.rho_ratio:
    loss_rho = 0
else:
    sorted_rho_violation = sort(rho_violation)
    n = int(N * rho_ratio)
    loss_rho = sorted_rho_violation[:n].mean()  # smallest n violations
```

- Sample x **uniformly** from a "rho_size × ROI" hyperbox (centered on origin).
- Goal: **at least `rho_ratio` (default 0.8) of these uniform samples have
  V ≤ ρ**, and conversely keeps ρ from collapsing too small.
- The "smallest n violations" trick: penalize the points closest to the rho
  surface, ignore points deep outside ρ. This is what shapes the ρ contour.

#### 1.2.2 `_get_empirical_loss(y)` — adversarial PGD outputs (line 59)

`y` here is `(B, M, adv_dim)` where M is the PGD restart × step count
of attack mappings. Last dim is the same `[V; F; ROI vio]` as 1.1 but
applied to PGD-found adversarial points.

```python
inside           = lyapunov_x <= rho                   # in sublevel set
violation_V      = ReLU(F + margin*scale) / scale      # F decrease violation
violation_next   = ReLU(violation[:, 1:]).sum(-1)      # cumulative ROI exit
next_in          = violation_next <= 0                 # x_next stays in ROI
violation_V      = where(next_in,                      # if next stays, just F
                         violation_V,
                         max(violation_V, ρ - V))      # else: punish to V > ρ
loss = inside * (violation_V + violation_next)
```

**Invariant message**: "if you violate ROI containment at this point, then we
require V(x) > ρ here so the point is not in the certified set in the first
place." This is exactly the trick that prevents sublevel set from leaking.

#### 1.2.3 `_get_verified_loss(y, y_M)` — CROWN ub outputs (line 93)

Same logic as empirical, but:
- `y` is the **CROWN upper bound** `ub` (worst-case over the input box).
- `y_M` is the **value at the box midpoint** `output_M = model(x_M)`,
  used to normalize the F decrease so margin scales by V(midpoint).

Result: a single scalar that the optimizer can backprop through, and it
penalizes *the worst-case violations across the whole box*.

### 1.3 PGD attacker — `attack.py:PGD`

- Constructs adversarial perturbations of the box `(x_L, x_U)` using the loss
  signal from 1.2.2. Multiple restarts, fixed step count.
- Output: `x_adv` of shape `(B*restarts*adv_dim, x_dim)`. The `adv_dim` axis
  exists so that PGD finds adversaries **separately for each output column**
  (each violation channel gets its own gradient direction).

### 1.4 train_step — `train.py:67-199`

```
1.   ret_rho = get_rho_loss(model, loss_func, x_L)
2.   x_M = (x_L+x_U)/2; x = BoundedTensor(x_M, ε=(x_L,x_U))
3.   output_M = model(x)                          # forward at midpoint
     ub, _ = get_bounds(model)                    # CROWN upper bound on box
4.   ret_verified = loss_func("verified", y=ub, y_M=output_M)
5.   x_adv = attacker.attack(x_L, x_U)            # PGD
     output_adv = model(x_adv)
     ret_empirical = loss_func("empirical", y=output_adv)
6.   loss = w_v * ret_verified["loss"][in_v].mean()
          + w_e * ret_empirical["loss"][in_e].mean()
          + ρ_w * ret_rho["loss"]
7.   loss.backward(); opt.step()
```

Three loss channels: PGD-empirical (cheap, finds local maxima), CROWN-verified
(certified, drives the actual guarantee), ρ-regularizer (controls the size of
the sublevel set). Each contributes additively.

### 1.5 Training-time BaB — `dataset.py:TensorStorage` + `split.py:input_split`

**Idea**: instead of sampling random points each step, maintain a *list of
sub-boxes* covering the ROI. After each batch:

1. Compute verified violations on the batch's boxes.
2. Mark boxes whose certified loss is large as "unsafe".
3. For each unsafe box, decide which axis to split (`get_branching_decision`):
   try splitting along each axis, see which split gives the smallest sum of
   the two children's CROWN losses, pick that axis.
4. Replace the unsafe box with two children (`bf_split` halves along the
   chosen axis).
5. Append the children back into the dataset.

Effect: the dataset adapts. Easy regions stay coarse (one big box covers
most of the safe interior), hard regions get split exponentially fine.
By the end of training, you have CROWN bounds tight enough to certify F<0
and next-in-ROI even on tiny corner boxes near the equilibrium / ρ-surface.

`split.py` has 3 useful entry points:
- `bf_split`: brute-force enumeration of all possible single-axis splits
  (used to score axes).
- `split_with_decision`: actually do the split given a chosen axis.
- `get_branching_decision`: pick the best axis using either `loss` or
  `violation_sum` as the criterion (`args.split_loss`).

**Knob**: `split_max_bf_domains` caps how many domains you brute-force-score
per epoch — above that, fall back to the naive "split widest axis" rule.

---

## 2. M2′ porting plan (what changes, what doesn't)

### 2.1 What stays the same

- `loss.py:RecedingHorizonULoss._compute_U / _compute_F` — pure math, no need
  to touch.
- `verifier.py:RecedingU_Wrapper._unroll_chunk / _U_from_states` — same.
- `benchmark/method2p_recedinghorizon.py` driver — only its internal
  `cfg.mode` call changes.
- All existing tests in `mpc_lyapunov/tests/`.

### 2.2 What changes

#### 2.2.1 `verifier.py:RecedingU_Wrapper.forward` — output shape extension

Old (current): returns `(B, 2)` = `[F, V_0]`.

New: returns `(B, 1 + 1 + 2*x_dim*K)` where K is the number of intermediate
states whose ROI containment we want to certify.

For receding-U with horizon m=3, intermediate states are
`x_1, x_2, x_3, x'_2, x'_3, x'_4` (6 states; the chunk1 and chunk2 unrolls).
We will certify ROI containment for **all 6**:

```
out columns (B, 1 + 1 + 2*2*6 = 26):
  0     : -V_0   (CT-BaB sign convention)
  1     : F = U_{t+1} - (1-κ) U_t
  2..3  : ReLU(state_lower - x_1)
  4..5  : ReLU(x_1 - state_upper)
  6..7  : ReLU(state_lower - x_2)
  ...
  22..25: ReLU(state_lower - x'_4), ReLU(x'_4 - state_upper)
```

Adjust `n_steps` parameter on `LyapunovLoss` to `K = 6` so `adv_dim` =
`1 + 2*x_dim*K = 1 + 24`. (Or alternatively, only certify the deployment
state `x_1` to keep K=1 — discuss in §4 trade-offs.)

#### 2.2.2 `loss.py` — adopt CT-BaB three-mode pattern

- Keep `MultiStepLyapunovLoss` (block mode).
- Replace `RecedingHorizonULoss` with `RecedingHorizonULossV2` that follows
  CT-BaB's three-mode interface:
  - `forward(loss_term="empirical", y=...)` for PGD outputs
  - `forward(loss_term="verified", y=ub, y_M=...)` for CROWN ub
  - `forward(loss_term="rho", y=...)` for ρ-loss
- Use the receding-U-specific decrease formula `F = U_{t+1} - (1-κ) U_t` in
  place of the per-step `V_k - (1-κ) V_0`.
- Apply the `next_in` punishment trick from CT-BaB.

#### 2.2.3 New: `mpc_lyapunov/dataset.py` (port CT-BaB's `TensorStorage`)

- Strip CT-BaB's `dataset.py` to the minimum we use: `prepare_dataset`,
  `get_data_loader`, `add_split`. Drop the output-feedback + observer paths.
- Place at `mpc_lyapunov/dataset.py`. ~150 LOC after cuts.

#### 2.2.4 New: `mpc_lyapunov/split.py`

- Direct copy of `CT-BaB/split.py` (122 LOC) with one import fix
  (`bound_utils` → `mpc_lyapunov.bound_utils` or absorbed inline).

#### 2.2.5 `train.py` — restructure to match CT-BaB train_step

- Replace the existing single-pass train function with the CT-BaB-style
  `train_step(model, model_ori, attacker, x_L, x_U, ...)`.
- Add the BaB outer loop: after each epoch, call `input_split` on unsafe
  domains.
- Preserve the existing `mode = "receding"` dispatch — when receding, use
  the new verified/empirical/rho loss; when block, fall back to the existing
  loss for backward compat.

#### 2.2.6 `attack.py` — replace with CT-BaB's `PGD`

The current `mpc_lyapunov/attack.py` is simpler. Either:
- Replace it wholesale with CT-BaB's PGD class (~80 LOC), or
- Wrap CT-BaB's by importing as a sibling.

#### 2.2.7 `config.py` — add CT-BaB knobs

```python
# CT-BaB-style training knobs (only used when mode='receding')
rho_size: float = 1.0          # uniform sampling box for rho_loss
rho_penalty: float = 1.0
rho_ratio: float = 0.8         # required fraction of samples with V ≤ ρ
margin: float = 1e-4           # F-decrease soft margin
loss_verified_weight: float = 1.0
loss_empirical_weight: float = 1.0
pgd_alpha: float = 0.1
pgd_steps: int = 20
pgd_restarts: int = 1
# BaB
split_max_bf_domains: int = 256
split_batch_size: Optional[int] = None
split_loss: str = "loss"       # 'loss' | 'violation'
unsafe_threshold: float = 0.0  # mark domain unsafe if max viol > this
```

### 2.3 Multi-step chunk-consistency loss (the new term)

Output extension to `RecedingU_Wrapper.forward`: append columns

```
Δu_1 = u_chunk1[1] - u_chunk2[0]   # (B, action_dim)
Δu_2 = u_chunk1[2] - u_chunk2[1]
```

Total: `2 * action_dim` extra columns.

Loss (added to verified + empirical):

```
loss_consist = w_consist * mean( ReLU(|Δu_k|) - eps_consist )_+
```

where `eps_consist` is a tolerance (e.g. 0.05·max_torque) and `w_consist` is
small (default 0.1). This nudges the chunk policy toward "the future actions
it commits to should match the actions it would issue if asked again next
step", but the tolerance keeps it from collapsing chunked → autoregressive
exactly. **Optional gate**: turn off (`w_consist=0`) for the H2 baseline so
we can measure its effect by ablation.

---

## 3. File map (this plan)

| File | Action | Size | Risk |
|---|---|---|---|
| `mpc_lyapunov/loss.py` | Edit: replace `RecedingHorizonULoss` with V2 | +150 LOC | medium — math change |
| `mpc_lyapunov/verifier.py` | Edit: extend `RecedingU_Wrapper.forward` output | +60 LOC | medium — auto_LiRPA tracing must still work |
| `mpc_lyapunov/dataset.py` | New: port from CT-BaB | 150 LOC | low |
| `mpc_lyapunov/split.py` | New: copy from CT-BaB | 130 LOC | low |
| `mpc_lyapunov/bound_utils.py` | New: extract `get_bounds` and `get_verified_result` | 60 LOC | low |
| `mpc_lyapunov/attack.py` | Replace with CT-BaB PGD | 80 LOC | low |
| `mpc_lyapunov/train.py` | Edit: restructure to CT-BaB-style train_step + BaB loop | +200 LOC | high — main loop |
| `mpc_lyapunov/config.py` | Edit: add CT-BaB knobs | +20 LOC | none |
| `mpc_lyapunov/benchmark/method2p_recedinghorizon.py` | Edit: pass new knobs | +5 LOC | none |
| `mpc_lyapunov/tests/test_receding_loss.py` | Edit: V2 contract | regenerate | medium |
| `mpc_lyapunov/tests/test_receding_wrapper.py` | Edit: 26-col output | regenerate | medium |
| `mpc_lyapunov/tests/test_bab_smoke.py` | New: 1-epoch BaB smoke test | 80 LOC | low |

Total: ~1k LOC change in mpc_lyapunov, of which ~400 LOC is direct copy
from CT-BaB.

---

## 4. Tasks (incremental, with review gates)

Each task ends with a **review gate**: stop, summarize what changed, hand
back to user. Don't proceed until acknowledged.

### Task 1: Wrapper output extension (no loss change yet)

- Extend `RecedingU_Wrapper.forward` to emit the 26-column output.
- Update existing tests that assume `(B,2)`.
- Add a unit test that the first two columns reproduce the old `(F, V_0)`
  values (so the math is unchanged).

**Review gate**: confirm the auto_LiRPA tracing still works for the larger
output, and that block-mode tests still pass.

### Task 2: Port CT-BaB `LyapunovLoss` as `RecedingHorizonULossV2`

- Three modes (empirical / verified / rho). Same `next_in` punishment.
- Adjusted F formula: `F = U_{t+1} - (1-κ) U_t` (not `V_next - (1-κ) V_0`).
- The `_compute_F` and `_compute_U` helpers from V1 still work — wrap them.

**Review gate**: unit tests for each mode on hand-crafted inputs (similar to
existing `test_receding_loss.py`).

### Task 3: Port `dataset.py` + `split.py` + `bound_utils.py`

- Direct ports with import fixes only.
- Smoke test: `prepare_dataset(args)` returns a non-empty `TensorStorage`,
  `bf_split` produces valid sub-boxes, etc.

**Review gate**: standalone test in `tests/test_dataset.py` and
`tests/test_split.py` (no model, just shapes).

### Task 4: Restructure `train.py` to CT-BaB-style train_step

- Replace existing inner loop. Plumb `mode = "receding"` to use V2 loss.
- Keep `mode = "block"` working with the old loss (backward compat for the
  previous σ/geom runs, which we still want to be able to reproduce).

**Review gate**: 5-epoch smoke run on `mode=receding`, no NaN, both verified
and empirical loss decrease.

### Task 5: BaB integration

- Add the `input_split` call after each epoch in `train.py`.
- Add `unsafe_threshold` gate (only split when violations exceed threshold).
- Logging: dataset size over time.

**Review gate**: 50-epoch smoke run; show dataset growth curve and verified
loss curve. Verify ratio of verified-safe/inside increases.

### Task 6: Add chunk-consistency loss term

- Extend wrapper output by 2*action_dim columns.
- Add `loss_consist` to total loss with default weight 0.1 (configurable).
- Add an ablation flag: `w_consist=0.0` reproduces Task 5 result exactly.

**Review gate**: 100-epoch run with `w_consist ∈ {0, 0.1, 0.5}`; report
verified-safe trajectory vs ablation, and the final |Δu| histogram.

### Task 7: Production 8500-epoch run + ROA export + overlay

- Use the best `w_consist` from Task 6.
- New `runs/method2p_bab/` directory.
- Re-export `roa_grid.npz` and re-run `overlay_roa.py`.

**Review gate**: final overlay figure + summary.json with both old (no-BaB)
and new (BaB) M2′ entries.

---

## 5. Trade-offs and open questions

### 5.1 K = 1 vs K = 6 (which intermediate states do we certify in ROI?)

- **K=1**: only certify `x_1 = φ(x_t)` stays in ROI — what's actually needed
  for one-step receding-horizon invariance. Cheaper bound, smaller ROA.
- **K=6**: certify all unrolled states in ROI — what (P′) literally requires
  if we interpret U as a Lyapunov for a horizon-3 cost. Tighter guarantee.

**Recommendation**: K=1 for the headline run. The extra 5 columns make CROWN
slack worse without changing the certificate semantics. We can add K=6 as
a robustness ablation later.

### 5.2 Consistency loss tolerance `eps_consist`

- Too small → chunked policy collapses to autoregressive, kills the
  scientific story.
- Too large → no effect, contributes nothing.
- Suggested sweep: `eps_consist ∈ {0.025, 0.05, 0.1} * max_torque`.

### 5.3 BaB dataset growth budget

- CT-BaB grows the dataset to ~10x initial size by epoch 8500.
- We'd cap `len(dataset) ≤ 8 * batch_size_initial` to keep epoch wall-time
  bounded.

### 5.4 Backward compat with existing M2′ runs

- `method2p_recedingU` (no-BaB run) stays in place as the **before** baseline.
- New run goes to `runs/method2p_bab/`. Overlay shows three: M1, M2′(old),
  M2′(BaB).
- The PLAN_RECEDING_U.md results are not invalidated — they become the
  ablation showing what BaB buys us.

---

## 6. What I will NOT do in this plan

- Touch `CT-BaB/` itself. The plan is one-way: borrow code into mpc_lyapunov.
- Run α,β-CROWN post-training BaB sweep. That's a separate verification
  step (current `runs/method1/` has it for M1; we'd repeat it for the new M2′
  in a follow-up).
- Change the ROI or the physics. Same `pendulum_small_torque` parameters.
- Add output-feedback. State-feedback only.

---

## 7. Open user-decision points before Task 1

1. **K = 1 or K = 6** for ROI containment certification (§5.1)?
   _Suggested: K=1._
2. **Default `w_consist`** for first run (§5.2)?
   _Suggested: 0.1 with `eps_consist = 0.05 * max_torque = 0.0375`._
3. **Existing `attack.py` replace or keep**? CT-BaB's PGD has output-channel
   adversaries (`adv_dim` axis), the current one doesn't.
   _Suggested: replace, since the verified loss now has multiple output
   columns that need separate adversarial directions._
4. **Sub-task isolation**: each task as a separate commit? Or one big commit
   per phase?
   _Suggested: one commit per task, so reviews are bounded._

When you've answered (or said "your call"), I start Task 1.
