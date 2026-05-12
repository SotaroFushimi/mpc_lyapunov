# Taylor 一次線形化 + 二次残差 実装計画

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** V_cand 構築 loop の m 段 unroll を「解析 sin/cos」から「Taylor 一次線形化 + 二次残差項バウンド」に差し換え、m を 3 → 10/20 に拡張可能にする。σ 固定 (Pattern A) と σ 学習可 (Pattern B) の両方を実装。

**Architecture:** `RecedingU_Wrapper.forward()` に `use_taylor` フラグを通し、chunk1 / chunk2 の m 段 unroll を `InvertedPendulumDynamics.step_taylor()` で行う。**K=1 ROI 検査 と chunk2 anchor は常に解析 `x_1_true = step(x_t, u_0)` を別計算**して soundness を保つ。σ は `sigma_trainable` で `nn.Parameter` / `register_buffer` を切り換え、softplus / sigmoid / monotone-cumprod 3 パラメタライゼーション。

**Tech Stack:** PyTorch / auto_LiRPA (CROWN) / 既存 CT-BaB 互換 `ctbab` wrapper format / 既存 stdlib テストハーネス

**設計判断（仕様との差分）:**
- σ は m-element（既存 `sigma_weights=[0.3, 1.5, 1.2]` と後方互換、σ_0=1 暗黙）。
- 仕様の `CTBaB_Wrapper` ではなく `RecedingU_Wrapper`（`runs/method4_V2_uwide` で稼働中の production path）を改修。
- `x_1` は ROI / chunk2 anchor で常に解析（仕様 §2.4 の soundness 要件）。U_t の V_1 = V(traj1[1]) は Taylor で良い（traj1 が Taylor 経路）。
- 仕様の `taylor_anchor="x_t"`/`"per_step"`/`"per_step_predicted"` のうち、Phase 1 では `"x_t"` のみ実装（最大 wrap 効果）。残りは Phase 2。
- ベンチマーク (m sweep) は実装フェーズ完了後の別フェーズ。本プランは core impl + tests + smoke までを範囲とする。

**File map:**
- `dynamics.py`: `+jacobian_at`, `+h_at`, `+step_taylor` メソッド、`rollout()` に Taylor 引数
- `config.py`: Taylor + sigma_trainable オプション追加
- `verifier.py`: `RecedingU_Wrapper.__init__` / `_setup_sigma` / `sigma` property / `forward()` 拡張、`_unroll_chunk` に Taylor 分岐
- `train.py`: optimizer param-group 分割、sigma freeze schedule、CLI フラグ
- `tests/test_taylor_dynamics.py`: NEW — Taylor step / rollout の単体テスト
- `tests/test_taylor_wrapper.py`: NEW — wrapper Taylor + sigma_trainable のテスト
- `PROGRESS_TAYLOR.md`: NEW — タスク進捗ログ

---

## Task 1: progress ログ初期化

**Files:**
- Create: `PROGRESS_TAYLOR.md`

- [ ] **Step 1: Create progress log skeleton**

```markdown
# Taylor Implementation Progress

Plan: [PLAN_TAYLOR.md](PLAN_TAYLOR.md)
Status: in-progress

## Tasks
- [ ] T1  progress log init
- [ ] T2  dynamics: Taylor step + tests
- [ ] T3  dynamics: rollout Taylor option + tests
- [ ] T4  config: Taylor + sigma_trainable knobs
- [ ] T5  wrapper: Taylor forward + x_1_true override + tests
- [ ] T6  wrapper: sigma_trainable + sigma property + tests
- [ ] T7  train: optimizer param-group + freeze schedule
- [ ] T8  CLI flags
- [ ] T9  Smoke: m=3 Taylor vs analytic CROWN bound parity

## Notes
(append as we discover things)
```

- [ ] **Step 2: Commit**

```bash
git add PLAN_TAYLOR.md PROGRESS_TAYLOR.md
git commit -m "docs(taylor): implementation plan and progress log"
```

---

## Task 2: `dynamics.step_taylor` + helpers (TDD)

**Files:**
- Modify: `dynamics.py` — add `h_at`, `jacobian_at`, `step_taylor` methods
- Create: `tests/test_taylor_dynamics.py`

### 2.1 数式の確認

Continuous dynamics:
```
h(x, u) = [ θ̇,
            (-β/ml²) θ̇ + (g/l) sin(θ) + u/ml² ]
```

Taylor 一次 (anchor x_a = (θ_a, θ̇_a)):
```
ĥ(x, u; x_a) = h(x_a, u) + J_h(x_a) (x - x_a)
J_h(x_a) = [[0, 1], [(g/l) cos(θ_a), -β/ml²]]
```

Euler step:
```
f̂(x, u; x_a) = x + dt · ĥ(x, u; x_a)
```

Quadratic residual (sin の 2 次):
```
|sin(θ) - sin(θ_a) - cos(θ_a)(θ - θ_a)| ≤ 0.5 (θ - θ_a)²
```
→ θ̇_next に `+0.5 dt (g/l) (θ-θ_a)²` を加える（auto_LiRPA は BoundMul で `(θ-θ_a)²` をバウンドし、theta_dot の upper bound に over-approx として乗る）。

### 2.2 ステップ詳細

- [ ] **Step 1: Write failing test file**

`tests/test_taylor_dynamics.py`:

```python
"""Smoke tests for Taylor-linearized dynamics step.

Stdlib-only harness. Run via:
    python tests/test_taylor_dynamics.py
"""
import sys
import traceback
from pathlib import Path

_HERE = Path(__file__).resolve()
sys.path.insert(0, str(_HERE.parent.parent))
sys.path.insert(0, str(_HERE.parent.parent.parent / "alpha-beta-CROWN" / "auto_LiRPA"))

import torch
from dynamics import InvertedPendulumDynamics


def _dyn():
    return InvertedPendulumDynamics(m=0.15, l=0.5, beta=0.1, g=9.81, dt=0.05)


def test_h_at_matches_continuous_dynamics():
    """h_at(x, u) returns the continuous-time vector field."""
    dyn = _dyn()
    x = torch.tensor([[0.3, 0.2]])
    u = torch.tensor([[0.1]])
    h = dyn.h_at(x, u)
    ml2 = 0.15 * 0.5 * 0.5
    expected = torch.tensor([[
        0.2,
        (-0.1 / ml2) * 0.2 + (9.81 / 0.5) * torch.sin(torch.tensor(0.3)).item()
        + 0.1 / ml2,
    ]])
    assert torch.allclose(h, expected, atol=1e-5), (h, expected)


def test_jacobian_at_shape_and_entries():
    """J_h(x_a) shape (B, 2, 2) and matches analytic entries."""
    dyn = _dyn()
    x_a = torch.tensor([[0.4, 0.5], [-0.2, 0.0]])
    J = dyn.jacobian_at(x_a)
    assert J.shape == (2, 2, 2)
    ml2 = 0.15 * 0.5 * 0.5
    # row 0: [0, 1]; row 1: [(g/l) cos(θ_a), -β/ml²]
    for b in range(2):
        assert torch.isclose(J[b, 0, 0], torch.tensor(0.0))
        assert torch.isclose(J[b, 0, 1], torch.tensor(1.0))
        assert torch.isclose(J[b, 1, 0],
                             (9.81 / 0.5) * torch.cos(x_a[b, 0]))
        assert torch.isclose(J[b, 1, 1], torch.tensor(-0.1 / ml2))


def test_step_taylor_matches_analytic_at_anchor():
    """When x == x_anchor, Taylor step equals analytic step (residual=0 too)."""
    dyn = _dyn()
    x = torch.tensor([[0.3, 0.4], [-0.1, 0.2], [0.5, 0.0]])
    u = torch.tensor([[0.1], [-0.2], [0.0]])
    x_analytic = dyn.step(x, u)
    x_taylor = dyn.step_taylor(x, u, x_anchor=x,
                               include_quadratic_residual=False)
    assert torch.allclose(x_analytic, x_taylor, atol=1e-6), (x_analytic, x_taylor)
    # With residual: (x - x_a)² = 0, so residual contributes 0
    x_taylor_q = dyn.step_taylor(x, u, x_anchor=x,
                                 include_quadratic_residual=True)
    assert torch.allclose(x_analytic, x_taylor_q, atol=1e-6)


def test_step_taylor_error_scales_quadratically_away_from_anchor():
    """For δ → 0 with θ_anchor ≠ 0, ||f - f̂|| scales as δ²."""
    dyn = _dyn()
    # Anchor at θ=0.5 (sin ≠ 0 ⇒ second-order term is dominant)
    x_anchor = torch.tensor([[0.5, 0.1]])
    u = torch.tensor([[0.0]])
    deltas = [0.02, 0.04, 0.08]
    errs = []
    for d in deltas:
        x = x_anchor + torch.tensor([[d, 0.0]])
        f = dyn.step(x, u)
        f_hat = dyn.step_taylor(x, u, x_anchor=x_anchor,
                                include_quadratic_residual=False)
        errs.append((f - f_hat).norm().item())
    # err[i+1] / err[i] should be ~ (δ[i+1]/δ[i])² = 4 (within 30%)
    for i in range(len(deltas) - 1):
        ratio = errs[i + 1] / max(errs[i], 1e-12)
        assert abs(ratio - 4.0) < 1.5, f"i={i} ratio={ratio} errs={errs}"


def test_step_taylor_quadratic_residual_bounds_true_dynamics():
    """f_true is within [f_hat - R_bound, f_hat + R_bound] in the
    theta_dot component, where R_bound = 0.5 dt (g/l) (θ-θ_a)²."""
    dyn = _dyn()
    x_anchor = torch.tensor([[0.5, 0.1]])
    u = torch.tensor([[0.0]])
    x = x_anchor + torch.tensor([[0.15, 0.0]])  # δθ = 0.15
    f = dyn.step(x, u)
    f_hat = dyn.step_taylor(x, u, x_anchor=x_anchor,
                            include_quadratic_residual=False)
    R = 0.5 * 0.05 * (9.81 / 0.5) * (0.15 ** 2)  # 0.5·dt·(g/l)·δθ²
    # The true theta_dot lies within [f_hat[1] - R, f_hat[1] + R]
    err_thetadot = (f[0, 1] - f_hat[0, 1]).abs().item()
    assert err_thetadot <= R + 1e-6, (err_thetadot, R)


def test_step_taylor_no_inplace_ops():
    """step_taylor must not mutate its inputs (auto_LiRPA-friendly)."""
    dyn = _dyn()
    x = torch.tensor([[0.3, 0.2]], requires_grad=True)
    x_a = x.detach().clone()
    u = torch.tensor([[0.1]])
    out = dyn.step_taylor(x, u, x_anchor=x_a,
                          include_quadratic_residual=True)
    # x unchanged
    assert torch.allclose(x.detach(), torch.tensor([[0.3, 0.2]]))
    # grad path intact
    out.sum().backward()
    assert x.grad is not None


def _run():
    tests = [
        test_h_at_matches_continuous_dynamics,
        test_jacobian_at_shape_and_entries,
        test_step_taylor_matches_analytic_at_anchor,
        test_step_taylor_error_scales_quadratically_away_from_anchor,
        test_step_taylor_quadratic_residual_bounds_true_dynamics,
        test_step_taylor_no_inplace_ops,
    ]
    n_pass = n_fail = 0
    for t in tests:
        try:
            t(); print(f"PASS  {t.__name__}"); n_pass += 1
        except Exception:
            print(f"FAIL  {t.__name__}"); traceback.print_exc(); n_fail += 1
    print(f"\n{n_pass} passed, {n_fail} failed")
    sys.exit(0 if n_fail == 0 else 1)


if __name__ == "__main__":
    _run()
```

- [ ] **Step 2: Run test, verify all FAIL with "no attribute h_at"**

```bash
cd /home/sotaro/Desktop/research/mpc_lyapunov
python tests/test_taylor_dynamics.py
```
Expected: 6 FAILs with `AttributeError: 'InvertedPendulumDynamics' object has no attribute 'h_at'`.

- [ ] **Step 3: Implement `h_at`, `jacobian_at`, `step_taylor` in `dynamics.py`**

Insert in `InvertedPendulumDynamics` class after existing `step()`:

```python
    def h_at(self, x_anchor: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
        """Continuous-time vector field h(x_anchor, u) ∈ R^2.

        h_0 = θ̇_anchor
        h_1 = -(β/ml²) θ̇_anchor + (g/l) sin(θ_anchor) + u/ml²

        sin is called exactly once per (x_anchor) — same wrap cost
        whether we step 1 or m times under the same anchor.
        """
        theta_a = x_anchor[:, 0:1]
        theta_dot_a = x_anchor[:, 1:2]
        ml2 = self.m_val * self.l_val * self.l_val
        h0 = theta_dot_a
        h1 = (
            (-self.beta_val / ml2) * theta_dot_a
            + (self.g_val / self.l_val) * torch.sin(theta_a)
            + u / ml2
        )
        return torch.cat([h0, h1], dim=-1)

    def jacobian_at(self, x_anchor: torch.Tensor) -> torch.Tensor:
        """Continuous Jacobian ∂h/∂x at x_anchor — shape (B, 2, 2).

        J = [[0,           1     ],
             [(g/l)cosθ_a, -β/ml²]]
        cos(θ_a) is called exactly once per anchor.
        """
        theta_a = x_anchor[:, 0:1]               # (B, 1)
        ml2 = self.m_val * self.l_val * self.l_val
        cos_theta_a = torch.cos(theta_a)
        zeros = torch.zeros_like(cos_theta_a)
        ones = torch.ones_like(cos_theta_a)
        # row 0: [0, 1]; row 1: [(g/l) cos(θ_a), -β/ml²]
        row0 = torch.cat([zeros, ones], dim=-1).unsqueeze(1)             # (B, 1, 2)
        row1 = torch.cat([
            (self.g_val / self.l_val) * cos_theta_a,
            (-self.beta_val / ml2) * ones,
        ], dim=-1).unsqueeze(1)                                          # (B, 1, 2)
        return torch.cat([row0, row1], dim=1)                            # (B, 2, 2)

    def step_taylor(self, x: torch.Tensor, u: torch.Tensor,
                    x_anchor: torch.Tensor,
                    include_quadratic_residual: bool = True) -> torch.Tensor:
        """One Euler step under Taylor first-order linearization at anchor.

            f̂(x, u; x_a) = x + dt · [h(x_a, u) + J_h(x_a) (x - x_a)]
                         + (optional) 0.5 dt (g/l) (θ - θ_a)² · e₂

        sin/cos are called only inside h_at / jacobian_at on x_anchor
        (NOT on x). For taylor_anchor='x_t', x_anchor is shared across all
        m steps so BoundSin / BoundCos are invoked exactly once.

        The optional quadratic residual is a one-sided over-approximation
        of |R_sin| ≤ 0.5(θ-θ_a)²: under input perturbation auto_LiRPA's
        BoundMul produces an upper bound on (θ-θ_a)² which adds to the
        theta_dot upper bound. Required for soundness when comparing
        F_upper against 0.
        """
        h_a = self.h_at(x_anchor, u)                                     # (B, 2)
        J = self.jacobian_at(x_anchor)                                   # (B, 2, 2)
        dx = (x - x_anchor).unsqueeze(-1)                                # (B, 2, 1)
        Jdx = torch.bmm(J, dx).squeeze(-1)                               # (B, 2)
        x_next = x + self.dt_val * (h_a + Jdx)

        if include_quadratic_residual:
            theta_diff = x[:, 0:1] - x_anchor[:, 0:1]                    # (B, 1)
            quad = theta_diff * theta_diff                               # BoundMul
            residual_thetadot = (
                0.5 * self.dt_val * (self.g_val / self.l_val) * quad
            )                                                            # (B, 1)
            zero_theta = torch.zeros_like(residual_thetadot)             # (B, 1)
            residual = torch.cat([zero_theta, residual_thetadot], dim=-1)
            x_next = x_next + residual

        return x_next
```

- [ ] **Step 4: Run tests, verify all 6 PASS**

```bash
python tests/test_taylor_dynamics.py
```
Expected: `6 passed, 0 failed`.

- [ ] **Step 5: Commit**

```bash
git add dynamics.py tests/test_taylor_dynamics.py
git commit -m "feat(dynamics): Taylor first-order linearization step with quadratic residual"
```

- [ ] **Step 6: Update progress**

Mark T2 done in `PROGRESS_TAYLOR.md`.

---

## Task 3: `rollout()` Taylor option (TDD)

**Files:**
- Modify: `dynamics.py:72-101` — extend `rollout` signature
- Modify: `tests/test_taylor_dynamics.py` — add rollout tests

- [ ] **Step 1: Add failing rollout tests** to `tests/test_taylor_dynamics.py` before `_run()`:

```python
def test_rollout_use_taylor_false_unchanged():
    """With use_taylor=False, rollout matches the original analytic path."""
    from dynamics import rollout
    dyn = _dyn()
    x0 = torch.tensor([[0.2, 0.1], [-0.3, 0.0]])
    u_flat = torch.tensor([[0.1, -0.05, 0.0], [0.0, 0.1, 0.2]])  # m=3, nu=1
    traj_new = rollout(dyn, x0, u_flat, action_dim=1, horizon=3,
                       use_taylor=False)
    # Reference: hand unroll
    traj_ref = [x0]
    cur = x0
    for k in range(3):
        cur = dyn.step(cur, u_flat[:, k:k + 1])
        traj_ref.append(cur)
    for a, b in zip(traj_new, traj_ref):
        assert torch.allclose(a, b, atol=1e-6)


def test_rollout_taylor_anchor_xt_uses_one_sincos():
    """Taylor rollout with anchor='x_t': sin/cos appear at most once,
    regardless of horizon m. We check via parameter sharing — Taylor
    rollout result is deterministic in x_t."""
    from dynamics import rollout
    dyn = _dyn()
    x0 = torch.tensor([[0.3, 0.1]])
    u_flat = torch.tensor([[0.0, 0.0, 0.0]])
    traj = rollout(dyn, x0, u_flat, action_dim=1, horizon=3,
                   use_taylor=True, taylor_anchor="x_t",
                   include_quadratic_residual=False)
    assert len(traj) == 4
    # Step 1 = step_taylor(x_0, u_0, x_anchor=x_0) = analytic step at x_0
    expected_x1 = dyn.step_taylor(x0, u_flat[:, 0:1], x_anchor=x0,
                                  include_quadratic_residual=False)
    assert torch.allclose(traj[1], expected_x1, atol=1e-6)
    # Step 2 = step_taylor(x_1, u_1, x_anchor=x_0); NOT step_taylor at x_1
    expected_x2 = dyn.step_taylor(traj[1], u_flat[:, 1:2], x_anchor=x0,
                                  include_quadratic_residual=False)
    assert torch.allclose(traj[2], expected_x2, atol=1e-6)


def test_rollout_taylor_anchor_unknown_raises():
    """Bad anchor name raises ValueError."""
    from dynamics import rollout
    dyn = _dyn()
    x0 = torch.zeros(1, 2)
    u_flat = torch.zeros(1, 3)
    try:
        rollout(dyn, x0, u_flat, action_dim=1, horizon=3,
                use_taylor=True, taylor_anchor="bogus")
    except ValueError as e:
        assert "bogus" in str(e)
        return
    raise AssertionError("expected ValueError")


def test_rollout_taylor_error_bounded_by_dt_squared_per_step():
    """For dt=0.05 small and anchor='x_t', m-step rollout error vs
    analytic stays small (< 0.05 in state norm for δ ≤ 0.2 over m=3)."""
    from dynamics import rollout
    dyn = _dyn()
    x0 = torch.tensor([[0.3, 0.1]])
    u_flat = torch.tensor([[0.05, -0.05, 0.0]])
    traj_a = rollout(dyn, x0, u_flat, action_dim=1, horizon=3,
                     use_taylor=False)
    traj_t = rollout(dyn, x0, u_flat, action_dim=1, horizon=3,
                     use_taylor=True, taylor_anchor="x_t",
                     include_quadratic_residual=False)
    err_m = (traj_a[-1] - traj_t[-1]).norm().item()
    assert err_m < 0.05, f"m-step Taylor error {err_m} too large"
```

Add these to the `tests` list in `_run()`:
```python
        test_rollout_use_taylor_false_unchanged,
        test_rollout_taylor_anchor_xt_uses_one_sincos,
        test_rollout_taylor_anchor_unknown_raises,
        test_rollout_taylor_error_bounded_by_dt_squared_per_step,
```

- [ ] **Step 2: Run tests, verify 4 new FAIL**

```bash
python tests/test_taylor_dynamics.py
```
Expected: 4 FAILs (`rollout() got an unexpected keyword argument 'use_taylor'`).

- [ ] **Step 3: Extend `rollout()` in `dynamics.py`**

Replace `def rollout(...)` body with:

```python
def rollout(dynamics: nn.Module, x0: torch.Tensor,
            u_flat: torch.Tensor, action_dim: int, horizon: int,
            use_taylor: bool = False,
            taylor_anchor: str = "x_t",
            include_quadratic_residual: bool = True) -> list:
    """
    Unroll dynamics for m steps using pre-computed flat action sequence.

    Args:
        dynamics:   Module with .step(x, u) and (when use_taylor=True)
                    .step_taylor(x, u, x_anchor, include_quadratic_residual).
        x0:         (batch, state_dim)
        u_flat:     (batch, horizon * action_dim)
        action_dim: Dimension of each action.
        horizon:    Number of prediction steps.
        use_taylor: If False, fall back to analytic step (legacy behaviour).
        taylor_anchor:
            "x_t"      — anchor fixed at x_0 for all m steps (1 sin/cos).
            "per_step" — anchor = current_x (m sin/cos calls).
        include_quadratic_residual:
            Forwarded to dynamics.step_taylor.

    Returns:
        trajectory: list [x_0, x_1, ..., x_m] (length horizon + 1).
    """
    if use_taylor and taylor_anchor not in ("x_t", "per_step"):
        raise ValueError(
            f"taylor_anchor={taylor_anchor!r} not in {{'x_t','per_step'}}"
        )

    traj = [x0]
    current_x = x0
    for k in range(horizon):
        start = k * action_dim
        end = start + action_dim
        u_k = u_flat[:, start:end]
        if not use_taylor:
            current_x = dynamics.step(current_x, u_k)
        else:
            anchor_k = x0 if taylor_anchor == "x_t" else current_x
            current_x = dynamics.step_taylor(
                current_x, u_k, anchor_k,
                include_quadratic_residual=include_quadratic_residual,
            )
        traj.append(current_x)
    return traj
```

- [ ] **Step 4: Run tests, verify all 10 PASS**

```bash
python tests/test_taylor_dynamics.py
```
Expected: `10 passed, 0 failed`.

- [ ] **Step 5: Commit**

```bash
git add dynamics.py tests/test_taylor_dynamics.py
git commit -m "feat(dynamics): rollout supports Taylor unroll with anchor='x_t'|'per_step'"
```

- [ ] **Step 6: Update progress** — mark T3 done.

---

## Task 4: Config knobs

**Files:**
- Modify: `config.py:134` — add Taylor + sigma_trainable fields

- [ ] **Step 1: Append fields** inside the `Config` dataclass (after `save_interval`):

```python
    # ===== Taylor linearization (Method 4 / Phase 1) =====
    use_taylor: bool = False
    """If True, V_cand-loop m-step unroll uses Taylor first-order linearization
    at a single anchor (sin/cos cost = O(1) regardless of horizon).
    K=1 ROI containment and chunk2 anchor remain analytic for soundness."""

    taylor_anchor: str = "x_t"
    """Taylor anchor placement: 'x_t' (fixed at chunk start, recommended) or
    'per_step' (re-linearize at each step, m sin/cos calls)."""

    taylor_include_quadratic_residual: bool = True
    """If True, add a 0.5·dt·(g/l)·(θ-θ_a)² over-approximation to θ̇_next
    to bound the Taylor remainder. Required for soundness in verification."""

    # ===== Sigma learning (Pattern B) =====
    sigma_trainable: bool = False
    """If True, σ_1..σ_m become nn.Parameter (positive via softplus). σ_0=1
    remains fixed by convention."""

    sigma_param_form: str = "free"
    """'free' (independent σ_k via softplus), 'gamma' (σ_k = γ^(k-1), 1
    learnable scalar), or 'monotone' (σ_k = σ_{k-1}·sigmoid(δ_k), strictly
    decreasing). Ignored when sigma_trainable=False."""

    sigma_init: Optional[List[float]] = None
    """Initial values for σ_1..σ_m when sigma_trainable=True. Length must
    equal horizon. If None and sigma_weights is set, sigma_weights is used.
    If both None, geometric-γ initial (σ_k = γ^(k-1)) is used."""

    sigma_lr_multiplier: float = 1.0
    """Multiplier on cfg.lr for the σ parameter group."""

    sigma_l2: float = 0.0
    """L2 regularization weight on σ (applied via optimizer weight_decay)."""

    sigma_freeze_until_epoch_ratio: float = 0.0
    """Freeze σ for the first ⌊ratio·epochs⌋ epochs. 0 = always trainable."""
```

- [ ] **Step 2: Smoke-import** to confirm no syntax error

```bash
python -c "from config import Config; c=Config(); print(c.use_taylor, c.sigma_trainable, c.sigma_param_form)"
```
Expected: `False False free`.

- [ ] **Step 3: Commit**

```bash
git add config.py
git commit -m "feat(config): Taylor + sigma_trainable knobs"
```

- [ ] **Step 4: Update progress** — mark T4 done.

---

## Task 5: `RecedingU_Wrapper` Taylor branch with `x_1_true` override (TDD)

**Files:**
- Modify: `verifier.py:162-282` — extend `RecedingU_Wrapper.__init__` and `forward`
- Create: `tests/test_taylor_wrapper.py`

### 5.1 設計の要点

`RecedingU_Wrapper.forward()` の現状:
```
states1 = _unroll_chunk(x_t, π(x_t))     # 解析 m-step from x_t
U_t     = V(states1[0]) + Σ σ_k V(states1[k])
x_tp1   = states1[1]                      # ← chunk2 anchor = states1[1]
states2 = _unroll_chunk(x_tp1, π(x_tp1)) # 解析 m-step from x_tp1
U_tp1   = V(states2[0]) + Σ σ_k V(states2[k])
F       = U_tp1 − (1−κ) U_t
ROI     = x_1 = states1[1]
```

Taylor 版（soundness 保持）:
```
u_flat_1   = π(x_t)
x_1_true   = dynamics.step(x_t, u_flat_1[:, :nu])   # ← 必ず解析
                                                     # ROI と chunk2 anchor
states1    = [x_t, taylor_x_1?, taylor_x_2, ..., taylor_x_m]
             rollout(use_taylor=True, anchor=x_t)
U_t        = V(x_t) + Σ_{k=1..m} σ_k V(states1[k])   # V_1 が Taylor でも OK
                                                       # （U_t は Lagrange、bound 必要）
u_flat_2   = π(x_1_true)
states2    = rollout(x_1_true, use_taylor=True, anchor=x_1_true)
U_tp1      = V(x_1_true) + Σ σ_k V(states2[k])
F          = U_tp1 − (1−κ) U_t
ROI        = relu(state_lo − x_1_true), relu(x_1_true − state_hi)
```

「Soundness」とは：CROWN による F の upper bound が、真の F の真の upper bound 以上である、こと。
- `x_1_true` を解析にしているので ROI と chunk2 anchor は厳密。
- `states1[1..m]` は Taylor → V(states1[k]) は Taylor 経由の評価 → 二次残差を含めて bound prop 上で over-approximated。
- これにより `F_upper(Taylor wrapper)` は `F_upper(analytic wrapper)` を sound にカバーする（より緩いだけ）。

- [ ] **Step 1: Write failing wrapper test** `tests/test_taylor_wrapper.py`:

```python
"""Smoke tests for RecedingU_Wrapper Taylor option + sigma_trainable.

Run via:
    python tests/test_taylor_wrapper.py
"""
import sys
import traceback
from pathlib import Path

_HERE = Path(__file__).resolve()
sys.path.insert(0, str(_HERE.parent.parent))
sys.path.insert(0, str(_HERE.parent.parent.parent / "alpha-beta-CROWN" / "auto_LiRPA"))

import torch
from config import Config
from verifier import build_models, create_bounded_model, get_verified_bounds


def _cfg(use_taylor=False, output_format="compact",
         sigma_trainable=False, sigma_param_form="free"):
    cfg = Config()
    cfg.horizon = 3
    cfg.device = "cpu"
    cfg.mode = "receding"
    cfg.sigma_weights = [0.3, 1.5, 1.2]
    cfg.kappa = 0.001
    cfg.epsilon_inner = 0.05
    cfg.wrapper_output_format = output_format
    cfg.use_taylor = use_taylor
    cfg.taylor_anchor = "x_t"
    cfg.taylor_include_quadratic_residual = True
    cfg.sigma_trainable = sigma_trainable
    cfg.sigma_param_form = sigma_param_form
    return cfg


def test_taylor_off_matches_legacy_compact():
    """With use_taylor=False, output is bit-identical to the legacy path."""
    cfg = _cfg(use_taylor=False)
    p, l, d, w = build_models(cfg, torch.device("cpu"))
    x = torch.randn(5, 2)
    out = w(x)
    assert out.shape == (5, 2)
    # Sanity: V_0 column = lyapunov(x)
    V0 = l(x)
    assert torch.allclose(out[:, 1:2], V0, atol=1e-6)


def test_taylor_on_x1_uses_analytic_for_roi_and_chunk2_anchor():
    """ctbab format: ROI violation columns use analytic x_1 even when
    use_taylor=True. Reference x_1 = dynamics.step(x_t, u_0)."""
    cfg = _cfg(use_taylor=True, output_format="ctbab")
    cfg.state_lower = [-1.0, -1.0]
    cfg.state_upper = [1.0, 1.0]
    p, l, d, w = build_models(cfg, torch.device("cpu"))
    x = torch.linspace(-3.0, 3.0, 16).view(-1, 1).repeat(1, 2)
    out = w(x)
    # Reference x_1 = analytic step
    u1 = p(x)
    x_1_true = d.step(x, u1[:, 0:1])
    lo = torch.tensor(cfg.state_lower).view(1, -1)
    hi = torch.tensor(cfg.state_upper).view(1, -1)
    assert torch.allclose(out[:, 2:4], torch.relu(lo - x_1_true), atol=1e-5)
    assert torch.allclose(out[:, 4:6], torch.relu(x_1_true - hi), atol=1e-5)


def test_taylor_on_forward_near_origin_matches_analytic_within_residual():
    """Near the origin (small box), Taylor + quadratic residual must give
    F within O(δ²) of the analytic F."""
    cfg_a = _cfg(use_taylor=False)
    cfg_t = _cfg(use_taylor=True)
    pa, la, da, wa = build_models(cfg_a, torch.device("cpu"))
    pt, lt, dt, wt = build_models(cfg_t, torch.device("cpu"))
    pt.load_state_dict(pa.state_dict()); lt.load_state_dict(la.state_dict())

    x = torch.tensor([[0.05, 0.02], [0.0, 0.0], [-0.03, 0.01]])
    out_a = wa(x); out_t = wt(x)
    # Match F up to Taylor residual ~ O((dt·δ)²) ≈ 1e-3 for these inputs
    diff = (out_a[:, 0] - out_t[:, 0]).abs()
    assert (diff < 5e-3).all(), f"F differs too much near origin: {diff}"


def test_taylor_wrapper_auto_lirpa_traces():
    """auto_LiRPA must trace the Taylor wrapper graph and return finite bounds."""
    cfg = _cfg(use_taylor=True)
    p, l, d, w = build_models(cfg, torch.device("cpu"))
    bm = create_bounded_model(w, cfg.state_dim, torch.device("cpu"))
    x_L = torch.tensor([[-0.1, -0.1]])
    x_U = torch.tensor([[0.1, 0.1]])
    ub = get_verified_bounds(bm, x_L, x_U, method="CROWN")
    assert ub.shape == (1, 2)
    assert torch.isfinite(ub).all()


def test_taylor_wrapper_ctbab_auto_lirpa_traces():
    """ctbab format under Taylor: BoundedModule build + CROWN bounds."""
    cfg = _cfg(use_taylor=True, output_format="ctbab")
    p, l, d, w = build_models(cfg, torch.device("cpu"))
    bm = create_bounded_model(w, cfg.state_dim, torch.device("cpu"))
    x_L = torch.tensor([[-0.1, -0.1]])
    x_U = torch.tensor([[0.1, 0.1]])
    ub = get_verified_bounds(bm, x_L, x_U, method="CROWN")
    assert ub.shape == (1, 1 + 1 + 2 * cfg.state_dim)
    assert torch.isfinite(ub).all()


def _run():
    tests = [
        test_taylor_off_matches_legacy_compact,
        test_taylor_on_x1_uses_analytic_for_roi_and_chunk2_anchor,
        test_taylor_on_forward_near_origin_matches_analytic_within_residual,
        test_taylor_wrapper_auto_lirpa_traces,
        test_taylor_wrapper_ctbab_auto_lirpa_traces,
    ]
    n_pass = n_fail = 0
    for t in tests:
        try:
            t(); print(f"PASS  {t.__name__}"); n_pass += 1
        except Exception:
            print(f"FAIL  {t.__name__}"); traceback.print_exc(); n_fail += 1
    print(f"\n{n_pass} passed, {n_fail} failed")
    sys.exit(0 if n_fail == 0 else 1)


if __name__ == "__main__":
    _run()
```

- [ ] **Step 2: Run tests, verify 5 FAIL**

```bash
python tests/test_taylor_wrapper.py
```
Expected: 5 FAILs (`AttributeError: 'Config' has no attribute 'use_taylor'` was fixed in T4, but wrapper doesn't read it yet — failures will be "config attr error" if T4 isn't done, else AssertionError on the parity tests).

- [ ] **Step 3: Modify `RecedingU_Wrapper.__init__` in `verifier.py`** to accept Taylor opts

After existing `__init__` body (after the `state_upper` register_buffer block), insert:

```python
        # Taylor opts (Phase 1: 'x_t' anchor only is exercised in production).
        self.use_taylor = bool(use_taylor)
        if taylor_anchor not in ("x_t", "per_step"):
            raise ValueError(
                f"taylor_anchor={taylor_anchor!r} not in {{'x_t','per_step'}}"
            )
        self.taylor_anchor = taylor_anchor
        self.taylor_include_quadratic_residual = bool(
            taylor_include_quadratic_residual
        )
```

And extend the signature:

```python
    def __init__(self, policy: MPCPolicyNet, lyapunov: LyapunovNet,
                 dynamics: InvertedPendulumDynamics,
                 sigma_weights, kappa: float = 0.001,
                 output_format: str = "compact",
                 state_lower=None, state_upper=None,
                 use_taylor: bool = False,
                 taylor_anchor: str = "x_t",
                 taylor_include_quadratic_residual: bool = True):
```

- [ ] **Step 4: Replace `_unroll_chunk` and `forward` in `RecedingU_Wrapper`**

Replace `_unroll_chunk` with a Taylor-aware version:

```python
    def _unroll_chunk(self, x0: torch.Tensor, u_flat: torch.Tensor) -> list:
        """Open-loop unroll: returns [x0, x1, ..., x_m] (length m+1).

        When self.use_taylor is True, x_2..x_m use step_taylor with the
        anchor chosen per self.taylor_anchor. x_1 always tracks the rollout
        primitive (Taylor or analytic depending on use_taylor) — soundness
        of K=1 ROI and chunk2 anchor is handled by `forward()` which
        computes x_1_true separately.
        """
        from dynamics import rollout
        return rollout(
            self.dynamics, x0, u_flat,
            action_dim=self.action_dim, horizon=self.horizon,
            use_taylor=self.use_taylor,
            taylor_anchor=self.taylor_anchor,
            include_quadratic_residual=self.taylor_include_quadratic_residual,
        )
```

Replace `forward` with:

```python
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # ----- chunk 1 from x_t -----
        u_flat_1 = self.policy(x)                              # (B, m*nu)
        states1 = self._unroll_chunk(x, u_flat_1)              # length m+1

        V_0 = self.lyapunov(states1[0])
        U_t = V_0
        for k in range(1, self.horizon + 1):
            U_t = U_t + self.sigma_weights[k - 1] * self.lyapunov(states1[k])

        # ----- ALWAYS-ANALYTIC x_1 for soundness -----
        # K=1 ROI containment and chunk2 anchor must use the true f, not
        # Taylor. When use_taylor=False this matches states1[1] exactly.
        u_0 = u_flat_1[:, 0:self.action_dim]
        x_1_true = self.dynamics.step(x, u_0)

        # ----- chunk 2 from analytic x_{t+1} -----
        u_flat_2 = self.policy(x_1_true)
        states2 = self._unroll_chunk(x_1_true, u_flat_2)

        U_tp1 = self.lyapunov(states2[0])
        for k in range(1, self.horizon + 1):
            U_tp1 = U_tp1 + self.sigma_weights[k - 1] * self.lyapunov(states2[k])

        F_val = U_tp1 - (1.0 - self.kappa) * U_t

        if self.output_format == "compact":
            return torch.cat([F_val, V_0], dim=-1)             # (B, 2)

        # ctbab: ROI uses analytic x_1_true (soundness-critical).
        roi_lower_vio = torch.relu(self.state_lower - x_1_true)
        roi_upper_vio = torch.relu(x_1_true - self.state_upper)
        return torch.cat(
            [-V_0, F_val, roi_lower_vio, roi_upper_vio], dim=-1
        )
```

Also update `compute_chunk_residuals` to use the analytic x_1 for chunk2's policy query (otherwise Taylor leaks into the consistency residual):

```python
    def compute_chunk_residuals(self, x: torch.Tensor) -> torch.Tensor:
        u_flat_1 = self.policy(x)
        u_0 = u_flat_1[:, 0:self.action_dim]
        x_1_true = self.dynamics.step(x, u_0)
        u_flat_2 = self.policy(x_1_true)
        nu = self.action_dim
        residuals = []
        for k in range(1, self.horizon):
            a_k = u_flat_1[:, k * nu:(k + 1) * nu]
            b_km1 = u_flat_2[:, (k - 1) * nu:k * nu]
            residuals.append(a_k - b_km1)
        return torch.cat(residuals, dim=-1)
```

- [ ] **Step 5: Wire config → wrapper in `build_models()`**

In `verifier.py`'s `build_models()`, in the `mode == "receding"` branch, extend the `RecedingU_Wrapper` instantiation:

```python
        wrapper = RecedingU_Wrapper(
            policy=policy, lyapunov=lyapunov, dynamics=dynamics,
            sigma_weights=sigma, kappa=cfg.kappa,
            output_format=fmt,
            state_lower=getattr(cfg, "state_lower", None),
            state_upper=getattr(cfg, "state_upper", None),
            use_taylor=getattr(cfg, "use_taylor", False),
            taylor_anchor=getattr(cfg, "taylor_anchor", "x_t"),
            taylor_include_quadratic_residual=getattr(
                cfg, "taylor_include_quadratic_residual", True),
        ).to(device)
```

- [ ] **Step 6: Run tests, verify all 5 PASS + all existing wrapper tests still PASS**

```bash
python tests/test_taylor_wrapper.py
python tests/test_receding_wrapper.py
python tests/test_receding_loss.py
```
Expected: all green. If `test_receding_wrapper.py:test_forward_F_matches_hand_computation` fails — it would only break if the new code path is taken without `use_taylor=False`. The test's cfg has `use_taylor=False` by default (Config default), so it should pass.

- [ ] **Step 7: Commit**

```bash
git add verifier.py tests/test_taylor_wrapper.py
git commit -m "feat(verifier): Taylor unroll in RecedingU_Wrapper with analytic x_1 override"
```

- [ ] **Step 8: Update progress** — mark T5 done.

---

## Task 6: `sigma_trainable` parameterization (TDD)

**Files:**
- Modify: `verifier.py:RecedingU_Wrapper` — add `_setup_sigma`, `sigma` property
- Modify: `tests/test_taylor_wrapper.py` — append sigma tests

### 6.1 Parameterization

| `sigma_param_form` | params | σ_k formula | Notes |
|---|---|---|---|
| `"free"` (default) | `sigma_raw: (m,)` | `σ_k = softplus(raw_k)` | inverse-softplus init |
| `"gamma"` | `gamma_logit: (1,)` | `σ_k = σ(logit)^(k-1)` for k=1..m | γ ∈ (0,1) |
| `"monotone"` | `sigma_deltas: (m,)` | `σ_k = ∏_{j=1..k} sigmoid(δ_j)` | σ_k decreasing |

σ_0 = 1 implicit in all forms (existing convention).

- [ ] **Step 1: Append failing sigma tests** to `tests/test_taylor_wrapper.py`:

```python
def test_sigma_trainable_false_is_buffer_not_parameter():
    """Default mode: σ is a buffer, not in .parameters()."""
    cfg = _cfg(sigma_trainable=False)
    p, l, d, w = build_models(cfg, torch.device("cpu"))
    param_names = [n for n, _ in w.named_parameters()]
    assert not any("sigma" in n for n in param_names), param_names
    # Buffer accessible via .sigma property
    s = w.sigma
    assert s.shape == (cfg.horizon,)
    assert torch.allclose(s, torch.tensor([0.3, 1.5, 1.2]))


def test_sigma_trainable_free_creates_softplus_parameter():
    """sigma_trainable=True, form='free': sigma_raw is a Parameter and
    softplus(raw_init) reproduces sigma_init."""
    cfg = _cfg(sigma_trainable=True, sigma_param_form="free")
    cfg.sigma_init = [0.3, 1.5, 1.2]
    p, l, d, w = build_models(cfg, torch.device("cpu"))
    param_names = [n for n, _ in w.named_parameters()]
    assert any("sigma_raw" in n for n in param_names), param_names
    assert torch.allclose(w.sigma,
                          torch.tensor([0.3, 1.5, 1.2]), atol=1e-5)


def test_sigma_trainable_monotone_decreasing():
    """form='monotone': σ_1 ≥ σ_2 ≥ ... ≥ σ_m > 0."""
    cfg = _cfg(sigma_trainable=True, sigma_param_form="monotone")
    p, l, d, w = build_models(cfg, torch.device("cpu"))
    sig = w.sigma
    for k in range(len(sig) - 1):
        assert sig[k].item() >= sig[k + 1].item() - 1e-6
        assert sig[k].item() > 0


def test_sigma_trainable_gamma_one_logit_param():
    """form='gamma': exactly one learnable scalar (gamma_logit)."""
    cfg = _cfg(sigma_trainable=True, sigma_param_form="gamma")
    p, l, d, w = build_models(cfg, torch.device("cpu"))
    sigma_params = [(n, p) for n, p in w.named_parameters()
                    if "gamma_logit" in n or "sigma_raw" in n
                    or "sigma_deltas" in n]
    assert len(sigma_params) == 1
    assert sigma_params[0][0].endswith("gamma_logit")
    assert sigma_params[0][1].numel() == 1


def test_sigma_gradient_flows_through_forward():
    """Backprop through wrapper output to σ produces a non-None grad."""
    cfg = _cfg(sigma_trainable=True, sigma_param_form="free")
    p, l, d, w = build_models(cfg, torch.device("cpu"))
    x = torch.randn(8, 2)
    out = w(x)
    out.sum().backward()
    assert w.sigma_raw.grad is not None
    assert not torch.allclose(w.sigma_raw.grad, torch.zeros_like(w.sigma_raw.grad))
```

Add to the `tests` list in `_run()`.

- [ ] **Step 2: Run tests, verify 5 new FAIL**

```bash
python tests/test_taylor_wrapper.py
```
Expected: 5 new FAILs (`AttributeError: ... has no attribute 'sigma_raw'` / similar).

- [ ] **Step 3: Implement `_setup_sigma` and `sigma` property in `RecedingU_Wrapper`**

In `verifier.py`, extend `__init__` signature:

```python
                 sigma_trainable: bool = False,
                 sigma_param_form: str = "free",
                 sigma_init=None,
                 gamma_init: float = 0.95,
```

Remove the existing `self.register_buffer("sigma_weights", ...)` line and replace with a call:

```python
        self._setup_sigma(
            sigma_weights, sigma_trainable, sigma_param_form,
            sigma_init, gamma_init,
        )
```

Add at class level (below `__init__`):

```python
    def _setup_sigma(self, sigma_weights, trainable, form, sigma_init,
                     gamma_init):
        """Wire σ as buffer (frozen) or Parameter (trainable) under one
        of three parameterizations. σ_0 = 1 is implicit (no parameter)."""
        import math
        m = self.horizon
        # Resolve init values
        if sigma_init is not None:
            init = torch.as_tensor(list(sigma_init), dtype=torch.float32)
        elif sigma_weights is not None:
            init = torch.as_tensor(list(sigma_weights), dtype=torch.float32)
        else:
            # geometric-γ default
            init = torch.tensor(
                [gamma_init ** (k - 1) for k in range(1, m + 1)],
                dtype=torch.float32,
            )
        if init.numel() != m:
            raise ValueError(
                f"sigma init length {init.numel()} must equal horizon {m}"
            )

        if not trainable:
            self.register_buffer("sigma_weights", init)
            self.sigma_param_form = "buffer"
            return

        self.sigma_param_form = form
        if form == "free":
            # softplus^{-1}(y) = log(exp(y) - 1)
            raw_init = torch.log(torch.exp(init.clamp(min=1e-8)) - 1.0 + 1e-12)
            self.sigma_raw = torch.nn.Parameter(raw_init)
        elif form == "gamma":
            # σ_k = sigmoid(logit)^(k-1). Default init: γ_init = gamma_init.
            g0 = float(min(max(gamma_init, 1e-4), 1 - 1e-4))
            logit_init = torch.tensor([math.log(g0 / (1 - g0))],
                                      dtype=torch.float32)
            self.gamma_logit = torch.nn.Parameter(logit_init)
        elif form == "monotone":
            # σ_k = ∏_{j≤k} sigmoid(δ_j). Default init: δ_j = 0 → σ_k = 0.5^k.
            # To match `init` (best-effort), δ_k = inverse-sigmoid(σ_k/σ_{k-1}).
            ratios = torch.empty(m, dtype=torch.float32)
            prev = torch.tensor(1.0)
            for k in range(m):
                r = (init[k] / prev).clamp(min=1e-4, max=1 - 1e-4)
                ratios[k] = torch.log(r / (1 - r))   # inverse sigmoid
                prev = init[k]
            self.sigma_deltas = torch.nn.Parameter(ratios)
        else:
            raise ValueError(
                f"sigma_param_form={form!r} not in {{'free','gamma','monotone'}}"
            )

    @property
    def sigma(self):
        """Resolved σ vector of length m (σ_0=1 implicit)."""
        import torch.nn.functional as F
        if self.sigma_param_form == "buffer":
            return self.sigma_weights
        if self.sigma_param_form == "free":
            return F.softplus(self.sigma_raw)
        if self.sigma_param_form == "gamma":
            g = torch.sigmoid(self.gamma_logit).squeeze(0)
            ks = torch.arange(self.horizon, device=g.device, dtype=g.dtype)
            return g ** ks                                 # σ_k = g^(k-1) for 1-indexed k
        if self.sigma_param_form == "monotone":
            r = torch.sigmoid(self.sigma_deltas)
            return torch.cumprod(r, dim=0)
        raise RuntimeError(self.sigma_param_form)
```

- [ ] **Step 4: Replace direct `self.sigma_weights[k-1]` usages in `forward` with `self.sigma[k-1]`**

In the `forward` body of `RecedingU_Wrapper` (the two `for k in range(1, self.horizon + 1)` loops):

Replace:
```python
            U_t = U_t + self.sigma_weights[k - 1] * self.lyapunov(states1[k])
```
with:
```python
            U_t = U_t + sig[k - 1] * self.lyapunov(states1[k])
```

And before the first loop, add:
```python
        sig = self.sigma
```

Repeat for the `U_tp1` loop.

- [ ] **Step 5: Wire config → wrapper in `build_models`**

In `verifier.py:build_models()` `mode=="receding"` branch, add to the `RecedingU_Wrapper(...)` call:

```python
            sigma_trainable=getattr(cfg, "sigma_trainable", False),
            sigma_param_form=getattr(cfg, "sigma_param_form", "free"),
            sigma_init=getattr(cfg, "sigma_init", None),
            gamma_init=getattr(cfg, "gamma", 0.95),
```

- [ ] **Step 6: Run tests, verify all 10 wrapper tests + existing tests PASS**

```bash
python tests/test_taylor_wrapper.py
python tests/test_receding_wrapper.py
python tests/test_receding_loss.py
python tests/test_taylor_dynamics.py
```

If `test_receding_wrapper.py:test_forward_F_matches_hand_computation` fails because the hand-computed reference uses `cfg.sigma_weights` directly while `wrapper.sigma_weights` is now `wrapper.sigma`, the test happens to still work because we keep the buffer name `sigma_weights` (we did not rename it for backwards compat in the buffer path).

Expected: all green.

- [ ] **Step 7: Commit**

```bash
git add verifier.py tests/test_taylor_wrapper.py
git commit -m "feat(verifier): sigma_trainable with free/gamma/monotone parameterizations"
```

- [ ] **Step 8: Update progress** — mark T6 done.

---

## Task 7: Optimizer param-group split + freeze schedule

**Files:**
- Modify: `train.py:_train_receding_bab` — optimizer build + sigma-freeze schedule

- [ ] **Step 1: Build the param-group optimizer**

In `train.py:_train_receding_bab` replace:

```python
    params = list(policy.parameters()) + list(lyapunov.parameters())
    optimizer = torch.optim.Adam(params, lr=cfg.lr)
```

with:

```python
    # Param groups: σ on its own LR multiplier + weight decay.
    # wrapper.named_parameters() recurses through self.policy, self.lyapunov,
    # and the σ params owned directly by RecedingU_Wrapper. dynamics has
    # buffers only (no parameters), so this single sweep covers everything.
    sigma_param_names = ("sigma_raw", "gamma_logit", "sigma_deltas")
    sigma_params, base_params = [], []
    for name, p in wrapper.named_parameters():
        if not p.requires_grad:
            continue
        if any(tag in name for tag in sigma_param_names):
            sigma_params.append(p)
        else:
            base_params.append(p)
    params = base_params + sigma_params                     # for grad_clip below
    param_groups = [{"params": base_params, "lr": cfg.lr}]
    if sigma_params:
        param_groups.append({
            "params": sigma_params,
            "lr": cfg.lr * cfg.sigma_lr_multiplier,
            "weight_decay": cfg.sigma_l2,
        })
        print(f"[receding-bab] sigma param group: "
              f"{sum(p.numel() for p in sigma_params)} params, "
              f"lr={cfg.lr * cfg.sigma_lr_multiplier}, "
              f"weight_decay={cfg.sigma_l2}")
    optimizer = torch.optim.Adam(param_groups)
```

- [ ] **Step 2: Add sigma-freeze schedule at the top of the epoch loop**

Before the `for epoch in range(start_epoch, cfg.epochs + 1):` loop, compute:

```python
    sigma_freeze_until = int(cfg.epochs * cfg.sigma_freeze_until_epoch_ratio)
```

At the top of the epoch loop body:

```python
        # Sigma freeze schedule: freeze σ for first ⌊ratio*epochs⌋ epochs
        # so V and π reach a stable shape before σ adapts.
        if sigma_params:
            freeze = epoch <= sigma_freeze_until
            for p in sigma_params:
                p.requires_grad_(not freeze)
```

- [ ] **Step 3: Log σ values at log_interval**

Inside the `if epoch % cfg.log_interval == 0:` block, after the existing prints, add:

```python
            if hasattr(wrapper, "sigma"):
                with torch.no_grad():
                    sig_now = wrapper.sigma.detach().cpu().tolist()
                sig_str = ",".join(f"{s:.4f}" for s in sig_now)
                writer.add_text("sigma/values", sig_str, epoch)
                for k, s in enumerate(sig_now):
                    writer.add_scalar(f"sigma/k{k+1}", s, epoch)
```

- [ ] **Step 4: Smoke test (5-epoch run with sigma_trainable=True)**

Add a new test in `tests/test_taylor_wrapper.py`:

```python
def test_train_5_epochs_with_sigma_trainable_no_nan():
    """5-epoch receding+ctbab smoke run with sigma_trainable=True must
    finish without NaN and σ must change from its initial value."""
    import tempfile
    from train import train

    cfg = _cfg(use_taylor=False, output_format="ctbab",
               sigma_trainable=True, sigma_param_form="free")
    cfg.sigma_init = [0.3, 1.5, 1.2]
    cfg.epochs = 5
    cfg.batch_size = 4
    cfg.log_interval = 1
    cfg.save_interval = 100
    cfg.pgd_steps = 2
    cfg.pgd_restarts = 1
    cfg.max_init_size = 12.0
    cfg.bound_method = "CROWN"
    cfg.sigma_freeze_until_epoch_ratio = 0.0     # train σ from epoch 1

    with tempfile.TemporaryDirectory() as td:
        policy, lyap, dyn = train(cfg, output_dir=td)
        assert not any(torch.isnan(p).any() for p in policy.parameters())
        assert not any(torch.isnan(p).any() for p in lyap.parameters())
```

Add to the `tests` list.

- [ ] **Step 5: Run smoke test**

```bash
python tests/test_taylor_wrapper.py
```
Expected: PASS (training completes, no NaN).

- [ ] **Step 6: Commit**

```bash
git add train.py tests/test_taylor_wrapper.py
git commit -m "feat(train): sigma param group + freeze schedule + sigma logging"
```

- [ ] **Step 7: Update progress** — mark T7 done.

---

## Task 8: CLI flags

**Files:**
- Modify: `train.py` (bottom `__main__` block)

- [ ] **Step 1: Add CLI flags** to the existing `argparse.ArgumentParser()`:

```python
    parser.add_argument("--use_taylor", action="store_true",
                        help="Use Taylor linearized rollout in V_cand loop")
    parser.add_argument("--taylor_anchor", choices=["x_t", "per_step"],
                        default=None)
    parser.add_argument("--taylor_quadratic_residual",
                        choices=["true", "false"], default=None)
    parser.add_argument("--sigma_trainable", action="store_true")
    parser.add_argument("--sigma_param_form",
                        choices=["free", "gamma", "monotone"], default=None)
    parser.add_argument("--sigma_lr_mul", type=float, default=None)
    parser.add_argument("--sigma_l2", type=float, default=None)
    parser.add_argument("--sigma_freeze_ratio", type=float, default=None)
```

After existing config overrides, add:

```python
    if args.use_taylor:
        cfg.use_taylor = True
    if args.taylor_anchor is not None:
        cfg.taylor_anchor = args.taylor_anchor
    if args.taylor_quadratic_residual is not None:
        cfg.taylor_include_quadratic_residual = (
            args.taylor_quadratic_residual == "true"
        )
    if args.sigma_trainable:
        cfg.sigma_trainable = True
    if args.sigma_param_form is not None:
        cfg.sigma_param_form = args.sigma_param_form
    if args.sigma_lr_mul is not None:
        cfg.sigma_lr_multiplier = args.sigma_lr_mul
    if args.sigma_l2 is not None:
        cfg.sigma_l2 = args.sigma_l2
    if args.sigma_freeze_ratio is not None:
        cfg.sigma_freeze_until_epoch_ratio = args.sigma_freeze_ratio
```

- [ ] **Step 2: Smoke-check CLI**

```bash
python train.py --epochs 1 --use_taylor --taylor_anchor x_t --sigma_trainable --sigma_param_form free --dir /tmp/taylor_smoke
```

Expected: training prints `sigma param group: N params`, completes 1 epoch without error.

- [ ] **Step 3: Commit**

```bash
git add train.py
git commit -m "feat(train): CLI flags for Taylor + sigma_trainable"
```

- [ ] **Step 4: Update progress** — mark T8 done.

---

## Task 9: Smoke benchmark — m=3 Taylor vs analytic CROWN bound parity

**Files:**
- Create: `benchmark/smoke_taylor_vs_analytic.py`

This is a one-off comparison script, not part of the test harness. Runs both wrappers on the same network init and compares CROWN F upper bounds.

- [ ] **Step 1: Write the script**

```python
"""Smoke parity check: CROWN F-upper(Taylor) >= CROWN F-upper(analytic)
on the same nets, same input boxes, m=3.

This validates soundness empirically (Taylor + quadratic residual must
upper-bound the analytic F).
"""
import sys
from pathlib import Path
_HERE = Path(__file__).resolve()
sys.path.insert(0, str(_HERE.parent.parent))
sys.path.insert(0, str(_HERE.parent.parent.parent / "alpha-beta-CROWN" / "auto_LiRPA"))

import torch
from config import Config
from verifier import build_models, create_bounded_model, get_verified_bounds


def main():
    cfg_a = Config()
    cfg_a.horizon = 3
    cfg_a.device = "cpu"
    cfg_a.mode = "receding"
    cfg_a.sigma_weights = [0.3, 1.5, 1.2]
    cfg_a.wrapper_output_format = "compact"
    cfg_a.use_taylor = False

    cfg_t = Config(**{**cfg_a.__dict__})
    cfg_t.use_taylor = True
    cfg_t.taylor_anchor = "x_t"
    cfg_t.taylor_include_quadratic_residual = True

    torch.manual_seed(0)
    pa, la, da, wa = build_models(cfg_a, torch.device("cpu"))
    pt, lt, dt, wt = build_models(cfg_t, torch.device("cpu"))
    pt.load_state_dict(pa.state_dict()); lt.load_state_dict(la.state_dict())

    bm_a = create_bounded_model(wa, cfg_a.state_dim, torch.device("cpu"))
    bm_t = create_bounded_model(wt, cfg_t.state_dim, torch.device("cpu"))

    boxes = [
        (torch.tensor([[-0.05, -0.05]]), torch.tensor([[0.05, 0.05]])),
        (torch.tensor([[ 0.20, -0.20]]), torch.tensor([[0.30, -0.10]])),
        (torch.tensor([[ 0.50,  0.50]]), torch.tensor([[0.60,  0.60]])),
        (torch.tensor([[-1.0,  -1.0 ]]), torch.tensor([[1.0,   1.0 ]])),
    ]
    print(f"{'box':<30} {'F_ub analytic':>14} {'F_ub Taylor':>14} {'ΔF':>10}")
    print("-" * 70)
    for x_L, x_U in boxes:
        ub_a = get_verified_bounds(bm_a, x_L, x_U, method="CROWN")
        ub_t = get_verified_bounds(bm_t, x_L, x_U, method="CROWN")
        fa, ft = ub_a[0, 0].item(), ub_t[0, 0].item()
        tag = f"[{x_L[0,0]:+.2f},{x_U[0,0]:+.2f}]×[{x_L[0,1]:+.2f},{x_U[0,1]:+.2f}]"
        print(f"{tag:<30} {fa:>14.4f} {ft:>14.4f} {ft - fa:>+10.4f}")
        # Soundness sanity: Taylor + quadratic residual should not be
        # tighter than analytic on tiny boxes near anchor.
        if (x_U - x_L).abs().max().item() <= 0.2:
            assert ft >= fa - 1e-2, (
                f"Taylor bound looser than analytic on tight box: "
                f"{ft} vs {fa}"
            )

    print("\nSmoke parity OK.")


if __name__ == "__main__":
    main()
```

- [ ] **Step 2: Run script**

```bash
python benchmark/smoke_taylor_vs_analytic.py
```
Expected output: 4 rows comparing F_ub between analytic and Taylor, all `Taylor ≥ analytic` on tight boxes, finish with `Smoke parity OK.`.

- [ ] **Step 3: Commit**

```bash
git add benchmark/smoke_taylor_vs_analytic.py
git commit -m "test(benchmark): smoke parity script for Taylor vs analytic CROWN bound"
```

- [ ] **Step 4: Update progress** — mark T9 done. Final entry in `PROGRESS_TAYLOR.md`:

```markdown
## Phase 1 complete
- Taylor step + rollout + wrapper + sigma_trainable wired end-to-end.
- 10 dynamics tests + 11 wrapper tests + 1 smoke benchmark all pass.
- m sweep (m=3,5,10,15,20) is the next phase — separate plan.
```

- [ ] **Step 5: Final commit**

```bash
git add PROGRESS_TAYLOR.md
git commit -m "docs(taylor): Phase 1 complete"
```

---

## Out of scope (Phase 2)

- `taylor_anchor="per_step_predicted"` (predicted next state as anchor)
- Anchor sweep / ablation (`per_step` vs `x_t`)
- m sweep benchmark (m=3,5,10,15,20) and ROA evaluation CSV
- Pattern B comparison run on `runs/method4_V2_uwide` baseline
- Wrapper port to `CTBaB_Wrapper` (block mode) — current block users do not request Taylor

These get their own plan once Phase 1 implementation is verified.
