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
    x_taylor_q = dyn.step_taylor(x, u, x_anchor=x,
                                 include_quadratic_residual=True)
    assert torch.allclose(x_analytic, x_taylor_q, atol=1e-6)


def test_step_taylor_error_scales_quadratically_away_from_anchor():
    """For δ → 0 with θ_anchor ≠ 0, ||f - f̂|| scales as δ²."""
    dyn = _dyn()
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
    for i in range(len(deltas) - 1):
        ratio = errs[i + 1] / max(errs[i], 1e-12)
        assert abs(ratio - 4.0) < 1.5, f"i={i} ratio={ratio} errs={errs}"


def test_step_taylor_quadratic_residual_bounds_true_dynamics():
    """f_true is within [f_hat - R_bound, f_hat + R_bound] in the
    theta_dot component, where R_bound = 0.5 dt (g/l) (θ-θ_a)²."""
    dyn = _dyn()
    x_anchor = torch.tensor([[0.5, 0.1]])
    u = torch.tensor([[0.0]])
    x = x_anchor + torch.tensor([[0.15, 0.0]])
    f = dyn.step(x, u)
    f_hat = dyn.step_taylor(x, u, x_anchor=x_anchor,
                            include_quadratic_residual=False)
    R = 0.5 * 0.05 * (9.81 / 0.5) * (0.15 ** 2)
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
    assert torch.allclose(x.detach(), torch.tensor([[0.3, 0.2]]))
    out.sum().backward()
    assert x.grad is not None


def test_rollout_use_taylor_false_unchanged():
    """With use_taylor=False, rollout matches the original analytic path."""
    from dynamics import rollout
    dyn = _dyn()
    x0 = torch.tensor([[0.2, 0.1], [-0.3, 0.0]])
    u_flat = torch.tensor([[0.1, -0.05, 0.0], [0.0, 0.1, 0.2]])
    traj_new = rollout(dyn, x0, u_flat, action_dim=1, horizon=3,
                       use_taylor=False)
    traj_ref = [x0]
    cur = x0
    for k in range(3):
        cur = dyn.step(cur, u_flat[:, k:k + 1])
        traj_ref.append(cur)
    for a, b in zip(traj_new, traj_ref):
        assert torch.allclose(a, b, atol=1e-6)


def test_rollout_taylor_anchor_xt_uses_one_sincos():
    """Taylor rollout with anchor='x_t': step k uses anchor=x_0."""
    from dynamics import rollout
    dyn = _dyn()
    x0 = torch.tensor([[0.3, 0.1]])
    u_flat = torch.tensor([[0.0, 0.0, 0.0]])
    traj = rollout(dyn, x0, u_flat, action_dim=1, horizon=3,
                   use_taylor=True, taylor_anchor="x_t",
                   include_quadratic_residual=False)
    assert len(traj) == 4
    expected_x1 = dyn.step_taylor(x0, u_flat[:, 0:1], x_anchor=x0,
                                  include_quadratic_residual=False)
    assert torch.allclose(traj[1], expected_x1, atol=1e-6)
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
    """For dt=0.05 and anchor='x_t', m-step Taylor error stays < 0.05."""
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


def _run():
    tests = [
        test_h_at_matches_continuous_dynamics,
        test_jacobian_at_shape_and_entries,
        test_step_taylor_matches_analytic_at_anchor,
        test_step_taylor_error_scales_quadratically_away_from_anchor,
        test_step_taylor_quadratic_residual_bounds_true_dynamics,
        test_step_taylor_no_inplace_ops,
        test_rollout_use_taylor_false_unchanged,
        test_rollout_taylor_anchor_xt_uses_one_sincos,
        test_rollout_taylor_anchor_unknown_raises,
        test_rollout_taylor_error_bounded_by_dt_squared_per_step,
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
