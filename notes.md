# Notes — Repository Analysis for the Two-Method Benchmark (m = 3)

## 1. Canonical small-torque pendulum (CT-BaB ground truth)

Source files:
- `CT-BaB/models/pendulum.py` — `PendulumDynamics(m=0.15, l=0.5, beta=0.1, g=9.81, max_u=...)`. `forward(x, u)` returns `d_theta_dot` (continuous-time). State is (θ, θ̇), upright origin.
- `CT-BaB/models/control.py` — `get_dynamics("pendulum_small_torque")` wraps `PendulumDynamics(max_u=0.75)` in `SecondOrderDiscreteTimeSystem(..., dt=0.05, ExplicitEuler)`.
- `CT-BaB/configs/pendulum_small_torque.yaml` — single-step, kappa=0.001, ROI [-12,12]^2, max_init_size=0.1.
- `CT-BaB/configs/pendulum_small_torque_mstep.yaml` — `n_steps=3`, `sigma_weights=[0.3, 1.5, 1.2]`, `alpha=0.02`, `kappa=0`.

Locked physics parameters:
| | value |
|---|---|
| mass m | 0.15 |
| length l | 0.5 |
| damping β | 0.1 |
| gravity g | 9.81 |
| time-step dt | 0.05 |
| torque limit (small-torque) | ±0.75 |
| integration | Explicit Euler |
| state | (θ, θ̇) ∈ ℝ², upright = origin |
| ROI | [-12, 12] × [-12, 12] |
| max_init_size (BaB initial cell) | 0.1 |

## 2. Network architectures (CT-BaB convention)

- **Controller** `NeuralNetworkController` (FF, ReLU): depth=4, width=8, output saturated to [-max_u, max_u] (double-ReLU clamp).
- **Lyapunov** `NeuralNetworkLyapunov`: nn variant with `psd_form=L1`, `R_rows=3`, `eps=0.01`, depth=4, `width=[16,16,8]`, activation `leaky_relu`.

## 3. Method-2 (autoregressive multi-step) is already implemented

`CT-BaB/models/control.py` `ModelControl.forward()` lines 193–230:
- Loops `for step in range(n_steps): current_x, _ = self._single_step(current_x); V_list.append(self.lyapunov(current_x))`
- The policy NN is called *inside* `_single_step` at each iteration → autoregressive.
- F_val computed as `(1/M) Σ σ_i V(x_{k+i}) − (1−α) V(x_k)` (matches Long et al. and our (P) with γ=1, σ-weights instead of geometric γ).

So the autoregressive multi-step baseline = `CT-BaB/train.py --config configs/pendulum_small_torque_mstep.yaml`. No re-implementation needed; we just *use* it.

## 4. Current `mpc_lyapunov/` divergences from CT-BaB small-torque

| variable | mpc_lyapunov current | CT-BaB small-torque | action |
|---|---|---|---|
| max_torque | 6.0 | 0.75 | **fix** in config.py |
| state_lower | [-1, -2] | [-12, -12] | **fix** in config.py (ROI) |
| state_upper | [1, 2] | [12, 12] | **fix** |
| controller_depth | 3 | 4 | **fix** |
| controller_width | 64 | 8 | **fix** (and switch hidden→matched-width) |
| lyap_depth | 3 | 4 | **fix** |
| lyap_hidden | 64 | [16,16,8] (per-layer) | **fix** (use list, not scalar) |
| lyap_R_rows | 4 | 3 | **fix** |
| lyap_eps | 1e-4 | 0.01 | **fix** |
| activation (lyap) | ReLU (FFNet) | leaky_relu | **fix** |
| psd_form | L1 (V_psd = ‖Qx‖₁) | L1 | match ✓ |
| kappa | 0.01 | 0.001 | **fix** |
| dt, m, l, β, g | 0.05, 0.15, 0.5, 0.1, 9.81 | same | match ✓ |
| horizon m | 5 | n/a (CT-BaB m=1; mstep n=3) | **add knob {1,3,5,8}** |
| γ | 0.95 | n/a (mstep uses σ-weights) | document divergence |

## 5. Verifier interface

- CT-BaB uses auto_LiRPA `BoundedModule` wrapped around `ModelControl(verification=True)` so the forward pass returns `[d_lyap, lyap_x, x_next]` (single-step) or `[F_val, V_0, x_next_1, …, x_next_M]` (mstep).
- Post-training certification uses `α,β-CROWN` with input-space BaB (`alpha-beta-CROWN/complete_verifier/abcrown.py --config verification/<sys>.yaml`).
- For our MPC method we already have `mpc_lyapunov/verifier.py` `CTBaB_Wrapper` returning `(F_val, V_0)` — same interface pattern.

## 6. Key implementation lever for Method-3 (MPC chunked)

Currently `mpc_lyapunov/models.py` has `MPCPolicyNet` outputting `m·n_u` flat — correct.
Currently `mpc_lyapunov/dynamics.py` `rollout()` consumes `u_flat` and unrolls open-loop — correct.
Currently `mpc_lyapunov/loss.py` computes `F = (1/m) Σ γ^{k-1} V_k − (1−κ) V_0` — correct.

What is missing for an apples-to-apples comparison:
- (a) **Config alignment** with CT-BaB small-torque (table above).
- (b) **Lyapunov network** matched to CT-BaB's `NeuralNetworkLyapunov` (psd_form=L1, R_rows=3, eps=0.01, leaky_relu, width=[16,16,8]).
- (c) **Controller activation** (ReLU vs leaky_relu — CT-BaB controller uses ReLU per `controller_act` default).
- (d) **σ-weight option** — to match CT-BaB's mstep weighting we need to allow `(1/m) Σ σ_k V_k` in addition to the geometric γ-discount.
- (e) **ROA evaluation grid** consistent with CT-BaB's `roa.py` so the overlay plot is meaningful.

## 7. ROA evaluation in CT-BaB

`CT-BaB/roa.py` and `CT-BaB/plot.py` line 125 (`elif args.dynamics == 'pendulum_small_torque':`) — there is already pendulum-specific ROA plotting. Our overlay must use the **same coordinates and grid resolution** for both methods.

## 8. Generalized_Policy_Stability/

The Long-et-al. repo uses Gym `Pendulum-v1` (3-D state encoding [cos θ, sin θ, θ̇], reward-shaped, max_u=2.0) — *different* from CT-BaB's pendulum. Using GPS verbatim would violate the "same environment" constraint. **Decision**: use CT-BaB's `pendulum_small_torque_mstep.yaml` as the autoregressive multi-step baseline (it implements the same Long-et-al. condition with σ-weights, on the *same* dynamics). This is the only way to satisfy the consistency constraint.

## 9. Things still to verify before code

- Whether α,β-CROWN verification configs exist for `pendulum_small_torque_mstep` in `CT-BaB/verification/` (or only for the single-step variant).
- Whether CT-BaB `evaluate.py` ROA computation works for `n_steps>1` (the `roa_size` metric should — it's based on V level set, not the forward dynamics).
- Whether our `mpc_lyapunov/verifier.py CTBaB_Wrapper` already supports the verification-mode signature `[F_val, V_0, x_1, …, x_m]` that CT-BaB's BaB script expects, or if it only returns `(F_val, V_0)`.
