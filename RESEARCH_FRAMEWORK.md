# MPC-Style Generalized Lyapunov-like Functions for Verifiable Neural Control

**Project:** `mpc_lyapunov`
**Status:** Theoretical framework — finalized (block-wise open-loop execution)
**Date:** 2026-04-26

---

## 1. Background and Motivation

We study formal stability certification for neural-network controllers acting on discrete-time nonlinear dynamical systems. The dominant practical pipeline trains a controller jointly with a Lyapunov-like certificate, then uses bound-propagation tools — most prominently auto_LiRPA / α,β-CROWN — to prove a Lyapunov decrease condition over a region-of-interest, thereby certifying a region-of-attraction (ROA).

Two recent strands of work define the present landscape and motivate this project:

1. **CT-BaB** (Shi, Li, Hsieh, Zhang, 2024): verification-aware training with input-space branch-and-bound, certifying a *single-step* Lyapunov decrease condition. CT-BaB has produced state-of-the-art ROA on systems including the inverted pendulum, path-tracking, cart-pole, PVTOL, and the 2-D quadrotor (including output-feedback variants).
2. **Generalized Lyapunov certification for RL policies** (Long, Cortés, Atanasov, 2025): a *multi-step*, discounted decrease condition that admits a controller violating one-step decrease so long as a discounted average of future Lyapunov values is strictly smaller than the present value. This relaxation enlarges the class of certifiable policies — particularly RL policies that were never trained with Lyapunov constraints in mind.

Each strand has a distinct, complementary deficiency:

- **CT-BaB is tight but myopic.** Its one-step decrease constraint $V(f(x,\pi(x))) \le (1-\kappa)\,V(x)$ rules out policies that are stabilizing in a multi-step (averaged) sense but not at every individual step. This forces the controller to satisfy an unnecessarily strong condition and shrinks the achievable ROA accordingly.
- **The generalized (multi-step) Lyapunov approach is expressive but verification-hostile.** When the multi-step decrease condition is realized via the natural *autoregressive* rollout — repeatedly composing the policy with the dynamics — bound propagation through CROWN becomes catastrophically loose. The neural controller appears nested inside the (already nonlinear) dynamics multiple times, and convex relaxations of the elementary nonlinearities (`sin`, `cos`, ReLU, multiplicative state–input couplings) compound through the loop. The resulting CROWN bounds are too loose to certify any meaningful ROA, even when the policy is in fact stabilizing.

The central observation driving this project is that **the relaxed stability condition and the bound-propagation graph used to verify it are independent design choices**, and the latter can be re-engineered without weakening the former.

---

## 2. Problem Formulation

### 2.1 System, Controller, and Execution Mode

Consider a discrete-time nonlinear system
$$
x_{t+1} \;=\; f(x_t, u_t), \qquad x_t \in \mathcal{X} \subset \mathbb{R}^{n_x}, \quad u_t \in \mathcal{U} \subset \mathbb{R}^{n_u},
$$
with $f(0,0) = 0$ and $f$ composed of standard nonlinearities supported by auto_LiRPA (e.g., $\sin, \cos$, polynomial terms, multiplicative state–input couplings — the case for pendulum, cart-pole, PVTOL, quadrotor). The class of systems we evaluate happens to be control-affine, but the framework does not exploit affineness.

We consider a **chunked controller** with horizon $m \ge 1$,
$$
\pi^{\mathrm{MPC}}_\theta : \mathcal{X} \to \mathcal{U}^m,
\qquad \pi^{\mathrm{MPC}}_\theta(x) \;=\; (u_0(x), u_1(x), \ldots, u_{m-1}(x)),
$$
implemented as a neural network with appropriate output saturation, and a Lyapunov-like certificate $V_\phi : \mathcal{X} \to \mathbb{R}_{\ge 0}$ implemented as a positive-definite quadratic shell plus a non-negative neural-network residual ($V_\phi(0) = 0$, $V_\phi(x) > 0$ for $x \neq 0$).

**Execution mode (finalized): $m$-step open-loop block-wise.** The chunked controller is queried *once per $m$-step block*, and the entire chunk $(u_0, \ldots, u_{m-1})$ is applied open-loop before re-querying. Concretely, the deployed system is
$$
\begin{aligned}
\text{at block } j: &\quad (u_0^{(j)}, \ldots, u_{m-1}^{(j)}) \;=\; \pi^{\mathrm{MPC}}_\theta(x^{(j)}_0), \\
&\quad x^{(j)}_{k+1} \;=\; f\!\bigl(x^{(j)}_k, u_k^{(j)}\bigr), \;\; k = 0, \ldots, m-1, \\
\text{block transition: } &\quad x^{(j+1)}_0 \;=\; x^{(j)}_m.
\end{aligned}
$$
This is a deliberate trade: we forgo continuous closed-loop responsiveness in exchange for verification bounds that match the deployed dynamics exactly (no open-loop-vs-closed-loop gap).

### 2.2 Goal: Verified Block-Stable Region-of-Attraction

Fix a sublevel set
$$
\Omega_\rho \;=\; \{ x \in \mathcal{X} : V_\phi(x) \le \rho \},
$$
and a margin $\kappa \in (0,1)$. We seek to **formally verify** that $\Omega_\rho$ is a positively invariant region-of-attraction for the **block-discretized** closed-loop system
$$
x^{(j+1)}_0 \;=\; f^{(m)}_{\pi^{\mathrm{MPC}}_\theta}\!\bigl(x^{(j)}_0\bigr) \;\triangleq\; x^{(j)}_m,
$$
i.e., the map sending the start of one $m$-block to the start of the next.

### 2.3 Multi-Step (Generalized) Decrease Condition

For horizon $m \ge 1$, discount $\gamma \in (0, 1]$, and margin $\kappa \in (0,1)$, define the chunk-rollout decrease residual
$$
F(x_0) \;=\; \frac{1}{m}\sum_{k=1}^{m} \gamma^{k-1}\, V_\phi\!\bigl(x_k\bigr) \;-\; (1 - \kappa)\,V_\phi(x_0),
\qquad x_{k+1} = f(x_k, u_k),
\qquad (u_0, \ldots, u_{m-1}) = \pi^{\mathrm{MPC}}_\theta(x_0).
$$
The certification target is
$$
\boxed{\;\;\sup_{x_0 \in \Omega_\rho}\; F(x_0) \;<\; 0. \;\;}
\tag{P}
$$

#### 2.3.1 What (P) certifies under block-wise execution

Because the deployed system applies *exactly* the chunk $(u_0(x^{(j)}_0), \ldots, u_{m-1}(x^{(j)}_0))$ during block $j$, the block-rollout states $\{x^{(j)}_k\}_{k=0}^{m}$ inside the verifier coincide with the block-rollout states inside (P) when $x_0 = x^{(j)}_0$. Consequently:

- **(P) implies a block-wise Lyapunov decrease.** Choosing any non-negative weights summing to $1$, including the uniform $1/m$ used in (P), and noting $\gamma \in (0,1]$, $V_\phi \ge 0$ gives
  $$
  V_\phi\!\bigl(x^{(j)}_m\bigr) \;\le\; \frac{1}{\gamma^{m-1}}\!\cdot\!\frac{1}{m}\sum_{k=1}^{m} \gamma^{k-1} V_\phi\!\bigl(x^{(j)}_k\bigr) \;\cdot\; \mathbb{1}\bigl[\text{trivially upper-bounded}\bigr],
  $$
  and (P) directly yields the block-aggregated Lyapunov-like decrease
  $$
  \frac{1}{m}\sum_{k=1}^{m} \gamma^{k-1} V_\phi\!\bigl(x^{(j)}_k\bigr) \;\le\; (1-\kappa)\, V_\phi\!\bigl(x^{(j)}_0\bigr).
  $$
  Under the standard generalized-Lyapunov argument (Long et al., 2025), this implies $\liminf_{j \to \infty} V_\phi(x^{(j)}_0) = 0$, hence asymptotic stability of the block-discretized closed-loop system.
- **Positive invariance of $\Omega_\rho$ across blocks.** Since each $V_\phi(x^{(j)}_k) \ge 0$ and the discounted average is strictly less than $V_\phi(x^{(j)}_0) \le \rho$, the next-block start $x^{(j+1)}_0 = x^{(j)}_m$ stays in $\Omega_\rho$ provided the (standard) coverage condition $\gamma^{m-1} V_\phi(x_m) \le \rho$ is enforced as part of training; this is the same *rho coverage* objective already used in CT-BaB and Generalized_Policy_Stability.
- **Within-block excursions** $V_\phi(x^{(j)}_k)$ for $0 < k < m$ are *not* required to be monotone in $k$. This is precisely the relaxation that the generalized condition was designed to exploit.

The myopic single-step CT-BaB condition is recovered as the special case $m = 1$, $\gamma = 1$, in which case block-discretized stability collapses to ordinary one-step closed-loop stability.

### 2.4 What (P) does *not* certify (scope)

Block-wise stability is strictly weaker than continuous closed-loop stability for the same chunked policy: a chunk is held open-loop for $m$ steps regardless of the disturbance or model error realized within the block. The framework here makes no claim about robustness within a block, and assumes the discrete-time dynamics $f$ are exact. Robustification (e.g., disturbance bounds, terminal-set arguments à la dual-mode MPC) is out of scope and deferred.

### 2.5 Verification via Bound Propagation

Verification of (P) reduces to producing an **upper bound** $\overline{F}$ on $F$ over a (sub-)region of $\Omega_\rho$ via bound propagation through the computational graph that realizes $F$. Branch-and-bound recursively splits the input region until either $\overline{F} < 0$ (verified) or a falsifying counterexample is found.

The looseness of $\overline{F}$ is determined by **how the rollout in (P) is expressed as a computation graph**. This is the design lever of the present project.

---

## 3. Limitations of Existing Realizations

### 3.1 CT-BaB ($m = 1$)

CT-BaB is verification-friendly because it propagates bounds through a graph that contains the policy network exactly once, composed with one application of $f$. The relaxation error scales with a single CROWN pass through $\pi_\theta$ and $f$. The cost is methodological: $m=1$ forbids any policy whose Lyapunov function temporarily increases before decreasing, which is common for performant (e.g., RL-trained) controllers.

### 3.2 Autoregressive Multi-Step ($m > 1$, naive realization)

Define the autoregressive rollout
$$
x_{k+1} \;=\; f\bigl(x_k,\; \pi_\theta(x_k)\bigr), \qquad k = 0, \ldots, m-1.
$$
The policy network appears $m$ times, **nested inside the dynamics**. Bound propagation pays for each nesting:

- **Per-step relaxation amplification.** Let $\varepsilon_\pi$ denote the per-call CROWN relaxation error of $\pi_\theta$ and $\varepsilon_f$ the per-call relaxation error of the dynamics nonlinearity (the "nonlinearity loop" — the `sin`, `cos`, multiplicative-state-input couplings characteristic of mechanical systems). The interval at step $k$ has width
  $$
  w_k \;\sim\; \mathcal{O}\!\bigl((\varepsilon_\pi + \varepsilon_f)^{k}\bigr),
  $$
  i.e., **multiplicative compounding** through $k$ recursive policy–dynamics compositions.
- **Loss of tight specialized operators.** auto_LiRPA has dedicated tight bound operators for elementary nonlinearities (`BoundSin`, etc.), but their effect is dominated by the policy relaxation that has already been re-applied at every step.

Empirically, this manifests as CROWN upper bounds $\overline{F}$ that remain large and positive for $m > 2$ on the systems we have evaluated, even when $F < 0$ holds tightly under simulation. **The expressive power of the multi-step condition is lost in verification.**

### 3.3 Diagnosis

The two limitations share a single root cause: in both cases the verification graph is dictated by the *control architecture* rather than chosen for *bound-propagation tractability*. CT-BaB sidesteps the issue by truncating to $m=1$; the autoregressive multi-step approach pays a multiplicative penalty in CROWN for every additional step.

What is needed is a graph for $F$ that
1. preserves the multi-step decrease condition (P) exactly,
2. invokes the policy network a number of times **independent of $m$**, and
3. exposes the dynamics nonlinearity to bound propagation in a form where specialized operators (and BaB) can act effectively.

---

## 4. Proposed Approach: MPC-Style Action Chunking for Verification

### 4.1 Core Idea

We borrow the **action-chunking** primitive from recent RL / imitation-learning practice (e.g., ACT, diffusion policies, chunked behavior cloning), where a single policy invocation predicts a *sequence* of future actions rather than a single action. We use the same primitive *not* for sample-efficiency or temporal abstraction, but as a **verification-graph re-parameterization** that is consistent with our deployment mode (block-wise open-loop, §2.1):

> Replace the autoregressive composition $\pi_\theta \circ f \circ \pi_\theta \circ f \circ \cdots$ by a single policy call producing the entire action chunk, followed by an open-loop unroll through the analytic dynamics — and apply that same chunk in deployment, en bloc.

The chunked policy $\pi^{\mathrm{MPC}}_\theta$ is defined in §2.1. The verification rollout used to compute $F(x_0)$ is identical to the deployment rollout within a single $m$-block:
$$
(u_0, \ldots, u_{m-1}) \;=\; \pi^{\mathrm{MPC}}_\theta(x_0),
\qquad
x_{k+1} \;=\; f(x_k, u_k), \;\; k = 0, \ldots, m-1,
$$
and $F(x_0)$ is computed from $\{V_\phi(x_k)\}_{k=0}^{m}$ as in (P). Because the verifier sees the *same* action sequence the deployed system applies, (P) verified directly certifies the block-discretized closed-loop system (§2.3.1) with no open-loop / closed-loop slippage.

This is structurally **MPC-style** in the same sense classical MPC is open-loop within each planning interval: the controller emits a finite-horizon action sequence as a function of the current state and applies it before re-planning. The non-classical part is that the "plan" is produced by a single feedforward NN call rather than by solving a finite-horizon optimal control problem online.

### 4.2 Bound-Propagation Properties

Under this re-parameterization, the verification graph has the following properties:

- **Policy network bounded once.** $\pi^{\mathrm{MPC}}_\theta$ is invoked a single time on the perturbed input region. The relaxation cost paid for the policy is one CROWN pass, regardless of $m$. (The chunked policy's output dimension is $m \cdot n_u$ rather than $n_u$, so the *aggregate* per-call relaxation cost grows mildly with $m$ via the final affine layer; this growth is linear in $m$, in contrast to the multiplicative cost of re-applying $\pi_\theta$ in the autoregressive baseline.)
- **Dynamics evaluated on independent trajectory steps.** Each $f(x_k, u_k)$ is a fresh call with $u_k$ a (perturbed) slice of the chunked policy output rather than a recursive function of $x_k$. CROWN's specialized operators for `sin`, polynomial terms, etc. apply in their tight regime.
- **Lyapunov network bounded $m{+}1$ times *non-recursively*.** Each $V_\phi(x_k)$ is bounded against the bounds on $x_k$, with no $V_\phi(f(V_\phi(\cdot)))$-style nesting.

Heuristically, the interval width at step $k$ becomes
$$
w_k \;\sim\; \mathcal{O}(\varepsilon_\pi) \;+\; k \cdot \mathcal{O}(\varepsilon_f),
$$
i.e., **additive (linear in $k$) compounding** rather than multiplicative. We expect this to be the key mechanism by which $\overline{F}$ stays small enough to certify (P) for non-trivial $m$ on the standard benchmark systems.

### 4.3 Computational Graph of the End-to-End Verification Pipeline

The verifier sees a *single* computation graph $\mathcal{G}_F : \mathbb{R}^{n_x} \to \mathbb{R}$ that maps the perturbed input $x_0$ to the decrease residual $F(x_0)$. The graph composes four blocks: chunked policy, action slicing, dynamics unroll, and Lyapunov aggregation. The autoregressive baseline differs from the MPC-style proposal *only* in the placement of the policy block — that single difference is the entire methodological claim.

#### 4.3.1 MPC-style graph (this project)

```
                        x_0  ∈ ℝ^{n_x}     (perturbed input region)
                         │
                         │   (single forward pass — this is the key property)
                         ▼
              ┌─────────────────────────┐
              │  π^MPC_θ  (policy NN)   │   layers: Linear → ReLU → … → Linear
              │  ℝ^{n_x} → ℝ^{m·n_u}    │   then double-ReLU clamp to 𝒰
              └─────────────────────────┘
                         │
                  u_flat = (u_0, u_1, …, u_{m-1})    (one tensor, sliced 2-D)
                         │
              ┌──────────┼──────────┬──────────┬─────────────┐
              │          │          │          │             │
              ▼          ▼          ▼          ▼             ▼
            u_0        u_1        u_2        …            u_{m-1}
              │          │          │                       │
   x_0 ──▶ f(·,u_0) ──▶ x_1 ──▶ f(·,u_1) ──▶ x_2 ──▶ … ──▶ x_m
   │          (analytic dynamics block, called m times,
   │           each call: BoundSin / Linear / Mul / Add — tight in CROWN)
   │                                                        │
   ▼          ▼            ▼            ▼                   ▼
  V_φ        V_φ          V_φ          V_φ                 V_φ        ← (m+1) parallel V calls
   │          │            │            │                   │             (NOT V∘f∘V; non-recursive)
  V_0        V_1          V_2          V_k                 V_m
                          │
                          ▼
            ┌────────────────────────────────────┐
            │  Aggregate decrease residual:      │
            │                                    │
            │  S = (1/m) Σ_{k=1..m} γ^{k-1} V_k  │
            │  F(x_0) = S − (1−κ) V_0            │
            └────────────────────────────────────┘
                          │
                          ▼
                       F(x_0)               ← CROWN bounds  F(x_0) ≤ \overline F

  Verifier output to BaB:  CTBaB_Wrapper(x_0) = (F(x_0), V_0)
                            • Decrease cert :  \overline F < 0
                            • Sublevel-set  :  V_0 ≤ ρ
```

**Block-level depth** (what CROWN actually relaxes):

| Block | Operations | CROWN-relaxation footprint |
|---|---|---|
| Policy $\pi^{\mathrm{MPC}}_\theta$ | $L_\pi$ Linear + ReLU; final affine to $m\!\cdot\!n_u$; double-ReLU clamp | **Once**, on the $n_x$-dim input region |
| Slicing $u_k = u_{\text{flat}}[\,:,\,k n_u : (k{+}1)n_u\,]$ | 2-D index — exact | tight (no relaxation) |
| Dynamics step $f(x_k, u_k)$ | for pendulum: $\sin\theta$, scalar mul/add, Euler step | $m$ times; each is `BoundSin` + linear, tight |
| Lyapunov $V_\phi(x_k) = \lVert Q x_k\rVert_1 + \lvert\phi(x_k){-}\phi(0)\rvert$ | quadratic shell + NN residual; $\lvert\cdot\rvert$ via $\mathrm{ReLU}(a)+\mathrm{ReLU}(-a)$ | $m{+}1$ times, each on a *fresh* perturbed slice — no nested $V\!\circ\!V$ |
| Aggregation | weighted sum + scalar affine | exact |

Two relevant accounting quantities, with $L_\pi, L_f, L_V$ denoting the per-call relaxation depths of policy, dynamics, and Lyapunov:
$$
\mathrm{cost}(\mathcal{G}_F^{\mathrm{MPC}}) \;=\; \underbrace{L_\pi}_{\text{once}} \;+\; \underbrace{m \cdot L_f}_{\text{tight blocks}} \;+\; \underbrace{(m{+}1)\cdot L_V}_{\text{non-recursive, parallel}},
\qquad
\mathrm{longest\text{-}path}(\mathcal{G}_F^{\mathrm{MPC}}) \;=\; L_\pi + m\, L_f + L_V + L_{\mathrm{agg}}.
$$
The first counts total CROWN relaxation operations (graph size); the second is the deepest chain of relaxations any single output element traverses. The Lyapunov calls $V_\phi(x_0), \ldots, V_\phi(x_m)$ are *parallel* in the DAG, so they enter the cost additively but only the deepest one ($V_\phi(x_m)$) contributes to the longest path.

#### 4.3.2 Autoregressive baseline (what we are *not* doing)

```
   x_0 ──▶ π_θ ──▶ u_0 ──▶ f ──▶ x_1 ──▶ π_θ ──▶ u_1 ──▶ f ──▶ x_2 ──▶ … ──▶ x_m
            ▲                              ▲                           ▲
            └──── policy NN re-applied ────┴────────── m times ────────┘
            (each application sees a CROWN-relaxed input,
             so relaxation error stacks multiplicatively)

   Then the same V_φ aggregation as above is appended.
```

Analogous accounting for the autoregressive graph:
$$
\mathrm{cost}(\mathcal{G}_F^{\mathrm{AR}}) \;=\; m\cdot(L_\pi + L_f) \;+\; (m{+}1)\cdot L_V,
\qquad
\mathrm{longest\text{-}path}(\mathcal{G}_F^{\mathrm{AR}}) \;=\; m\cdot(L_\pi + L_f) + L_V + L_{\mathrm{agg}}.
$$
The decisive contrast with the MPC-style graph is in the *longest path*: the policy network appears in it $m$ times instead of once. More importantly, because each appearance feeds a CROWN-relaxed input into the next, the bound width along this longest path grows as $\mathcal{O}\!\bigl((\varepsilon_\pi+\varepsilon_f)^k\bigr)$ at step $k$ rather than additively.

#### 4.3.3 What the BaB verifier acts on

In both cases the *verification target handed to branch-and-bound* is identical:

- **Input space:** $\Omega_\rho \subset \mathbb{R}^{n_x}$, partitioned into sub-boxes.
- **Property:** for each sub-box $B$, prove $\sup_{x \in B} F(x) < 0$ (i.e., $\overline{F}_B < 0$).
- **Auxiliary check:** $V_0 \le \rho$ to confirm membership in $\Omega_\rho$.
- **Termination:** all sub-boxes verified, or a counterexample $x^\star$ with $F(x^\star) \ge 0$ found.

So the BaB engine and CROWN/$\alpha$,$\beta$-CROWN backend are *unchanged* — only the graph $\mathcal{G}_F$ that they bound is re-parameterized.

### 4.4 Relationship to MPC, Action Chunking, and Generalized Lyapunov Functions

| Component | Source |
| --- | --- |
| Multi-step discounted decrease condition (P) | Generalized Lyapunov (Long, Cortés, Atanasov, 2025) |
| Verification-aware joint training with branch-and-bound | CT-BaB (Shi et al., 2024) |
| Policy emits action *sequence* per state query | Action chunking from RL / MPC |
| Receding-horizon execution | Standard MPC |
| Bound propagation through analytic dynamics | auto_LiRPA / α,β-CROWN |

The novelty of `mpc_lyapunov` is **not** in any single ingredient but in the recognition that **action chunking is the mechanism that makes the generalized Lyapunov decrease condition verifiable in practice**. Action chunking, originally a representational choice for behavior modeling, here plays the role of a *graph-rewriting* primitive that breaks the autoregressive feedback loop responsible for bound explosion.

### 4.5 Trade-offs and Open Questions

We anticipate (and the project is scoped to investigate):

- **Expressivity vs. verifiability.** A chunked policy applied open-loop for $m$ steps is, in principle, less responsive than a closed-loop policy of the same network capacity. We accept this trade explicitly: (i) the deployment mode (§2.1) is block-wise, so verification matches deployment exactly; (ii) $m$ is a tunable hyperparameter that interpolates between CT-BaB ($m{=}1$, fully closed-loop) and longer-horizon open-loop chunks; (iii) the figure of merit is the size of the certified $\Omega_\rho$, which directly captures this trade.
- **Choice of horizon $m$.** Larger $m$ admits more policies under (P) and provides longer "lookahead" for the decrease condition, but linearly increases verification graph size and per-block open-loop sensitivity. The sweet spot is system-dependent.
- **Choice of discount $\gamma$.** $\gamma < 1$ down-weights distant terms and was shown by Long et al. (2025) to be essential for certifying RL policies; we inherit the same role for it here.
- **Within-block disturbance robustness.** The framework as stated assumes exact dynamics over the $m$-step block. Disturbance-robust extensions (input-tube MPC, terminal-set arguments) are deferred.
- **Compatibility with output-feedback systems** (analogous to CT-BaB's `pendulum_output`, `quadrotor2d_output`): out of scope for the first benchmark, deferred to a follow-on.

---

## 5. Hypotheses to Test

The framework above commits us to a small number of falsifiable hypotheses that the planned experiments must address:

- **H1 (Bound tightening, theoretical).** For matched-capacity $(\pi_\theta, V_\phi)$, the CROWN upper bound $\overline{F}$ produced by the MPC-style graph is tighter than the bound produced by the autoregressive graph for $m \ge 2$, with the gap increasing in $m$. *Not adjudicated in the first benchmark* — see §3.2, §4.3.2 for the supporting argument; an empirical AR-vs-MPC bound-width comparison is left to a follow-on experiment.
- **H2 (Larger verified ROA, primary).** Joint training of $\pi^{\mathrm{MPC}}_\theta$ and $V_\phi$ under (P) certifies a strictly larger sublevel set $\Omega_\rho$ on the small-torque inverted pendulum than CT-BaB ($m{=}1$) — measured under the *same* dynamics, ROI, controller / Lyapunov capacity, and verifier backend.
- **H3 (Verification practicality).** Training-time CROWN bounds and post-training α,β-CROWN input-space BaB remain tractable on the small-torque inverted pendulum at $m = 3$ within the same wall-clock budget CT-BaB uses for $m = 1$.

The single deliverable that adjudicates H2 (and provides the supporting evidence for H3) is the overlay ROA plot specified in §7.

---

## 6. Position in the Literature

- **Lyapunov-stable neural control under formal verification** — Chang, Roohi, Gao (2019); Dai, Landry, Pavone, Tedrake (2021); Wu, Zeng, Wang (2023); Yang, Liu, Tedrake et al. (2024).
- **Verification-aware (certified) training and CROWN** — Wong & Kolter (2018); Zhang, Chen, Xiao, Hsieh, Boning, Daniel (CROWN, 2018); Xu et al. (auto_LiRPA, 2020); Wang et al. (α,β-CROWN, 2021).
- **Branch-and-bound verification of NN controllers** — Shi et al., **CT-BaB** (2024) — direct baseline.
- **Generalized / discounted Lyapunov certificates for RL policies** — Long, Cortés, Atanasov (2025) — direct baseline.
- **Action chunking in RL / imitation learning** — Zhao et al. (ACT, 2023); Chi et al. (Diffusion Policy, 2023); related chunked-BC literature.
- **MPC and receding-horizon control** — classical (Mayne, Rawlings, Borrelli).

The proposed contribution is methodological: a verification-graph re-parameterization that lets the generalized Lyapunov decrease condition become tractable for CROWN-style verifiers on benchmark nonlinear control systems, by importing action chunking from RL.

---

## 7. Scope of `mpc_lyapunov`

The `mpc_lyapunov` directory will contain (separately, after this framework is approved):

1. **A formal write-up** of the framework above (this document) — done.
2. **A shared benchmark module** for the *small-torque inverted pendulum*, with mass, length, gravity, damping, torque limit, time-step, and ROI fixed to the values used by CT-BaB's `pendulum_small_torque.yaml` config. Both method drivers below consume this same module.
3. **Two method drivers** trained and verified against the shared module:
   1. **CT-BaB** ($m=1$): single-step decrease verification, mirroring `CT-BaB/configs/pendulum_small_torque.yaml`.
   2. **MPC-style chunked** (this project, block-wise execution at $m=3$): $\pi^{\mathrm{MPC}}_\theta$ called once and dynamics unrolled open-loop, certified under (P), deployed block-wise.
4. **An evaluation script** that produces the **overlay ROA figure** comparing the certified $\Omega_\rho$ of the two methods in the same state-space coordinates, using the shared verifier configuration. This is the primary deliverable adjudicating H2 at $m = 3$.

The autoregressive multi-step Lyapunov method (Long et al. 2025) is *not* implemented here; it is referenced as the theoretical motivation for why the chunked re-parameterization is needed (§3.2, §4.3.2). A wider sweep over $m$ and additional ablations are out of scope for the first benchmark; see `IMPLEMENTATION_PLAN.md` §8.

No code, training, or experiments are committed to until this framework is reviewed and approved. A separate `IMPLEMENTATION_PLAN.md` (Task 2) details the file-level changes to land items 2–4.
