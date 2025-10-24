# Modified Nodal Analysis (MNA) — DC and Differentiable Formulation

## Variables and Dimensions
- Nodes: indices {0, 1, ..., N−1}, where node 0 is ground. Unknown node voltages are `v ∈ ℝ^{N−1}` for nodes 1..N−1.
- Independent voltage sources: M sources, each introduces an auxiliary branch current unknown. Denote `i_V ∈ ℝ^M`.
- Unknown vector: `x = [v; i_V] ∈ ℝ^{(N−1)+M}` with a fixed, deterministic ordering.

For each voltage source k between nodes (n⁺, n⁻), define the incidence column in `B ∈ ℝ^{(N−1)×M}` as:
- `B[n⁺, k] = 1` if n⁺ ≠ 0; `B[n⁻, k] = −1` if n⁻ ≠ 0; zeros elsewhere.
- Let `C = Bᵀ ∈ ℝ^{M×(N−1)}`.

## Element Sets and Constitutive Laws (Phase 1)
- Resistors: set R. For element r between nodes (a, b) with resistance `R_r`, conductance `g_r = 1/R_r`.
- Diodes: set D. For element d between nodes (a, b), diode voltage `v_d = v_a − v_b` and current
  \[ i_d(v_d; p_d) = I_s\,\mathrm{safe\_expm1}\!\left(\tfrac{v_d}{n V_T}\right), \quad g_d(v_d; p_d) = \tfrac{\partial i_d}{\partial v_d} = \tfrac{I_s}{n V_T}\,\mathrm{safe\_exp}\!\left(\tfrac{v_d}{n V_T}\right) \]
  with parameters `p_d = (I_s, n, V_T)`.
- Independent DC voltage sources: set V. Source k enforces `v_{n⁺} − v_{n⁻} = e_k`.

Typical diode parameter scales: `I_s ∈ [1e−15, 1e−12] A`, `n ≈ 1–2`, `V_T ≈ 25.85 mV` at 300 K. These guide tolerances and safe-exp thresholds.

Numerical safety for exponentials is handled by smooth, piecewise-stable functions `safe_exp` and `safe_expm1` (see Stamping doc) to avoid overflow and preserve differentiability.

## KCL/KVL and Residual Definition
Let the netlist define all elements with fixed shapes (counts |R|, |D|, |V|). The DC operating point solves the residual equation
\[ F(x, p) = 0, \quad x = \begin{bmatrix} v \\ i_V \end{bmatrix}. \]
We write F in two blocks:
- Node KCL at each non-ground node i:
  \[ F_{\text{KCL},i}(v, i_V; p) = \sum_{r\in R_i} g_r\,(v_i - v_j) + \sum_{d\in D_i} s_{i,d}\, i_d(v_{a(d)}-v_{b(d)}; p_d) + (B\,i_V)_i - s_i(p) \]
  where `R_i` are resistors incident on node i, `D_i` are diodes incident on node i, `s_{i,d} ∈ {+1,−1}` is +1 if diode d’s current leaves node i (i=a) and −1 if it enters (i=b). For Phase 1 we typically have no independent current injections, so `s_i(p)=0`.
- Voltage source constraints (KVL rows): for each source k,
  \[ F_{\text{Vsrc},k}(v; p) = (C\,v)_k - e_k(p) = 0. \]

All sums exclude ground (node 0). Matrices/vectors only index nodes 1..N−1; stamps to ground are implicitly handled by skipping row/col 0.

Collecting terms, the residual takes the compact MNA form
\[ F(x,p) = \begin{bmatrix} K(v; p) + B\,i_V \\ C\,v - e(p) \end{bmatrix} = 0, \]
where `K(v; p)` aggregates all element currents written as nodal injections (resistive linear part plus diode nonlinear part).

A useful linear–nonlinear split for the node block is
\[ K(v; p) = G_R\,v + j_D(v; p), \]
with `G_R ∈ ℝ^{(N−1)×(N−1)}` the conductance matrix from all resistors, and `j_D(v; p)` the nonlinear diode current injections assembled at nodes.

## Jacobian and Newton Step
Define the Jacobian with respect to `x`:
\[ J(x,p) = \frac{\partial F}{\partial x}(x,p) = \begin{bmatrix} \frac{\partial K}{\partial v}(v;p) & B \\ C & 0 \end{bmatrix} = \begin{bmatrix} G_R + G_D(v;p) & B \\ C & 0 \end{bmatrix}, \]
where `G_D(v;p)` is the diode small-signal conductance matrix assembled from per-diode `g_d(v_d; p_d)`:
- For diode d between (a,b) with conductance `g_d`, stamp to nodal block: `(+g_d, +g_d, −g_d, −g_d)` at (a,a), (b,b), (a,b), (b,a) for non-ground nodes.

Newton iteration at iterate `x^{(t)}` solves
\[ J(x^{(t)},p)\,\Delta x^{(t)} = -F(x^{(t)},p), \quad x^{(t+1)} = x^{(t)} + \alpha^{(t)} \Delta x^{(t)}, \]
with damping `\alpha^{(t)} ∈ (0,1]` chosen by a differentiable backtracking strategy and a fixed iteration budget for shape stability.

## Implicit Differentiation (Custom VJP)
Let `x*(p)` be the converged solution satisfying `F(x*,p)=0`. For a scalar loss `L(x*, p)`, the gradient via the Implicit Function Theorem uses the adjoint `λ` solving
\[ J(x*,p)^\top \lambda = \frac{\partial L}{\partial x}(x*,p). \]
Then
\[ \frac{\partial L}{\partial p} = -\left( \frac{\partial F}{\partial p}(x*,p) \right)^\top \! \lambda + \frac{\partial L}{\partial p}\Big|_{\text{explicit}}. \]
Here, `∂F/∂p` collects parameter effects through elements (e.g., `I_s`, `R_r`, source values `e_k`). This VJP is implemented without unrolling Newton in the backward pass.

Examples for `∂F/∂p` at the DC solution (use the same nodal stamping patterns):
- Resistor r: with `g_r = 1/R_r`, we have `∂K/∂g_r = S_r v`, where `S_r` is the 2×2 resistor stamp expanded into the nodal matrix (`+1` on aa and bb, `−1` on ab and ba). Chain rule: `∂g_r/∂R_r = −1/R_r^2`.
- Diode d: let `z = v_d/(n V_T)`. Then `∂i_d/∂I_s = safe_expm1(z)`, `∂i_d/∂n = −(v_d/(n^2 V_T))⋅ I_s ⋅ safe_exp(z)`, `∂i_d/∂V_T = −(v_d/(n V_T^2))⋅ I_s ⋅ safe_exp(z)`. Map these nodal injections with the same +/− pattern as in the diode residual.
- Voltage source k: `∂F_{Vsrc,k}/∂e_k = −1` in the k-th constraint row (zero elsewhere).

## Small-Signal Linearization at DC (ω = 0)
At the DC operating point `x*`, the linearized (incremental) MNA is
\[ \begin{bmatrix} G_{\text{lin}} & B \\ C & 0 \end{bmatrix} \begin{bmatrix} \Delta v \\ \Delta i_V \end{bmatrix} = \begin{bmatrix} \Delta s \\ \Delta e \end{bmatrix}, \quad G_{\text{lin}} = G_R + G_D(v*; p). \]
For Phase 1 we can expose `J = ∂F/∂x(x*,p)` and provide probe utilities that map `(\Delta v, \Delta i_V)` to user observables (node voltages, branch currents). AC(ω) generalizes this later by adding dynamic stamps.

## Shape Stability and Determinism
- The counts (N−1) and M, device arrays, and index tensors are fixed per compiled netlist, ensuring static shapes under JIT.
- All control flow (Newton iterations, line search) uses `lax.while_loop`/`lax.cond` with fixed maximum iterations.
- Numerically sensitive functions (exponentials, divisions) use smooth, bounded variants to avoid NaNs/Infs and keep gradients finite.
- Line search is implemented with `lax.cond` branches and a fixed inner iteration cap to preserve static shapes.
