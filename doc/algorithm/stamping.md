# Stamping Outline (Phase 1)

## Indexing and Incidence
- Nodes indexed {0..N−1}, ground is 0; unknown voltages are nodes 1..N−1.
- Voltage sources form matrices `B ∈ ℝ^{(N−1)×M}` and `C = Bᵀ`.
- Maintain fixed-shape integer index arrays for vmapped stamping (COO-style indices and values).
- Skip stamps involving ground (node 0); only nodes 1..N−1 index rows/cols of the nodal blocks.

## Resistor (between nodes a, b, conductance g)
Contributes to nodal block `G_R`:
- If a≠0: `(+g)` at (a,a)
- If b≠0: `(+g)` at (b,b)
- If a,b≠0: `(-g)` at (a,b) and (b,a)

## Diode (between nodes a, b)
Nonlinear current `i_d(v_d)` with `v_d = v_a − v_b`.
- Sign convention: current is defined positive from a → b.
- Residual injections at nodes:
  - a: `+ i_d(v_d)`
  - b: `− i_d(v_d)`
- Jacobian (small-signal conductance) `g_d = ∂i_d/∂v_d` stamps into `G_D` with the same pattern as a resistor of conductance `g_d`.
- Use safe exponential functions for `i_d` and `g_d` to avoid overflow and preserve differentiability.

## Independent Voltage Source (k between n⁺, n⁻ with value e_k)
- KCL coupling via `B`: node block gets `B i_V` term.
- Constraint row: `C v = e` (one row per source). Jacobian cross-blocks are `B` and `C`.
- Residual form: the node block includes `+ B i_V`; the constraint residual is `C v − e`.

## Assembly Notes
- Vectorize per-element computations with `vmap`. Aggregate with `segment_sum`/scatter-add into preallocated dense arrays.
- Keep data structures static-size within a compiled netlist; use padding if necessary for JIT stability.
- Separate linear `G_R` from nonlinear `j_D(v)` to reuse structure in Newton and small-signal linearization.

## Numerical Safety and Differentiability
- `safe_exp(z)`: smoothly transitions to linear growth beyond a threshold to prevent overflow, continuous in value and slope.
- `safe_expm1(z)`: prefer for Shockley `exp(z)−1` at small z.
- Avoid hard clipping or non-differentiable branches; prefer `softplus`-based smooth clamps when needed.
