# Project Memory

## Project Overview
Differentiable circuit simulator in JAX using Modified Nodal Analysis (MNA). Phase 1 targets DC operating point for resistors, diodes, and DC sources with end-to-end differentiability and exposure of the Jacobian/small-signal linearization. Later phases add dynamics (C/L), AC(ω), and NN-based MOSFET models.

## Current State
- Development plan documented in `differentiable_simulator_plan.md`.
- Algorithm docs folder created at `doc/algorithm/`.
- `doc/algorithm/MNA.md` and `doc/algorithm/stamping.md` to capture mathematical formulation and stamping details (to be authored now).
- P1-T1 scaffold completed: package, requirements, float64-on-import, smoke test, README.
- P1-T2 implemented: additive stamping for R/diode, B/C incidence; safe numerics utilities.
- P1-T6 implemented: dual Jacobian APIs (explicit block assembly and autodiff) with cross-check tests.
- Test suite passing (8/8).

## Key Decisions
- Use JAX with float64 enabled; prefer shape-stable, JIT-friendly code.
- MNA unknown vector `x = [V_1..V_{N-1}, I_Vsrc_1..I_Vsrc_M]` with node 0 as ground.
- Diode model will be smooth and differentiable (Shockley with safe exponential); avoid hard ideal-diode discontinuities.
- Newton solver with damping/line search, fixed iteration budget via `lax.while_loop`.
- Gradients via implicit differentiation (`custom_vjp`), using `J^T λ = ∂L/∂x` and `∂L/∂p = - (∂F/∂p)^T λ`.
- Provide small-signal linearization at DC (ω=0) by exposing `J = ∂F/∂x`.
- Safe functions used: `safe_exp`, `safe_expm1` for Shockley diode stability.
- Initial guess policy: start from zeros for `v` and `i_V`; enable optional homotopy if convergence is fragile.
- Phase 1 default linear solve: dense (assume small/medium circuits); revisit sparse paths after profiling.
 - No CI initially (prototype/study phase); local development until Phase 1 stabilizes.
 - Provide dual Jacobian methods: (1) explicit assembly from stamps; (2) autodiff of residual. Keep both APIs to cross-check and to support future differentiable device models (e.g., NN MOSFETs).

## Open Questions
- Whether to depend on `jaxopt` for solver utilities or implement Newton entirely in pure JAX.
- Expected problem sizes to prioritize dense vs. sparse linear solves in Phase 1 (defaulting to dense initially).
- Precise diode smoothing parameters (e.g., safe-exp threshold) and numerical tolerances for tests.
- Backends to target (CPU/GPU) and required complex128 support for AC.
