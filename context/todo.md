# Project Todo List

## Current Sprint — Phase 1: DC Differentiable Kernel

- [ ] P1-T1: Project scaffold (package, tests, lint, JAX float64 config)
  - [x] Create minimal package structure: `diff_sim/`, `tests/`
  - [x] Add `requirements.txt` (jax, jaxlib, numpy, pytest)
  - [x] Enable float64: `jax.config.update('jax_enable_x64', True)`
  - [x] Add smoke test: import package and verify float64 enabled
  - [ ] Add minimal lint/format config (ruff/black) — optional
  - [x] Add README quickstart for setup and running tests
- [x] P1-T2: Stamping primitives for R, Vsrc, Diode + unit tests
  - [x] Define node indexing (0=GND, unknowns are 1..N-1)
  - [x] Implement resistor nodal stamp into dense matrix (COO scatter)
  - [x] Implement diode current injection and small-signal conductance stamp
  - [x] Implement voltage source B/C incidence matrices
  - [x] Add safe numerics helpers: `safe_exp`, `safe_expm1`
  - [x] Unit tests: single R, R divider, diode pair signs, Vsrc incidence
- [ ] P1-T3: MNA assembly with fixed-shape indexing (B, C, COO stamps)
- [ ] P1-T4: Newton solver with damping/line search (fixed max iters)
- [ ] P1-T5: `custom_vjp` implicit differentiation for DC solve
- [x] P1-T6: Small-signal linearization API (expose J = dF/dx at DC)
  - [x] Provide autodiff Jacobian API
  - [x] Provide explicit block-assembly API
- [ ] P1-T7: Validation: residual norms, grad vs finite diff (<=1e-4 rel err)
- [ ] P1-T8: Worked examples (R divider, diode clamp) + doc updates

## Backlog

### Cross-Cutting Concerns
- [ ] Safe numerics: `safe_exp` / `safe_expm1` utilities and tests
- [ ] Deterministic indexing + static shapes for JIT
- [ ] Sparse abstraction design (future swap for dense path)
- [ ] Observability/probe API for node and branch quantities
- [ ] Integration hooks with ASDL/simorc for sweeps & viz

### Phase 2 — Dynamics (C/L), Transient, AC(ω)
- [ ] P2-T1: Dynamic stamps for Capacitor/Inductor
- [ ] P2-T2: Transient driver (BE/TRAP/GEAR2)
- [ ] P2-T3: AC linearization and frequency sweep
- [ ] P2-T4: SPICE comparison harness
- [ ] P2-T5: Gradient-through-time validation

### Phase 3 — Differentiable MOSFET (NN Surrogates)
- [ ] P3-T1: Dataset prep and NN trainer
- [ ] P3-T2: JAX device wrapper for MOSFET
- [ ] P3-T3: DC/AC stamps and Jacobians
- [ ] P3-T4: End-to-end NN device demo

### Phase 4 — Advanced Analysis (Modal, MOR)
- [ ] P4-T1: Modal decomposition and participation factors
- [ ] P4-T2: Model order reduction (ROM) utilities

## Completed Tasks

- [x] Drafted development plan (`differentiable_simulator_plan.md`)
- [x] Created algorithm docs folder and outlines (`doc/algorithm/MNA.md`, `doc/algorithm/stamping.md`)

