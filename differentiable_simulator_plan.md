# Differentiable Simulator Development Plan

## Phase 1 — DC-only Differentiable Kernel (R + Shockley Diode)

### Goals
- JAX-based MNA engine that solves DC operating point for circuits with resistors, Shockley diodes (safe exp/expm1), DC sources.
- End-to-end differentiability: gradients of node voltages and scalar objectives with respect to component parameters.
- Expose Jacobian and linearized small-signal matrix for AC(0) analysis.
- Deterministic, JIT-compiled, shape-stable, autodiff-friendly code.

### Acceptance Tests
- Unit circuits: R divider, R-diode clamp, diode pair, diode ladder.
- Newton convergence verified via residual norms.
- Gradients vs finite differences (≤1e-4 relative error).
- Linearization verified with analytical g_d values.

### Minimal APIs
```python
class Netlist: ...
class Resist: ...
class Diode: ...
class VSrc: ...
class SolveOptions: ...

def assemble_dc(netlist) -> (F, x0, params, structure): ...  # structure holds fixed indices (B, C, stamps)
def newton_solve(F, x0, params, options): ...
def linearize(F, x_star, params): ...
def small_signal_gain(J, probe_fn): ...
```

### Math & Implementation Notes
- MNA vector: x = [V_nodes, I_sources].
- Residual: F(x,p) = 0.
- Use safe exponential for diode current.
- Differentiable Newton via custom_vjp and IFT.
- Linearization: J = dF/dx at solution.
- Shapes for B, C, and stamp index tensors are fixed by the compiled netlist for JIT stability.

### Tickets
1. Stamping primitives for R, Vsrc, Diode.
2. System assembly for MNA.
3. Newton solver with backtracking.
4. Custom VJP wrapper.
5. Validation and gradient checking.
6. Worked example (1×R + 1×Vsrc) to verify indexing and sign conventions.

---

## Phase 2 — Dynamics (C, L) + Transient + AC(ω)

### Goals
- Add capacitors and inductors to MNA.
- Implement transient analysis (BE, TRAP, GEAR2).
- Implement AC linearization around DC bias.
- Compare with SPICE.

### Acceptance Tests
- RC step response within 1% vs SPICE.
- RLC resonance f0 and ζ within 1–2%.
- Stable gradients through time.

### Minimal APIs
```python
class Capacitor: ...
class Inductor: ...
class TransientOptions: ...

def step_dc(...): ...
def step_transient(...): ...
def simulate_transient(...): ...
def ac_linearize(...): ...
def ac_solve(...): ...
```

### Math & Implementation Notes
- Time discretization via BE/TRAP/GEAR.
- AC: solve (G + jωC)v = b.

### Tickets
1. Dynamic stamps for C/L.
2. Transient loop implementation.
3. AC analysis and frequency sweep.
4. SPICE comparison utilities.
5. Gradient-through-time validation.

---

## Phase 3 — Differentiable MOSFET Device Models (NN Surrogates)

### Goals
- Introduce MOSFETs modeled by small neural networks.
- Support DC and AC behavior with differentiable currents and charges.
- Physics-informed constraints for monotonicity and smoothness.

### Acceptance Tests
- Id–Vds, Id–Vgs match reference within 1% MAPE.
- Common-source amplifier bias and gain match within tolerance.
- Successful gradient-based optimization of bias resistor.

### Minimal APIs
```python
class NNMOS: ...
def mos_iv(...): ...
def mos_charges(...): ...
def stamp_mos_dc(...): ...
```

### Tickets
1. Dataset and NN trainer.
2. Device wrapper in JAX.
3. Stamps and Jacobians.
4. End-to-end NN device demo.

---

## Phase 4 — Advanced Analysis (Modal Analysis, MOR)

### Goals
- Build state-space representation and perform modal decomposition.
- Extract poles/zeros and participation factors.
- Reduce-order models with preserved behavior.

### Acceptance Tests
- RC/RLC poles match analytical results.
- Nonlinear bias linearization matches expected dynamics.
- Reduced-order models maintain accuracy.

### Minimal APIs
```python
def linearize_state_space(...): ...
def modal_decompose(...): ...
def mode_participation(...): ...
def reduce_order(...): ...
```

---

## Cross-Cutting Concerns
- Numerical stability: safe exponentials, line search, homotopy.
- Deterministic indexing and fixed shapes for JIT.
- Sparse matrix abstraction for future optimization.
- Observability API for probing voltages/currents.
- Integration with ASDL and simorc for sweeps and visualization.

---

## Agentic Work Tickets
- **P1-T1:** Project scaffold setup.
- **P1-T2:** Stamps (R, Vsrc, Diode) + tests.
- **P1-T3:** MNA assembly and indexing.
- **P1-T4:** Newton solver + custom_vjp.
- **P1-T5:** Small-signal linearization.
- **P2-T1:** Dynamic stamps for C/L.
- **P2-T2:** Transient driver.
- **P2-T3:** AC frequency sweep.
- **P2-T4:** SPICE comparison harness.
- **P3-T1:** NN MOSFET trainer.
- **P3-T2:** NN MOSFET device wrapper.
- **P3-T3:** End-to-end demo.
- **P4-T1:** Modal decomposition.
- **P4-T2:** Model order reduction.

---

## Risks & Guardrails
- Piecewise models break differentiability — use smooth approximations.
- Avoid branching in solver logic.
- Keep JAX shapes static.
- Frequency response in Phase 1 is DC-only — AC(ω) comes later.
