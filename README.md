# diff_sim (prototype)

Minimal scaffold for a differentiable circuit simulator using JAX.

## Quickstart

1. Create and activate a virtual environment
   - macOS/Linux: `python -m venv .venv && source .venv/bin/activate`
2. Upgrade pip and install dependencies
   - `python -m pip install --upgrade pip`
   - `pip install -r requirements.txt`
3. Run tests
   - `pytest -q`

If tests pass, JAX float64 is enabled on import (`diff_sim.is_float64_enabled()` returns True).
