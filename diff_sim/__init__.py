"""diff_sim: Differentiable circuit simulator (prototype)

This package enables JAX float64 on import for numerical stability.
"""

try:
    # Enable float64 before any other JAX modules are imported
    from jax import config as _jax_config  # type: ignore

    _jax_config.update("jax_enable_x64", True)
except Exception:  # pragma: no cover - JAX not installed in some environments
    # Allow import of the package even if JAX is not present; tests will catch
    pass


def is_float64_enabled() -> bool:
    """Return True if JAX float64 is enabled, False otherwise.

    This checks the JAX runtime configuration if available; otherwise returns False.
    """
    try:
        from jax import config as _jax_config  # type: ignore

        return bool(_jax_config.read("jax_enable_x64"))
    except Exception:
        return False


