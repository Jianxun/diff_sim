from __future__ import annotations

import jax.numpy as jnp


def safe_exp(z: jnp.ndarray, threshold: float = 50.0) -> jnp.ndarray:
    """A numerically safe exponential with a smooth linear tail.

    For z <= threshold: returns exp(z)
    For z > threshold: returns exp(threshold) * (1 + (z - threshold))

    This preserves continuity of value and first derivative at the threshold.
    """
    exp_t = jnp.exp(threshold)
    linear_tail = exp_t * (1.0 + (z - threshold))
    return jnp.where(z > threshold, linear_tail, jnp.exp(z))


def safe_expm1(z: jnp.ndarray, threshold: float = 50.0) -> jnp.ndarray:
    """A numerically safe expm1 with a smooth linear tail for large z.

    For small |z|, jnp.expm1 is already stable. For large positive z, mimic the
    safe_exp tail: exp(threshold)*(1 + (z - threshold)) - 1.
    """
    exp_t = jnp.exp(threshold)
    tail = exp_t * (1.0 + (z - threshold)) - 1.0
    regular = jnp.expm1(z)
    return jnp.where(z > threshold, tail, regular)



