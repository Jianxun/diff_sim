from __future__ import annotations

from typing import Callable, Tuple

import jax
import jax.numpy as jnp


def assemble_full_jacobian_explicit(G_lin: jnp.ndarray, B: jnp.ndarray) -> jnp.ndarray:
    """Assemble the full DC Jacobian J from linearized nodal block and B.

    J = [[G_lin, B], [B.T, 0]] where 0 is an MxM zero block.

    Args:
      G_lin: (N1, N1) linearized nodal conductance (e.g., G_R + G_D(v*)).
      B: (N1, M) incidence for voltage sources.

    Returns:
      J: ((N1+M), (N1+M)) block matrix.
    """
    N1, N1b = G_lin.shape
    assert N1 == N1b
    N1b2, M = B.shape
    assert N1b2 == N1
    C = B.T
    Z = jnp.zeros((M, M), dtype=G_lin.dtype)
    top = jnp.concatenate([G_lin, B], axis=1)
    bottom = jnp.concatenate([C, Z], axis=1)
    return jnp.concatenate([top, bottom], axis=0)


def jacobian_autodiff(F: Callable[[jnp.ndarray, dict], jnp.ndarray], x: jnp.ndarray, p: dict) -> jnp.ndarray:
    """Compute J = dF/dx via autodiff.

    Uses forward-mode by default; for larger x, users may prefer reverse-mode.
    """
    return jax.jacfwd(lambda x_: F(x_, p))(x)


def linearize_dc(
    F: Callable[[jnp.ndarray, dict], jnp.ndarray],
    x_star: jnp.ndarray,
    p: dict,
    *,
    method: str = "autodiff",
    G_lin: jnp.ndarray | None = None,
    B: jnp.ndarray | None = None,
) -> jnp.ndarray:
    """Return the DC Jacobian using either 'autodiff' or 'explicit' method.

    - autodiff: returns jacobian_autodiff(F, x_star, p)
    - explicit: requires G_lin and B, returns assemble_full_jacobian_explicit(G_lin, B)
    """
    if method == "autodiff":
        return jacobian_autodiff(F, x_star, p)
    if method == "explicit":
        if G_lin is None or B is None:
            raise ValueError("explicit method requires G_lin and B")
        return assemble_full_jacobian_explicit(G_lin, B)
    raise ValueError(f"unknown method: {method}")


