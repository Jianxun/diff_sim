from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import jax.numpy as jnp

from .safe_math import safe_exp, safe_expm1


@dataclass
class Topology:
    num_nodes: int  # includes ground as node 0
    num_vsrc: int

    @property
    def num_state_nodes(self) -> int:
        return self.num_nodes - 1  # exclude ground


def stamp_resistors(num_state_nodes: int, a: jnp.ndarray, b: jnp.ndarray, g: jnp.ndarray) -> jnp.ndarray:
    """Assemble linear conductance matrix G_R for resistors via additive scatter.

    a, b are node indices in [0..N-1], with 0 meaning ground. Only indices >0 map
    to matrix rows/cols (shifted by -1).
    """
    n = num_state_nodes
    G = jnp.zeros((n, n), dtype=jnp.float64)

    def idx(i: jnp.ndarray) -> jnp.ndarray:
        return i - 1  # map node id to state index

    # Diagonal contributions
    diag_a = (a > 0)
    diag_b = (b > 0)
    ia = idx(a)
    ib = idx(b)
    G = G.at[(ia[diag_a], ia[diag_a])].add(g[diag_a])
    G = G.at[(ib[diag_b], ib[diag_b])].add(g[diag_b])

    # Off-diagonal contributions
    both = (a > 0) & (b > 0)
    G = G.at[(ia[both], ib[both])].add(-g[both])
    G = G.at[(ib[both], ia[both])].add(-g[both])

    return G


def diode_currents(a: jnp.ndarray, b: jnp.ndarray, v: jnp.ndarray, Is: jnp.ndarray, n: jnp.ndarray, Vt: jnp.ndarray) -> jnp.ndarray:
    """Per-diode current i_d for v_d = v_a - v_b (nodes >0 use v[...] mapping)."""
    def node_v(i: jnp.ndarray) -> jnp.ndarray:
        return jnp.where(i > 0, v[i - 1], 0.0)

    v_a = node_v(a)
    v_b = node_v(b)
    v_d = v_a - v_b
    z = v_d / (n * Vt)
    return Is * safe_expm1(z)


def diode_conductances(a: jnp.ndarray, b: jnp.ndarray, v: jnp.ndarray, Is: jnp.ndarray, n: jnp.ndarray, Vt: jnp.ndarray) -> jnp.ndarray:
    """Per-diode small-signal g_d = di/dv_d."""
    def node_v(i: jnp.ndarray) -> jnp.ndarray:
        return jnp.where(i > 0, v[i - 1], 0.0)

    v_a = node_v(a)
    v_b = node_v(b)
    v_d = v_a - v_b
    z = v_d / (n * Vt)
    return (Is / (n * Vt)) * safe_exp(z)


def stamp_diode_injections(num_state_nodes: int, a: jnp.ndarray, b: jnp.ndarray, i_d: jnp.ndarray) -> jnp.ndarray:
    """Assemble nonlinear nodal injections from diodes (additive)."""
    n = num_state_nodes
    j = jnp.zeros((n,), dtype=jnp.float64)
    ia = a - 1
    ib = b - 1
    mask_a = a > 0
    mask_b = b > 0
    j = j.at[ia[mask_a]].add(i_d[mask_a])
    j = j.at[ib[mask_b]].add(-i_d[mask_b])
    return j


def stamp_diode_conductance(num_state_nodes: int, a: jnp.ndarray, b: jnp.ndarray, g_d: jnp.ndarray) -> jnp.ndarray:
    """Assemble G_D(v) from per-diode conductances (additive)."""
    return stamp_resistors(num_state_nodes, a, b, g_d)


def build_B(num_state_nodes: int, n_plus: jnp.ndarray, n_minus: jnp.ndarray) -> jnp.ndarray:
    """Build B incidence matrix for M voltage sources (additive scatter)."""
    n = num_state_nodes
    M = n_plus.shape[0]
    B = jnp.zeros((n, M), dtype=jnp.float64)
    ip = n_plus - 1
    im = n_minus - 1
    mask_p = n_plus > 0
    mask_m = n_minus > 0
    cols = jnp.arange(M)
    B = B.at[(ip[mask_p], cols[mask_p])].add(1.0)
    B = B.at[(im[mask_m], cols[mask_m])].add(-1.0)
    return B


def build_C(B: jnp.ndarray) -> jnp.ndarray:
    return B.T



