import jax.numpy as jnp

from diff_sim.stamp import (
    stamp_resistors,
    diode_currents,
    diode_conductances,
    stamp_diode_injections,
    stamp_diode_conductance,
    build_B,
    build_C,
)


def test_resistor_stamp_additivity_parallel():
    # N=3 nodes including ground => N1=2 (nodes 1 and 2)
    n1 = 2
    # Two parallel resistors between 1 and 2, conductances g1, g2
    a = jnp.array([1, 1])
    b = jnp.array([2, 2])
    g = jnp.array([2.0, 3.0])

    G = stamp_resistors(n1, a, b, g)
    # Expected nodal block: [[+5, -5], [-5, +5]]
    assert jnp.allclose(G, jnp.array([[5.0, -5.0], [-5.0, 5.0]]))


def test_resistor_to_ground_only_diagonal():
    n1 = 2
    a = jnp.array([1])
    b = jnp.array([0])  # ground
    g = jnp.array([4.0])
    G = stamp_resistors(n1, a, b, g)
    assert jnp.allclose(G, jnp.array([[4.0, 0.0], [0.0, 0.0]]))


def test_diode_injection_and_conductance_shapes():
    n1 = 2
    # One diode 1 -> 2
    a = jnp.array([1])
    b = jnp.array([2])
    v = jnp.array([0.2, 0.1])  # v1=0.2, v2=0.1 => v_d=0.1
    Is = jnp.array([1e-12])
    n = jnp.array([1.0])
    Vt = jnp.array([0.02585])

    i_d = diode_currents(a, b, v, Is, n, Vt)
    g_d = diode_conductances(a, b, v, Is, n, Vt)

    # Injections
    j = stamp_diode_injections(n1, a, b, i_d)
    # Conductance matrix
    Gd = stamp_diode_conductance(n1, a, b, g_d)

    assert j.shape == (n1,)
    assert Gd.shape == (n1, n1)
    # Signs: + at node a, - at node b
    assert j[0] > 0 and j[1] < 0


def test_vsrc_incidence_B_C():
    n1 = 3
    # Two sources: (1,0) and (2,3)
    n_plus = jnp.array([1, 2])
    n_minus = jnp.array([0, 3])
    B = build_B(n1, n_plus, n_minus)
    C = build_C(B)

    # For source 0 at (1,0): B[1,0] -> row 0 (node 1 -> index 0) is +1
    assert B[0, 0] == 1.0
    # For source 1 at (2,3): B row for node 2 is +1, row for node 3 is -1
    assert B[1, 1] == 1.0
    assert B[2, 1] == -1.0
    # C is transpose
    assert jnp.allclose(C, B.T)


