import jax
import jax.numpy as jnp

from diff_sim.linearize import assemble_full_jacobian_explicit, jacobian_autodiff, linearize_dc


def test_explicit_vs_autodiff_jacobian_agree_small():
    # Simple 1-node (N1=1), 1-source (M=1) case with linear diode surrogate g_d=0
    N1 = 1
    M = 1
    G_lin = jnp.array([[2.0]])
    B = jnp.array([[1.0]])

    # Residual F(x) where x=[v, i]
    def F(x, p):
        v = x[:N1]
        i = x[N1:]
        e = p["e"]
        # Node KCL: G_lin v + B i
        kcl = G_lin @ v + B @ i
        # Vsrc constraint: B^T v - e
        kvl = B.T @ v - e
        return jnp.concatenate([kcl, kvl], axis=0)

    x = jnp.array([0.1, 0.2])
    p = {"e": jnp.array([0.0])}
    J_auto = jacobian_autodiff(F, x, p)
    J_explicit = assemble_full_jacobian_explicit(G_lin, B)
    assert jnp.allclose(J_auto, J_explicit)


def test_linearize_dc_method_switch():
    N1 = 1
    M = 1
    G_lin = jnp.array([[1.0]])
    B = jnp.array([[1.0]])

    def F(x, p):
        v = x[:N1]
        i = x[N1:]
        e = p["e"]
        return jnp.concatenate([G_lin @ v + B @ i, B.T @ v - e], axis=0)

    x = jnp.array([0.0, 0.0])
    p = {"e": jnp.array([0.0])}

    J1 = linearize_dc(F, x, p, method="autodiff")
    J2 = linearize_dc(F, x, p, method="explicit", G_lin=G_lin, B=B)
    assert jnp.allclose(J1, J2)


