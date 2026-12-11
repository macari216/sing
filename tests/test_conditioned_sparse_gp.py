"""
Quick tests for the fixed-point conditioned sparse GP-SDE (no model fitting)
"""
import os
os.environ["JAX_PLATFORMS"] = "cpu" # run tests on CPU backend

import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
from jax import vmap, jacfwd
from jax import random as jr

import pytest
from functools import partial

from sing.kernels import RBF
from sing.initialization import initialize_zs
from sing.sde import ConditionedSparseGP
from sing.utils.sing_helpers import compute_neg_CE

D, L = 2, 2

# --------------------- Fixtures ---------------------
@pytest.fixture(scope="module")
def fixed_points(): return jnp.array([[0.8, 0.], [-0.8, 0.3]])

@pytest.fixture(scope="module")
def jacobians(): return jnp.stack([-jnp.eye(D), jnp.array([[0., 1.], [-1., -0.5]])])

@pytest.fixture(scope="module")
def drift_params(fixed_points, jacobians):
    return {'length_scales': jnp.array([0.8, 1.0]), 'output_scale': jnp.array(1.2),
            'fixed_points': fixed_points, 'jacobians': jacobians}

@pytest.fixture(scope="module")
def fn():
    return ConditionedSparseGP(initialize_zs(D, 1.5, 3), RBF(latent_dim=D), jitter=1e-6)

@pytest.fixture(scope="module")
def random_post(fn):
    M = fn.zs.shape[0]
    return {'q_u_mu': jr.normal(jr.PRNGKey(0), (D, M)), 'q_u_sigma': 0.1 * jnp.eye(M)[None].repeat(D, 0)}

@pytest.fixture(scope="module")
def marginal_params():
    batch_size, T = 2, 15
    ms = jnp.cumsum(0.1 * jr.normal(jr.PRNGKey(1), (batch_size, T, D)), axis=1)
    Ss = 0.05 * jnp.eye(D)[None, None].repeat(batch_size, 0).repeat(T, 1)
    SSs = 0.02 * jnp.eye(D)[None, None].repeat(batch_size, 0).repeat(T - 1, 1)
    return {'m': ms, 'S': Ss, 'SS': SSs}

# --------------------- Tests ---------------------
def test_aug_gram_matches_kernel_vector(fn, drift_params, fixed_points):
    M = fn.zs.shape[0]
    K_aug = fn._aug_gram(drift_params, fixed_points)
    A = M + L + L * D
    assert K_aug.shape == (A, A)
    assert jnp.all(jnp.linalg.eigvalsh(K_aug) > 0)
    # k_aug evaluated at an inducing point or a fixed point is the matching row of K_aug
    for i, x in [(0, fn.zs[0]), (M, fixed_points[0]), (M + 1, fixed_points[1])]:
        k = fn._aug_kernel_vector(drift_params, x, fixed_points)
        assert jnp.allclose(k, K_aug[i] - fn.jitter * jnp.eye(A)[i], atol=1e-8)

def test_prior_satisfies_constraints(fn, drift_params, fixed_points, jacobians):
    _, cs = fn._constraints(drift_params)
    p_mu, Omega = fn._conditional_prior(fn._aug_gram(drift_params, fixed_points), cs)
    prior_post = {'q_u_mu': p_mu, 'q_u_sigma': Omega[None].repeat(D, 0)}
    f_mean = lambda x: fn.get_posterior_f_mean(prior_post, drift_params, x[None])[0]
    for s, J in zip(fixed_points, jacobians):
        assert jnp.allclose(f_mean(s), 0., atol=1e-3)
        assert jnp.allclose(jacfwd(f_mean)(s), J, atol=1e-3)
    assert jnp.all(fn.get_posterior_f_var(prior_post, drift_params, fixed_points) < 1e-3)
    assert jnp.allclose(fn.prior_term(drift_params, prior_post), 0., atol=1e-4)

def test_expectations_match_monte_carlo(fn, drift_params, random_post):
    key, t = jr.PRNGKey(0), jnp.zeros(1)
    m, S = jnp.array([0.3, -0.2]), jnp.array([[0.2, 0.05], [0.05, 0.1]])
    xs = jr.multivariate_normal(jr.PRNGKey(2), m, S, (50_000,))
    f_mean = fn.get_posterior_f_mean(random_post, drift_params, xs) # (N, D)
    f_var = fn.get_posterior_f_var(random_post, drift_params, xs)
    jac = vmap(jacfwd(lambda x: fn.get_posterior_f_mean(random_post, drift_params, x[None])[0]))(xs[:5_000])

    Ef = fn.f(drift_params, key, t, m, S, random_post)
    Eff = fn.ff(drift_params, key, t, m, S, random_post)
    Edfdx = fn.dfdx(drift_params, key, t, m, S, random_post)
    assert Ef.shape == (D,) and Eff.shape == () and Edfdx.shape == (D, D)
    assert jnp.allclose(Ef, f_mean.mean(0), rtol=2e-2, atol=2e-2)
    assert jnp.allclose(Eff, jnp.sum(f_mean**2 + f_var, 1).mean(), rtol=2e-2)
    assert jnp.allclose(Edfdx, jac.mean(0), rtol=5e-2, atol=5e-2)

def test_expectations_at_zero_covariance(fn, drift_params, random_post):
    key, t = jr.PRNGKey(0), jnp.zeros(1)
    m, S0 = jnp.array([0.3, -0.2]), 1e-12 * jnp.eye(D)
    f_mean = lambda x: fn.get_posterior_f_mean(random_post, drift_params, x[None])[0]
    assert jnp.allclose(fn.f(drift_params, key, t, m, S0, random_post), f_mean(m), atol=1e-6)
    assert jnp.allclose(fn.dfdx(drift_params, key, t, m, S0, random_post), jacfwd(f_mean)(m), atol=1e-5)
    E_ff = jnp.sum(f_mean(m)**2 + fn.get_posterior_f_var(random_post, drift_params, m[None])[0])
    assert jnp.allclose(fn.ff(drift_params, key, t, m, S0, random_post), E_ff, atol=1e-5)

def test_update_maximizes_elbo(fn, drift_params, marginal_params):
    batch_size, T, _ = marginal_params['m'].shape
    M = fn.zs.shape[0]
    t_grid = jnp.linspace(0., 1., T)
    trial_mask = jnp.ones((batch_size, T), dtype=bool)
    inputs = jnp.ones((batch_size, T, 1))
    input_effect = 0.5 * jnp.ones((D, 1))
    gp_post = fn.update_dynamics_params(jr.PRNGKey(0), t_grid, marginal_params, trial_mask, drift_params, inputs, input_effect)
    assert gp_post['q_u_mu'].shape == (D, M) and gp_post['q_u_sigma'].shape == (D, M, M)
    assert jnp.all(jnp.linalg.eigvalsh(gp_post['q_u_sigma']) > 0)

    # q_u_mu from the closed-form update is a stationary point of E_q[log p(x)] - KL[q(u)||p(u)]
    init_params = {'mu0': jnp.zeros((batch_size, D)), 'V0': jnp.eye(D)[None].repeat(batch_size, 0)}
    def elbo_terms(q_u_mu):
        post = {**gp_post, 'q_u_mu': q_u_mu}
        neg_CE = vmap(partial(compute_neg_CE, t_grid, fn, post, drift_params, input_effect=input_effect, sigma=1.))(
            init_params, jr.split(jr.PRNGKey(0), batch_size), marginal_params, inputs, trial_mask).sum()
        return neg_CE + fn.prior_term(drift_params, post)
    g = jax.grad(elbo_terms)(gp_post['q_u_mu'])
    g0 = jax.grad(elbo_terms)(jnp.zeros_like(gp_post['q_u_mu']))
    assert jnp.linalg.norm(g) < 1e-4 * jnp.linalg.norm(g0)

def test_drift_params_gradients(fn, drift_params, marginal_params):
    batch_size, T, _ = marginal_params['m'].shape
    t_grid = jnp.linspace(0., 1., T)
    trial_mask = jnp.ones((batch_size, T), dtype=bool)
    def loss(drift_params):
        gp_post = fn.update_dynamics_params(jr.PRNGKey(0), t_grid, marginal_params, trial_mask, drift_params, jnp.zeros((batch_size, T, 1)), jnp.zeros((D, 1)))
        return fn.prior_term(drift_params, gp_post)
    grads = jax.grad(loss)(drift_params)
    assert all(jnp.all(jnp.isfinite(g)) for g in jax.tree_util.tree_leaves(grads))
