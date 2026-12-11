"""
Quick tests for the RFF GP-SDE (no model fitting)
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

from sing.utils.general_helpers import (rff_features, rff_first_moments, rff_second_moment,
                                        build_A_v, build_lambda, conditioned_prior)
from sing.initialization import initialize_rff_features
from sing.sde import ScalableGP

D, M, L = 2, 16, 2

# --------------------- Fixtures ---------------------
@pytest.fixture(scope="module")
def fixed_points(): return jnp.array([[1., 0.], [-1., 0.5]])

@pytest.fixture(scope="module")
def jacobians(): return jnp.stack([-jnp.eye(D), jnp.array([[0., 1.], [-1., -0.5]])])

@pytest.fixture(scope="module")
def drift_params(fixed_points, jacobians):
    return {'length_scales': jnp.array(1.5), 'log_output_scale': jnp.log(2.),
            'fixed_points': fixed_points, 'jacobians': jacobians, 'log_lambda_fp': jnp.log(1e-4)}

@pytest.fixture(scope="module")
def marginal_params():
    batch_size, T = 2, 20
    ms = jnp.cumsum(0.1 * jr.normal(jr.PRNGKey(0), (batch_size, T, D)), axis=1)
    Ss = 0.1 * jnp.eye(D)[None, None].repeat(batch_size, 0).repeat(T, 1)
    SSs = 0.05 * jnp.eye(D)[None, None].repeat(batch_size, 0).repeat(T - 1, 1)
    return {'m': ms, 'S': Ss, 'SS': SSs}

def make_fn(per_output=False, condition=True, learn=True, fixed_points=None, jacobians=None):
    if learn:
        return ScalableGP(D, M // 2, per_output_lengthscales=per_output, condition_on_fixed_points=condition, lambda_fp=None)
    return ScalableGP(D, M // 2, per_output_lengthscales=per_output, condition_on_fixed_points=condition,
                      fixed_points=fixed_points, jacobians=jacobians)

def fit_post(fn, drift_params, marginal_params, input_effect=None):
    batch_size, T, _ = marginal_params['m'].shape
    t_grid = jnp.linspace(0., 2., T)
    trial_mask = jnp.ones((batch_size, T), dtype=bool)
    inputs = jnp.ones((batch_size, T, 1))
    if input_effect is None:
        input_effect = jnp.zeros((D, 1))
    return fn.update_dynamics_params(jr.PRNGKey(0), t_grid, marginal_params, trial_mask, drift_params, inputs, input_effect)

# --------------------- Helpers ---------------------
def qmc_samples(feature_type='paired', seed=0):
    """M features of either type: M frequencies for 'cos', M/2 frequencies for 'paired'"""
    n_freq = M if feature_type == 'cos' else M // 2
    return initialize_rff_features(n_freq, D, seed=seed, feature_type=feature_type)

@pytest.mark.parametrize("feature_type", ['cos', 'paired'])
def test_qmc_samples(feature_type):
    omegas, biases = qmc_samples(feature_type)
    assert omegas.shape == (M, D) and biases.shape == (M,)
    if feature_type == 'cos':
        assert jnp.all((biases >= 0) & (biases < 2 * jnp.pi))
    else:
        assert jnp.allclose(omegas[:M // 2], omegas[M // 2:])
        assert jnp.allclose(biases, jnp.concatenate([jnp.zeros(M // 2), -0.5 * jnp.pi * jnp.ones(M // 2)]))
    omegas2, _ = qmc_samples(feature_type)
    assert jnp.allclose(omegas, omegas2)

def test_paired_features_exact_at_zero_lag():
    omegas, biases = qmc_samples('paired')
    xs = jr.normal(jr.PRNGKey(3), (10, D))
    phi = rff_features(xs, omegas, biases, 2.)
    assert jnp.allclose(jnp.sum(phi**2, -1), 4.) # phi(x)^T phi(x) = output_scale^2

@pytest.mark.parametrize("feature_type", ['cos', 'paired'])
def test_moments_match_monte_carlo(feature_type):
    omegas, biases = qmc_samples(feature_type)
    m, S = jnp.array([0.3, -0.2]), jnp.array([[0.2, 0.05], [0.05, 0.1]])
    xs = jr.multivariate_normal(jr.PRNGKey(1), m, S, (200_000,))
    phi = rff_features(xs, omegas, biases, 2.)
    dphi = vmap(jacfwd(partial(rff_features, omegas=omegas, biases=biases, output_scale=2.)))(xs)

    E_phi, E_dphi = rff_first_moments(m, S, omegas, biases, 2.)
    E_phiphiT = rff_second_moment(m, S, omegas, biases, 2.)
    assert E_phi.shape == (M,) and E_dphi.shape == (M, D) and E_phiphiT.shape == (M, M)
    assert jnp.allclose(E_phi, phi.mean(0), atol=2e-2)
    assert jnp.allclose(E_dphi, dphi.mean(0), atol=2e-2)
    assert jnp.allclose(E_phiphiT, phi.T @ phi / len(xs), atol=2e-2)

@pytest.mark.parametrize("feature_type", ['cos', 'paired'])
def test_moments_at_zero_covariance(feature_type):
    omegas, biases = qmc_samples(feature_type)
    m = jnp.array([0.3, -0.2])
    phi = rff_features(m, omegas, biases, 2.)
    assert jnp.allclose(rff_first_moments(m, jnp.zeros((D, D)), omegas, biases, 2.)[0], phi)
    assert jnp.allclose(rff_second_moment(m, jnp.zeros((D, D)), omegas, biases, 2.), jnp.outer(phi, phi))

def test_conditioned_prior(fixed_points, jacobians):
    omegas, biases = qmc_samples()
    A, v = build_A_v(fixed_points, jacobians, omegas, biases, 2.)
    assert A.shape == (L * (1 + D), M) and v.shape == (D, L * (1 + D))

    Lambda = build_lambda(L, D, 1e-8, 1e-8)
    assert Lambda.shape == (L * (1 + D),)
    mu_w, P0 = conditioned_prior(A, v, Lambda)
    assert mu_w.shape == (D, M) and P0.shape == (M, M)
    assert jnp.allclose(A @ mu_w.T, v.T, atol=1e-4) # prior mean satisfies the constraints

# --------------------- ScalableGP ---------------------
@pytest.mark.parametrize("per_output", [False, True])
def test_scaled_omegas_shape(drift_params, per_output):
    fn = make_fn(per_output)
    F = D if per_output else 1
    for ls in [jnp.array(1.5), jnp.ones(D), jnp.ones((D, D))] if per_output else [jnp.array(1.5), jnp.ones(D)]:
        assert fn._scaled_omegas({**drift_params, 'length_scales': ls}).shape == (F, M, D)

@pytest.mark.parametrize("per_output", [False, True])
@pytest.mark.parametrize("condition", [False, True])
def test_prior_shapes(drift_params, per_output, condition):
    fn = make_fn(per_output, condition)
    mu_w, P0 = fn._prior(drift_params)
    assert mu_w.shape == (D, M)
    assert P0.shape[1:] == (M, M)
    if not condition:
        assert jnp.allclose(mu_w, 0.) and jnp.allclose(P0[0], jnp.eye(M))

def test_fixed_vs_learned_fixed_points(drift_params, fixed_points, jacobians):
    fn_learned = make_fn()
    fn_fixed = ScalableGP(D, M // 2, fixed_points=fixed_points, jacobians=jacobians, lambda_fp=1e-4)
    params_fixed = {'length_scales': drift_params['length_scales'], 'log_output_scale': drift_params['log_output_scale']}
    mu1, P1 = fn_learned._prior(drift_params)
    mu2, P2 = fn_fixed._prior(params_fixed)
    assert jnp.allclose(mu1, mu2) and jnp.allclose(P1, P2)

@pytest.mark.parametrize("per_output", [False, True])
def test_update_dynamics_params(drift_params, marginal_params, per_output):
    fn = make_fn(per_output)
    gp_post = fit_post(fn, drift_params, marginal_params)
    assert gp_post['q_w_mu'].shape == (D, M)
    assert gp_post['q_w_sigma'].shape == (D, M, M)
    assert jnp.allclose(gp_post['q_w_sigma'], jnp.swapaxes(gp_post['q_w_sigma'], -1, -2))
    assert jnp.all(jnp.linalg.eigvalsh(gp_post['q_w_sigma']) > 0)
    assert jnp.all(jnp.isfinite(gp_post['q_w_mu']))

def test_input_effect_changes_posterior(drift_params, marginal_params):
    fn = make_fn()
    post0 = fit_post(fn, drift_params, marginal_params)
    post1 = fit_post(fn, drift_params, marginal_params, input_effect=jnp.ones((D, 1)))
    assert not jnp.allclose(post0['q_w_mu'], post1['q_w_mu'])
    assert jnp.allclose(post0['q_w_sigma'], post1['q_w_sigma'])

@pytest.mark.parametrize("per_output", [False, True])
def test_expectations(drift_params, marginal_params, per_output):
    fn = make_fn(per_output)
    gp_post = fit_post(fn, drift_params, marginal_params)
    key, t = jr.PRNGKey(0), jnp.zeros(1)
    m, S = jnp.array([0.3, -0.2]), 0.1 * jnp.eye(D)

    Ef = fn.f(drift_params, key, t, m, S, gp_post)
    Eff = fn.ff(drift_params, key, t, m, S, gp_post)
    Edfdx = fn.dfdx(drift_params, key, t, m, S, gp_post)
    assert Ef.shape == (D,) and Eff.shape == () and Edfdx.shape == (D, D)
    assert Eff >= jnp.sum(Ef**2) # Jensen

    # at S -> 0 and q_w_sigma = 0, the expectations reduce to the posterior mean drift and its Jacobian
    S0 = 1e-12 * jnp.eye(D)
    post_mean_only = {**gp_post, 'q_w_sigma': jnp.zeros_like(gp_post['q_w_sigma'])}
    f_mean = lambda x: fn.get_posterior_f_mean(gp_post, drift_params, x[None])[0]
    assert jnp.allclose(fn.f(drift_params, key, t, m, S0, gp_post), f_mean(m))
    assert jnp.allclose(fn.ff(drift_params, key, t, m, S0, post_mean_only), jnp.sum(f_mean(m)**2))
    assert jnp.allclose(fn.dfdx(drift_params, key, t, m, S0, gp_post), jacfwd(f_mean)(m))

@pytest.mark.parametrize("per_output", [False, True])
def test_prior_term_and_posterior_f(drift_params, marginal_params, per_output):
    fn = make_fn(per_output)
    gp_post = fit_post(fn, drift_params, marginal_params)
    prior_term = fn.prior_term(drift_params, gp_post)
    assert prior_term.shape == () and jnp.isfinite(prior_term) and prior_term <= 0.

    # KL is zero when q equals the prior
    mu_w, P0 = fn._prior(drift_params)
    prior_post = {'q_w_mu': mu_w, 'q_w_sigma': jnp.broadcast_to(jnp.linalg.inv(P0), (D, M, M))}
    assert jnp.allclose(fn.prior_term(drift_params, prior_post), 0., atol=1e-4)

    xs = jr.normal(jr.PRNGKey(2), (5, D))
    assert fn.get_posterior_f_mean(gp_post, drift_params, xs).shape == (5, D)
    f_var = fn.get_posterior_f_var(gp_post, drift_params, xs)
    assert f_var.shape == (5, D) and jnp.all(f_var >= 0.)

def test_drift_params_gradients(drift_params, marginal_params):
    fn = make_fn()
    def loss(drift_params):
        gp_post = fit_post(fn, drift_params, marginal_params)
        return fn.prior_term(drift_params, gp_post)
    grads = jax.grad(loss)(drift_params)
    assert all(jnp.all(jnp.isfinite(g)) for g in jax.tree_util.tree_leaves(grads))
