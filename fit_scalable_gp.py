"""
Fit a ScalableGP (RFF GP-SDE) to your own data with SING.

Expects a .npz file containing
- ys: a shape (n_trials, T, N) array of observations
- t_grid: a shape (T) array, the time grid (each trial starts at t = 0)
- t_mask (optional): a shape (n_trials, T) binary array, 1 where an observation is present
- trial_mask (optional): a shape (n_trials, T) binary array, 1 where the trial is active

Usage: python fit_scalable_gp.py data.npz results.npz
"""
import sys
import jax
jax.config.update("jax_enable_x64", True) # hard fixed-point constraints need x64
import jax.numpy as jnp
import jax.random as jr
import numpy as np

from sing.sde import ScalableGP
from sing.likelihoods import Gaussian
from sing.initialization import initialize_params_pca
from sing.sing import fit_variational_em

# --------------------- settings ---------------------
latent_dim = 2
n_features = 64
n_fixed_points = 1
seed = 0

n_iters = 50 # variational EM iterations
n_iters_e = 10 # SING steps per E-step
n_iters_m = 25 # optimizer steps per M-step
sigma = 1. # SDE noise scale
batch_size = None # None = all trials every iteration

# --------------------- data ---------------------
data_path, out_path = sys.argv[1], sys.argv[2]
data = np.load(data_path)
ys = jnp.asarray(data['ys']) # (n_trials, T, N)
t_grid = jnp.asarray(data['t_grid']) # (T)
n_trials, T, N = ys.shape
t_mask = jnp.asarray(data['t_mask']) if 't_mask' in data else jnp.ones((n_trials, T))
trial_mask = jnp.asarray(data['trial_mask']) if 'trial_mask' in data else None

# --------------------- model ---------------------
likelihood = Gaussian(ys, t_mask)

# Output mapping y ~ N(Cx + d, R) and initial latent states from PCA
output_params, x0_init = initialize_params_pca(latent_dim, ys)
init_params = {
    'mu0': x0_init, # (n_trials, D)
    'V0': jnp.eye(latent_dim)[None].repeat(n_trials, 0) # (n_trials, D, D)
}

# Fixed points, Jacobians and lambda_fp are learned (not passed to the constructor)
fn = ScalableGP(latent_dim, n_features, lambda_fp=None, seed=seed)
key, fp_key = jr.split(jr.PRNGKey(seed))
drift_params = {
    'length_scales': jnp.array(1.), # shape () shared; (D) for one length scale per input dim
    'log_output_scale': jnp.array(0.),
    'fixed_points': jr.normal(fp_key, (n_fixed_points, latent_dim)), # (L, D)
    'jacobians': -jnp.eye(latent_dim)[None].repeat(n_fixed_points, 0), # (L, D, D), stable initial guess
    'log_lambda_fp': jnp.log(1e-4),
}

# --------------------- fit ---------------------
marginal_params, natural_params, gp_post, drift_params, init_params, output_params, input_effect, elbos = fit_variational_em(
    key, fn, likelihood, t_grid, drift_params, init_params, output_params,
    trial_mask=trial_mask, batch_size=batch_size, sigma=sigma,
    n_iters=n_iters, n_iters_e=n_iters_e, n_iters_m=n_iters_m)

# --------------------- save ---------------------
np.savez(
    out_path,
    elbos=np.array(elbos),
    ms=np.array(marginal_params['m']), # (n_trials, T, D) posterior means of the latents
    Ss=np.array(marginal_params['S']), # (n_trials, T, D, D) posterior covariances
    q_w_mu=np.array(gp_post['q_w_mu']), # (D, M)
    q_w_sigma=np.array(gp_post['q_w_sigma']), # (D, M, M)
    **{f'drift_{k}': np.array(v) for k, v in drift_params.items()},
    **{f'output_{k}': np.array(v) for k, v in output_params.items()},
)
print(f"Saved results to {out_path}")
