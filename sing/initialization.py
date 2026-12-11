import jax.random as jr
import numpy as np
from jax import vmap, numpy as jnp

from functools import partial

from scipy.stats import qmc, norm

from sing.utils.params import *
from sing.utils.general_helpers import discretize_sde_on_grid
from sing.utils.sing_helpers import InitParams, dynamics_to_natural_params 
from sing.sde import SparseGP, ConditionedSparseGP, ScalableGP, SDE, GPPost

from typing import Any, Dict, Tuple

def initialize_zs(D: int, zs_lim: float, num_per_dim: int) -> jnp.ndarray:
    """
    Initializes inducing points on a (num_per_dim)^D grid between -zs_lim and zs_lim

    Params:
    -------------
    D: latent dimension
    zs_lim: positive scalar, bound on each axis of grid
    num_per_dim: number of inducing points per latent dimension

    Returns:
    -------------
    zs: a shape (num_inducing_points, D) array of inducing points, where num_inducing_points = num_per_dim^K
    """
    assert zs_lim > 0, "zs_lim must be positive"
    
    zs_per_dim = jnp.linspace(-zs_lim, zs_lim, num_per_dim)
    all_zs_per_dim = [zs_per_dim for _ in range(D)]
    zs = jnp.stack(jnp.meshgrid(*all_zs_per_dim), axis=-1).reshape(-1, D)
    return zs

def initialize_params_pca(D: int, ys: jnp.ndarray) -> Tuple[Dict[str, jnp.ndarray], jnp.ndarray]:
    """
    Initialize output parameters C, d, R with PCA for a Gaussian observation model, y ~ N(Cx+d, R)

    Params:
    -------------
    D: latent dimension
    ys: a shape (n_trials, T, N) array

    Returns:
    -------------
    C_init: a shape (N, D) array, the initialized C (affine mapping)
    d_init: a shape (N) array, the initialized d (offset)
    R_init: a shape (N) array, the initialized R (diagonal covariance)
    x0_init_params: a shape (n_trials, D) array, estimated initial latent states 
    """
    ys_stacked = jnp.vstack(ys) # (total_n_samps, N)
    d_init = ys_stacked.mean(0)
    ys_centered = ys_stacked - d_init
    U, S, Vt = jnp.linalg.svd(ys_centered, full_matrices=False)
    C_init = Vt[:D].T # (N, D)

    # Initialize output covariance R
    xs_pca = ys_centered @ C_init # (total_n_samps, D)
    ys_recon = xs_pca @ C_init.T + d_init 
    residual = ys_stacked - ys_recon 
    R_init = (residual**2).sum(0) / len(residual) # (N)

    output_params_init = {'C': C_init, 'd': d_init, 'R': R_init}

    # Intialize x0_init_params
    x0_init_params = ((ys - d_init) @ C_init)[:,0] # (n_trials, D) 

    return output_params_init, x0_init_params

def linearize_prior(key: jr.PRNGKey, fn: SDE, gp_post: GPPost, drift_params: Dict[str, Any], t_grid: jnp.ndarray, mean_params: MeanParams) -> Tuple[jnp.ndarray, jnp.ndarray]:
    """
    Function for linearizing a nonlinear SDE according to statistical linearization
    i.e. computing
    argmin_{A(t), b(t)} E_{q(x(t))}[||A(\tau_i) x_i + b(\tau_i) - f(x_i, \tau_i)||], i = 0, ..., T
    where f(x, t) is the drift of the nonlinear SDE and q(x_i) is a multivariate Gaussian distribution
    See Verma et al., 2024
    
    Params:
    -------------
    fn: the SDE to be linearized
    gp_post: the variational posterior over the drift function f; None if f is modelled as deterministic 
    drift_params: a dictionary containing the parameters of the SDE
    t_grid: a shape (T) array, the grid on which the SDE is discretized
    ms: a shape (T, D) array, the marginal means E[x_i]
    Ss: a shape (T, D, D) array, the marginal covariances Var(x_i)
    
    Returns:
    -------------
    a linear SDE of the form dx(t) = A(t)x(t) + b(t) + L dW(t)
    As: a shape (T, D, D) array, the linear transition matrices of the linear SDE  
    bs: a shape (T, D) array, the offset vectors of the linear SDE
    """
    ms, Ss = mean_params['m'], mean_params['S']
    T = t_grid.shape[0]
    A_key, b_key = jr.split(key, 2)
    As = vmap(partial(fn.dfdx, drift_params, gp_post=gp_post))(jr.split(A_key, T), t_grid, ms, Ss)
    bs = vmap(partial(fn.f, drift_params, gp_post=gp_post))(jr.split(b_key, T), t_grid, ms, Ss) - vmap(lambda x1, x2: x1 @ x2)(As, ms)
    return As, bs

def initialize_params(fn: SDE, drift_params: Dict[str, Any], key: jr.PRNGKey, init_params: InitParams, trial_mask: jnp.ndarray, t_grid: jnp.ndarray, sigma: float = 1.) -> Tuple[NaturalParams, MarginalParams, GPPost]:
    """
    Initializes parameters to perform inference

    Params:
    -------------
    fn: the prior SDE
    drift_params: dictionary containing the parameters of the prior SDE drift
    key: a random key for sampling
    init_params: the initial parameters of the prior
    trial_mask: a shape (T) array, a binary mask indicating whether a trial is active
    t_grid: a shape (T) array, the time grid \tau on which to discretize process
    sigma: the noise scale  of the prior SDE
    
    Returns:
    -------------
    natural_params: natural parameters of the variational posterior
    marginal_params: marginal parameters of the variational posterior
    gp_post: variational posterior over the drift function f
    """

    D = fn.latent_dim
    T = t_grid.shape[0]
    del_t = t_grid[1] - t_grid[0]

    # Initialize dynamics variational parameters
    if isinstance(fn, (SparseGP, ConditionedSparseGP)):
        n_inducing = fn.zs.shape[0]
        gp_post = {
        'q_u_mu': jnp.zeros((D, n_inducing)),
        'q_u_sigma': jnp.eye(n_inducing)[None].repeat(D, axis=0)
        }
    elif isinstance(fn, ScalableGP):
        gp_post = {
        'q_w_mu': jnp.zeros((D, fn.n_features)),
        'q_w_sigma': jnp.eye(fn.n_features)[None].repeat(D, axis=0)
        }
    else:
        gp_post = None
    
    # Initialize variational posterior by performing statistical linearization
    ms = jnp.zeros((T, D))
    Ss = (jnp.eye(D)[None, :, :]).repeat(T, axis=0)
    As, bs = linearize_prior(key, fn, gp_post, drift_params, t_grid[:-1], {'m': ms[:-1], 'S': Ss[:-1]})
    
    # Set posterior covariance = sigma^2 * identity (same as prior covariance)
    L = sigma * jnp.eye(D)
    As_SSM, bs_SSM, Qs_SSM = discretize_sde_on_grid(t_grid, As, bs, L)
    bs_SSM = jnp.concat([init_params['mu0'][None, :], bs_SSM], axis=0)
    Qs_SSM = jnp.concat([init_params['V0'][None, :], Qs_SSM], axis=0)
    natural_params = dynamics_to_natural_params(As_SSM, bs_SSM, Qs_SSM, trial_mask)

    # Initialize marginal_params as a tuple of empty arrays
    marginal_params = {'m': jnp.zeros((T, D)), 'S': jnp.zeros((T, D, D)), 'SS': jnp.zeros((T-1, D, D))}

    return natural_params, marginal_params, gp_post


def initialize_rff_features(
        n_features: int,
        K: int,
        seed: int = 0,
        feature_type: str = 'paired'
) -> Tuple[jnp.ndarray, jnp.ndarray]:
    """
    Draws RFF frequencies and phases from a scrambled Sobol sequence

    - 'cos': n_features frequencies with phases in [0, 2pi), from a Sobol sequence of dimension K + 1
    - 'paired': n_features frequencies from a Sobol sequence of dimension K, each used twice, with phase 0 (cos)
      and -pi/2 (sin), giving 2 * n_features features

    Returns:
    ------------
    omegas: a shape (M, K) array, standard normal frequencies (before scaling by the lengthscales)
    biases: a shape (M) array, the phases
    with M = n_features for 'cos' and M = 2 * n_features for 'paired'
    """
    if feature_type not in ('cos', 'paired'):
        raise ValueError(f"feature_type must be 'cos' or 'paired', got {feature_type}")
    d = K + 1 if feature_type == 'cos' else K
    M_pow2 = 2 ** int(np.ceil(np.log2(max(n_features, 2)))) # nearest power 0f 2
    sampler = qmc.Sobol(d=d, scramble=True, rng=seed)
    u = sampler.random(M_pow2)[:n_features] # (n_features, d)
    u = np.clip(u, 0.5 / M_pow2, 1. - 0.5 / M_pow2)  # clip for stability
    omegas = norm.ppf(u[:, :K])
    if feature_type == 'cos':
        biases = 2 * np.pi * u[:, K]
    else:
        omegas = np.concatenate([omegas, omegas], axis=0) # (2 * n_features, K)
        biases = np.concatenate([np.zeros(n_features), -0.5 * np.pi * np.ones(n_features)]) # cos(z - pi/2) = sin(z)
    return jnp.array(omegas), jnp.array(biases)
