"""
Contains general helper functions that are not specific to the SING algorithm 
e.g., for data cleaning, analyzing results from SING
"""

import jax
import jax.numpy as jnp
import jax.random as jr
import tensorflow_probability.substrates.jax as tfp
tfd = tfp.distributions
from jax import vmap, lax

from functools import partial

import flax.linen as nn # import flax for the MLP

from jax.scipy.linalg import cho_solve
from scipy.stats import qmc, norm

from typing import Any, Callable, Dict, Optional, Sequence, Tuple

from sing.kernels import Kernel

import optax
import numpy as np

# --------------------- Helpers for sampling and binning data -------------------
def discretize_sde_on_grid(t_grid: jnp.ndarray, As: jnp.ndarray, bs: jnp.ndarray, L: jnp.ndarray) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """
    Discretizes a linear SDE from evaluations of the drift term on the specified grid
    using the Euler-Maruyama scheme

    Params
    ----------
    t_grid: a shape (T) array
    As: a shape (T - 1, D, D) array, the matrix part of the drift evaluated on the grid \tau
    bs: a shape (T - 1, D) array, the vector part of the drift evaluated on the grid \tau
    L: a shape (D, D) array, the diffusion coefficient L dW(t) 
    """
    d = As.shape[-1]

    del_t = t_grid[1:] - t_grid[:-1] # (T - 1)

    As_discretized = jnp.eye(d) + (del_t[:, None, None] * As)
    bs_discretized = (del_t[:, None] * bs)
    Q_discretized = del_t[:, None, None] * (L @ L.T)[None,:,:]

    return As_discretized, bs_discretized, Q_discretized

def bin_regularly_sampled_data(dt: float, ys: jnp.ndarray, bin_size: float) -> Tuple[jnp.ndarray, jnp.ndarray]:
    """
    Bin regularly-sampled observations into **smaller** time bins.

    Params
    ----------
    dt: timestep used in EM algorithm
    ys: a shape (n_trials, n_bins, N) array, observed data
    bin_size: amount of time per time bin in ys (must be same unit as dt), 
    NOTE: bin_size represents the current time per time bin
    """
    n_trials, n_bins, D = ys.shape
    trial_duration = n_bins * bin_size 
    t_obs = np.arange(n_bins) * bin_size # time-stamps of observations
    t_mask, _ = np.histogram(t_obs, int(trial_duration / dt), (0, trial_duration)) # t_mask is the same across trials
    t_mask = t_mask.astype(bool) 
    ys_binned = np.zeros((n_trials, len(t_mask), D))
    ys_binned[:,t_mask.astype(bool),:] = ys
    t_mask = t_mask[None].repeat(n_trials, axis=0) # repeat across trial dimension
    
    return jnp.array(ys_binned), jnp.array(t_mask)
    
def bin_sparse_data(ys: jnp.ndarray, t_obs: jnp.ndarray, t_max: float, dt: float) -> Tuple[jnp.ndarray, jnp.ndarray]:
    """
    Bin sparsely sampled data (at potentially irregular times) into discrete time bins

    Params:
    -------------
    ys: a shape (n_trials, n_samps, N) array, the sparse observations
    t_obs: a shape (n_trials, n_samps) array, the timestamps of observations
    t_max: scalar, duration of trials
    dt: scalar, bin size

    Returns:
    -------------
    ys_binned: a shape (n_trials, T, N) array, binned observations
    t_mask: a shape (n_trials, T) array, mask for observed timestamps
    """

    T = int(t_max / dt)
    n_trials, n_samps, D = ys.shape
    all_t_mask = []
    all_ys_binned = []

    for i in range(n_trials):
        hist, bins = np.histogram(t_obs[i], T, (0, t_max)) # (T) containing counts of obs in each time bin
        t_idx = np.nonzero(hist)[0] # containing time bin indices with >= 1 obs
        ys_binned = np.zeros((T, D))
        for j, idx in enumerate(t_idx):
            if j < len(t_idx) - 1:
                y_inds_in_bin = np.nonzero((bins[idx] <= t_obs[i]) & (t_obs[i] < bins[idx+1]))[0] # get indices of n_samps where obs are in this bin
                ys_binned[idx] = ys[i, y_inds_in_bin].mean(0) # taken mean of those obs
            else:
                y_inds_in_bin = np.nonzero((bins[idx] <= t_obs[i]) & (t_obs[i] <= bins[idx+1]))[0] # get indices of n_samps where obs are in this bin
                ys_binned[idx] = ys[i, y_inds_in_bin].mean(0) # taken mean of those obs

        all_t_mask.append(hist != 0)
        all_ys_binned.append(ys_binned)

    all_t_mask = np.stack(all_t_mask)
    all_ys_binned = np.stack(all_ys_binned)
    return jnp.array(all_ys_binned), jnp.array(all_t_mask)

# --------------------- Helpers for analyzing SING inferred latents -------------------
def get_transformation_for_latents(C: jnp.ndarray, d: jnp.ndarray, C_hat: jnp.ndarray, d_hat: jnp.ndarray) -> Tuple[jnp.ndarray, jnp.ndarray]:
    """
    Computes a linear transformation matrix 
    Px + offset
    that maps learned latents to true latents (or another latent space)

    Params:
    ------------
    C: a shape (N, D) array, the true linear mapping parameter
    d: a shape (N) array, the true offset parameter
    C_hat: a shape (N, D) array, the learned linear mapping parameter
    d_hat: a shape (N) array, the learned offset parameter

    Returns:
    ------------
    A mapping Px + offset from learned -> true latents
    P: a shape (D, D) array, the linear part of the map
    offset: a shale (D) array, the additive part of the map
    """    
    U, S, Vt = jnp.linalg.svd(C, full_matrices=False)
    MP_inv = Vt.T @ jnp.diag(1./S) @ U.T
    P = MP_inv @ C_hat
    offset = MP_inv @ (d_hat - d)
    return P, offset

def get_learned_partition(partition_fn, kernel_params: Dict[str, jnp.ndarray], Xs: jnp.ndarray) -> jnp.ndarray:
    """
    For the SSL (smoothly switching linear) kernel, compute value of pi(x) at each point in Xs

    Params:
    ------------
    partition_fn: construct_partition function from SSL kernel class
    kernel_params: dictionary containing the params of the SSL kernel
    Xs: a shape (n_points, D) array, the batch of points on which to evaluate pi

    Returns:
    ------------
    learned_pis: a shape (n_points, num_states) array, pi evaluated at Xs
    """
    learned_pis = vmap(partition_fn, (0, None, None))(Xs, kernel_params['W'], kernel_params['log_tau'])
    return learned_pis
    
def get_most_likely_state(partition_fn, kernel_params: Dict[str, jnp.ndarray], Xs: jnp.ndarray) -> jnp.ndarray:
    """For SSL kernel, compute most likely state at each point in Xs."""
    learned_pis = get_learned_partition(partition_fn, kernel_params, Xs)
    most_likely_states = jnp.argmax(learned_pis, 1)
    return most_likely_states

def compute_latents_mse(xs: jnp.ndarray, ms: jnp.ndarray, Ss: Optional[jnp.ndarray] = None) -> float:
    """
    Computes the MSE between the latents under the variational posterior and the true latents

    Params:
    ------------
    xs: a shape (T, D) array, the true latents
    latents_mean: a shape (T, D) array, the (univariate) marginal means of the latents under the variational posterior q
    latents_cov, optional: a shape (T, D, D) array, the marginal covariance of the latents
    """
    def _compute_mse_single(true, m, S):
        """
        Compute E[||x-true||^2] where x ~ N(m, S).
        - true: a shape (D) array
        - m: a shape (D) array
        - S: a shape (D, D) array
        """
        return jnp.trace(S) + ((m - true)**2).sum()

    n_timesteps, latent_dim = xs.shape
    if Ss is None:
        Ss = jnp.zeros(n_timesteps, latent_dim, latent_dim)

    # vmap over timesteps
    return vmap(_compute_mse_single)(xs, ms, Ss).mean()

# --------------------- Other helpers -------------------
def make_gram(kernel_fn: Kernel, kernel_params: Dict[str, Any], Xs: jnp.ndarray, Xps: jnp.ndarray, jitter=1e-8) -> jnp.ndarray:
    """
    Compute gram matrix between inputs Xs and Xps.

    Params:
    ---------------
    kernel_fn: function from Kernel class
    kernel_params: dictionary containing the kernel parameters 
    Xs: a shape (n_points, K) array, the first batch of input points
    Xps: a shape (n_points_2, K) array, the second batch of input points
    jitter: optional jitter to add to gram matrix, should be None if Xs != Xps

    Returns:
    ---------------
    K: a shape (n_points, n_points_2) array, the gram matrix
    """
    K = vmap(vmap(partial(kernel_fn, kernel_params=kernel_params), (None, 0)), (0, None))(Xs, Xps)
    if jitter is not None:
        K += jitter * jnp.eye(len(Xs))
    return K

def sgd(key: jnp.ndarray, loss_fn: Callable[[jr.PRNGKey, Dict[str, Any]], float], params: Dict[str, Any], n_iters: int, learning_rate: float) -> Tuple[Dict[str, Any], float]:
    """
    Performs SGD with Adam on a specified loss function with respect to params
    
    Params:
    ------------
    key: random key for sampling; the loss function can depend on this random key i.e. L(key, x) -> R_+
    loss_fn: loss function to be optimizing, a function of params
    params: dictionary containing the parameters with respect to which the loss function is optimized
    n_iters: the number of SGD iterations
    learning_rate: the learning rate for Adam

    Returns:
    ------------
    final_params: the parameters from the final step of SGD
    final_val: final value of the loss function
    """
    optimizer = optax.adam(learning_rate)
    opt_state = optimizer.init(params)

    def _step(carry, arg):
        params_prev, opt_state_prev = carry
        key = arg

        loss, grads = jax.value_and_grad(loss_fn, argnums=1)(key, params_prev)
        updates, opt_state = optimizer.update(grads, opt_state_prev, params_prev)
        params = optax.apply_updates(params_prev, updates)
        return (params, opt_state), -loss # returning elbo

    initial_carry = (params, opt_state)
    args = jr.split(key, n_iters)
    (final_params, _), all_elbos = lax.scan(_step, initial_carry, args, length=n_iters)
    final_val = all_elbos[-1]

    return final_params, final_val

# --------------------- Helpers for neural-SDEs -------------------
class MLP(nn.Module):
    """
    A simple flax implementation of a multilayer perceptron (MLP) with ReLU activations
    """
    features: Sequence[int]  # list of hidden‐layer sizes
    latent_dim: int # size of the output layer

    @nn.compact
    def __call__(self, x: jnp.ndarray, t: float) -> jnp.ndarray:
        xt = x # for now, neural network drift is time homogeneous
        h = xt
        for feat in self.features:
            h = nn.relu(nn.Dense(feat)(h))
        return nn.Dense(self.latent_dim)(h)


# --------------------- Helpers for Scalable GP -------------------
def make_qmc_samples(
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

def rff_features(
        x: jnp.ndarray,
        omegas: jnp.ndarray,
        biases: jnp.ndarray,
        output_scale: float
) -> jnp.ndarray:
    """phi(x) = output_scale * sqrt(2/M) * cos(omegas @ x + biases), x: (..., D) -> (..., M)"""
    return output_scale * jnp.sqrt(2. / len(biases)) * jnp.cos(x @ omegas.T + biases)

def rff_first_moments(
        m: jnp.ndarray,
        S: jnp.ndarray,
        omegas: jnp.ndarray,
        biases: jnp.ndarray,
        output_scale: float
) -> Tuple[jnp.ndarray, jnp.ndarray]:
    """E[phi(x)] (M) and E[dphi/dx] (M, K) under x ~ N(m, S)"""
    a = output_scale * jnp.sqrt(2. / len(biases))
    var_damp = jnp.exp(-0.5 * jnp.einsum('ij,jk,ik->i', omegas, S, omegas)) # (M)
    linear = omegas @ m + biases # (M)
    E_phi = a * jnp.cos(linear) * var_damp
    E_dphi = -(a * jnp.sin(linear) * var_damp)[:, None] * omegas # (M, K)
    return E_phi, E_dphi

def rff_second_moment(
        m: jnp.ndarray,
        S: jnp.ndarray,
        omegas: jnp.ndarray,
        biases: jnp.ndarray,
        output_scale: float
) -> jnp.ndarray:
    """E[phi(x) phi(x)^T] (M, M) under x ~ N(m, S)"""
    linear = omegas @ m + biases # (M)
    cov = omegas @ S @ omegas.T # (M, M)
    var = jnp.diag(cov)
    var_ij_sum = var[:, None] + var[None, :]
    E_minus = jnp.exp(-0.5 * (var_ij_sum - 2. * cov)) * jnp.cos(linear[:, None] - linear[None, :])
    E_plus = jnp.exp(-0.5 * (var_ij_sum + 2. * cov)) * jnp.cos(linear[:, None] + linear[None, :])
    return (output_scale**2 / len(biases)) * (E_minus + E_plus)

def build_A_v(
        fixed_points: jnp.ndarray,
        jacobians: jnp.ndarray,
        omegas: jnp.ndarray,
        biases: jnp.ndarray,
        output_scale: float
) -> Tuple[jnp.ndarray, jnp.ndarray]:
    """
    Constraints f_k(s) = 0 and df_k/dx(s) = J[k] at each fixed point s, written as A w_k = v_k

    Params:
    ------------
    fixed_points: a shape (L, K) array
    jacobians: a shape (L, K, K) array, J[l, k, j] = df_k/dx_j at fixed point l

    Returns:
    ------------
    A: a shape (L*(1+K), M) array, shared across output dims
    v: a shape (K, L*(1+K)) array, one row per output dim
    """
    L, K = fixed_points.shape
    a = output_scale * jnp.sqrt(2. / len(biases))

    def single_point(s, J):
        th = omegas @ s + biases # (M)
        phi_s = a * jnp.cos(th) # (M)
        dphi_dx = -(a * jnp.sin(th))[:, None] * omegas # (M, K)
        A_i = jnp.concatenate([phi_s[None], dphi_dx.T], axis=0) # (1+K, M)
        v_i = jnp.concatenate([jnp.zeros((K, 1)), J], axis=1) # (K, 1+K)
        return A_i, v_i

    A_blocks, v_blocks = vmap(single_point)(fixed_points, jacobians) # (L, 1+K, M), (L, K, 1+K)
    A = A_blocks.reshape(L * (1 + K), -1)
    v = v_blocks.transpose(1, 0, 2).reshape(K, L * (1 + K))
    return A, v

def build_lambda(
        L: int,
        K: int,
        lambda_fp:
        jnp.ndarray,
        jitter: float
) -> jnp.ndarray:
    """Constraint noise variances, a shape (L*(1+K)) array: lambda_fp on f(s) = 0, jitter on the Jacobian constraints"""
    fp_idx = jnp.arange(L) * (1 + K)
    return jnp.full(L * (1 + K), jitter).at[fp_idx].set(lambda_fp)

def conditioned_prior(
        A: jnp.ndarray,
        v: jnp.ndarray,
        Lambda: jnp.ndarray
) -> Tuple[jnp.ndarray, jnp.ndarray]:
    """
    Conditions w_k ~ N(0, I) on A w_k = v_k + noise, noise ~ N(0, diag(Lambda))

    Returns:
    ------------
    mu_w: a shape (K, M) array, the prior means
    P0: a shape (M, M) array, the prior precision P0 = I + A^T diag(Lambda)^{-1} A (shared across output dims)
    """
    M = A.shape[1]
    C = A @ A.T + jnp.diag(Lambda) # (n_constr, n_constr)
    L_C = jnp.linalg.cholesky(C)
    mu_w = (A.T @ cho_solve((L_C, True), v.T)).T # (D, M)
    A_s = A / jnp.sqrt(Lambda)[:, None]
    P0 = jnp.eye(M) + A_s.T @ A_s
    return mu_w, P0