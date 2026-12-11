import jax
import jax.numpy as jnp
import jax.random as jr
from jax import vmap, jacfwd
from functools import partial
from jax.scipy.linalg import cho_solve
import tensorflow_probability.substrates.jax as tfp
tfd = tfp.distributions

from abc import ABC, abstractmethod

from sing.expectation import Expectation, MonteCarlo
from sing.kernels import Kernel
from sing.utils.general_helpers import (
    make_gram,
    rff_features,
    rff_first_moments,
    rff_second_moment,
    build_A_v,
    build_lambda,
    conditioned_prior
)
from sing.initialization import initialize_rff_features
from sing.utils.params import MarginalParams

from typing import Any, Callable, Dict, Optional, Sequence, Tuple, TypedDict, Union

class SDE(ABC):
    """
    Abstract base class representing an SDE of the form

    dx(t) = f(x(t), t) dt + L dW(t)
    """
    def __init__(self, expectation: Optional[Expectation] = None, latent_dim: int = 1) -> None:
        """
        Params:
        ------------
        expectation: object for computing expectations of the prior drift under the variational posterior
        latent_dim: the output dimension of the kernel
        """
        super().__init__()
        self.latent_dim = latent_dim

        if expectation is None:
            # Use Monte Carlo approximation with 1 sample by default
            self.expectation = MonteCarlo(latent_dim, N=1)
        else:
            self.expectation = expectation
    
    @abstractmethod
    def drift(self, drift_params: Dict[str, Any], x: jnp.ndarray, t: jnp.ndarray) -> jnp.ndarray:
        """
        Drift function of the SDE f(x(t),t)
        
        Params:
        ------------
        drift_params: a dictionary containing the SDE parameters
        x: a shape (D) array, the state at time t
        t: a shape (1) array, the time t
        
        Returns:
        ------------
        drift_val: f(x(t), t)
        """
        raise NotImplementedError
    
    def prior_term(self, *args, **kwargs) -> float:
        return 0.
      
    def f(
            self,
            drift_params: Dict[str, Any],
            key: jnp.ndarray,
            t: jnp.ndarray,
            m: jnp.ndarray,
            S: jnp.ndarray,
            *args,
            **kwargs
    ) -> jnp.ndarray:
        """
        Computes the expected value of the drift f(x_i, tau_i) under q(x_i), E_q(x_i)[f(x_i, tau_i)]
        where q is multivariate Gaussian with mean m and covariance S
        
        Params:
        ------------
        drift_params: a dictionary containing the SDE parameters
        key: a random key used for computing the expectation
        t: a shape (1) array, the time t
        m: a shape (D) array, the mean of the state x_i under q
        S: a shape (D, D) array, the covariance of the state x_i under q
        
        Returns:
        ------------
        Ef: the expectation of the drift under q(x_i)
        """
        fx = partial(self.drift, drift_params, t=t) # f: R^D -> R^D
        return self.expectation.gaussian_int(key=key, fn=fx, m=m, S=S) # (D)
    
    def ff(self, drift_params: dict[str, Any], key: jnp.ndarray, t: jnp.ndarray, m: jnp.ndarray, S: jnp.ndarray, *args, **kwargs) -> jnp.ndarray:
        """
        Computes the expected value of |f(x_i,tau_i)|^2 under q(x_i)
        """
        ffx = lambda x: jnp.sum(jnp.square(self.drift(drift_params, x, t))) # ffx: R^D -> R
        return self.expectation.gaussian_int(key=key, fn=ffx, m=m, S=S) # scalar
    
    def dfdx(self, drift_params: dict[str, Any], key: jnp.ndarray, t: jnp.ndarray, m: jnp.ndarray, S: jnp.ndarray, *args, **kwargs) -> jnp.ndarray:
        """
        Computes the expected value of d/dx f(x, t) at (x, t) = (x_i, tau_i) under q(x_i)
        """
        fx = jacfwd(partial(self.drift, drift_params, t=t)) # Df: R^D -> R^{D x D}
        return self.expectation.gaussian_int(key=key, fn=fx, m=m, S=S)  # (D, D)
        
    def update_dynamics_params(self, *args):
        """
        If the drift is modeled with a Baysian prior, update the (variational) posterior on the drift
        """
        return None

class LinearSDE(SDE):
    """
    A class for linear SDEs with constant drift term
    i.e. dx(t) = {Ax(t) + b}dt + dW(t)

    eg., the Ornstein–Uhlenbeck (OU) process dx(t) = -theta x(t) dt + dW(t)
    """
    def __init__(self, latent_dim: int = 1) -> None:
        super().__init__(None, latent_dim) # can compute expectations of the prior drift analytically
    
    def drift(self, drift_params: Dict[str, jnp.ndarray], x: jnp.ndarray, t: jnp.ndarray) -> jnp.ndarray:
        A = drift_params['A']
        b = drift_params['b']
        return A @ x + b

    def f(self, drift_params: dict[str, jnp.ndarray], key: jnp.ndarray, t: jnp.ndarray, m: jnp.ndarray, S: jnp.ndarray, *args, **kwargs) -> jnp.ndarray:
        A, b = drift_params['A'], drift_params['b']
        return A @ m + b

    def ff(self, drift_params: dict[str, jnp.ndarray], key: jnp.ndarray, t: jnp.ndarray, m: jnp.ndarray, S: jnp.ndarray, *args, **kwargs) -> jnp.ndarray:
        A, b = drift_params['A'], drift_params['b']
        return jnp.trace(A.T @ A @ (S + jnp.outer(m, m))) + 2 * jnp.dot(b, A @ m) + jnp.dot(b, b)

    def dfdx(self, drift_params: dict[str, jnp.ndarray], key: jnp.ndarray, t: jnp.ndarray, m: jnp.ndarray, S: jnp.ndarray, *args, **kwargs) -> jnp.ndarray:
        return drift_params['A'] # (D, D)

class BasisSDE(SDE):
    """
    A class for SDEs whose drift coefficients are a weighted sum of (potentially time dependent) basis functions 
    f(x, t) = w_1 b_1(x, t) + ... + w_k b_k(x, t)
    """
    def __init__(self, basis_set: Callable[[jnp.ndarray, float], jnp.ndarray], expectation: Optional[Expectation] = None, latent_dim: int = 1) -> None:
        """
        Params:
        ------------
        basis_set: a function that takes as input x, a shape (D) array, and t, a shape (1) array, and returns 
        a shape (n_basis) array representing n_basis basis functions evaluated at the pair (x, t)
        """
        super().__init__(expectation, latent_dim)
        self.basis_set=basis_set
    
    def drift(self, drift_params: Dict[str, jnp.ndarray], x: jnp.ndarray, t: jnp.ndarray) -> jnp.ndarray:
        w = drift_params['w']
        return jnp.dot(w, self.basis_set(x, t))

class VanDerPol(SDE):
    """
    A class implementing the Van der Pol oscillator, governed by the equations
        dx/dt = tau * mu * (x - x^3/3 - y)
        dy/dt = tau * x / mu
    plus the Brownian increment dW(t)
    """
    def __init__(self, expectation: Optional[Expectation] = None):
        super().__init__(expectation, latent_dim=2)

    def drift(self, drift_params: Dict[str, jnp.ndarray], x: jnp.ndarray, t: jnp.ndarray) -> jnp.ndarray:
        f1 = drift_params['tau'] * drift_params['mu'] * (x[0] - x[0]**3 / 3. - x[1])
        f2 = drift_params['tau'] * x[0] / drift_params['mu']
        return jnp.array([f1, f2])

class DuffingOscillator(SDE):
    """
    A class implementing the Duffing oscillator, governed by the equations
        dx/dt = y
        dy/dt = alpha * x - beta * x^3 - gamma * y
    plus the Brownian increment dW(t)
    """

    def __init__(self, expectation: Optional[Expectation] = None):
        super().__init__(expectation, latent_dim=2)

    def drift(self, drift_params: Dict[str, jnp.ndarray], x: jnp.ndarray, t: jnp.ndarray) -> jnp.ndarray:
        drift_scale = drift_params.get('drift_scale', 1.)
        f1 = x[1]
        alpha, beta, gamma = drift_params['alpha'].item(), drift_params['beta'].item(), drift_params['gamma'].item()
        f2 = alpha * x[0] - beta * x[0]**3 - gamma * x[1]
        return drift_scale * jnp.array([f1, f2])

class LorenzAttractor(SDE):
    """
    A class implementing the Lorenz attractor, governed by the equations
        dx/dt =  a1 * (y - x)
        dy/dt =  a2 * x - y - x * z
        dz/dt = x * y - a3 * z
    plus the Brownian increment dW(t)
    """

    def __init__(self, expectation: Optional[Expectation] = None) -> None:
        super().__init__(expectation, latent_dim=3)
    
    def drift(self, drift_params: Dict[str, jnp.ndarray], x: jnp.ndarray, t: jnp.ndarray) -> jnp.ndarray:
        a = drift_params['a']

        f1 = a[0] * (x[1] - x[0])
        f2 = a[1] * x[0] - x[1] - x[0] * x[2]
        f3 = x[0] * x[1] - a[2] * x[2]
        return jnp.array([f1, f2, f3])

class EmbeddedLorenzAttractor(SDE):
    """
    A class implementing the "embedded" Lorenz attractor, whose first three dimensions evolve according
    to the Lorenz attractor and whose remaining dimensions evolve according to a simple random walk
    """

    def __init__(self, expectation: Optional[Expectation] = None, latent_dim: int = 3) -> None:
        assert latent_dim >= 3, "require latent_dim greater than or equal to 3"
        super().__init__(expectation, latent_dim=latent_dim)
    
    def drift(self, drift_params: Dict[str, jnp.ndarray], x: jnp.ndarray, t: jnp.ndarray) -> jnp.ndarray:
        a = drift_params['a']

        f1 = a[0] * (x[1] - x[0])
        f2 = a[1] * x[0] - x[1] - x[0] * x[2]
        f3 = x[0] * x[1] - a[2] * x[2]

        rw_drifts = jnp.zeros(self.latent_dim - 3)
        return jnp.concatenate([jnp.ndarray([f1, f2, f3]), rw_drifts])

class DoubleWell(SDE):
    """
    A class implementing the (one-dimensional) double-well SDE, governed by
        dx/dt = theta_0 x(theta_1 - x^2)
    plus the Brownian increment dW(t)
    """
    def __init__(self, expectation: Optional[Expectation] = None) -> None:
        super().__init__(expectation, latent_dim=1)

    def drift(self, drift_params: dict[str, jnp.ndarray], x: jnp.ndarray, t: jnp.ndarray) -> jnp.ndarray:
        return drift_params['theta0'] * x * (drift_params['theta1'] - jnp.square(x))

class NeuralSDE(SDE):
    """
    A class implementing a neural SDE, an SDE with drift parameterized by a neural network
    """
    def __init__(self, apply_fn: Callable[[Dict[str, Any], jnp.ndarray, jnp.ndarray], jnp.ndarray], expectation: Optional[Expectation] = None, latent_dim: int = 1) -> None:
        """
        Params:
        ------------
        apply_fn: a function with signature apply_fn(params, x, t) -> jnp.ndarray of shape (latent_dim)

        Example:
        ------------
        from sing.utils.general_helpers import MLP
        model = MLP(features=[64, 64], latent_dim=latent_dim) # instantiate NN object
        model_key = jr.PRNGKey(0)
        
        x0 = jnp.zeros((1, latent_dim)) # just for initialization
        t0 = jnp.zeros((1))
        network_params = model.init(model_key, x0, t0) # initialize NN parameters
        sde_params = {'network_params': network_params} 

        fn = NeuralSDE(quadrature=quadrature, apply_fn=model.apply, latent_dim=latent_dim)
        """
        
        super().__init__(expectation, latent_dim)
        self.apply_fn = apply_fn

    def drift(self, drift_params: Dict[str, Any], x: jnp.ndarray, t: jnp.ndarray) -> jnp.ndarray:
        return self.apply_fn(drift_params['network_params'], x, t)

class GPPost(TypedDict):
    """
    Represents the GP variational posterior according to the sparse variational GP framework (see Titsias, 2009 and Duncker et al., 2019)
    
    - q_u_mu: a shape (n_inducing) array, the posterior mean over inducing points
    - q_u_sigma: a shape (n_inducing, n_inducing) array, the posterior variance over inducing points
    """

    q_u_mu: jnp.ndarray
    q_u_sigma: jnp.ndarray

class SparseGP(SDE):
    """
    A class implementing a GP-SDE, an SDE with a Gaussian process (GP) prior on the drift

    Approximate inference is performed on the GP prior drift using the sparse variational GP framework (see Titsias, 2009 and Duncker et al., 2019)
    """
    def __init__(self, zs: jnp.ndarray, kernel: Kernel, expectation: Optional[Expectation] = None, jitter: float = 1e-4) -> None:
        """
        Params:
        ------------
        expectation: object for computing expectations of the prior drift under the variational posterior, 
        either a GaussHermiteQuadrature or GaussianMonteCarlo object
        zs: a shape (n_inducing, D) array, represents the grid of inducing points on R^D that determine the variational posterior
        kernel: the positive semi-definite kernel function K: R^D x R^D -> R_+ that defines the Gaussian process prior
        jitter
        """
        self.zs = zs
        self.kernel = kernel
        self.jitter = jitter
        super().__init__(expectation, latent_dim=self.zs.shape[-1])
    
    def drift(self, drift_params: Dict[str, Any], x: jnp.ndarray, t: jnp.ndarray) -> None:
        return None
        
    def prior_term(self, drift_params: Dict[str, Any], gp_post: GPPost) -> float:
        """
        Computes sum of KL[q(u_d)||p(u_d)]] across D dimensions d = 1, ..., D
        """
        Kzz = vmap(vmap(partial(self.kernel.K, kernel_params=drift_params), (None, 0)), (0, None))(self.zs, self.zs) + self.jitter * jnp.eye(len(self.zs)) # (n_inducing, n_inducing)
        q_dist = tfd.MultivariateNormalFullCovariance(gp_post['q_u_mu'], gp_post['q_u_sigma'])
        p_dist = tfd.MultivariateNormalFullCovariance(0, Kzz) # one sample is shape (n_inducing) (prior dist is same across dimensions)
        kl = tfd.kl_divergence(q_dist, p_dist).sum()
        return -kl

    def get_posterior_f_mean(self, gp_post: GPPost, drift_params: Dict[str, Any], xs: jnp.ndarray) -> jnp.ndarray:
        """
        Computes posterior mean q(f) on a grid of points xs
        """
        Kxz = make_gram(self.kernel.K, drift_params, xs, self.zs, jitter=None)
        Kzz = make_gram(self.kernel.K, drift_params, self.zs, self.zs, jitter=self.jitter)
        f_mean = (Kxz @ jnp.linalg.solve(Kzz, gp_post['q_u_mu'].T))
        return f_mean
    
    def get_posterior_f_var(self, gp_post: GPPost, drift_params: Dict[str, Any], xs: jnp.ndarray) -> jnp.ndarray:
        """
        Computes posterior variance under q(f) at a grid of points xs.

        Returns: 
        -----------
        f_var: a shape (N_pts, N_pts) array, the posterior variance of f on the specified grid of xs 
        """      
        Kxx = make_gram(self.kernel.K, drift_params, xs, xs, jitter=self.jitter)
        Kxz = make_gram(self.kernel.K, drift_params, xs, self.zs, jitter=None)
        Kzz = make_gram(self.kernel.K, drift_params, self.zs, self.zs, jitter=self.jitter)

        f_var = jnp.diagonal(Kxx - Kxz @ jnp.linalg.solve(Kzz, Kxz.T) + Kxz @ jnp.linalg.solve(Kzz, gp_post['q_u_sigma']) @ jnp.linalg.solve(Kzz, Kxz.T), axis1=-2, axis2=-1)
        return f_var

    # --------- Closed-form expectations wrt q(f) and q(x) ----------
    def f(self, drift_params: Dict[str, Any], key: jr.PRNGKey, t: jnp.ndarray, m: jnp.ndarray, S: jnp.ndarray, gp_post: GPPost) -> jnp.ndarray:
        M, D = self.zs.shape
        Kzz = make_gram(self.kernel.K, drift_params, self.zs, self.zs, jitter=self.jitter)
        Kzz_inv = jnp.linalg.inv(Kzz)
        E_Kxz = vmap(partial(self.kernel.E_Kxz, self.expectation, key, m=m, S=S, kernel_params=drift_params))(self.zs)[None] # (1, n_inducing)
        E_f = E_Kxz @ Kzz_inv @ gp_post['q_u_mu'].T
        return E_f[0]

    def ff(self, drift_params: Dict[str, Any], key: jr.PRNGKey, t: jnp.ndarray, m: jnp.ndarray, S: jnp.ndarray, gp_post: GPPost) -> jnp.ndarray:
        keys = jr.split(key, 2)
        M, D = self.zs.shape
        Kzz = make_gram(self.kernel.K, drift_params, self.zs, self.zs, jitter=self.jitter)
        Kzz_inv = jnp.linalg.inv(Kzz)
        E_KzxKxz = vmap(vmap(partial(self.kernel.E_KzxKxz, self.expectation, keys[0], m=m, S=S, kernel_params=drift_params), (None, 0)), (0, None))(self.zs, self.zs) # (n_inducing, n_inducing)

        term1 = D * (self.kernel.E_Kxx(self.expectation, keys[1], m, S, drift_params) - jnp.trace(Kzz_inv @ E_KzxKxz))
        term2 = jnp.trace(Kzz_inv @ gp_post['q_u_sigma'].sum(0) @ Kzz_inv @ E_KzxKxz)
        term3 = jnp.trace(E_KzxKxz @ Kzz_inv @ gp_post['q_u_mu'].T @ gp_post['q_u_mu'] @ Kzz_inv)
        return term1 + term2 + term3

    def dfdx(self, drift_params: Dict[str, Any], key: jr.PRNGKey, t: jnp.ndarray, m: jnp.ndarray, S: jnp.ndarray, gp_post: GPPost) -> jnp.ndarray:
        M, D = self.zs.shape
        Kzz = make_gram(self.kernel.K, drift_params, self.zs, self.zs, jitter=self.jitter)
        Kzz_inv = jnp.linalg.inv(Kzz)
        E_dKzxdx = vmap(partial(self.kernel.E_dKzxdx, self.expectation, key, m=m, S=S, kernel_params=drift_params))(self.zs)
        return gp_post['q_u_mu'] @ Kzz_inv @ E_dKzxdx # (D, D)

    def update_dynamics_params(self, key: jr.PRNGKey, t_grid: jnp.ndarray, marginal_params: MarginalParams, trial_mask: jnp.ndarray, drift_params: dict[str, Any], inputs: jnp.ndarray, input_effect: jnp.ndarray, sigma: int = 1.) -> GPPost:
        del_t = t_grid[1:] - t_grid[:-1] # (T-1)
        ms, Ss, SSs = marginal_params['m'], marginal_params['S'], marginal_params['SS']
        batch_size, T, D = ms.shape
        M = self.zs.shape[0]
        trans_mask = trial_mask[..., :-1] & trial_mask[..., 1:]

        keys = jr.split(key, 3)
        def _q_u_sigma_helper(ms, Ss, mask, del_t, kernel_params):
            def step(mask_t, m_t, S_t):
                def compute(_):
                    return vmap(vmap(partial(self.kernel.E_KzxKxz, self.expectation, keys[0], kernel_params=kernel_params), (None, 0, None, None)), (0, None, None, None))(self.zs, self.zs, m_t, S_t)
                def skip(_):
                    return jnp.zeros((M, M))
                return jax.lax.cond(mask_t, compute, skip, operand=None)

            E_KzxKxz_on_grid = jax.vmap(step)(mask, ms[:-1], Ss[:-1])  # (T-1, M, M)
            int_E_KzxKxz = (del_t[:, None, None] * E_KzxKxz_on_grid).sum(0)
            return int_E_KzxKxz  # (M, M)

        def _q_u_mu_helper1(ms, Ss, inputs, mask, del_t, B, kernel_params):
            ms_diff = ms[1:] - ms[:-1]  # (T-1, D)
            def step(mask_t, m_t, S_t):
                def compute(_):
                    return vmap(partial(self.kernel.E_Kxz, self.expectation, keys[1], kernel_params=kernel_params), (0, None, None))(self.zs, m_t, S_t)
                def skip(_):
                    return jnp.zeros((M))
                return jax.lax.cond(mask_t, compute, skip, operand=None)

            E_Kxz_on_grid = jax.vmap(step)(mask, ms[:-1], Ss[:-1])  # (T-1, M)
            input_correction = (B[None] @ inputs[..., None]).squeeze(-1)  # (T, D)
            int_E_Kzx_ms_diff = (vmap(jnp.outer)(E_Kxz_on_grid, ms_diff - del_t[:, None] * input_correction[:-1])).sum(0)
            return int_E_Kzx_ms_diff

        def _q_u_mu_helper2(ms, Ss, SSs, mask, kernel_params):
            Ss_diff = (SSs - Ss[:-1])  # (T-1, D, D)
            def step(mask_t, m_t, S_t):
                def compute(_):
                    return vmap(partial(self.kernel.E_dKzxdx, self.expectation, keys[2], kernel_params=kernel_params), (0, None, None))(self.zs, m_t, S_t)
                def skip(_):
                    return jnp.zeros((M, D))
                return jax.lax.cond(mask_t, compute, skip, operand=None)

            E_dKzxdx_on_grid = jax.vmap(step)(mask, ms[:-1], Ss[:-1])  # (T-1, M, D)
            int_E_dKzxdx_Ss_diff = (E_dKzxdx_on_grid @ Ss_diff).sum(0)
            return int_E_dKzxdx_Ss_diff  # (M, D)

        Kzz = make_gram(self.kernel.K, drift_params, self.zs, self.zs, jitter=self.jitter)        
        int_E_KzxKxz = vmap(partial(_q_u_sigma_helper, del_t=del_t, kernel_params=drift_params))(ms, Ss, trans_mask).sum(0) # vmap over batches
        q_u_sigma = Kzz @ jnp.linalg.solve(Kzz + (1/(sigma**2)) * int_E_KzxKxz, Kzz)
        q_u_sigma = q_u_sigma[None].repeat(ms.shape[-1], 0) # (D, n_inducing, n_inducing)

        int1 = vmap(partial(_q_u_mu_helper1, del_t=del_t, B=input_effect, kernel_params=drift_params))(ms, Ss, inputs, trans_mask).sum(0) # vmap over batches
        int2 = vmap(partial(_q_u_mu_helper2, kernel_params=drift_params))(ms, Ss, SSs, trans_mask).sum(0) # vmap over batches
        q_u_mu = (1/(sigma)**2) * (Kzz @ jnp.linalg.solve(Kzz + (1/(sigma**2)) * int_E_KzxKxz, int1 + int2)).T

        gp_post = {'q_u_mu': q_u_mu, 'q_u_sigma': q_u_sigma}
        return gp_post

class RFFPost(TypedDict):
    """
    Represents the variational posterior over the RFF weights, q(w_k) = N(q_w_mu[k], q_w_sigma[k]) for each output dim k

    - q_w_mu: a shape (K, n_features) array
    - q_w_sigma: a shape (K, n_features, n_features) array
    """
    q_w_mu: jnp.ndarray
    q_w_sigma: jnp.ndarray

class ScalableGP(SDE):
    """
    A GP-SDE whose drift has an RBF kernel GP prior, approximated with QMC-sampled random Fourier features (RFF)
        f_k(x) = phi(x)^T w_k,  phi(x) = output_scale * sqrt(2/M) * cos(omegas @ x + biases)
    With paired features (default), each frequency appears twice, with phases 0 and -pi/2, so phi(x) stacks
    cos(omega @ x) and sin(omega @ x); this removes the phase noise of random-phase features.

    Expectations under q(x) are computed in closed form, and the cost scales linearly with the latent dimension
    (as opposed to exponentially with the inducing points of SparseGP).

    The prior on the weights is conditioned on fixed points of the drift and the Jacobians around them,
     f(s) = 0 and df/dx(s) = J.

    drift_params contains
    - length_scales: shape () or (K) if shared across outputs; shape (K) or (K, K) if per_output_lengthscales
    - log_output_scale: scalar
    - fixed_points (L, K), jacobians (L, K, K), log_lambda_fp (scalar or (L)): only if not passed to __init__

    NOTE: hard constraints (small lambda_fp, jitter) make the prior precision badly conditioned with float32;
    use jax_enable_x64
    """
    def __init__(
            self,
            latent_dim: int,
            n_features: int,
            per_output_lengthscales: bool = False,
            condition_on_fixed_points: bool = True,
            fixed_points: Optional[jnp.ndarray] = None,
            jacobians: Optional[jnp.ndarray] = None,
            lambda_fp: Optional[float] = 1e-8,
            jitter: float = 1e-8,
            seed: int = 0,
            feature_type: str = 'paired',
            chunk_size: int = 128,
    ) -> None:
        """
        Params:
        ------------
        latent_dim: the dimension K of the latent space
        n_features: the number of random frequencies; the model has M = n_features features for feature_type 'cos'
            and M = 2 * n_features for 'paired'
        per_output_lengthscales: if True, each output dim f_k has its own length scales (and its own features)
        condition_on_fixed_points: if True, condition the prior on the weights on the fixed points
        fixed_points, jacobians: if None, they are read from drift_params (and learned)
        lambda_fp: noise variance of the constraints f(s) = 0; if None, read from drift_params['log_lambda_fp'] (and learned)
        jitter: noise variance of the Jacobian constraints
        seed: seed for the Sobol sequence
        feature_type: 'paired' (cos and sin of each frequency) or 'cos' (cos with a random phase)
        chunk_size: number of time points processed in parallel in the M-step (slower but more memory efficient)
        """
        super().__init__(None, latent_dim)
        self.per_output_lengthscales = per_output_lengthscales
        self.condition_on_fixed_points = condition_on_fixed_points
        self.fixed_points = fixed_points
        self.jacobians = jacobians
        self.lambda_fp = lambda_fp
        self.jitter = jitter
        self.feature_type = feature_type
        self.omegas, self.biases = initialize_rff_features(n_features, latent_dim, seed, feature_type) # (M, K), (M)
        self.n_features = len(self.biases) # M, the total number of features
        self.chunk_size = chunk_size

    def _scaled_omegas(self, drift_params: Dict[str, Any]) -> jnp.ndarray:
        """
        Frequencies divided by the length scales, a shape (F, M, K) array,
        where F = 1 if the length scales are shared across outputs and F = K if per_output_lengthscales
        """
        D = self.latent_dim
        length_scales = jnp.asarray(drift_params['length_scales'])
        if self.per_output_lengthscales:
            if length_scales.ndim < 2:
                length_scales = jnp.atleast_1d(length_scales)[:, None] # one isotropic length scale per output
            length_scales = jnp.broadcast_to(length_scales, (D, D)) # (D_out, D_in)
        else:
            length_scales = jnp.broadcast_to(length_scales, (1, D))
        return self.omegas[None] / length_scales[:, None, :]

    def _prior(self, drift_params: Dict[str, Any]) -> Tuple[jnp.ndarray, jnp.ndarray]:
        """
        Prior on the weights, p(w_k) = N(mu_w[k], P0^{-1})

        Returns:
        ------------
        mu_w: a shape (K, M) array
        P0: a shape (F, M, M) array (F = 1 when P0 is shared across outputs)
        """
        K, M = self.latent_dim, self.n_features
        if not self.condition_on_fixed_points:
            return jnp.zeros((K, M)), jnp.eye(M)[None]

        fixed_points = self.fixed_points if self.fixed_points is not None else drift_params['fixed_points']
        jacobians = self.jacobians if self.jacobians is not None else drift_params['jacobians']
        lambda_fp = self.lambda_fp if self.lambda_fp is not None else jnp.exp(drift_params['log_lambda_fp'])
        output_scale = jnp.exp(drift_params['log_output_scale'])

        omegas = self._scaled_omegas(drift_params) # (F, M, K)
        A, v = vmap(
            partial(
                build_A_v, fixed_points, jacobians, biases=self.biases, output_scale=output_scale
            )
        )(omegas) # (F, n_constr, M), (F, K, n_constr)
        Lambda = build_lambda(fixed_points.shape[0], K, lambda_fp, self.jitter) # (n_constr)
        mu_w, P0 = vmap(
            partial(conditioned_prior, Lambda=Lambda)
        )(A, v) # (F, K, M), (F, M, M)

        if self.per_output_lengthscales:
            mu_w = mu_w[jnp.arange(K), jnp.arange(K)] # output k uses feature set k
        else:
            mu_w = mu_w[0]
        return mu_w, P0

    def drift(self, drift_params: Dict[str, Any], x: jnp.ndarray, t: jnp.ndarray) -> None:
        return None

    def prior_term(self, drift_params: Dict[str, Any], gp_post: RFFPost) -> float:
        """
        Computes sum of -KL[q(w_k)||p(w_k)] across K dimensions.

        Assumes Sigma_q is symmetric.
        """
        K, M = gp_post['q_w_mu'].shape
        mu_w, P0 = self._prior(drift_params)
        P0 = jnp.broadcast_to(P0, (K, M, M))

        def _kl(mu_q, Sigma_q, mu_p, P_p):
            diff = mu_q - mu_p
            return 0.5 * (jnp.sum(P_p * Sigma_q) + diff @ P_p @ diff - M
                          - jnp.linalg.slogdet(P_p)[1] - jnp.linalg.slogdet(Sigma_q)[1])

        kl = vmap(_kl)(gp_post['q_w_mu'], gp_post['q_w_sigma'], mu_w, P0).sum()
        return -kl

    def get_posterior_f_mean(
            self,
            gp_post: RFFPost,
            drift_params: Dict[str, Any],
            xs: jnp.ndarray
    ) -> jnp.ndarray:
        """
        Computes posterior mean of f under q(w) on a grid of points xs, a shape (N_pts, K) array
        """
        output_scale = jnp.exp(drift_params['log_output_scale'])
        Phi = vmap(
            partial(
                rff_features, xs, biases=self.biases, output_scale=output_scale
            )
        )(self._scaled_omegas(drift_params)) # (F, N_pts, M)
        f_mean = jnp.sum(Phi * gp_post['q_w_mu'][:, None, :], -1).T # (N_pts, K)
        return f_mean

    def get_posterior_f_var(
            self,
            gp_post: RFFPost,
            drift_params: Dict[str, Any],
            xs: jnp.ndarray
    ) -> jnp.ndarray:
        """
        Computes posterior variance of f under q(w) on a grid of points xs, a shape (N_pts, K) array
        (the K columns are identical unless per_output_lengthscales)
        """
        output_scale = jnp.exp(drift_params['log_output_scale'])
        Phi = vmap(
            partial(
                rff_features, xs, biases=self.biases, output_scale=output_scale
            )
        )(self._scaled_omegas(drift_params)) # (F, N_pts, M)
        f_var = jnp.sum((Phi @ gp_post['q_w_sigma']) * Phi, -1).T # (N_pts, K)
        return f_var

    def f(
            self,
            drift_params: Dict[str, Any],
            key: jr.PRNGKey,
            t: jnp.ndarray,
            m: jnp.ndarray,
            S: jnp.ndarray,
            gp_post: RFFPost) -> jnp.ndarray:
        output_scale = jnp.exp(drift_params['log_output_scale'])
        E_phi, _ = vmap(
            partial(
                rff_first_moments, m, S, biases=self.biases, output_scale=output_scale
            )
        )(self._scaled_omegas(drift_params)) # (F, M)
        return jnp.sum(gp_post['q_w_mu'] * E_phi, -1) # (K)

    def ff(
            self,
            drift_params: Dict[str, Any],
            key: jr.PRNGKey,
            t: jnp.ndarray,
            m: jnp.ndarray,
            S: jnp.ndarray,
            gp_post: RFFPost
    ) -> jnp.ndarray:
        output_scale = jnp.exp(drift_params['log_output_scale'])
        E_phiphiT = vmap(
            partial(
                rff_second_moment, m, S, biases=self.biases, output_scale=output_scale
            )
        )(self._scaled_omegas(drift_params)) # (F, M, M)

        # sum_k E[f_k^2] = sum_k tr((q_w_sigma[k] + q_w_mu[k] q_w_mu[k]^T) E[phi phi^T])
        trace = gp_post['q_w_sigma'] + vmap(jnp.outer)(gp_post['q_w_mu'], gp_post['q_w_mu']) # (K, M, M)
        if not self.per_output_lengthscales:
            trace = trace.sum(0, keepdims=True) # (1, M, M), all outputs share E[phi phi^T]
        return jnp.sum(trace * E_phiphiT)

    def dfdx(
            self,
            drift_params: Dict[str, Any],
            key: jr.PRNGKey, t: jnp.ndarray,
            m: jnp.ndarray,
            S: jnp.ndarray,
            gp_post: RFFPost
    ) -> jnp.ndarray:
        K, M = gp_post['q_w_mu'].shape
        output_scale = jnp.exp(drift_params['log_output_scale'])
        _, E_dphi = vmap(
            partial(
                rff_first_moments, m, S, biases=self.biases, output_scale=output_scale
            )
        )(self._scaled_omegas(drift_params)) # (F, M, K)
        return jnp.einsum('km,kmj->kj', gp_post['q_w_mu'], jnp.broadcast_to(E_dphi, (K, M, K))) # (K, K)

    def update_dynamics_params(
            self,
            key: jr.PRNGKey,
            t_grid: jnp.ndarray,
            marginal_params: MarginalParams,
            trial_mask: jnp.ndarray,
            drift_params: Dict[str, Any],
            inputs: jnp.ndarray,
            input_effect: jnp.ndarray,
            sigma: float = 1.
    ) -> RFFPost:
        del_t = t_grid[1:] - t_grid[:-1] # (T-1)
        ms, Ss, SSs = marginal_params['m'], marginal_params['S'], marginal_params['SS']
        batch_size, T, K = ms.shape
        M = self.n_features
        trans_mask = trial_mask[..., :-1] & trial_mask[..., 1:] # (batch_size, T-1)

        omegas = self._scaled_omegas(drift_params) # (F, M, K)
        F = omegas.shape[0]
        output_scale = jnp.exp(drift_params['log_output_scale'])
        first_moments = partial(rff_first_moments, biases=self.biases, output_scale=output_scale)
        second_moment = partial(rff_second_moment, biases=self.biases, output_scale=output_scale)


        input_correction = inputs[:, :-1] @ input_effect.T # (batch_size, T-1, K)
        # drift target
        dm = ms[:, 1:] - ms[:, :-1] - del_t[:, None] * input_correction # (batch_size, T-1, K)
        cov_x_dx = jnp.swapaxes(SSs, -1, -2) - Ss[:, :-1] # (batch_size, T-1, K, K), Cov(x_t, x_{t+1} - x_t)
        w = trans_mask.astype(ms.dtype) # (batch_size, T-1)

        # the update processed as a scan over chunks of time, each vmapped
        # this requires merging trial and time into a single axis and padding to a
        # multiple of the last chunk (the padding gets 0 weight)
        n = batch_size * (T - 1)
        c = min(self.chunk_size, n)
        n_pad = (-n) % c
        def _chunks(x, mode):
            x = x.reshape(n, *x.shape[2:])
            x = jnp.pad(x, [(0, n_pad)] + [(0, 0)] * (x.ndim - 1), mode=mode)
            return x.reshape(-1, c, *x.shape[1:]) # (n_chunks, c, ...)
        # edge = pad with the last entry, constant = ad with 0
        xs = (_chunks(ms[:, :-1], 'edge'), _chunks(Ss[:, :-1], 'edge'), _chunks(dm, 'edge'), _chunks(cov_x_dx, 'edge'),
              _chunks(w, 'constant'), _chunks(w * del_t, 'constant'))

        @jax.checkpoint # recompute each chunk in the backward pass instead of storing - saves memory
        def _chunk_step(carry, chunk):
            int_E_phiphiT, G = carry
            m, S, dm, cov_x_dx, w, w_dt = chunk
            E_phi, E_dphi = vmap(lambda m, S: vmap(partial(first_moments, m, S))(omegas))(m, S) # (c, F, M), (c, F, M, K)
            E_phiphiT = vmap(lambda m, S: vmap(partial(second_moment, m, S))(omegas))(m, S) # (c, F, M, M)
            E_phi = jnp.broadcast_to(E_phi, (c, K, M))
            E_dphi = jnp.broadcast_to(E_dphi, (c, K, M, K))

            # G[k] += sum_t E[phi(x_t) (dx_{t,k} - del_t (B v_t)_k)]
            int_E_phiphiT = int_E_phiphiT + jnp.einsum('t,tfmn->fmn', w_dt, E_phiphiT)
            G = G + jnp.einsum('t,tkm,tk->km', w, E_phi, dm) + jnp.einsum('t,tkmj,tjk->km', w, E_dphi, cov_x_dx)
            return (int_E_phiphiT, G), None

        (int_E_phiphiT, G), _ = jax.lax.scan(
            _chunk_step,
            (jnp.zeros((F, M, M), ms.dtype), jnp.zeros((K, M), ms.dtype)),
            xs
        )

        mu_w, P0 = self._prior(drift_params) # (K, M), (F, M, M)
        P = P0 + (1 / sigma**2) * int_E_phiphiT # (F, M, M)
        L_P = jnp.linalg.cholesky(P)
        q_w_sigma = vmap(lambda L: cho_solve((L, True), jnp.eye(M)))(L_P) # (F, M, M)
        rhs = (1 / sigma**2) * G + (P0 @ mu_w[..., None])[..., 0] # (K, M)
        q_w_mu = (q_w_sigma @ rhs[..., None])[..., 0] # (K, M)
        q_w_sigma = jnp.broadcast_to(q_w_sigma, (K, M, M))

        gp_post = {'q_w_mu': q_w_mu, 'q_w_sigma': q_w_sigma}
        return gp_post

class ConditionedSparseGP(SparseGP):
    """
    A GP-SDE whose GP prior on the drift is conditioned on fixed points s_l and Jacobians J_l of the drift,
    f(s_l) = 0 and df/dx(s_l) = J_l (see Duncker et al., 2019)

    Inducing points u = f(zs) and the fixed-point constraints c = [f(s); df/dx(s)] form an augmented inducing set
    with gram matrix K_aug. Conditioning on the constraints gives
        p(u_k) = N(p_mu[k], Omega),  Omega = Kzz - Kzc Kcc^{-1} Kcz,  p_mu[k] = Kzc Kcc^{-1} c_k
        f_k(x) | u_k = a_u(x)^T u_k + a_c(x)^T c_k + eps(x),  [a_u(x); a_c(x)] = K_aug^{-1} k_aug(x)
    where Var[eps(x)] = k(x, x) - k_aug(x)^T K_aug^{-1} k_aug(x).

    drift_params contains the kernel parameters, plus
    - fixed_points (L, D), jacobians (L, D, D): only if not passed to __init__

    NOTE: constraints are hard (only jitter on K_aug); use jax_enable_x64
    """
    def __init__(self, zs: jnp.ndarray, kernel: Kernel, fixed_points: Optional[jnp.ndarray] = None, jacobians: Optional[jnp.ndarray] = None, expectation: Optional[Expectation] = None, jitter: float = 1e-4) -> None:
        """
        Params:
        ------------
        zs: a shape (n_inducing, D) array, the inducing points
        kernel: the kernel of the GP prior; must be differentiable in its inputs
        fixed_points: a shape (L, D) array; if None, read from drift_params (and learned)
        jacobians: a shape (L, D, D) array, J[l, k, j] = df_k/dx_j at fixed point l; if None, read from drift_params (and learned)
        expectation: object for computing expectations under q(x), passed to the kernel expectations
        jitter
        """
        super().__init__(zs, kernel, expectation, jitter)
        self.fixed_points = fixed_points
        self.jacobians = jacobians

    def _constraints(self, drift_params: Dict[str, Any]) -> Tuple[jnp.ndarray, jnp.ndarray]:
        """
        Returns:
        ------------
        fixed_points: a shape (L, D) array
        cs: a shape (D, L + L*D) array, the constraint values per output dim, c_k = [0_L; J[:, k, :].ravel()]
        """
        fixed_points = self.fixed_points if self.fixed_points is not None else drift_params['fixed_points']
        jacobians = self.jacobians if self.jacobians is not None else drift_params['jacobians']
        L, D = fixed_points.shape
        cs = jnp.concatenate([jnp.zeros((D, L)), jacobians.transpose(1, 0, 2).reshape(D, L * D)], axis=1)
        return fixed_points, cs

    # --------- augmented inducing set: zs, f(s), df/dx(s) ----------
    def _aug_gram(self, drift_params: Dict[str, Any], fixed_points: jnp.ndarray) -> jnp.ndarray:
        """
        Gram matrix K_aug of [f(zs); f(s); df/dx(s)], a shape (M + L + L*D, M + L + L*D) array
        """
        L, D = fixed_points.shape
        z_all = jnp.concatenate([self.zs, fixed_points], axis=0) # (M + L, D)
        dK = jax.grad(self.kernel.K, argnums=1) # d/dx2 k(x1, x2)
        ddK = jacfwd(jax.grad(self.kernel.K, argnums=0), argnums=1) # d^2/(dx1 dx2) k(x1, x2)

        K_zz = make_gram(self.kernel.K, drift_params, z_all, z_all, jitter=None) # (M + L, M + L)
        K_zd = vmap(vmap(dK, (None, 0, None)), (0, None, None))(z_all, fixed_points, drift_params).reshape(len(z_all), L * D) # Cov(f(z), df/dx(s))
        K_dd = vmap(vmap(ddK, (None, 0, None)), (0, None, None))(fixed_points, fixed_points, drift_params).transpose(0, 2, 1, 3).reshape(L * D, L * D)

        K_aug = jnp.block([[K_zz, K_zd], [K_zd.T, K_dd]])
        return K_aug + self.jitter * jnp.eye(len(K_aug))

    def _aug_kernel_vector(self, drift_params: Dict[str, Any], x: jnp.ndarray, fixed_points: jnp.ndarray) -> jnp.ndarray:
        """
        k_aug(x) = Cov(f(x), [f(zs); f(s); df/dx(s)]), a shape (M + L + L*D) array
        """
        z_all = jnp.concatenate([self.zs, fixed_points], axis=0)
        k_z = vmap(partial(self.kernel.K, x, kernel_params=drift_params))(z_all) # (M + L)
        k_d = vmap(partial(jax.grad(self.kernel.K, argnums=1), x, kernel_params=drift_params))(fixed_points).ravel() # (L*D)
        return jnp.concatenate([k_z, k_d])

    def _aug_kernel_expectations(self, drift_params: Dict[str, Any], key: jnp.ndarray, m: jnp.ndarray, S: jnp.ndarray, fixed_points: jnp.ndarray) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
        """
        Expectations of the augmented kernel vector under q(x) = N(m, S). Derivative blocks are derivatives of the
        kernel expectations with respect to the fixed-point locations (differentiation under the integral).

        Returns:
        ------------
        E_k: a shape (A) array, E[k_aug(x)]
        E_kk: a shape (A, A) array, E[k_aug(x) k_aug(x)^T]
        E_dk: a shape (A, D) array, E[d k_aug(x) / dx]
        """
        L, D = fixed_points.shape
        z_all = jnp.concatenate([self.zs, fixed_points], axis=0)
        keys = jr.split(key, 3)
        E_Kxz = lambda z: self.kernel.E_Kxz(self.expectation, keys[0], z, m, S, drift_params)
        E_KzxKxz = lambda z1, z2: self.kernel.E_KzxKxz(self.expectation, keys[1], z1, z2, m, S, drift_params)
        E_dKzxdx = lambda z: self.kernel.E_dKzxdx(self.expectation, keys[2], z, m, S, drift_params)

        E_k = jnp.concatenate([vmap(E_Kxz)(z_all), vmap(jax.grad(E_Kxz))(fixed_points).ravel()])

        E_kk_zz = vmap(vmap(E_KzxKxz, (None, 0)), (0, None))(z_all, z_all) # (M + L, M + L)
        E_kk_zd = vmap(vmap(jax.grad(E_KzxKxz, argnums=1), (None, 0)), (0, None))(z_all, fixed_points).reshape(len(z_all), L * D)
        E_kk_dd = vmap(vmap(jacfwd(jax.grad(E_KzxKxz, argnums=0), argnums=1), (None, 0)), (0, None))(fixed_points, fixed_points).transpose(0, 2, 1, 3).reshape(L * D, L * D)
        E_kk = jnp.block([[E_kk_zz, E_kk_zd], [E_kk_zd.T, E_kk_dd]])

        E_dk_d = vmap(jacfwd(E_dKzxdx))(fixed_points).transpose(0, 2, 1).reshape(L * D, D) # rows (l, j): E[d^2 k(x, s_l) / dx ds_j]
        E_dk = jnp.concatenate([vmap(E_dKzxdx)(z_all), E_dk_d], axis=0)
        return E_k, E_kk, E_dk

    def _feature_expectations(self, drift_params: Dict[str, Any], key: jnp.ndarray, m: jnp.ndarray, S: jnp.ndarray, fixed_points: jnp.ndarray, L_aug: jnp.ndarray) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray, float]:
        """
        Expectations of a(x) = K_aug^{-1} k_aug(x) under q(x) = N(m, S)

        Returns:
        ------------
        E_a: a shape (A) array, E[a(x)]
        E_aa: a shape (A, A) array, E[a(x) a(x)^T]
        E_da: a shape (A, D) array, E[da(x)/dx]
        E_eps: scalar, E[Var[eps(x)]] = E[k(x, x)] - tr(K_aug^{-1} E[k_aug k_aug^T])
        """
        E_k, E_kk, E_dk = self._aug_kernel_expectations(drift_params, key, m, S, fixed_points)
        E_a = cho_solve((L_aug, True), E_k)
        Kinv_E_kk = cho_solve((L_aug, True), E_kk)
        E_aa = cho_solve((L_aug, True), Kinv_E_kk.T)
        E_da = cho_solve((L_aug, True), E_dk)
        E_eps = self.kernel.E_Kxx(self.expectation, key, m, S, drift_params) - jnp.trace(Kinv_E_kk)
        return E_a, E_aa, E_da, E_eps

    def _conditional_prior(self, K_aug: jnp.ndarray, cs: jnp.ndarray) -> Tuple[jnp.ndarray, jnp.ndarray]:
        """
        Prior on the inducing points conditioned on the fixed points

        Returns:
        ------------
        p_mu: a shape (D, M) array, Kzc Kcc^{-1} c_k for each output dim k
        Omega: a shape (M, M) array, Kzz - Kzc Kcc^{-1} Kcz
        """
        M = self.zs.shape[0]
        K_zc, K_cc = K_aug[:M, M:], K_aug[M:, M:]
        L_cc = jnp.linalg.cholesky(K_cc)
        p_mu = (K_zc @ cho_solve((L_cc, True), cs.T)).T
        Omega = K_aug[:M, :M] - K_zc @ cho_solve((L_cc, True), K_zc.T) + self.jitter * jnp.eye(M)
        return p_mu, Omega

    def prior_term(self, drift_params: Dict[str, Any], gp_post: GPPost) -> float:
        """
        Computes sum of -KL[q(u_k)||p(u_k)] across D dimensions k = 1, ..., D, with p(u_k) conditioned on the fixed points
        """
        fixed_points, cs = self._constraints(drift_params)
        p_mu, Omega = self._conditional_prior(self._aug_gram(drift_params, fixed_points), cs)
        q_dist = tfd.MultivariateNormalFullCovariance(gp_post['q_u_mu'], gp_post['q_u_sigma'])
        p_dist = tfd.MultivariateNormalFullCovariance(p_mu, Omega)
        kl = tfd.kl_divergence(q_dist, p_dist).sum()
        return -kl

    def get_posterior_f_mean(self, gp_post: GPPost, drift_params: Dict[str, Any], xs: jnp.ndarray) -> jnp.ndarray:
        """
        Computes posterior mean of f on a grid of points xs, a shape (N_pts, D) array
        """
        fixed_points, cs = self._constraints(drift_params)
        L_aug = jnp.linalg.cholesky(self._aug_gram(drift_params, fixed_points))
        K_xa = vmap(partial(self._aug_kernel_vector, drift_params, fixed_points=fixed_points))(xs) # (N_pts, A)
        u_aug = jnp.concatenate([gp_post['q_u_mu'], cs], axis=1) # (D, A)
        f_mean = K_xa @ cho_solve((L_aug, True), u_aug.T)
        return f_mean

    def get_posterior_f_var(self, gp_post: GPPost, drift_params: Dict[str, Any], xs: jnp.ndarray) -> jnp.ndarray:
        """
        Computes posterior variance of f on a grid of points xs, a shape (N_pts, D) array
        """
        M = self.zs.shape[0]
        fixed_points, _ = self._constraints(drift_params)
        L_aug = jnp.linalg.cholesky(self._aug_gram(drift_params, fixed_points))
        K_xa = vmap(partial(self._aug_kernel_vector, drift_params, fixed_points=fixed_points))(xs) # (N_pts, A)
        a = cho_solve((L_aug, True), K_xa.T) # (A, N_pts)
        K_xx = vmap(lambda x: self.kernel.K(x, x, drift_params))(xs) # (N_pts)
        f_var = (K_xx - jnp.sum(K_xa.T * a, 0))[:, None] + jnp.einsum('mn,kmp,pn->nk', a[:M], gp_post['q_u_sigma'], a[:M])
        return f_var

    # --------- Closed-form expectations wrt q(u) and q(x) ----------
    def f(self, drift_params: Dict[str, Any], key: jnp.ndarray, t: jnp.ndarray, m: jnp.ndarray, S: jnp.ndarray, gp_post: GPPost) -> jnp.ndarray:
        M = self.zs.shape[0]
        fixed_points, cs = self._constraints(drift_params)
        L_aug = jnp.linalg.cholesky(self._aug_gram(drift_params, fixed_points))
        E_a, _, _, _ = self._feature_expectations(drift_params, key, m, S, fixed_points, L_aug)
        return gp_post['q_u_mu'] @ E_a[:M] + cs @ E_a[M:] # (D)

    def ff(self, drift_params: Dict[str, Any], key: jnp.ndarray, t: jnp.ndarray, m: jnp.ndarray, S: jnp.ndarray, gp_post: GPPost) -> jnp.ndarray:
        M, D = self.zs.shape
        fixed_points, cs = self._constraints(drift_params)
        L_aug = jnp.linalg.cholesky(self._aug_gram(drift_params, fixed_points))
        _, E_aa, _, E_eps = self._feature_expectations(drift_params, key, m, S, fixed_points, L_aug)

        # sum_k E[f_k^2] = sum_k E[(a_u^T u_k + a_c^T c_k)^2] + D E[Var[eps]]
        W = gp_post['q_u_sigma'].sum(0) + gp_post['q_u_mu'].T @ gp_post['q_u_mu'] # (M, M)
        term1 = jnp.sum(W * E_aa[:M, :M])
        term2 = 2 * jnp.sum(gp_post['q_u_mu'] * (cs @ E_aa[M:, :M]))
        term3 = jnp.sum(cs * (cs @ E_aa[M:, M:]))
        return term1 + term2 + term3 + D * E_eps

    def dfdx(self, drift_params: Dict[str, Any], key: jnp.ndarray, t: jnp.ndarray, m: jnp.ndarray, S: jnp.ndarray, gp_post: GPPost) -> jnp.ndarray:
        M = self.zs.shape[0]
        fixed_points, cs = self._constraints(drift_params)
        L_aug = jnp.linalg.cholesky(self._aug_gram(drift_params, fixed_points))
        _, _, E_da, _ = self._feature_expectations(drift_params, key, m, S, fixed_points, L_aug)
        return gp_post['q_u_mu'] @ E_da[:M] + cs @ E_da[M:] # (D, D)

    def update_dynamics_params(self, key: jnp.ndarray, t_grid: jnp.ndarray, marginal_params: MarginalParams, trial_mask: jnp.ndarray, drift_params: Dict[str, Any], inputs: jnp.ndarray, input_effect: jnp.ndarray, sigma: float = 1.) -> GPPost:
        del_t = t_grid[1:] - t_grid[:-1] # (T-1)
        ms, Ss, SSs = marginal_params['m'], marginal_params['S'], marginal_params['SS']
        batch_size, T, D = ms.shape
        M = self.zs.shape[0]
        trans_mask = trial_mask[..., :-1] & trial_mask[..., 1:] # (batch_size, T-1)

        fixed_points, cs = self._constraints(drift_params)
        K_aug = self._aug_gram(drift_params, fixed_points)
        L_aug = jnp.linalg.cholesky(K_aug)
        feature_expectations = partial(self._feature_expectations, drift_params, key, fixed_points=fixed_points, L_aug=L_aug)

        def _suff_stats(ms, Ss, SSs, inputs, mask):
            w = mask.astype(ms.dtype) # (T-1)
            E_a, E_aa, E_da, _ = vmap(feature_expectations)(m=ms[:-1], S=Ss[:-1]) # (T-1, A), (T-1, A, A), (T-1, A, D)
            int_E_aa_uu = jnp.einsum('t,tmn->mn', w * del_t, E_aa[:, :M, :M]) # (M, M)

            # G[k] = sum_t E[a_u(x_t) (dx_{t,k} - del_t (B v_t)_k)] - sum_t del_t E[a_u(x_t) a_c(x_t)^T] c_k
            input_correction = inputs[:-1] @ input_effect.T # (T-1, D)
            dm = ms[1:] - ms[:-1] - del_t[:, None] * input_correction # (T-1, D)
            cov_x_dx = jnp.swapaxes(SSs, -1, -2) - Ss[:-1] # (T-1, D, D), Cov(x_t, x_{t+1} - x_t)
            G = (jnp.einsum('t,tm,tk->km', w, E_a[:, :M], dm)
                 + jnp.einsum('t,tmj,tjk->km', w, E_da[:, :M], cov_x_dx)
                 - jnp.einsum('t,tmc,kc->km', w * del_t, E_aa[:, :M, M:], cs)) # (D, M)
            return int_E_aa_uu, G

        int_E_aa_uu, G = vmap(_suff_stats)(ms, Ss, SSs, inputs, trans_mask) # vmap over batches
        int_E_aa_uu, G = int_E_aa_uu.sum(0), G.sum(0) # (M, M), (D, M)

        # q(u_k) = N(mu_k, Sigma), Sigma^{-1} = Omega^{-1} + int_E_aa_uu / sigma^2, mu_k = Sigma (G_k / sigma^2 + Omega^{-1} p_mu_k)
        p_mu, Omega = self._conditional_prior(K_aug, cs) # (D, M), (M, M)
        B = Omega + (1/(sigma**2)) * Omega @ int_E_aa_uu @ Omega
        q_u_sigma = Omega @ jnp.linalg.solve(B, Omega)
        q_u_sigma = q_u_sigma[None].repeat(D, 0) # (D, n_inducing, n_inducing)
        q_u_mu = (Omega @ jnp.linalg.solve(B, (1/(sigma**2)) * Omega @ G.T + p_mu.T)).T # (D, n_inducing)

        gp_post = {'q_u_mu': q_u_mu, 'q_u_sigma': q_u_sigma}
        return gp_post