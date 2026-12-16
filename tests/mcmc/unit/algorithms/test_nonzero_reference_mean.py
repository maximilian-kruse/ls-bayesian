import numpy as np
import pytest

from ls_bayesian.mcmc.algorithms.hmc import HMCAlgorithm
from ls_bayesian.mcmc.algorithms.mala import MALAAlgorithm
from ls_bayesian.mcmc.measures import MCMCModel
from tests.mcmc import helpers

pytestmark = pytest.mark.unit

DIM = 3
MEAN = np.array([40.0, -25.0, 15.0])


# ==================================================================================================
def _setup(seed: int):
    rng = np.random.default_rng(seed)
    covariance = helpers.random_spd_matrix(rng, DIM) / DIM
    precision = np.linalg.inv(covariance)
    hessian = helpers.random_spd_matrix(rng, DIM) / DIM
    minimizer = MEAN + rng.standard_normal(DIM)
    reference = helpers.DenseGaussianMeasure(MEAN, covariance, seed=seed + 1)
    model = MCMCModel(
        target=helpers.QuadraticTargetMeasure(hessian, minimizer),
        reference=reference,
    )
    fixed = helpers.dense_preconditioner(covariance)
    posterior_covariance = np.linalg.inv(hessian + precision)
    posterior_mean = posterior_covariance @ (hessian @ minimizer + precision @ MEAN)
    return model, fixed, posterior_mean, posterior_covariance


# ==================================================================================================
@pytest.mark.parametrize("name", ["mala", "preconditioned_mala", "hmc"])
def test_samples_the_posterior_for_a_reference_with_nonzero_mean(name: str) -> None:
    model, fixed, posterior_mean, posterior_covariance = _setup(200)
    algorithm = {
        "mala": lambda: MALAAlgorithm(model, 0.6),
        "preconditioned_mala": lambda: MALAAlgorithm(model, 0.6, fixed),
        "hmc": lambda: HMCAlgorithm(model, 0.5, 3, fixed, jitter=0.2),
    }[name]()
    rng = np.random.default_rng(202)
    state = posterior_mean.copy()
    samples = []
    for _ in range(30000):
        state, _ = algorithm.compute_step(state, rng)
        samples.append(state)
    chain = np.asarray(samples[2000:])
    np.testing.assert_allclose(chain.mean(axis=0), posterior_mean, atol=0.1)
    np.testing.assert_allclose(np.cov(chain.T), posterior_covariance, rtol=0.2, atol=0.05)
