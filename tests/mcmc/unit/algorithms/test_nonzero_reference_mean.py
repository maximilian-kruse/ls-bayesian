import numpy as np
import pytest

from ls_bayesian.mcmc.algorithms.mhmc import MHMCAlgorithm
from ls_bayesian.mcmc.algorithms.mmala import MMALAAlgorithm
from ls_bayesian.mcmc.algorithms.phmc import PHMCAlgorithm
from ls_bayesian.mcmc.algorithms.pmala import PMALAAlgorithm
from ls_bayesian.mcmc.model import MCMCModel
from tests.mcmc import helpers
from tests.mcmc.unit.algorithms.test_mmala import _Varying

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
        approximation=helpers.DenseGaussianMeasure(np.zeros(DIM), covariance, seed=seed + 2),
    )
    posterior_covariance = np.linalg.inv(hessian + precision)
    posterior_mean = posterior_covariance @ (hessian @ minimizer + precision @ MEAN)
    return covariance, model, posterior_mean, posterior_covariance


# ==================================================================================================
@pytest.mark.parametrize("name", ["pmala", "phmc", "mmala", "mhmc"])
def test_samples_the_posterior_for_a_reference_with_nonzero_mean(name: str) -> None:
    covariance, model, posterior_mean, posterior_covariance = _setup(200)
    preconditioner = _Varying(covariance, seed=201, strength=0.8)
    algorithm = {
        "pmala": lambda: PMALAAlgorithm(model, 0.6),
        "phmc": lambda: PHMCAlgorithm(model, 0.5, 3, 0.2),
        "mmala": lambda: MMALAAlgorithm(model, 0.6, preconditioner),
        "mhmc": lambda: MHMCAlgorithm(model, 0.5, 3, preconditioner, jitter=0.2),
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
