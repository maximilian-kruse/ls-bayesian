import numpy as np
import pytest

from ls_bayesian.mcmc.algorithms.mhmc import MHMCAlgorithm
from ls_bayesian.mcmc.algorithms.phmc import PHMCAlgorithm
from ls_bayesian.mcmc.model import MCMCModel
from tests.mcmc import helpers
from tests.mcmc.unit.algorithms.test_mmala import _Constant, _Varying

pytestmark = pytest.mark.unit


# ==================================================================================================
def _problem(seed: int, dim: int = helpers.STATE_DIM):
    rng = np.random.default_rng(seed)
    covariance = helpers.random_spd_matrix(rng, dim)
    precision = np.linalg.inv(covariance)
    reference = helpers.DenseGaussianMeasure(np.zeros(dim), covariance, seed=seed + 1)
    hessian = helpers.random_spd_matrix(rng, dim)
    minimizer = rng.standard_normal(dim)
    target = helpers.QuadraticTargetMeasure(hessian, minimizer)
    return rng, covariance, precision, reference, hessian, minimizer, target


# ==================================================================================================
def test_energy_change_equals_the_hamiltonian_difference() -> None:
    """$\\Delta H$ of the telescoped form equals $H(u_I,v_I) - H(u_0,v_0)$ with $H = \\Phi +
    \\frac12 u^TC^{-1}u + \\frac12 v^TK(u)^{-1}v + \\frac12\\log\\det K(u)$, computed densely, and
    reversing the trajectory with the flipped velocity gives $-\\Delta H$."""
    rng, covariance, precision, reference, hessian, minimizer, target = _problem(90)
    preconditioner = _Varying(covariance, seed=91, strength=0.8)
    algorithm = MHMCAlgorithm(MCMCModel(target=target, reference=reference), 0.4, 3, preconditioner)

    def energy(u: np.ndarray, v: np.ndarray) -> float:
        local = preconditioner.at(u)
        k_inverse = local._precision
        difference = u - minimizer
        return float(
            0.5 * difference @ hessian @ difference
            + 0.5 * u @ precision @ u
            + 0.5 * v @ k_inverse @ v
            - 0.5 * local.log_determinant_ratio
        )

    u0 = rng.standard_normal(helpers.STATE_DIM)
    v0 = rng.standard_normal(helpers.STATE_DIM)
    forward = algorithm.integrate(u0, v0, 0.4, 3)
    expected = energy(forward.position, forward.velocity) - energy(u0, v0)
    np.testing.assert_allclose(forward.energy_change, expected, rtol=1e-8, atol=1e-10)
    backward = algorithm.integrate(forward.position, -forward.velocity, 0.4, 3)
    np.testing.assert_allclose(backward.position, u0, atol=1e-9)
    np.testing.assert_allclose(backward.velocity, -v0, atol=1e-9)
    np.testing.assert_allclose(backward.energy_change, -forward.energy_change, atol=1e-9)


# ==================================================================================================
def test_collapses_to_phmc_for_a_constant_preconditioner() -> None:
    dim = helpers.STATE_DIM
    rng, covariance, _, reference, _, _, target = _problem(100)
    k_covariance = helpers.random_spd_matrix(rng, dim)
    fixed = helpers.DenseGaussianMeasure(
        np.zeros(dim), k_covariance, seed=101, reference_covariance=covariance
    )
    local = helpers.DenseLocalGaussian(np.linalg.inv(k_covariance), covariance)
    phmc = PHMCAlgorithm(MCMCModel(target=target, reference=reference, approximation=fixed), 0.3, 4)
    mhmc = MHMCAlgorithm(MCMCModel(target=target, reference=reference), 0.3, 4, _Constant(local))
    u0 = rng.standard_normal(dim)
    v0 = rng.standard_normal(dim)
    first = phmc.integrate(u0, v0, 0.3, 4)
    second = mhmc.integrate(u0, v0, 0.3, 4)
    np.testing.assert_allclose(second.position, first.position, rtol=1e-9)
    np.testing.assert_allclose(second.energy_change, first.energy_change, rtol=1e-8, atol=1e-10)


# ==================================================================================================
def test_invariant_distribution_with_state_dependent_preconditioner() -> None:
    dim = 3
    rng = np.random.default_rng(120)
    covariance = helpers.random_spd_matrix(rng, dim) / dim
    precision = np.linalg.inv(covariance)
    reference = helpers.DenseGaussianMeasure(np.zeros(dim), covariance, seed=121)
    hessian = helpers.random_spd_matrix(rng, dim) / dim
    minimizer = rng.standard_normal(dim)
    model = MCMCModel(
        target=helpers.QuadraticTargetMeasure(hessian, minimizer), reference=reference
    )
    algorithm = MHMCAlgorithm(
        model, 0.5, 3, _Varying(covariance, seed=122, strength=1.0), jitter=0.2
    )
    posterior_covariance = np.linalg.inv(hessian + precision)
    posterior_mean = posterior_covariance @ hessian @ minimizer
    chain_rng = np.random.default_rng(123)
    state = posterior_mean.copy()
    samples, accepted = [], 0
    for _ in range(40000):
        state, was_accepted = algorithm.compute_step(state, chain_rng)
        samples.append(state)
        accepted += was_accepted
    chain = np.asarray(samples[2000:])
    assert 0.3 < accepted / 40000 < 0.99
    np.testing.assert_allclose(chain.mean(axis=0), posterior_mean, atol=0.08)
    np.testing.assert_allclose(np.cov(chain.T), posterior_covariance, rtol=0.15, atol=0.05)
