import numpy as np
import pytest

from ls_bayesian.mcmc.algorithms.mmala import LocalGaussian, MMALAAlgorithm, StatePreconditioner
from ls_bayesian.mcmc.algorithms.pmala import PMALAAlgorithm
from ls_bayesian.mcmc.model import MCMCModel
from tests.mcmc import helpers

pytestmark = pytest.mark.unit


# ==================================================================================================
class _Varying(StatePreconditioner):
    """$K(u)^{-1} = C^{-1} + \\sum_k (1 + \\tanh(a_k^Tu))\\,b_kb_k^T$, smooth in the state."""

    def __init__(self, reference_covariance: np.ndarray, seed: int, strength: float) -> None:
        rng = np.random.default_rng(seed)
        dim = reference_covariance.shape[0]
        self._reference_covariance = reference_covariance
        self._reference_precision = np.linalg.inv(reference_covariance)
        self._a = strength * rng.standard_normal((2, dim))
        self._b = rng.standard_normal((2, dim))

    def at(self, state: np.ndarray) -> LocalGaussian:
        precision = self._reference_precision.copy()
        for a, b in zip(self._a, self._b, strict=True):
            precision += (1.0 + np.tanh(a @ state)) * np.outer(b, b)
        return helpers.DenseLocalGaussian(precision, self._reference_covariance)


class _Constant(StatePreconditioner):
    def __init__(self, local: LocalGaussian) -> None:
        self._local = local

    def at(self, state: np.ndarray) -> LocalGaussian:
        return self._local


# ==================================================================================================
def test_acceptance_matches_exact_density_ratio_with_state_dependent_preconditioner() -> None:
    """The log acceptance ratio of the proposal with $K(u)$ equals the log of the exact density
    ratio $\\pi(v)q(u|v)/(\\pi(u)q(v|u))$, with the transition density computed independently."""
    dim = helpers.STATE_DIM
    rng = np.random.default_rng(60)
    covariance = helpers.random_spd_matrix(rng, dim)
    precision = np.linalg.inv(covariance)
    reference = helpers.DenseGaussianMeasure(np.zeros(dim), covariance, seed=61)
    hessian = helpers.random_spd_matrix(rng, dim)
    minimizer = rng.standard_normal(dim)
    target = helpers.QuadraticTargetMeasure(hessian, minimizer)
    step_width = 0.29
    preconditioner = _Varying(covariance, seed=62, strength=0.7)
    model = MCMCModel(target=target, reference=reference)

    u, v = rng.standard_normal(dim), rng.standard_normal(dim)

    def log_pi(state: np.ndarray) -> float:
        difference = state - minimizer
        return -(0.5 * difference @ hessian @ difference) - 0.5 * state @ precision @ state

    scale = np.sqrt(8 * step_width) / (2 + step_width)
    drift_coefficient = 2 * step_width / (2 + step_width)

    def log_q(to_state: np.ndarray, from_state: np.ndarray) -> float:
        local = preconditioner.at(from_state)
        covariance_k = np.linalg.inv(local._precision)
        score = hessian @ (from_state - minimizer) + precision @ from_state
        difference = to_state - (from_state - drift_coefficient * covariance_k @ score)
        transition_precision = local._precision / scale**2
        return float(
            0.5 * np.linalg.slogdet(transition_precision)[1]
            - 0.5 * difference @ transition_precision @ difference
        )

    expected = (log_pi(v) + log_q(u, v)) - (log_pi(u) + log_q(v, u))
    forward = MMALAAlgorithm(model, step_width, preconditioner)
    reverse = MMALAAlgorithm(model, step_width, preconditioner)
    np.testing.assert_allclose(
        np.log(forward._evaluate_acceptance_probability(u, v))
        - np.log(reverse._evaluate_acceptance_probability(v, u)),
        expected,
        rtol=1e-8,
    )


# ==================================================================================================
def test_collapses_to_pmala_for_a_constant_preconditioner() -> None:
    dim = helpers.STATE_DIM
    setup = helpers.create_quadratic_gaussian_setup(seed=70)
    covariance = helpers.random_spd_matrix(np.random.default_rng(71), dim)
    fixed = helpers.DenseGaussianMeasure(
        np.zeros(dim),
        covariance,
        seed=72,
        reference_covariance=setup.reference.covariance_matrix,
    )
    local = helpers.DenseLocalGaussian(np.linalg.inv(covariance), setup.reference.covariance_matrix)
    step_width = 0.31
    pmala = PMALAAlgorithm(setup.to_model(fixed), step_width)
    mmala = MMALAAlgorithm(setup.to_model(), step_width, _Constant(local))
    state = np.random.default_rng(73).standard_normal(dim)
    other = np.random.default_rng(74).standard_normal(dim)
    np.testing.assert_allclose(
        mmala._evaluate_acceptance_probability(state, other),
        pmala._evaluate_acceptance_probability(state, other),
        rtol=1e-9,
    )


# ==================================================================================================
def test_invariant_distribution_with_state_dependent_preconditioner() -> None:
    """A long chain with a strongly state-dependent $K(u)$ reproduces the exact Gaussian moments."""
    dim = 3
    rng = np.random.default_rng(80)
    covariance = helpers.random_spd_matrix(rng, dim) / dim
    precision = np.linalg.inv(covariance)
    reference = helpers.DenseGaussianMeasure(np.zeros(dim), covariance, seed=81)
    hessian = helpers.random_spd_matrix(rng, dim) / dim
    minimizer = rng.standard_normal(dim)
    model = MCMCModel(
        target=helpers.QuadraticTargetMeasure(hessian, minimizer), reference=reference
    )
    algorithm = MMALAAlgorithm(model, 0.6, _Varying(covariance, seed=82, strength=1.0))
    posterior_precision = hessian + precision
    posterior_covariance = np.linalg.inv(posterior_precision)
    posterior_mean = posterior_covariance @ hessian @ minimizer

    chain_rng = np.random.default_rng(83)
    state = posterior_mean.copy()
    samples, accepted = [], 0
    for _ in range(60000):
        state, was_accepted = algorithm.compute_step(state, chain_rng)
        samples.append(state)
        accepted += was_accepted
    chain = np.asarray(samples[2000:])
    assert 0.3 < accepted / 60000 < 0.99
    np.testing.assert_allclose(chain.mean(axis=0), posterior_mean, atol=0.08)
    np.testing.assert_allclose(np.cov(chain.T), posterior_covariance, rtol=0.15, atol=0.05)
