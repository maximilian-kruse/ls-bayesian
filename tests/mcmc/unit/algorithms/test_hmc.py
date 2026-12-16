from typing import override

import numpy as np
import pytest
from beartype.roar import BeartypeCallHintViolation

from ls_bayesian.mcmc.algorithms.hmc import HMCAlgorithm
from ls_bayesian.mcmc.measures import DifferentiableTargetMeasure, GaussianMeasure, MCMCModel
from tests.mcmc import helpers

pytestmark = pytest.mark.unit

# Double-precision round-off accumulated over dense O(STATE_DIM) linear algebra on both sides.
_DENSE_LINALG_RTOL = 1e-9


# ==================================================================================================
def _reference_preconditioner(setup: helpers.QuadraticGaussianSetup) -> GaussianMeasure:
    """The fixed preconditioner $\\overline K = C$."""
    covariance = setup.reference.covariance_matrix
    return helpers.dense_preconditioner(covariance)


# ==================================================================================================
class _LogCoshTarget(DifferentiableTargetMeasure):
    r"""Non-quadratic potential $\Phi(u) = \sum_i \log\cosh(w_i^T u - b_i)$."""

    def __init__(self, weights: np.ndarray, offsets: np.ndarray) -> None:
        self._weights = weights
        self._offsets = offsets

    @override
    def evaluate_potential(self, state: np.ndarray) -> float:
        return float(np.sum(np.log(np.cosh(self._weights @ state - self._offsets))))

    @override
    def evaluate_gradient(self, state: np.ndarray) -> np.ndarray:
        return self._weights.T @ np.tanh(self._weights @ state - self._offsets)


# --------------------------------------------------------------------------------------------------
def _nonlinear_model(seed: int) -> tuple[MCMCModel, GaussianMeasure, np.ndarray]:
    """A log-cosh target, a dense reference and a dense preconditioner that differs from it."""
    dim = helpers.STATE_DIM
    rng = np.random.default_rng(seed)
    reference_covariance = helpers.random_spd_matrix(rng, dim)
    reference = helpers.DenseGaussianMeasure(np.zeros(dim), reference_covariance)
    preconditioner = helpers.dense_preconditioner(0.3 * helpers.random_spd_matrix(rng, dim))
    target = _LogCoshTarget(rng.standard_normal((3, dim)), rng.standard_normal(3))
    model = MCMCModel(target=target, reference=reference)
    return model, preconditioner, rng.standard_normal(dim)


# --------------------------------------------------------------------------------------------------
def _pending_energy_change(algorithm: HMCAlgorithm) -> float:
    r"""$\Delta H$ of the trajectory of the last `_create_proposal`."""
    assert algorithm._pending_energy_change is not None
    return algorithm._pending_energy_change


# ==================================================================================================
def test_energy_error_matches_exact_density_ratio_for_one_step() -> None:
    """For one leapfrog step the proposal is Gaussian, $u' \\sim \\mathcal N(\\cos\\varepsilon\\,u +
    \\sin\\varepsilon\\,\\frac{\\varepsilon}{2}g(u), \\sin^2\\varepsilon\\,\\overline K)$, so
    $\\exp(-\\Delta H)$ must equal the Metropolis-Hastings ratio of this proposal. Preconditioner
    and reference differ genuinely."""
    dim = helpers.STATE_DIM
    rng = np.random.default_rng(60)
    covariance = helpers.random_spd_matrix(rng, dim)
    precision = np.linalg.inv(covariance)
    preconditioner_covariance = helpers.random_spd_matrix(rng, dim)
    preconditioner = helpers.dense_preconditioner(preconditioner_covariance)
    reference = helpers.DenseGaussianMeasure(np.zeros(dim), covariance)
    hessian = helpers.random_spd_matrix(rng, dim)
    minimizer = rng.standard_normal(dim)
    target = helpers.QuadraticTargetMeasure(hessian, minimizer)
    model = MCMCModel(target=target, reference=reference)
    angle = 0.37
    algorithm = HMCAlgorithm(model, angle, num_steps=1, preconditioner=preconditioner)

    position = rng.standard_normal(dim)
    new_position = algorithm._create_proposal(position, np.random.default_rng(61))
    energy_change = _pending_energy_change(algorithm)

    def log_pi(state: np.ndarray) -> float:
        difference = state - minimizer
        return -0.5 * difference @ hessian @ difference - 0.5 * state @ precision @ state

    transition_precision = np.linalg.inv(np.sin(angle) ** 2 * preconditioner_covariance)

    def log_q(to_state: np.ndarray, from_state: np.ndarray) -> float:
        score = hessian @ (from_state - minimizer) + precision @ from_state
        drift = from_state - preconditioner_covariance @ score
        mean = np.cos(angle) * from_state + np.sin(angle) * angle / 2 * drift
        difference = to_state - mean
        return -0.5 * difference @ transition_precision @ difference

    expected = (log_pi(new_position) + log_q(position, new_position)) - (
        log_pi(position) + log_q(new_position, position)
    )

    np.testing.assert_allclose(-energy_change, expected, rtol=_DENSE_LINALG_RTOL)


# ==================================================================================================
@pytest.mark.parametrize("num_steps", [2, 5])
def test_energy_error_matches_exact_density_ratio_for_a_multi_step_trajectory(
    num_steps: int,
) -> None:
    """For a quadratic potential the leapfrog is affine, $u_I = A u_0 + B v_0 + c$, so with $v_0
    \\sim \\mathcal N(0, \\overline K)$ the proposal is Gaussian, $\\mathcal N(A u_0 + c, B
    \\overline K B^T)$, and $\\exp(-\\Delta H)$ of any trajectory must equal the exact
    Metropolis-Hastings ratio of this proposal. $A$, $B$ and $c$ are read off the integrator by
    linearity."""
    dim = helpers.STATE_DIM
    rng = np.random.default_rng(100 + num_steps)
    covariance = helpers.random_spd_matrix(rng, dim)
    precision = np.linalg.inv(covariance)
    preconditioner_covariance = helpers.random_spd_matrix(rng, dim)
    hessian = helpers.random_spd_matrix(rng, dim)
    minimizer = rng.standard_normal(dim)
    model = MCMCModel(
        target=helpers.QuadraticTargetMeasure(hessian, minimizer),
        reference=helpers.DenseGaussianMeasure(np.zeros(dim), covariance),
    )
    angle = 0.21
    algorithm = HMCAlgorithm(
        model,
        angle,
        num_steps,
        helpers.dense_preconditioner(preconditioner_covariance),
    )

    def integrate(position: np.ndarray, velocity: np.ndarray) -> tuple[np.ndarray, float]:
        cache = algorithm._evaluate_state(position)
        end_position, energy_change, _ = algorithm._integrate_trajectory(
            position, cache, velocity, angle
        )
        return end_position, energy_change

    zero = np.zeros(dim)
    offset, _ = integrate(zero, zero)
    position_map = np.column_stack([integrate(e, zero)[0] - offset for e in np.eye(dim)])
    velocity_map = np.column_stack([integrate(zero, e)[0] - offset for e in np.eye(dim)])
    transition_precision = np.linalg.inv(velocity_map @ preconditioner_covariance @ velocity_map.T)

    def log_q(to_state: np.ndarray, from_state: np.ndarray) -> float:
        difference = to_state - (position_map @ from_state + offset)
        return -0.5 * difference @ transition_precision @ difference

    def log_pi(state: np.ndarray) -> float:
        difference = state - minimizer
        return -0.5 * difference @ hessian @ difference - 0.5 * state @ precision @ state

    position, velocity = rng.standard_normal(dim), rng.standard_normal(dim)
    new_position, energy_change = integrate(position, velocity)

    expected = (log_pi(new_position) + log_q(position, new_position)) - (
        log_pi(position) + log_q(new_position, position)
    )

    np.testing.assert_allclose(-energy_change, expected, rtol=1e-7)


# ==================================================================================================
def test_energy_is_conserved_when_preconditioner_is_the_target_covariance() -> None:
    """For a centered Gaussian target and $\\overline K$ equal to its covariance, $g \\equiv 0$:
    the leapfrog is the exact rotation and every trajectory is accepted."""
    dim = helpers.STATE_DIM
    rng = np.random.default_rng(80)
    covariance = helpers.random_spd_matrix(rng, dim)
    hessian = helpers.random_spd_matrix(rng, dim)
    posterior_covariance = np.linalg.inv(hessian + np.linalg.inv(covariance))
    reference = helpers.DenseGaussianMeasure(np.zeros(dim), covariance)
    preconditioner = helpers.dense_preconditioner(posterior_covariance)
    target = helpers.QuadraticTargetMeasure(hessian, np.zeros(dim))
    model = MCMCModel(target=target, reference=reference)
    algorithm = HMCAlgorithm(model, 0.9, num_steps=5, preconditioner=preconditioner)
    state = rng.standard_normal(dim)

    proposal = algorithm._create_proposal(state, np.random.default_rng(83))

    assert algorithm._evaluate_acceptance_probability(state, proposal) == pytest.approx(1.0)


# ==================================================================================================
def test_energy_error_is_second_order_in_the_step_angle() -> None:
    """At a fixed total angle, halving the step angle reduces the root mean square energy error by
    about a factor of four."""
    model, preconditioner, position = _nonlinear_model(seed=90)
    total_angle = 0.8

    def rms_error(num_steps: int) -> float:
        errors = []
        for seed in range(30):
            algorithm = HMCAlgorithm(model, total_angle / num_steps, num_steps, preconditioner)
            algorithm._create_proposal(position, np.random.default_rng(seed))
            errors.append(_pending_energy_change(algorithm))
        return float(np.sqrt(np.mean(np.square(errors))))

    ratio = rms_error(8) / rms_error(16)

    assert 3.0 < ratio < 5.0


# ==================================================================================================
def test_gradient_evaluated_once_per_leapfrog_step_and_cached_between_steps() -> None:
    """N manually driven steps of L leapfrog steps evaluate the target N * L + 1 times, however the
    steps are accepted or rejected: the current state is cached."""
    setup = helpers.create_quadratic_gaussian_setup(seed=110)
    counting_target = helpers.CallCountingTargetMeasure(setup.target)
    model = MCMCModel(target=counting_target, reference=setup.reference)
    num_leapfrog = 3
    algorithm = HMCAlgorithm(model, 0.2, num_leapfrog, _reference_preconditioner(setup), jitter=0.3)
    rng = np.random.default_rng(111)
    state = rng.standard_normal(helpers.STATE_DIM)

    num_steps = 4
    for step in range(num_steps):
        proposal = algorithm._create_proposal(state, rng)
        algorithm._evaluate_acceptance_probability(state, proposal)
        accepted = step % 2 == 0
        algorithm._update_cache(accepted)
        state = proposal if accepted else state

    expected = num_steps * num_leapfrog + 1
    assert counting_target.num_evaluate_gradient_calls == expected
    assert counting_target.num_evaluate_potential_calls == expected
    assert algorithm.num_gradient_evaluations == expected


# ==================================================================================================
def test_jitter_changes_the_step_angle_but_not_its_range() -> None:
    """With jitter the proposals of one state differ from the ones without, but are produced from
    the same velocity stream: the jitter consumes exactly one uniform draw."""
    setup = helpers.create_quadratic_gaussian_setup(seed=120)
    model = setup.to_model()
    state = np.random.default_rng(121).standard_normal(helpers.STATE_DIM)

    plain = HMCAlgorithm(model, 0.3, 2, _reference_preconditioner(setup))._create_proposal(
        state, np.random.default_rng(122)
    )
    jittered = HMCAlgorithm(
        model, 0.3, 2, _reference_preconditioner(setup), jitter=0.5
    )._create_proposal(state, np.random.default_rng(122))

    assert not np.allclose(plain, jittered)


# ==================================================================================================
@pytest.mark.parametrize(
    ("num_steps", "jitter"), [(0, 0.0), (2, -0.1), (2, 1.0)], ids=["no-steps", "neg", "full"]
)
def test_steps_and_jitter_are_validated(num_steps: int, jitter: float) -> None:
    setup = helpers.create_quadratic_gaussian_setup(seed=0)

    with pytest.raises(BeartypeCallHintViolation):
        HMCAlgorithm(setup.to_model(), 0.2, num_steps, _reference_preconditioner(setup), jitter)


# --------------------------------------------------------------------------------------------------
def test_step_angle_must_stay_below_pi() -> None:
    setup = helpers.create_quadratic_gaussian_setup(seed=0)

    with pytest.raises(ValueError, match="below pi"):
        HMCAlgorithm(setup.to_model(), 3.0, 2, _reference_preconditioner(setup), jitter=0.1)


# ==================================================================================================
def test_preconditioner_equal_to_the_reference_matches_plain_hmc() -> None:
    """A separate preconditioner object with $\\overline K = C$ takes the general path with $P =
    K^{-1} - C^{-1} \\approx 0$ and must equal the plain $P = 0$ path: same proposals, same
    energy error."""
    setup = helpers.create_quadratic_gaussian_setup(seed=130)
    plain = HMCAlgorithm(setup.to_model(), 0.2, 3)
    general = HMCAlgorithm(setup.to_model(), 0.2, 3, _reference_preconditioner(setup))
    state = np.random.default_rng(131).standard_normal(helpers.STATE_DIM)

    proposal = plain._create_proposal(state, np.random.default_rng(132))
    np.testing.assert_allclose(
        general._create_proposal(state, np.random.default_rng(132)), proposal, rtol=1e-9
    )
    np.testing.assert_allclose(
        general._evaluate_acceptance_probability(state, proposal),
        plain._evaluate_acceptance_probability(state, proposal),
        rtol=1e-9,
    )
