import numpy as np
import pytest

from ls_bayesian.optimization.components.globalization.generic import StepOutcome, StepProposal
from ls_bayesian.optimization.components.globalization.trust_region import (
    TrustRegionGlobalization,
    TrustRegionSettings,
)
from tests.optimization import helpers

pytestmark = pytest.mark.unit

# Loss 0.5 |m|^2 (minimizer 0) at m = (1, 0): the step p = (-1, 0) reduces the loss by 0.5, and
# p = (1, 0) increases it by 1.5. The ratio of actual to predicted reduction is therefore
# controlled through the predicted reduction handed to the strategy.
ACTUAL_REDUCTION_OF_NEWTON_STEP = 0.5
NEWTON_STEP = np.array([-1.0, 0.0])
ASCENT_STEP = np.array([1.0, 0.0])


def _proposal(
    direction: np.ndarray, ratio: float, *, reached_boundary: bool = False
) -> StepProposal:
    model = helpers.QuadraticModel(np.eye(2), np.zeros(2))
    point = np.array([1.0, 0.0])
    return StepProposal(
        model=model,
        current_point=point,
        current_loss=model.evaluate_cost(point),
        current_gradient=model.evaluate_gradient(point),
        search_direction=direction,
        predicted_reduction=ACTUAL_REDUCTION_OF_NEWTON_STEP / ratio,
        reached_boundary=reached_boundary,
    )


def _rejected_proposal() -> StepProposal:
    return _proposal(NEWTON_STEP, ratio=0.01)


# ==================================================================================================
def test_settings_reject_inconsistent_thresholds() -> None:
    with pytest.raises(ValueError, match="expand_threshold"):
        TrustRegionSettings(shrink_threshold=0.8, expand_threshold=0.75)
    with pytest.raises(ValueError, match="shrink_threshold"):
        TrustRegionSettings(acceptance_threshold=0.2, shrink_threshold=0.1)


# ==================================================================================================
def test_accepted_step_returns_the_new_point_loss_and_gradient() -> None:
    proposal = _proposal(NEWTON_STEP, ratio=1.0)

    result = TrustRegionGlobalization().take_step(proposal)

    assert result.outcome is StepOutcome.ACCEPTED
    np.testing.assert_allclose(result.next_point, [0.0, 0.0])
    assert result.next_loss == 0.0
    np.testing.assert_allclose(result.next_gradient, [0.0, 0.0])


# --------------------------------------------------------------------------------------------------
def test_step_with_poor_agreement_is_rejected() -> None:
    result = TrustRegionGlobalization().take_step(_rejected_proposal())

    assert result.outcome is StepOutcome.REJECTED
    assert result.next_point is None


# --------------------------------------------------------------------------------------------------
def test_step_with_non_positive_predicted_reduction_is_rejected() -> None:
    proposal = _proposal(NEWTON_STEP, ratio=1.0)
    proposal = StepProposal(**{**proposal.__dict__, "predicted_reduction": 0.0})

    result = TrustRegionGlobalization().take_step(proposal)

    assert result.outcome is StepOutcome.REJECTED


# ==================================================================================================
@pytest.mark.parametrize(
    ("direction", "ratio", "reached_boundary", "expected_radius"),
    [
        (NEWTON_STEP, 0.1, True, 0.5),  # poor agreement: shrink
        (NEWTON_STEP, 0.1, False, 0.5),
        (NEWTON_STEP, 0.5, True, 1.0),  # acceptable: keep
        (NEWTON_STEP, 0.9, False, 1.0),  # good, but the step was interior: keep
        (NEWTON_STEP, 0.9, True, 2.0),  # good and at the boundary: expand
        (ASCENT_STEP, 1.0, True, 0.5),  # the loss increased: shrink
    ],
)
def test_radius_update_after_a_step(
    direction: np.ndarray, ratio: float, reached_boundary: bool, expected_radius: float
) -> None:
    strategy = TrustRegionGlobalization(TrustRegionSettings(initial_radius=1.0))

    strategy.take_step(_proposal(direction, ratio, reached_boundary=reached_boundary))

    assert strategy.trust_region_radius == expected_radius


# --------------------------------------------------------------------------------------------------
def test_radius_is_initialized_from_the_first_step_norm_if_not_given() -> None:
    strategy = TrustRegionGlobalization()
    assert strategy.trust_region_radius is None

    strategy.take_step(_proposal(NEWTON_STEP, ratio=1.0))

    assert strategy.trust_region_radius == 1.0  # norm of the step, unchanged by the update


# ==================================================================================================
def test_run_fails_after_exactly_the_maximum_number_of_consecutive_rejections() -> None:
    strategy = TrustRegionGlobalization(TrustRegionSettings(maximum_num_consecutive_rejections=3))

    outcomes = [strategy.take_step(_rejected_proposal()).outcome for _ in range(3)]

    assert outcomes == [StepOutcome.REJECTED, StepOutcome.REJECTED, StepOutcome.FAILED]


# --------------------------------------------------------------------------------------------------
def test_an_accepted_step_resets_the_rejection_count() -> None:
    strategy = TrustRegionGlobalization(TrustRegionSettings(maximum_num_consecutive_rejections=3))
    for _ in range(2):
        strategy.take_step(_rejected_proposal())
    strategy.take_step(_proposal(NEWTON_STEP, ratio=1.0))

    outcomes = [strategy.take_step(_rejected_proposal()).outcome for _ in range(2)]

    assert outcomes == [StepOutcome.REJECTED, StepOutcome.REJECTED]


# --------------------------------------------------------------------------------------------------
def test_reset_restores_the_initial_radius_and_the_rejection_count() -> None:
    strategy = TrustRegionGlobalization(
        TrustRegionSettings(initial_radius=1.0, maximum_num_consecutive_rejections=2)
    )
    strategy.take_step(_rejected_proposal())
    assert strategy.trust_region_radius == 0.5

    strategy.reset()

    assert strategy.trust_region_radius == 1.0
    assert strategy.take_step(_rejected_proposal()).outcome is StepOutcome.REJECTED


# --------------------------------------------------------------------------------------------------
def test_reset_forgets_a_radius_that_was_derived_from_the_first_step() -> None:
    strategy = TrustRegionGlobalization()
    strategy.take_step(_proposal(NEWTON_STEP, ratio=1.0))

    strategy.reset()

    assert strategy.trust_region_radius is None
