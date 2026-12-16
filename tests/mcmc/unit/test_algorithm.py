from typing import override

import numpy as np
import pytest

from tests.mcmc import helpers

pytestmark = pytest.mark.unit


# ==================================================================================================
def test_compute_step_returns_the_proposal_on_accept() -> None:
    algorithm_under_test = helpers.FakeMCMCAlgorithm(acceptance_probability=1.0)
    current_state = np.zeros(2)

    new_state, accepted = algorithm_under_test.compute_step(current_state, np.random.default_rng(0))

    assert accepted
    np.testing.assert_array_equal(new_state, current_state + 1.0)


# --------------------------------------------------------------------------------------------------
def test_compute_step_returns_the_current_state_object_on_reject() -> None:
    algorithm_under_test = helpers.FakeMCMCAlgorithm(acceptance_probability=0.0)
    current_state = np.zeros(2)

    new_state, accepted = algorithm_under_test.compute_step(current_state, np.random.default_rng(0))

    assert not accepted
    assert new_state is current_state


# ==================================================================================================
def test_accepted_proposal_cache_becomes_the_current_cache() -> None:
    algorithm_under_test = helpers.FakeMCMCAlgorithm(acceptance_probability=1.0)
    algorithm_under_test._current_cache = -1.0

    algorithm_under_test.compute_step(np.zeros(2), np.random.default_rng(0))

    assert algorithm_under_test._current_cache == 2.0
    assert algorithm_under_test._pending_cache is None


# --------------------------------------------------------------------------------------------------
def test_rejected_proposal_cache_is_discarded_and_the_current_cache_kept() -> None:
    algorithm_under_test = helpers.FakeMCMCAlgorithm(acceptance_probability=0.0)
    algorithm_under_test._current_cache = -1.0

    algorithm_under_test.compute_step(np.zeros(2), np.random.default_rng(0))

    assert algorithm_under_test._current_cache == -1.0
    assert algorithm_under_test._pending_cache is None


# ==================================================================================================
def test_compute_step_calls_hooks_in_documented_order() -> None:
    call_order: list[str] = []

    class RecordingAlgorithm(helpers.FakeMCMCAlgorithm):
        @override
        def _create_proposal(self, state: np.ndarray, rng: np.random.Generator) -> np.ndarray:
            call_order.append("_create_proposal")
            return super()._create_proposal(state, rng)

        @override
        def _evaluate_acceptance_probability(
            self, current_state: np.ndarray, proposal: np.ndarray
        ) -> float:
            call_order.append("_evaluate_acceptance_probability")
            return super()._evaluate_acceptance_probability(current_state, proposal)

        @override
        def _update_cache(self, accepted: bool) -> None:
            call_order.append("_update_cache")
            super()._update_cache(accepted)

    RecordingAlgorithm(acceptance_probability=1.0).compute_step(
        np.zeros(2), np.random.default_rng(0)
    )

    assert call_order == [
        "_create_proposal",
        "_evaluate_acceptance_probability",
        "_update_cache",
    ]
