import pytest

from ls_bayesian.optimization.algorithms.newton_cg import NewtonCGSettings
from tests.optimization import helpers

pytestmark = pytest.mark.unit


# ==================================================================================================
def test_settings_reject_inverted_forcing_bounds() -> None:
    with pytest.raises(ValueError, match="minimum_forcing_term"):
        NewtonCGSettings(minimum_forcing_term=0.6, maximum_forcing_term=0.5)


# --------------------------------------------------------------------------------------------------
def test_forcing_term_is_relative_to_the_initial_gradient_and_clipped() -> None:
    optimizer = helpers.newton_cg_optimizer(
        helpers.armijo_globalization(),
        NewtonCGSettings(maximum_forcing_term=0.5, minimum_forcing_term=1e-3),
    )
    # same ratio of gradient norms, very different scales: the forcing term must not change
    assert optimizer._forcing_term(1e6, 1e6) == 0.5
    assert optimizer._forcing_term(1e-6, 1e-6) == 0.5
    assert optimizer._forcing_term(4.0, 100.0) == pytest.approx(0.2)
    assert optimizer._forcing_term(4e-6, 1e-4) == pytest.approx(0.2)
    assert optimizer._forcing_term(1e-12, 1.0) == 1e-3
