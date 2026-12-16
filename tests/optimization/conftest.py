from collections.abc import Callable

import numpy as np
import pytest

from ls_bayesian.optimization.components.globalization.generic import (
    GlobalizationStrategy,
    StepSizeGlobalizationStrategy,
)
from ls_bayesian.optimization.components.globalization.trust_region import TrustRegionGlobalization
from tests.optimization import helpers

QUADRATIC_DIM = 5

_STEP_SIZE_GLOBALIZATIONS: dict[str, Callable[[], StepSizeGlobalizationStrategy]] = {
    "armijo": helpers.armijo_globalization,
    "strong_wolfe": helpers.strong_wolfe_globalization,
}
_NEWTON_GLOBALIZATIONS: dict[str, Callable[[], GlobalizationStrategy]] = {
    **_STEP_SIZE_GLOBALIZATIONS,
    "trust_region": TrustRegionGlobalization,
}


# ==================================================================================================
@pytest.fixture
def quadratic_model() -> helpers.QuadraticModel:
    matrix = helpers.random_spd_matrix(np.random.default_rng(0), QUADRATIC_DIM)
    minimizer = np.random.default_rng(1).random(QUADRATIC_DIM)
    return helpers.QuadraticModel(matrix, minimizer)


# --------------------------------------------------------------------------------------------------
@pytest.fixture(params=list(_STEP_SIZE_GLOBALIZATIONS))
def step_size_globalization(request: pytest.FixtureRequest) -> StepSizeGlobalizationStrategy:
    """Every globalization an optimizer with a fixed search direction (L-BFGS) accepts."""
    return _STEP_SIZE_GLOBALIZATIONS[request.param]()


# --------------------------------------------------------------------------------------------------
@pytest.fixture(params=list(_NEWTON_GLOBALIZATIONS))
def newton_globalization(request: pytest.FixtureRequest) -> GlobalizationStrategy:
    """Every globalization Newton-CG accepts: the line searches and the trust region."""
    return _NEWTON_GLOBALIZATIONS[request.param]()
