from collections.abc import Callable

import numpy as np
import pytest
from beartype.roar import BeartypeCallHintViolation

from ls_bayesian.mcmc.algorithm import MCMCAlgorithm
from ls_bayesian.mcmc.algorithms.hmc import HMCAlgorithm
from ls_bayesian.mcmc.algorithms.mala import MALAAlgorithm
from ls_bayesian.mcmc.measures import MCMCModel
from tests.mcmc import helpers

pytestmark = pytest.mark.unit

_GRADIENT_BASED_ALGORITHMS = {
    "mala": lambda model, step_width: MALAAlgorithm(model, step_width),
    "hmc": lambda model, step_width: HMCAlgorithm(model, step_width, num_steps=2),
}


# ==================================================================================================
@pytest.mark.parametrize(
    "build", _GRADIENT_BASED_ALGORITHMS.values(), ids=_GRADIENT_BASED_ALGORITHMS
)
@pytest.mark.parametrize("step_width", [0.0, -1.0], ids=["zero", "negative"])
def test_step_width_must_be_positive(
    build: Callable[[MCMCModel, float], MCMCAlgorithm], step_width: float
) -> None:
    model = helpers.create_quadratic_gaussian_setup(seed=0).to_model()

    with pytest.raises(BeartypeCallHintViolation):
        build(model, step_width)


# --------------------------------------------------------------------------------------------------
@pytest.mark.parametrize(
    "build", _GRADIENT_BASED_ALGORITHMS.values(), ids=_GRADIENT_BASED_ALGORITHMS
)
def test_rejects_non_differentiable_target(
    build: Callable[[MCMCModel, float], MCMCAlgorithm],
) -> None:
    reference = helpers.DenseGaussianMeasure(np.zeros(helpers.STATE_DIM), np.eye(helpers.STATE_DIM))
    model = MCMCModel(target=helpers.PotentialOnlyTargetMeasure(), reference=reference)

    with pytest.raises(ValueError, match="DifferentiableTargetMeasure"):
        build(model, 0.2)
