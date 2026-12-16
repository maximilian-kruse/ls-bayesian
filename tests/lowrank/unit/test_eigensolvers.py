import numpy as np
import pytest
from beartype.roar import BeartypeCallHintViolation

from ls_bayesian.lowrank.eigensolvers import (
    GeneralizedEigenpairs,
    GeneralizedEigensolver,
    LanczosSettings,
    LanczosSolver,
    RandomizedDoublePassSettings,
    RandomizedDoublePassSolver,
    RandomizedSinglePassSettings,
    RandomizedSinglePassSolver,
)
from tests.lowrank import helpers

pytestmark = pytest.mark.unit


# ==================================================================================================


# ==================================================================================================
def test_eigenpairs_with_inconsistent_shapes_raise() -> None:
    with pytest.raises(ValueError, match="do not match"):
        GeneralizedEigenpairs(np.ones(3), np.ones((5, 2)))


# --------------------------------------------------------------------------------------------------
def test_eigenvalues_must_be_one_dimensional() -> None:
    with pytest.raises(ValueError, match="1D"):
        GeneralizedEigenpairs(np.ones((2, 2)), np.ones((5, 2)))


# --------------------------------------------------------------------------------------------------
@pytest.mark.parametrize(
    ("settings_class", "invalid_arguments"),
    [
        (LanczosSettings, {"tolerance": 0.0}),
        (RandomizedDoublePassSettings, {"oversampling": -1}),
        (RandomizedSinglePassSettings, {"oversampling": -1}),
    ],
)
def test_settings_reject_out_of_range_values(settings_class: type, invalid_arguments: dict) -> None:
    with pytest.raises(BeartypeCallHintViolation):
        settings_class(**invalid_arguments)


# --------------------------------------------------------------------------------------------------
def test_lanczos_tolerance_may_be_an_integer() -> None:
    assert LanczosSettings(tolerance=1).tolerance == 1


# --------------------------------------------------------------------------------------------------
def test_non_positive_eigenvalues_are_discarded() -> None:
    eigenpairs = GeneralizedEigenpairs(
        np.array([3.0, 1.0, 0.0, -1e-14]), np.eye(helpers.PARAMETER_SIZE)[:, :4]
    )

    result = eigenpairs.retain_eigenvalues_above()

    np.testing.assert_array_equal(result.eigenvalues, [3.0, 1.0])
    np.testing.assert_array_equal(result.eigenvectors, eigenpairs.eigenvectors[:, :2])


# --------------------------------------------------------------------------------------------------
def test_minimum_eigenvalue_sets_the_discard_threshold() -> None:
    eigenpairs = GeneralizedEigenpairs(
        np.array([3.0, 1.0, 1e-9]), np.eye(helpers.PARAMETER_SIZE)[:, :3]
    )

    result = eigenpairs.retain_eigenvalues_above(1e-6)

    np.testing.assert_array_equal(result.eigenvalues, [3.0, 1.0])


# --------------------------------------------------------------------------------------------------
def test_too_many_eigenvalues_raise(
    dense_setup: helpers.DenseLowRankSetup, eigensolver: GeneralizedEigensolver
) -> None:
    with pytest.raises(ValueError, match="exceeds the parameter size"):
        helpers.solve_dense(dense_setup, eigensolver, helpers.PARAMETER_SIZE + 1)


# --------------------------------------------------------------------------------------------------
def test_lanczos_requires_fewer_eigenvalues_than_parameter_size(
    dense_setup: helpers.DenseLowRankSetup,
) -> None:
    with pytest.raises(ValueError, match="fewer eigenvalues"):
        helpers.solve_dense(dense_setup, LanczosSolver(), helpers.PARAMETER_SIZE)


# --------------------------------------------------------------------------------------------------
@pytest.mark.parametrize(
    "solver",
    [
        RandomizedDoublePassSolver(
            RandomizedDoublePassSettings(oversampling=helpers.PARAMETER_SIZE)
        ),
        RandomizedSinglePassSolver(
            RandomizedSinglePassSettings(oversampling=helpers.PARAMETER_SIZE)
        ),
    ],
    ids=["double_pass", "single_pass"],
)
def test_sketch_larger_than_parameter_size_raises(
    dense_setup: helpers.DenseLowRankSetup, solver: GeneralizedEigensolver
) -> None:
    with pytest.raises(ValueError, match="Sketch size"):
        helpers.solve_dense(dense_setup, solver, 2)
