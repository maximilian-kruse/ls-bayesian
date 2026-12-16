import numpy as np
import pytest

from ls_bayesian.lowrank.eigensolvers import (
    GeneralizedEigenpairs,
    GeneralizedEigensolver,
    LanczosSolver,
    RandomizedDoublePassSettings,
    RandomizedDoublePassSolver,
    RandomizedSinglePassSettings,
    RandomizedSinglePassSolver,
)
from tests.lowrank import helpers

pytestmark = pytest.mark.unit


# ==================================================================================================
def _solve(setup: helpers.DenseLowRankSetup, solver: GeneralizedEigensolver, num_eigenvalues: int):
    return solver.solve(
        setup.apply_hessian,
        setup.reference.apply_precision_operator,
        setup.reference.apply_covariance_operator,
        helpers.PARAMETER_SIZE,
        num_eigenvalues,
    )


# ==================================================================================================
def test_eigenpairs_with_inconsistent_shapes_raise() -> None:
    with pytest.raises(ValueError, match="do not match"):
        GeneralizedEigenpairs(np.ones(3), np.ones((5, 2)))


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
@pytest.mark.parametrize(
    "solver", [LanczosSolver(), RandomizedDoublePassSolver(), RandomizedSinglePassSolver()]
)
def test_too_many_eigenvalues_raise(
    dense_setup: helpers.DenseLowRankSetup, solver: GeneralizedEigensolver
) -> None:
    with pytest.raises(ValueError, match="exceeds the parameter size"):
        _solve(dense_setup, solver, helpers.PARAMETER_SIZE + 1)


# --------------------------------------------------------------------------------------------------
def test_lanczos_requires_fewer_eigenvalues_than_parameter_size(
    dense_setup: helpers.DenseLowRankSetup,
) -> None:
    with pytest.raises(ValueError, match="fewer eigenvalues"):
        _solve(dense_setup, LanczosSolver(), helpers.PARAMETER_SIZE)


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
        _solve(dense_setup, solver, 2)
