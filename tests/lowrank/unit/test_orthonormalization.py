import numpy as np
import pytest
from beartype.roar import BeartypeCallHintViolation

from ls_bayesian.lowrank.orthonormalization import (
    GramMatrixOrthonormalizer,
    GramMatrixOrthonormalizerSettings,
    ModifiedGramSchmidtOrthonormalizer,
    ModifiedGramSchmidtOrthonormalizerSettings,
    PrecisionOrthonormalizer,
)
from tests.lowrank import helpers

pytestmark = pytest.mark.unit

ORTHONORMALIZERS = [GramMatrixOrthonormalizer(), ModifiedGramSchmidtOrthonormalizer()]
# Orthonormality of a basis built from n-term inner products is accurate to about n * eps. The
# span is recovered with the precision Q, so its error is larger by kappa(Q) (about 41 here).
ORTHONORMALITY_TOLERANCE = helpers.PARAMETER_SIZE * helpers.UNIT_ROUNDOFF
SPAN_TOLERANCE = 41 * ORTHONORMALITY_TOLERANCE


# ==================================================================================================
@pytest.mark.parametrize("orthonormalizer", ORTHONORMALIZERS, ids=lambda item: type(item).__name__)
def test_basis_is_orthonormal_in_the_precision_inner_product_and_spans_the_vectors(
    dense_setup: helpers.DenseLowRankSetup, orthonormalizer: PrecisionOrthonormalizer
) -> None:
    precision = dense_setup.reference.precision_matrix
    vectors = np.random.default_rng(0).standard_normal((helpers.PARAMETER_SIZE, 4))

    basis = orthonormalizer.orthonormalize(vectors, dense_setup.reference.apply_precision_operator)

    np.testing.assert_allclose(
        basis.T @ precision @ basis, np.eye(4), atol=ORTHONORMALITY_TOLERANCE
    )
    projection = basis @ (basis.T @ precision @ vectors)
    np.testing.assert_allclose(projection, vectors, atol=SPAN_TOLERANCE)


# --------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("orthonormalizer", ORTHONORMALIZERS, ids=lambda item: type(item).__name__)
def test_numerically_dependent_columns_are_dropped(
    dense_setup: helpers.DenseLowRankSetup, orthonormalizer: PrecisionOrthonormalizer
) -> None:
    precision = dense_setup.reference.precision_matrix
    independent = np.random.default_rng(1).standard_normal((helpers.PARAMETER_SIZE, 3))
    vectors = np.column_stack(
        [independent, independent @ [1.0, -2.0, 0.5], independent[:, 0] * 3.0]
    )

    basis = orthonormalizer.orthonormalize(vectors, dense_setup.reference.apply_precision_operator)

    assert basis.shape == (helpers.PARAMETER_SIZE, 3)
    np.testing.assert_allclose(
        basis.T @ precision @ basis, np.eye(3), atol=ORTHONORMALITY_TOLERANCE
    )


# --------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("orthonormalizer", ORTHONORMALIZERS, ids=lambda item: type(item).__name__)
def test_zero_vectors_give_an_empty_basis(
    dense_setup: helpers.DenseLowRankSetup, orthonormalizer: PrecisionOrthonormalizer
) -> None:
    vectors = np.zeros((helpers.PARAMETER_SIZE, 2))

    basis = orthonormalizer.orthonormalize(vectors, dense_setup.reference.apply_precision_operator)

    assert basis.shape == (helpers.PARAMETER_SIZE, 0)


# --------------------------------------------------------------------------------------------------
@pytest.mark.parametrize(
    ("settings_class", "invalid_arguments"),
    [
        (GramMatrixOrthonormalizerSettings, {"relative_eigenvalue_tolerance": 0.0}),
        (GramMatrixOrthonormalizerSettings, {"relative_eigenvalue_tolerance": 1.0}),
        (GramMatrixOrthonormalizerSettings, {"num_passes": 0}),
        (ModifiedGramSchmidtOrthonormalizerSettings, {"relative_residual_tolerance": 0.0}),
        (ModifiedGramSchmidtOrthonormalizerSettings, {"relative_residual_tolerance": 1.0}),
        (ModifiedGramSchmidtOrthonormalizerSettings, {"num_passes": 0}),
    ],
)
def test_settings_reject_out_of_range_values(settings_class: type, invalid_arguments: dict) -> None:
    with pytest.raises(BeartypeCallHintViolation):
        settings_class(**invalid_arguments)


# --------------------------------------------------------------------------------------------------
def test_residual_tolerance_decides_which_columns_count_as_dependent(
    dense_setup: helpers.DenseLowRankSetup,
) -> None:
    rng = np.random.default_rng(2)
    first = rng.standard_normal(helpers.PARAMETER_SIZE)
    nearly_dependent = first + 1e-4 * rng.standard_normal(helpers.PARAMETER_SIZE)
    vectors = np.column_stack([first, nearly_dependent])
    precision_action = dense_setup.reference.apply_precision_operator
    strict = ModifiedGramSchmidtOrthonormalizer(
        ModifiedGramSchmidtOrthonormalizerSettings(relative_residual_tolerance=1e-2)
    )
    default = ModifiedGramSchmidtOrthonormalizer()

    assert strict.orthonormalize(vectors, precision_action).shape[1] == 1
    assert default.orthonormalize(vectors, precision_action).shape[1] == 2
