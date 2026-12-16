import pytest

from ls_bayesian.lowrank.eigensolvers import (
    GeneralizedEigensolver,
    LanczosSolver,
    RandomizedDoublePassSettings,
    RandomizedDoublePassSolver,
    RandomizedSinglePassSettings,
    RandomizedSinglePassSolver,
)
from ls_bayesian.lowrank.orthonormalization import ModifiedGramSchmidtOrthonormalizer
from tests.lowrank import helpers

# Oversampling of 4 keeps the sketch of up to `HESSIAN_RANK - 2` eigenpairs within the rank of the
# Hessian; "wide" sketches exceed it, so that the orthonormalization has to drop dependent columns.
_NARROW_OVERSAMPLING = 4
_WIDE_OVERSAMPLING = 10


# ==================================================================================================
@pytest.fixture
def dense_setup() -> helpers.DenseLowRankSetup:
    return helpers.create_dense_low_rank_setup(seed=0)


# --------------------------------------------------------------------------------------------------
def _double_pass(oversampling: int, *, modified_gram_schmidt: bool = False):
    return RandomizedDoublePassSolver(
        RandomizedDoublePassSettings(oversampling=oversampling),
        ModifiedGramSchmidtOrthonormalizer() if modified_gram_schmidt else None,
    )


# --------------------------------------------------------------------------------------------------
def _single_pass(oversampling: int, *, modified_gram_schmidt: bool = False):
    return RandomizedSinglePassSolver(
        RandomizedSinglePassSettings(oversampling=oversampling),
        ModifiedGramSchmidtOrthonormalizer() if modified_gram_schmidt else None,
    )


# --------------------------------------------------------------------------------------------------
_EIGENSOLVERS = {
    "lanczos": LanczosSolver,
    "double_pass": lambda: _double_pass(_NARROW_OVERSAMPLING),
    "double_pass_wide_sketch": lambda: _double_pass(_WIDE_OVERSAMPLING),
    "double_pass_mgs": lambda: _double_pass(_NARROW_OVERSAMPLING, modified_gram_schmidt=True),
    "double_pass_mgs_wide_sketch": lambda: _double_pass(
        _WIDE_OVERSAMPLING, modified_gram_schmidt=True
    ),
    "single_pass": lambda: _single_pass(_NARROW_OVERSAMPLING),
    "single_pass_wide_sketch": lambda: _single_pass(_WIDE_OVERSAMPLING),
    "single_pass_mgs": lambda: _single_pass(_NARROW_OVERSAMPLING, modified_gram_schmidt=True),
}


@pytest.fixture(params=list(_EIGENSOLVERS))
def eigensolver(request: pytest.FixtureRequest) -> GeneralizedEigensolver:
    """Every eigensolver, with both orthonormalizations and narrow and wide sketches."""
    return _EIGENSOLVERS[request.param]()
