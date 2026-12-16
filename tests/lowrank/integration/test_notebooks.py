r"""Integration tests that the lowrank tutorial notebook still runs and reproduces its results.

Running a notebook to completion already verifies that it executes without error against the
current `ls_bayesian` API. The checks below compare the notebook's low-rank results with the exact
dense posterior it computes itself, so no recorded reference values are needed.
"""

import numpy as np
import pytest

from tests import notebook_helpers

pytestmark = pytest.mark.integration

NOTEBOOK_TIMEOUT_SECONDS = 300
NOTEBOOK_PATH = notebook_helpers.REPO_ROOT / "examples" / "lowrank" / "lowrank_gaussian.ipynb"

# Expressions evaluated in the notebook's final namespace, after all of its own cells have run.
RESULT_EXPRESSIONS = {
    "lanczos_eigenvalue_error": (
        "float(np.max(np.abs(lanczos_pairs.eigenvalues "
        "/ dense_eigenvalues[:NUM_EIGENVALUES] - 1.0)))"
    ),
    "double_pass_eigenvalue_error": (
        "float(np.max(np.abs(double_pass_pairs.eigenvalues "
        "/ dense_eigenvalues[:NUM_EIGENVALUES] - 1.0)))"
    ),
    "map_error": "float(map_error)",
    "variance_error": "float(variance_error)",
    "log_determinant_error": (
        "float(abs(log_determinant_ratio - (log_det_posterior - log_det_prior)))"
    ),
    "sample_variance_error": "float(sample_variance_error)",
    "full_rank_variance_error": "float(variance_errors[-1])",
    "largest_eigenvalue": "float(dense_eigenvalues[0])",
    "sum_of_inverse_shifted_eigenvalues": (
        "float(np.sum(1.0 / (1.0 + dense_eigenvalues[:NUM_EIGENVALUES])))"
    ),
}


# ==================================================================================================
def test_lowrank_notebook_matches_dense_posterior() -> None:
    values = notebook_helpers.execute_notebook_and_extract_values(
        NOTEBOOK_PATH, RESULT_EXPRESSIONS, timeout_seconds=NOTEBOOK_TIMEOUT_SECONDS
    )

    # The rank equals the number of observations, so the approximation is exact up to the
    # accuracy of the eigensolvers. The smallest of the 20 eigenvalues is about 1e-9 times the
    # largest, so it is only accurate to eps * lambda_1 / lambda_20, which is 5.6e-8 (the measured
    # error of both solvers). The MAP point and the variances inherit this accuracy. The bound of
    # 1e-6 is a factor of 18 above it.
    assert values["lanczos_eigenvalue_error"] < 1e-6
    assert values["double_pass_eigenvalue_error"] < 1e-6
    assert values["map_error"] < 1e-6
    assert values["variance_error"] < 1e-6
    assert values["full_rank_variance_error"] < 1e-6
    # The log-determinant ratio is a sum of log(1 + lambda_i), whose derivative 1 / (1 + lambda_i)
    # weights the absolute eigenvalue errors, of the order of eps * lambda_1.
    log_determinant_tolerance = (
        100.0
        * np.finfo(np.float64).eps
        * values["largest_eigenvalue"]
        * values["sum_of_inverse_shifted_eigenvalues"]
    )
    assert values["log_determinant_error"] < log_determinant_tolerance
    # Five Monte Carlo standard errors of a sample variance from 2000 samples, over 200 nodes.
    assert values["sample_variance_error"] < 5 * (2 / 2000) ** 0.5
