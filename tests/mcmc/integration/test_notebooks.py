r"""Integration tests that the mcmc tutorial notebooks still run and reproduce their results.

Running a notebook to completion already verifies that it executes without error against the
current `ls_bayesian` API; a raised exception (e.g. from a renamed class or method) fails a test
here before the reference-value comparison is even reached.
"""

from pathlib import Path

import numpy as np
import pytest

from tests import notebook_helpers
from tests.mcmc import helpers

pytestmark = pytest.mark.integration

# All notebooks use fixed seeds throughout (RNG, initial state), so their acceptance rates
# and moment-recovery errors are exactly reproducible, not merely bounded -- like the optimization
# tutorials' iteration counts. A loose relative tolerance absorbs BLAS/platform-dependent summation
# order in the dense linear algebra each step performs.
REGRESSION_RELATIVE_TOLERANCE = 1e-6

# Expressions evaluated in the pcn notebook's final namespace, after all of its own cells have run.
PCN_RESULT_EXPRESSIONS = {
    "reference_acceptance_rate": "float(reference_acceptance_rate)",
    "preconditioned_acceptance_rate": "float(preconditioned_acceptance_rate)",
    "reference_mean_error_norm": (
        "float(np.linalg.norm((reference_samples.mean(axis=0) - posterior_mean) "
        "/ posterior_standard_deviation))"
    ),
    "reference_std_ratio_error_norm": (
        "float(np.linalg.norm(reference_samples.std(axis=0, ddof=1) "
        "/ posterior_standard_deviation - 1.0))"
    ),
    "preconditioned_mean_error_norm": (
        "float(np.linalg.norm((preconditioned_samples.mean(axis=0) - posterior_mean) "
        "/ posterior_standard_deviation))"
    ),
    "preconditioned_std_ratio_error_norm": (
        "float(np.linalg.norm(preconditioned_samples.std(axis=0, ddof=1) "
        "/ posterior_standard_deviation - 1.0))"
    ),
}
# Recorded from a passing run. Update these only after confirming, and explaining in the commit
# message, why the tutorial's numerical results are expected to change.
PCN_REFERENCE_VALUES = {
    "reference_acceptance_rate": 0.6105454545454514,
    # Exactly 1: the informed approximation coincides with the target itself, so the correction
    # potential is constant in the state (see the notebook's own derivation).
    "preconditioned_acceptance_rate": 1.0,
    "reference_mean_error_norm": 0.09317589138144385,
    "reference_std_ratio_error_norm": 0.048591932621311895,
    "preconditioned_mean_error_norm": 0.03985121889971218,
    "preconditioned_std_ratio_error_norm": 0.014408511557937083,
}

# Expressions evaluated in the final namespace of the mala and hmc notebooks, which both run a
# reference and a preconditioned version.
PRECONDITIONED_RESULT_EXPRESSIONS = {
    "reference_acceptance_rate": "float(reference_acceptance_rate)",
    "preconditioned_acceptance_rate": "float(preconditioned_acceptance_rate)",
    "reference_mean_error_norm": (
        "float(np.linalg.norm((reference_samples.mean(axis=0) - posterior_mean) "
        "/ posterior_standard_deviation))"
    ),
    "reference_std_ratio_error_norm": (
        "float(np.linalg.norm(reference_samples.std(axis=0, ddof=1) "
        "/ posterior_standard_deviation - 1.0))"
    ),
    "preconditioned_mean_error_norm": (
        "float(np.linalg.norm((preconditioned_samples.mean(axis=0) - posterior_mean) "
        "/ posterior_standard_deviation))"
    ),
    "preconditioned_std_ratio_error_norm": (
        "float(np.linalg.norm(preconditioned_samples.std(axis=0, ddof=1) "
        "/ posterior_standard_deviation - 1.0))"
    ),
}
MALA_REFERENCE_VALUES = {
    "reference_acceptance_rate": 0.5875000000000059,
    "preconditioned_acceptance_rate": 1.0,
    "reference_mean_error_norm": 0.024605982408821385,
    "reference_std_ratio_error_norm": 0.02384009900491648,
    "preconditioned_mean_error_norm": 0.03531781456348716,
    "preconditioned_std_ratio_error_norm": 0.013292478542307685,
}
HMC_REFERENCE_VALUES = {
    "reference_acceptance_rate": 0.9329090909090876,
    "preconditioned_acceptance_rate": 0.9320000000000006,
    "reference_mean_error_norm": 0.0057752846689845825,
    "reference_std_ratio_error_norm": 0.005774424951138113,
    "preconditioned_mean_error_norm": 0.012491018833020373,
    "preconditioned_std_ratio_error_norm": 0.006909616128046563,
}


# ==================================================================================================
@pytest.mark.parametrize(
    ("notebook", "result_expressions", "reference_values"),
    [
        pytest.param(helpers.PCN_NOTEBOOK, PCN_RESULT_EXPRESSIONS, PCN_REFERENCE_VALUES, id="pcn"),
        pytest.param(
            helpers.MALA_NOTEBOOK,
            PRECONDITIONED_RESULT_EXPRESSIONS,
            MALA_REFERENCE_VALUES,
            id="mala",
        ),
        pytest.param(
            helpers.HMC_NOTEBOOK,
            PRECONDITIONED_RESULT_EXPRESSIONS,
            HMC_REFERENCE_VALUES,
            id="hmc",
        ),
    ],
)
def test_tutorial_notebook_runs_and_matches_reference_values(
    notebook: Path,
    result_expressions: dict[str, str],
    reference_values: dict[str, float],
) -> None:
    """Execute a tutorial notebook and check its acceptance rate(s) and posterior moment recovery
    against recorded reference values."""
    result_values = notebook_helpers.execute_notebook_and_extract_values(
        notebook, result_expressions, timeout_seconds=helpers.NOTEBOOK_EXECUTION_TIMEOUT_SECONDS
    )

    for key, expected_value in reference_values.items():
        np.testing.assert_allclose(
            result_values[key], expected_value, rtol=REGRESSION_RELATIVE_TOLERANCE, atol=0
        )
