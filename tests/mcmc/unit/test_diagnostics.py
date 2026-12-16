from pathlib import Path

import numpy as np
import pytest

from ls_bayesian.mcmc.diagnostics import (
    compute_autocorrelation_time,
    compute_effective_sample_size,
    compute_r_hat,
)
from ls_bayesian.mcmc.storage import ZarrStorage
from tests.mcmc.helpers import generate_ar1_chain

pytestmark = pytest.mark.unit


# ==================================================================================================
def direct_autocovariance(chain: np.ndarray) -> np.ndarray:
    """The biased autocovariance at all lags, by the defining sums."""
    centered = chain - chain.mean(axis=0)
    num_samples = chain.shape[0]
    return np.stack(
        [(centered[: num_samples - lag] * centered[lag:]).sum(axis=0) / num_samples
         for lag in range(num_samples)]
    )  # fmt: skip


# ==================================================================================================
@pytest.mark.parametrize("split", [False, True])
def test_autocorrelation_time_by_lag_is_the_partial_sum_of_the_pooled_autocorrelation(
    split: bool,
) -> None:
    """For one unsplit chain, $\\rho_k = c_k / c_0 - 1/(N-1)$ (Vehtari et al., 2021)."""
    chain = generate_ar1_chain(0.6, 400, 2, np.random.default_rng(16))
    series = [chain] if not split else [chain[:200], chain[200:]]
    num_samples = series[0].shape[0]
    mean_autocovariance = np.mean([direct_autocovariance(s) for s in series], axis=0)
    within = mean_autocovariance[0] * num_samples / (num_samples - 1)
    total = mean_autocovariance[0] + (
        np.var([s.mean(axis=0) for s in series], axis=0, ddof=1) if split else 0.0
    )
    rho = 1.0 - (within - mean_autocovariance) / total
    rho[0] = 1.0

    result = compute_autocorrelation_time([chain], split=split)

    np.testing.assert_allclose(result, -1.0 + 2.0 * np.cumsum(rho, axis=0), atol=1e-10)


# --------------------------------------------------------------------------------------------------
def test_autocorrelation_time_by_lag_levels_off_at_the_analytic_value() -> None:
    coefficient = 0.8
    chain = generate_ar1_chain(coefficient, 400_000, 1, np.random.default_rng(17))

    result = compute_autocorrelation_time([chain])[:101]

    np.testing.assert_allclose(result[-1, 0], (1 + coefficient) / (1 - coefficient), rtol=0.08)
    assert result[1, 0] < result[10, 0] < result[50, 0]


# ==================================================================================================
@pytest.mark.parametrize("autoregression_coefficient", [0.0, 0.5, -0.5, 0.9])
def test_autocorrelation_time_of_ar1_chain_matches_analytic_value(
    autoregression_coefficient: float,
) -> None:
    chain = generate_ar1_chain(autoregression_coefficient, 200_000, 2, np.random.default_rng(4))
    analytic_time = (1 + autoregression_coefficient) / (1 - autoregression_coefficient)

    effective_sample_size = compute_effective_sample_size([chain], component_block_size=1)

    np.testing.assert_allclose(200_000 / effective_sample_size, analytic_time, rtol=0.08, atol=0.05)


# --------------------------------------------------------------------------------------------------
def test_diagnostics_do_not_depend_on_the_component_block_size() -> None:
    chain = generate_ar1_chain(0.6, 3000, 5, np.random.default_rng(6))
    chains = [chain, chain[::-1].copy()]

    whole = compute_effective_sample_size(chains, component_block_size=5)
    blocked = compute_effective_sample_size(chains, component_block_size=2)

    np.testing.assert_allclose(blocked, whole)
    np.testing.assert_allclose(
        compute_r_hat(chains, component_block_size=2), compute_r_hat(chains, component_block_size=5)
    )
    np.testing.assert_allclose(
        compute_autocorrelation_time(chains, component_block_size=2),
        compute_autocorrelation_time(chains, component_block_size=5),
    )


# --------------------------------------------------------------------------------------------------
def test_diagnostics_of_zarr_store_equal_those_of_numpy_array(tmp_path: Path) -> None:
    chain = generate_ar1_chain(0.5, 120, 4, np.random.default_rng(3))
    storage = ZarrStorage(
        tmp_path / "samples.zarr", chunk_size=17, buffer_size=5, component_chunk_size=3
    )
    for sample in chain:
        storage.store(sample)
    storage.flush()
    stored = ZarrStorage.open_samples(tmp_path / "samples.zarr")

    np.testing.assert_array_equal(
        compute_effective_sample_size([stored], component_block_size=3),
        compute_effective_sample_size([chain], component_block_size=3),
    )
    np.testing.assert_array_equal(
        compute_autocorrelation_time([stored], component_block_size=3),
        compute_autocorrelation_time([chain], component_block_size=3),
    )


# --------------------------------------------------------------------------------------------------
def test_burn_in_discards_the_leading_samples() -> None:
    chain = generate_ar1_chain(0.5, 2000, 2, np.random.default_rng(7))
    chain[:200] += 50.0  # transient

    with_burn_in = compute_effective_sample_size([chain], burn_in=200)
    on_stationary_part = compute_effective_sample_size([chain[200:]])

    np.testing.assert_allclose(with_burn_in, on_stationary_part)


# --------------------------------------------------------------------------------------------------
def test_drifting_chain_has_a_lower_effective_sample_size_and_a_larger_r_hat() -> None:
    stationary = generate_ar1_chain(0.3, 1000, 1, np.random.default_rng(10))
    drifting = stationary + np.linspace(0.0, 5.0, 1000)[:, None]

    stationary_result = compute_effective_sample_size([stationary])
    drifting_result = compute_effective_sample_size([drifting])

    assert drifting_result[0] < 0.1 * stationary_result[0]
    assert compute_r_hat([stationary])[0] < 1.01
    assert compute_r_hat([drifting])[0] > 1.1


# ==================================================================================================
def test_r_hat_matches_the_definition_for_chains_of_different_means() -> None:
    rng = np.random.default_rng(18)
    chains = [rng.normal(size=(500, 2)) + shift for shift in (0.0, 0.3, -0.2)]
    stacked = np.stack(chains)
    num_samples = 500
    within = stacked.var(axis=1, ddof=1).mean(axis=0)
    between = num_samples * stacked.mean(axis=1).var(axis=0, ddof=1)
    expected = np.sqrt(((num_samples - 1) / num_samples * within + between / num_samples) / within)

    np.testing.assert_allclose(compute_r_hat(chains, split=False), expected, rtol=1e-12)


# --------------------------------------------------------------------------------------------------
def test_r_hat_of_independent_chains_of_one_distribution_is_close_to_one() -> None:
    rng = np.random.default_rng(19)
    chains = [generate_ar1_chain(0.5, 5000, 3, rng) for _ in range(4)]

    np.testing.assert_allclose(compute_r_hat(chains), 1.0, atol=0.01)


# ==================================================================================================
@pytest.mark.parametrize(
    ("arguments", "message"),
    [
        ({"burn_in": 100}, "burn_in must be in"),
        ({"burn_in": 95}, "need at least"),
        ({"component_block_size": 0}, "component_block_size must be positive"),
    ],
)
def test_diagnostics_reject_invalid_arguments(arguments: dict, message: str) -> None:
    chain = np.random.default_rng(11).normal(size=(100, 2))

    with pytest.raises(ValueError, match=message):
        compute_effective_sample_size([chain], **arguments)
    with pytest.raises(ValueError, match=message):
        compute_r_hat([chain], **arguments)


# --------------------------------------------------------------------------------------------------
def test_diagnostics_reject_invalid_chains() -> None:
    chain = np.zeros((40, 2))

    with pytest.raises(ValueError, match="At least one chain"):
        compute_effective_sample_size([])
    with pytest.raises(ValueError, match="same shape"):
        compute_effective_sample_size([chain, chain[:20]])
    with pytest.raises(ValueError, match="num_components"):
        compute_effective_sample_size([np.zeros(40)])
    with pytest.raises(ValueError, match="at least two chains"):
        compute_r_hat([chain], split=False)


# --------------------------------------------------------------------------------------------------
def test_component_block_size_of_a_zarr_chain_defaults_to_its_component_chunk(
    tmp_path: Path,
) -> None:
    chain = generate_ar1_chain(0.5, 200, 7, np.random.default_rng(20))
    storage = ZarrStorage(tmp_path / "samples.zarr", chunk_size=50, component_chunk_size=3)
    for sample in chain:
        storage.store(sample)
    stored = ZarrStorage.open_samples(tmp_path / "samples.zarr")

    np.testing.assert_array_equal(
        compute_effective_sample_size([stored]),
        compute_effective_sample_size([chain], component_block_size=3),
    )
