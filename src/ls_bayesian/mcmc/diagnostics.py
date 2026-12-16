r"""Convergence diagnostics for real-valued MCMC chains: autocorrelation time, ESS and R-hat.

The effective sample size and $\widehat R$ are those of Vehtari et al. (2021), "Rank-normalization,
folding, and localization: An improved $\widehat R$ for assessing convergence of MCMC", computed by
`arviz_stats` (`method="mean"` and `"identity"` for the ESS, `"split"` and `"identity"` for
$\widehat R$; no rank normalization). For $M$ chains of length $N$ with autocovariances
$\hat c_{m,k}$, the within-chain variance is $W = \frac{N}{N-1}\,\overline{\hat c_0}$, the
between-chain variance $B$ that of the chain means (zero for $M = 1$), $\widehat{\mathrm{var}}^+ =
\frac{N-1}{N}W + B$, and

$$
\hat\rho_k = 1 - \frac{W - \overline{\hat c_k}}{\widehat{\mathrm{var}}^+}, \qquad
\widehat R = \sqrt{\widehat{\mathrm{var}}^+ / W}, \qquad
\mathrm{ESS} = M N / \hat\tau,
$$

with the integrated autocorrelation time $\hat\tau = -1 + 2\sum_k \hat\rho_k$ summed over Geyer's
(1992) initial monotone positive sequence of lag pairs. `arviz_stats` has no autocorrelation time as
a function of the lag; `compute_autocorrelation_time` computes the partial sums of the same
$\hat\rho_k$ itself.

Every diagnostic takes a sequence of chains of shape `(num_samples, num_components)`, one array per
chain; a single chain is `[chain]`. With `split=True` (the default), each chain is first cut into
two halves that are treated as chains of their own, so that the between-chain variance also detects
a chain that drifts, and $\widehat R$ is defined for a single chain.

The full time series of a block of components is loaded at once, so that the autocovariance at
*all* lags follows from one FFT per component and series, with no cap on the lag. Memory is
$O(M N b)$ for a block of `component_block_size` $= b$ components, and the chains can be disk-backed
arrays, e.g. from [`ZarrStorage`][ls_bayesian.mcmc.storage.ZarrStorage], whose components are read
block by block.

Not provided: the rank-normalized bulk/tail ESS and $\widehat R$ of Vehtari et al. They need global
ranks of every component of all chains.

Functions:
    compute_autocorrelation_time: Integrated autocorrelation time as a function of the lag.
    compute_effective_sample_size: Effective sample size.
    compute_r_hat: Potential scale reduction factor $\widehat R$.
"""

from collections.abc import Callable, Iterator, Sequence

import numpy as np
import zarr
from arviz_stats.base import array_stats
from scipy import fft

from ls_bayesian.mcmc.measures import Vector
from ls_bayesian.mcmc.storage import SampleArray

# Number of components whose full time series are loaded at once.
_DEFAULT_COMPONENT_BLOCK_SIZE = 64

# Smallest number of samples per (half-)chain for which the estimators are defined: they use the
# lag-pair sums and `N - 1` in the variance. Same as the minimum `arviz` accepts.
_MINIMUM_NUM_SAMPLES_PER_CHAIN = 4


# ==================================================================================================
def compute_autocorrelation_time(
    chains: Sequence[SampleArray],
    burn_in: int = 0,
    split: bool = True,
    component_block_size: int | None = None,
) -> np.ndarray[tuple[int, int], np.dtype[np.float64]]:
    r"""Compute the integrated autocorrelation time as a function of the lag.

    The partial sums $\hat\tau(K) = -1 + 2\sum_{k=0}^{K}\hat\rho_k$ of the pooled autocorrelation
    estimate (see the module docstring), without the truncation of
    `compute_effective_sample_size`. For a converged estimate, $\hat\tau(K)$ levels off at the
    autocorrelation time; it keeps drifting (and eventually adds noise) if the chains are too short
    for it.

    Args:
        chains (Sequence[SampleArray]): Chains of equal shape `(num_samples, num_components)`.
        burn_in (int, optional): Number of leading samples to discard per chain. Defaults to `0`.
        split (bool, optional): Whether to split every chain into two halves. Defaults to `True`.
        component_block_size (int | None, optional): Number of components loaded at once.
            Defaults to `None`: the component chunk size of a Zarr array, else
            `_DEFAULT_COMPONENT_BLOCK_SIZE`.

    Returns:
        np.ndarray: $\hat\tau(K)$ for all lags $K = 0, \dots, N - 1$ of a (half-)chain, shape
            `(num_samples, num_components)`.

    Raises:
        ValueError: As `compute_effective_sample_size`.
    """

    def time_by_lag(stack: np.ndarray) -> np.ndarray:
        return -1.0 + 2.0 * np.cumsum(_compute_pooled_autocorrelation(stack), axis=0)

    _validate_chains(chains, burn_in, split)
    return _map_over_component_blocks(chains, burn_in, split, component_block_size, time_by_lag)


# ==================================================================================================
def compute_effective_sample_size(
    chains: Sequence[SampleArray],
    burn_in: int = 0,
    split: bool = True,
    component_block_size: int | None = None,
) -> Vector:
    r"""Compute the effective sample size $\mathrm{ESS} = M N / \hat\tau$ of $M$ chains.

    Computed by `arviz_stats` from the Geyer-truncated sum of the pooled autocorrelation estimate
    (see the module docstring), over all lags of the chains. The autocorrelation time is bounded
    below by $1/\log_{10}(M N)$, which keeps the ESS finite for strongly anticorrelated chains.
    $M N$ is the number of samples of all (half-)chains, so that $\hat\tau = M N / \mathrm{ESS}$.

    Args:
        chains (Sequence[SampleArray]): Chains of equal shape `(num_samples, num_components)`; a
            single chain is `[chain]`.
        burn_in (int, optional): Number of leading samples to discard per chain. Defaults to `0`.
        split (bool, optional): Whether to split every chain into two halves, as `arviz` does.
            Defaults to `True`.
        component_block_size (int | None, optional): Number of components loaded at once.
            Defaults to `None`: the component chunk size of a Zarr array, else
            `_DEFAULT_COMPONENT_BLOCK_SIZE`.

    Returns:
        np.ndarray: The effective sample size, shape `(num_components,)`.

    Raises:
        ValueError: If there is no chain, a chain is not 2D, the chains differ in shape, `burn_in`
            is not in `[0, num_samples)`, a (half-)chain has fewer than
            `_MINIMUM_NUM_SAMPLES_PER_CHAIN` samples, or `component_block_size` is not positive.
    """

    def effective_sample_size(stack: np.ndarray) -> np.ndarray:
        return array_stats.ess(
            np.moveaxis(stack, -1, 0), chain_axis=-2, draw_axis=-1, method="identity"
        )

    _validate_chains(chains, burn_in, split)
    return _map_over_component_blocks(
        chains, burn_in, split, component_block_size, effective_sample_size
    )


# ==================================================================================================
def compute_r_hat(
    chains: Sequence[SampleArray],
    burn_in: int = 0,
    split: bool = True,
    component_block_size: int | None = None,
) -> Vector:
    r"""Compute the potential scale reduction factor $\widehat R$.

    $\widehat R = \sqrt{\widehat{\mathrm{var}}^+/W}$ per component.

    Not rank-normalized (see the module docstring). Values close to one indicate that the chains
    (or halves) agree in mean and variance; Vehtari et al. recommend $\widehat R < 1.01$.

    Args:
        chains (Sequence[SampleArray]): Chains of equal shape `(num_samples, num_components)`.
        burn_in (int, optional): Number of leading samples to discard per chain. Defaults to `0`.
        split (bool, optional): Whether to split every chain into two halves. Defaults to `True`.
        component_block_size (int | None, optional): Number of components loaded at once.
            Defaults to `None`: the component chunk size of a Zarr array, else
            `_DEFAULT_COMPONENT_BLOCK_SIZE`.

    Returns:
        np.ndarray: $\widehat R$, shape `(num_components,)`.

    Raises:
        ValueError: As `compute_effective_sample_size`, or if fewer than two chains remain (after
            the split): the between-chain variance is undefined for one.
    """

    def r_hat(stack: np.ndarray) -> np.ndarray:
        return array_stats.rhat(
            np.moveaxis(stack, -1, 0), chain_axis=-2, draw_axis=-1, method="identity"
        )

    _validate_chains(chains, burn_in, split)
    if len(chains) * (2 if split else 1) < 2:
        raise ValueError("R-hat needs at least two chains; use split=True for a single chain.")
    return _map_over_component_blocks(chains, burn_in, split, component_block_size, r_hat)


# ==================================================================================================
def _validate_chains(chains: Sequence[SampleArray], burn_in: int, split: bool) -> int:
    """Validate the chains and the burn-in; return the number of samples per (half-)chain."""
    if len(chains) == 0:
        raise ValueError("At least one chain is needed.")
    if any(len(chain.shape) != 2 for chain in chains):
        raise ValueError(
            f"Every chain must have shape (num_samples, num_components), got "
            f"{[chain.shape for chain in chains]}."
        )
    if any(chain.shape != chains[0].shape for chain in chains):
        raise ValueError(f"All chains must have the same shape, got {[c.shape for c in chains]}.")
    num_chain_samples = chains[0].shape[0]
    if not 0 <= burn_in < num_chain_samples:
        raise ValueError(f"burn_in must be in [0, {num_chain_samples}), got {burn_in}.")
    num_samples = (num_chain_samples - burn_in) // (2 if split else 1)
    if num_samples < _MINIMUM_NUM_SAMPLES_PER_CHAIN:
        raise ValueError(
            f"After the burn-in of {burn_in}, a {'half-' if split else ''}chain has {num_samples} "
            f"samples; need at least {_MINIMUM_NUM_SAMPLES_PER_CHAIN}."
        )
    return num_samples


# --------------------------------------------------------------------------------------------------
def _map_over_component_blocks(
    chains: Sequence[SampleArray],
    burn_in: int,
    split: bool,
    component_block_size: int | None,
    function: Callable[[np.ndarray], np.ndarray],
) -> np.ndarray:
    """Apply `function` to the stacked series of each block of components, and join the results.

    `function` gets the series of one block of components as an array of shape
    `(num_series, num_samples, block_size)` and returns an array whose last axis are the components
    of the block.
    """
    if component_block_size is None:
        component_block_size = (
            chains[0].chunks[1]
            if isinstance(chains[0], zarr.Array)
            else _DEFAULT_COMPONENT_BLOCK_SIZE
        )
    if component_block_size <= 0:
        raise ValueError(f"component_block_size must be positive, got {component_block_size}.")
    num_components = chains[0].shape[1]
    results = [
        function(stack)
        for stack in _iterate_series_blocks(chains, burn_in, split, component_block_size)
    ]
    return np.concatenate(results, axis=-1) if num_components > 0 else np.empty(0)


# --------------------------------------------------------------------------------------------------
def _iterate_series_blocks(
    chains: Sequence[SampleArray], burn_in: int, split: bool, component_block_size: int
) -> Iterator[np.ndarray]:
    """The series of each block of components, shape `(num_series, num_samples, block_size)`."""
    num_chain_samples, num_components = chains[0].shape
    num_samples = (num_chain_samples - burn_in) // (2 if split else 1)
    for first in range(0, num_components, component_block_size):
        components = slice(first, min(first + component_block_size, num_components))
        series = []
        for chain in chains:
            block = np.asarray(chain[burn_in:, components], dtype=np.float64)
            if split:
                # The middle sample of an odd length is dropped, as in `arviz`.
                series.extend([block[:num_samples], block[block.shape[0] - num_samples :]])
            else:
                series.append(block)
        yield np.stack(series)


# --------------------------------------------------------------------------------------------------
def _compute_autocovariance(stack: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    r"""The biased autocovariance at all lags of each series, by FFT.

    $\hat c_k = \frac{1}{N}\sum_{t=0}^{N-1-k}(x_t - \bar x)(x_{t+k} - \bar x)$ is the inverse
    transform of the power spectrum of the centered, zero-padded series (Wiener-Khinchin); the
    padding to at least $2N - 1$ avoids circular wrap-around.

    Args:
        stack (np.ndarray): Series, shape `(num_series, num_samples, block_size)`.

    Returns:
        tuple[np.ndarray, np.ndarray]: The autocovariances, same shape as `stack`, and the series
            means, shape `(num_series, block_size)`.
    """
    num_samples = stack.shape[1]
    means = stack.mean(axis=1)
    padded_length = fft.next_fast_len(2 * num_samples - 1, real=True)
    spectrum = fft.rfft(stack - means[:, None, :], n=padded_length, axis=1)
    autocovariance = fft.irfft(spectrum.real**2 + spectrum.imag**2, n=padded_length, axis=1)
    return autocovariance[:, :num_samples, :] / num_samples, means


# --------------------------------------------------------------------------------------------------
def _compute_pooled_autocorrelation(stack: np.ndarray) -> np.ndarray:
    r"""The pooled autocorrelation estimate $\hat\rho_k$ of Vehtari et al. (2021), see the module
    docstring, at all lags.

    Args:
        stack (np.ndarray): Series, shape `(num_series, num_samples, block_size)`.

    Returns:
        np.ndarray: $\hat\rho_k$ with $\hat\rho_0 := 1$, shape `(num_samples, block_size)`.
    """
    num_series, num_samples, _ = stack.shape
    autocovariance, means = _compute_autocovariance(stack)
    mean_autocovariance = autocovariance.mean(axis=0)
    within_variance = mean_autocovariance[0] * num_samples / (num_samples - 1)
    # (N - 1) / N * W is the mean biased variance itself.
    total_variance = mean_autocovariance[0].copy()
    if num_series > 1:
        total_variance += np.var(means, axis=0, ddof=1)
    autocorrelation = 1.0 - (within_variance - mean_autocovariance) / total_variance
    autocorrelation[0] = 1.0
    return autocorrelation
