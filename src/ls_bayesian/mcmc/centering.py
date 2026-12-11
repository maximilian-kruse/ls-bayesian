r"""Centring of the state on the mean of the reference measure.

The algorithms that state their proposal and acceptance relative to a *centred* reference measure
$\mathcal N(0, C)$ (`PMALAAlgorithm`, `PHMCAlgorithm`, `MMALAAlgorithm`, `MHMCAlgorithm`) accept a
reference $\mathcal N(\bar m, C)$ with any mean $\bar m$. They work on $w = u - \bar m$, for which
the reference is $\mathcal N(0, C)$, and the potential is $\Phi(w + \bar m)$ with its own gradient;
the chain itself holds $u$. Nothing is added to the potential or the gradient. (A tilt $\Phi(u) -
\langle C^{-1}\bar m, u\rangle$ with the state $u$ adds large terms that cancel against $C^{-1}u$
in the score and the energy, which costs accuracy that grows with $\|\bar m\|$.)

Classes:
    ShiftedTargetMeasure: The potential and gradient at $w + \bar m$.
    CenteredGaussianMeasure: A Gaussian with its mean moved to zero.

Functions:
    center_model: The model for the state $w$, and the shift $\bar m$ (`None` for a zero mean).
"""

from typing import override

import numpy as np

from ls_bayesian.mcmc.measures import DifferentiableTargetMeasure, GaussianMeasure, TargetMeasure
from ls_bayesian.mcmc.model import MCMCModel


# ==================================================================================================
class ShiftedTargetMeasure(DifferentiableTargetMeasure):
    r"""The potential $w \mapsto \Phi(w + \bar m)$ and its gradient, for the state $w = u - \bar
    m$ relative to the centred reference $\mathcal N(0, C)$."""

    # ----------------------------------------------------------------------------------------------
    def __init__(
        self, target: TargetMeasure, shift: np.ndarray[tuple[int], np.dtype[np.float64]]
    ) -> None:
        self._target = target
        self._shift = shift

    # ----------------------------------------------------------------------------------------------
    @override
    def evaluate_potential(self, state: np.ndarray[tuple[int], np.dtype[np.float64]]) -> float:
        return self._target.evaluate_potential(state + self._shift)

    # ----------------------------------------------------------------------------------------------
    @override
    def evaluate_gradient(
        self, state: np.ndarray[tuple[int], np.dtype[np.float64]]
    ) -> np.ndarray[tuple[int], np.dtype[np.float64]]:
        assert isinstance(self._target, DifferentiableTargetMeasure)
        return self._target.evaluate_gradient(state + self._shift)


# ==================================================================================================
class CenteredGaussianMeasure(GaussianMeasure):
    r"""A Gaussian $\mathcal N(\bar m, C)$ with its mean moved to zero: $\mathcal N(0, C)$. The
    covariance and precision actions are those of the wrapped measure."""

    # ----------------------------------------------------------------------------------------------
    def __init__(self, measure: GaussianMeasure) -> None:
        self._measure = measure

    # ----------------------------------------------------------------------------------------------
    @property
    @override
    def mean(self) -> np.ndarray[tuple[int], np.dtype[np.float64]]:
        return np.zeros_like(self._measure.mean)

    # ----------------------------------------------------------------------------------------------
    @property
    @override
    def random_vector_size(self) -> int:
        return self._measure.random_vector_size

    # ----------------------------------------------------------------------------------------------
    @override
    def apply_covariance_factorization(
        self, random_vector: np.ndarray[tuple[int], np.dtype[np.float64]]
    ) -> np.ndarray[tuple[int], np.dtype[np.float64]]:
        return self._measure.apply_covariance_factorization(random_vector)

    # ----------------------------------------------------------------------------------------------
    @override
    def apply_covariance_operator(
        self, vector: np.ndarray[tuple[int], np.dtype[np.float64]]
    ) -> np.ndarray[tuple[int], np.dtype[np.float64]]:
        return self._measure.apply_covariance_operator(vector)

    # ----------------------------------------------------------------------------------------------
    @override
    def apply_precision_operator(
        self, vector: np.ndarray[tuple[int], np.dtype[np.float64]]
    ) -> np.ndarray[tuple[int], np.dtype[np.float64]]:
        return self._measure.apply_precision_operator(vector)

    # ----------------------------------------------------------------------------------------------
    @override
    def compute_drift(
        self,
        state: np.ndarray[tuple[int], np.dtype[np.float64]],
        gradient: np.ndarray[tuple[int], np.dtype[np.float64]],
    ) -> tuple[
        np.ndarray[tuple[int], np.dtype[np.float64]], np.ndarray[tuple[int], np.dtype[np.float64]]
    ]:
        """$K = C$: $g = -C\\nabla\\Phi$ and $C^{-1}g = -\\nabla\\Phi$."""
        return -self._measure.apply_covariance_operator(gradient), -np.asarray(gradient)


# ==================================================================================================
def center_model(
    model: MCMCModel,
) -> tuple[MCMCModel, np.ndarray[tuple[int], np.dtype[np.float64]] | None]:
    r"""The model for the centred state $w = u - \bar m$, and the shift $\bar m$.

    Args:
        model (MCMCModel): Model whose reference is $\mathcal N(\bar m, C)$.

    Returns:
        tuple: `model` itself and `None` for a reference with zero mean; else the model with the
            centred reference and the potential at $w + \bar m$, and $\bar m$. The approximation
            is kept: only its covariance and precision are ever read.
    """
    shift = np.asarray(model.reference.mean, dtype=np.float64)
    if not np.any(shift):
        return model, None
    centered = MCMCModel(
        target=ShiftedTargetMeasure(model.target, shift),
        reference=CenteredGaussianMeasure(model.reference),
        approximation=model.approximation,
    )
    return centered, shift
