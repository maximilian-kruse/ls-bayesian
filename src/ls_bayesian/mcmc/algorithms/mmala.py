r"""Manifold MALA with a state-dependent Gaussian preconditioner $K(u)$ (simplified manifold MALA).

Classes:
    LocalGaussian: ABC interface for the preconditioner $K(u)$ at one state.
    StatePreconditioner: ABC interface for the map $u\mapsto K(u)$.
    MMALAAlgorithm: The $\infty$-mMALA of Beskos et al. (2017), Algorithm 3.7.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from numbers import Real
from typing import Annotated, override

import numpy as np
from beartype.vale import Is

from ls_bayesian.mcmc.algorithm import MCMCAlgorithm
from ls_bayesian.mcmc.centering import center_model
from ls_bayesian.mcmc.measures import DifferentiableTargetMeasure
from ls_bayesian.mcmc.model import MCMCModel


# ==================================================================================================
class LocalGaussian(ABC):
    r"""ABC interface for the centered Gaussian $\mathcal N(0, K(u))$ at one state $u$.

    Methods:
        apply_covariance_operator: $x\mapsto K(u)x$.
        apply_precision_operator: $x\mapsto K(u)^{-1}x$.
        apply_covariance_factorization: $r\mapsto Rr$ with $RR^T = K(u)$.
        compute_drift: The drift $g$ of the preconditioned Langevin dynamics and $C^{-1}g$.
    """

    @property
    @abstractmethod
    def random_vector_size(self) -> int:
        """Length of the standard normal vector `apply_covariance_factorization` takes."""

    @property
    @abstractmethod
    def log_determinant_ratio(self) -> float:
        r"""$\log\det(K(u)^{-1}C)$ with $C$ the covariance of the reference measure; finite, as
        $K(u)^{-1} - C^{-1}$ is of finite rank or trace class (their Assumption 3.2)."""

    @abstractmethod
    def apply_covariance_operator(
        self, vector: np.ndarray[tuple[int], np.dtype[np.float64]]
    ) -> np.ndarray[tuple[int], np.dtype[np.float64]]:
        """Apply $K(u)$."""

    @abstractmethod
    def apply_precision_operator(
        self, vector: np.ndarray[tuple[int], np.dtype[np.float64]]
    ) -> np.ndarray[tuple[int], np.dtype[np.float64]]:
        """Apply $K(u)^{-1}$."""

    @abstractmethod
    def apply_covariance_factorization(
        self, random_vector: np.ndarray[tuple[int], np.dtype[np.float64]]
    ) -> np.ndarray[tuple[int], np.dtype[np.float64]]:
        """Map a standard normal vector to a sample of $\\mathcal N(0, K(u))$."""

    @abstractmethod
    def compute_drift(
        self,
        state: np.ndarray[tuple[int], np.dtype[np.float64]],
        gradient: np.ndarray[tuple[int], np.dtype[np.float64]],
    ) -> tuple[
        np.ndarray[tuple[int], np.dtype[np.float64]], np.ndarray[tuple[int], np.dtype[np.float64]]
    ]:
        r"""$g = (I - K(u)C^{-1})u - K(u)\nabla\Phi$ and $C^{-1}g$, for the state $u$ this
        Gaussian belongs to. Neither $C^{-1}u$ nor $C^{-1}K(u)\nabla\Phi$ is formed as a vector:
        $K(u)$ is a perturbation of $C$, and both terms are evaluated from that structure (see
        `GaussianMeasure.compute_drift`)."""


# ==================================================================================================
class StatePreconditioner(ABC):
    r"""ABC interface for the state-dependent preconditioner $u\mapsto K(u)$.

    Methods:
        at: The Gaussian $\mathcal N(0, K(u))$ at a state.
    """

    @abstractmethod
    def at(self, state: np.ndarray[tuple[int], np.dtype[np.float64]]) -> LocalGaussian:
        """The local Gaussian at `state`; deterministic in `state` (detailed balance)."""


# ==================================================================================================
class ShiftedStatePreconditioner(StatePreconditioner):
    r"""A `StatePreconditioner` $u \mapsto K(u)$ for the centred state $w = u - \bar m$:
    $w \mapsto K(w + \bar m)$."""

    # ----------------------------------------------------------------------------------------------
    def __init__(
        self,
        preconditioner: StatePreconditioner,
        shift: np.ndarray[tuple[int], np.dtype[np.float64]],
    ) -> None:
        self._preconditioner = preconditioner
        self._shift = shift

    # ----------------------------------------------------------------------------------------------
    @override
    def at(self, state: np.ndarray[tuple[int], np.dtype[np.float64]]) -> LocalGaussian:
        return self._preconditioner.at(state + self._shift)


# ==================================================================================================
@dataclass(frozen=True)
class _MMALAStateCache:
    r"""Quantities at a cached state.

    Attributes:
        potential (float): $\Phi(u)$.
        local (LocalGaussian): $K(u)$.
        drift (np.ndarray): $g(u) = u - K(u)s(u)$, $s(u) = \nabla\Phi(u) + C^{-1}u$, computed
            without forming $C^{-1}u$.
    """

    potential: float
    local: LocalGaussian
    drift: np.ndarray[tuple[int], np.dtype[np.float64]]


# ==================================================================================================
class MMALAAlgorithm(MCMCAlgorithm):
    r"""Simplified manifold MALA with a state-dependent preconditioner $K(u)$.

    The $\infty$-mMALA of Beskos, Girolami, Lan, Farrell, Stuart (2017), Algorithm 3.7: as
    [`PMALAAlgorithm`][ls_bayesian.mcmc.algorithms.pmala.PMALAAlgorithm], with $\overline K$
    replaced by $K(u)$. Like the paper's scheme it omits the derivative of $K$ in the drift (their
    Sec. 3.2: "these dynamics do not, in general, preserve the target as they omit the higher order
    Christoffel symbol terms"); the Metropolis-Hastings correction makes the chain exact.

    Proposal at the state $u$ ($\rho = \frac{2-\delta}{2+\delta}$,
    $s(u) = \nabla\Phi(u) + C^{-1}u$):

    $$
    v = u - \frac{2\delta}{2+\delta}K(u)s(u) + \frac{\sqrt{8\delta}}{2+\delta}w,\qquad
        w\sim\mathcal N(0, K(u)).
    $$

    With $\varrho(u,v)$ as in `PMALAAlgorithm`, but with $K(u)$ in place of $\overline K$, the
    acceptance probability is $1\wedge\exp(\varrho(u,v) - \varrho(v,u) + \frac12[\ell(v) -
    \ell(u)])$, $\ell(u) = \log\det(K(u)^{-1}C)$ (the determinant of their Theorem 3.5, which no
    longer cancels). For a constant preconditioner the algorithm is `PMALAAlgorithm`.

    Methods:
        compute_step: Compute one step of MCMC.
    """

    # ----------------------------------------------------------------------------------------------
    def __init__(
        self,
        model: MCMCModel,
        step_width: Annotated[Real, Is[lambda x: x > 0]],
        preconditioner: StatePreconditioner,
    ) -> None:
        r"""Initialize the algorithm.

        Args:
            model (MCMCModel): Differentiable target $\Phi$ and the reference $\mu_0$ (centered
                internally);
                `approximation` is not read.
            step_width (Real): Step size $\delta > 0$.
            preconditioner (StatePreconditioner): The map $u\mapsto K(u)$.

        Raises:
            ValueError: If the target is not a `DifferentiableTargetMeasure`.
        """
        if not isinstance(model.target, DifferentiableTargetMeasure):
            raise ValueError(
                "MMALAAlgorithm requires model.target to be a DifferentiableTargetMeasure."
            )
        model, shift = center_model(model)
        super().__init__(step_width, shift)
        self._target_model = model.target
        self._reference_measure = model.reference
        self._preconditioner = (
            preconditioner if shift is None else ShiftedStatePreconditioner(preconditioner, shift)
        )
        self._current_cache: _MMALAStateCache | None = None
        self._pending_proposal_cache: _MMALAStateCache | None = None

    # ----------------------------------------------------------------------------------------------
    @override
    def _create_proposal(
        self,
        state: np.ndarray[tuple[int], np.dtype[np.float64]],
        rng: np.random.Generator,
    ) -> np.ndarray[tuple[int], np.dtype[np.float64]]:
        if self._current_cache is None:
            self._current_cache = self._evaluate_state_and_cache(state)
        local = self._current_cache.local
        random_increment = local.apply_covariance_factorization(
            rng.normal(size=local.random_vector_size)
        )
        return (
            state
            - (2 * self._step_width) / (2 + self._step_width) * (state - self._current_cache.drift)
            + np.sqrt(8 * self._step_width) / (2 + self._step_width) * random_increment
        )

    # ----------------------------------------------------------------------------------------------
    @override
    def _evaluate_acceptance_probability(
        self,
        current_state: np.ndarray[tuple[int], np.dtype[np.float64]],
        proposal: np.ndarray[tuple[int], np.dtype[np.float64]],
    ) -> float:
        if self._current_cache is None:
            self._current_cache = self._evaluate_state_and_cache(current_state)
        proposal_cache = self._evaluate_state_and_cache(proposal)
        self._pending_proposal_cache = proposal_cache
        exponent = (
            self._evaluate_log_transition_potential(current_state, proposal, self._current_cache)
            - self._evaluate_log_transition_potential(proposal, current_state, proposal_cache)
            + 0.5
            * (
                proposal_cache.local.log_determinant_ratio
                - self._current_cache.local.log_determinant_ratio
            )
        )
        return float(min(1.0, np.exp(exponent)))

    # ----------------------------------------------------------------------------------------------
    @override
    def _update_cache(self, accepted: bool) -> None:
        if accepted:
            self._current_cache = self._pending_proposal_cache
        self._pending_proposal_cache = None

    # ----------------------------------------------------------------------------------------------
    def _evaluate_state_and_cache(
        self, state: np.ndarray[tuple[int], np.dtype[np.float64]]
    ) -> _MMALAStateCache:
        r"""Evaluate $\Phi(u)$, $K(u)$ and $g(u)$ at `state`."""
        gradient = self._target_model.evaluate_gradient(state)
        local = self._preconditioner.at(state)
        drift, _ = local.compute_drift(state, gradient)
        return _MMALAStateCache(
            potential=self._target_model.evaluate_potential(state), local=local, drift=drift
        )

    # ----------------------------------------------------------------------------------------------
    def _evaluate_log_transition_potential(
        self,
        state: np.ndarray[tuple[int], np.dtype[np.float64]],
        other_state: np.ndarray[tuple[int], np.dtype[np.float64]],
        state_cache: _MMALAStateCache,
    ) -> float:
        r"""$\varrho(u,v) = \Phi(u) + \frac12\langle\sqrt{\delta/2}\,g(u) - w, K(u)^{-1}(\cdots)
        \rangle - \frac12\langle w, C^{-1}w\rangle$ with $g(u) = u - K(u)s(u)$,
        $w = (v - \rho u)/\sqrt{1-\rho^2}$."""
        g = state_cache.drift
        rho = (2 - self._step_width) / (2 + self._step_width)
        sqrt_one_minus_rho_squared = np.sqrt(8 * self._step_width) / (2 + self._step_width)
        innovation = (other_state - rho * state) / sqrt_one_minus_rho_squared
        correction = np.sqrt(self._step_width / 2) * g - innovation
        return (
            state_cache.potential
            + 0.5 * np.dot(correction, state_cache.local.apply_precision_operator(correction))
            - 0.5 * np.dot(innovation, self._reference_measure.apply_precision_operator(innovation))
        )
