r"""Template-method driver for a single Metropolis-Hastings transition on function space.

Classes:
    MCMCAlgorithm: ABC template-method driver for one Metropolis-Hastings step.
"""

from abc import ABC, abstractmethod
from numbers import Real
from typing import Annotated

import numpy as np
from beartype.vale import Is

from ls_bayesian.mcmc.measures import Vector


# ==================================================================================================
class MCMCAlgorithm[CacheT](ABC):
    r"""ABC template-method driver for one Metropolis-Hastings step on function space.

    Subclasses implement proposal generation and the acceptance probability; this class owns the
    generic propose/accept-reject step shared by every Metropolis-Hastings algorithm, together
    with the cache of expensive per-state quantities (e.g. a potential or gradient evaluation) of
    type `CacheT`. A subclass fills `_current_cache` for the current state when it first needs it,
    and `_pending_cache` for the proposal while it evaluates the acceptance probability;
    `compute_step` then promotes the pending cache to the current one if the proposal is accepted,
    so that no state is evaluated twice.

    Methods:
        compute_step: Advance the chain by one Metropolis-Hastings step.
    """

    # ----------------------------------------------------------------------------------------------
    def __init__(
        self,
        step_width: Annotated[Real, Is[lambda x: x > 0]],
    ) -> None:
        r"""Initialize the algorithm.

        Args:
            step_width (Real): Proposal step size $\delta > 0$; the precise admissible range and
                interpretation depend on the concrete algorithm.
        """
        self._step_width = step_width
        self._current_cache: CacheT | None = None
        self._pending_cache: CacheT | None = None

    # ----------------------------------------------------------------------------------------------
    def compute_step(
        self,
        current_state: Vector,
        rng: np.random.Generator,
    ) -> tuple[Vector, bool]:
        """Advance the Markov chain by one Metropolis-Hastings step.

        Args:
            current_state (Vector): Current chain state.
            rng (np.random.Generator): Random number generator.

        Returns:
            tuple[Vector, bool]: New state (the proposal if
                accepted, `current_state` otherwise) and whether the proposal was accepted.
        """
        proposal = self._create_proposal(current_state, rng)
        acceptance_probability = self._evaluate_acceptance_probability(current_state, proposal)
        accepted = bool(rng.uniform() < acceptance_probability)
        self._update_cache(accepted)
        return (proposal if accepted else current_state), accepted

    # ----------------------------------------------------------------------------------------------
    @abstractmethod
    def _create_proposal(
        self,
        state: Vector,
        rng: np.random.Generator,
    ) -> Vector:
        """Create a proposal given the current state and RNG.

        Args:
            state (Vector): Current state.
            rng (np.random.Generator): Random number generator.

        Returns:
            Vector: Proposed next state, same shape as
                `state`.
        """

    # ----------------------------------------------------------------------------------------------
    @abstractmethod
    def _evaluate_acceptance_probability(
        self,
        current_state: Vector,
        proposal: Vector,
    ) -> float:
        """Evaluate the Metropolis-Hastings acceptance probability for a proposal, in $[0, 1]$.

        Args:
            current_state (Vector): Current state.
            proposal (Vector): Proposed state.

        Returns:
            float: Acceptance probability.
        """

    # ----------------------------------------------------------------------------------------------
    def _update_cache(self, accepted: bool) -> None:
        """Promote the cache of the proposal to the cache of the current state if it was accepted,
        and discard it either way.

        Args:
            accepted (bool): Whether the proposal evaluated in the step just completed was
                accepted.
        """
        if accepted:
            self._current_cache = self._pending_cache
        self._pending_cache = None
