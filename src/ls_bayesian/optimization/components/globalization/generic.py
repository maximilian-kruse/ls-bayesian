r"""Generic globalization interface: how a proposed step of a descent method is made safe.

A search direction $\mathbf{p}_k$ (a truncated Newton step, a quasi-Newton step, ...) is only
trustworthy locally, so it is accepted, shortened or rejected based on the actual loss. An optimizer
is injected with a `GlobalizationStrategy` that judges a whole proposed step, e.g. by a line search
([`line_search`][ls_bayesian.optimization.components.globalization.line_search]) or by a trust
region ([`trust_region`][ls_bayesian.optimization.components.globalization.trust_region]). The loss
itself decides which steps are taken, so the model behind the direction may be approximate (e.g. a
Gauss-Newton Hessian).

Classes:
    StepProposal: A step proposed to a globalization strategy.
    StepOutcome: Verdict of a globalization strategy on a proposed step.
    GlobalizationResult: Outcome of a globalization strategy for a proposed step.
    GlobalizationStrategy: ABC interface for globalization strategies.
    StepSizeGlobalizationStrategy: ABC for strategies that only scale the proposed direction.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from enum import Enum, auto

import numpy as np

from ls_bayesian.optimization.model import OptimizationModel


# ==================================================================================================
@dataclass(frozen=True)
class StepProposal:
    r"""A step proposed to a globalization strategy.

    Attributes:
        model (OptimizationModel): Objective, and the inner product its gradient is expressed in.
        current_point (np.ndarray[tuple[int], np.dtype[np.float64]]): Current iterate
            $\mathbf{m}_k$.
        current_loss (float): Loss at `current_point`.
        current_gradient (np.ndarray[tuple[int], np.dtype[np.float64]]): Gradient at
            `current_point`.
        search_direction (np.ndarray[tuple[int], np.dtype[np.float64]]): Proposed direction
            $\mathbf{p}_k$ (a descent direction).
        predicted_reduction (float): Decrease of the local quadratic model for the full step
            $\mathbf{p}_k$; `nan` if the strategy does not require it (see
            `GlobalizationStrategy.requires_predicted_reduction`).
        reached_boundary (bool): Whether the computation of the step stopped at the trust-region
            boundary. Always `False` if no radius was imposed.
    """

    model: OptimizationModel
    current_point: np.ndarray[tuple[int], np.dtype[np.float64]]
    current_loss: float
    current_gradient: np.ndarray[tuple[int], np.dtype[np.float64]]
    search_direction: np.ndarray[tuple[int], np.dtype[np.float64]]
    predicted_reduction: float
    reached_boundary: bool


# ==================================================================================================
class StepOutcome(Enum):
    """Verdict of a globalization strategy on a proposed step."""

    ACCEPTED = auto()
    REJECTED = auto()
    FAILED = auto()


# ==================================================================================================
@dataclass(frozen=True)
class GlobalizationResult:
    """Outcome of a globalization strategy for a proposed step.

    Attributes:
        outcome (StepOutcome): `ACCEPTED`: the step is taken. `REJECTED`: it is not, and the
            optimizer proposes a new one, as the strategy has adapted. `FAILED`: no further
            progress is possible, the run terminates with the last accepted iterate.
        next_point (np.ndarray[tuple[int], np.dtype[np.float64]] | None): New iterate, only for
            `ACCEPTED`.
        next_loss (float | None): Loss at `next_point`, only for `ACCEPTED`.
        next_gradient (np.ndarray[tuple[int], np.dtype[np.float64]] | None): Gradient at
            `next_point`, only for `ACCEPTED`. A strategy that has it from its own evaluations
            returns it, so the optimizer never evaluates it a second time.
        detail (str): Human-readable summary for the debug log.
    """

    outcome: StepOutcome
    detail: str
    next_point: np.ndarray[tuple[int], np.dtype[np.float64]] | None = None
    next_loss: float | None = None
    next_gradient: np.ndarray[tuple[int], np.dtype[np.float64]] | None = None


# ==================================================================================================
class GlobalizationStrategy(ABC):
    """ABC interface for globalization strategies.

    A strategy may be stateful within a run (a trust region keeps its radius); `reset` is called
    at the start of every run, so a strategy can be reused.

    Attributes:
        name (str): Name used in termination messages.
        requires_predicted_reduction (bool): Whether `StepProposal.predicted_reduction` is needed.

    Methods:
        reset: Reset the state of the strategy for a new run.
        take_step: Judge a proposed step.
    """

    name: str
    requires_predicted_reduction: bool = False

    # ----------------------------------------------------------------------------------------------
    @property
    def trust_region_radius(self) -> float | None:
        """Radius the inner CG solve is restricted to; `None` for no restriction."""
        return None

    # ----------------------------------------------------------------------------------------------
    def reset(self) -> None:  # noqa: B027 - stateless strategies need no reset
        """Reset the state of the strategy for a new run."""

    # ----------------------------------------------------------------------------------------------
    @abstractmethod
    def take_step(self, step: StepProposal) -> GlobalizationResult:
        """Judge a proposed step.

        Args:
            step (StepProposal): The proposed step with the data it is judged on.

        Returns:
            GlobalizationResult: Whether, and where, to move.
        """


# ==================================================================================================
class StepSizeGlobalizationStrategy(GlobalizationStrategy):
    """ABC for strategies that take the proposed direction as given and only choose a step size.

    Nothing is fed back to the computation of the direction (`trust_region_radius` is `None`), and
    re-proposing a rejected step could not change it, so these strategies only return `ACCEPTED`
    or `FAILED`. Optimizers whose direction cannot be restricted to a radius, e.g. L-BFGS, accept
    exactly this kind of strategy.
    """
