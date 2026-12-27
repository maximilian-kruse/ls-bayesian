r"""L-BFGS with cautious updating in an arbitrary inner-product space.

Classes:
    CorrectionPair: One correction pair $(s_i, y_i, \rho_i)$ of the limited-memory Hessian
        approximation.
    CorrectionPairStore: Bounded FIFO memory of the last $M$ correction pairs.
    CMLBFGSSettings: Settings for `CMLBFGSOptimizer`.
    CMLBFGSOptimizer: L-BFGS with cautious updating, generalized to an arbitrary inner
        product.
"""

import math
from collections import deque
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from numbers import Real
from typing import Annotated, override

import numpy as np
from beartype.vale import Is

from ls_bayesian.common.logging import BaseLogger
from ls_bayesian.optimization.components.cautious_update import CorrectionPairAcceptanceStrategy
from ls_bayesian.optimization.components.globalization.generic import (
    StepOutcome,
    StepProposal,
    StepSizeGlobalizationStrategy,
)
from ls_bayesian.optimization.components.seed_scaling import SeedScalingStrategy
from ls_bayesian.optimization.model import OptimizationModel
from ls_bayesian.optimization.optimizer import (
    BaseOptimizer,
    IterationCallback,
    RunOutcome,
)

# Initial operator to be used as action of Hessian approximation in double loop recursion
type SeedOperator = Callable[
    [np.ndarray[tuple[int], np.dtype[np.float64]]], np.ndarray[tuple[int], np.dtype[np.float64]]
]


# ==================================================================================================
@dataclass(frozen=True)
class CorrectionPair:
    r"""One correction pair $(s_i, y_i, \rho_i)$ of the limited-memory Hessian approximation.

    Attributes:
        state_difference (np.ndarray[tuple[int], np.dtype[np.float64]]): Iterate displacement
            $s_i = m_{i+1} - m_i$.
        gradient_difference (np.ndarray[tuple[int], np.dtype[np.float64]]): Gradient displacement
            $y_i = \nabla I(m_{i+1}) - \nabla I(m_i)$.
        inner_product_reciprocal (float): $\rho_i = 1 / (s_i, y_i)$, computed once at insertion.
    """

    state_difference: np.ndarray[tuple[int], np.dtype[np.float64]]
    gradient_difference: np.ndarray[tuple[int], np.dtype[np.float64]]
    inner_product_reciprocal: float


# ==================================================================================================
class CorrectionPairStore:
    """Bounded FIFO memory of the last $M$ correction pairs.

    Backed by a `collections.deque(maxlen=memory_size)`, which evicts the oldest pair
    automatically once full, so no explicit eviction logic is needed here.

    Methods:
        add: Add a new correction pair, evicting the oldest one if the store is full.
    """

    # ----------------------------------------------------------------------------------------------
    def __init__(self, memory_size: int) -> None:
        """Initialize an empty store.

        Args:
            memory_size (int): Maximum number of correction pairs to keep, $M$.
        """
        self._pairs: deque[CorrectionPair] = deque(maxlen=memory_size)

    # ----------------------------------------------------------------------------------------------
    def add(
        self,
        state_difference: np.ndarray[tuple[int], np.dtype[np.float64]],
        gradient_difference: np.ndarray[tuple[int], np.dtype[np.float64]],
        inner_product_reciprocal: float,
    ) -> None:
        r"""Add a new correction pair, evicting the oldest one if the store is full.

        Args:
            state_difference (np.ndarray[tuple[int], np.dtype[np.float64]]): Iterate displacement
                $s_i$.
            gradient_difference (np.ndarray[tuple[int], np.dtype[np.float64]]): Gradient
                displacement $y_i$.
            inner_product_reciprocal (float): $\rho_i = 1 / (s_i, y_i)$.
        """
        self._pairs.append(
            CorrectionPair(
                state_difference=state_difference,
                gradient_difference=gradient_difference,
                inner_product_reciprocal=inner_product_reciprocal,
            )
        )

    # ----------------------------------------------------------------------------------------------
    def __iter__(self) -> Iterator[CorrectionPair]:
        """Iterate correction pairs from oldest to newest."""
        return iter(self._pairs)

    # ----------------------------------------------------------------------------------------------
    def __reversed__(self) -> Iterator[CorrectionPair]:
        """Iterate correction pairs from newest to oldest."""
        return reversed(self._pairs)

    # ----------------------------------------------------------------------------------------------
    def __len__(self) -> int:
        """Return the number of stored correction pairs."""
        return len(self._pairs)


# ==================================================================================================
@dataclass
class CMLBFGSSettings:
    r"""Settings for `CMLBFGSOptimizer`.

    The field constraints are validated on initialization.

    Two criteria declare convergence, and a run stops as soon as either holds. Each is switched
    off by `None`, at least one has to be active. The gradient norm is an absolute quantity whose
    scale depends on the problem, e.g. on the noise level of a likelihood, whereas a loss
    difference of a negative log posterior does not.

    Attributes:
        memory_size (int): Number of correction pairs to keep, $M$. Defaults to `10`, a widely
            used, moderate choice within the standard range of 3 to 20 (Nocedal & Wright,
            "Numerical Optimization", 2006, Sec. 7.2).
        maximum_num_iterations (int): Maximum number of outer iterations. Defaults to `1000`, a
            generic safeguard against non-termination; not tied to any specific problem scale.
        gradient_norm_tolerance (Real | None): Convergence tolerance on the gradient norm,
            evaluated in the optimizer's inner-product space. Defaults to `1e-6`, a typical
            convergence tolerance for double-precision optimization.
        loss_decrease_tolerance (Real | None): Converged if the loss decreased by less than this
            over the last `loss_decrease_window` iterations. Defaults to `None` (switched off).
        loss_decrease_window (int | None): Number of iterations over which the loss decrease is
            measured. Set if and only if `loss_decrease_tolerance` is set. Defaults to `None`.
    """

    memory_size: Annotated[int, Is[lambda x: x > 0]] = 10
    maximum_num_iterations: Annotated[int, Is[lambda x: x > 0]] = 1000
    gradient_norm_tolerance: Annotated[Real, Is[lambda x: x > 0]] | None = 1e-6
    loss_decrease_tolerance: Annotated[Real, Is[lambda x: x > 0]] | None = None
    loss_decrease_window: Annotated[int, Is[lambda x: x > 0]] | None = None

    def __post_init__(self) -> None:
        """Check the constraints between the stopping criteria."""
        if (self.loss_decrease_tolerance is None) != (self.loss_decrease_window is None):
            raise ValueError(
                "loss_decrease_tolerance and loss_decrease_window have to be set together, got "
                f"{self.loss_decrease_tolerance} and {self.loss_decrease_window}."
            )
        if self.gradient_norm_tolerance is None and self.loss_decrease_tolerance is None:
            raise ValueError(
                "At least one of gradient_norm_tolerance and loss_decrease_tolerance has to be "
                "set, got None for both."
            )


# ==================================================================================================
class CMLBFGSOptimizer(BaseOptimizer):
    r"""L-BFGS with cautious updating, generalized to an arbitrary inner-product space.

    Combines the two-loop recursion, an injected globalization strategy (e.g.
    `LineSearchGlobalization` around an `ArmijoBacktrackingLineSearch` or `StrongWolfeLineSearch`),
    and cautious correction-pair updating, generalized from a
    Cameron-Martin space to whatever inner product
    the :py:obj:`~ls_bayesian.optimization.model.OptimizationModel` passed to `run`
    implements via `evaluate_inner_product`/`evaluate_norm`. `optimization` never depends on where
    that inner product comes from (e.g. a Cameron-Martin inner product induced by a Bayesian
    prior's covariance, built in another subpackage).

    As described in :py:obj:`~ls_bayesian.optimization.model.OptimizationModel`, the
    gradient must be the Riesz representer under the model's inner product, e.g. the
    Cameron-Martin representer, not an L2 discretized gradient. Converting between representers is
    the model's responsibility.

    The injected
    :py:obj:`~ls_bayesian.optimization.components.globalization.generic.StepSizeGlobalizationStrategy`
    caps its number of trial steps and reports `FAILED` if none succeeds, since an unbounded loop
    could hang if `search_direction` is not a genuine descent direction due to numerical error. On
    such a failure the run terminates gracefully: it returns the last accepted iterate with
    `success=False` instead of raising. The two-loop recursion cannot restrict its direction to a
    radius, so strategies with a trust region are not accepted.

    This class adds `maximum_num_iterations` and the convergence criteria on the gradient norm
    and on the loss decrease (see `CMLBFGSSettings`) as explicit stopping criteria.
    """

    # ----------------------------------------------------------------------------------------------
    def __init__(
        self,
        settings: CMLBFGSSettings,
        globalization: StepSizeGlobalizationStrategy,
        acceptance_strategy: CorrectionPairAcceptanceStrategy,
        seed_scaling_strategy: SeedScalingStrategy,
        seed_operator: SeedOperator = lambda vector: vector,
        logger: BaseLogger | None = None,
    ) -> None:
        r"""Initialize the optimizer.

        Args:
            settings (CMLBFGSSettings): Settings for the optimizer.
            globalization (StepSizeGlobalizationStrategy): How the step size along the proposed
                direction is chosen, e.g. `LineSearchGlobalization`.
            acceptance_strategy (CorrectionPairAcceptanceStrategy): Correction-pair acceptance
                policy.
            seed_scaling_strategy (SeedScalingStrategy): Policy scaling `seed_operator`'s output
                (e.g. `NoSeedScaling`, or `BarzilaiBorweinSeedScaling` -- see
                `_two_loop_recursion`'s docstring).
            seed_operator (SeedOperator, optional): Structured part of the initial inverse-Hessian
                approximation $\mathbf{H}_k^0$ for the two-loop recursion. Defaults to the
                identity, $\mathbf{H}_k^0 = \mathbf{I}$: in a Cameron-Martin space induced by a
                Gaussian prior's covariance, the prior term's Hessian with respect to the
                Cameron-Martin inner product is exactly the identity, making this the natural
                "structured seed matrix" choice. Its output is further scaled by
                `seed_scaling_strategy`.
            logger (BaseLogger | None, optional): Logger for iteration-by-iteration progress
                reports. Defaults to `None`.
        """
        super().__init__(logger=logger)
        self._settings = settings
        self._globalization = globalization
        self._acceptance_strategy = acceptance_strategy
        self._seed_scaling_strategy = seed_scaling_strategy
        self._seed_operator = seed_operator

    # ----------------------------------------------------------------------------------------------
    @override
    def _run_impl(
        self,
        initial_guess: np.ndarray[tuple[int], np.dtype[np.float64]],
        model: OptimizationModel,
        callback: IterationCallback,
    ) -> RunOutcome:
        """Run the outer iteration: two-loop recursion for the direction, globalization for the
        step, cautious updating for whether to store the new correction pair, until convergence
        (gradient norm or loss decrease) or
        `maximum_num_iterations` is reached, or the globalization fails to find an acceptable step.
        In the latter case the last accepted iterate is returned with `success=False`; the failed
        iteration is not reported to `callback`.

        Raises:
            ValueError: If the acceptance strategy accepts a correction pair with non-positive
                curvature $(s, y) \\leq 0$, which would make the correction pair's reciprocal
                $\\rho$ ill-defined or sign-flip the limited-memory inverse-Hessian approximation.
                `CautiousUpdateStrategy` guards against this; a permissive strategy such as
                `AlwaysAcceptStrategy` does not.
        """
        loss_function = model.evaluate_cost
        inner_product = model.evaluate_inner_product
        correction_pairs = CorrectionPairStore(self._settings.memory_size)

        current_point = initial_guess.copy()
        current_loss = loss_function(current_point)
        current_gradient = model.evaluate_gradient(current_point)
        gradient_norm = model.evaluate_norm(current_gradient)
        iteration = 0
        window = self._settings.loss_decrease_window
        # The losses at the ends of the window, i.e. of the last `window + 1` iterates
        recent_losses = deque([current_loss], maxlen=None if window is None else window + 1)
        convergence_message = self._check_convergence(gradient_norm, recent_losses)
        globalization_failed = False

        while convergence_message is None and iteration < self._settings.maximum_num_iterations:
            search_direction = self._two_loop_recursion(current_gradient, correction_pairs, model)

            step_result = self._globalization.take_step(
                StepProposal(
                    model=model,
                    current_point=current_point,
                    current_loss=current_loss,
                    current_gradient=current_gradient,
                    search_direction=search_direction,
                    predicted_reduction=math.nan,
                    reached_boundary=False,
                )
            )
            if step_result.outcome is not StepOutcome.ACCEPTED:
                globalization_failed = True
                break
            next_point = step_result.next_point
            next_loss = step_result.next_loss
            next_gradient = step_result.next_gradient

            state_difference = next_point - current_point
            gradient_difference = next_gradient - current_gradient
            pair_accepted = self._acceptance_strategy.accept_update(
                state_difference, gradient_difference, current_gradient, model
            )
            if pair_accepted:
                curvature = inner_product(state_difference, gradient_difference)
                if curvature <= 0.0:
                    raise ValueError(
                        "Correction pair accepted by the acceptance strategy has non-positive "
                        f"curvature (s, y) = {curvature}; the limited-memory inverse-Hessian "
                        "approximation requires (s, y) > 0 to stay positive definite."
                    )
                correction_pairs.add(
                    state_difference, gradient_difference, inner_product_reciprocal=1.0 / curvature
                )

            current_point, current_loss, current_gradient = next_point, next_loss, next_gradient
            gradient_norm = model.evaluate_norm(current_gradient)
            iteration += 1
            self._log_debug_iteration_detail(iteration, step_result.detail, pair_accepted)
            callback(current_loss, gradient_norm)
            recent_losses.append(current_loss)
            convergence_message = self._check_convergence(gradient_norm, recent_losses)

        if convergence_message is not None:
            status_message = convergence_message
        elif globalization_failed:
            status_message = (
                f"{self._globalization.name} failed after {iteration} iterations (gradient norm "
                f"{gradient_norm:.3e}); returning the last accepted iterate."
            )
        else:
            status_message = (
                f"Did not converge within {self._settings.maximum_num_iterations} iterations."
            )
        converged = convergence_message is not None
        return RunOutcome(current_point, iteration, converged, status_message)

    # ----------------------------------------------------------------------------------------------
    def _check_convergence(self, gradient_norm: float, recent_losses: deque[float]) -> str | None:
        """Return the termination message of the first criterion that holds, or `None`.

        Args:
            gradient_norm (float): Gradient norm at the current iterate.
            recent_losses (deque[float]): Losses of the latest iterates, oldest first, at most
                `loss_decrease_window + 1` of them.
        """
        gradient_tolerance = self._settings.gradient_norm_tolerance
        if gradient_tolerance is not None and gradient_norm <= gradient_tolerance:
            return (
                f"Converged: gradient norm {gradient_norm:.3e} <= tolerance "
                f"{gradient_tolerance:.3e}."
            )
        loss_tolerance = self._settings.loss_decrease_tolerance
        window = self._settings.loss_decrease_window
        if loss_tolerance is not None and len(recent_losses) == window + 1:
            loss_decrease = recent_losses[0] - recent_losses[-1]
            if loss_decrease < loss_tolerance:
                return (
                    f"Converged: loss decrease {loss_decrease:.3e} over the last {window} "
                    f"iterations < tolerance {loss_tolerance:.3e}."
                )
        return None

    # ----------------------------------------------------------------------------------------------
    def _two_loop_recursion(
        self,
        gradient: np.ndarray[tuple[int], np.dtype[np.float64]],
        correction_pairs: CorrectionPairStore,
        model: OptimizationModel,
    ) -> np.ndarray[tuple[int], np.dtype[np.float64]]:
        r"""L-BFGS two-loop recursion, computing a search direction without forming the inverse
        Hessian approximation $\mathbf{H}_k$ explicitly.

        Implements the two-loop recursion in the form of Nocedal & Wright, "Numerical
        Optimization" (2006), generalized to an arbitrary inner product, via
        `model.evaluate_inner_product`. With no stored correction pairs, the identity seed
        operator, and `NoSeedScaling`, this reduces exactly to steepest descent,
        $\mathbf{p}_k = -\mathbf{g}_k$.

        `seed_operator`'s output is additionally scaled by whatever `seed_scaling_strategy`
        returns, given the most recently added correction pair: this is the standard way L-BFGS
        keeps its very first trial step per iteration close to the right scale, and composes with a
        structured `seed_operator` rather than replacing it. Without such scaling, the identity
        seed's unscaled step can require many backtracking halvings every iteration on problems
        whose gradient magnitude is far from unit scale in `model`'s inner product, since the line
        search always starts its search from the same fixed initial step size regardless of how
        the objective is scaled.

        Args:
            gradient (np.ndarray[tuple[int], np.dtype[np.float64]]): Current gradient
                $\mathbf{g}_k$, represented in `model`'s inner product.
            correction_pairs (CorrectionPairStore): Stored correction pairs
                $\{(\mathbf{s}_i, \mathbf{y}_i, \rho_i)\}$.
            model (OptimizationModel): Model whose `evaluate_inner_product` the recursion is
                carried out in.

        Returns:
            np.ndarray[tuple[int], np.dtype[np.float64]]: Search direction
                $\mathbf{p}_k = -\mathbf{r}$.
        """
        inner_product = model.evaluate_inner_product
        q = gradient.copy()
        etas: list[float] = []
        for pair in reversed(correction_pairs):
            eta = pair.inner_product_reciprocal * inner_product(pair.state_difference, q)
            q = q - eta * pair.gradient_difference
            etas.append(eta)

        if len(correction_pairs) > 0:
            newest_pair = next(reversed(correction_pairs))
            newest_state_difference = newest_pair.state_difference
            newest_gradient_difference = newest_pair.gradient_difference
        else:
            newest_state_difference = None
            newest_gradient_difference = None
        scale_factor = self._seed_scaling_strategy.compute_scale_factor(
            newest_state_difference, newest_gradient_difference, model
        )
        r = scale_factor * self._seed_operator(q)
        for pair, eta in zip(correction_pairs, reversed(etas), strict=True):
            zeta = pair.inner_product_reciprocal * inner_product(pair.gradient_difference, r)
            r = r + pair.state_difference * (eta - zeta)

        return -r

    # ----------------------------------------------------------------------------------------------
    def _log_debug_iteration_detail(self, iteration: int, detail: str, pair_accepted: bool) -> None:
        """Log the globalization detail and whether the resulting correction pair was accepted
        into the limited-memory store, if a logger is attached."""
        if self._logger is not None:
            acceptance = "accepted" if pair_accepted else "rejected"
            self._logger.debug(f"Iteration {iteration}: {detail}, correction pair {acceptance}.")
