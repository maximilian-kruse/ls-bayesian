r"""Truncated Newton (Newton-CG) in an arbitrary inner-product space.

Classes:
    NewtonCGSettings: Settings for `NewtonCGOptimizer`.
    NewtonCGOptimizer: Inexact Newton method with a truncated CG inner solve and an injected
        globalization strategy.
"""

import functools
import math
from dataclasses import dataclass, field
from numbers import Real
from typing import Annotated, override

import numpy as np
from beartype.vale import Is

from ls_bayesian.common.logging import BaseLogger
from ls_bayesian.optimization.components.globalization.generic import (
    GlobalizationStrategy,
    StepOutcome,
    StepProposal,
)
from ls_bayesian.optimization.components.truncated_cg import (
    TruncatedCGResult,
    TruncatedCGSettings,
    TruncatedConjugateGradient,
    TruncationReason,
)
from ls_bayesian.optimization.model import (
    InnerProductFunction,
    OptimizationModel,
    VectorFunction,
)
from ls_bayesian.optimization.optimizer import (
    BaseOptimizer,
    IterationCallback,
    RunOutcome,
)


# ==================================================================================================
@dataclass
class NewtonCGSettings:
    r"""Settings for `NewtonCGOptimizer`.

    The field constraints are validated on initialization.

    Attributes:
        maximum_num_iterations (int): Maximum number of outer (Newton) iterations. Defaults to
            `100`; a Newton-type method needs far fewer iterations than a quasi-Newton method.
        gradient_norm_tolerance (Real): Convergence tolerance on the gradient norm, evaluated in
            the optimizer's inner-product space. Defaults to `1e-6`, a typical convergence
            tolerance for double-precision optimization.
        maximum_forcing_term (Real): Upper bound $\eta_\mathrm{max}$ of the relative residual
            tolerance of the inner CG solve. Defaults to `0.5`, the bound for which the
            forcing sequence
            $\eta_k = \min\{\eta_\mathrm{max}, \sqrt{\|\mathbf{g}_k\| / \|\mathbf{g}_0\|}\}$
            gives superlinear convergence (Nocedal & Wright, "Numerical Optimization", 2006,
            Sec. 7.1). The gradient norm is taken relative to the one at the start of the run, so
            the sequence does not depend on the scale of the objective (as in hIPPYlib, Villa,
            Petra & Ghattas, 2021); with the absolute norm the cap $\eta_\mathrm{max}$ would
            apply for the whole run whenever $\|\mathbf{g}\|$ is large.
        minimum_forcing_term (Real): Lower bound of the relative residual tolerance. Defaults to
            `1e-6`: below this, CG would chase the noise of a Hessian-vector product that is
            evaluated with a single-precision forward model.
        cg_settings (TruncatedCGSettings): Settings of the inner CG solve.
        minimum_predicted_reduction (Real | None): Early stopping: the run stops, and counts as
            converged, when the quadratic model predicts a decrease of the loss smaller than this
            for the (inexact) Newton step $\mathbf{p}$, namely
            $-(\mathbf{g}, \mathbf{p}) - \frac{1}{2}(\mathbf{p}, \mathbf{H}\mathbf{p})$. It is
            meant for losses whose evaluation noise (e.g. a
            single-precision forward model) is larger than the decrease that is still worth
            having: below the noise, steps are accepted or rejected by chance and further
            iterations only cost Hessian-vector products. The predicted decrease can exceed the
            attainable one (a Gauss-Newton model may underestimate the curvature), so the value
            should be calibrated on the debug log of a run. With a trust region, a step that ended
            at the boundary does not trigger the stop, as its predicted decrease reflects the
            radius. Defaults to `None`: no early stopping.
    """

    maximum_num_iterations: Annotated[int, Is[lambda x: x > 0]] = 100
    gradient_norm_tolerance: Annotated[Real, Is[lambda x: x > 0]] = 1e-6
    maximum_forcing_term: Annotated[Real, Is[lambda x: 0 < x < 1]] = 0.5
    minimum_forcing_term: Annotated[Real, Is[lambda x: 0 < x < 1]] = 1e-6
    cg_settings: TruncatedCGSettings = field(default_factory=TruncatedCGSettings)
    minimum_predicted_reduction: Annotated[Real, Is[lambda x: x > 0]] | None = None

    def __post_init__(self) -> None:
        if self.minimum_forcing_term > self.maximum_forcing_term:
            raise ValueError(
                f"minimum_forcing_term ({self.minimum_forcing_term}) must not exceed "
                f"maximum_forcing_term ({self.maximum_forcing_term})."
            )


# ==================================================================================================
class NewtonCGOptimizer(BaseOptimizer):
    r"""Truncated Newton method (Newton-CG) in an arbitrary inner-product space.

    In every iteration the Newton system $\mathbf{H}_k\mathbf{p} = -\mathbf{g}_k$ is solved
    approximately by
    [`TruncatedConjugateGradient`][ls_bayesian.optimization.components.truncated_cg.TruncatedConjugateGradient]
    with the relative tolerance
    $\eta_k = \min\{\eta_\mathrm{max}, \sqrt{\|\mathbf{g}_k\| / \|\mathbf{g}_0\|}\}$ (clipped from
    below), using only Hessian-vector products from
    `model.evaluate_hessian_vector_product`. The step is then made safe by the injected
    [`GlobalizationStrategy`][ls_bayesian.optimization.components.globalization.generic.GlobalizationStrategy],
    a line search or a trust region. Either way the loss itself decides which steps are taken, so
    the Hessian may be a Gauss-Newton approximation. If the CG direction is not a descent
    direction in floating point, the steepest-descent direction $-\mathbf{g}_k$ is used instead.

    As described in [`OptimizationModel`][ls_bayesian.optimization.model.OptimizationModel], the
    gradient and the Hessian-vector product must be Riesz representers under the model's inner
    product. In a Cameron-Martin space the prior is the identity part of the Hessian, which is
    what makes CG converge in few iterations: it only has to resolve the data-dominated
    directions.

    If the globalization strategy fails (no acceptable line-search step, or too many consecutive
    trust-region rejections), the run terminates gracefully with the last accepted iterate and
    `success=False`. A rejected trust-region step is not reported to the iteration callback.
    """

    # ----------------------------------------------------------------------------------------------
    def __init__(
        self,
        settings: NewtonCGSettings,
        globalization: GlobalizationStrategy,
        logger: BaseLogger | None = None,
    ) -> None:
        """Initialize the optimizer.

        Args:
            settings (NewtonCGSettings): Settings for the optimizer.
            globalization (GlobalizationStrategy): How a Newton step is accepted, shortened or
                rejected, e.g. `LineSearchGlobalization` or `TrustRegionGlobalization`.
            logger (BaseLogger | None, optional): Logger for iteration-by-iteration progress
                reports. Defaults to `None`.
        """
        super().__init__(logger=logger)
        self._settings = settings
        self._globalization = globalization
        self._conjugate_gradient = TruncatedConjugateGradient(settings.cg_settings)

    # ----------------------------------------------------------------------------------------------
    @override
    def _run_impl(
        self,
        initial_guess: np.ndarray[tuple[int], np.dtype[np.float64]],
        model: OptimizationModel,
        callback: IterationCallback,
    ) -> RunOutcome:
        """Run the outer iteration: truncated CG for the direction, then the globalization strategy
        for the step, until convergence, `maximum_num_iterations`, early stopping, or a failure of
        the globalization. In the last case the last accepted iterate is returned and the failed
        iteration is not reported to `callback`.
        """
        inner_product = model.evaluate_inner_product
        globalization = self._globalization
        globalization.reset()

        current_point = initial_guess.copy()
        current_loss = model.evaluate_cost(current_point)
        current_gradient = model.evaluate_gradient(current_point)
        gradient_norm = model.evaluate_norm(current_gradient)
        initial_gradient_norm = gradient_norm

        iteration = 0
        total_cg_iterations = 0
        converged = gradient_norm <= self._settings.gradient_norm_tolerance
        termination: tuple[bool, str] | None = None  # (success, message) of an early exit
        predicted_reduction = math.nan
        minimum_predicted_reduction = self._settings.minimum_predicted_reduction
        needs_predicted_reduction = (
            globalization.requires_predicted_reduction or minimum_predicted_reduction is not None
        )

        while not converged and iteration < self._settings.maximum_num_iterations:
            hessian_action = functools.partial(model.evaluate_hessian_vector_product, current_point)
            cg_result = self._conjugate_gradient.solve(
                hessian_action,
                current_gradient,
                inner_product,
                self._forcing_term(gradient_norm, initial_gradient_norm),
                globalization.trust_region_radius,
            )
            total_cg_iterations += cg_result.num_iterations
            reached_boundary = cg_result.reason is TruncationReason.TRUST_REGION_BOUNDARY

            search_direction = cg_result.direction
            residual = cg_result.residual
            if inner_product(current_gradient, search_direction) >= 0.0:
                search_direction = -current_gradient
                residual = None

            if needs_predicted_reduction:
                predicted_reduction = self._predicted_reduction(
                    current_gradient, search_direction, residual, hessian_action, inner_product
                )
            if (
                minimum_predicted_reduction is not None
                and predicted_reduction < minimum_predicted_reduction
                and not reached_boundary
            ):
                termination = (
                    True,
                    f"Stopped early: the predicted decrease {predicted_reduction:.3e} is below "
                    f"{minimum_predicted_reduction:.3e} (gradient norm {gradient_norm:.3e}, "
                    f"{total_cg_iterations} CG iterations in total).",
                )
                break

            step_result = globalization.take_step(
                StepProposal(
                    model=model,
                    current_point=current_point,
                    current_loss=current_loss,
                    current_gradient=current_gradient,
                    search_direction=search_direction,
                    predicted_reduction=predicted_reduction,
                    reached_boundary=reached_boundary,
                )
            )
            if step_result.outcome is not StepOutcome.ACCEPTED:
                self._log_debug_iteration_detail(iteration + 1, step_result.detail, cg_result)
                if step_result.outcome is StepOutcome.FAILED:
                    termination = (
                        False,
                        f"{globalization.name} failed after {iteration} iterations (gradient norm "
                        f"{gradient_norm:.3e}); returning the last accepted iterate.",
                    )
                    break
                continue

            current_point = step_result.next_point
            current_loss = step_result.next_loss
            current_gradient = step_result.next_gradient
            gradient_norm = model.evaluate_norm(current_gradient)
            iteration += 1
            self._log_debug_iteration_detail(iteration, step_result.detail, cg_result)
            callback(current_loss, gradient_norm)
            converged = gradient_norm <= self._settings.gradient_norm_tolerance

        if termination is None:
            if converged:
                termination = (
                    True,
                    f"Converged: gradient norm {gradient_norm:.3e} <= tolerance "
                    f"{self._settings.gradient_norm_tolerance:.3e} "
                    f"({total_cg_iterations} CG iterations in total).",
                )
            else:
                termination = (
                    False,
                    f"Did not converge within {self._settings.maximum_num_iterations} iterations "
                    f"({total_cg_iterations} CG iterations in total).",
                )
        success, status_message = termination
        return RunOutcome(current_point, iteration, success, status_message)

    # ----------------------------------------------------------------------------------------------
    def _forcing_term(self, gradient_norm: float, initial_gradient_norm: float) -> float:
        r"""Relative residual tolerance $\eta_k$ of the inner solve.

        Args:
            gradient_norm (float): Norm of the current gradient, $\|\mathbf{g}_k\|$.
            initial_gradient_norm (float): Norm of the gradient at the start of the run,
                $\|\mathbf{g}_0\|$.
        """
        relative_gradient_norm = gradient_norm / initial_gradient_norm
        forcing_term = min(
            float(self._settings.maximum_forcing_term), math.sqrt(relative_gradient_norm)
        )
        return max(forcing_term, float(self._settings.minimum_forcing_term))

    # ----------------------------------------------------------------------------------------------
    @staticmethod
    def _predicted_reduction(
        gradient: np.ndarray[tuple[int], np.dtype[np.float64]],
        direction: np.ndarray[tuple[int], np.dtype[np.float64]],
        residual: np.ndarray[tuple[int], np.dtype[np.float64]] | None,
        hessian_action: VectorFunction,
        inner_product: InnerProductFunction,
    ) -> float:
        r"""Decrease $-\{(\mathbf{g}, \mathbf{p}) + \frac{1}{2}(\mathbf{p}, \mathbf{H}\mathbf{p})\}$
        of the quadratic model for the step $\mathbf{p}$.

        With the CG residual $\mathbf{r} = \mathbf{H}\mathbf{p} + \mathbf{g}$ this needs no
        Hessian-vector product; without it (steepest-descent fallback) it needs one.
        """
        if residual is None:
            model_value = inner_product(gradient, direction) + 0.5 * inner_product(
                direction, hessian_action(direction)
            )
        else:
            model_value = 0.5 * (
                inner_product(gradient, direction) + inner_product(direction, residual)
            )
        return -model_value

    # ----------------------------------------------------------------------------------------------
    def _log_debug_iteration_detail(
        self, iteration: int, detail: str, cg_result: TruncatedCGResult
    ) -> None:
        """Log the globalization detail and the inner solve of one iteration, if a logger is
        attached."""
        if self._logger is not None:
            self._logger.debug(
                f"Iteration {iteration}: {detail}, "
                f"{cg_result.num_iterations} CG iterations ({cg_result.reason.name.lower()}), "
                f"CG residual norm {cg_result.residual_norm:.3e}."
            )
