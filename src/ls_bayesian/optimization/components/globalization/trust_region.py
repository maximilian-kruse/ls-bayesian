r"""Globalization of a step by a Steihaug-Toint trust region.

The step is computed within a radius and judged by the ratio of actual to predicted reduction of
the loss; the radius adapts to the ratio. Needs an optimizer that can restrict the computation of
its step to a radius, e.g. `NewtonCGOptimizer`.

Classes:
    TrustRegionSettings: Settings of `TrustRegionGlobalization`.
    TrustRegionGlobalization: Steihaug-Toint trust region with a ratio test.
"""

import math
from dataclasses import dataclass
from numbers import Real
from typing import Annotated, override

from beartype.vale import Is

from ls_bayesian.optimization.components.globalization.generic import (
    GlobalizationResult,
    GlobalizationStrategy,
    StepOutcome,
    StepProposal,
)


# ==================================================================================================
@dataclass
class TrustRegionSettings:
    r"""Settings of `TrustRegionGlobalization`.

    The inner CG solve is restricted to $\|\mathbf{p}\| \le \Delta$ (Steihaug-Toint). With the
    quadratic model's predicted reduction, the ratio of actual to predicted reduction $\rho$
    decides the step and the radius (Nocedal & Wright, "Numerical Optimization", 2006,
    Algorithm 4.1; the thresholds are those of hIPPYlib's `ReducedSpaceNewtonCG`, Villa, Petra &
    Ghattas, 2021): the step is taken if $\rho$ exceeds `acceptance_threshold`, the radius is
    multiplied by `shrink_factor` if $\rho$ is below `shrink_threshold`, and by `expand_factor`
    if $\rho$ is above `expand_threshold` and the CG iteration ended at the boundary.

    Attributes:
        initial_radius (Real | None): Initial radius $\Delta_0$ in the optimizer's norm. `None`
            (default) solves the first system without a radius and starts from the norm of that
            step.
        acceptance_threshold (Real): Smallest $\rho$ for which a step is taken. Defaults to
            `0.05`, as in hIPPYlib.
        shrink_threshold (Real): The radius shrinks below this $\rho$. Defaults to `0.25`.
        expand_threshold (Real): The radius grows above this $\rho$, if the step reached the
            boundary. Defaults to `0.75`.
        shrink_factor (Real): Factor the radius is multiplied with when it shrinks. Defaults to
            `0.5`.
        expand_factor (Real): Factor the radius is multiplied with when it grows. Defaults to
            `2.0`.
        maximum_num_consecutive_rejections (int): The run stops after this many rejected steps in
            a row, as the radius has then shrunk by `shrink_factor` to this power. Defaults to
            `20`, a factor of about 1e-6 with the default `shrink_factor`.
    """

    initial_radius: Annotated[Real, Is[lambda x: x > 0]] | None = None
    acceptance_threshold: Annotated[Real, Is[lambda x: 0 <= x < 0.25]] = 0.05
    shrink_threshold: Annotated[Real, Is[lambda x: 0 < x < 1]] = 0.25
    expand_threshold: Annotated[Real, Is[lambda x: 0 < x < 1]] = 0.75
    shrink_factor: Annotated[Real, Is[lambda x: 0 < x < 1]] = 0.5
    expand_factor: Annotated[Real, Is[lambda x: x > 1]] = 2.0
    maximum_num_consecutive_rejections: Annotated[int, Is[lambda x: x > 0]] = 20

    def __post_init__(self) -> None:
        if self.acceptance_threshold > self.shrink_threshold:
            raise ValueError(
                f"acceptance_threshold ({self.acceptance_threshold}) must not exceed "
                f"shrink_threshold ({self.shrink_threshold})."
            )
        if self.shrink_threshold >= self.expand_threshold:
            raise ValueError(
                f"shrink_threshold ({self.shrink_threshold}) must be smaller than "
                f"expand_threshold ({self.expand_threshold})."
            )


# ==================================================================================================
class TrustRegionGlobalization(GlobalizationStrategy):
    r"""Globalization by a Steihaug-Toint trust region with a ratio test.

    The inner CG solve is restricted to the current radius (`trust_region_radius`), and the full
    step is judged by the ratio $\rho$ of actual to predicted reduction, see
    `TrustRegionSettings`. A rejected step is reported to the optimizer, which proposes a new one
    in the shrunken region. The strategy fails after
    `maximum_num_consecutive_rejections` rejections in a row.

    Attributes:
        name (str): `"Trust region"`.
        requires_predicted_reduction (bool): Always `True`.
    """

    name = "Trust region"
    requires_predicted_reduction = True

    # ----------------------------------------------------------------------------------------------
    def __init__(self, settings: TrustRegionSettings | None = None) -> None:
        """Initialize the strategy.

        Args:
            settings (TrustRegionSettings | None, optional): Settings of the trust region.
                Defaults to `None`, which uses the defaults of `TrustRegionSettings`.
        """
        self._settings = TrustRegionSettings() if settings is None else settings
        self._radius: float | None = None
        self._num_rejections = 0
        self.reset()

    # ----------------------------------------------------------------------------------------------
    @property
    @override
    def trust_region_radius(self) -> float | None:
        return self._radius

    # ----------------------------------------------------------------------------------------------
    @override
    def reset(self) -> None:
        initial_radius = self._settings.initial_radius
        self._radius = None if initial_radius is None else float(initial_radius)
        self._num_rejections = 0

    # ----------------------------------------------------------------------------------------------
    @override
    def take_step(self, step: StepProposal) -> GlobalizationResult:
        next_point = step.current_point + step.search_direction
        next_loss = step.model.evaluate_cost(next_point)
        ratio = (
            (step.current_loss - next_loss) / step.predicted_reduction
            if step.predicted_reduction > 0.0
            else -math.inf
        )
        step_norm = step.model.evaluate_norm(step.search_direction)
        radius = step_norm if self._radius is None else self._radius
        self._radius = self._updated_radius(radius, ratio, step.reached_boundary)
        accepted = ratio > self._settings.acceptance_threshold
        detail = (
            f"step norm {step_norm:.3e}, predicted decrease {step.predicted_reduction:.3e}, "
            f"ratio {ratio:.3e}, new radius {self._radius:.3e}, "
            f"step {'accepted' if accepted else 'rejected'}"
        )
        if accepted:
            self._num_rejections = 0
            return GlobalizationResult(
                StepOutcome.ACCEPTED,
                detail,
                next_point=next_point,
                next_loss=next_loss,
                next_gradient=step.model.evaluate_gradient(next_point),
            )
        self._num_rejections += 1
        failed = self._num_rejections >= self._settings.maximum_num_consecutive_rejections
        return GlobalizationResult(StepOutcome.FAILED if failed else StepOutcome.REJECTED, detail)

    # ----------------------------------------------------------------------------------------------
    def _updated_radius(self, radius: float, ratio: float, reached_boundary: bool) -> float:
        r"""Radius of the next trust region.

        Args:
            radius (float): Radius $\Delta_k$ of the step just tried.
            ratio (float): Ratio $\rho$ of actual to predicted reduction of that step.
            reached_boundary (bool): Whether the CG iteration of the step ended at the boundary.
        """
        if ratio < self._settings.shrink_threshold:
            return radius * float(self._settings.shrink_factor)
        if ratio > self._settings.expand_threshold and reached_boundary:
            return radius * float(self._settings.expand_factor)
        return radius
