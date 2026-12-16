"""Constants, setup objects and pure helper functions for the `optimization` tests.

This is a regular module, imported by test modules and `conftest.py` files alike. Fixtures live in
the `conftest.py` files, everything that is imported by name lives here.
"""

from typing import override

import numpy as np

from ls_bayesian.optimization.algorithms.custom_lbfgs import (
    CustomLBFGSOptimizer,
    CustomLBFGSSettings,
)
from ls_bayesian.optimization.algorithms.newton_cg import NewtonCGOptimizer, NewtonCGSettings
from ls_bayesian.optimization.components.cautious_update import (
    CautiousUpdateSettings,
    CautiousUpdateStrategy,
    CorrectionPairAcceptanceStrategy,
)
from ls_bayesian.optimization.components.globalization.generic import (
    GlobalizationStrategy,
    StepSizeGlobalizationStrategy,
)
from ls_bayesian.optimization.components.globalization.line_search import (
    ArmijoBacktrackingLineSearch,
    ArmijoBacktrackingLineSearchSettings,
    LineSearchGlobalization,
    LineSearchProblem,
    LineSearchResult,
    LineSearchStrategy,
    StrongWolfeLineSearch,
    StrongWolfeLineSearchSettings,
)
from ls_bayesian.optimization.components.seed_scaling import (
    BarzilaiBorweinSeedScaling,
    BarzilaiBorweinSeedScalingSettings,
)
from ls_bayesian.optimization.model import OptimizationModel
from ls_bayesian.optimization.optimizer import (
    BaseOptimizer,
    IterationCallback,
    RunOutcome,
)
from tests import notebook_helpers


# ==================================================================================================
def random_spd_matrix(rng: np.random.Generator, dim: int) -> np.ndarray:
    factor = rng.random((dim, dim))
    return factor @ factor.T + dim * np.eye(dim)


# ==================================================================================================
def armijo_globalization() -> LineSearchGlobalization:
    return LineSearchGlobalization(
        ArmijoBacktrackingLineSearch(ArmijoBacktrackingLineSearchSettings())
    )


# --------------------------------------------------------------------------------------------------
def strong_wolfe_globalization() -> LineSearchGlobalization:
    return LineSearchGlobalization(StrongWolfeLineSearch(StrongWolfeLineSearchSettings()))


# --------------------------------------------------------------------------------------------------
def custom_lbfgs_optimizer(
    globalization: StepSizeGlobalizationStrategy,
    settings: CustomLBFGSSettings | None = None,
    acceptance_strategy: CorrectionPairAcceptanceStrategy | None = None,
) -> CustomLBFGSOptimizer:
    """L-BFGS with cautious updating and Barzilai-Borwein seed scaling, unless overridden."""
    return CustomLBFGSOptimizer(
        settings or CustomLBFGSSettings(),
        globalization,
        acceptance_strategy or CautiousUpdateStrategy(CautiousUpdateSettings()),
        BarzilaiBorweinSeedScaling(BarzilaiBorweinSeedScalingSettings()),
    )


# --------------------------------------------------------------------------------------------------
def newton_cg_optimizer(
    globalization: GlobalizationStrategy, settings: NewtonCGSettings | None = None
) -> NewtonCGOptimizer:
    """Newton-CG with a tight gradient tolerance, unless `settings` are given."""
    return NewtonCGOptimizer(
        settings or NewtonCGSettings(gradient_norm_tolerance=1e-8), globalization
    )


# ==================================================================================================
class ZeroModel(OptimizationModel):
    """Trivial model: constant zero loss and gradient, no Hessian-vector product support,
    standard Euclidean inner product. Exercises `BaseOptimizer.run()`'s validation and
    orchestration in isolation from any real objective."""

    @override
    def evaluate_cost(self, parameter_vector: np.ndarray) -> float:
        return 0.0

    @override
    def evaluate_gradient(self, parameter_vector: np.ndarray) -> np.ndarray:
        return np.zeros_like(parameter_vector)

    @override
    def evaluate_hessian_vector_product(
        self, parameter_vector: np.ndarray, direction_vector: np.ndarray
    ) -> np.ndarray:
        raise NotImplementedError

    @override
    def evaluate_inner_product(self, first_vector: np.ndarray, second_vector: np.ndarray) -> float:
        return float(np.dot(first_vector, second_vector))


# ==================================================================================================
class LinearModel(OptimizationModel):
    r"""Linear objective $I(m) = c^T m$, standard Euclidean inner product.

    The gradient $c$ is constant, so the gradient difference between any two iterates is exactly
    zero: used to engineer a correction pair with exactly zero curvature $(s, y) = 0$, to exercise
    `CustomLBFGSOptimizer`'s handling of a non-positive-curvature pair accepted by a permissive
    acceptance strategy.
    """

    def __init__(self, gradient_value: np.ndarray) -> None:
        self.gradient_value = gradient_value

    @override
    def evaluate_cost(self, parameter_vector: np.ndarray) -> float:
        return float(np.dot(self.gradient_value, parameter_vector))

    @override
    def evaluate_gradient(self, parameter_vector: np.ndarray) -> np.ndarray:
        return self.gradient_value

    @override
    def evaluate_hessian_vector_product(
        self, parameter_vector: np.ndarray, direction_vector: np.ndarray
    ) -> np.ndarray:
        return np.zeros_like(direction_vector)

    @override
    def evaluate_inner_product(self, first_vector: np.ndarray, second_vector: np.ndarray) -> float:
        return float(np.dot(first_vector, second_vector))


# ==================================================================================================
class FailingAfterLineSearch(LineSearchStrategy):
    """Delegates to `line_search` for the first `num_successful_calls` calls, then reports failure
    (`success=False`, as a real line search does when it finds no acceptable step) on every
    further call. Emulates a line search hitting the numerical floor mid-run."""

    def __init__(self, line_search: LineSearchStrategy, num_successful_calls: int) -> None:
        self._line_search = line_search
        self._num_successful_calls = num_successful_calls
        self._num_calls = 0

    @override
    def find_step_size(self, problem: LineSearchProblem) -> LineSearchResult:
        self._num_calls += 1
        if self._num_calls > self._num_successful_calls:
            return problem.create_failed_result()
        return self._line_search.find_step_size(problem)


# ==================================================================================================
class QuadraticModel(OptimizationModel):
    r"""Quadratic bowl $\frac{1}{2}(m-m^*)^T A (m-m^*)$ with known minimizer $m^*$ and constant
    Hessian $A$.

    `evaluate_gradient`/`evaluate_hessian_vector_product` return the Riesz representer under the
    (possibly weighted) inner product `inner_product_matrix` (defaults to the identity, i.e. the
    standard Euclidean inner product): with weight $W$, the representer of the Euclidean gradient
    $A(m-m^*)$ is $W^{-1}A(m-m^*)$. In particular, `inner_product_matrix=A` yields the trivial
    representer $m - m^*$, used to emulate a Cameron-Martin-like geometry in tests.
    """

    def __init__(
        self,
        matrix: np.ndarray,
        minimizer: np.ndarray,
        inner_product_matrix: np.ndarray | None = None,
    ) -> None:
        self.matrix = matrix
        self.minimizer = minimizer
        self.inner_product_matrix = (
            np.eye(matrix.shape[0]) if inner_product_matrix is None else inner_product_matrix
        )

    @override
    def evaluate_cost(self, parameter_vector: np.ndarray) -> float:
        difference_vector = parameter_vector - self.minimizer
        return float(0.5 * difference_vector @ self.matrix @ difference_vector)

    @override
    def evaluate_gradient(self, parameter_vector: np.ndarray) -> np.ndarray:
        euclidean_gradient = self.matrix @ (parameter_vector - self.minimizer)
        return np.linalg.solve(self.inner_product_matrix, euclidean_gradient)

    @override
    def evaluate_hessian_vector_product(
        self, parameter_vector: np.ndarray, direction_vector: np.ndarray
    ) -> np.ndarray:
        return np.linalg.solve(self.inner_product_matrix, self.matrix @ direction_vector)

    @override
    def evaluate_inner_product(self, first_vector: np.ndarray, second_vector: np.ndarray) -> float:
        return float(first_vector @ self.inner_product_matrix @ second_vector)

    def distance_bound(self, gradient_norm_tolerance: float) -> float:
        r"""Bound on $\|m - m^*\|_2$ at any point whose gradient has norm
        $\le$ `gradient_norm_tolerance` in the model's inner product $W$.

        With $e = m - m^*$ and the representer $W^{-1}Ae$, the squared gradient norm is
        $e^T A W^{-1} A e \ge \lambda_{\min}(A W^{-1} A)\|e\|_2^2$.
        """
        weighted_square = self.matrix @ np.linalg.solve(self.inner_product_matrix, self.matrix)
        smallest_eigenvalue = np.linalg.eigvalsh(0.5 * (weighted_square + weighted_square.T))[0]
        return float(gradient_norm_tolerance / np.sqrt(smallest_eigenvalue))


# ==================================================================================================
def random_quadratic_model(
    seed: int, dim: int, *, hessian_inner_product: bool = False
) -> QuadraticModel:
    """Quadratic bowl with a random SPD Hessian and a random minimizer, both drawn from
    `np.random.default_rng(seed)`. With `hessian_inner_product`, the inner product is the Hessian
    itself (a Cameron-Martin-like geometry)."""
    rng = np.random.default_rng(seed)
    matrix = random_spd_matrix(rng, dim)
    minimizer = rng.random(dim)
    return QuadraticModel(
        matrix, minimizer, inner_product_matrix=matrix if hessian_inner_product else None
    )


# ==================================================================================================
class DeceptiveLossModel(QuadraticModel):
    """Quadratic model whose gradient and Hessian promise a decrease along the Newton direction
    that the loss $-\\|m\\|^2$ never delivers, so every globalization has to fail."""

    @override
    def evaluate_cost(self, parameter_vector: np.ndarray) -> float:
        return float(-np.sum(parameter_vector**2))


# ==================================================================================================
# Smallest eigenvalue of the Hessian of the 4-dimensional Rosenbrock function at its minimizer
# (1, 1, 1, 1), rounded down (0.4929...).
ROSENBROCK_MINIMUM_CURVATURE = 0.49


def rosenbrock_distance_bound(gradient_norm_tolerance: float) -> float:
    r"""Bound on the distance to the minimizer (1, 1, 1, 1) of the 4-dimensional Rosenbrock
    function at a point with Euclidean gradient norm `gradient_norm_tolerance`.

    From the local quadratic model at the minimizer, $\|e\| \le \|g\| / \lambda_{\min}$. The
    achieved errors of the optimizers are at least 30 times smaller, so the higher-order terms
    are covered.
    """
    return gradient_norm_tolerance / ROSENBROCK_MINIMUM_CURVATURE


# ==================================================================================================
class RosenbrockModel(OptimizationModel):
    """Standard n-dimensional Rosenbrock function, non-convex, minimizer at all-ones, standard
    Euclidean inner product. No Hessian-vector product support."""

    @override
    def evaluate_cost(self, parameter_vector: np.ndarray) -> float:
        x = parameter_vector[:-1]
        y = parameter_vector[1:]
        return float(np.sum(100.0 * (y - x**2) ** 2 + (1.0 - x) ** 2))

    @override
    def evaluate_gradient(self, parameter_vector: np.ndarray) -> np.ndarray:
        gradient = np.zeros_like(parameter_vector)
        x = parameter_vector[:-1]
        y = parameter_vector[1:]
        gradient[:-1] += -400.0 * x * (y - x**2) - 2.0 * (1.0 - x)
        gradient[1:] += 200.0 * (y - x**2)
        return gradient

    @override
    def evaluate_hessian_vector_product(
        self, parameter_vector: np.ndarray, direction_vector: np.ndarray
    ) -> np.ndarray:
        raise NotImplementedError

    @override
    def evaluate_inner_product(self, first_vector: np.ndarray, second_vector: np.ndarray) -> float:
        return float(np.dot(first_vector, second_vector))


# ==================================================================================================
class WeightedInnerProductModel(OptimizationModel):
    """Model exposing only a weighted inner product $(u, v)_W = u^T W v$, for isolating
    `OptimizationModel.evaluate_norm`'s wiring to `evaluate_inner_product` from any concrete
    objective or Hessian-vector product."""

    def __init__(self, weight_matrix: np.ndarray) -> None:
        self.weight_matrix = weight_matrix

    @override
    def evaluate_cost(self, parameter_vector: np.ndarray) -> float:
        raise NotImplementedError

    @override
    def evaluate_gradient(self, parameter_vector: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    @override
    def evaluate_hessian_vector_product(
        self, parameter_vector: np.ndarray, direction_vector: np.ndarray
    ) -> np.ndarray:
        raise NotImplementedError

    @override
    def evaluate_inner_product(self, first_vector: np.ndarray, second_vector: np.ndarray) -> float:
        return float(first_vector @ self.weight_matrix @ second_vector)


# ==================================================================================================
class ConstantInnerProductModel(OptimizationModel):
    """Model whose `evaluate_inner_product` returns a fixed value regardless of its arguments, for
    exercising `OptimizationModel.evaluate_norm`'s round-off guard at precise, hand-picked squared
    norms rather than ones incidentally produced by a real inner product."""

    def __init__(self, inner_product_value: float) -> None:
        self.inner_product_value = inner_product_value

    @override
    def evaluate_cost(self, parameter_vector: np.ndarray) -> float:
        raise NotImplementedError

    @override
    def evaluate_gradient(self, parameter_vector: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    @override
    def evaluate_hessian_vector_product(
        self, parameter_vector: np.ndarray, direction_vector: np.ndarray
    ) -> np.ndarray:
        raise NotImplementedError

    @override
    def evaluate_inner_product(self, first_vector: np.ndarray, second_vector: np.ndarray) -> float:
        return self.inner_product_value


# ==================================================================================================
class GradientRecordingModel(QuadraticModel):
    """Quadratic model that records the points `evaluate_gradient` is called at."""

    def __init__(self, matrix: np.ndarray, minimizer: np.ndarray) -> None:
        super().__init__(matrix, minimizer)
        self.gradient_points: list[np.ndarray] = []

    @override
    def evaluate_gradient(self, parameter_vector: np.ndarray) -> np.ndarray:
        self.gradient_points.append(parameter_vector.copy())
        return super().evaluate_gradient(parameter_vector)

    @property
    def num_distinct_gradient_points(self) -> int:
        """Number of different points the gradient was evaluated at."""
        return len({point.tobytes() for point in self.gradient_points})


# ==================================================================================================
class FakeOptimizer(BaseOptimizer):
    """Deterministic double for testing `BaseOptimizer.run()`'s orchestration in isolation from
    any real backend: performs a fixed number of gradient-descent-like steps, calling `callback`
    once per step."""

    def __init__(
        self, num_iterations: int = 2, step_size: float = 0.1, logger=None, success: bool = True
    ) -> None:
        super().__init__(logger=logger)
        self.num_iterations = num_iterations
        self.success = success
        self.step_size = step_size

    @override
    def _run_impl(
        self,
        initial_guess: np.ndarray,
        model: OptimizationModel,
        callback: IterationCallback,
    ) -> RunOutcome:
        point = initial_guess.copy()
        for _ in range(self.num_iterations):
            loss = model.evaluate_cost(point)
            gradient = model.evaluate_gradient(point)
            gradient_norm = model.evaluate_norm(gradient)
            point = point - self.step_size * gradient
            callback(loss, gradient_norm)
        return RunOutcome(point, self.num_iterations, self.success, "fake optimizer finished")


# ==================================================================================================
OPTIMIZATION_EXAMPLES_DIR = notebook_helpers.REPO_ROOT / "examples" / "optimization"
SCIPY_LBFGS_NOTEBOOK = OPTIMIZATION_EXAMPLES_DIR / "scipy_lbfgsb.ipynb"
CUSTOM_LBFGS_NOTEBOOK = OPTIMIZATION_EXAMPLES_DIR / "custom_lbfgs.ipynb"
NEWTON_CG_NOTEBOOK = OPTIMIZATION_EXAMPLES_DIR / "newton_cg.ipynb"
NOTEBOOK_EXECUTION_TIMEOUT_SECONDS = 120
