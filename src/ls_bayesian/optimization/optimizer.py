"""Template-method driver for gradient-based optimization backends.

Classes:
    OptimizationResult: Outcome of an optimization run, backend-agnostic.
    RunOutcome: What a backend's `_run_impl` returns: final iterate and how the run ended.
    OptimizationHistory: Records loss and gradient-norm values as an optimization progresses.
    BaseOptimizer: ABC template-method driver for optimization backends.
"""

import time
from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from ls_bayesian.common.logging import BaseLogger
from ls_bayesian.optimization.model import OptimizationModel

# Invoked once per accepted iteration as callback(loss, gradient_norm); `BaseOptimizer.run` binds
# it to a closure that records both values into the run's `OptimizationHistory` and logs the
# iteration. `_run_impl` implementations must pass values already computed as part of the
# iteration, not re-evaluate the model for this purpose.
type IterationCallback = Callable[[float, float], None]

# Layout of the progress table: iteration, elapsed time, loss and gradient norm. The columns are
# wide enough for the longest header ("Grad. norm") and for numbers in scientific notation
# (e.g. "1.234568e+00").
_HEADER_FORMAT = "{:>10} {:>12} {:>14} {:>14}"
_ROW_FORMAT = "{:>10d} {:>12.3f} {:>14.6e} {:>14.6e}"


# ==================================================================================================
@dataclass
class OptimizationResult:
    """Outcome of an optimization run.

    Attributes:
        result (np.ndarray[tuple[int], np.dtype[np.float64]]): Minimizer found, or the best
            iterate if the run did not converge.
        loss_history (np.ndarray[tuple[int], np.dtype[np.float64]]): Loss value at every accepted
            iterate, in iteration order (one value per iteration, not per internal model
            evaluation, e.g. line-search trials are not included).
        gradient_norm_history (np.ndarray[tuple[int], np.dtype[np.float64]]): Norm of the
            gradient at every accepted iterate, in iteration order, evaluated via the model's
            `evaluate_norm`.
        num_iterations (int): Number of iterations performed by the backend.
        success (bool): Whether the backend reports convergence.
        status_message (str): Human-readable termination message from the backend.
    """

    result: np.ndarray[tuple[int], np.dtype[np.float64]]
    loss_history: np.ndarray[tuple[int], np.dtype[np.float64]]
    gradient_norm_history: np.ndarray[tuple[int], np.dtype[np.float64]]
    num_iterations: int
    success: bool
    status_message: str


# ==================================================================================================
@dataclass(frozen=True)
class RunOutcome:
    """What `BaseOptimizer._run_impl` returns: the final iterate and how the run ended.

    `BaseOptimizer.run` adds the recorded histories to form the
    [`OptimizationResult`][ls_bayesian.optimization.optimizer.OptimizationResult].

    Attributes:
        final_point (np.ndarray[tuple[int], np.dtype[np.float64]]): Minimizer found, or the last
            accepted iterate if the run did not converge.
        num_iterations (int): Number of accepted iterations.
        success (bool): Whether the run converged.
        status_message (str): Human-readable termination message.
    """

    final_point: np.ndarray[tuple[int], np.dtype[np.float64]]
    num_iterations: int
    success: bool
    status_message: str


# ==================================================================================================
class OptimizationHistory:
    """Records loss and gradient-norm values evaluated during an optimization run.

    Values are appended in the order they are recorded. The class does not compute anything and
    does not know when it is called from; callers (the optimization driver, via the
    per-iteration `IterationCallback`) decide what to record and when. This mirrors
    [`EvaluationCache`][ls_bayesian.posterior.cache.EvaluationCache]'s design: recording is an
    explicit, single-purpose side effect isolated in its own component, rather than a hidden
    mutation of the driver's own state.

    Methods:
        record_loss: Append a loss value.
        record_gradient_norm: Append a gradient-norm value.

    Attributes:
        loss_history (np.ndarray[tuple[int], np.dtype[np.float64]]): Recorded loss values, in call
            order.
        gradient_norm_history (np.ndarray[tuple[int], np.dtype[np.float64]]): Recorded
            gradient-norm values, in call order.
    """

    # ----------------------------------------------------------------------------------------------
    def __init__(self) -> None:
        """Initialize an empty history."""
        self._loss_values: list[float] = []
        self._gradient_norm_values: list[float] = []

    # ----------------------------------------------------------------------------------------------
    def record_loss(self, value: float) -> None:
        """Append a loss value.

        Args:
            value (float): Loss value to record.
        """
        self._loss_values.append(value)

    # ----------------------------------------------------------------------------------------------
    def record_gradient_norm(self, value: float) -> None:
        """Append a gradient-norm value.

        Args:
            value (float): Gradient-norm value to record.
        """
        self._gradient_norm_values.append(value)

    # ----------------------------------------------------------------------------------------------
    @property
    def loss_history(self) -> np.ndarray[tuple[int], np.dtype[np.float64]]:
        """Return the recorded loss values, in call order, as a new array."""
        return np.array(self._loss_values, dtype=np.float64)

    # ----------------------------------------------------------------------------------------------
    @property
    def gradient_norm_history(self) -> np.ndarray[tuple[int], np.dtype[np.float64]]:
        """Return the recorded gradient-norm values, in call order, as a new array."""
        return np.array(self._gradient_norm_values, dtype=np.float64)


# ==================================================================================================
class BaseOptimizer(ABC):
    """ABC template-method driver for gradient-based optimization backends.

    Subclasses implement [`_run_impl`][ls_bayesian.optimization.optimizer.BaseOptimizer._run_impl],
    the actual minimization, returning a
    [`RunOutcome`][ls_bayesian.optimization.optimizer.RunOutcome]. This base class owns everything
    that is common across backends: input validation, recording of the loss and gradient-norm
    histories into the
    [`OptimizationResult`][ls_bayesian.optimization.optimizer.OptimizationResult], and the optional
    reporting to a [`BaseLogger`][ls_bayesian.common.logging.BaseLogger] (one row per iteration,
    the final outcome as `info` on convergence and `warning` otherwise). `_run_impl` must call the
    `IterationCallback` it is given exactly once per accepted iteration, with the loss and
    gradient norm at the new iterate (values it already computed, not obtained by evaluating the
    model again).

    Methods:
        run: Run the optimizer from an initial guess.
    """

    # ----------------------------------------------------------------------------------------------
    def __init__(self, logger: BaseLogger | None = None) -> None:
        """Initialize the driver.

        Args:
            logger (BaseLogger | None, optional): Logger for iteration-by-iteration progress
                reports. Nothing is logged if `None`. The caller owns the logger's lifetime
                (construction, closing); the optimizer never constructs its own logger, so the
                same logger can be shared with other components, e.g. a
                [`LogPosterior`][ls_bayesian.posterior.posterior.LogPosterior]. Defaults to `None`.
        """
        self._logger = logger

    # ----------------------------------------------------------------------------------------------
    def run(
        self,
        initial_guess: np.ndarray[tuple[int], np.dtype[np.float64]],
        model: OptimizationModel,
    ) -> OptimizationResult:
        """Run the optimizer from an initial guess.

        Args:
            initial_guess (np.ndarray[tuple[int], np.dtype[np.float64]]): Starting point,
                one-dimensional.
            model (OptimizationModel): Objective to minimize, together with the inner-product
                space its gradient/Hessian-vector product are expressed in.

        Raises:
            ValueError: If `initial_guess` is not one-dimensional or contains non-finite values.

        Returns:
            OptimizationResult: Outcome of the optimization run.
        """
        initial_guess = np.asarray(initial_guess, dtype=np.float64)
        self._validate_initial_guess(initial_guess)

        history = OptimizationHistory()
        start_time = time.monotonic()
        iteration_count = 0
        self._log_header()

        def callback(loss: float, gradient_norm: float) -> None:
            nonlocal iteration_count
            iteration_count += 1
            history.record_loss(loss)
            history.record_gradient_norm(gradient_norm)
            elapsed_time_seconds = time.monotonic() - start_time
            self._log_iteration(iteration_count, elapsed_time_seconds, loss, gradient_norm)

        outcome = self._run_impl(initial_guess, model, callback)
        result = OptimizationResult(
            result=outcome.final_point,
            loss_history=history.loss_history,
            gradient_norm_history=history.gradient_norm_history,
            num_iterations=outcome.num_iterations,
            success=outcome.success,
            status_message=outcome.status_message,
        )
        self._log_final_outcome(result)
        return result

    # ----------------------------------------------------------------------------------------------
    @abstractmethod
    def _run_impl(
        self,
        initial_guess: np.ndarray[tuple[int], np.dtype[np.float64]],
        model: OptimizationModel,
        callback: IterationCallback,
    ) -> RunOutcome:
        """Run the backend-specific minimization.

        Args:
            initial_guess (np.ndarray[tuple[int], np.dtype[np.float64]]): Starting point.
            model (OptimizationModel): Objective to minimize. Evaluating
                `evaluate_cost`/`evaluate_gradient` never records anything by itself.
            callback (IterationCallback): Callback to invoke exactly once per accepted iteration,
                as `callback(loss, gradient_norm)`; records both values into the run's history and
                logs progress.

        Returns:
            RunOutcome: Final iterate and how the run ended.
        """

    # ----------------------------------------------------------------------------------------------
    @staticmethod
    def _validate_initial_guess(
        initial_guess: np.ndarray[tuple[int], np.dtype[np.float64]],
    ) -> None:
        """Raise if `initial_guess` is not one-dimensional and finite."""
        if initial_guess.ndim != 1:
            raise ValueError(
                f"initial_guess must be one-dimensional, got shape {initial_guess.shape}."
            )
        if not np.all(np.isfinite(initial_guess)):
            raise ValueError("initial_guess must contain only finite values.")

    # ----------------------------------------------------------------------------------------------
    def _log_header(self) -> None:
        """Log the column header for iteration-by-iteration progress reports.

        This method, together with `_log_iteration` and `_log_final_outcome`, is the only I/O
        performed by the `optimization` subpackage, kept separate from the actual optimization
        computation. No-op if `self._logger` is `None`.
        """
        if self._logger is None:
            return
        header = _HEADER_FORMAT.format("Iteration", "Time [s]", "Loss", "Grad. norm")
        self._logger.info(header)
        self._logger.info("-" * len(header))

    # ----------------------------------------------------------------------------------------------
    def _log_iteration(
        self,
        iteration: int,
        elapsed_time_seconds: float,
        loss: float,
        gradient_norm: float,
    ) -> None:
        """Log one row of iteration-by-iteration progress: iteration, elapsed time, loss, grad
        norm. No-op if `self._logger` is `None`.

        Args:
            iteration (int): Iteration number.
            elapsed_time_seconds (float): Elapsed time since the start of the optimization run, in
                seconds.
            loss (float): Loss value at this iteration.
            gradient_norm (float): Gradient norm at this iteration.
        """
        if self._logger is None:
            return
        row = _ROW_FORMAT.format(iteration, elapsed_time_seconds, loss, gradient_norm)
        self._logger.info(row)

    # ----------------------------------------------------------------------------------------------
    def _log_final_outcome(self, result: OptimizationResult) -> None:
        """Log the final convergence status and termination message of a completed run. No-op if
        `self._logger` is `None`.

        Args:
            result (OptimizationResult): Outcome of the run.
        """
        if self._logger is None:
            return
        outcome = "Converged" if result.success else "Did not converge"
        message = f"{outcome} after {result.num_iterations} iterations: {result.status_message}"
        if result.success:
            self._logger.info(message)
        else:
            self._logger.warning(message)
