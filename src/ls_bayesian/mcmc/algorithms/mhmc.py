r"""Hamiltonian Monte Carlo on function space with a state-dependent preconditioner $K(u)$.

Classes:
    MHMCAlgorithm: The $\infty$-mHMC of Beskos et al. (2017), Algorithm 3.11.
"""

from dataclasses import dataclass
from numbers import Real
from typing import Annotated, override

import numpy as np
from beartype.vale import Is

from ls_bayesian.mcmc.algorithm import MCMCAlgorithm
from ls_bayesian.mcmc.algorithms.mmala import (
    LocalGaussian,
    ShiftedStatePreconditioner,
    StatePreconditioner,
)
from ls_bayesian.mcmc.algorithms.phmc import PHMCTrajectory
from ls_bayesian.mcmc.centering import center_model
from ls_bayesian.mcmc.measures import DifferentiableTargetMeasure
from ls_bayesian.mcmc.model import MCMCModel

_VectorType = np.ndarray[tuple[int], np.dtype[np.float64]]


# ==================================================================================================
@dataclass(frozen=True)
class _MHMCStateCache:
    r"""Quantities at a position, so a trajectory evaluates each state once.

    Attributes:
        potential (float): $\Phi(u)$.
        local (LocalGaussian): $K(u)$.
        drift (np.ndarray): $g(u) = u - K(u)s(u)$ with $s(u) = \nabla\Phi(u) + C^{-1}u$.
        reference_precision_drift (np.ndarray): $C^{-1}g(u)$.
        drift_norm_squared (float): $\langle g(u), C^{-1}g(u)\rangle$.
    """

    potential: float
    local: LocalGaussian
    drift: _VectorType
    reference_precision_drift: _VectorType
    drift_norm_squared: float


# ==================================================================================================
class MHMCAlgorithm(MCMCAlgorithm):
    r"""Hamiltonian Monte Carlo on function space with a state-dependent preconditioner $K(u)$.

    The $\infty$-mHMC of Beskos, Girolami, Lan, Farrell, Stuart (2017), Sec. 3.3, Algorithm 3.11,
    as [`PHMCAlgorithm`][ls_bayesian.mcmc.algorithms.phmc.PHMCAlgorithm] is its state-independent
    case. The velocity is drawn from $\mathcal N(0, K(u_0))$, and every kick of the leapfrog scheme
    uses $K$ at the position of the kick, $g(u) = u - K(u)s(u)$ with $s(u) = \nabla\Phi(u) +
    C^{-1}u$:

    $$
    v^- = v + \tfrac{\varepsilon}{2}g(u), \quad
    \begin{pmatrix}u_\varepsilon \\ v^+\end{pmatrix} =
    \begin{pmatrix}\cos\varepsilon & \sin\varepsilon \\ -\sin\varepsilon & \cos\varepsilon
    \end{pmatrix}\begin{pmatrix}u \\ v^-\end{pmatrix}, \quad
    v_\varepsilon = v^+ + \tfrac{\varepsilon}{2}g(u_\varepsilon).
    $$

    The map is volume-preserving and reversible (with the sign of the velocity flipped), and the
    proposal is accepted with probability $1 \wedge \exp(-\Delta H)$, with the telescoped energy
    error of their Theorem 3.10 (ii)

    $$
    \Delta H = \Phi(u_I) - \Phi(u_0) + \tfrac12\langle v_I, (K^{-1}(u_I) - C^{-1})v_I\rangle
        - \tfrac12\langle v_0, (K^{-1}(u_0) - C^{-1})v_0\rangle - \tfrac12\big(\ell(u_I) -
        \ell(u_0)\big) - \tfrac{\varepsilon^2}{8}\big(|g(u_I)|^2_{C^{-1}} - |g(u_0)|^2_{C^{-1}}\big)
        + \tfrac{\varepsilon}{2}\sum_{i=0}^{I-1}\big(\langle g(u_i), C^{-1}v_i\rangle
        + \langle g(u_{i+1}), C^{-1}v_{i+1}\rangle\big),
    $$

    $\ell(u) = \log\det(K(u)^{-1}C)$. This is a Metropolis correction of a scheme that does not
    preserve the target by itself (the derivative of $K$ is not part of the dynamics), so no
    second derivatives of the potential are needed; as the paper notes, it gives no guarantee of
    good acceptance for long trajectories with small steps. With one step it is
    [`MMALAAlgorithm`][ls_bayesian.mcmc.algorithms.mmala.MMALAAlgorithm] (their Corollary 3.13), and
    for a constant preconditioner it is `PHMCAlgorithm`.

    A trajectory takes `num_steps` evaluations of the gradient and of $K$ (the current state is
    cached from the previous step). The step angle can be jittered as in `PHMCAlgorithm`.

    Methods:
        compute_step: Compute one step of MCMC.
        integrate: The leapfrog trajectory from a position and a velocity.

    Attributes:
        num_gradient_evaluations (int): Number of evaluations of the potential and its gradient.
        num_divergences (int): Number of proposals with a non-finite energy error, which are
            rejected.

    References:
        Beskos, Girolami, Lan, Farrell, Stuart (2017). *Geometric MCMC for Infinite-Dimensional
        Inverse Problems.* Journal of Computational Physics 335, 327-351.
    """

    # ----------------------------------------------------------------------------------------------
    def __init__(
        self,
        model: MCMCModel,
        step_width: Annotated[Real, Is[lambda x: x > 0]],
        num_steps: Annotated[int, Is[lambda x: x > 0]],
        preconditioner: StatePreconditioner,
        jitter: Annotated[Real, Is[lambda x: 0 <= x < 1]] = 0.0,
    ) -> None:
        r"""Initialize the algorithm.

        Args:
            model (MCMCModel): Target (must be a `DifferentiableTargetMeasure`) and the reference
                measure $\mu_0 = \mathcal N(\bar m, C)$, centered internally; `approximation` is not
                read.
            step_width (Real): Step angle $\varepsilon > 0$ of one leapfrog step.
            num_steps (int): Number of leapfrog steps $I \geq 1$ per proposal.
            preconditioner (StatePreconditioner): The map $u\mapsto K(u)$.
            jitter (Real, optional): Relative half width of the uniform distribution of the step
                angle per proposal, in $[0, 1)$. Defaults to `0.0`.

        Raises:
            ValueError: If `model.target` is not a `DifferentiableTargetMeasure` or the largest
                step angle is not below $\pi$.
        """
        if not isinstance(model.target, DifferentiableTargetMeasure):
            raise ValueError(
                "MHMCAlgorithm requires model.target to be a DifferentiableTargetMeasure."
            )
        if (1 + jitter) * step_width >= np.pi:
            raise ValueError(
                f"The largest step angle (1 + jitter) * step_width = {(1 + jitter) * step_width} "
                "must be below pi."
            )
        model, shift = center_model(model)
        super().__init__(step_width, shift)
        self._target_model = model.target
        self._reference_measure = model.reference
        self._preconditioner = (
            preconditioner if shift is None else ShiftedStatePreconditioner(preconditioner, shift)
        )
        self._num_steps = num_steps
        self._jitter = float(jitter)
        self._current_cache: _MHMCStateCache | None = None
        self._pending: tuple[float, _MHMCStateCache] | None = None
        self.num_gradient_evaluations = 0
        self.num_divergences = 0

    # ----------------------------------------------------------------------------------------------
    def integrate(
        self,
        position: _VectorType,
        velocity: _VectorType,
        step_angle: float,
        num_steps: int,
    ) -> PHMCTrajectory:
        r"""Integrate the leapfrog trajectory of `num_steps` steps of angle `step_angle`.

        Args:
            position (np.ndarray): Start position $u_0$.
            velocity (np.ndarray): Start velocity $v_0$.
            step_angle (float): Step angle $\varepsilon$.
            num_steps (int): Number of steps $I$.

        Returns:
            PHMCTrajectory: The end point and the energy error $\Delta H$.
        """
        cache = self._evaluate_state(position)
        return self._integrate_trajectory(position, cache, velocity, step_angle, num_steps)[0]

    # ----------------------------------------------------------------------------------------------
    @override
    def _create_proposal(self, state: _VectorType, rng: np.random.Generator) -> _VectorType:
        if self._current_cache is None:
            self._current_cache = self._evaluate_state(state)
        step_angle = float(self._step_width) * (1 + self._jitter * (2 * rng.uniform() - 1))
        local = self._current_cache.local
        velocity = local.apply_covariance_factorization(rng.normal(size=local.random_vector_size))
        trajectory, end_cache = self._integrate_trajectory(
            state, self._current_cache, velocity, step_angle, self._num_steps
        )
        self._pending = (trajectory.energy_change, end_cache)
        return trajectory.position

    # ----------------------------------------------------------------------------------------------
    @override
    def _evaluate_acceptance_probability(
        self, current_state: _VectorType, proposal: _VectorType
    ) -> float:
        if self._pending is None:
            raise RuntimeError("The acceptance probability needs the proposal of the same step.")
        energy_change = self._pending[0]
        if not np.isfinite(energy_change):
            self.num_divergences += 1
            return 0.0
        return float(min(1.0, np.exp(-energy_change)))

    # ----------------------------------------------------------------------------------------------
    @override
    def _update_cache(self, accepted: bool) -> None:
        if accepted and self._pending is not None:
            self._current_cache = self._pending[1]
        self._pending = None

    # ----------------------------------------------------------------------------------------------
    def _evaluate_state(self, state: _VectorType) -> _MHMCStateCache:
        r"""Evaluate $\Phi(u)$, $K(u)$, $g(u) = u - K(u)s(u)$ and $C^{-1}g(u)$ at `state`."""
        self.num_gradient_evaluations += 1
        gradient = self._target_model.evaluate_gradient(state)
        local = self._preconditioner.at(state)
        drift, reference_precision_drift = local.compute_drift(state, gradient)
        return _MHMCStateCache(
            potential=self._target_model.evaluate_potential(state),
            local=local,
            drift=drift,
            reference_precision_drift=reference_precision_drift,
            drift_norm_squared=float(np.dot(drift, reference_precision_drift)),
        )

    # ----------------------------------------------------------------------------------------------
    def _velocity_form(self, velocity: _VectorType, local: LocalGaussian) -> float:
        r"""$\langle v, (K^{-1}(u) - C^{-1})v\rangle$."""
        return float(
            np.dot(velocity, local.apply_precision_operator(velocity))
            - np.dot(velocity, self._reference_measure.apply_precision_operator(velocity))
        )

    # ----------------------------------------------------------------------------------------------
    def _integrate_trajectory(
        self,
        position: _VectorType,
        cache: _MHMCStateCache,
        velocity: _VectorType,
        step_angle: float,
        num_steps: int,
    ) -> tuple[PHMCTrajectory, _MHMCStateCache]:
        """The trajectory and the cache of its end point."""
        cosine, sine = np.cos(step_angle), np.sin(step_angle)
        form_start = self._velocity_form(velocity, cache.local)
        coupling = float(np.dot(cache.reference_precision_drift, velocity))
        accumulated = 0.0  # eps/2 sum (<g_i, C^-1 v_i> + <g_{i+1}, C^-1 v_{i+1}>)
        current_position, current_velocity, current_cache = position, velocity, cache
        for _ in range(num_steps):
            kicked = current_velocity + 0.5 * step_angle * current_cache.drift
            next_position = cosine * current_position + sine * kicked
            rotated = cosine * kicked - sine * current_position
            next_cache = self._evaluate_state(next_position)
            next_velocity = rotated + 0.5 * step_angle * next_cache.drift
            next_coupling = float(np.dot(next_cache.reference_precision_drift, next_velocity))
            accumulated += 0.5 * step_angle * (coupling + next_coupling)
            coupling = next_coupling
            current_position, current_velocity, current_cache = (
                next_position,
                next_velocity,
                next_cache,
            )
        energy_change = float(
            current_cache.potential
            - cache.potential
            + 0.5 * (self._velocity_form(current_velocity, current_cache.local) - form_start)
            - 0.5 * (current_cache.local.log_determinant_ratio - cache.local.log_determinant_ratio)
            - step_angle**2 / 8 * (current_cache.drift_norm_squared - cache.drift_norm_squared)
            + accumulated
        )
        trajectory = PHMCTrajectory(
            position=current_position,
            velocity=current_velocity,
            energy_change=energy_change,
            energy_changes=None,
        )
        return trajectory, current_cache
