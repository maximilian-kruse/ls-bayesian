r"""Function-space Hamiltonian Monte Carlo, optionally preconditioned by a fixed Gaussian.

Classes:
    HMCAlgorithm: Function-space HMC, plain or preconditioned.
"""

from dataclasses import dataclass
from numbers import Real
from typing import Annotated, override

import numpy as np
from beartype.vale import Is

from ls_bayesian.mcmc.algorithm import MCMCAlgorithm
from ls_bayesian.mcmc.measures import (
    DifferentiableTargetMeasure,
    GaussianMeasure,
    MCMCModel,
    Vector,
)
from ls_bayesian.mcmc.preconditioning import Preconditioning


# ==================================================================================================
@dataclass(frozen=True)
class _HMCStateCache:
    r"""Quantities at a position, so a trajectory evaluates each state once.

    Attributes:
        potential (float): $\Phi(u)$.
        drift (np.ndarray): $g(u) = (u - \bar m) - \overline K s(u)$ with $s(u) = \nabla\Phi(u) +
            C^{-1}(u - \bar m)$.
        reference_precision_drift (np.ndarray): $C^{-1}g(u)$.
        drift_norm_squared (float): $\langle g(u), C^{-1}g(u)\rangle$.
    """

    potential: float
    drift: Vector
    reference_precision_drift: Vector
    drift_norm_squared: float


# ==================================================================================================
class HMCAlgorithm(MCMCAlgorithm[_HMCStateCache]):
    r"""Function-space HMC, optionally preconditioned by a fixed Gaussian $\overline K$.

    The state-independent case of the $\infty$-mHMC of Beskos, Girolami, Lan, Farrell, Stuart
    (2017), Sec. 3.3: $K(u) \equiv \overline K$. For $\overline K = C$ (`preconditioner=None`) it
    is the $\infty$-HMC of Beskos, Pinski, Sanz-Serna, Stuart (2011). The potential $\Phi$ stays
    relative to the reference $\mu_0 = \mathcal N(\bar m, C)$; the fixed $\overline K$ makes the
    determinant terms of the energy state-independent, so they cancel.

    The dynamics are $u'' + \overline K\{C^{-1}u + \nabla\Phi(u)\} = 0$ with the velocity drawn from
    $\mathcal N(0, \overline K)$. With $g(u) = u - \overline K s(u)$, $s(u) = \nabla\Phi(u) +
    C^{-1}u$, one step of angle $\varepsilon$ (eq. (30) there) is

    $$
    v^- = v + \tfrac{\varepsilon}{2}g(u), \quad
    \begin{pmatrix}u_\varepsilon \\ v^+\end{pmatrix} =
    \begin{pmatrix}\cos\varepsilon & \sin\varepsilon \\ -\sin\varepsilon & \cos\varepsilon
    \end{pmatrix}\begin{pmatrix}u \\ v^-\end{pmatrix}, \quad
    v_\varepsilon = v^+ + \tfrac{\varepsilon}{2}g(u_\varepsilon),
    $$

    and the proposal is the position after `num_steps` such steps, accepted with probability $1
    \wedge \exp(-\Delta H)$, where $\Delta H$ is the energy error in the form of their Theorem 3.10
    (ii), which only involves finite quantities in infinite dimensions:

    $$
    \Delta H = \Phi(u_I) - \Phi(u_0) + \tfrac12\langle v_I, (\overline K^{-1} - C^{-1})v_I\rangle
        - \tfrac12\langle v_0, (\overline K^{-1} - C^{-1})v_0\rangle
        - \tfrac{\varepsilon^2}{8}\big(|g(u_I)|^2_{C^{-1}} - |g(u_0)|^2_{C^{-1}}\big)
        + \tfrac{\varepsilon}{2}\sum_{i=0}^{I-1}\big(\langle g(u_i), C^{-1}v_i\rangle
        + \langle g(u_{i+1}), C^{-1}v_{i+1}\rangle\big).
    $$

    With $P = \overline K^{-1} - C^{-1}$ and $z = P(u - \bar m) - \nabla\Phi(u)$, the drift is $g =
    \overline K z$ and $C^{-1}g = z - Pg$, so that only the action of $P$ is applied and neither
    $\overline K^{-1}$ nor $C^{-1}$ alone (see
    [`Preconditioning`][ls_bayesian.mcmc.preconditioning.Preconditioning]). For
    $\overline K = C$, $P = 0$ and no operator is applied for it.

    The step angle can be jittered: for each proposal $\varepsilon$ is drawn uniformly from
    $[(1 - j)\varepsilon_0, (1 + j)\varepsilon_0]$, independently of the state, which avoids
    resonances of the trajectory length with the period $2\pi$ of the rotation. The forward and
    the reverse trajectory use the same angle, so the acceptance probability is unchanged.

    The dynamics run on the centered position $w = u - \bar m$, for which the reference is
    $\mathcal N(0, C)$, and the potential and its gradient are evaluated at $w + \bar m$; the chain
    holds $u$. A trajectory takes `num_steps` evaluations of the gradient (the
    current state is cached from the previous step). Inner products are the ordinary Euclidean
    dot product of the coefficient
    vectors, as in [`MALAAlgorithm`][ls_bayesian.mcmc.algorithms.mala.MALAAlgorithm].

    Methods:
        compute_step: Compute one step of MCMC.

    Attributes:
        num_gradient_evaluations (int): Number of evaluations of the potential and its gradient.

    References:
        Beskos, Pinski, Sanz-Serna, Stuart (2011). *Hybrid Monte Carlo on Hilbert spaces.*
        Stochastic Processes and their Applications 121(10).

        Beskos, Girolami, Lan, Farrell, Stuart (2017). *Geometric MCMC for Infinite-Dimensional
        Inverse Problems.* Journal of Computational Physics 335, 327-351.
    """

    # ----------------------------------------------------------------------------------------------
    def __init__(
        self,
        model: MCMCModel,
        step_width: Annotated[Real, Is[lambda x: x > 0]],
        num_steps: Annotated[int, Is[lambda x: x > 0]],
        preconditioner: GaussianMeasure | None = None,
        jitter: Annotated[Real, Is[lambda x: 0 <= x < 1]] = 0.0,
    ) -> None:
        r"""Initialize the algorithm.

        Args:
            model (MCMCModel): Target (must be a `DifferentiableTargetMeasure`) and the reference
                measure $\mu_0 = \mathcal N(\bar m, C)$.
            step_width (Real): Step angle $\varepsilon > 0$ of one leapfrog step.
            num_steps (int): Number of leapfrog steps $I \geq 1$ per proposal.
            preconditioner (GaussianMeasure | None, optional): The fixed Gaussian $\overline K$, the
                mass matrix of the dynamics, on the same coefficient space; only its covariance,
                precision and factorization are used, `mean` is ignored. `None`, or
                `model.reference` itself, for $\overline K = C$. Defaults to `None`.
            jitter (Real, optional): Relative half width of the uniform distribution of the step
                angle per proposal, in $[0, 1)$. Defaults to `0.0`.

        Raises:
            ValueError: If `model.target` is not a `DifferentiableTargetMeasure` or the largest
                step angle is not below $\pi$.
        """
        if not isinstance(model.target, DifferentiableTargetMeasure):
            raise ValueError(
                "HMCAlgorithm requires model.target to be a DifferentiableTargetMeasure."
            )
        if (1 + jitter) * step_width >= np.pi:
            raise ValueError(
                f"The largest step angle (1 + jitter) * step_width = {(1 + jitter) * step_width} "
                "must be below pi."
            )
        super().__init__(step_width)
        self._target_model = model.target
        self._reference_mean = np.asarray(model.reference.mean, dtype=np.float64)
        self._preconditioning = Preconditioning(model.reference, preconditioner)
        self._num_steps = num_steps
        self._jitter = float(jitter)
        self._pending_energy_change: float | None = None
        self.num_gradient_evaluations = 0

    # ----------------------------------------------------------------------------------------------
    @override
    def _create_proposal(self, state: Vector, rng: np.random.Generator) -> Vector:
        centered_state = state - self._reference_mean
        if self._current_cache is None:
            self._current_cache = self._evaluate_state(centered_state)
        step_angle = float(self._step_width) * (1 + self._jitter * (2 * rng.uniform() - 1))
        preconditioner = self._preconditioning.preconditioner
        velocity = preconditioner.apply_covariance_factorization(
            rng.normal(size=preconditioner.random_vector_size)
        )
        end_position, energy_change, end_cache = self._integrate_trajectory(
            centered_state, self._current_cache, velocity, step_angle
        )
        self._pending_energy_change = energy_change
        self._pending_cache = end_cache
        return end_position + self._reference_mean

    # ----------------------------------------------------------------------------------------------
    @override
    def _evaluate_acceptance_probability(self, current_state: Vector, proposal: Vector) -> float:
        energy_change = self._pending_energy_change
        if energy_change is None:
            raise RuntimeError("The acceptance probability needs the proposal of the same step.")
        if not np.isfinite(energy_change):  # a diverged trajectory is rejected
            return 0.0
        return float(min(1.0, np.exp(-energy_change)))

    # ----------------------------------------------------------------------------------------------
    @override
    def _update_cache(self, accepted: bool) -> None:
        super()._update_cache(accepted)
        self._pending_energy_change = None

    # ----------------------------------------------------------------------------------------------
    def _evaluate_state(self, centered_state: Vector) -> _HMCStateCache:
        r"""Evaluate $\Phi(u)$, $g(u) = (u - \bar m) - \overline K s(u)$ and $C^{-1}g(u)$ at the
        state $u$ with `centered_state` $= u - \bar m$."""
        self.num_gradient_evaluations += 1
        state = centered_state + self._reference_mean
        gradient = self._target_model.evaluate_gradient(state)
        drift, precision_drift = self._preconditioning.compute_drift(centered_state, gradient)
        reference_precision_drift = precision_drift - self._preconditioning.apply_perturbation(
            drift
        )
        return _HMCStateCache(
            potential=self._target_model.evaluate_potential(state),
            drift=drift,
            reference_precision_drift=reference_precision_drift,
            drift_norm_squared=float(np.dot(drift, reference_precision_drift)),
        )

    # ----------------------------------------------------------------------------------------------
    def _integrate_trajectory(
        self,
        centered_position: Vector,
        cache: _HMCStateCache,
        velocity: Vector,
        step_angle: float,
    ) -> tuple[Vector, float, _HMCStateCache]:
        r"""Integrate `num_steps` leapfrog steps of angle `step_angle` from `centered_position`.

        Returns:
            tuple[Vector, float, _HMCStateCache]: The centered end position, the energy error
                $\Delta H$ of the trajectory (see the class docstring) and the cache of the end
                position.
        """
        cosine, sine = np.cos(step_angle), np.sin(step_angle)
        perturbation_form_start = float(
            np.dot(velocity, self._preconditioning.apply_perturbation(velocity))
        )
        coupling = float(np.dot(cache.reference_precision_drift, velocity))
        accumulated = 0.0  # eps/2 sum (<g_i, C^-1 v_i> + <g_{i+1}, C^-1 v_{i+1}>)
        position, current_cache = centered_position, cache
        for _ in range(self._num_steps):
            kicked = velocity + 0.5 * step_angle * current_cache.drift
            next_position = cosine * position + sine * kicked
            rotated = cosine * kicked - sine * position
            current_cache = self._evaluate_state(next_position)
            velocity = rotated + 0.5 * step_angle * current_cache.drift
            next_coupling = float(np.dot(current_cache.reference_precision_drift, velocity))
            accumulated += 0.5 * step_angle * (coupling + next_coupling)
            coupling, position = next_coupling, next_position
        perturbation_form_end = float(
            np.dot(velocity, self._preconditioning.apply_perturbation(velocity))
        )
        energy_change = float(
            current_cache.potential
            - cache.potential
            + 0.5 * (perturbation_form_end - perturbation_form_start)
            - step_angle**2 / 8 * (current_cache.drift_norm_squared - cache.drift_norm_squared)
            + accumulated
        )
        return position, energy_change, current_cache
