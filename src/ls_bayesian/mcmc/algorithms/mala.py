r"""Function-space MALA (pCNL), optionally preconditioned by a fixed Gaussian.

Classes:
    MALAAlgorithm: pCNL / MALA sampler, plain or preconditioned.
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
class _MALAStateCache:
    r"""Quantities at a cached state, so `compute_step` does not re-evaluate the potential and
    gradient for the same state.

    Attributes:
        potential (float): $\Phi(u)$.
        drift (Vector): $g(u) = (u - \bar m) - \overline K s(u)$.
        precision_drift (Vector): $\overline K^{-1}g(u)$.
    """

    potential: float
    drift: Vector
    precision_drift: Vector


# ==================================================================================================
class MALAAlgorithm(MCMCAlgorithm[_MALAStateCache]):
    r"""Function-space MALA (pCNL) sampler, optionally preconditioned by a fixed Gaussian
    $\overline K$.

    The function-space MALA of Cotter, Roberts, Stuart, White (2013) for a target with the
    Gaussian reference measure $\mu_0 = \mathcal N(\bar m, C)$, in the generalization of Beskos,
    Girolami, Lan, Farrell, Stuart (2017), Sec. 3.2-3.3, Algorithm 3.7 to a fixed $\overline K$
    (e.g. a Laplace approximation computed once at the MAP): Langevin dynamics preconditioned with
    $\overline K$ while the potential $\Phi$ stays relative to $\mu_0$. With a fixed $\overline K$
    the Carleman-Fredholm determinant of their Theorem 3.5 is state-independent and cancels in the
    Metropolis-Hastings ratio.

    With $P = \overline K^{-1} - C^{-1}$, the centered state $u - \bar m$, and the drift $g(u) =
    \overline K z(u)$, $z(u) = P(u - \bar m) - \nabla\Phi(u)$, the proposal is ($\rho =
    \frac{2-\delta}{2+\delta}$)

    $$
    v = \bar m + \rho(u - \bar m) + (1 - \rho)\, g(u) + \frac{\sqrt{8\delta}}{2+\delta} w, \qquad
        w \sim \mathcal N(0, \overline K),
    $$

    and with the innovation $w(u,v) = ((v - \bar m) - \rho(u - \bar m)) / \sqrt{1-\rho^2}$ the
    acceptance probability is $\alpha(u,v) = 1 \wedge \exp(\varrho(u,v) - \varrho(v,u))$, where

    $$
    \varrho(u,v) = \Phi(u) + \frac{\delta}{4}\langle g(u), z(u)\rangle
        - \sqrt{\delta/2}\,\langle z(u), w(u,v)\rangle + \frac12\langle w(u,v), Pw(u,v)\rangle.
    $$

    This is the form of Beskos et al. rewritten with $\overline K^{-1}g = z$, so that neither
    $\overline K^{-1}$ nor $C^{-1}$ is applied to a state; only the action of $P$ is. For
    $\overline K = C$ (`preconditioner=None`), $P = 0$ and $g = -C\nabla\Phi$, and it is the
    function-space MALA of Cotter et al.,

    $$
    \varrho(u,v) = \Phi(u) + \frac{1}{2}(v-u,\nabla\Phi(u)) + \frac{\delta}{4}(u+v-2\bar
        m,\nabla\Phi(u)) + \frac{\delta}{4}(\nabla\Phi(u), C\nabla\Phi(u)),
    $$

    at the cost of one covariance action per state and no application of $C^{-1}$.

    Inner products above are the ordinary Euclidean dot product of coefficient vectors (Cotter et
    al., 2013, Sec. 6): `model.reference`, `preconditioner` and `model.target`'s gradient must
    therefore be expressed on the same coefficient space (e.g. any finite-element mass-matrix
    weighting has to have been absorbed beforehand).

    Methods:
        compute_step: Compute one step of MCMC.

    References:
        Cotter, Roberts, Stuart, White (2013). *MCMC Methods for Functions: Modifying Old
        Algorithms to Make Them Faster.* Statistical Science 28(3).

        Beskos, Girolami, Lan, Farrell, Stuart (2017). *Geometric MCMC for Infinite-Dimensional
        Inverse Problems.* Journal of Computational Physics 335, 327-351.
    """

    # ----------------------------------------------------------------------------------------------
    def __init__(
        self,
        model: MCMCModel,
        step_width: Annotated[Real, Is[lambda x: x > 0]],
        preconditioner: GaussianMeasure | None = None,
    ) -> None:
        r"""Initialize the MALA algorithm.

        Args:
            model (MCMCModel): Target (must be a `DifferentiableTargetMeasure`) and reference
                measure $\mu_0 = \mathcal N(\bar m, C)$, expressed on the same coefficient space as
                `model.target`'s gradient.
            step_width (Real): Step size $\delta > 0$. Smaller values increase acceptance; larger
                values explore faster until stability or acceptance deteriorates.
            preconditioner (GaussianMeasure | None, optional): The fixed Gaussian $\overline K$ on
                the same coefficient space; only its covariance and precision actions and its
                factorization are used, `mean` is ignored. `None`, or `model.reference` itself,
                for plain MALA ($\overline K = C$). Defaults to `None`.

        Raises:
            ValueError: If `model.target` is not a `DifferentiableTargetMeasure`.
        """
        if not isinstance(model.target, DifferentiableTargetMeasure):
            raise ValueError(
                "MALAAlgorithm requires model.target to be a DifferentiableTargetMeasure."
            )
        super().__init__(step_width)
        self._target_model = model.target
        self._reference_mean = np.asarray(model.reference.mean, dtype=np.float64)
        self._preconditioning = Preconditioning(model.reference, preconditioner)

    # ----------------------------------------------------------------------------------------------
    @override
    def _create_proposal(self, state: Vector, rng: np.random.Generator) -> Vector:
        if self._current_cache is None:
            self._current_cache = self._evaluate_state_and_cache(state)
        preconditioner = self._preconditioning.preconditioner
        random_increment = preconditioner.apply_covariance_factorization(
            rng.normal(size=preconditioner.random_vector_size)
        )
        mean = self._reference_mean
        return mean + (
            (2 - self._step_width) * (state - mean)
            + 2 * self._step_width * self._current_cache.drift
            + np.sqrt(8 * self._step_width) * random_increment
        ) / (2 + self._step_width)

    # ----------------------------------------------------------------------------------------------
    @override
    def _evaluate_acceptance_probability(self, current_state: Vector, proposal: Vector) -> float:
        if self._current_cache is None:
            self._current_cache = self._evaluate_state_and_cache(current_state)
        proposal_cache = self._evaluate_state_and_cache(proposal)
        self._pending_cache = proposal_cache
        exponent = self._evaluate_log_transition_potential(
            current_state, proposal, self._current_cache
        ) - self._evaluate_log_transition_potential(proposal, current_state, proposal_cache)
        return float(min(1.0, np.exp(exponent)))

    # ----------------------------------------------------------------------------------------------
    def _evaluate_state_and_cache(self, state: Vector) -> _MALAStateCache:
        r"""Evaluate $\Phi(u)$, $g(u)$ and $\overline K^{-1}g(u)$ at `state`."""
        gradient = self._target_model.evaluate_gradient(state)
        drift, precision_drift = self._preconditioning.compute_drift(
            state - self._reference_mean, gradient
        )
        return _MALAStateCache(
            potential=self._target_model.evaluate_potential(state),
            drift=drift,
            precision_drift=precision_drift,
        )

    # ----------------------------------------------------------------------------------------------
    def _evaluate_log_transition_potential(
        self, state: Vector, other_state: Vector, state_cache: _MALAStateCache
    ) -> float:
        r"""Evaluate $\varrho(u,v)$, with `state` playing the role of $u$ and `other_state` of
        $v$."""
        rho = (2 - self._step_width) / (2 + self._step_width)
        sqrt_one_minus_rho_squared = np.sqrt(8 * self._step_width) / (2 + self._step_width)
        innovation = (
            (other_state - self._reference_mean) - rho * (state - self._reference_mean)
        ) / sqrt_one_minus_rho_squared
        return (
            state_cache.potential
            + self._step_width / 4 * np.dot(state_cache.drift, state_cache.precision_drift)
            - np.sqrt(self._step_width / 2) * np.dot(state_cache.precision_drift, innovation)
            + 0.5 * np.dot(innovation, self._preconditioning.apply_perturbation(innovation))
        )
