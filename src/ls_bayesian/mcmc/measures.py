r"""ABC interfaces of the target potential and the Gaussian measures of function-space MCMC.

Function-space MCMC algorithms (Cotter, Roberts, Stuart, White, 2013) sample from a target
measure $\mu$ defined via its density with respect to a Gaussian reference measure $\mu_0$,

$$
\frac{d\mu}{d\mu_0} \propto \exp(-\Phi(u)).
$$

The potential $\Phi$ is a [`TargetMeasure`][ls_bayesian.mcmc.measures.TargetMeasure], the
reference $\mu_0$, the measure a pCN sampler proposes from and the preconditioner of MALA and HMC
are [`GaussianMeasure`][ls_bayesian.mcmc.measures.GaussianMeasure]s. The potential and the
reference are combined in an [`MCMCModel`][ls_bayesian.mcmc.measures.MCMCModel].

Types:
    Vector: A state, a gradient or any other vector of coefficients.

Classes:
    TargetMeasure: ABC interface for the potential $\Phi(u)$.
    DifferentiableTargetMeasure: `TargetMeasure` additionally exposing $\nabla\Phi(u)$.
    GaussianMeasure: ABC interface for a Gaussian $\mathcal N(\bar u, C)$.
    MCMCModel: A target potential together with its reference measure.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass

import numpy as np

Vector = np.ndarray[tuple[int], np.dtype[np.float64]]


# ==================================================================================================
class TargetMeasure(ABC):
    r"""ABC interface for the potential $\Phi(u)$ of the target $\mu$, relative to the reference
    measure $\mu_0$ of the [`MCMCModel`][ls_bayesian.mcmc.measures.MCMCModel] it is part of.

    Methods:
        evaluate_potential: Evaluate $\Phi(u)$.
    """

    # ----------------------------------------------------------------------------------------------
    @abstractmethod
    def evaluate_potential(self, state: Vector) -> float:
        r"""Evaluate the potential $\Phi(u)$.

        Args:
            state (Vector): State $u$.

        Returns:
            float: Potential value, up to an additive constant.
        """


# --------------------------------------------------------------------------------------------------
class DifferentiableTargetMeasure(TargetMeasure):
    r"""`TargetMeasure` additionally exposing the gradient $\nabla\Phi(u)$, for algorithms that use
    it (e.g. [`MALAAlgorithm`][ls_bayesian.mcmc.algorithms.mala.MALAAlgorithm]).

    Methods:
        evaluate_potential: Evaluate $\Phi(u)$.
        evaluate_gradient: Evaluate $\nabla\Phi(u)$.
    """

    # ----------------------------------------------------------------------------------------------
    @abstractmethod
    def evaluate_gradient(self, state: Vector) -> Vector:
        r"""Evaluate the gradient $\nabla\Phi(u)$.

        Args:
            state (Vector): State $u$.

        Returns:
            Vector: Gradient, same shape as `state`.
        """


# ==================================================================================================
class GaussianMeasure(ABC):
    r"""ABC interface for a Gaussian measure $\mathcal N(\bar u, C)$: its mean, its covariance and
    precision actions, and a covariance factorization for drawing samples.

    The interface does not fix the role of the measure: it is the reference $\mu_0$ of an
    [`MCMCModel`][ls_bayesian.mcmc.measures.MCMCModel] or the measure a
    [`PCNAlgorithm`][ls_bayesian.mcmc.algorithms.pcn.PCNAlgorithm] proposes from. An algorithm
    reads only the methods its role needs.

    Methods:
        apply_covariance_factorization: Apply the covariance factorization $\widehat{C}$.
        apply_covariance_operator: Apply the covariance operator $C$.
        apply_precision_operator: Apply the precision operator $C^{-1}$.
        evaluate_negative_log_density: Evaluate $\frac{1}{2}(u-\bar u)^T C^{-1}(u-\bar u)$.

    Attributes:
        mean (Vector): Mean $\bar u$.
        random_vector_size (int): Size of the i.i.d. standard normal vector required by
            `apply_covariance_factorization`.
    """

    # ----------------------------------------------------------------------------------------------
    @property
    @abstractmethod
    def mean(self) -> Vector:
        r"""Return the mean $\bar u$ of the measure."""

    # ----------------------------------------------------------------------------------------------
    @property
    @abstractmethod
    def random_vector_size(self) -> int:
        r"""Return the size of the i.i.d. standard normal vector required by
        `apply_covariance_factorization`."""

    # ----------------------------------------------------------------------------------------------
    @abstractmethod
    def apply_covariance_factorization(self, random_vector: Vector) -> Vector:
        r"""Apply the covariance factorization $\widehat{C}$, $\widehat{C}\widehat{C}^T = C$.

        Args:
            random_vector (Vector): I.i.d. standard normal vector, shape `(random_vector_size,)`.

        Returns:
            Vector: Result, same shape as `mean`.
        """

    # ----------------------------------------------------------------------------------------------
    @abstractmethod
    def apply_covariance_operator(self, vector: Vector) -> Vector:
        r"""Apply the covariance operator $C$.

        Args:
            vector (Vector): Vector to apply the covariance operator to, same shape as `mean`.

        Returns:
            Vector: Result, same shape as `mean`.
        """

    # ----------------------------------------------------------------------------------------------
    @abstractmethod
    def apply_precision_operator(self, vector: Vector) -> Vector:
        r"""Apply the precision operator $C^{-1}$.

        Args:
            vector (Vector): Vector to apply the precision operator to, same shape as `mean`.

        Returns:
            Vector: Result, same shape as `mean`.
        """

    # ----------------------------------------------------------------------------------------------
    def evaluate_negative_log_density(self, state: Vector) -> float:
        r"""Evaluate the negative log-density $\frac{1}{2}(u-\bar u)^T C^{-1}(u-\bar u)$ at `state`,
        up to an additive constant. Concrete in terms of `mean` and `apply_precision_operator`.

        Args:
            state (Vector): State $u$.

        Returns:
            float: Negative log-density, up to an additive constant.
        """
        difference = state - self.mean
        return float(0.5 * np.dot(difference, self.apply_precision_operator(difference)))


# ==================================================================================================
@dataclass(frozen=True)
class MCMCModel:
    r"""A target $\mu$ given by its potential $\Phi$ relative to a Gaussian reference measure
    $\mu_0$, $\frac{d\mu}{d\mu_0} \propto \exp(-\Phi)$.

    Every [`MCMCAlgorithm`][ls_bayesian.mcmc.algorithm.MCMCAlgorithm] needs both, since $\Phi$ is
    only meaningful relative to $\mu_0$. Any further object an algorithm uses, such as the
    measure a pCN sampler proposes from or a preconditioner, is an argument of that algorithm.

    Attributes:
        target (TargetMeasure): Potential $\Phi(u)$ (and, for the gradient-based algorithms, its
            gradient) of the target $\mu$, relative to `reference`.
        reference (GaussianMeasure): The reference measure $\mu_0 = \mathcal N(\bar u, C)$.
    """

    target: TargetMeasure
    reference: GaussianMeasure
