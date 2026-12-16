r"""The preconditioner of the Langevin and Hamiltonian dynamics of Beskos et al. (2017).

Classes:
    Preconditioning: A Gaussian $K$ together with the reference measure $C$ it perturbs.
"""

import numpy as np

from ls_bayesian.mcmc.measures import GaussianMeasure, Vector


# ==================================================================================================
class Preconditioning:
    r"""A fixed Gaussian $\mathcal N(0, K)$ that preconditions the Langevin or Hamiltonian dynamics
    of a target with the reference measure $\mathcal N(\bar m, C)$ (Beskos, Girolami, Lan, Farrell,
    Stuart, 2017).

    Every quantity of the dynamics is expressed through $K$ and the perturbation $P = K^{-1} -
    C^{-1}$ of the reference precision, with the state $w = u - \bar m$ centered at the mean of the
    reference. With $z = Pw - \nabla\Phi(u)$ the drift is $g = Kz$, so that $K^{-1}g = z$ and
    $C^{-1}g = z - Pg$ (from $C^{-1}K = I - PK$). Neither $K^{-1}$ nor $C^{-1}$ is ever applied on
    its own.

    For $K = C$, i.e. no preconditioner or the reference itself, $P = 0$ and no operator is applied
    for it: the drift is $-C\nabla\Phi$ without any cancellation, and the dynamics are those of the
    function-space MALA and HMC of Cotter et al. (2013) and Beskos et al. (2011).

    Methods:
        apply_perturbation: Apply $P = K^{-1} - C^{-1}$.
        compute_drift: The drift $g$ and $K^{-1}g$.

    Attributes:
        preconditioner (GaussianMeasure): The Gaussian $K$, the reference itself if none was given.
            Its covariance factorization draws the noise or the velocity of the dynamics.
    """

    # ----------------------------------------------------------------------------------------------
    def __init__(self, reference: GaussianMeasure, preconditioner: GaussianMeasure | None) -> None:
        r"""Initialize the preconditioning.

        Args:
            reference (GaussianMeasure): The reference measure $\mathcal N(\bar m, C)$.
            preconditioner (GaussianMeasure | None): The Gaussian $K$, on the same coefficient
                space; only its covariance and precision actions and its factorization are used,
                `mean` is ignored. `None`, or `reference` itself, for $K = C$.
        """
        self._reference = reference
        self._is_reference = preconditioner is None or preconditioner is reference
        self.preconditioner = reference if preconditioner is None else preconditioner

    # ----------------------------------------------------------------------------------------------
    def apply_perturbation(self, vector: Vector) -> Vector:
        r"""Apply $P = K^{-1} - C^{-1}$, which is zero, without applying any operator, for $K = C$.

        For $K \neq C$ it is the difference of the two precision actions, which loses accuracy
        for $K \approx C$ in proportion to the conditioning of $C$; harmless for moderate
        discretizations.
        """
        if self._is_reference:
            return np.zeros_like(vector)
        return self.preconditioner.apply_precision_operator(
            vector
        ) - self._reference.apply_precision_operator(vector)

    # ----------------------------------------------------------------------------------------------
    def compute_drift(self, centered_state: Vector, gradient: Vector) -> tuple[Vector, Vector]:
        r"""The drift $g = u - \bar m - K(\nabla\Phi + C^{-1}(u - \bar m)) = Kz$ with $z = P(u -
        \bar m) - \nabla\Phi$, and $K^{-1}g = z$.

        Args:
            centered_state (Vector): The state $u - \bar m$ relative to the mean of the reference.
            gradient (Vector): $\nabla\Phi(u)$.

        Returns:
            tuple[Vector, Vector]: $g$ and $K^{-1}g$.
        """
        precision_drift = self.apply_perturbation(centered_state) - gradient
        return self.preconditioner.apply_covariance_operator(precision_drift), precision_drift
