r"""Solvers for the generalized eigenvalue problem of a Hessian relative to a precision operator.

Given a symmetric positive semi-definite Hessian $H$ (e.g. the Gauss-Newton Hessian of a data
misfit) and a symmetric positive definite precision $Q = \Gamma_0^{-1}$, we seek the dominant
eigenpairs of

$$
H v_i = \lambda_i Q v_i, \qquad v_i^T Q v_j = \delta_{ij}.
$$

They determine the low-rank Laplace approximation of the posterior (Bui-Thanh, Ghattas, Martin,
Stadler, 2013; Villa, Petra, Ghattas, 2021), see
[`LowRankGaussian`][ls_bayesian.lowrank.gaussian.LowRankGaussian]. All solvers work matrix-free and
require $H$, $Q$ and $Q^{-1}$ as callables.

Classes:
    GeneralizedEigenpairs: Eigenvalues and $Q$-orthonormal eigenvectors, with the removal of
        eigenpairs that carry no information.
    GeneralizedEigensolver: ABC strategy interface for generalized eigensolvers.
    LanczosSolver: Implicitly restarted Lanczos method (ARPACK).
    RandomizedDoublePassSolver: Randomized double-pass algorithm (Saibaba et al., 2016).
    RandomizedSinglePassSolver: Randomized single-pass algorithm (Saibaba et al., 2016), half the
        Hessian products of the double pass at lower accuracy.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from numbers import Real
from typing import Annotated, override

import numpy as np
import scipy.sparse.linalg as sla
from beartype.vale import Is

from ls_bayesian.lowrank.interfaces import VectorAction, apply_columnwise
from ls_bayesian.lowrank.orthonormalization import (
    GramMatrixOrthonormalizer,
    PrecisionOrthonormalizer,
)

PositiveInt = Annotated[int, Is[lambda value: value > 0]]
NonNegativeInt = Annotated[int, Is[lambda value: value >= 0]]
PositiveReal = Annotated[Real, Is[lambda value: value > 0]]


# ==================================================================================================
@dataclass(frozen=True)
class GeneralizedEigenpairs:
    r"""Eigenpairs of $Hv = \lambda Qv$ with $V^TQV = I$.

    Attributes:
        eigenvalues (np.ndarray[tuple[int], np.dtype[np.float64]]): Eigenvalues $\lambda_i$ in
            descending order, shape `(rank,)`.
        eigenvectors (np.ndarray[tuple[int, int], np.dtype[np.float64]]): Corresponding
            $Q$-orthonormal eigenvectors as columns, shape `(parameter_size, rank)`.
    """

    eigenvalues: np.ndarray[tuple[int], np.dtype[np.float64]]
    eigenvectors: np.ndarray[tuple[int, int], np.dtype[np.float64]]

    # ----------------------------------------------------------------------------------------------
    def __post_init__(self) -> None:
        if self.eigenvalues.ndim != 1:
            raise ValueError(f"Eigenvalues must be 1D, but have shape {self.eigenvalues.shape}.")
        if self.eigenvectors.ndim != 2 or self.eigenvectors.shape[1] != self.eigenvalues.size:
            raise ValueError(
                f"Eigenvectors of shape {self.eigenvectors.shape} do not match "
                f"{self.eigenvalues.size} eigenvalues."
            )

    # ----------------------------------------------------------------------------------------------
    def retain_eigenvalues_above(self, minimum_eigenvalue: float = 0.0) -> GeneralizedEigenpairs:
        r"""Discard the eigenpairs with $\lambda \le$ `minimum_eigenvalue`.

        A Gauss-Newton Hessian is positive semi-definite, but numerical errors, or a Hessian of
        rank lower than the number of requested eigenpairs, lead to eigenvalues that are zero up
        to rounding errors, possibly with negative sign. They carry no information on the data
        and have to be removed before the pairs are used in a
        [`LowRankGaussian`][ls_bayesian.lowrank.gaussian.LowRankGaussian].

        Args:
            minimum_eigenvalue (float): Threshold. Defaults to `0.0`.

        Returns:
            GeneralizedEigenpairs: Retained eigenpairs, in the original (descending) order.
        """
        retained = self.eigenvalues > minimum_eigenvalue
        return GeneralizedEigenpairs(self.eigenvalues[retained], self.eigenvectors[:, retained])


# ==================================================================================================
class GeneralizedEigensolver(ABC):
    r"""ABC strategy interface for solvers of $Hv = \lambda Qv$ for the dominant eigenpairs.

    Template method: `solve` validates the arguments that all solvers share and calls the
    algorithm of the subclass, `_solve`. Constraints that stem from a particular algorithm are
    checked there.

    Methods:
        solve: Compute the dominant eigenpairs.
    """

    # ----------------------------------------------------------------------------------------------
    def solve(
        self,
        hessian_action: VectorAction,
        precision_action: VectorAction,
        covariance_action: VectorAction,
        size: PositiveInt,
        num_eigenvalues: PositiveInt,
    ) -> GeneralizedEigenpairs:
        r"""Compute the dominant eigenpairs of $Hv = \lambda Qv$.

        Args:
            hessian_action (VectorAction): Product with the symmetric positive semi-definite
                Hessian $H$, e.g. Gauss-Newton, in the same (coefficient) space as the precision.
            precision_action (VectorAction): Product with the precision $Q = \Gamma_0^{-1}$ of
                the reference Gaussian.
            covariance_action (VectorAction): Product with its covariance $\Gamma_0 = Q^{-1}$.
            size (int): Dimension $n$ of the parameter space.
            num_eigenvalues (int): Number of eigenpairs $k$ to compute.

        Raises:
            ValueError: If `num_eigenvalues` exceeds `size`, or the algorithm cannot compute that
                many eigenpairs.

        Returns:
            GeneralizedEigenpairs: Eigenpairs with eigenvalues in descending order. A solver may
                return fewer than `num_eigenvalues` pairs if it detects a lower numerical rank,
                and may return eigenvalues that are not positive, see
                `GeneralizedEigenpairs.retain_eigenvalues_above`.
        """
        if num_eigenvalues > size:
            raise ValueError(
                f"Number of eigenvalues {num_eigenvalues} exceeds the parameter size {size}."
            )
        return self._solve(
            hessian_action, precision_action, covariance_action, size, num_eigenvalues
        )

    # ----------------------------------------------------------------------------------------------
    @abstractmethod
    def _solve(
        self,
        hessian_action: VectorAction,
        precision_action: VectorAction,
        covariance_action: VectorAction,
        size: int,
        num_eigenvalues: int,
    ) -> GeneralizedEigenpairs:
        """Compute the eigenpairs, see `solve`. The arguments are validated."""


# ==================================================================================================
@dataclass(frozen=True)
class LanczosSettings:
    """Settings for `LanczosSolver`.

    The field constraints are validated on initialization.

    Attributes:
        tolerance (Real): Relative convergence tolerance of the Ritz values. Applications of
            $Q$ and $Q^{-1}$ that are only accurate up to the tolerance of an inner iterative
            solver limit the achievable accuracy, so that tolerance should be tighter. Defaults
            to `1e-8`.
        seed (int): Seed of the random starting vector. Defaults to `0`.
    """

    tolerance: PositiveReal = 1e-8
    seed: int = 0


# ==================================================================================================
class LanczosSolver(GeneralizedEigensolver):
    r"""Implicitly restarted Lanczos method for the dominant eigenpairs, via ARPACK (Lehoucq,
    Sorensen, Yang, 1998) as wrapped by `scipy.sparse.linalg.eigsh`.

    The problem is solved in regular inverse mode with operator $Q^{-1}H$ in the $Q$-inner
    product, so that the eigenvectors are $Q$-orthonormal. Products are computed one at a time and
    sequentially, with a cost of typically a few multiples of `num_eigenvalues` evaluations of each
    action.
    """

    # ----------------------------------------------------------------------------------------------
    def __init__(self, settings: LanczosSettings | None = None) -> None:
        """Initialize the solver.

        Args:
            settings (LanczosSettings | None, optional): Settings. Defaults to `None`, which uses
                the defaults of `LanczosSettings`.
        """
        self._settings = LanczosSettings() if settings is None else settings

    # ----------------------------------------------------------------------------------------------
    @override
    def _solve(
        self,
        hessian_action: VectorAction,
        precision_action: VectorAction,
        covariance_action: VectorAction,
        size: int,
        num_eigenvalues: int,
    ) -> GeneralizedEigenpairs:
        if num_eigenvalues >= size:
            raise ValueError(
                f"Lanczos solver requires fewer eigenvalues than the parameter size {size}, "
                f"but {num_eigenvalues} were requested."
            )
        shape = (size, size)
        eigenvalues, eigenvectors = sla.eigsh(
            sla.LinearOperator(shape, matvec=hessian_action, dtype=np.float64),
            k=num_eigenvalues,
            M=sla.LinearOperator(shape, matvec=precision_action, dtype=np.float64),
            Minv=sla.LinearOperator(shape, matvec=covariance_action, dtype=np.float64),
            which="LA",
            tol=float(self._settings.tolerance),
            v0=np.random.default_rng(self._settings.seed).standard_normal(size),
        )
        descending_order = np.argsort(eigenvalues)[::-1]
        return GeneralizedEigenpairs(
            eigenvalues[descending_order], eigenvectors[:, descending_order]
        )


# ==================================================================================================
@dataclass(frozen=True)
class RandomizedDoublePassSettings:
    """Settings for `RandomizedDoublePassSolver`.

    The field constraints are validated on initialization.

    Attributes:
        oversampling (int): Number $p$ of sketch vectors beyond `num_eigenvalues`. Defaults to
            `10`, the value suggested by Saibaba et al. (2016).
        seed (int): Seed of the Gaussian sketch. Defaults to `0`.
    """

    oversampling: NonNegativeInt = 10
    seed: int = 0


# ==================================================================================================
class RandomizedDoublePassSolver(GeneralizedEigensolver):
    r"""Randomized double-pass algorithm for the dominant eigenpairs (Saibaba, Lee, Kitanidis,
    2016, Algorithm 3; see also `doublePassG` in hIPPYlib, Villa, Petra, Ghattas, 2021).

    1. Sketch the range of $Q^{-1}H$ with a Gaussian matrix $\Omega \in \mathbb{R}^{n\times(k+p)}$,
       $Y = Q^{-1}H\Omega$ (first pass).
    2. $Q$-orthonormalize, $Z^TQZ = I$ with $\mathrm{span}(Z) = \mathrm{span}(Y)$.
    3. Project, $T = Z^THZ$, and diagonalize $T = U\Lambda U^T$ (second pass). The eigenpairs are
       $(\lambda_i, ZU_i)$.

    Unlike [`LanczosSolver`][ls_bayesian.lowrank.eigensolvers.LanczosSolver], the products are
    independent and can be evaluated in batches by the caller, at a fixed cost of $2(k+p)$ products
    with $H$. The result is accurate for the eigenvalues that are well separated from the
    discarded tail of the spectrum, so oversampling should be chosen accordingly.

    Deviations: (i) the $Q$-orthonormalization is a strategy, see
    [`PrecisionOrthonormalizer`][ls_bayesian.lowrank.orthonormalization.PrecisionOrthonormalizer].
    The default uses the Gram matrix, hIPPYlib's modified Gram-Schmidt is available. Both drop
    numerically dependent columns of the sketch, where hIPPYlib zeroes them, so the basis can have
    fewer than `num_eigenvalues + oversampling` columns, e.g. if that exceeds the rank of $H$, and
    fewer than `num_eigenvalues` eigenpairs are then returned. (ii) hIPPYlib offers power
    iterations on the sketch; this solver always uses a single pass.

    The sketch is $Q$-orthonormalized by a
    [`PrecisionOrthonormalizer`][ls_bayesian.lowrank.orthonormalization.PrecisionOrthonormalizer].
    """

    # ----------------------------------------------------------------------------------------------
    def __init__(
        self,
        settings: RandomizedDoublePassSettings | None = None,
        orthonormalizer: PrecisionOrthonormalizer | None = None,
    ) -> None:
        """Initialize the solver.

        Args:
            settings (RandomizedDoublePassSettings | None, optional): Settings. Defaults to
                `None`, which uses the defaults of `RandomizedDoublePassSettings`.
            orthonormalizer (PrecisionOrthonormalizer | None, optional): Strategy of the
                $Q$-orthonormalization of the sketch. Defaults to `None`, which uses a
                `GramMatrixOrthonormalizer` with its default settings.
        """
        self._settings = RandomizedDoublePassSettings() if settings is None else settings
        self._orthonormalizer = (
            GramMatrixOrthonormalizer() if orthonormalizer is None else orthonormalizer
        )

    # ----------------------------------------------------------------------------------------------
    @override
    def _solve(
        self,
        hessian_action: VectorAction,
        precision_action: VectorAction,
        covariance_action: VectorAction,
        size: int,
        num_eigenvalues: int,
    ) -> GeneralizedEigenpairs:
        gaussian_matrix = _draw_gaussian_sketch(
            size, num_eigenvalues, self._settings.oversampling, self._settings.seed
        )
        sketch = apply_columnwise(
            lambda column: covariance_action(hessian_action(column)), gaussian_matrix
        )
        basis = self._orthonormalizer.orthonormalize(sketch, precision_action)
        projected_hessian = basis.T @ apply_columnwise(hessian_action, basis)
        return _dominant_eigenpairs_of_projection(projected_hessian, basis, num_eigenvalues)


# ==================================================================================================
@dataclass(frozen=True)
class RandomizedSinglePassSettings:
    """Settings for `RandomizedSinglePassSolver`.

    The field constraints are validated on initialization.

    Attributes:
        oversampling (int): Number $p$ of sketch vectors beyond `num_eigenvalues`. Defaults to
            `20`, the value used in the algorithm boxes of Saibaba et al. (2016).
        seed (int): Seed of the Gaussian sketch. Defaults to `0`.
    """

    oversampling: NonNegativeInt = 20
    seed: int = 0


# ==================================================================================================
class RandomizedSinglePassSolver(GeneralizedEigensolver):
    r"""Randomized single-pass algorithm for the dominant eigenpairs (Saibaba, Lee, Kitanidis,
    2016, Algorithm 7).

    1. Sketch with a Gaussian matrix $\Omega \in \mathbb{R}^{n\times(k+p)}$, $\bar Y = H\Omega$
       and $Y = Q^{-1}\bar Y$.
    2. $Q$-orthonormalize, $Z^TQZ = I$ with $\mathrm{span}(Z) = \mathrm{span}(Y)$.
    3. Recover the projected Hessian $T \approx Z^THZ$ from the stored sketch without another
       product with $H$. From $H \approx QZ\,T\,Z^TQ$ follows
       $\Omega^T H\Omega = \Omega^T\bar Y \approx F T F^T$ with $F = \Omega^TQZ$, so that
       $T = F^{+}(\Omega^T\bar Y)F^{+T}$.
    4. Diagonalize $T = U\Lambda U^T$. The eigenpairs are $(\lambda_i, ZU_i)$.

    This needs only $k+p$ products with $H$, half of the
    [`RandomizedDoublePassSolver`][ls_bayesian.lowrank.eigensolvers.RandomizedDoublePassSolver].
    The price is accuracy: the additional error in $T$ is bounded by
    $2\varepsilon\sqrt{\kappa(Q)}\,\sigma_{\max}^2(\Omega)/\sigma_{\min}^2(F)$ (Theorem 2 of Saibaba
    et al., 2016), with $\sigma_{\max}(\Omega) \sim \sqrt{n}$, so it deteriorates with the
    parameter size and the conditioning of $Q$ (e.g. under mesh refinement). Expect larger errors
    than for the double pass at the same sketch size, and increase `oversampling` accordingly.
    The paper's Nyström variant (Algorithm 8) is more accurate but needs $2(k+p)$ products with
    $H$, so it does not save cost.

    Deviation: the paper inverts $F$, which is square. Here $F^+$ is the pseudo-inverse, computed
    by a least-squares solve, as the $Q$-orthonormalization drops numerically null directions of a
    rank-deficient sketch (see
    [`RandomizedDoublePassSolver`][ls_bayesian.lowrank.eigensolvers.RandomizedDoublePassSolver]),
    which makes $F$ rectangular. Both solves reduce to the paper's formula otherwise.

    The sketch is $Q$-orthonormalized by a
    [`PrecisionOrthonormalizer`][ls_bayesian.lowrank.orthonormalization.PrecisionOrthonormalizer].
    """

    # ----------------------------------------------------------------------------------------------
    def __init__(
        self,
        settings: RandomizedSinglePassSettings | None = None,
        orthonormalizer: PrecisionOrthonormalizer | None = None,
    ) -> None:
        """Initialize the solver.

        Args:
            settings (RandomizedSinglePassSettings | None, optional): Settings. Defaults to
                `None`, which uses the defaults of `RandomizedSinglePassSettings`.
            orthonormalizer (PrecisionOrthonormalizer | None, optional): Strategy of the
                $Q$-orthonormalization of the sketch. Defaults to `None`, which uses a
                `GramMatrixOrthonormalizer` with its default settings.
        """
        self._settings = RandomizedSinglePassSettings() if settings is None else settings
        self._orthonormalizer = (
            GramMatrixOrthonormalizer() if orthonormalizer is None else orthonormalizer
        )

    # ----------------------------------------------------------------------------------------------
    @override
    def _solve(
        self,
        hessian_action: VectorAction,
        precision_action: VectorAction,
        covariance_action: VectorAction,
        size: int,
        num_eigenvalues: int,
    ) -> GeneralizedEigenpairs:
        gaussian_matrix = _draw_gaussian_sketch(
            size, num_eigenvalues, self._settings.oversampling, self._settings.seed
        )
        hessian_sketch = apply_columnwise(hessian_action, gaussian_matrix)
        basis = self._orthonormalizer.orthonormalize(
            apply_columnwise(covariance_action, hessian_sketch), precision_action
        )
        sketch_hessian_sketch = gaussian_matrix.T @ hessian_sketch
        sketch_hessian_sketch = 0.5 * (sketch_hessian_sketch + sketch_hessian_sketch.T)
        sketch_precision_basis = gaussian_matrix.T @ apply_columnwise(precision_action, basis)
        # T = F^+ (Omega^T H Omega) F^{+T}; the second solve returns T^T = T (symmetric input).
        left_solved = np.linalg.lstsq(sketch_precision_basis, sketch_hessian_sketch, rcond=None)[0]
        projected_hessian = np.linalg.lstsq(sketch_precision_basis, left_solved.T, rcond=None)[0]
        return _dominant_eigenpairs_of_projection(projected_hessian, basis, num_eigenvalues)


# ==================================================================================================
def _draw_gaussian_sketch(
    size: int, num_eigenvalues: int, oversampling: int, seed: int
) -> np.ndarray[tuple[int, int], np.dtype[np.float64]]:
    """Draw the Gaussian matrix with `num_eigenvalues + oversampling` columns of the randomized
    solvers.

    Raises:
        ValueError: If the sketch has more columns than the parameter size.
    """
    sketch_size = num_eigenvalues + oversampling
    if sketch_size > size:
        raise ValueError(
            f"Sketch size {sketch_size} (num_eigenvalues + oversampling) exceeds the "
            f"parameter size {size}."
        )
    return np.random.default_rng(seed).standard_normal((size, sketch_size))


# --------------------------------------------------------------------------------------------------
def _dominant_eigenpairs_of_projection(
    projected_hessian: np.ndarray[tuple[int, int], np.dtype[np.float64]],
    basis: np.ndarray[tuple[int, int], np.dtype[np.float64]],
    num_eigenvalues: int,
) -> GeneralizedEigenpairs:
    r"""Eigenpairs $(\lambda_i, ZU_i)$ of $T = U\Lambda U^T$ for the `num_eigenvalues` largest
    eigenvalues, with the $Q$-orthonormal `basis` $Z$ and the (symmetrized) projection
    $T \approx Z^THZ$."""
    eigenvalues, rotation = np.linalg.eigh(0.5 * (projected_hessian + projected_hessian.T))
    descending_order = np.argsort(eigenvalues)[::-1][:num_eigenvalues]
    return GeneralizedEigenpairs(
        eigenvalues[descending_order], basis @ rotation[:, descending_order]
    )
