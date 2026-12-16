r"""Orthonormalization of a set of vectors in the inner product of a precision operator.

The randomized eigensolvers need a basis $Z$ of the span of a sketch $Y$ with $Z^TQZ = I$ for the
precision $Q$. Both strategies drop numerically dependent columns of $Y$, so the basis can have
fewer columns than $Y$, e.g. if the sketch is wider than the rank of the Hessian.

Classes:
    PrecisionOrthonormalizer: ABC strategy interface for the orthonormalization.
    GramMatrixOrthonormalizerSettings: Settings of the Gram matrix orthonormalization.
    GramMatrixOrthonormalizer: Eigendecomposition of the Gram matrix $Y^TQY$.
    ModifiedGramSchmidtOrthonormalizerSettings: Settings of modified Gram-Schmidt.
    ModifiedGramSchmidtOrthonormalizer: Modified Gram-Schmidt with re-orthogonalization.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from numbers import Real
from typing import Annotated, override

import numpy as np
from beartype.vale import Is

from ls_bayesian.lowrank.interfaces import VectorAction, apply_columnwise


# ==================================================================================================
class PrecisionOrthonormalizer(ABC):
    r"""ABC strategy interface for orthonormalization in the inner product of a precision $Q$.

    Methods:
        orthonormalize: Compute a $Q$-orthonormal basis of the span of given vectors.
    """

    # ----------------------------------------------------------------------------------------------
    @abstractmethod
    def orthonormalize(
        self,
        vectors: np.ndarray[tuple[int, int], np.dtype[np.float64]],
        precision_action: VectorAction,
    ) -> np.ndarray[tuple[int, int], np.dtype[np.float64]]:
        r"""Compute a basis $Z$ of the span of the columns of $Y$ with $Z^TQZ = I$.

        Args:
            vectors (np.ndarray[tuple[int, int], np.dtype[np.float64]]): Matrix $Y$ with the
                vectors as columns, shape `(parameter_size, num_vectors)`.
            precision_action (VectorAction): Product with the symmetric positive definite
                precision $Q$.

        Returns:
            np.ndarray[tuple[int, int], np.dtype[np.float64]]: Basis as columns, shape
                `(parameter_size, rank)` with `rank <= num_vectors`, the number of columns that
                are not numerically dependent on the others.
        """


# ==================================================================================================
@dataclass(frozen=True)
class GramMatrixOrthonormalizerSettings:
    r"""Settings for `GramMatrixOrthonormalizer`.

    The field constraints are validated on initialization.

    Attributes:
        relative_eigenvalue_tolerance (Real): Eigenvalues of the Gram matrix below this multiple
            of the largest one are discarded. Eigenvalues of a Gram matrix are only accurate
            relative to the largest one, to about machine precision, so smaller ones are
            numerical noise: the sketched subspace is rank deficient, e.g. if the Hessian has a
            lower rank than the sketch size. Defaults to `1e-12`, a few thousand times machine
            precision for `float64`.
        num_passes (int): Number of times the orthonormalization is applied. The Gram matrix
            squares the condition number of $Y$, so one pass leaves an orthonormality error of
            the order of the squared condition number times machine precision, and a second
            repeats it on the nearly orthonormal result. Defaults to `2`.
    """

    relative_eigenvalue_tolerance: Annotated[Real, Is[lambda x: 0 < x < 1]] = 1e-12
    num_passes: Annotated[int, Is[lambda x: x > 0]] = 2


# ==================================================================================================
class GramMatrixOrthonormalizer(PrecisionOrthonormalizer):
    r"""Orthonormalization with the eigendecomposition of the Gram matrix.

    With $Y^TQY = G\Sigma G^T$, the basis is $Z = YG\Sigma^{-1/2}$ for the eigenvalues above
    `relative_eigenvalue_tolerance` times the largest one, see
    `GramMatrixOrthonormalizerSettings`. Needs `num_vectors` applications of $Q$ per pass, which
    are independent of each other and can be batched by the caller, and no sequential dependency
    between the columns.
    """

    # ----------------------------------------------------------------------------------------------
    def __init__(self, settings: GramMatrixOrthonormalizerSettings | None = None) -> None:
        """Initialize the orthonormalizer.

        Args:
            settings (GramMatrixOrthonormalizerSettings | None, optional): Settings. Defaults to
                `None`, which uses the defaults of `GramMatrixOrthonormalizerSettings`.
        """
        self._settings = GramMatrixOrthonormalizerSettings() if settings is None else settings

    # ----------------------------------------------------------------------------------------------
    @override
    def orthonormalize(
        self,
        vectors: np.ndarray[tuple[int, int], np.dtype[np.float64]],
        precision_action: VectorAction,
    ) -> np.ndarray[tuple[int, int], np.dtype[np.float64]]:
        for _ in range(self._settings.num_passes):
            gram_matrix = vectors.T @ apply_columnwise(precision_action, vectors)
            gram_eigenvalues, gram_eigenvectors = np.linalg.eigh(
                0.5 * (gram_matrix + gram_matrix.T)
            )
            retained = gram_eigenvalues > float(
                self._settings.relative_eigenvalue_tolerance
            ) * np.max(gram_eigenvalues, initial=0.0)
            vectors = vectors @ (
                gram_eigenvectors[:, retained] / np.sqrt(gram_eigenvalues[retained])
            )
        return vectors


# ==================================================================================================
@dataclass(frozen=True)
class ModifiedGramSchmidtOrthonormalizerSettings:
    r"""Settings for `ModifiedGramSchmidtOrthonormalizer`.

    The field constraints are validated on initialization.

    Attributes:
        relative_residual_tolerance (Real): A column whose component outside the span of the
            previous columns is smaller than this fraction of its own norm is numerically
            dependent on them and dropped. The rounding error of the projection is of the order
            of machine precision, far below the default, while a relative residual of the order
            of its square root already limits the orthogonality of the normalized vector.
            Defaults to `1e-8`, about the square root of machine precision for `float64`.
        num_passes (int): Number of orthogonalization passes per column. "Twice is enough"
            (Giraud, Langou, Rozloznik, van den Eshof, 2005; Kahan-Parlett): a second pass
            restores orthogonality to machine precision, further passes add nothing. Defaults to
            `2`.
    """

    relative_residual_tolerance: Annotated[Real, Is[lambda x: 0 < x < 1]] = 1e-8
    num_passes: Annotated[int, Is[lambda x: x > 0]] = 2


# ==================================================================================================
class ModifiedGramSchmidtOrthonormalizer(PrecisionOrthonormalizer):
    r"""Modified Gram-Schmidt with re-orthogonalization in the $Q$-inner product.

    The columns are processed in order. Each is orthogonalized against the accepted basis
    vectors $z_i$ one after another, $y \leftarrow y - (z_i^TQy)z_i$, in `num_passes` passes,
    and normalized with $\|y\|_Q = \sqrt{y^TQy}$. A numerically dependent column is dropped, see
    `ModifiedGramSchmidtOrthonormalizerSettings`. This is the orthonormalization of hIPPYlib's
    `MultiVector` (Villa, Petra, Ghattas, 2021), except that it drops the column, where hIPPYlib
    zeroes it.

    The product $Qy$ is applied once per column, and is then updated alongside $y$ with the
    stored products $Qz_i$, so no further applications of $Q$ are needed. Unlike the
    [`GramMatrixOrthonormalizer`][ls_bayesian.lowrank.orthonormalization.GramMatrixOrthonormalizer],
    the applications of $Q$ are sequential, but the squared condition number does not enter, so
    the basis is accurate also for strongly dependent columns.
    """

    # ----------------------------------------------------------------------------------------------
    def __init__(self, settings: ModifiedGramSchmidtOrthonormalizerSettings | None = None) -> None:
        """Initialize the orthonormalizer.

        Args:
            settings (ModifiedGramSchmidtOrthonormalizerSettings | None, optional): Settings.
                Defaults to `None`, which uses the defaults of
                `ModifiedGramSchmidtOrthonormalizerSettings`.
        """
        self._settings = (
            ModifiedGramSchmidtOrthonormalizerSettings() if settings is None else settings
        )

    # ----------------------------------------------------------------------------------------------
    @override
    def orthonormalize(
        self,
        vectors: np.ndarray[tuple[int, int], np.dtype[np.float64]],
        precision_action: VectorAction,
    ) -> np.ndarray[tuple[int, int], np.dtype[np.float64]]:
        basis: list[np.ndarray[tuple[int], np.dtype[np.float64]]] = []
        precision_basis: list[np.ndarray[tuple[int], np.dtype[np.float64]]] = []
        # The columns depend on each other sequentially, so the loop cannot be vectorized.
        for column in vectors.T:
            residual = column.astype(np.float64, copy=True)
            precision_residual = precision_action(residual)
            original_norm = np.sqrt(max(residual @ precision_residual, 0.0))
            for _ in range(self._settings.num_passes):
                for basis_vector, precision_basis_vector in zip(
                    basis, precision_basis, strict=True
                ):
                    coefficient = basis_vector @ precision_residual
                    residual -= coefficient * basis_vector
                    precision_residual -= coefficient * precision_basis_vector
            norm = np.sqrt(max(residual @ precision_residual, 0.0))
            if norm > float(self._settings.relative_residual_tolerance) * original_norm:
                basis.append(residual / norm)
                precision_basis.append(precision_residual / norm)
        if not basis:
            return np.empty((vectors.shape[0], 0))
        return np.column_stack(basis)
