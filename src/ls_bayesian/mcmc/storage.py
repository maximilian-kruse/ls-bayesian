"""Storage backends for MCMC samples.

Types:
    SampleArray: Samples of a chain, a NumPy or a Zarr array.

Classes:
    MCMCStorage: ABC interface for sample storage.
    NumpyStorage: In-memory storage.
    ZarrStorage: Chunked, disk-backed storage via Zarr.

Functions:
    iterate_sample_blocks: Blocks of consecutive samples of a `SampleArray`, all components.
    read_columns: The samples of a subset of the components of a `SampleArray`.
"""

from abc import ABC, abstractmethod
from collections.abc import Iterator
from pathlib import Path
from typing import Annotated, override

import numpy as np
import zarr
from beartype.vale import Is

from ls_bayesian.mcmc.measures import Vector

# Samples of shape `(num_samples, num_components)`: in memory (`NumpyStorage`) or lazily read slice
# by slice from disk (`ZarrStorage`), so that a chain larger than memory can be processed in blocks.
SampleArray = np.ndarray | zarr.Array

# Name of the array holding the samples inside the Zarr group of a `ZarrStorage`.
_SAMPLES_ARRAY_NAME = "data"


# ==================================================================================================
class MCMCStorage(ABC):
    """ABC interface for MCMC sample storage.

    `values` is typed as a `SampleArray`, not as one array type: different backends hand back
    fundamentally different arrays (an in-memory NumPy array vs. a lazy, on-disk Zarr array), and
    forcing one common type would require materializing a disk-backed dataset in memory.
    Implementations must ensure `values` reflects every sample stored so far, including any not
    yet flushed to a backing store, and must return `None` if no sample has been stored yet.

    A backend that buffers samples before writing them to a backing store (e.g. `ZarrStorage`)
    only guarantees durability up to the last `flush()`; callers that need every stored sample to
    survive a crash must call `flush()` themselves once done storing.

    Methods:
        store: Store one sample.
        flush: Flush any buffered samples to their backing store.

    Attributes:
        values (SampleArray | None): All stored samples, in a backend-specific array type, or
            `None` if empty.
    """

    # ----------------------------------------------------------------------------------------------
    @abstractmethod
    def store(self, sample: Vector) -> None:
        """Store one sample.

        Args:
            sample (Vector): Sample to store.
        """

    # ----------------------------------------------------------------------------------------------
    @property
    @abstractmethod
    def values(self) -> SampleArray | None:
        """Return all stored samples, in a backend-specific array type, or `None` if empty."""

    # ----------------------------------------------------------------------------------------------
    @abstractmethod
    def flush(self) -> None:
        """Flush any buffered samples to their backing store."""


# ==================================================================================================
class NumpyStorage(MCMCStorage):
    """In-memory storage backed by a plain Python list, stacked into a NumPy array on demand.

    Methods:
        store: Store one sample.
        flush: No-op; `NumpyStorage` has no backing store to flush to.
    """

    # ----------------------------------------------------------------------------------------------
    def __init__(self) -> None:
        """Initialize empty storage."""
        self._samples: list[Vector] = []

    # ----------------------------------------------------------------------------------------------
    @override
    def store(self, sample: Vector) -> None:
        """Append `sample` to the in-memory buffer."""
        self._samples.append(sample)

    # ----------------------------------------------------------------------------------------------
    @property
    @override
    def values(self) -> np.ndarray[tuple[int, int], np.dtype[np.float64]] | None:
        """Return all stored samples, stacked along a new leading axis, as a NumPy array.

        Returns:
            np.ndarray[tuple[int, int], np.dtype[np.float64]] | None: Stored samples of shape
                `(num_samples, sample_dim)`, or `None` if no sample has been stored yet.
        """
        if not self._samples:
            return None
        return np.stack(self._samples, axis=0)

    # ----------------------------------------------------------------------------------------------
    @override
    def flush(self) -> None:
        """No-op; `NumpyStorage` has no backing store to flush to. Use `ZarrStorage` for
        disk-backed storage."""


# ==================================================================================================
class ZarrStorage(MCMCStorage):
    """Disk-backed storage via Zarr.

    `chunk_size` and `buffer_size` are independent: `chunk_size` is a Zarr storage-layout
    parameter (how many samples form one on-disk chunk, trading write/read granularity against
    compression and indexing overhead), while `buffer_size` controls only how many samples
    accumulate in memory before a write to disk is even attempted. A single `store()` call can
    therefore write less than one full chunk (Zarr fills it incrementally across calls) -- keeping
    `buffer_size` small does not require small on-disk chunks, and a large `chunk_size` does not
    force buffering that many samples in memory (and losing them if the process is interrupted
    before the next flush).

    The chunks also split the component axis, with `component_chunk_size` components each. The
    diagnostics in :py:obj:`ls_bayesian.mcmc.diagnostics` read the full
    series of a block of components, which with this layout reads only the chunks of that block
    instead of every chunk of the store.

    Methods:
        store: Buffer one sample, writing to disk once the buffer is full.
        flush: Write any buffered samples to disk.
        open_samples: Open the samples of a finished store read-only.
    """

    # ----------------------------------------------------------------------------------------------
    def __init__(
        self,
        save_directory: Path,
        chunk_size: int,
        component_chunk_size: int | None = None,
        buffer_size: int = 1,
        overwrite: bool = False,
    ) -> None:
        """Initialize the storage, creating (or opening) the Zarr store at `save_directory`.

        Args:
            save_directory (Path): Directory the Zarr store is created in. Missing directories,
                including `save_directory` itself, are created.
            chunk_size (int): Length of the on-disk Zarr chunk along the sample axis.
            buffer_size (int, optional): Number of samples accumulated in memory before writing to
                disk. Defaults to `1`, writing every sample immediately: the safe default, since a
                larger value trades durability (samples not yet written are lost if the process is
                interrupted) for fewer, larger writes.
            overwrite (bool, optional): Whether to overwrite an existing store at
                `save_directory`. Defaults to `False`, which appends to an existing store; its
                samples are then immediately available via `values`.
            component_chunk_size (int | None, optional): Length of the on-disk Zarr chunk along the
                component axis, at most the sample dimension. Chunks of 0.1 to 1 MB are a good
                size. Defaults to `None`, one chunk along the components.

        Raises:
            ValueError: If `chunk_size`, `buffer_size` or `component_chunk_size` is not greater
                than zero, or if an existing dataset at `save_directory` is chunked differently
                from `chunk_size` or `component_chunk_size`.
        """
        if chunk_size <= 0:
            raise ValueError(f"chunk_size must be greater than zero, got {chunk_size}.")
        if buffer_size <= 0:
            raise ValueError(f"buffer_size must be greater than zero, got {buffer_size}.")
        if component_chunk_size is not None and component_chunk_size <= 0:
            raise ValueError(
                f"component_chunk_size must be greater than zero, got {component_chunk_size}."
            )
        self._chunk_size = chunk_size
        self._component_chunk_size = component_chunk_size
        self._buffer_size = buffer_size
        self._buffer: list[Vector] = []
        store = zarr.storage.LocalStore(save_directory)
        self._root = zarr.open_group(store, mode="w" if overwrite else "a")
        self._dataset: zarr.Array | None = self._open_existing_dataset()

    # ----------------------------------------------------------------------------------------------
    @override
    def store(self, sample: Vector) -> None:
        """Buffer `sample`, writing to disk once `buffer_size` samples are buffered."""
        self._buffer.append(sample)
        if len(self._buffer) >= self._buffer_size:
            self.flush()

    # ----------------------------------------------------------------------------------------------
    @property
    @override
    def values(self) -> zarr.Array | None:
        """Flush any buffered samples, then return the full on-disk dataset.

        Returns:
            zarr.Array | None: The on-disk dataset, or `None` if no sample has been stored yet.
        """
        self.flush()
        return self._dataset

    # ----------------------------------------------------------------------------------------------
    @override
    def flush(self) -> None:
        """Write any buffered samples to disk, appending to the dataset if it already exists."""
        if not self._buffer:
            return
        chunk = np.stack(self._buffer, axis=0)
        self._buffer.clear()
        if self._dataset is None:
            self._dataset = self._create_dataset(chunk)
        else:
            self._dataset.append(chunk)

    # ----------------------------------------------------------------------------------------------
    @staticmethod
    def open_samples(save_directory: Path) -> zarr.Array:
        """Open the samples written by a `ZarrStorage` read-only, e.g. for postprocessing, without
        creating a storage object, which would open the store for appending.

        The array is read lazily, slice by slice, so a chain larger than memory can be processed
        block by block; see :py:obj:`ls_bayesian.mcmc.diagnostics`.

        Args:
            save_directory (Path): Directory of the Zarr store, i.e. the `save_directory` the
                `ZarrStorage` was created with.

        Returns:
            zarr.Array: The samples, shape `(num_samples, sample_dim)`.

        Raises:
            FileNotFoundError: If `save_directory` holds no store with samples.
        """
        if not save_directory.is_dir():
            raise FileNotFoundError(f"No Zarr store at {save_directory}.")
        root = zarr.open_group(zarr.storage.LocalStore(save_directory, read_only=True), mode="r")
        if _SAMPLES_ARRAY_NAME not in root:
            raise FileNotFoundError(f"The Zarr store at {save_directory} holds no samples.")
        return root[_SAMPLES_ARRAY_NAME]

    # ----------------------------------------------------------------------------------------------
    def _open_existing_dataset(self) -> zarr.Array | None:
        """Open the on-disk dataset if the store already holds one, else return `None`.

        Unlike creating a new dataset, opening an existing one needs no sample: its shape, chunking
        and dtype are stored on disk.

        Raises:
            ValueError: If the existing dataset is chunked differently from `chunk_size`.
        """
        if _SAMPLES_ARRAY_NAME not in self._root:
            return None
        dataset = self._root[_SAMPLES_ARRAY_NAME]
        existing_chunk_size = dataset.chunks[0]
        if existing_chunk_size != self._chunk_size:
            raise ValueError(
                f"chunk_size {self._chunk_size} does not match the existing dataset's chunk size "
                f"{existing_chunk_size}."
            )
        if self._component_chunk_size is not None and dataset.chunks[1] != min(
            self._component_chunk_size, dataset.shape[1]
        ):
            raise ValueError(
                f"component_chunk_size {self._component_chunk_size} does not match the existing "
                f"dataset's component chunk size {dataset.chunks[1]}."
            )
        return dataset

    # ----------------------------------------------------------------------------------------------
    def _create_dataset(
        self, first_chunk: np.ndarray[tuple[int, int], np.dtype[np.float64]]
    ) -> zarr.Array:
        """Create the on-disk dataset and write `first_chunk` to it.

        Creation is deferred to the first flush because the sample shape and dtype are only known
        once the first sample has been stored.
        """
        sample_dim = first_chunk.shape[1]
        component_chunk_size = (
            sample_dim
            if self._component_chunk_size is None
            else min(self._component_chunk_size, sample_dim)
        )
        dataset = self._root.create_array(
            _SAMPLES_ARRAY_NAME,
            shape=(0, sample_dim),
            chunks=(self._chunk_size, component_chunk_size),
            dtype=first_chunk.dtype,
        )
        dataset.append(first_chunk)
        return dataset


# ==================================================================================================
def iterate_sample_blocks(
    samples: SampleArray,
    burn_in: int,
    block_size: Annotated[int, Is[lambda value: value > 0]],
) -> Iterator[np.ndarray[tuple[int, int], np.dtype[np.float64]]]:
    """Iterate over blocks of consecutive samples after the burn-in, all components.

    For statistics that are accumulated over the sample axis, such as means, so that a chain on disk
    never has to fit in memory: only one block is read at a time.

    Args:
        samples (SampleArray): Samples, shape `(num_samples, num_components)`.
        burn_in (int): Number of leading samples to skip.
        block_size (int): Number of samples per block; the last block may be shorter.

    Yields:
        np.ndarray: A block of shape `(<= block_size, num_components)`, `float64`.

    Raises:
        ValueError: If `burn_in` is not in `[0, num_samples)`.
    """
    num_samples = samples.shape[0]
    if not 0 <= burn_in < num_samples:
        raise ValueError(f"burn_in must be in [0, {num_samples}), got {burn_in}.")
    for first in range(burn_in, num_samples, block_size):
        yield np.asarray(samples[first : min(first + block_size, num_samples)], dtype=np.float64)


# --------------------------------------------------------------------------------------------------
def read_columns(
    samples: SampleArray,
    burn_in: int,
    components: np.ndarray[tuple[int], np.dtype[np.integer]],
) -> np.ndarray[tuple[int, int], np.dtype[np.float64]]:
    """Read the samples after the burn-in of a subset of the components, in the given order.

    For statistics of selected components of a chain on disk: a Zarr array reads only the chunks
    that contain them.

    Args:
        samples (SampleArray): Samples, shape `(num_samples, num_components)`.
        burn_in (int): Number of leading samples to skip.
        components (np.ndarray): Integer component indices, shape `(num_selected,)`.

    Returns:
        np.ndarray: Shape `(num_samples - burn_in, num_selected)`, `float64`, C-contiguous.

    Raises:
        ValueError: If `burn_in` is not in `[0, num_samples)` or an index is outside the
            components of `samples`.
    """
    num_samples, num_components = samples.shape
    if not 0 <= burn_in < num_samples:
        raise ValueError(f"burn_in must be in [0, {num_samples}), got {burn_in}.")
    if components.size and (components.min() < 0 or components.max() >= num_components):
        raise ValueError(
            f"Component indices range over [{components.min()}, {components.max()}], but the "
            f"samples have {num_components} components."
        )
    if isinstance(samples, zarr.Array):
        block = samples.oindex[burn_in:, components]
    else:
        block = samples[burn_in:][:, components]
    # C-contiguous for every backend, so that results do not depend on the memory layout
    return np.ascontiguousarray(block, dtype=np.float64)
