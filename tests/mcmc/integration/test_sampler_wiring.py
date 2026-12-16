from pathlib import Path

import numpy as np
import pytest

from ls_bayesian.mcmc.output import AcceptanceQoI, RunningMeanStatistic, build
from ls_bayesian.mcmc.sampler import Sampler, SamplerSettings
from ls_bayesian.mcmc.storage import MCMCStorage, NumpyStorage, ZarrStorage
from tests.mcmc import helpers

pytestmark = pytest.mark.integration

_NUM_SAMPLES = 200


# ==================================================================================================
@pytest.mark.parametrize("storage_kind", ["numpy", "zarr"])
def test_sampler_runs_algorithm_end_to_end_with_storage_and_outputs(
    storage_kind: str, tmp_path: Path
) -> None:
    """`Sampler` only calls `algorithm.compute_step`, so one algorithm suffices; this is the test
    exercising the real `Sampler`/`MCMCOutput`/storage wiring end-to-end, for both storages."""
    setup = helpers.create_quadratic_gaussian_setup(seed=100)
    algorithm = helpers.build_mala(setup, step_width=0.2)
    storage: MCMCStorage = (
        NumpyStorage() if storage_kind == "numpy" else ZarrStorage(tmp_path, chunk_size=64)
    )
    acceptance_output = build(AcceptanceQoI(), RunningMeanStatistic())
    settings = SamplerSettings(
        num_samples=_NUM_SAMPLES, store_interval=1, log_interval=_NUM_SAMPLES
    )
    initial_state = np.random.default_rng(101).standard_normal(helpers.STATE_DIM)

    Sampler(algorithm, storage=storage, outputs=[acceptance_output]).run(
        initial_state, settings, seed=102
    )

    stored = np.asarray(storage.values)
    assert stored.shape == (_NUM_SAMPLES, helpers.STATE_DIM)
    np.testing.assert_array_equal(stored[0], initial_state)
    assert 0.0 <= acceptance_output.value <= 1.0
