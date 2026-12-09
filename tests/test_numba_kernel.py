from dataclasses import fields
from pathlib import Path

import numpy as np
import pytest

numba = pytest.importorskip("numba")

from experiments.numba_kernel import (  # noqa: E402
    BatchOutputs,
    BatchExecutionError,
    _kernel_arguments,
    allocate_batch_outputs,
    execute_numba_batch,
    run_batch_parallel_kernel,
    run_batch_sequential_kernel,
)
from experiments.randomization import (  # noqa: E402
    CommonInput,
    common_randomness_sha256,
    generate_all_randomness,
    pack_common_inputs,
)
from experiments.configuration import (  # noqa: E402
    ConfigurationKey,
    ScenarioIdentity,
    ScenarioWorkItem,
    build_configurations,
)
from experiments.scheduler import ScenarioBatch  # noqa: E402


_N_AGENTS = 10
_N_STEPS = 8
_INITIAL_WEALTH = 1.75
_SNAPSHOT_STEPS = np.array([0, 2, 4, 8], dtype=np.int64)


def _packed_batch(
    scenario_specs: tuple[tuple[int, int], ...],
    *,
    seed: int,
) -> tuple[ScenarioBatch, object]:
    random_inputs = generate_all_randomness(
        base_seed=seed,
        n_realizations=2,
        n_agents=_N_AGENTS,
        n_steps=_N_STEPS,
    )
    loaded: dict[int, CommonInput] = {}
    for realization_id, (randomness, mobility_tiebreak) in enumerate(random_inputs):
        common_hash = common_randomness_sha256(
            randomness,
            mobility_tiebreak,
            {"seed": seed, "realization_id": realization_id},
        )
        loaded[realization_id] = CommonInput(
            randomness=randomness,
            mobility_tiebreak=mobility_tiebreak,
            common_hash=common_hash,
        )

    configurations = build_configurations()
    items = tuple(
        ScenarioWorkItem(
            identity=ScenarioIdentity(realization_id, configurations[configuration_index].tag),
            key=configurations[configuration_index],
            output_path=Path(f"scenario-{realization_id}-{configuration_index}.npz"),
            common_hash=loaded[realization_id].common_hash,
        )
        for realization_id, configuration_index in scenario_specs
    )
    scenario_batch = ScenarioBatch(items)
    return scenario_batch, pack_common_inputs(scenario_batch.items, loaded)


def _assert_all_output_buffers_equal(
    sequential: BatchOutputs,
    parallel: BatchOutputs,
) -> None:
    for output_field in fields(BatchOutputs):
        sequential_buffer = getattr(sequential, output_field.name)
        parallel_buffer = getattr(parallel, output_field.name)
        np.testing.assert_array_equal(
            sequential_buffer,
            parallel_buffer,
            err_msg=f"buffer divergente: {output_field.name}",
        )


def _run_dispatcher(
    packed: object,
    *,
    parallel: bool,
    parallel_workers: int | None = None,
) -> BatchOutputs:
    outputs = allocate_batch_outputs(
        packed.batch_size,
        packed.aversion.shape[1],
        packed.pairs.shape[1],
        _SNAPSHOT_STEPS.shape[0],
    )
    arguments = _kernel_arguments(
        packed.scenario_common_index,
        packed.regime_codes,
        packed.tax_rates,
        _INITIAL_WEALTH,
        packed.aversion,
        packed.pairs,
        packed.first_agent_wins,
        _SNAPSHOT_STEPS,
        outputs,
    )
    previous_threads = int(numba.get_num_threads())
    try:
        if parallel:
            assert parallel_workers is not None
            numba.set_num_threads(min(parallel_workers, packed.batch_size, numba.config.NUMBA_NUM_THREADS))
            run_batch_parallel_kernel(*arguments)
        else:
            run_batch_sequential_kernel(*arguments)
    finally:
        if parallel:
            numba.set_num_threads(previous_threads)
    return outputs


@pytest.mark.parametrize(
    ("scenario_specs", "parallel_workers"),
    [
        (((0, 0), (0, 1), (0, 5), (1, 2)), 2),
        (((1, 8), (0, 3), (1, 0)), 4),
    ],
)
def test_sequential_and_parallel_dispatchers_match_all_output_buffers(
    scenario_specs: tuple[tuple[int, int], ...],
    parallel_workers: int,
) -> None:
    """The two dispatchers must be byte-identical for the same packed batch."""
    scenario_batch, packed = _packed_batch(scenario_specs, seed=20250306)
    input_snapshots = {
        name: np.array(getattr(packed, name), copy=True)
        for name in ("aversion", "pairs", "first_agent_wins", "mobility_tiebreak")
    }

    sequential = _run_dispatcher(packed, parallel=False)
    parallel = _run_dispatcher(
        packed,
        parallel=True,
        parallel_workers=parallel_workers,
    )

    assert scenario_batch.batch_size == sequential.batch_size == parallel.batch_size
    _assert_all_output_buffers_equal(sequential, parallel)
    assert all(
        np.array_equal(getattr(packed, name), before)
        for name, before in input_snapshots.items()
    )


def test_parallel_dispatch_restores_thread_mask_and_bounds_physical_threads(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Parallel execution uses no more than its batch slots and restores the mask."""
    _, packed = _packed_batch(((0, 0), (0, 5), (1, 1)), seed=9137)
    module = __import__("experiments.numba_kernel", fromlist=["set_num_threads"])
    original_set_num_threads = module.set_num_threads
    previous_threads = int(module.get_num_threads())
    observed_masks: list[int] = []

    def recording_set_num_threads(value: int) -> None:
        observed_masks.append(int(value))
        original_set_num_threads(value)

    monkeypatch.setattr(module, "set_num_threads", recording_set_num_threads)
    execute_numba_batch(
        packed,
        max_workers=8,
        initial_wealth=_INITIAL_WEALTH,
        snapshot_steps=_SNAPSHOT_STEPS,
    )

    runtime_limit = int(numba.config.NUMBA_NUM_THREADS)
    assert observed_masks == [min(8, packed.batch_size, runtime_limit), previous_threads]
    assert module.get_num_threads() == previous_threads


def test_batch_larger_than_worker_bound_is_rejected_before_dispatch() -> None:
    """The coordinator must not silently exceed the requested logical bound."""
    _, packed = _packed_batch(((0, 0), (0, 1), (0, 5)), seed=44)

    with pytest.raises(ValueError, match="não pode exceder max_workers"):
        execute_numba_batch(
            packed,
            max_workers=2,
            initial_wealth=_INITIAL_WEALTH,
            snapshot_steps=_SNAPSHOT_STEPS,
        )


def test_parallel_runtime_failure_also_restores_thread_mask(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A dispatcher failure cannot leave a reduced Numba mask behind."""
    _, packed = _packed_batch(((0, 0), (1, 1)), seed=71)
    module = __import__("experiments.numba_kernel", fromlist=["run_batch_parallel_kernel"])
    previous_threads = int(module.get_num_threads())

    def fail_parallel_kernel(*args: object) -> None:
        raise RuntimeError("synthetic dispatcher failure")

    monkeypatch.setattr(module, "run_batch_parallel_kernel", fail_parallel_kernel)
    with pytest.raises(BatchExecutionError, match="falha do runtime Numba"):
        execute_numba_batch(
            packed,
            max_workers=2,
            initial_wealth=_INITIAL_WEALTH,
            snapshot_steps=_SNAPSHOT_STEPS,
        )

    assert module.get_num_threads() == previous_threads


from config import SimulationConfig
from simulation.engine import SimulationResult, run_simulation


_DIFFERENTIAL_SNAPSHOT_CASES = (
    (2, (0, 5, 8)),
    (3, (0, 2, 7, 8)),
    (5, (0, 3, 6, 8)),
)


def _differential_snapshot_steps(
    snapshot_interval: int,
    required_snapshot_steps: tuple[int, ...],
) -> np.ndarray:
    return np.array(
        sorted(
            set(range(0, _N_STEPS + 1, snapshot_interval))
            | set(required_snapshot_steps)
            | {0, _N_STEPS}
        ),
        dtype=np.int64,
    )


def _assert_output_matches_reference(
    outputs: BatchOutputs,
    row: int,
    reference: SimulationResult,
    expected_steps: np.ndarray,
) -> None:
    result = reference
    np.testing.assert_array_equal(outputs.status_code[row], 0)
    np.testing.assert_array_equal(outputs.history_wealth[row], result.history.wealth)
    np.testing.assert_array_equal(outputs.final_wealth[row], result.state.wealth)
    np.testing.assert_array_equal(outputs.gini[row], result.series.gini)
    np.testing.assert_array_equal(outputs.max_share[row], result.series.max_share)
    np.testing.assert_array_equal(outputs.volume[row], result.series.volume)
    np.testing.assert_array_equal(outputs.revenue[row], result.series.revenue)
    np.testing.assert_array_equal(result.history.steps, expected_steps)

    metrics = result.metrics
    for actual, expected in (
        (outputs.final_cash[row], result.state.cash),
        (outputs.final_total_wealth[row], metrics.total_wealth),
        (outputs.final_mean_wealth[row], metrics.mean_wealth),
        (outputs.final_median_wealth[row], metrics.median_wealth),
        (outputs.final_min_wealth[row], metrics.min_wealth),
        (outputs.final_max_wealth[row], metrics.max_wealth),
        (outputs.final_gini[row], metrics.gini),
        (outputs.final_max_share[row], metrics.max_share),
        (outputs.max_conservation_error[row], metrics.max_conservation_error),
        (outputs.min_wealth_observed[row], metrics.min_wealth_observed),
        (outputs.max_cash[row], metrics.max_cash),
    ):
        np.testing.assert_array_equal(actual, expected)


@pytest.mark.parametrize(
    ("snapshot_interval", "required_snapshot_steps"),
    _DIFFERENTIAL_SNAPSHOT_CASES,
)
def test_serial_kernel_matches_python_reference_for_all_regimes_and_outputs(
    snapshot_interval: int,
    required_snapshot_steps: tuple[int, ...],
) -> None:
    """The serial kernel must equal the Python oracle, including diagnostics."""
    scenario_specs = ((0, 0), (0, 1), (0, 5))
    seed = 20250306
    expected_steps = _differential_snapshot_steps(
        snapshot_interval, required_snapshot_steps
    )
    randomness = generate_all_randomness(
        base_seed=seed,
        n_realizations=2,
        n_agents=_N_AGENTS,
        n_steps=_N_STEPS,
    )[0][0]
    configurations = build_configurations()

    for (_realization_id, configuration_index) in scenario_specs:
        scenario_batch, packed = _packed_batch(
            ((_realization_id, configuration_index),), seed=seed
        )
        outputs = execute_numba_batch(
            packed,
            max_workers=1,
            initial_wealth=_INITIAL_WEALTH,
            snapshot_steps=expected_steps,
        )
        key = configurations[configuration_index]
        reference = run_simulation(
            SimulationConfig(
                n_agents=_N_AGENTS,
                n_steps=_N_STEPS,
                initial_wealth=_INITIAL_WEALTH,
                snapshot_interval=snapshot_interval,
                regime=key.regime,
                tax_rate=key.tax_rate,
            ),
            randomness=randomness,
            required_snapshot_steps=required_snapshot_steps,
        )
        assert scenario_batch.batch_size == 1
        _assert_output_matches_reference(outputs, 0, reference, expected_steps)
        assert all(status == 0 for status in outputs.status_code)

    # Differential comparisons are exact by design; no tolerance hides an order mismatch.
