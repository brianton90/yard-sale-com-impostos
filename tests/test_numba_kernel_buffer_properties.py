from dataclasses import fields
from dataclasses import fields
from pathlib import Path

import numpy as np
import pytest

numba = pytest.importorskip("numba")

from experiments.configuration import (  # noqa: E402
    ScenarioIdentity,
    ScenarioWorkItem,
    build_configurations,
)
from experiments.numba_kernel import (  # noqa: E402
    BatchOutputs,
    _kernel_arguments,
    allocate_batch_outputs,
    run_batch_parallel_kernel,
    run_batch_sequential_kernel,
    run_one_scenario_serial,
)
from experiments.randomization import (  # noqa: E402
    CommonInput,
    common_randomness_sha256,
    generate_all_randomness,
    pack_common_inputs,
)


_N_AGENTS = 10
_N_STEPS = 8
_INITIAL_WEALTH = 1.75
_SNAPSHOT_STEPS = np.array([0, 2, 4, 8], dtype=np.int64)
_SCENARIO_SPECS = ((0, 0), (0, 5), (1, 2), (1, 8))


def _build_packed_batch(seed: int) -> object:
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
        for realization_id, configuration_index in _SCENARIO_SPECS
    )
    return pack_common_inputs(items, loaded)


def _allocate_outputs(packed: object) -> BatchOutputs:
    return allocate_batch_outputs(
        packed.batch_size,
        packed.aversion.shape[1],
        packed.pairs.shape[1],
        _SNAPSHOT_STEPS.shape[0],
    )


def _dispatch_batch(packed: object, *, parallel: bool) -> BatchOutputs:
    outputs = _allocate_outputs(packed)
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
    if not parallel:
        run_batch_sequential_kernel(*arguments)
        return outputs

    previous_threads = int(numba.get_num_threads())
    try:
        numba.set_num_threads(
            min(packed.batch_size, int(numba.config.NUMBA_NUM_THREADS))
        )
        run_batch_parallel_kernel(*arguments)
    finally:
        numba.set_num_threads(previous_threads)
    return outputs


def _output_row(outputs: BatchOutputs, row: int) -> dict[str, np.ndarray]:
    return {
        field.name: np.array(getattr(outputs, field.name)[row], copy=True)
        for field in fields(BatchOutputs)
    }


def _assert_outputs_equal(left: BatchOutputs, right: BatchOutputs) -> None:
    for field in fields(BatchOutputs):
        np.testing.assert_array_equal(
            getattr(left, field.name),
            getattr(right, field.name),
            err_msg=f"buffer divergente: {field.name}",
        )


def _assert_common_inputs_unchanged(
    packed: object,
    snapshots: dict[str, np.ndarray],
) -> None:
    for name, before in snapshots.items():
        current = getattr(packed, name)
        assert current.flags.writeable is False, f"{name} deixou de ser somente leitura"
        np.testing.assert_array_equal(current, before, err_msg=f"entrada mutada: {name}")


def _assert_only_row_changed(
    outputs: BatchOutputs,
    before: dict[str, np.ndarray],
    changed_row: int,
) -> None:
    for field in fields(BatchOutputs):
        buffer = getattr(outputs, field.name)
        for row in range(outputs.batch_size):
            if row == changed_row:
                continue
            np.testing.assert_array_equal(
                buffer[row],
                before[field.name][row],
                err_msg=f"{field.name} escreveu fora da linha {changed_row}",
            )


def _run_single_row(
    outputs: BatchOutputs,
    packed: object,
    row: int,
) -> int:
    return run_one_scenario_serial(
        row,
        int(packed.scenario_common_index[row]),
        int(packed.regime_codes[row]),
        float(packed.tax_rates[row]),
        _INITIAL_WEALTH,
        packed.aversion,
        packed.pairs,
        packed.first_agent_wins,
        _SNAPSHOT_STEPS,
        outputs,
    )


# Feature: parallel-scenario-execution, Property 5: Isolamento de buffers por cenário
@pytest.mark.parametrize("seed", range(100))
def test_batch_buffers_are_isolated_across_rows_and_dispatchers(seed: int) -> None:
    """Each scenario owns its output row and never mutates common inputs."""
    packed = _build_packed_batch(seed)
    input_snapshots = {
        name: np.array(getattr(packed, name), copy=True)
        for name in ("aversion", "pairs", "first_agent_wins", "mobility_tiebreak")
    }

    serial = _dispatch_batch(packed, parallel=False)
    parallel = _dispatch_batch(packed, parallel=True)

    _assert_outputs_equal(serial, parallel)
    for field in fields(BatchOutputs):
        serial_buffer = getattr(serial, field.name)
        parallel_buffer = getattr(parallel, field.name)
        assert not np.shares_memory(serial_buffer, parallel_buffer), field.name
        assert not np.shares_memory(parallel_buffer[0:1], parallel_buffer[1:2]), field.name

    for row in range(packed.batch_size):
        np.testing.assert_array_equal(
            parallel.scratch_sorted[row],
            np.sort(parallel.final_wealth[row]),
        )

    parallel_before_mutation = {
        field.name: np.array(getattr(parallel, field.name), copy=True)
        for field in fields(BatchOutputs)
    }
    serial.history_wealth[0, 0, 0] += 99.0
    for field in fields(BatchOutputs):
        np.testing.assert_array_equal(
            getattr(parallel, field.name),
            parallel_before_mutation[field.name],
            err_msg=f"saída paralela compartilhada: {field.name}",
        )

    row_one_before_rerun = _output_row(serial, 1)
    assert _run_single_row(serial, packed, 0) == 0
    for field in fields(BatchOutputs):
        np.testing.assert_array_equal(
            getattr(serial, field.name)[1],
            row_one_before_rerun[field.name],
            err_msg=f"rerun da linha 0 contaminou {field.name}[1]",
        )

    _assert_common_inputs_unchanged(packed, input_snapshots)


# Feature: parallel-scenario-execution, Property 5: Isolamento de buffers por cenário
@pytest.mark.parametrize("seed", range(100))
def test_single_scenario_execution_writes_only_its_own_row(seed: int) -> None:
    """A direct single-row run leaves every other output and scratch row untouched."""
    packed = _build_packed_batch(seed)
    outputs = _allocate_outputs(packed)
    sentinel = 12345.678
    before = {}
    for field in fields(BatchOutputs):
        buffer = getattr(outputs, field.name)
        buffer[...] = sentinel
        before[field.name] = np.array(buffer, copy=True)

    changed_row = 1
    assert _run_single_row(outputs, packed, changed_row) == 0
    _assert_only_row_changed(outputs, before, changed_row)
    np.testing.assert_array_equal(
        outputs.scratch_sorted[changed_row],
        np.sort(outputs.final_wealth[changed_row]),
    )

    for name in ("aversion", "pairs", "first_agent_wins", "mobility_tiebreak"):
        assert getattr(packed, name).flags.writeable is False
