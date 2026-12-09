"""Unit tests for Numba kernel contracts and runtime dispatch."""

from __future__ import annotations

import ast
import inspect
from types import SimpleNamespace
from typing import Callable

import numpy as np
import pytest

numba = pytest.importorskip("numba")

import experiments.numba_kernel as kernel  # noqa: E402


_N_AGENTS = 4
_N_STEPS = 2
_INITIAL_WEALTH = 2.0
_SNAPSHOT_STEPS = np.array([0, 1, 2], dtype=np.int64)


def _batch(
    *,
    regime_codes: np.ndarray | None = None,
    tax_rates: np.ndarray | None = None,
    scenario_common_index: np.ndarray | None = None,
    aversion: np.ndarray | None = None,
    pairs: np.ndarray | None = None,
    first_agent_wins: np.ndarray | None = None,
) -> SimpleNamespace:
    """Build a small packed-batch-shaped object for runtime tests."""
    return SimpleNamespace(
        scenario_common_index=(
            np.array([0, 0], dtype=np.int64)
            if scenario_common_index is None
            else scenario_common_index
        ),
        regime_codes=(
            np.array([kernel.REGIME_NONE, kernel.REGIME_TRANSACTION], dtype=np.int8)
            if regime_codes is None
            else regime_codes
        ),
        tax_rates=(
            np.array([0.0, 0.2], dtype=np.float64)
            if tax_rates is None
            else tax_rates
        ),
        aversion=(
            np.full((1, _N_AGENTS), 0.25, dtype=np.float64)
            if aversion is None
            else aversion
        ),
        pairs=(
            np.array(
                [
                    [[0, 1], [2, 3]],
                    [[0, 2], [1, 3]],
                ],
                dtype=np.int64,
            )[None, ...]
            if pairs is None
            else pairs
        ),
        first_agent_wins=(
            np.array([[[True, False], [False, True]]], dtype=np.bool_)
            if first_agent_wins is None
            else first_agent_wins
        ),
    )


def _direct_run(
    *,
    scenario_index: int = 0,
    common_index: int = 0,
    regime_code: int = kernel.REGIME_NONE,
    tax_rate: float = 0.0,
    initial_wealth: float = _INITIAL_WEALTH,
    aversion: np.ndarray | None = None,
    pairs: np.ndarray | None = None,
    first_agent_wins: np.ndarray | None = None,
    snapshot_steps: np.ndarray = _SNAPSHOT_STEPS,
) -> tuple[int, kernel.BatchOutputs]:
    """Invoke the scalar adapter so kernel status codes are observable."""
    current_aversion = (
        np.full(_N_AGENTS, 0.25, dtype=np.float64)
        if aversion is None
        else aversion
    )
    current_pairs = (
        _batch().pairs
        if pairs is None
        else pairs
    )
    current_wins = (
        _batch().first_agent_wins
        if first_agent_wins is None
        else first_agent_wins
    )
    outputs = kernel.allocate_batch_outputs(
        1, _N_AGENTS, _N_STEPS, len(snapshot_steps)
    )
    status = kernel.run_one_scenario_serial(
        scenario_index,
        common_index,
        regime_code,
        tax_rate,
        initial_wealth,
        current_aversion,
        current_pairs,
        current_wins,
        snapshot_steps,
        outputs,
    )
    return status, outputs


def test_allocate_batch_outputs_has_complete_shapes_and_dtypes() -> None:
    """Every output buffer is C-contiguous and dimensioned by its batch."""
    outputs = kernel.allocate_batch_outputs(3, 4, 2, 3)

    assert outputs.batch_size == 3
    assert outputs.final_wealth.shape == (3, 4)
    for name in (
        "history_wealth",
        "scratch_sorted",
    ):
        value = getattr(outputs, name)
        assert value.shape == ((3, 3, 4) if name == "history_wealth" else (3, 4))
        assert value.dtype == np.dtype(np.float64)
        assert value.flags.c_contiguous
    for name in (
        "gini",
        "max_share",
        "volume",
        "revenue",
    ):
        value = getattr(outputs, name)
        assert value.shape == (3, 2)
        assert value.dtype == np.dtype(np.float64)
        assert value.flags.c_contiguous
    for name in (
        "final_cash",
        "final_total_wealth",
        "final_mean_wealth",
        "final_median_wealth",
        "final_min_wealth",
        "final_max_wealth",
        "final_gini",
        "final_max_share",
        "max_conservation_error",
        "min_wealth_observed",
        "max_cash",
    ):
        value = getattr(outputs, name)
        assert value.shape == (3,)
        assert value.dtype == np.dtype(np.float64)
        assert value.flags.c_contiguous
    assert outputs.status_code.shape == (3,)
    assert outputs.status_code.dtype == np.dtype(np.int16)
    assert outputs.status_code.flags.c_contiguous


@pytest.mark.parametrize(
    ("regime_code", "tax_rate"),
    [
        (kernel.REGIME_NONE, 0.0),
        (kernel.REGIME_WEALTH, 0.2),
        (kernel.REGIME_TRANSACTION, 0.2),
    ],
)
def test_each_regime_completes_with_ok_status(
    regime_code: int,
    tax_rate: float,
) -> None:
    """All supported regime codes execute through the same kernel contract."""
    batch = _batch(
        regime_codes=np.array([regime_code], dtype=np.int8),
        tax_rates=np.array([tax_rate], dtype=np.float64),
        scenario_common_index=np.array([0], dtype=np.int64),
    )
    outputs = kernel.execute_numba_batch(
        batch,
        max_workers=1,
        initial_wealth=_INITIAL_WEALTH,
        snapshot_steps=_SNAPSHOT_STEPS,
    )

    assert outputs.status_code.tolist() == [kernel.STATUS_OK]
    assert outputs.history_wealth.shape == (1, 3, _N_AGENTS)
    assert np.all(np.isfinite(outputs.history_wealth))
    assert np.all(outputs.final_wealth >= 0.0)


@pytest.mark.parametrize(
    ("name", "expected", "mutator"),
    [
        (
            "invalid-input",
            kernel.STATUS_INVALID_INPUT,
            lambda: {"common_index": 1},
        ),
        (
            "invalid-regime",
            kernel.STATUS_INVALID_REGIME,
            lambda: {"regime_code": 99},
        ),
        (
            "invalid-index",
            kernel.STATUS_INVALID_INDEX,
            lambda: {
                "pairs": np.array(
                    [[[[4, 1], [2, 3]], [[0, 2], [1, 3]]]], dtype=np.int64
                )
            },
        ),
        (
            "duplicate-pair",
            kernel.STATUS_DUPLICATE_PAIR,
            lambda: {
                "pairs": np.array(
                    [[[[0, 0], [2, 3]], [[0, 2], [1, 3]]]], dtype=np.int64
                )
            },
        ),
        (
            "invalid-snapshot",
            kernel.STATUS_INVALID_SNAPSHOT,
            lambda: {"snapshot_steps": np.array([0, 1, 1], dtype=np.int64)},
        ),
        (
            "nonfinite",
            kernel.STATUS_NONFINITE,
            lambda: {
                "aversion": np.array([0.25, np.nan, 0.25, 0.25], dtype=np.float64)
            },
        ),
    ],
)
def test_kernel_reports_each_structural_status_code(
    name: str,
    expected: int,
    mutator: Callable[[], dict[str, object]],
) -> None:
    """Malformed direct-kernel inputs produce stable, nonzero diagnostics."""
    del name
    status, outputs = _direct_run(**mutator())

    assert status == expected
    assert int(outputs.status_code[0]) == expected
    assert kernel.translate_status_code(expected)


def test_direct_kernel_rejects_invalid_output_index_without_writing_other_rows() -> None:
    """An out-of-range scenario index returns invalid input safely."""
    outputs = kernel.allocate_batch_outputs(1, _N_AGENTS, _N_STEPS, 3)
    status = kernel._run_one_scenario(
        1,
        0,
        kernel.REGIME_NONE,
        0.0,
        _INITIAL_WEALTH,
        np.full((1, _N_AGENTS), 0.25, dtype=np.float64),
        _batch().pairs,
        _batch().first_agent_wins,
        _SNAPSHOT_STEPS,
        outputs.history_wealth,
        outputs.gini,
        outputs.max_share,
        outputs.volume,
        outputs.revenue,
        outputs.final_cash,
        outputs.final_total_wealth,
        outputs.final_mean_wealth,
        outputs.final_median_wealth,
        outputs.final_min_wealth,
        outputs.final_max_wealth,
        outputs.final_gini,
        outputs.final_max_share,
        outputs.max_conservation_error,
        outputs.min_wealth_observed,
        outputs.max_cash,
        outputs.status_code,
        outputs.scratch_sorted,
    )

    assert status == kernel.STATUS_INVALID_INPUT
    assert outputs.status_code.tolist() == [kernel.STATUS_INVALID_INPUT]


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("scenario_common_index", np.array([0], dtype=np.int32), "dtype"),
        ("regime_codes", np.array([0], dtype=np.int64), "dtype"),
        ("tax_rates", np.array([0.0], dtype=np.float64), "dimensões"),
        ("pairs", np.zeros((1, 2, 2), dtype=np.int64), "shape"),
        ("snapshot_steps", np.array([1, 2], dtype=np.int64), "começar"),
    ],
)
def test_execute_rejects_invalid_batch_arrays_before_dispatch(
    field: str,
    value: np.ndarray,
    message: str,
) -> None:
    """Python validation rejects malformed arrays before Numba is called."""
    values = vars(_batch())
    if field == "snapshot_steps":
        with pytest.raises(ValueError, match=message):
            kernel.execute_numba_batch(
                SimpleNamespace(**values),
                max_workers=2,
                initial_wealth=_INITIAL_WEALTH,
                snapshot_steps=value,
            )
        return
    values[field] = value
    with pytest.raises((TypeError, ValueError), match=message):
        kernel.execute_numba_batch(
            SimpleNamespace(**values),
            max_workers=2,
            initial_wealth=_INITIAL_WEALTH,
            snapshot_steps=_SNAPSHOT_STEPS,
        )


def test_warmup_reports_both_dispatcher_signatures() -> None:
    """Warm-up compiles serial and parallel signatures without experiment I/O."""
    info = kernel.warm_numba_kernels()

    assert info.numba_available is True
    assert info.threads_numba >= 1
    assert info.sequential_signatures
    assert info.parallel_signatures
    assert info.sequential_signatures == tuple(kernel.run_batch_sequential_kernel.signatures)
    assert info.parallel_signatures == tuple(kernel.run_batch_parallel_kernel.signatures)


def test_dispatcher_options_and_source_show_one_outer_parallel_loop() -> None:
    """The runtime diagnostic confirms parallel mode and disabled fastmath."""
    kernel.warm_numba_kernels()
    assert kernel.run_batch_sequential_kernel.targetoptions.get("parallel", False) is not True
    assert kernel.run_batch_sequential_kernel.targetoptions["fastmath"] is False
    assert kernel.run_batch_parallel_kernel.targetoptions["parallel"] is True
    assert kernel.run_batch_parallel_kernel.targetoptions["fastmath"] is False

    parallel_tree = ast.parse(inspect.getsource(kernel.run_batch_parallel_kernel.py_func))
    parallel_calls = [
        node
        for node in ast.walk(parallel_tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "prange"
    ]
    assert len(parallel_calls) == 1
    assert "prange" not in inspect.getsource(kernel._run_one_scenario.py_func)
    assert "prange" not in inspect.getsource(kernel.run_batch_sequential_kernel.py_func)


def test_execute_selects_serial_or_parallel_dispatcher(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """One worker uses range and multiple workers use the parallel dispatcher."""
    batch = _batch(
        scenario_common_index=np.array([0], dtype=np.int64),
        regime_codes=np.array([kernel.REGIME_NONE], dtype=np.int8),
        tax_rates=np.array([0.0], dtype=np.float64),
    )
    calls: list[str] = []
    serial = kernel.run_batch_sequential_kernel
    parallel = kernel.run_batch_parallel_kernel

    def record_serial(*arguments: object) -> None:
        calls.append("serial")
        serial(*arguments)

    def record_parallel(*arguments: object) -> None:
        calls.append("parallel")
        parallel(*arguments)

    monkeypatch.setattr(kernel, "run_batch_sequential_kernel", record_serial)
    kernel.execute_numba_batch(
        batch,
        max_workers=1,
        initial_wealth=_INITIAL_WEALTH,
        snapshot_steps=_SNAPSHOT_STEPS,
    )
    monkeypatch.setattr(kernel, "run_batch_parallel_kernel", record_parallel)
    kernel.execute_numba_batch(
        batch,
        max_workers=2,
        initial_wealth=_INITIAL_WEALTH,
        snapshot_steps=_SNAPSHOT_STEPS,
    )

    assert calls == ["serial", "parallel"]


def test_parallel_execution_bounds_threads_and_restores_original_mask(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Physical threads are bounded by batch size and the prior mask returns."""
    batch = _batch()
    previous = int(kernel.get_num_threads())
    observed: list[int] = []
    original_set_num_threads = kernel.set_num_threads

    def record_mask(value: int) -> None:
        observed.append(int(value))
        original_set_num_threads(value)

    monkeypatch.setattr(kernel, "set_num_threads", record_mask)
    kernel.execute_numba_batch(
        batch,
        max_workers=99,
        initial_wealth=_INITIAL_WEALTH,
        snapshot_steps=_SNAPSHOT_STEPS,
    )

    runtime_limit = int(numba.config.NUMBA_NUM_THREADS)
    assert observed == [min(99, 2, runtime_limit), previous]
    assert int(kernel.get_num_threads()) == previous


def test_runtime_error_is_wrapped_and_thread_mask_is_restored(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Dispatcher failures become BatchExecutionError without leaked masks."""
    batch = _batch()
    previous = int(kernel.get_num_threads())

    def fail(*arguments: object) -> None:
        del arguments
        raise RuntimeError("synthetic runtime failure")

    monkeypatch.setattr(kernel, "run_batch_parallel_kernel", fail)
    with pytest.raises(kernel.BatchExecutionError, match="falha do runtime Numba"):
        kernel.execute_numba_batch(
            batch,
            max_workers=2,
            initial_wealth=_INITIAL_WEALTH,
            snapshot_steps=_SNAPSHOT_STEPS,
        )

    assert int(kernel.get_num_threads()) == previous


def test_worker_configuration_and_batch_size_are_bounded() -> None:
    """Invalid worker counts and oversized batches fail before dispatch."""
    batch = _batch()
    for invalid in (True, False, 0, -1, 1.5, "2"):
        with pytest.raises((TypeError, ValueError)):
            kernel.execute_numba_batch(
                batch,
                max_workers=invalid,
                initial_wealth=_INITIAL_WEALTH,
                snapshot_steps=_SNAPSHOT_STEPS,
            )

    with pytest.raises(ValueError, match="não pode exceder max_workers"):
        kernel.execute_numba_batch(
            batch,
            max_workers=1,
            initial_wealth=_INITIAL_WEALTH,
            snapshot_steps=_SNAPSHOT_STEPS,
        )


def test_batch_output_rows_are_disjoint_between_scenarios() -> None:
    """A partial batch keeps each scenario's output row independent."""
    batch = _batch()
    outputs = kernel.execute_numba_batch(
        batch,
        max_workers=2,
        initial_wealth=_INITIAL_WEALTH,
        snapshot_steps=_SNAPSHOT_STEPS,
    )
    second_history = outputs.history_wealth[1].copy()
    second_gini = outputs.gini[1].copy()
    outputs.history_wealth[0, :, :] = -999.0
    outputs.gini[0, :] = -999.0

    np.testing.assert_array_equal(outputs.history_wealth[1], second_history)
    np.testing.assert_array_equal(outputs.gini[1], second_gini)
    assert outputs.history_wealth.shape == (2, 3, _N_AGENTS)
    assert outputs.gini.shape == (2, _N_STEPS)
