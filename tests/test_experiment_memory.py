from dataclasses import fields
from pathlib import Path

import numpy as np
import pytest

from experiments import runner as runner_module
from experiments.configuration import (
    ExecutionConfig,
    ExperimentConfig,
    estimate_batch_memory,
    validate_scenario_grid,
)
from experiments.numba_kernel import allocate_batch_outputs
from experiments.runner import run_experiment


def _memory_config(tmp_path: Path, experiment_id: str = "memory") -> ExperimentConfig:
    return ExperimentConfig(
        experiment_id=experiment_id,
        results_root=str(tmp_path),
        n_realizations=3,
        n_agents=20,
        n_steps=8,
        transient_start=3,
        analysis_end=8,
        mobility_delta=2,
        snapshot_interval=4,
    )


def _expected_snapshot_steps(config: ExperimentConfig) -> np.ndarray:
    return np.array(
        sorted(
            set(range(0, config.n_steps + 1, config.snapshot_interval))
            | set(config.required_snapshot_steps)
            | {0, config.n_steps}
        ),
        dtype=np.int64,
    )


def _numeric_output_bytes(batch_size: int, config: ExperimentConfig) -> int:
    outputs = allocate_batch_outputs(
        batch_size=batch_size,
        n_agents=config.n_agents,
        n_steps=config.n_steps,
        n_snapshots=len(_expected_snapshot_steps(config)),
    )
    return sum(
        int(getattr(outputs, field.name).nbytes)
        for field in fields(outputs)
        if field.name != "scratch_sorted"
    ) + int(outputs.scratch_sorted.nbytes)


def test_estimate_batch_memory_is_monotonic_and_bounded_by_requested_slots(
    tmp_path: Path,
) -> None:
    config = _memory_config(tmp_path)
    grid_size = config.n_realizations * len(config.configurations)
    workers = (1, 2, config.n_realizations, grid_size, grid_size + 100)
    estimates = [estimate_batch_memory(config, ExecutionConfig(value)) for value in workers]

    assert [estimate.total_bytes for estimate in estimates] == sorted(
        estimate.total_bytes for estimate in estimates
    )
    for requested_workers, estimate in zip(workers, estimates):
        assert estimate.batch_size == min(requested_workers, grid_size)
        assert estimate.worst_case_unique_realizations == min(
            requested_workers, grid_size, config.n_realizations
        )
        assert estimate.batch_size <= requested_workers
        assert estimate.batch_size <= grid_size
        assert estimate.worst_case_unique_realizations <= estimate.batch_size


def test_estimate_batch_memory_accounts_for_every_allocated_numeric_buffer(
    tmp_path: Path,
) -> None:
    config = _memory_config(tmp_path)
    execution = ExecutionConfig(max_workers=2)
    estimate = estimate_batch_memory(config, execution)

    numeric_bytes = _numeric_output_bytes(estimate.batch_size, config)
    assert estimate.output_bytes + estimate.scratch_bytes == numeric_bytes
    assert estimate.total_bytes >= estimate.input_bytes + numeric_bytes
    assert estimate.serialization_margin_bytes >= 1 << 20
    assert estimate.total_bytes == (
        estimate.input_bytes
        + estimate.output_bytes
        + estimate.scratch_bytes
        + estimate.serialization_margin_bytes
    )


@pytest.mark.parametrize("value", [0, -1, True, False, 1.5, "2"])
def test_execution_config_rejects_invalid_worker_bounds(value: object) -> None:
    with pytest.raises((TypeError, ValueError)):
        ExecutionConfig(max_workers=value)  # type: ignore[arg-type]


def test_preflight_accepts_valid_capacity_without_disk_side_effects(tmp_path: Path) -> None:
    config = _memory_config(tmp_path, "accepted")
    grid = runner_module._preflight(config, ExecutionConfig(max_workers=2))

    assert grid == validate_scenario_grid(config)
    assert len(grid) == config.n_realizations * len(config.configurations)
    assert not config.experiment_dir.exists()
    assert not any(tmp_path.iterdir())


def test_capacity_rejection_precedes_warmup_lease_and_directory_creation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = _memory_config(tmp_path, "rejected-capacity")
    events: list[str] = []

    def reject_capacity(*args: object, **kwargs: object) -> object:
        raise MemoryError("capacidade de memória insuficiente")

    def unexpected_warmup() -> None:
        events.append("warmup")
        raise AssertionError("warm-up não deve ocorrer após rejeição de capacidade")

    def unexpected_lease(path: Path) -> object:
        events.append("lease")
        raise AssertionError("lease não deve ser adquirido após rejeição de capacidade")

    monkeypatch.setattr(runner_module, "estimate_batch_memory", reject_capacity)
    monkeypatch.setattr(runner_module, "warm_numba_kernels", unexpected_warmup)
    monkeypatch.setattr(runner_module.DirectoryLease, "acquire", unexpected_lease)

    with pytest.raises(MemoryError, match="capacidade de memória insuficiente"):
        run_experiment(config, execution=ExecutionConfig(max_workers=2))

    assert events == []
    assert not config.experiment_dir.exists()
    assert not any(tmp_path.iterdir())
