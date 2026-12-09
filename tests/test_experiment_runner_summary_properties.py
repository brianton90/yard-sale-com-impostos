from pathlib import Path
from typing import Any

import numpy as np
import pytest

from analysis import reporting as reporting_module
from experiments import runner as runner_module
from experiments.configuration import (
    ExecutionConfig,
    ExperimentConfig,
    ScenarioIdentity,
    scenario_output_path,
    validate_scenario_grid,
)
from experiments.numba_kernel import BatchOutputs, allocate_batch_outputs
from experiments.runner import RunSummary, run_experiment
from experiments.storage import atomic_write_json, atomic_write_npz, read_json


_FAILURE_TARGETS = frozenset(
    {
        ScenarioIdentity(0, "wealth_tau0.1"),
        ScenarioIdentity(0, "transaction_tau0.3"),
    }
)


def _config(tmp_path: Path, seed: int) -> ExperimentConfig:
    return ExperimentConfig(
        experiment_id=f"summary-property-{seed}",
        results_root=str(tmp_path),
        n_realizations=2,
        n_agents=10,
        n_steps=2,
        base_seed=seed,
        transient_start=1,
        analysis_end=2,
        mobility_delta=1,
        snapshot_interval=2,
    )


def _valid_outputs(batch_size: int, config: ExperimentConfig) -> BatchOutputs:
    snapshot_steps = sorted(
        set(range(0, config.n_steps + 1, config.snapshot_interval))
        | set(config.required_snapshot_steps)
        | {0, config.n_steps}
    )
    outputs = allocate_batch_outputs(
        batch_size,
        config.n_agents,
        config.n_steps,
        len(snapshot_steps),
    )
    wealth = np.full(config.n_agents, config.initial_wealth, dtype=np.float64)
    outputs.history_wealth[:] = wealth
    outputs.gini.fill(0.0)
    outputs.max_share.fill(1.0 / config.n_agents)
    outputs.volume.fill(0.0)
    outputs.revenue.fill(0.0)
    outputs.final_cash.fill(0.0)
    outputs.final_total_wealth.fill(config.n_agents * config.initial_wealth)
    outputs.final_mean_wealth.fill(config.initial_wealth)
    outputs.final_median_wealth.fill(config.initial_wealth)
    outputs.final_min_wealth.fill(config.initial_wealth)
    outputs.final_max_wealth.fill(config.initial_wealth)
    outputs.final_gini.fill(0.0)
    outputs.final_max_share.fill(1.0 / config.n_agents)
    outputs.max_conservation_error.fill(0.0)
    outputs.min_wealth_observed.fill(config.initial_wealth)
    outputs.max_cash.fill(0.0)
    outputs.status_code.fill(0)
    outputs.scratch_sorted[:] = wealth
    return outputs


def _assert_partition(summary: RunSummary) -> None:
    assert isinstance(summary.total, int)
    assert isinstance(summary.completed, int)
    assert isinstance(summary.skipped, int)
    assert isinstance(summary.failed, int)
    assert min(summary.total, summary.completed, summary.skipped, summary.failed) >= 0
    assert summary.completed + summary.skipped + summary.failed == summary.total
    assert len(summary.failures) == summary.failed


def _assert_terminal_manifest(config: ExperimentConfig) -> dict[str, Any]:
    manifest = read_json(config.experiment_dir / "manifest.json")
    statuses = [
        entry["status"]
        for realization in manifest["realizations"].values()
        for entry in realization["configurations"].values()
    ]
    assert statuses
    assert set(statuses) <= {"completed", "failed"}
    return manifest


# Feature: parallel-scenario-execution, Property 24: Relatório e resumo formam uma partição canônica
@pytest.mark.parametrize("seed", range(100))
def test_summary_partition_failures_and_reporting_gate_are_canonical(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    seed: int,
) -> None:
    rng = np.random.default_rng(seed)
    config = _config(tmp_path, int(rng.integers(1, 2**31 - 1)))
    monkeypatch.setattr(runner_module, "warm_numba_kernels", lambda: None)

    def execute_valid_batch(
        packed: Any,
        max_workers: int,
        *,
        initial_wealth: float,
        snapshot_steps: np.ndarray,
    ) -> BatchOutputs:
        del max_workers, initial_wealth, snapshot_steps
        return _valid_outputs(packed.batch_size, config)

    monkeypatch.setattr(runner_module, "execute_numba_batch", execute_valid_batch)

    def finalize_valid_batch_row(*args: object, **kwargs: object) -> None:
        del kwargs
        outputs, row, item, experiment_config, experiment_dir, protocol_sha256, manager, duration = args
        del duration
        arrays = runner_module._batch_result_arrays(
            outputs,
            row,
            item,
            experiment_config,
            protocol_sha256,
            0.0,
        )
        atomic_write_npz(item.output_path, **arrays)
        manager.complete(item, runner_module._relative_output_path(item, experiment_dir))

    # The ordinary finalizer is covered by dedicated finalization tests. This
    # property focuses on terminal accounting and the reporting gate, so use a
    # valid direct publication to keep 100 seeded coordinator runs fast.
    monkeypatch.setattr(runner_module, "_finalize_batch_row", finalize_valid_batch_row)

    successful = run_experiment(config, ExecutionConfig(max_workers=2))
    _assert_partition(successful)
    assert (successful.completed, successful.skipped, successful.failed) == (
        successful.total,
        0,
        0,
    )
    assert successful.failures == ()
    _assert_terminal_manifest(config)
    if seed == 0:
        reporting_module._load_complete_experiment(config.experiment_dir)
        report = reporting_module.generate_report(config.experiment_dir)
        assert report.experiment_dir == config.experiment_dir
        assert all(path.is_file() for path in report.tables)
        assert all(path.is_file() for path in report.figures)

    resumed = run_experiment(config, ExecutionConfig(max_workers=1))
    _assert_partition(resumed)
    assert (resumed.completed, resumed.skipped, resumed.failed) == (
        0,
        resumed.total,
        0,
    )
    assert resumed.failures == ()
    _assert_terminal_manifest(config)
    if seed == 0:
        reporting_module._load_complete_experiment(config.experiment_dir)

    manifest_path = config.experiment_dir / "manifest.json"
    manifest = read_json(manifest_path)
    for identity in _FAILURE_TARGETS:
        entry = manifest["realizations"][f"{identity.realization_id:03d}"][
            "configurations"
        ][identity.configuration_tag]
        entry.clear()
        entry["status"] = "pending"
        scenario_output_path(config.experiment_dir, identity).unlink()
    atomic_write_json(manifest_path, manifest)

    original_finalize = runner_module._finalize_batch_row

    def fail_selected_scenarios(*args: object, **kwargs: object) -> None:
        item = args[2]
        if item.identity in _FAILURE_TARGETS:
            raise runner_module._FinalizationError(
                "validation",
                ValueError(f"falha isolada injetada para {item.identity.configuration_tag}"),
            )
        original_finalize(*args, **kwargs)

    monkeypatch.setattr(runner_module, "_finalize_batch_row", fail_selected_scenarios)
    isolated_failure = run_experiment(config, ExecutionConfig(max_workers=2))
    _assert_partition(isolated_failure)
    assert (isolated_failure.completed, isolated_failure.skipped, isolated_failure.failed) == (
        0,
        isolated_failure.total - len(_FAILURE_TARGETS),
        len(_FAILURE_TARGETS),
    )
    expected_failures = [
        identity
        for identity in validate_scenario_grid(config)
        if identity in _FAILURE_TARGETS
    ]
    assert [failure.identity for failure in isolated_failure.failures] == expected_failures
    assert all(failure.stage.strip() and failure.cause.strip() for failure in isolated_failure.failures)

    final_manifest = _assert_terminal_manifest(config)
    for identity in expected_failures:
        entry = final_manifest["realizations"][f"{identity.realization_id:03d}"][
            "configurations"
        ][identity.configuration_tag]
        assert entry["status"] == "failed"
        assert entry["stage"].strip()
        assert entry["error"].strip()

    if seed == 0:
        with pytest.raises(ValueError):
            reporting_module._load_complete_experiment(config.experiment_dir)
        with pytest.raises(ValueError):
            reporting_module.generate_report(config.experiment_dir)
