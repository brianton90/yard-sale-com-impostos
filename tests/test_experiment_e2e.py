from pathlib import Path
import os
import shutil
import subprocess
import sys

import numpy as np
import pytest

from analysis.reporting import FIGURE_NAMES, TABLE_NAMES, generate_report
from experiments.configuration import ExecutionConfig, ExperimentConfig
from experiments.runner import run_experiment
from experiments.storage import atomic_write_json, atomic_write_npz, load_npz, read_json


def _config(results_root: Path, experiment_id: str = "e2e") -> ExperimentConfig:
    return ExperimentConfig(
        experiment_id=experiment_id,
        results_root=str(results_root),
        n_realizations=2,
        n_agents=10,
        n_steps=4,
        transient_start=1,
        analysis_end=4,
        mobility_delta=1,
        snapshot_interval=2,
    )


def _raw_artifacts(experiment_dir: Path) -> dict[str, dict[str, np.ndarray]]:
    artifacts: dict[str, dict[str, np.ndarray]] = {}
    for path in sorted((experiment_dir / "raw").glob("realization_*/*.npz")):
        data = load_npz(path)
        if path.name != "common_inputs.npz":
            data.pop("duration_seconds")
        artifacts[path.relative_to(experiment_dir).as_posix()] = data
    return artifacts


def _assert_artifacts_equal(
    expected: dict[str, dict[str, np.ndarray]],
    actual: dict[str, dict[str, np.ndarray]],
) -> None:
    assert expected.keys() == actual.keys()
    for relative_path in expected:
        assert expected[relative_path].keys() == actual[relative_path].keys()
        for field in expected[relative_path]:
            np.testing.assert_array_equal(
                expected[relative_path][field], actual[relative_path][field],
                err_msg=f"diferença científica em {relative_path}:{field}",
            )


def test_fresh_sequential_parallel_runs_match_scientific_disk_artifacts_and_report(
    tmp_path: Path,
) -> None:
    config = _config(tmp_path)

    # Calling the existing API without an ExecutionConfig remains the
    # sequential compatibility path. Remove the complete experiment so the
    # parallel run is also fresh while retaining the identical protocol.
    sequential_summary = run_experiment(config)
    sequential_protocol = read_json(config.experiment_dir / "protocol.json")
    sequential_artifacts = _raw_artifacts(config.experiment_dir)
    shutil.rmtree(config.experiment_dir)
    parallel_summary = run_experiment(config, ExecutionConfig(max_workers=2))

    assert (sequential_summary.completed, sequential_summary.skipped, sequential_summary.failed) == (18, 0, 0)
    assert (parallel_summary.completed, parallel_summary.skipped, parallel_summary.failed) == (18, 0, 0)
    assert sequential_protocol == read_json(config.experiment_dir / "protocol.json")
    _assert_artifacts_equal(sequential_artifacts, _raw_artifacts(config.experiment_dir))

    report = generate_report(config.experiment_dir)
    assert {path.name for path in report.tables} == set(TABLE_NAMES)
    assert {path.name for path in report.figures} == set(FIGURE_NAMES)
    assert all(path.is_file() for path in (*report.tables, *report.figures))


def test_resume_reuses_valid_finals_without_numerical_worker_calls(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = _config(tmp_path)
    first = run_experiment(config, ExecutionConfig(max_workers=2))
    assert first.completed == first.total == 18
    before = _raw_artifacts(config.experiment_dir)
    calls = 0

    def fail_if_dispatched(*args: object, **kwargs: object) -> object:
        nonlocal calls
        calls += 1
        raise AssertionError("cenário concluído foi despachado novamente")

    monkeypatch.setattr("experiments.runner.execute_numba_batch", fail_if_dispatched)
    resumed = run_experiment(config, ExecutionConfig(max_workers=1))

    assert (resumed.completed, resumed.skipped, resumed.failed, resumed.total) == (0, 18, 0, 18)
    assert calls == 0
    _assert_artifacts_equal(before, _raw_artifacts(config.experiment_dir))


def test_changed_scientific_config_rejects_existing_experiment_without_rewriting(
    tmp_path: Path,
) -> None:
    original = _config(tmp_path)
    run_experiment(original)
    protocol_path = original.experiment_dir / "protocol.json"
    manifest_path = original.experiment_dir / "manifest.json"
    protocol_before = protocol_path.read_bytes()
    manifest_before = manifest_path.read_bytes()

    changed = ExperimentConfig(
        experiment_id=original.experiment_id,
        results_root=original.results_root,
        n_realizations=original.n_realizations,
        n_agents=original.n_agents,
        n_steps=5,
        transient_start=1,
        analysis_end=5,
        mobility_delta=1,
        snapshot_interval=2,
    )
    with pytest.raises(ValueError, match="protocolo incompatível"):
        run_experiment(changed, ExecutionConfig(max_workers=2))

    assert protocol_path.read_bytes() == protocol_before
    assert manifest_path.read_bytes() == manifest_before


def test_protocol_corruption_is_rejected_before_resume(tmp_path: Path) -> None:
    config = _config(tmp_path)
    run_experiment(config)
    protocol_path = config.experiment_dir / "protocol.json"
    protocol = read_json(protocol_path)
    protocol["n_steps"] = 5
    atomic_write_json(protocol_path, protocol)

    with pytest.raises(ValueError, match="protocolo incompatível"):
        run_experiment(config, ExecutionConfig(max_workers=2))


def test_common_input_corruption_preserves_completed_results_but_blocks_analysis(
    tmp_path: Path,
) -> None:
    config = _config(tmp_path)
    run_experiment(config)
    common_path = config.experiment_dir / "raw" / "realization_000" / "common_inputs.npz"
    common = load_npz(common_path)
    common["aversion"] = common["aversion"].copy()
    original_aversion = float(common["aversion"][0])
    common["aversion"][0] = (original_aversion + 0.25) % 0.75
    atomic_write_npz(common_path, **common)

    resumed = run_experiment(config, ExecutionConfig(max_workers=2))

    assert (resumed.completed, resumed.skipped, resumed.failed, resumed.total) == (0, 18, 0, 18)
    with pytest.raises(ValueError, match="hash de aleatoriedade comum"):
        generate_report(config.experiment_dir)


def test_result_corruption_is_rejected_and_marked_failed_on_resume(tmp_path: Path) -> None:
    config = _config(tmp_path)
    run_experiment(config)
    result_path = config.experiment_dir / "raw" / "realization_000" / "none.npz"
    result = load_npz(result_path)
    result["final_wealth"] = result["final_wealth"].copy()
    result["final_wealth"][0] += 1.0
    atomic_write_npz(result_path, **result)

    resumed = run_experiment(config, ExecutionConfig(max_workers=2))

    assert (resumed.completed, resumed.skipped, resumed.failed, resumed.total) == (0, 17, 1, 18)
    entry = read_json(config.experiment_dir / "manifest.json")["realizations"]["000"]["configurations"]["none"]
    assert entry["status"] == "failed"
    assert entry["error"]
    with pytest.raises(ValueError):
        generate_report(config.experiment_dir)


def test_cli_all_generates_report_and_blocks_analysis_for_corrupt_result(
    tmp_path: Path,
) -> None:
    root = Path(__file__).resolve().parents[1]
    command = [
        sys.executable,
        "-m",
        "experiments.run_experiment",
        "all",
        "--experiment-id",
        "cli-e2e",
        "--results-root",
        str(tmp_path),
        "--max-workers",
        "2",
        "--n-realizations",
        "2",
        "--n-agents",
        "10",
        "--n-steps",
        "4",
        "--transient-start",
        "1",
        "--analysis-end",
        "4",
        "--mobility-delta",
        "1",
        "--snapshot-interval",
        "2",
    ]
    environment = {**os.environ, "MPLBACKEND": "Agg"}
    first = subprocess.run(
        command, cwd=root, env=environment, check=True, capture_output=True, text=True
    )
    assert "completed=18" in first.stdout
    experiment_dir = tmp_path / "cli-e2e"
    assert {path.name for path in (experiment_dir / "tables").iterdir()} == set(TABLE_NAMES)
    assert {path.name for path in (experiment_dir / "figures").iterdir()} == set(FIGURE_NAMES)

    result_path = experiment_dir / "raw" / "realization_000" / "none.npz"
    result = load_npz(result_path)
    result["final_gini"] = np.array(float(result["final_gini"]) + 0.1)
    atomic_write_npz(result_path, **result)
    shutil.rmtree(experiment_dir / "tables")
    shutil.rmtree(experiment_dir / "figures")

    second = subprocess.run(
        command, cwd=root, env=environment, capture_output=True, text=True
    )
    assert second.returncode == 1
    assert "failed=1" in second.stdout
    assert "análise" in second.stderr
    assert not (experiment_dir / "tables").exists()
    assert not (experiment_dir / "figures").exists()
