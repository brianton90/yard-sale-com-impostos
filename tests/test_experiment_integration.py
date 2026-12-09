import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

from analysis.reporting import FIGURE_NAMES, TABLE_NAMES
from experiments import runner as runner_module
from experiments.configuration import ExecutionConfig, ExperimentConfig, ScenarioIdentity
from experiments.manifest import ManifestManager
from experiments.storage import atomic_write_json, load_npz, read_json


def test_cli_all_resume_and_disk_only_analysis(tmp_path) -> None:
    root = Path(__file__).resolve().parents[1]
    command = [
        sys.executable, "-m", "experiments.run_experiment", "all",
        "--experiment-id", "integration", "--results-root", str(tmp_path),
        "--n-realizations", "2", "--n-agents", "20", "--n-steps", "8",
        "--transient-start", "3", "--analysis-end", "8",
        "--mobility-delta", "2", "--snapshot-interval", "4",
    ]
    environment = {**os.environ, "MPLBACKEND": "Agg"}
    first = subprocess.run(command, cwd=root, env=environment, check=True, capture_output=True, text=True)
    assert "completed=18" in first.stdout
    experiment = tmp_path / "integration"
    assert len(list((experiment / "raw").glob("realization_*/*.npz"))) == 20
    assert {path.name for path in (experiment / "tables").iterdir()} == set(TABLE_NAMES)
    assert {path.name for path in (experiment / "figures").iterdir()} == set(FIGURE_NAMES)

    simulate = command.copy()
    simulate[3] = "simulate"
    second = subprocess.run(simulate, cwd=root, env=environment, check=True, capture_output=True, text=True)
    assert "completed=0" in second.stdout and "skipped=18" in second.stdout

    for path in (experiment / "tables").iterdir():
        path.unlink()
    for path in (experiment / "figures").iterdir():
        path.unlink()
    analyze = [
        sys.executable, "-m", "experiments.run_experiment", "analyze",
        "--experiment-id", "integration", "--results-root", str(tmp_path),
    ]
    subprocess.run(analyze, cwd=root, env=environment, check=True, capture_output=True, text=True)
    assert {path.name for path in (experiment / "tables").iterdir()} == set(TABLE_NAMES)
    assert {path.name for path in (experiment / "figures").iterdir()} == set(FIGURE_NAMES)


def _finalization_config(tmp_path: Path, experiment_id: str) -> ExperimentConfig:
    return ExperimentConfig(
        experiment_id=experiment_id,
        results_root=str(tmp_path),
        n_realizations=2,
        n_agents=10,
        n_steps=2,
        transient_start=1,
        analysis_end=2,
        mobility_delta=1,
        snapshot_interval=1,
    )


def _target_path(config: ExperimentConfig) -> Path:
    return config.experiment_dir / "raw" / "realization_000" / "none.npz"


def _staged_paths(final_path: Path) -> list[Path]:
    return sorted(final_path.parent.glob(f".{final_path.stem}.staged-*.npz"))


def test_end_to_end_publication_validates_before_replacing_and_preserves_final(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = _finalization_config(tmp_path, "publication-order")
    target = _target_path(config)
    events: list[str] = []

    original_create = runner_module.create_staged_npz
    original_validate = runner_module.validate_result_file
    original_publish = runner_module.publish_staged_npz
    original_complete = ManifestManager.complete

    def record_create(final_path: Path, **arrays: np.ndarray) -> Path:
        if Path(final_path) == target:
            events.append("stage")
        return original_create(final_path, **arrays)

    def record_validate(path: Path, *args: object, **kwargs: object) -> dict[str, np.ndarray]:
        if Path(path).parent == target.parent and (
            Path(path).name == target.name or Path(path).name.startswith(".none.staged-")
        ):
            events.append("validate")
        return original_validate(path, *args, **kwargs)

    def record_publish(staged_path: Path, final_path: Path) -> None:
        if Path(final_path) == target:
            events.append("publish")
        return original_publish(staged_path, final_path)

    def record_complete(
        manager: ManifestManager,
        item: object,
        relative_file: str,
    ) -> None:
        if getattr(item, "identity", None) == ScenarioIdentity(0, "none"):
            events.append("manifest")
        return original_complete(manager, item, relative_file)

    monkeypatch.setattr(runner_module, "create_staged_npz", record_create)
    monkeypatch.setattr(runner_module, "validate_result_file", record_validate)
    monkeypatch.setattr(runner_module, "publish_staged_npz", record_publish)
    monkeypatch.setattr(ManifestManager, "complete", record_complete)

    first = runner_module.run_experiment(config, ExecutionConfig(max_workers=1))

    assert first.failed == 0
    assert first.completed == first.total == 18
    assert target.is_file()
    assert _staged_paths(target) == []
    assert events == ["stage", "validate", "publish", "manifest", "validate"]
    published = load_npz(target)
    assert published["realization_id"].item() == 0
    assert published["configuration_tag"].item() == "none"
    assert published["protocol_sha256"].item() == read_json(config.experiment_dir / "protocol.json")["protocol_sha256"]
    before = target.read_bytes()

    monkeypatch.undo()
    second = runner_module.run_experiment(config, ExecutionConfig(max_workers=2))

    assert (second.completed, second.skipped, second.failed) == (0, 18, 0)
    assert target.read_bytes() == before
    assert read_json(config.experiment_dir / "manifest.json")["realizations"]["000"]["configurations"]["none"]["status"] == "completed"


@pytest.mark.parametrize(
    ("failure", "expected_stage", "stage_retained"),
    [
        ("validation", "validation", True),
        ("write", "write", False),
        ("publication", "publication", True),
        ("manifest", "publication", False),
    ],
)
def test_end_to_end_finalization_failures_preserve_state_and_recover(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    failure: str,
    expected_stage: str,
    stage_retained: bool,
) -> None:
    config = _finalization_config(tmp_path, f"failure-{failure}")
    target = _target_path(config)
    target_identity = ScenarioIdentity(0, "none")

    if failure == "validation":
        original_validate = runner_module.validate_result_file

        def fail_staged_validation(path: Path, *args: object, **kwargs: object) -> dict[str, np.ndarray]:
            if Path(path).parent == target.parent and Path(path).name.startswith(".none.staged-"):
                raise ValueError("falha de validação staged injetada")
            return original_validate(path, *args, **kwargs)

        monkeypatch.setattr(runner_module, "validate_result_file", fail_staged_validation)
    elif failure == "write":
        original_create = runner_module.create_staged_npz

        def fail_staged_write(final_path: Path, **arrays: np.ndarray) -> Path:
            if Path(final_path) == target:
                raise OSError("falha de escrita staged injetada")
            return original_create(final_path, **arrays)

        monkeypatch.setattr(runner_module, "create_staged_npz", fail_staged_write)
    elif failure == "publication":
        original_publish = runner_module.publish_staged_npz

        def fail_publication(staged_path: Path, final_path: Path) -> None:
            if Path(final_path) == target:
                raise OSError("falha de publicação injetada")
            return original_publish(staged_path, final_path)

        monkeypatch.setattr(runner_module, "publish_staged_npz", fail_publication)
    else:
        original_complete = ManifestManager.complete

        def fail_manifest_completion(
            manager: ManifestManager,
            item: object,
            relative_file: str,
        ) -> None:
            if getattr(item, "identity", None) == target_identity:
                raise OSError("falha de persistência do manifesto injetada")
            return original_complete(manager, item, relative_file)

        monkeypatch.setattr(ManifestManager, "complete", fail_manifest_completion)

    first = runner_module.run_experiment(config, ExecutionConfig(max_workers=2))
    manifest_path = config.experiment_dir / "manifest.json"
    failed_entry = read_json(manifest_path)["realizations"]["000"]["configurations"]["none"]

    assert (first.completed, first.skipped, first.failed, first.total) == (17, 0, 1, 18)
    assert failed_entry["status"] == "failed"
    assert failed_entry["stage"] == expected_stage
    assert failed_entry["error"]
    assert bool(_staged_paths(target)) is stage_retained
    assert target.exists() is (failure == "manifest")

    monkeypatch.undo()

    if failure == "manifest":
        original_bytes = target.read_bytes()
        retry = runner_module.run_experiment(config, ExecutionConfig(max_workers=1))
        still_failed = read_json(manifest_path)["realizations"]["000"]["configurations"]["none"]
        assert (retry.completed, retry.skipped, retry.failed) == (0, 17, 1)
        assert still_failed["status"] == "failed"
        assert still_failed["stage"] == "resumption"
        assert target.read_bytes() == original_bytes

        manifest = read_json(manifest_path)
        manifest["realizations"]["000"]["configurations"]["none"] = {"status": "running"}
        atomic_write_json(manifest_path, manifest)
        recovered = runner_module.run_experiment(config, ExecutionConfig(max_workers=2))
        assert (recovered.completed, recovered.skipped, recovered.failed) == (0, 18, 0)
        assert target.read_bytes() == original_bytes
    else:
        retry = runner_module.run_experiment(config, ExecutionConfig(max_workers=1))
        assert (retry.completed, retry.skipped, retry.failed) == (1, 17, 0)
        assert target.is_file()
        assert read_json(manifest_path)["realizations"]["000"]["configurations"]["none"]["status"] == "completed"
        if stage_retained:
            assert _staged_paths(target)
        else:
            assert _staged_paths(target) == []
