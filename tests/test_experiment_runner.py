from pathlib import Path

import numpy as np
import pytest

from analysis.reporting import generate_report
from experiments.configuration import (
    ExecutionConfig,
    ExperimentConfig,
    ScenarioIdentity,
    protocol_document,
    scenario_output_path,
)
from experiments import runner as runner_module
from experiments.manifest import ManifestManager
from experiments.runner import run_experiment
from experiments.storage import (
    atomic_write_json,
    atomic_write_npz,
    create_staged_npz,
    load_npz,
    read_json,
)


def _small_config(tmp_path, experiment_id: str) -> ExperimentConfig:
    return ExperimentConfig(
        experiment_id=experiment_id,
        results_root=str(tmp_path),
        n_realizations=2,
        n_agents=20,
        n_steps=8,
        transient_start=3,
        analysis_end=8,
        mobility_delta=2,
        snapshot_interval=4,
    )


def test_runner_creates_18_results_and_resumes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = _small_config(tmp_path, "runner")
    first = run_experiment(config)
    assert (first.completed, first.skipped, first.total) == (18, 0, 18)
    hashes = []
    for realization_id in range(2):
        directory = tmp_path / "runner" / "raw" / f"realization_{realization_id:03d}"
        files = sorted(path for path in directory.glob("*.npz") if path.name != "common_inputs.npz")
        assert len(files) == 9
        realization_hashes = {load_npz(path)["common_randomness_sha256"].item() for path in files}
        assert len(realization_hashes) == 1
        hashes.extend(realization_hashes)
    assert hashes[0] != hashes[1]

    manifest_path = config.experiment_dir / "manifest.json"
    manifest = read_json(manifest_path)
    interrupted_entry = manifest["realizations"]["000"]["configurations"]["none"]
    interrupted_entry.clear()
    interrupted_entry["status"] = "running"
    atomic_write_json(manifest_path, manifest)

    def fail_if_resimulated(*args: object, **kwargs: object) -> None:
        raise AssertionError("resultado publicado foi simulado novamente")

    monkeypatch.setattr("experiments.runner.run_simulation", fail_if_resimulated)
    second = run_experiment(config)
    assert (second.completed, second.skipped) == (0, 18)
    recovered = read_json(manifest_path)["realizations"]["000"]["configurations"]["none"]
    assert recovered["status"] == "completed"
    assert recovered["file"] == "raw/realization_000/none.npz"


def test_invalid_published_result_marks_interrupted_run_failed(tmp_path: Path) -> None:
    config = _small_config(tmp_path, "invalid-interrupted")
    run_experiment(config)
    result_path = config.experiment_dir / "raw" / "realization_000" / "none.npz"
    data = load_npz(result_path)
    data["tax_rate"] = np.array(0.3)
    atomic_write_npz(result_path, **data)

    manifest_path = config.experiment_dir / "manifest.json"
    manifest = read_json(manifest_path)
    entry = manifest["realizations"]["000"]["configurations"]["none"]
    entry.clear()
    entry["status"] = "running"
    atomic_write_json(manifest_path, manifest)

    summary = run_experiment(config)
    assert (summary.completed, summary.skipped, summary.failed, summary.total) == (0, 17, 1, 18)

    failed = read_json(manifest_path)["realizations"]["000"]["configurations"]["none"]
    assert failed["status"] == "failed"
    assert "tax_rate incompatível" in failed["error"]


@pytest.mark.parametrize("field", ["mobility_tiebreak", "pairs"])
def test_common_input_corruption_blocks_resume_and_analysis(tmp_path, field) -> None:
    config = _small_config(tmp_path, f"common-{field}")
    run_experiment(config)
    path = config.experiment_dir / "raw" / "realization_000" / "common_inputs.npz"
    data = load_npz(path)
    corrupted = data[field].copy()
    if field == "mobility_tiebreak":
        corrupted[[0, 1]] = corrupted[[1, 0]]
    else:
        corrupted[0, 0] = corrupted[0, 0, ::-1]
    data[field] = corrupted
    atomic_write_npz(path, **data)

    summary = run_experiment(config)
    assert (summary.completed, summary.skipped, summary.failed, summary.total) == (0, 18, 0, 18)
    entries = read_json(config.experiment_dir / "manifest.json")["realizations"]["000"]["configurations"]
    assert all(entry["status"] == "completed" for entry in entries.values())
    with pytest.raises(ValueError, match="hash de aleatoriedade comum"):
        generate_report(config.experiment_dir)


@pytest.mark.parametrize("mutation", ["missing", "derived"])
def test_noncanonical_protocol_blocks_resume_and_analysis(tmp_path, mutation) -> None:
    config = _small_config(tmp_path, f"protocol-{mutation}")
    run_experiment(config)
    path = config.experiment_dir / "protocol.json"
    protocol = read_json(path)
    if mutation == "missing":
        del protocol["configuration_tags"]
    else:
        protocol["temporal_parameters_provisional"] = False
    atomic_write_json(path, protocol)

    with pytest.raises(ValueError, match="protocolo incompatível"):
        run_experiment(config)
    with pytest.raises(ValueError, match="protocolo"):
        generate_report(config.experiment_dir)


@pytest.mark.parametrize("mutation", ["tax_rate", "missing_metric", "final_snapshot"])
def test_result_corruption_blocks_resume_and_analysis(tmp_path, mutation) -> None:
    config = _small_config(tmp_path, f"result-{mutation}")
    run_experiment(config)
    path = config.experiment_dir / "raw" / "realization_000" / "none.npz"
    data = load_npz(path)
    if mutation == "tax_rate":
        data["tax_rate"] = np.array(0.3)
    elif mutation == "missing_metric":
        del data["final_gini"]
    else:
        data["final_wealth"] = data["final_wealth"].copy()
        data["final_wealth"][0] += 1.0
    atomic_write_npz(path, **data)

    summary = run_experiment(config)
    assert (summary.completed, summary.skipped, summary.failed, summary.total) == (0, 17, 1, 18)
    failed = read_json(config.experiment_dir / "manifest.json")["realizations"]["000"]["configurations"]["none"]
    assert failed["status"] == "failed"
    with pytest.raises(ValueError):
        generate_report(config.experiment_dir)

def test_preflight_rejects_before_warmup_lease_or_disk_effects(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = _small_config(tmp_path, "preflight-order")
    events: list[str] = []

    def reject_memory(*args: object, **kwargs: object) -> object:
        raise RuntimeError("capacidade insuficiente")

    def unexpected_warmup() -> None:
        events.append("warmup")

    def unexpected_lease(path: Path) -> object:
        events.append("lease")
        raise AssertionError("o lease não deve ser adquirido no preflight")

    monkeypatch.setattr(runner_module, "estimate_batch_memory", reject_memory)
    monkeypatch.setattr(runner_module, "warm_numba_kernels", unexpected_warmup)
    monkeypatch.setattr(runner_module.DirectoryLease, "acquire", unexpected_lease)

    with pytest.raises(RuntimeError, match="capacidade insuficiente"):
        run_experiment(config, execution=ExecutionConfig(max_workers=2))

    assert events == []
    assert not config.experiment_dir.exists()
    assert not (tmp_path / ".preflight-order.lease").exists()


def test_warmup_precedes_lease_and_lease_is_released_on_coordinator_error(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = _small_config(tmp_path, "warmup-lease-order")
    events: list[str] = []

    class FakeLease:
        @classmethod
        def acquire(cls, experiment_dir: Path) -> "FakeLease":
            events.append("lease")
            return cls()

        def release(self) -> None:
            events.append("release")

    def warmup() -> None:
        events.append("warmup")

    def fail_prepare(experiment_config: ExperimentConfig) -> object:
        raise RuntimeError("falha de preparação")

    monkeypatch.setattr(runner_module, "warm_numba_kernels", warmup)
    monkeypatch.setattr(runner_module, "DirectoryLease", FakeLease)
    monkeypatch.setattr(runner_module, "_prepare_experiment", fail_prepare)

    with pytest.raises(RuntimeError, match="falha de preparação"):
        run_experiment(config)

    assert events == ["warmup", "lease", "release"]
    assert not config.experiment_dir.exists()


def test_common_inputs_are_generated_once_and_validated_before_classification(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = _small_config(tmp_path, "common-preparation")
    experiment_dir = config.experiment_dir
    experiment_dir.mkdir(parents=True)
    protocol = protocol_document(config)
    manager = ManifestManager.create(
        experiment_dir,
        config,
        protocol["protocol_sha256"],
    )
    calls: list[int] = []
    original = runner_module.generate_realization_randomness

    def generate_once(*args: object, **kwargs: object) -> object:
        calls.append(len(calls))
        return original(*args, **kwargs)

    monkeypatch.setattr(runner_module, "generate_realization_randomness", generate_once)
    seeds = list(np.random.SeedSequence(config.base_seed).spawn(config.n_realizations))
    loaded, failures, errors = runner_module._prepare_common_inputs(
        config=config,
        experiment_dir=experiment_dir,
        protocol_sha256=protocol["protocol_sha256"],
        manifest_manager=manager,
        manifest_path=manager.manifest_path,
        realization_seeds=seeds,
    )

    assert set(loaded) == {0, 1}
    assert failures == []
    assert errors == []
    assert calls == [0, 1]
    assert all(
        (experiment_dir / "raw" / f"realization_{realization_id:03d}" / "common_inputs.npz").is_file()
        for realization_id in range(config.n_realizations)
    )

    loaded_again, failures_again, errors_again = runner_module._prepare_common_inputs(
        config=config,
        experiment_dir=experiment_dir,
        protocol_sha256=protocol["protocol_sha256"],
        manifest_manager=manager,
        manifest_path=manager.manifest_path,
        realization_seeds=seeds,
    )
    assert set(loaded_again) == set(loaded)
    assert failures_again == []
    assert errors_again == []
    assert calls == [0, 1]

    manifest = manager.load()
    assert all(
        manifest["realizations"][f"{realization_id:03d}"]["common_randomness_sha256"]
        == loaded[realization_id].common_hash
        for realization_id in range(config.n_realizations)
    )


def test_resume_classification_is_canonical_and_preserves_valid_finals(
    tmp_path: Path,
) -> None:
    config = _small_config(tmp_path, "resume-classification")
    first = run_experiment(config)
    assert first.failed == 0

    experiment_dir = config.experiment_dir
    protocol = read_json(experiment_dir / "protocol.json")
    protocol_hash = protocol["protocol_sha256"]
    manifest_path = experiment_dir / "manifest.json"
    manager = ManifestManager(
        manifest_path,
        config,
        protocol_hash,
        final_validator=runner_module._final_validator(config, protocol_hash),
    )
    seeds = list(np.random.SeedSequence(config.base_seed).spawn(config.n_realizations))
    common_inputs, preparation_failures, preparation_errors = runner_module._prepare_common_inputs(
        config=config,
        experiment_dir=experiment_dir,
        protocol_sha256=protocol_hash,
        manifest_manager=manager,
        manifest_path=manifest_path,
        realization_seeds=seeds,
    )
    assert preparation_failures == []
    assert preparation_errors == []

    valid_path = scenario_output_path(
        experiment_dir,
        ScenarioIdentity(0, "none"),
    )
    valid_bytes = valid_path.read_bytes()
    manifest = manager.load()
    realization = manifest["realizations"]["000"]["configurations"]
    realization["wealth_tau0.05"] = {"status": "running"}
    wealth_completed_entry = dict(realization["wealth_tau0.1"])
    realization["wealth_tau0.1"] = wealth_completed_entry
    wealth_missing_path = scenario_output_path(
        experiment_dir,
        ScenarioIdentity(0, "wealth_tau0.1"),
    )
    wealth_missing_path.unlink()
    realization["wealth_tau0.2"] = {"status": "pending"}
    staged_target = scenario_output_path(
        experiment_dir,
        ScenarioIdentity(0, "wealth_tau0.2"),
    )
    staged_target.unlink()
    staged_path = create_staged_npz(staged_target, marker=np.array(1, dtype=np.int64))
    realization["transaction_tau0.05"] = {"status": "failed", "stage": "simulation", "error": "old failure"}
    failed_without_final = scenario_output_path(
        experiment_dir,
        ScenarioIdentity(0, "transaction_tau0.05"),
    )
    failed_without_final.unlink()
    unexpected_identity = ScenarioIdentity(0, "transaction_tau0.1")
    realization["transaction_tau0.1"] = {"status": "pending"}
    unexpected_path = scenario_output_path(experiment_dir, unexpected_identity)
    assert unexpected_path.exists()
    atomic_write_json(manifest_path, manifest)

    executable, skipped, failures = runner_module._classify_resumption(
        config=config,
        execution=ExecutionConfig(max_workers=3),
        experiment_dir=experiment_dir,
        protocol_sha256=protocol_hash,
        manifest_manager=manager,
        manifest_path=manifest_path,
        common_hashes={rid: ci.common_hash for rid, ci in common_inputs.items()},
    )

    assert skipped == 14
    assert [item.identity.configuration_tag for item in executable] == [
        "wealth_tau0.1",
        "wealth_tau0.2",
        "transaction_tau0.05",
    ]
    assert failures == [unexpected_identity]
    assert valid_path.read_bytes() == valid_bytes
    assert manager.load()["realizations"]["000"]["configurations"]["wealth_tau0.05"]["status"] == "completed"
    assert staged_path.exists()
    assert not staged_target.exists()
    assert manager.load()["realizations"]["000"]["configurations"]["transaction_tau0.1"]["status"] == "failed"


def test_failed_scenario_is_isolated_and_summary_is_terminal(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = _small_config(tmp_path, "failure-isolation")
    target = ScenarioIdentity(0, "none")
    original = runner_module._finalize_batch_row

    def finalize_with_one_failure(*args: object, **kwargs: object) -> None:
        item = args[2]
        if item.identity == target:
            raise runner_module._FinalizationError(
                "validation",
                ValueError("falha injetada no cenário none"),
            )
        original(*args, **kwargs)

    monkeypatch.setattr(runner_module, "_finalize_batch_row", finalize_with_one_failure)
    summary = run_experiment(config, execution=ExecutionConfig(max_workers=2))

    assert (summary.completed, summary.skipped, summary.failed, summary.total) == (17, 0, 1, 18)
    assert [(failure.identity, failure.stage) for failure in summary.failures] == [
        (target, "validation")
    ]
    manifest = read_json(config.experiment_dir / "manifest.json")
    assert manifest["realizations"]["000"]["configurations"]["none"] == {
        "status": "failed",
        "stage": "validation",
        "error": "falha injetada no cenário none",
    }
    assert all(
        entry["status"] == "completed"
        for realization in manifest["realizations"].values()
        for tag, entry in realization["configurations"].items()
        if not (realization is manifest["realizations"]["000"] and tag == "none")
    )
    assert not (tmp_path / ".failure-isolation.lease").exists()
