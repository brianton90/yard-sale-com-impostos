from pathlib import Path

import numpy as np
import pytest

from experiments import runner as runner_module
from experiments.configuration import ExecutionConfig, ExperimentConfig, ScenarioIdentity
from experiments.storage import atomic_write_json, atomic_write_npz, load_npz, read_json
from experiments.runner import run_experiment


def _generated_config(tmp_path: Path, seed: int) -> ExperimentConfig:
    rng = np.random.default_rng(seed)
    n_steps = int(rng.integers(3, 6))
    return ExperimentConfig(
        experiment_id=f"common-failure-property-{seed}",
        results_root=str(tmp_path),
        n_realizations=3,
        n_agents=int(rng.choice(np.array([10, 15], dtype=np.int64))),
        n_steps=n_steps,
        base_seed=int(rng.integers(0, 2**31)),
        transient_start=1,
        analysis_end=n_steps,
        mobility_delta=1,
        snapshot_interval=int(rng.integers(1, 3)),
    )


def _scenario_path(config: ExperimentConfig, realization_id: int, tag: str) -> Path:
    return (
        config.experiment_dir
        / "raw"
        / f"realization_{realization_id:03d}"
        / f"{tag}.npz"
    )


# Feature: parallel-scenario-execution, Property 11: Isolamento de falha da Entrada_Comum
@pytest.mark.parametrize("failure_mode", ["corrupt", "generate"])
@pytest.mark.parametrize("seed", range(100))
def test_common_input_failure_isolates_incomplete_dependents_and_preserves_valid_results(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    failure_mode: str,
    seed: int,
) -> None:
    rng = np.random.default_rng(seed)
    config = _generated_config(tmp_path, seed)
    initial = run_experiment(config, execution=ExecutionConfig(max_workers=2))
    assert initial.failed == 0

    target_realization = seed % config.n_realizations if failure_mode == "generate" else int(
        rng.integers(0, config.n_realizations)
    )
    unaffected_realization = (target_realization + 1) % config.n_realizations
    tags = tuple(key.tag for key in config.configurations)

    # Keep valid completed finals in the failed realization and make two
    # different configurations incomplete. They must become failed, while the
    # valid files remain byte-for-byte unchanged.
    target_missing = (tags[0], tags[1])
    target_preserved = tags[2:]
    preserved_bytes = {
        tag: _scenario_path(config, target_realization, tag).read_bytes()
        for tag in target_preserved
    }
    manifest_path = config.experiment_dir / "manifest.json"
    manifest = read_json(manifest_path)
    target_entries = manifest["realizations"][f"{target_realization:03d}"]["configurations"]
    for index, tag in enumerate(target_missing):
        _scenario_path(config, target_realization, tag).unlink()
        target_entries[tag] = {
            "status": "running" if index == 0 else "failed",
            "stage": "old-stage" if index else None,
            "error": "old error" if index else None,
        }
        target_entries[tag] = {
            key: value
            for key, value in target_entries[tag].items()
            if value is not None
        }

    # Leave unrelated realizations executable as well, proving that the
    # preparation failure does not stop independent scenarios.
    unrelated_missing = (tags[3], tags[4])
    unrelated_entries = manifest["realizations"][f"{unaffected_realization:03d}"]["configurations"]
    for tag in unrelated_missing:
        _scenario_path(config, unaffected_realization, tag).unlink()
        unrelated_entries[tag] = {"status": "pending"}
    common_path = (
        config.experiment_dir
        / "raw"
        / f"realization_{target_realization:03d}"
        / "common_inputs.npz"
    )
    if failure_mode == "corrupt":
        common_data = load_npz(common_path)
        common_data["common_randomness_sha256"] = np.array("0" * 64)
        atomic_write_npz(common_path, **common_data)
    else:
        # Remove every common input so generation is invoked once per
        # realization in canonical order and the injected failure can target
        # any realization, not only realization zero.
        for realization_id in range(config.n_realizations):
            (
                config.experiment_dir
                / "raw"
                / f"realization_{realization_id:03d}"
                / "common_inputs.npz"
            ).unlink()

        original_generate = runner_module.generate_realization_randomness
        target_seed_call = 0

        def fail_target_generation(
            realization_seed: np.random.SeedSequence,
            n_agents: int,
            n_steps: int,
        ) -> tuple[object, np.ndarray]:
            nonlocal target_seed_call
            if target_seed_call == target_realization:
                target_seed_call += 1
                raise RuntimeError("falha de geração da entrada comum injetada")
            target_seed_call += 1
            return original_generate(realization_seed, n_agents, n_steps)

        monkeypatch.setattr(
            runner_module,
            "generate_realization_randomness",
            fail_target_generation,
        )

    atomic_write_json(manifest_path, manifest)
    resumed = run_experiment(config, execution=ExecutionConfig(max_workers=3))

    total = config.n_realizations * len(config.configurations)
    expected_failed = len(target_missing)
    expected_completed = len(unrelated_missing)
    expected_skipped = total - expected_failed - expected_completed
    assert (resumed.completed, resumed.skipped, resumed.failed, resumed.total) == (
        expected_completed,
        expected_skipped,
        expected_failed,
        total,
    )

    final_manifest = read_json(manifest_path)
    failure_identities = [
        ScenarioIdentity(target_realization, tag) for tag in target_missing
    ]
    assert [failure.identity for failure in resumed.failures] == failure_identities
    assert [failure.identity for failure in resumed.failures] == sorted(
        failure.identity for failure in resumed.failures
    )
    assert all(failure.stage == "preparation" for failure in resumed.failures)
    assert all(failure.cause for failure in resumed.failures)

    for tag in target_preserved:
        entry = final_manifest["realizations"][f"{target_realization:03d}"]["configurations"][tag]
        assert entry["status"] == "completed"
        assert _scenario_path(config, target_realization, tag).read_bytes() == preserved_bytes[tag]
    for tag in target_missing:
        entry = final_manifest["realizations"][f"{target_realization:03d}"]["configurations"][tag]
        assert entry["status"] == "failed"
        assert entry["stage"] == "preparation"
        assert entry["error"]
        assert not _scenario_path(config, target_realization, tag).exists()

    for realization_id in range(config.n_realizations):
        entries = final_manifest["realizations"][f"{realization_id:03d}"]["configurations"]
        for tag in tags:
            expected_status = (
                "failed"
                if realization_id == target_realization and tag in target_missing
                else "completed"
            )
            assert entries[tag]["status"] == expected_status
    for tag in unrelated_missing:
        assert _scenario_path(config, unaffected_realization, tag).exists()
