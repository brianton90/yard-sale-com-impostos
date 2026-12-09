from pathlib import Path

import numpy as np
import pytest

from experiments.configuration import (
    ExperimentConfig,
    ScenarioIdentity,
    ScenarioWorkItem,
    scenario_output_path,
)
from experiments.manifest import ManifestManager
from experiments.storage import create_staged_npz, publish_staged_npz, read_json


PROTOCOL_HASH = "protocol-hash"


def _config(tmp_path: Path, experiment_id: str = "manifest") -> ExperimentConfig:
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


def _item(
    config: ExperimentConfig,
    realization_id: int = 0,
    configuration_tag: str = "none",
    common_hash: str = "common-hash-000",
) -> ScenarioWorkItem:
    key = next(key for key in config.configurations if key.tag == configuration_tag)
    identity = ScenarioIdentity(realization_id, configuration_tag)
    return ScenarioWorkItem(
        identity=identity,
        key=key,
        output_path=scenario_output_path(config.experiment_dir, identity),
        common_hash=common_hash,
    )


def _publish_metadata(item: ScenarioWorkItem, protocol_hash: str) -> None:
    final_path = item.output_path
    staged_path = create_staged_npz(
        final_path,
        realization_id=np.array(item.identity.realization_id),
        configuration_tag=np.array(item.identity.configuration_tag),
        protocol_sha256=np.array(protocol_hash),
        common_randomness_sha256=np.array(item.common_hash),
    )
    publish_staged_npz(staged_path, final_path)


def test_manifest_initializes_exact_pending_grid_and_tracks_lifecycle(tmp_path: Path) -> None:
    config = _config(tmp_path)
    manager = ManifestManager.create(config.experiment_dir, config, PROTOCOL_HASH)

    initial = manager.manifest
    entries = [
        entry
        for realization in initial["realizations"].values()
        for entry in realization["configurations"].values()
    ]
    assert len(entries) == 18
    assert all(entry == {"status": "pending"} for entry in entries)

    item = _item(config)
    manager.mark_running([item])
    running = manager.manifest
    running_entry = running["realizations"]["000"]["configurations"]["none"]
    assert running_entry == {"status": "running"}
    assert running["realizations"]["000"]["common_randomness_sha256"] == item.common_hash

    manager.fail(item, "simulation", "worker failed")
    failed = manager.manifest["realizations"]["000"]["configurations"]["none"]
    assert failed == {
        "status": "failed",
        "stage": "simulation",
        "error": "worker failed",
    }

    manager.mark_running([item])
    _publish_metadata(item, PROTOCOL_HASH)
    relative_file = "raw/realization_000/none.npz"
    manager.complete(item, relative_file)
    completed = manager.manifest["realizations"]["000"]["configurations"]["none"]
    assert completed == {
        "status": "completed",
        "file": relative_file,
        "protocol_sha256": PROTOCOL_HASH,
        "common_randomness_sha256": item.common_hash,
    }

    manager.complete(item, relative_file)
    with pytest.raises(ValueError, match="completed"):
        manager.fail(item, "simulation", "cannot fail completed")


def test_manifest_completion_requires_published_valid_canonical_artifact(
    tmp_path: Path,
) -> None:
    config = _config(tmp_path, "completion-preconditions")
    manager = ManifestManager.create(config.experiment_dir, config, PROTOCOL_HASH)
    item = _item(config)
    relative_file = "raw/realization_000/none.npz"
    manager.mark_running([item])

    with pytest.raises(ValueError, match="artefato final não publicado"):
        manager.complete(item, relative_file)
    assert manager.manifest["realizations"]["000"]["configurations"]["none"] == {
        "status": "running"
    }

    staged_path = create_staged_npz(
        item.output_path,
        realization_id=np.array(item.identity.realization_id),
        configuration_tag=np.array(item.identity.configuration_tag),
        protocol_sha256=np.array("wrong-protocol"),
        common_randomness_sha256=np.array(item.common_hash),
    )
    publish_staged_npz(staged_path, item.output_path)
    with pytest.raises(ValueError, match="protocol_sha256 incompatível"):
        manager.complete(item, relative_file)
    assert manager.manifest["realizations"]["000"]["configurations"]["none"] == {
        "status": "running"
    }


def test_manifest_recovers_running_scenario_after_valid_publication(tmp_path: Path) -> None:
    config = _config(tmp_path, "recovery")
    manager = ManifestManager.create(config.experiment_dir, config, PROTOCOL_HASH)
    item = _item(config)
    manager.mark_running([item])
    _publish_metadata(item, PROTOCOL_HASH)

    manager.recover_completed(item, "raw/realization_000/none.npz")
    entry = read_json(manager.manifest_path)["realizations"]["000"]["configurations"]["none"]
    assert entry["status"] == "completed"
    assert entry["file"] == "raw/realization_000/none.npz"
