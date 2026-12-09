from pathlib import Path

from pathlib import Path

import numpy as np
import pytest

from experiments import runner as runner_module
from experiments.configuration import (
    ExperimentConfig,
    ScenarioIdentity,
    ScenarioWorkItem,
    protocol_document,
    scenario_output_path,
)
from experiments.manifest import ManifestManager, initial_manifest
from experiments.randomization import generate_realization_randomness
from experiments.storage import (
    atomic_write_json,
    create_staged_npz,
    publish_staged_npz,
    read_json,
)
from experiments.validation import (
    common_metadata,
    common_randomness_sha256,
    scenario_output_view_from_result,
)
from simulation.engine import run_simulation


PROTOCOL_HASH = "protocol-hash"


def _config(tmp_path: Path, seed: int) -> ExperimentConfig:
    return ExperimentConfig(
        experiment_id=f"manifest-properties-{seed}",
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
    realization_id: int,
    configuration_tag: str,
    common_hash: str,
) -> ScenarioWorkItem:
    key = next(key for key in config.configurations if key.tag == configuration_tag)
    identity = ScenarioIdentity(realization_id, configuration_tag)
    return ScenarioWorkItem(
        identity=identity,
        key=key,
        output_path=scenario_output_path(config.experiment_dir, identity),
        common_hash=common_hash,
    )


def _publish_metadata(item: ScenarioWorkItem) -> None:
    staged_path = create_staged_npz(
        item.output_path,
        realization_id=np.array(item.identity.realization_id),
        configuration_tag=np.array(item.identity.configuration_tag),
        protocol_sha256=np.array(PROTOCOL_HASH),
        common_randomness_sha256=np.array(item.common_hash),
    )
    publish_staged_npz(staged_path, item.output_path)


def _entry(manager: ManifestManager, item: ScenarioWorkItem) -> dict[str, object]:
    return manager.manifest["realizations"][f"{item.identity.realization_id:03d}"][
        "configurations"
    ][item.identity.configuration_tag]


def _completed_count(manager: ManifestManager) -> int:
    return sum(
        entry["status"] == "completed"
        for realization in manager.manifest["realizations"].values()
        for entry in realization["configurations"].values()
    )


@pytest.mark.parametrize("seed", range(100))
def test_manifest_transitions_preserve_latest_state_and_completed_updates(
    tmp_path: Path,
    seed: int,
) -> None:
    # Feature: parallel-scenario-execution, Property 16: Transições de manifesto não perdem conclusões
    rng = np.random.default_rng(seed)
    config = _config(tmp_path, seed)
    manager = ManifestManager.create(config.experiment_dir, config, PROTOCOL_HASH)
    latest_manager = ManifestManager(
        manager.manifest_path,
        config,
        PROTOCOL_HASH,
    )

    realization_zero_hash = f"common-zero-{seed}"
    realization_one_hash = f"common-one-{seed}"
    item_zero = _item(config, 0, "none", realization_zero_hash)
    item_one = _item(config, 0, "wealth_tau0.05", realization_zero_hash)
    item_two = _item(config, 1, "transaction_tau0.1", realization_one_hash)

    assert _entry(manager, item_zero) == {"status": "pending"}
    assert _entry(latest_manager, item_one) == {"status": "pending"}

    # The generated valid path exercises pending -> running -> failed -> running
    # repeatedly, with both manager instances observing the latest JSON state.
    manager.mark_running([item_zero])
    assert _entry(latest_manager, item_zero) == {"status": "running"}

    # Once a realization hash is recorded, a conflicting hash is rejected
    # without changing the latest entry or its realization-level hash.
    conflicting_item = _item(config, 0, "none", f"wrong-{seed}")
    with pytest.raises(ValueError, match="hash comum"):
        latest_manager.mark_running([conflicting_item])
    assert _entry(manager, item_zero) == {"status": "running"}
    with pytest.raises(ValueError, match="hash comum"):
        latest_manager.fail(conflicting_item, "simulation", "conflicting common hash")
    assert _entry(manager, item_zero) == {"status": "running"}

    retry_count = int(rng.integers(1, 4))
    for retry in range(retry_count):
        stage = f"simulation-{seed}-{retry}"
        cause = f"generated failure {seed}-{retry}"
        latest_manager.fail(item_zero, stage, cause)
        failed_entry = _entry(manager, item_zero)
        assert failed_entry == {"status": "failed", "stage": stage, "error": cause}
        manager.mark_running([item_zero])
        assert _entry(latest_manager, item_zero) == {"status": "running"}

    _publish_metadata(item_zero)
    manager.complete(item_zero, "raw/realization_000/none.npz")
    assert _completed_count(latest_manager) == 1

    # Empty diagnostics are rejected and leave the completed transition intact.
    with pytest.raises(ValueError, match="stage"):
        latest_manager.fail(item_zero, " ", "cause")
    with pytest.raises(ValueError, match="cause"):
        latest_manager.fail(item_zero, "simulation", " ")
    assert _entry(manager, item_zero)["status"] == "completed"

    # A completed scenario cannot be failed or reopened. Repeating completion
    # with the same canonical artifact is intentionally idempotent.
    with pytest.raises(ValueError, match="completed"):
        latest_manager.fail(item_zero, "simulation", "cannot fail completed")
    with pytest.raises(ValueError, match="completed|artefato final existente"):
        manager.mark_running([item_zero])
    latest_manager.complete(item_zero, "raw/realization_000/none.npz")
    assert _completed_count(manager) == 1

    # The remaining scenarios are dispatched as one serialized batch. Their
    # completion order is generated, but each update is applied to latest state.
    latest_manager.mark_running([item_one, item_two])
    assert _entry(manager, item_one) == {"status": "running"}
    assert _entry(manager, item_two) == {"status": "running"}
    _publish_metadata(item_one)
    _publish_metadata(item_two)

    completion_order = [item_one, item_two]
    rng.shuffle(completion_order)
    for index, item in enumerate(completion_order):
        completing_manager = manager if index % 2 == 0 else latest_manager
        relative_file = (
            f"raw/realization_{item.identity.realization_id:03d}/"
            f"{item.identity.configuration_tag}.npz"
        )
        completing_manager.complete(item, relative_file)
        assert _entry(manager, item)["status"] == "completed"

        # Completion can be retried after a serialized update without adding a
        # duplicate transition or changing the stored hashes.
        latest_manager.complete(item, relative_file)
        completed_entry = _entry(manager, item)
        assert completed_entry["protocol_sha256"] == PROTOCOL_HASH
        assert completed_entry["common_randomness_sha256"] == item.common_hash

    assert _completed_count(manager) == 3
    for item in (item_zero, item_one, item_two):
        assert _entry(latest_manager, item)["status"] == "completed"



def _random_valid_config(seed: int, results_root: Path) -> ExperimentConfig:
    rng = np.random.default_rng(seed)
    n_steps = int(rng.integers(6, 20))
    transient_start = int(rng.integers(1, n_steps - 1))
    analysis_end = int(rng.integers(transient_start + 1, n_steps + 1))
    mobility_delta = int(rng.integers(1, analysis_end - transient_start + 1))
    n_agents = int(rng.choice(np.array([10, 15, 20, 25], dtype=np.int64)))

    return ExperimentConfig(
        experiment_id=f"property-{seed}",
        results_root=str(results_root),
        n_realizations=int(rng.integers(2, 7)),
        n_agents=n_agents,
        n_steps=n_steps,
        initial_wealth=float(rng.uniform(0.25, 4.0)),
        snapshot_interval=int(rng.integers(1, n_steps + 1)),
        base_seed=int(rng.integers(0, 2**32)),
        transient_start=transient_start,
        analysis_end=analysis_end,
        mobility_delta=mobility_delta,
    )


@pytest.mark.parametrize("seed", range(100))
def test_initial_manifest_covers_canonical_grid(seed: int, tmp_path: Path) -> None:
    # Feature: parallel-scenario-execution, Property 13: Manifesto inicial cobre exatamente a grade
    config = _random_valid_config(seed, tmp_path)
    protocol = protocol_document(config)
    protocol_hash = protocol["protocol_sha256"]
    expected_realizations = [
        f"{realization_id:03d}" for realization_id in range(config.n_realizations)
    ]
    expected_tags = [key.tag for key in config.configurations]
    expected_identities = {
        (realization_name, tag)
        for realization_name in expected_realizations
        for tag in expected_tags
    }

    expected = initial_manifest(config, protocol_hash)
    manager = ManifestManager.create(config.experiment_dir, config, protocol_hash)
    manifest = manager.manifest

    assert manifest == expected
    assert read_json(manager.manifest_path) == expected
    assert manifest["schema_version"] == 1
    assert manifest["protocol_sha256"] == protocol_hash
    assert list(manifest["realizations"]) == expected_realizations

    identities = {
        (realization_name, tag)
        for realization_name, realization in manifest["realizations"].items()
        for tag in realization["configurations"]
    }
    assert identities == expected_identities
    assert len(identities) == config.n_realizations * len(expected_tags)

    for realization_name in expected_realizations:
        realization = manifest["realizations"][realization_name]
        assert realization["common_randomness_sha256"] is None
        assert set(realization["configurations"]) == set(expected_tags)
        assert len(realization["configurations"]) == len(expected_tags)
        assert list(expected["realizations"][realization_name]["configurations"]) == expected_tags
        assert all(
            entry == {"status": "pending"}
            for entry in realization["configurations"].values()
        )
        assert all(
            entry["status"] != "completed"
            for entry in realization["configurations"].values()
        )


def _valid_result_data(
    config: ExperimentConfig,
    item: ScenarioWorkItem,
    seed: int,
) -> dict[str, np.ndarray]:
    randomness, tiebreak = generate_realization_randomness(
        np.random.SeedSequence(seed),
        config.n_agents,
        config.n_steps,
    )
    common_hash = common_randomness_sha256(
        randomness,
        tiebreak,
        common_metadata(config, item.identity.realization_id),
    )
    assert common_hash == item.common_hash
    result = run_simulation(
        config.simulation_config(item.key),
        randomness,
        config.required_snapshot_steps,
    )
    return scenario_output_view_from_result(
        result,
        realization_id=item.identity.realization_id,
        key=item.key,
        protocol_sha256=PROTOCOL_HASH,
        common_hash=item.common_hash,
    ).as_dict()


def _publish_full_result(path: Path, data: dict[str, np.ndarray]) -> None:
    staged_path = create_staged_npz(path, **data)
    publish_staged_npz(staged_path, path)


@pytest.mark.parametrize("seed", range(100))
def test_completed_implies_published_valid_canonical_final(
    tmp_path: Path,
    seed: int,
) -> None:
    """A completed entry requires a published, canonical, valid final artifact."""
    # Feature: parallel-scenario-execution, Property 15: `completed` implica publicação final válida
    rng = np.random.default_rng(seed)
    config = _config(tmp_path, seed)
    key = config.configurations[int(rng.integers(0, len(config.configurations)))]
    randomness, tiebreak = generate_realization_randomness(
        np.random.SeedSequence(seed), config.n_agents, config.n_steps
    )
    common_hash = common_randomness_sha256(
        randomness, tiebreak, common_metadata(config, 0)
    )
    item = _item(config, 0, key.tag, common_hash)
    manager = ManifestManager.create(
        config.experiment_dir,
        config,
        PROTOCOL_HASH,
        final_validator=runner_module._final_validator(config, PROTOCOL_HASH),
    )
    manager.mark_running([item])
    final_path = item.output_path
    relative_file = f"raw/realization_000/{key.tag}.npz"
    data = _valid_result_data(config, item, seed)

    invalid_mutations = (
        "missing_final",
        "staged_only",
        "wrong_relative_path",
        "wrong_protocol_hash",
        "wrong_common_hash",
        "wrong_configuration",
        "wrong_realization",
        "invalid_metric",
        "missing_field",
        "manifest_common_hash",
    )
    mutation = (
        None
        if seed % 10 == 0
        else invalid_mutations[int(rng.integers(0, len(invalid_mutations)))]
    )

    if mutation is None:
        _publish_full_result(final_path, data)
        manager.complete(item, relative_file)
        assert _entry(manager, item) == {
            "status": "completed",
            "file": relative_file,
            "protocol_sha256": PROTOCOL_HASH,
            "common_randomness_sha256": common_hash,
        }
        assert final_path.is_file()
        assert not list(final_path.parent.glob("*.staged-*"))
        return

    if mutation == "missing_final":
        pass
    elif mutation == "staged_only":
        create_staged_npz(final_path, **data)
    elif mutation == "wrong_relative_path":
        _publish_full_result(final_path, data)
        relative_file = "raw/realization_000/not-canonical.npz"
    elif mutation == "wrong_protocol_hash":
        data["protocol_sha256"] = np.array("other-protocol")
        _publish_full_result(final_path, data)
    elif mutation == "wrong_common_hash":
        data["common_randomness_sha256"] = np.array("other-common")
        _publish_full_result(final_path, data)
    elif mutation == "wrong_configuration":
        other_key = next(candidate for candidate in config.configurations if candidate.tag != key.tag)
        data["configuration_tag"] = np.array(other_key.tag)
        _publish_full_result(final_path, data)
    elif mutation == "wrong_realization":
        data["realization_id"] = np.array(1, dtype=np.int64)
        _publish_full_result(final_path, data)
    elif mutation == "invalid_metric":
        data["final_gini"] = data["final_gini"] + 0.1
        _publish_full_result(final_path, data)
    elif mutation == "missing_field":
        del data["final_gini"]
        _publish_full_result(final_path, data)
    elif mutation == "manifest_common_hash":
        manifest = manager.load()
        manifest["realizations"]["000"]["common_randomness_sha256"] = "other-common"
        atomic_write_json(manager.manifest_path, manifest)
        _publish_full_result(final_path, data)
    else:
        raise AssertionError(f"mutação não coberta: {mutation}")

    with pytest.raises(ValueError):
        manager.complete(item, relative_file)
    assert _entry(manager, item)["status"] == "running"
    assert _entry(manager, item)["status"] != "completed"
