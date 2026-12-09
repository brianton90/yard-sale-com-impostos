from pathlib import Path
from typing import Callable

import numpy as np
import pytest

from experiments import runner as runner_module
from experiments.configuration import (
    ExecutionConfig,
    ExperimentConfig,
    ScenarioIdentity,
    ScenarioWorkItem,
    protocol_document,
    scenario_output_path,
    validate_scenario_grid,
)
from experiments.manifest import ManifestManager
from experiments.randomization import CommonInput, SimulationRandomness
from experiments.scheduler import BoundedScenarioScheduler
from experiments.storage import atomic_write_json, load_npz, read_json


_COMMON_HASHES = ("a" * 64, "b" * 64)


def _config(tmp_path: Path, seed: int) -> ExperimentConfig:
    return ExperimentConfig(
        experiment_id=f"resumption-property-{seed}",
        results_root=str(tmp_path),
        n_realizations=2,
        n_agents=10,
        n_steps=4,
        base_seed=seed,
        transient_start=1,
        analysis_end=4,
        mobility_delta=1,
        snapshot_interval=2,
    )


def _common_input(config: ExperimentConfig, common_hash: str) -> CommonInput:
    trades_per_step = config.n_agents // 2
    pairs = np.empty((config.n_steps, trades_per_step, 2), dtype=np.int64)
    for trade in range(trades_per_step):
        pairs[:, trade, 0] = 2 * trade
        pairs[:, trade, 1] = 2 * trade + 1
    return CommonInput(
        randomness=SimulationRandomness(
            aversion=np.full(config.n_agents, 0.25, dtype=np.float64),
            pairs=pairs,
            first_agent_wins=np.zeros(
                (config.n_steps, trades_per_step), dtype=np.bool_
            ),
        ),
        mobility_tiebreak=np.arange(config.n_agents, dtype=np.int64),
        common_hash=common_hash,
    )


def _artifact_validator(protocol_sha256: str) -> Callable[[Path, ScenarioWorkItem], None]:
    def validate(path: Path, item: ScenarioWorkItem) -> None:
        data = load_npz(path)
        expected = {
            "realization_id": item.identity.realization_id,
            "configuration_tag": item.identity.configuration_tag,
            "protocol_sha256": protocol_sha256,
            "common_randomness_sha256": item.common_hash,
        }
        for name, value in expected.items():
            assert name in data
            assert data[name].shape == ()
            assert data[name].item() == value
        if data["artifact_valid"].item() != 1:
            raise ValueError("artefato final inválido injetado")

    return validate


def _write_final(item: ScenarioWorkItem, protocol_sha256: str, valid: bool) -> None:
    item.output_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        item.output_path,
        realization_id=np.array(item.identity.realization_id, dtype=np.int64),
        configuration_tag=np.array(item.identity.configuration_tag),
        protocol_sha256=np.array(protocol_sha256),
        common_randomness_sha256=np.array(item.common_hash),
        artifact_valid=np.array(1 if valid else 0, dtype=np.int8),
    )


def _write_staged(item: ScenarioWorkItem, protocol_sha256: str, valid: bool) -> Path:
    item.output_path.parent.mkdir(parents=True, exist_ok=True)
    staged = item.output_path.with_name(f".{item.output_path.stem}.staged-property.npz")
    np.savez(
        staged,
        realization_id=np.array(item.identity.realization_id, dtype=np.int64),
        configuration_tag=np.array(item.identity.configuration_tag),
        protocol_sha256=np.array(protocol_sha256),
        common_randomness_sha256=np.array(item.common_hash),
        artifact_valid=np.array(1 if valid else 0, dtype=np.int8),
    )
    return staged


# Feature: parallel-scenario-execution, Property 22: Classificação de retomada completa e independente da concorrência
@pytest.mark.parametrize("seed", range(100))
def test_resumption_classification_is_exact_and_canonical(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    seed: int,
) -> None:
    rng = np.random.default_rng(seed)
    config = _config(tmp_path, int(rng.integers(1, 2**31 - 1)))
    protocol_sha256 = str(protocol_document(config)["protocol_sha256"])
    artifact_validator = _artifact_validator(protocol_sha256)
    common_inputs = {
        realization_id: _common_input(config, _COMMON_HASHES[realization_id])
        for realization_id in range(config.n_realizations)
    }

    manager = ManifestManager.create(
        config.experiment_dir,
        config,
        protocol_sha256,
        final_validator=artifact_validator,
    )
    manifest_path = manager.manifest_path
    manifest = read_json(manifest_path)
    grid = validate_scenario_grid(config)
    forced = (
        ("completed", "valid"),
        ("running", "valid"),
        ("completed", "invalid"),
        ("running", "invalid"),
        ("pending", "valid"),
        ("failed", "invalid"),
        ("pending", "missing"),
        ("failed", "staged"),
    )
    choices = ("completed", "running", "pending", "failed")
    artifact_choices = ("valid", "missing", "invalid", "staged")
    expected_executable: list[ScenarioIdentity] = []
    expected_skipped: set[ScenarioIdentity] = set()
    expected_failed: set[ScenarioIdentity] = set()
    existing_bytes: dict[ScenarioIdentity, bytes] = {}
    staged_paths: list[Path] = []

    for index, identity in enumerate(grid):
        if index < len(forced):
            status, artifact_kind = forced[index]
        else:
            status = choices[int(rng.integers(0, len(choices)))]
            artifact_kind = artifact_choices[int(rng.integers(0, len(artifact_choices)))]

        common_hash = _COMMON_HASHES[identity.realization_id]
        item = ScenarioWorkItem(
            identity=identity,
            key=next(key for key in config.configurations if key.tag == identity.configuration_tag),
            output_path=scenario_output_path(config.experiment_dir, identity),
            common_hash=common_hash,
        )
        realization = manifest["realizations"][f"{identity.realization_id:03d}"]
        realization["common_randomness_sha256"] = common_hash
        entry = realization["configurations"][identity.configuration_tag]
        entry.clear()
        entry["status"] = status
        if status == "failed":
            entry["stage"] = "fixture"
            entry["error"] = "falha de fixture"
        elif status == "completed":
            entry.update(
                {
                    "file": scenario_output_path(config.experiment_dir, identity)
                    .relative_to(config.experiment_dir)
                    .as_posix(),
                    "protocol_sha256": protocol_sha256,
                    "common_randomness_sha256": common_hash,
                }
            )

        if artifact_kind == "valid":
            _write_final(item, protocol_sha256, valid=True)
        elif artifact_kind == "invalid":
            _write_final(item, protocol_sha256, valid=False)
        elif artifact_kind == "staged":
            staged_paths.append(_write_staged(item, protocol_sha256, valid=True))

        if item.output_path.exists():
            existing_bytes[identity] = item.output_path.read_bytes()

        has_final = artifact_kind in {"valid", "invalid"}
        valid_final = artifact_kind == "valid"
        if has_final and status == "completed" and valid_final:
            entry.update(
                {
                    "file": item.output_path.relative_to(config.experiment_dir).as_posix(),
                    "protocol_sha256": protocol_sha256,
                    "common_randomness_sha256": common_hash,
                }
            )
            expected_skipped.add(identity)
        elif has_final and status == "running" and valid_final:
            expected_skipped.add(identity)
        elif has_final:
            expected_failed.add(identity)
        else:
            expected_executable.append(identity)
            if status == "completed":
                # The implementation must reset this stale state before dispatch.
                entry.clear()
                entry["status"] = "pending"

    atomic_write_json(manifest_path, manifest)
    monkeypatch.setattr(runner_module, "_final_validator", lambda config, protocol: artifact_validator)

    executable, skipped, failures = runner_module._classify_resumption(
        config=config,
        execution=ExecutionConfig(max_workers=int(rng.integers(1, 8))),
        experiment_dir=config.experiment_dir,
        protocol_sha256=protocol_sha256,
        manifest_manager=manager,
        manifest_path=manifest_path,
        common_inputs=common_inputs,
    )

    executable_ids = [item.identity for item in executable]
    assert executable_ids == [identity for identity in grid if identity in expected_executable]
    assert skipped == len(expected_skipped)
    assert {failure for failure in failures} == expected_failed
    assert len(executable_ids) == len(set(executable_ids))
    assert all(identity not in expected_skipped for identity in executable_ids)

    for identity, before in existing_bytes.items():
        output_path = scenario_output_path(config.experiment_dir, identity)
        assert output_path.read_bytes() == before
    assert staged_paths
    assert all(path.exists() for path in staged_paths)

    updated = read_json(manifest_path)
    for identity in expected_failed:
        entry = updated["realizations"][f"{identity.realization_id:03d}"]["configurations"][identity.configuration_tag]
        assert entry["status"] == "failed"
        assert entry.get("error")
        assert entry.get("stage")

    scheduler = BoundedScenarioScheduler(
        executable,
        execution=ExecutionConfig(max_workers=int(rng.integers(1, max(2, len(executable) + 1)))),
    )
    dispatched: list[ScenarioIdentity] = []
    while not scheduler.exhausted:
        batch = scheduler.next_batch()
        assert batch is not None
        assert scheduler.in_flight_count <= scheduler.max_workers
        assert len(batch.identities) == len(set(batch.identities))
        dispatched.extend(batch.identities)
        for identity in batch.identities:
            scheduler.record_terminal(identity)

    assert dispatched == executable_ids
    assert len(dispatched) == len(set(dispatched))
    assert scheduler.idle
