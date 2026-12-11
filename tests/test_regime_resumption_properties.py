"""Property 12: classificação de retomada restrita ao próprio fluxo por regime."""

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pytest

from config import REGIMES
from experiments import pilot_runner as pilot_module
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
from experiments.pilot_configuration import PilotConfig
from experiments.storage import atomic_write_json, load_npz, read_json

_COMMON_HASHES = ("a" * 64, "b" * 64)
_MARGINS_SHA = "c" * 64
_PROTOCOL_SHA = "d" * 64
_STATES = ("pending", "running", "failed", "completed_valid", "completed_corrupt")


def _validate_artifact(path: Path, item: ScenarioWorkItem) -> None:
    data = load_npz(path)
    assert data["configuration_tag"].item() == item.identity.configuration_tag
    assert data["common_randomness_sha256"].item() == item.common_hash
    if data["artifact_valid"].item() != 1:
        raise ValueError("artefato final corrompido injetado")


def _write_final(item: ScenarioWorkItem, valid: bool) -> None:
    item.output_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        item.output_path,
        configuration_tag=np.array(item.identity.configuration_tag),
        common_randomness_sha256=np.array(item.common_hash),
        artifact_valid=np.array(1 if valid else 0, dtype=np.int8),
    )


@dataclass
class Flow:
    kind: str
    config: Any
    directory: Path
    manager: ManifestManager
    grid: tuple[ScenarioIdentity, ...]
    protocol_sha256: str
    classify: Callable[[], tuple[list[ScenarioWorkItem], int, list[ScenarioIdentity]]]

    def item(self, identity: ScenarioIdentity) -> ScenarioWorkItem:
        key = next(k for k in self.config.configurations if k.tag == identity.configuration_tag)
        return ScenarioWorkItem(
            identity=identity,
            key=key,
            output_path=scenario_output_path(self.directory, identity),
            common_hash=_COMMON_HASHES[identity.realization_id],
        )


def _build_flow(
    kind: str, tmp_path: Path, regime: str, seed: int, monkeypatch: pytest.MonkeyPatch
) -> Flow:
    if kind == "experiment":
        config: Any = ExperimentConfig(
            experiment_id=f"regime-resume-{seed}",
            results_root=str(tmp_path),
            n_realizations=2,
            n_agents=10,
            n_steps=4,
            base_seed=seed,
            transient_start=1,
            analysis_end=4,
            mobility_delta=1,
            snapshot_interval=2,
            regime=regime,
        )
        directory = config.experiment_dir
        protocol = str(protocol_document(config)["protocol_sha256"])
        manager = ManifestManager.create(
            directory, config, protocol, final_validator=_validate_artifact
        )
        grid = validate_scenario_grid(config)

        def classify() -> tuple[list[ScenarioWorkItem], int, list[ScenarioIdentity]]:
            monkeypatch.setattr(
                runner_module, "_final_validator", lambda c, p: _validate_artifact
            )
            return runner_module._classify_resumption(
                config=config,
                execution=ExecutionConfig(max_workers=2),
                experiment_dir=directory,
                protocol_sha256=protocol,
                manifest_manager=manager,
                manifest_path=manager.manifest_path,
                common_hashes=dict(enumerate(_COMMON_HASHES)),
            )

    else:
        config = PilotConfig(
            pilot_id=f"regime-resume-{seed}",
            results_root=str(tmp_path),
            n_realizations=2,
            n_agents=10,
            t_horizon=2,
            base_seed=seed,
            regime=regime,
        )
        directory = config.pilot_dir
        protocol = _PROTOCOL_SHA
        manager = ManifestManager.create(
            directory / "manifest.json",
            pilot_module._manifest_config(config),
            protocol,
            final_validator=_validate_artifact,
            extra_top_level={"stability_margins_sha256": _MARGINS_SHA},
            extra_completed_fields=lambda item: {"stability_margins_sha256": _MARGINS_SHA},
        )
        grid = pilot_module._pilot_scenario_grid(config)

        def classify() -> tuple[list[ScenarioWorkItem], int, list[ScenarioIdentity]]:
            monkeypatch.setattr(
                pilot_module,
                "_pilot_final_validator",
                lambda c, p, m: _validate_artifact,
            )
            return pilot_module._classify_pilot_resumption(
                config=config,
                protocol_sha256=protocol,
                margins_sha256=_MARGINS_SHA,
                manifest_manager=manager,
                common_hashes=dict(enumerate(_COMMON_HASHES)),
            )

    return Flow(kind, config, directory, manager, grid, protocol, classify)


def _set_state(flow: Flow, identity: ScenarioIdentity, state: str) -> None:
    """Grava manifesto e artefato; devolve nada. O manifesto é regravado por entrada."""
    manifest = read_json(flow.manager.manifest_path)
    realization = manifest["realizations"][f"{identity.realization_id:03d}"]
    realization["common_randomness_sha256"] = _COMMON_HASHES[identity.realization_id]
    entry = realization["configurations"][identity.configuration_tag]
    item = flow.item(identity)
    entry.clear()
    if state == "pending":
        entry["status"] = "pending"
    elif state == "failed":
        entry.update(status="failed", stage="fixture", error="falha de fixture")
    elif state == "running":
        entry["status"] = "running"
    else:
        entry.update(
            status="completed",
            file=item.output_path.relative_to(flow.directory).as_posix(),
            protocol_sha256=flow.protocol_sha256,
            common_randomness_sha256=item.common_hash,
        )
        if flow.kind == "pilot":
            entry["stability_margins_sha256"] = _MARGINS_SHA
        _write_final(item, valid=state == "completed_valid")
    atomic_write_json(flow.manager.manifest_path, manifest)


def _snapshot_tree(root: Path) -> dict[str, tuple[bytes, int]]:
    return {
        path.relative_to(root).as_posix(): (path.read_bytes(), path.stat().st_mtime_ns)
        for path in sorted(root.rglob("*"))
        if path.is_file()
    }


def _other_regime(regime: str) -> str:
    return REGIMES[(REGIMES.index(regime) + 1) % len(REGIMES)]


# Feature: separate-regime-execution-flows, Property 12: Classificação de retomada restrita ao próprio fluxo
@pytest.mark.parametrize("kind", ["experiment", "pilot"])
@pytest.mark.parametrize("regime", REGIMES)
@pytest.mark.parametrize("seed", range(8))
def test_resumption_is_restricted_to_own_regime_flow(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    kind: str,
    regime: str,
    seed: int,
) -> None:
    """**Validates: Requirements 6.1, 6.2**"""
    rng = np.random.default_rng(1000 * seed + REGIMES.index(regime))
    flow = _build_flow(kind, tmp_path, regime, seed, monkeypatch)

    # Fluxo irmão (outro regime, mesmo id) com artefatos válidos e completos.
    sibling_regime = _other_regime(regime)
    sibling = _build_flow(kind, tmp_path, sibling_regime, seed, monkeypatch)
    for identity in sibling.grid:
        _set_state(sibling, identity, "completed_valid")
    sibling_before = _snapshot_tree(sibling.directory)

    # Todo estado aparece ao menos uma vez; o restante é sorteado.
    states = [_STATES[i % len(_STATES)] for i in range(len(flow.grid))]
    rng.shuffle(states)
    assert all(identity.configuration_tag.split("_")[0] == regime for identity in flow.grid)
    for identity, state in zip(flow.grid, states):
        _set_state(flow, identity, state)

    valid_before = {
        identity: (flow.item(identity).output_path.read_bytes(),
                   flow.item(identity).output_path.stat().st_mtime_ns)
        for identity, state in zip(flow.grid, states)
        if state == "completed_valid"
    }

    executable, skipped, failures = flow.classify()

    expected_skipped = {i for i, s in zip(flow.grid, states) if s == "completed_valid"}
    expected_failed = {i for i, s in zip(flow.grid, states) if s == "completed_corrupt"}
    expected_exec = [i for i, s in zip(flow.grid, states) if s in {"pending", "running", "failed"}]
    exec_ids = [item.identity for item in executable]

    assert exec_ids == expected_exec
    assert skipped == len(expected_skipped)
    assert set(failures) == expected_failed
    # Só cenários do próprio regime são reclassificados.
    for identity in exec_ids + list(failures):
        assert identity.configuration_tag.startswith(f"{regime}")
        assert identity in flow.grid
    assert all(item.key.regime == regime for item in executable)
    # Artefatos válidos intactos (bytes e mtime).
    for identity, (data, mtime) in valid_before.items():
        path = flow.item(identity).output_path
        assert path.read_bytes() == data
        assert path.stat().st_mtime_ns == mtime
    # Fluxo irmão intocado.
    assert _snapshot_tree(sibling.directory) == sibling_before


# Feature: separate-regime-execution-flows, Property 12: Classificação de retomada restrita ao próprio fluxo
@pytest.mark.parametrize("kind", ["experiment", "pilot"])
@pytest.mark.parametrize("regime", REGIMES)
def test_all_completed_valid_executes_nothing_and_changes_nothing(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    kind: str,
    regime: str,
) -> None:
    """**Validates: Requirements 6.1, 6.2**"""
    flow = _build_flow(kind, tmp_path, regime, 7, monkeypatch)
    for identity in flow.grid:
        _set_state(flow, identity, "completed_valid")
    before = _snapshot_tree(flow.directory)

    executable, skipped, failures = flow.classify()

    assert executable == []
    assert failures == []
    assert skipped == len(flow.grid)
    assert _snapshot_tree(flow.directory) == before
