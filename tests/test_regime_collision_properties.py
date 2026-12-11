"""Property 7: identificador colidindo com diretório existente é rejeitado."""
from dataclasses import replace
from pathlib import Path

import pytest

from config import REGIMES
from experiments.configuration import ExperimentConfig, protocol_document
from experiments.pilot_configuration import (
    PilotConfig,
    load_stability_margins,
)
from experiments.pilot_configuration import protocol_document as pilot_protocol_document
from experiments.pilot_runner import run_pilot
from experiments.runner import run_experiment
from experiments.storage import atomic_write_json

EXAMPLE = Path(__file__).resolve().parents[1] / "config" / "stability_margins.example.json"
MISMATCH = "protocolo incompatível"


def _snapshot(root: Path) -> dict[str, tuple[bytes, int]]:
    """Conteúdo em bytes e mtime de todos os arquivos sob ``root``."""
    return {
        str(path.relative_to(root)): (path.read_bytes(), path.stat().st_mtime_ns)
        for path in sorted(root.rglob("*"))
        if path.is_file()
    }


def _experiment(tmp_path: Path, seed: int, regime: str | None) -> ExperimentConfig:
    return ExperimentConfig(
        experiment_id=f"collide-{seed}",
        results_root=str(tmp_path),
        n_realizations=2,
        n_agents=10 + 5 * (seed % 4),
        n_steps=8,
        transient_start=3,
        analysis_end=8,
        mobility_delta=2,
        snapshot_interval=4,
        base_seed=seed,
        regime=regime,
    )


def _pilot(tmp_path: Path, seed: int, regime: str | None) -> PilotConfig:
    return PilotConfig(
        pilot_id=f"collide-{seed}",
        results_root=str(tmp_path),
        n_realizations=2,
        n_agents=10 + 5 * (seed % 4),
        t_horizon=8,
        snapshot_interval=4,
        base_seed=seed,
        regime=regime,
    )


def _incompatible(config: ExperimentConfig | PilotConfig) -> ExperimentConfig | PilotConfig:
    return replace(config, base_seed=config.base_seed + 1)


@pytest.mark.parametrize("seed", range(6))
def test_experiment_regime_directory_collision_is_rejected_without_writes(
    tmp_path: Path, seed: int
) -> None:
    # Feature: separate-regime-execution-flows, Property 7: Identificador colidindo com diretório existente é rejeitado
    # **Validates: Requirements 2.8**
    regime = REGIMES[seed % len(REGIMES)]
    existing = _experiment(tmp_path, seed, regime)
    run_experiment(existing)
    before = _snapshot(tmp_path)

    with pytest.raises(ValueError, match=MISMATCH):
        run_experiment(_incompatible(existing))

    assert _snapshot(tmp_path) == before


@pytest.mark.parametrize("seed", range(3))
def test_experiment_legacy_directory_collision_is_rejected_without_writes(
    tmp_path: Path, seed: int
) -> None:
    # Feature: separate-regime-execution-flows, Property 7: Identificador colidindo com diretório existente é rejeitado
    # **Validates: Requirements 2.8**
    existing = _experiment(tmp_path, seed, None)
    run_experiment(existing)
    before = _snapshot(tmp_path)

    with pytest.raises(ValueError, match=MISMATCH):
        run_experiment(_incompatible(existing))

    assert _snapshot(tmp_path) == before


@pytest.mark.parametrize("seed", range(3))
def test_experiment_regime_run_does_not_touch_existing_legacy_directory(
    tmp_path: Path, seed: int
) -> None:
    # Feature: separate-regime-execution-flows, Property 7: Identificador colidindo com diretório existente é rejeitado
    # **Validates: Requirements 2.8**
    legacy = _experiment(tmp_path, seed, None)
    run_experiment(legacy)
    legacy_root = tmp_path / legacy.experiment_id
    before = _snapshot(legacy_root)

    # Incompatível com o legado, mas resolve para ``{id}/regimes/{regime}``, outro caminho.
    regime_config = _incompatible(replace(legacy, regime=REGIMES[seed % len(REGIMES)]))
    run_experiment(regime_config)

    after = _snapshot(legacy_root)
    assert {k: v for k, v in after.items() if not k.startswith("regimes/")} == before
    assert any(k.startswith("regimes/") for k in after)


@pytest.mark.parametrize("seed", range(len(REGIMES)))
def test_experiment_cross_kind_protocol_at_same_path_is_rejected(
    tmp_path: Path, seed: int
) -> None:
    # Feature: separate-regime-execution-flows, Property 7: Identificador colidindo com diretório existente é rejeitado
    # **Validates: Requirements 2.8**
    regime = REGIMES[seed]
    regime_config = _experiment(tmp_path, seed, regime)
    legacy_config = _experiment(tmp_path, seed, None)

    # Protocolo legado (sem regime) plantado no diretório do fluxo por regime.
    regime_config.experiment_dir.mkdir(parents=True)
    atomic_write_json(regime_config.experiment_dir / "protocol.json", protocol_document(legacy_config))
    before = _snapshot(tmp_path)
    with pytest.raises(ValueError, match=MISMATCH):
        run_experiment(regime_config)
    assert _snapshot(tmp_path) == before

    # Protocolo por regime plantado no diretório legado.
    other = tmp_path / "other"
    other.mkdir()
    legacy_other = replace(legacy_config, results_root=str(other))
    legacy_other.experiment_dir.mkdir(parents=True)
    atomic_write_json(
        legacy_other.experiment_dir / "protocol.json",
        protocol_document(replace(legacy_other, regime=regime)),
    )
    before = _snapshot(other)
    with pytest.raises(ValueError, match=MISMATCH):
        run_experiment(legacy_other)
    assert _snapshot(other) == before


@pytest.mark.parametrize("seed", range(3))
def test_pilot_regime_directory_collision_is_rejected_without_writes(
    tmp_path: Path, seed: int
) -> None:
    # Feature: separate-regime-execution-flows, Property 7: Identificador colidindo com diretório existente é rejeitado
    # **Validates: Requirements 2.8**
    margins = load_stability_margins(EXAMPLE)
    existing = _pilot(tmp_path, seed, REGIMES[seed % len(REGIMES)])
    run_pilot(existing, margins)
    before = _snapshot(tmp_path)

    with pytest.raises(ValueError, match=MISMATCH):
        run_pilot(_incompatible(existing), margins)

    assert _snapshot(tmp_path) == before


@pytest.mark.parametrize("seed", range(2))
def test_pilot_legacy_directory_collision_is_rejected_without_writes(
    tmp_path: Path, seed: int
) -> None:
    # Feature: separate-regime-execution-flows, Property 7: Identificador colidindo com diretório existente é rejeitado
    # **Validates: Requirements 2.8**
    margins = load_stability_margins(EXAMPLE)
    existing = _pilot(tmp_path, seed, None)
    run_pilot(existing, margins)
    before = _snapshot(tmp_path)

    with pytest.raises(ValueError, match=MISMATCH):
        run_pilot(_incompatible(existing), margins)

    assert _snapshot(tmp_path) == before


@pytest.mark.parametrize("seed", range(len(REGIMES)))
def test_pilot_cross_kind_protocol_at_same_path_is_rejected(tmp_path: Path, seed: int) -> None:
    # Feature: separate-regime-execution-flows, Property 7: Identificador colidindo com diretório existente é rejeitado
    # **Validates: Requirements 2.8**
    margins = load_stability_margins(EXAMPLE)
    regime = REGIMES[seed]
    regime_config = _pilot(tmp_path, seed, regime)
    legacy_config = _pilot(tmp_path, seed, None)

    regime_config.pilot_dir.mkdir(parents=True)
    atomic_write_json(
        regime_config.pilot_dir / "protocol.json",
        pilot_protocol_document(legacy_config, margins),
    )
    before = _snapshot(tmp_path)
    with pytest.raises(ValueError, match=MISMATCH):
        run_pilot(regime_config, margins)
    assert _snapshot(tmp_path) == before

    other = tmp_path / "other"
    other.mkdir()
    legacy_other = replace(legacy_config, results_root=str(other))
    legacy_other.pilot_dir.mkdir(parents=True)
    atomic_write_json(
        legacy_other.pilot_dir / "protocol.json",
        pilot_protocol_document(replace(legacy_other, regime=regime), margins),
    )
    before = _snapshot(other)
    with pytest.raises(ValueError, match=MISMATCH):
        run_pilot(legacy_other, margins)
    assert _snapshot(other) == before
