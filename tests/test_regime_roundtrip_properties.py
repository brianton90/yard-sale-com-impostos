from dataclasses import replace
from pathlib import Path
from typing import Any
import numpy as np
import pytest
from config import REGIMES
from experiments.configuration import ExperimentConfig, protocol_document
from experiments.pilot_configuration import (
    PilotConfig,
    load_stability_margins,
    pilot_config_from_protocol_document,
)
from experiments.pilot_configuration import protocol_document as pilot_protocol_document

MARGINS_PATH = Path(__file__).resolve().parents[1] / "config" / "stability_margins.example.json"
REGIME_VALUES: tuple[str | None, ...] = (None, *REGIMES)
SEEDS = range(20)


def _regime_for(seed: int) -> str | None:
    return REGIME_VALUES[seed % len(REGIME_VALUES)]


def _random_experiment_config(seed: int) -> ExperimentConfig:
    rng = np.random.default_rng(seed)
    n_steps = int(rng.integers(6, 400))
    transient_start = int(rng.integers(1, n_steps - 1))
    analysis_end = int(rng.integers(transient_start + 1, n_steps + 1))
    mobility_delta = int(rng.integers(1, analysis_end - transient_start + 1))
    return ExperimentConfig(
        experiment_id=f"rt-{seed}",
        results_root=f"root-{int(rng.integers(0, 100))}",
        n_realizations=int(rng.integers(2, 30)),
        n_agents=5 * int(rng.integers(1, 2000)),
        n_steps=n_steps,
        initial_wealth=float(rng.uniform(0.25, 4.0)),
        snapshot_interval=int(rng.integers(1, n_steps + 1)),
        base_seed=int(rng.integers(0, 2**32)),
        transient_start=transient_start,
        analysis_end=analysis_end,
        mobility_delta=mobility_delta,
        conservation_tolerance=float(10.0 ** -rng.integers(6, 15)),
        regime=_regime_for(seed),
    )


def _random_pilot_config(seed: int) -> PilotConfig:
    rng = np.random.default_rng(seed)
    return PilotConfig(
        pilot_id=f"rt-{seed}",
        results_root=f"pilot-root-{int(rng.integers(0, 100))}",
        n_realizations=int(rng.integers(2, 30)),
        n_agents=int(rng.integers(2, 20000)),
        t_horizon=int(rng.integers(1, 5000)),
        initial_wealth=float(rng.uniform(0.25, 4.0)),
        snapshot_interval=int(rng.integers(1, 100)),
        base_seed=int(rng.integers(0, 2**32)),
        cash_tolerance=float(10.0 ** -rng.integers(6, 15)),
        regime=_regime_for(seed),
    )


def _pick(rng: np.random.Generator, names: list[str]) -> str:
    return names[int(rng.integers(0, len(names)))]


@pytest.mark.parametrize("seed", SEEDS)
def test_experiment_roundtrip(seed: int) -> None:
    # Feature: separate-regime-execution-flows, Property 10: Round-trip de serialização do protocolo com regime
    # **Validates: Requirements 11.5, 11.6**
    config = _random_experiment_config(seed)
    document = protocol_document(config)
    assert ("regime" in document) == (config.regime is not None)

    restored = ExperimentConfig.from_dict(document)
    assert restored == config
    assert restored.regime == config.regime
    assert protocol_document(restored) == document
    assert protocol_document(restored)["protocol_sha256"] == document["protocol_sha256"]

    # to_dict/from_dict sem o envelope também fecha o ciclo.
    assert ExperimentConfig.from_dict(config.to_dict()) == config


@pytest.mark.parametrize("seed", SEEDS)
def test_pilot_roundtrip(seed: int) -> None:
    # Feature: separate-regime-execution-flows, Property 10: Round-trip de serialização do protocolo com regime
    # **Validates: Requirements 11.5, 11.6**
    margins = load_stability_margins(MARGINS_PATH)
    config = _random_pilot_config(seed)
    document = pilot_protocol_document(config, margins)
    assert ("regime" in document) == (config.regime is not None)

    restored = pilot_config_from_protocol_document(document, margins)
    assert restored == config
    assert pilot_protocol_document(restored, margins) == document
    assert pilot_protocol_document(restored, margins)["protocol_sha256"] == document["protocol_sha256"]


@pytest.mark.parametrize("seed", SEEDS)
def test_experiment_rejects_missing_unknown_and_invalid_regime(seed: int) -> None:
    # Feature: separate-regime-execution-flows, Property 10: Round-trip de serialização do protocolo com regime
    # **Validates: Requirements 11.5, 11.6**
    rng = np.random.default_rng(1000 + seed)
    config = _random_experiment_config(seed)
    document = protocol_document(config)

    required = [name for name in document if name != "regime"]
    missing = _pick(rng, required)
    broken = {k: v for k, v in document.items() if k != missing}
    with pytest.raises(ValueError, match=missing):
        ExperimentConfig.from_dict(broken)

    extra = f"campo_extra_{seed}"
    with pytest.raises(ValueError, match=extra):
        ExperimentConfig.from_dict({**document, extra: 1})

    invalid = _pick(rng, ["", "Wealth", "NONE", "tax", "transaction ", "0"])
    with pytest.raises(ValueError, match="regime"):
        ExperimentConfig.from_dict({**document, "regime": invalid})
    with pytest.raises(ValueError, match="regime"):
        replace(config, regime=invalid)


@pytest.mark.parametrize("seed", SEEDS)
def test_pilot_rejects_missing_unknown_and_invalid_regime(seed: int) -> None:
    # Feature: separate-regime-execution-flows, Property 10: Round-trip de serialização do protocolo com regime
    # **Validates: Requirements 11.5, 11.6**
    rng = np.random.default_rng(2000 + seed)
    margins = load_stability_margins(MARGINS_PATH)
    config = _random_pilot_config(seed)
    document: dict[str, Any] = pilot_protocol_document(config, margins)

    required = [name for name in document if name != "regime"]
    missing = _pick(rng, required)
    broken = {k: v for k, v in document.items() if k != missing}
    with pytest.raises(ValueError, match=missing):
        pilot_config_from_protocol_document(broken, margins)

    extra = f"campo_extra_{seed}"
    with pytest.raises(ValueError, match=extra):
        pilot_config_from_protocol_document({**document, extra: 1}, margins)

    invalid = _pick(rng, ["", "Wealth", "NONE", "tax", "transaction ", "0"])
    with pytest.raises(ValueError, match="regime"):
        pilot_config_from_protocol_document({**document, "regime": invalid}, margins)
    # `regime: null` explícito não é um valor serializado válido no piloto.
    with pytest.raises(ValueError, match="regime"):
        pilot_config_from_protocol_document({**document, "regime": None}, margins)


def test_rejection_does_not_create_artifacts(tmp_path: Path) -> None:
    # Feature: separate-regime-execution-flows, Property 10: Round-trip de serialização do protocolo com regime
    # **Validates: Requirements 11.5, 11.6**
    margins = load_stability_margins(MARGINS_PATH)
    config = _random_experiment_config(3)
    config = replace(config, results_root=str(tmp_path))
    document = protocol_document(config)
    with pytest.raises(ValueError):
        ExperimentConfig.from_dict({**document, "regime": "bogus"})
    pilot_doc = pilot_protocol_document(replace(_random_pilot_config(3), results_root=str(tmp_path)), margins)
    with pytest.raises(ValueError):
        pilot_config_from_protocol_document({**pilot_doc, "regime": "bogus"}, margins)
    assert list(tmp_path.iterdir()) == []
