from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from config import TAX_GRID
from experiments.configuration import (
    SCHEMA_VERSION,
    ExperimentConfig,
    build_configurations,
    protocol_document,
)
from experiments.pilot_configuration import (
    PILOT_SCHEMA_VERSION,
    PilotConfig,
    load_stability_margins,
)
from experiments.pilot_configuration import protocol_document as pilot_protocol_document
from experiments.storage import json_sha256

MARGINS_PATH = Path(__file__).resolve().parents[1] / "config" / "stability_margins.example.json"


def _legacy_experiment_fields(config: ExperimentConfig) -> dict[str, Any]:
    """Construção legada: documento sem a chave ``regime``, todas as nove configurações."""
    data = asdict(config)
    del data["regime"]
    keys = build_configurations(config.tax_rates)
    data["tax_rates"] = list(config.tax_rates)
    data["configuration_tags"] = [key.tag for key in keys]
    data["stability_status_by_configuration"] = {
        key.tag: config.stability_status for key in keys
    }
    data["required_snapshot_steps"] = list(config.required_snapshot_steps)
    data["temporal_parameters_provisional"] = True
    return data


def _legacy_pilot_fields(config: PilotConfig, margins_sha256: str) -> dict[str, Any]:
    data = asdict(config)
    del data["regime"]
    data["tax_rates"] = list(config.tax_rates)
    data["configuration_tags"] = [key.tag for key in build_configurations(config.tax_rates)]
    data["n_steps"] = 2 * config.t_horizon
    data["required_snapshot_steps"] = [0, config.t_horizon, 2 * config.t_horizon]
    data["trajectory"] = "single_common_2T"
    data["stability_margins_sha256"] = margins_sha256
    return data


def _random_experiment_config(seed: int) -> ExperimentConfig:
    rng = np.random.default_rng(seed)
    n_steps = int(rng.integers(6, 400))
    transient_start = int(rng.integers(1, n_steps - 1))
    analysis_end = int(rng.integers(transient_start + 1, n_steps + 1))
    mobility_delta = int(rng.integers(1, analysis_end - transient_start + 1))
    return ExperimentConfig(
        experiment_id=f"hash-{seed}",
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
    )


def _random_pilot_config(seed: int) -> PilotConfig:
    rng = np.random.default_rng(seed)
    return PilotConfig(
        pilot_id=f"hash-{seed}",
        results_root=f"pilot-root-{int(rng.integers(0, 100))}",
        n_realizations=int(rng.integers(2, 30)),
        n_agents=int(rng.integers(2, 20000)),
        t_horizon=int(rng.integers(1, 5000)),
        initial_wealth=float(rng.uniform(0.25, 4.0)),
        snapshot_interval=int(rng.integers(1, 100)),
        base_seed=int(rng.integers(0, 2**32)),
        cash_tolerance=float(10.0 ** -rng.integers(6, 15)),
    )


@pytest.mark.parametrize("seed", range(20))
def test_experiment_protocol_hash_without_regime_matches_legacy(seed: int) -> None:
    # Feature: separate-regime-execution-flows, Property 9: Hash do protocolo sem `--regime` é estável
    config = _random_experiment_config(seed)
    assert config.regime is None

    legacy_fields = _legacy_experiment_fields(config)
    document = protocol_document(config)

    assert "regime" not in document
    assert document["protocol_sha256"] == json_sha256(legacy_fields)
    assert document == {
        "schema_version": SCHEMA_VERSION,
        "protocol_sha256": json_sha256(legacy_fields),
        **legacy_fields,
    }
    assert config.to_dict() == legacy_fields


@pytest.mark.parametrize("seed", range(20))
def test_pilot_protocol_hash_without_regime_matches_legacy(seed: int) -> None:
    # Feature: separate-regime-execution-flows, Property 9: Hash do protocolo sem `--regime` é estável
    margins = load_stability_margins(MARGINS_PATH)
    config = _random_pilot_config(seed)
    assert config.regime is None
    assert config.tax_rates == TAX_GRID

    legacy_fields = _legacy_pilot_fields(config, margins.sha256)
    document = pilot_protocol_document(config, margins)

    assert "regime" not in document
    assert document["protocol_sha256"] == json_sha256(legacy_fields)
    assert document == {
        "schema_version": PILOT_SCHEMA_VERSION,
        "protocol_sha256": json_sha256(legacy_fields),
        **legacy_fields,
    }
