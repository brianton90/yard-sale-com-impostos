"""Property 5: protocolo e manifesto restritos ao regime do fluxo.

**Validates: Requirements 3.3, 3.4, 8.3**
"""

from pathlib import Path

import pytest

from config import REGIMES
from experiments.configuration import (
    ExecutionConfig,
    ExperimentConfig,
    build_configurations,
)
from experiments.pilot_configuration import PilotConfig, load_stability_margins
from experiments.pilot_runner import run_pilot
from experiments.runner import run_experiment
from experiments.storage import read_json

EXAMPLE = Path(__file__).resolve().parents[1] / "config" / "stability_margins.example.json"
PARAMETERS = [(2, 10, 6, 7), (3, 20, 4, 91)]  # (R, N, T, seed)


def _expected_tags(regime: str) -> list[str]:
    return [key.tag for key in build_configurations() if key.regime == regime]


def _check_scope(directory: Path, regime: str, n_realizations: int, base: Path) -> None:
    expected = _expected_tags(regime)
    assert directory == base / "regimes" / regime
    protocol = read_json(directory / "protocol.json")
    manifest = read_json(directory / "manifest.json")
    assert protocol["configuration_tags"] == expected
    assert protocol["regime"] == regime
    realizations = manifest["realizations"]
    assert len(realizations) == n_realizations
    for entry in realizations.values():
        assert sorted(entry["configurations"]) == sorted(expected)
        assert len(entry["configurations"]) == len(protocol["configuration_tags"])
    # nenhum artefato de outro regime em raw/
    stems = {
        path.stem
        for path in (directory / "raw").glob("realization_*/*.npz")
        if path.name != "common_inputs.npz"
    }
    assert stems == set(expected)


@pytest.mark.parametrize("regime", REGIMES)
@pytest.mark.parametrize(("n_real", "n_agents", "horizon", "seed"), PARAMETERS)
def test_pilot_protocol_and_manifest_restricted_to_regime(
    tmp_path: Path, regime: str, n_real: int, n_agents: int, horizon: int, seed: int
) -> None:
    config = PilotConfig(
        pilot_id="scope", results_root=str(tmp_path), n_realizations=n_real,
        n_agents=n_agents, t_horizon=horizon, snapshot_interval=2,
        base_seed=seed, regime=regime,
    )
    summary = run_pilot(config, load_stability_margins(EXAMPLE))
    assert summary.failed == 0
    assert summary.total == n_real * len(_expected_tags(regime))
    _check_scope(config.pilot_dir, regime, n_real, tmp_path / "scope")
    # o diretório legado não é tocado
    assert not (tmp_path / "scope" / "protocol.json").exists()
    assert not (tmp_path / "scope" / "manifest.json").exists()


@pytest.mark.parametrize("regime", REGIMES)
@pytest.mark.parametrize(("n_real", "n_agents", "horizon", "seed"), PARAMETERS)
def test_experiment_protocol_and_manifest_restricted_to_regime(
    tmp_path: Path, regime: str, n_real: int, n_agents: int, horizon: int, seed: int
) -> None:
    config = ExperimentConfig(
        experiment_id="scope", results_root=str(tmp_path), n_realizations=n_real,
        n_agents=n_agents, n_steps=horizon, transient_start=1,
        analysis_end=horizon, mobility_delta=1, snapshot_interval=2,
        base_seed=seed, regime=regime,
    )
    summary = run_experiment(config, ExecutionConfig(max_workers=1))
    assert summary.failed == 0
    assert summary.total == n_real * len(_expected_tags(regime))
    _check_scope(config.experiment_dir, regime, n_real, tmp_path / "scope")
    assert not (tmp_path / "scope" / "protocol.json").exists()
    assert not (tmp_path / "scope" / "manifest.json").exists()
