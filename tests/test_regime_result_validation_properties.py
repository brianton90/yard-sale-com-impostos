from pathlib import Path

import numpy as np
import pytest

from config import REGIMES
from experiments.configuration import ConfigurationKey, ExperimentConfig
from experiments.pilot_configuration import PilotConfig
from experiments.pilot_validation import (
    validate_pilot_scenario_output,
    validate_result_file as validate_pilot_result_file,
)
from experiments.randomization import generate_all_randomness
from experiments.storage import atomic_write_npz
from experiments.validation import (
    scenario_output_view_from_result,
    validate_result_file,
    validate_scenario_output,
)
from simulation.engine import run_simulation


def _result_for(
    key: ConfigurationKey, seed: int, results_root: Path
) -> dict[str, np.ndarray]:
    """Resultado válido de ``key`` (gerado sem restrição de regime)."""
    base = ExperimentConfig(
        experiment_id=f"regime-foreign-{seed}",
        results_root=str(results_root),
        n_realizations=2,
        n_agents=10,
        n_steps=4,
        transient_start=1,
        analysis_end=4,
        mobility_delta=1,
        snapshot_interval=2,
        base_seed=seed,
    )
    randomness, _ = generate_all_randomness(
        base.base_seed, 1, base.n_agents, base.n_steps
    )[0]
    result = run_simulation(
        base.simulation_config(key), randomness, base.required_snapshot_steps
    )
    return scenario_output_view_from_result(
        result,
        realization_id=0,
        key=key,
        protocol_sha256="protocol-hash",
        common_hash="common-hash",
    ).as_dict()


def _experiment_config(regime: str, seed: int, root: Path) -> ExperimentConfig:
    return ExperimentConfig(
        experiment_id=f"regime-foreign-{seed}",
        results_root=str(root),
        n_realizations=2,
        n_agents=10,
        n_steps=4,
        transient_start=1,
        analysis_end=4,
        mobility_delta=1,
        snapshot_interval=2,
        base_seed=seed,
        regime=regime,
    )


_FOREIGN_CASES = [
    (own, other, seed)
    for seed, (own, other) in enumerate(
        (own, other) for own in REGIMES for other in REGIMES if own != other
    )
]


def _assert_identifies(message: str, tag: str, expected_regime: str) -> None:
    assert "fora do regime" in message
    assert repr(tag) in message
    assert repr(expected_regime) in message


@pytest.mark.parametrize("own,other,seed", _FOREIGN_CASES)
def test_property_foreign_result_is_rejected_by_experiment_validation(
    tmp_path: Path, own: str, other: str, seed: int
) -> None:
    # Feature: separate-regime-execution-flows, Property 11: Scenario_Result de
    # configuração estranha ao regime é rejeitado
    # **Validates: Requirements 11.3**
    own_key = next(
        k for k in _experiment_config(own, seed, tmp_path).configurations
    )
    data = _result_for(own_key, seed, tmp_path)
    config = _experiment_config(other, seed, tmp_path)
    assert own_key.tag not in {k.tag for k in config.configurations}

    # Em memória: relatório inválido com a mensagem de regime.
    report = validate_scenario_output(data, config)
    assert not report.valid
    foreign = [d for d in report.diagnostics if "fora do regime" in d]
    assert len(foreign) == 1
    _assert_identifies(foreign[0], own_key.tag, other)

    # Em arquivo: ValueError e nenhum dado devolvido (excluído dos agregados).
    path = tmp_path / f"foreign-{seed}.npz"
    atomic_write_npz(path, **data)
    expected_key = config.configurations[0]
    with pytest.raises(ValueError, match="fora do regime") as error:
        validate_result_file(
            path, config, 0, expected_key, "protocol-hash", "common-hash"
        )
    _assert_identifies(str(error.value), own_key.tag, other)


@pytest.mark.parametrize("own,other,seed", _FOREIGN_CASES)
def test_property_foreign_result_is_rejected_by_pilot_validation(
    tmp_path: Path, own: str, other: str, seed: int
) -> None:
    # Feature: separate-regime-execution-flows, Property 11: Scenario_Result de
    # configuração estranha ao regime é rejeitado
    # **Validates: Requirements 11.3**
    own_key = next(
        k for k in _experiment_config(own, seed, tmp_path).configurations
    )
    data = _result_for(own_key, seed, tmp_path)
    data["stability_margins_sha256"] = np.array("margins-hash")
    config = PilotConfig(
        pilot_id=f"regime-foreign-{seed}",
        results_root=str(tmp_path),
        n_realizations=2,
        n_agents=10,
        t_horizon=4,
        snapshot_interval=2,
        base_seed=seed,
        regime=other,
    )
    assert own_key.tag not in {k.tag for k in config.configurations}
    expected_key = config.configurations[0]

    report = validate_pilot_scenario_output(
        data, config, 0, expected_key, "protocol-hash", "margins-hash", "common-hash"
    )
    assert not report.valid
    _assert_identifies(report.diagnostics[0], own_key.tag, other)

    path = tmp_path / f"foreign-pilot-{seed}.npz"
    atomic_write_npz(path, **data)
    with pytest.raises(ValueError, match="fora do regime") as error:
        validate_pilot_result_file(
            path, config, 0, expected_key, "protocol-hash", "margins-hash", "common-hash"
        )
    _assert_identifies(str(error.value), own_key.tag, other)


@pytest.mark.parametrize("regime", REGIMES)
def test_in_regime_result_has_no_regime_violation(
    tmp_path: Path, regime: str
) -> None:
    # Contraprova: resultado do próprio regime não gera a violação.
    config = _experiment_config(regime, 1, tmp_path)
    key = config.configurations[0]
    data = _result_for(key, 1, tmp_path)
    report = validate_scenario_output(data, config)
    assert not any("fora do regime" in d for d in report.diagnostics)
