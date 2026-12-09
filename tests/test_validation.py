from pathlib import Path
import numpy as np
import pytest

from experiments.configuration import ConfigurationKey, ExperimentConfig
from experiments.randomization import generate_all_randomness
from experiments.validation import (
    RESULT_FIELDS,
    scenario_output_view_from_result,
    validate_result_view,
    validate_scenario_output,
)
from simulation.engine import run_simulation


@pytest.fixture
def valid_result_view(tmp_path: Path) -> tuple[ExperimentConfig, ConfigurationKey, dict[str, np.ndarray]]:
    config = ExperimentConfig(
        experiment_id="validator",
        results_root=str(tmp_path),
        n_realizations=2,
        n_agents=10,
        n_steps=4,
        transient_start=1,
        analysis_end=4,
        mobility_delta=1,
        snapshot_interval=2,
        conservation_tolerance=1e-6,
        nonnegative_tolerance=1e-6,
        cash_tolerance=1e-6,
    )
    key = ConfigurationKey("wealth", 0.05)
    randomness, _ = generate_all_randomness(
        config.base_seed,
        1,
        config.n_agents,
        config.n_steps,
    )[0]
    result = run_simulation(
        config.simulation_config(key),
        randomness,
        config.required_snapshot_steps,
    )
    view = scenario_output_view_from_result(
        result,
        realization_id=0,
        key=key,
        protocol_sha256="protocol-hash",
        common_hash="common-hash",
    )
    return config, key, view.as_dict()


def _copy_data(data: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    return {name: value.copy() for name, value in data.items()}


def _report(
    data: dict[str, np.ndarray],
    config: ExperimentConfig,
    key: ConfigurationKey,
) -> tuple[str, ...]:
    return validate_result_view(
        data,
        config,
        realization_id=0,
        key=key,
        protocol_sha256="protocol-hash",
        common_hash="common-hash",
    ).diagnostics


def test_validator_rejects_missing_and_extra_fields(
    valid_result_view: tuple[ExperimentConfig, ConfigurationKey, dict[str, np.ndarray]],
) -> None:
    config, key, data = valid_result_view
    mutated = _copy_data(data)
    del mutated["final_gini"]
    mutated["unexpected_field"] = np.array(1.0)

    diagnostics = _report(mutated, config, key)

    assert any("campos ausentes" in item and "final_gini" in item for item in diagnostics)
    assert any("campos inesperados" in item and "unexpected_field" in item for item in diagnostics)


@pytest.mark.parametrize(
    ("field", "replacement", "diagnostic"),
    [
        ("series_steps", np.arange(4, dtype=np.float64), "series_steps com dtype incompatível"),
        ("gini", np.zeros(4, dtype=np.float32), "gini com dtype incompatível"),
        ("history_wealth", np.zeros((4, 10), dtype=np.float32), "history_wealth com dtype incompatível"),
        ("final_wealth", np.zeros(10, dtype=np.float32), "final_wealth com dtype incompatível"),
        ("realization_id", np.array(0, dtype=np.int32), "realization_id com dtype incompatível"),
        ("configuration_tag", np.array(1, dtype=np.int64), "configuration_tag com dtype incompatível"),
    ],
)
def test_validator_reports_dtype_errors(
    valid_result_view: tuple[ExperimentConfig, ConfigurationKey, dict[str, np.ndarray]],
    field: str,
    replacement: np.ndarray,
    diagnostic: str,
) -> None:
    config, key, data = valid_result_view
    mutated = _copy_data(data)
    mutated[field] = replacement

    diagnostics = _report(mutated, config, key)

    assert any(diagnostic in item for item in diagnostics)


@pytest.mark.parametrize(
    ("field", "replacement", "diagnostic"),
    [
        ("series_steps", np.arange(3, dtype=np.int64), "series_steps com shape incompatível"),
        ("gini", np.zeros((4, 1), dtype=np.float64), "gini com shape incompatível"),
        ("history_wealth", np.zeros((3, 10), dtype=np.float64), "history_wealth com shape incompatível"),
        ("final_wealth", np.zeros(9, dtype=np.float64), "final_wealth com shape incompatível"),
        ("final_cash", np.zeros(1, dtype=np.float64), "final_cash com shape incompatível"),
    ],
)
def test_validator_reports_shape_errors(
    valid_result_view: tuple[ExperimentConfig, ConfigurationKey, dict[str, np.ndarray]],
    field: str,
    replacement: np.ndarray,
    diagnostic: str,
) -> None:
    config, key, data = valid_result_view
    mutated = _copy_data(data)
    mutated[field] = replacement

    diagnostics = _report(mutated, config, key)

    assert any(diagnostic in item for item in diagnostics)


@pytest.mark.parametrize(
    "field",
    [
        "gini",
        "max_share",
        "volume",
        "revenue",
        "history_wealth",
        "final_wealth",
        "final_cash",
        "final_total_wealth",
        "final_mean_wealth",
        "final_median_wealth",
        "final_min_wealth",
        "final_max_wealth",
        "final_gini",
        "final_max_share",
        "max_conservation_error",
        "min_wealth_observed",
        "max_cash",
        "duration_seconds",
        "tax_rate",
    ],
)
def test_validator_reports_nonfinite_numeric_values(
    valid_result_view: tuple[ExperimentConfig, ConfigurationKey, dict[str, np.ndarray]],
    field: str,
) -> None:
    config, key, data = valid_result_view
    mutated = _copy_data(data)
    value = mutated[field]
    if value.shape == ():
        mutated[field] = np.array(np.nan, dtype=np.float64)
    else:
        replacement = value.copy()
        replacement.flat[0] = np.nan
        mutated[field] = replacement

    diagnostics = _report(mutated, config, key)

    assert f"resultado não finito: {field}" in diagnostics


def test_validator_accepts_exact_tolerance_boundaries(
    valid_result_view: tuple[ExperimentConfig, ConfigurationKey, dict[str, np.ndarray]],
) -> None:
    config, key, data = valid_result_view
    mutated = _copy_data(data)
    mutated["max_conservation_error"] = np.array(config.conservation_tolerance)
    mutated["final_cash"] = np.array(config.cash_tolerance)
    history = mutated["history_wealth"]
    original = history[1, 0]
    history[1, 0] = -config.nonnegative_tolerance
    history[1, 1] += original + config.nonnegative_tolerance
    mutated["min_wealth_observed"] = np.array(-config.nonnegative_tolerance)

    report = validate_result_view(
        mutated,
        config,
        realization_id=0,
        key=key,
        protocol_sha256="protocol-hash",
        common_hash="common-hash",
    )

    assert report.valid, report.diagnostics


def test_validator_rejects_values_beyond_conservation_and_cash_tolerances(
    valid_result_view: tuple[ExperimentConfig, ConfigurationKey, dict[str, np.ndarray]],
) -> None:
    config, key, data = valid_result_view
    mutated = _copy_data(data)
    mutated["max_conservation_error"] = np.array(config.conservation_tolerance * 2)
    mutated["final_cash"] = np.array(config.cash_tolerance * 2)
    history = mutated["history_wealth"]
    history[1, 0] += config.n_agents * config.conservation_tolerance * 2

    diagnostics = _report(mutated, config, key)

    assert "conservação inválida" in diagnostics
    assert "caixa final inválido" in diagnostics
    assert "conservação inválida no histórico" in diagnostics


def test_validator_rejects_negative_wealth_and_cash_beyond_tolerance(
    valid_result_view: tuple[ExperimentConfig, ConfigurationKey, dict[str, np.ndarray]],
) -> None:
    config, key, data = valid_result_view
    mutated = _copy_data(data)
    history = mutated["history_wealth"]
    original = history[1, 0]
    history[1, 0] = -config.nonnegative_tolerance * 2
    history[1, 1] += original + config.nonnegative_tolerance * 2
    mutated["final_wealth"][0] = -config.nonnegative_tolerance * 2
    mutated["final_wealth"][1] += config.nonnegative_tolerance * 2
    mutated["history_wealth"][-1] = mutated["final_wealth"]
    mutated["min_wealth_observed"] = np.array(-config.nonnegative_tolerance * 2)
    mutated["final_cash"] = np.array(-config.cash_tolerance * 2)

    diagnostics = _report(mutated, config, key)

    assert "riqueza negativa no histórico" in diagnostics
    assert "riqueza final negativa" in diagnostics
    assert "riqueza negativa observada" in diagnostics
    assert "caixa final inválido" in diagnostics


def test_validator_reports_final_history_and_metric_inconsistency(
    valid_result_view: tuple[ExperimentConfig, ConfigurationKey, dict[str, np.ndarray]],
) -> None:
    config, key, data = valid_result_view
    mutated = _copy_data(data)
    mutated["final_wealth"][0] += 0.25
    mutated["final_gini"] += 0.25
    mutated["gini"][-1] += 0.5

    diagnostics = _report(mutated, config, key)

    assert "riqueza final diverge do snapshot final" in diagnostics
    assert "métrica final incompatível: final_total_wealth" in diagnostics
    assert "métrica final incompatível: final_gini" in diagnostics
    assert "série de Gini incompatível com a métrica final" in diagnostics


@pytest.mark.parametrize(
    ("mutation", "diagnostic"),
    [
        ("realization", "realization_id incompatível"),
        ("configuration", "configuration_tag incompatível"),
        ("regime", "regime incompatível"),
        ("tax_rate", "tax_rate incompatível"),
        ("protocol", "protocol_sha256 incompatível"),
        ("common", "common_randomness_sha256 incompatível"),
    ],
)
def test_validator_reports_metadata_and_hash_mismatches(
    valid_result_view: tuple[ExperimentConfig, ConfigurationKey, dict[str, np.ndarray]],
    mutation: str,
    diagnostic: str,
) -> None:
    config, key, data = valid_result_view
    mutated = _copy_data(data)
    if mutation == "realization":
        mutated["realization_id"] = np.array(1, dtype=np.int64)
    elif mutation == "configuration":
        mutated["configuration_tag"] = np.array("none")
    elif mutation == "regime":
        mutated["regime"] = np.array("transaction")
    elif mutation == "tax_rate":
        mutated["tax_rate"] = np.array(0.1, dtype=np.float64)
    elif mutation == "protocol":
        mutated["protocol_sha256"] = np.array("other-protocol")
    else:
        mutated["common_randomness_sha256"] = np.array("other-common")

    diagnostics = _report(mutated, config, key)

    assert diagnostic in diagnostics


def test_validator_aggregates_independent_diagnostics_without_duplicates(
    valid_result_view: tuple[ExperimentConfig, ConfigurationKey, dict[str, np.ndarray]],
) -> None:
    config, key, data = valid_result_view
    mutated = _copy_data(data)
    mutated["final_cash"] = np.array(config.cash_tolerance * 2)
    mutated["max_conservation_error"] = np.array(config.conservation_tolerance * 2)
    mutated["duration_seconds"] = np.array(-1.0)
    mutated["gini"][0] = -1.0
    mutated["final_wealth"][0] += 0.5

    report = validate_result_view(
        mutated,
        config,
        realization_id=0,
        key=key,
        protocol_sha256="protocol-hash",
        common_hash="common-hash",
    )

    assert not report.valid
    assert report.ok is False
    assert report.is_valid is False
    assert report.errors == report.diagnostics
    assert "caixa final inválido" in report.diagnostics
    assert "conservação inválida" in report.diagnostics
    assert "duração inválida" in report.diagnostics
    assert "série contém indicador negativo: gini" in report.diagnostics
    assert "riqueza final diverge do snapshot final" in report.diagnostics
    assert len(report.diagnostics) == len(set(report.diagnostics))
    with pytest.raises(ValueError, match="caixa final inválido"):
        report.raise_if_invalid()


def test_validator_schema_constant_matches_fixture(
    valid_result_view: tuple[ExperimentConfig, ConfigurationKey, dict[str, np.ndarray]],
) -> None:
    _, _, data = valid_result_view
    assert set(data) == RESULT_FIELDS


@pytest.mark.parametrize(
    "field",
    ["history_steps", "series_steps"],
)
def test_validator_reports_incompatible_step_values(
    valid_result_view: tuple[ExperimentConfig, ConfigurationKey, dict[str, np.ndarray]],
    field: str,
) -> None:
    config, key, data = valid_result_view
    mutated = _copy_data(data)
    mutated[field][0] = 99

    diagnostics = _report(mutated, config, key)

    expected = "passos do histórico incompatíveis" if field == "history_steps" else "passos da série incompatíveis"
    assert expected in diagnostics


def test_validator_reports_negative_max_cash_and_duration(
    valid_result_view: tuple[ExperimentConfig, ConfigurationKey, dict[str, np.ndarray]],
) -> None:
    config, key, data = valid_result_view
    mutated = _copy_data(data)
    mutated["max_cash"] = np.array(-0.1)
    mutated["duration_seconds"] = np.array(-0.1)

    diagnostics = _report(mutated, config, key)

    assert "caixa máximo inválido" in diagnostics
    assert "duração inválida" in diagnostics
