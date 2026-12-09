import numpy as np
import pytest

from experiments.configuration import ConfigurationKey, ExperimentConfig
from experiments.randomization import generate_all_randomness
from experiments.validation import scenario_output_view_from_result, validate_result_view
from simulation.engine import run_simulation


_REGIMES = (
    ConfigurationKey("none", 0.0),
    ConfigurationKey("wealth", 0.05),
    ConfigurationKey("transaction", 0.05),
)


def _config(seed: int, initial_wealth: float) -> ExperimentConfig:
    return ExperimentConfig(
        experiment_id=f"property-{seed}",
        results_root="Results/experiments",
        n_realizations=2,
        n_agents=10,
        n_steps=4,
        initial_wealth=initial_wealth,
        transient_start=1,
        analysis_end=4,
        mobility_delta=1,
        snapshot_interval=2,
        conservation_tolerance=1e-9,
        nonnegative_tolerance=1e-9,
        cash_tolerance=1e-9,
    )


def _valid_view(
    config: ExperimentConfig,
    key: ConfigurationKey,
    realization_id: int,
) -> dict[str, np.ndarray]:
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
    return scenario_output_view_from_result(
        result,
        realization_id=realization_id,
        key=key,
        protocol_sha256="protocol-hash",
        common_hash="common-hash",
    ).as_dict()


def _copy_data(data: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    return {name: value.copy() for name, value in data.items()}


# Feature: parallel-scenario-execution, Property 19: Invariantes econômicas por cenário
@pytest.mark.parametrize("seed", range(100))
def test_economic_invariants_hold_and_targeted_corruptions_are_rejected(seed: int) -> None:
    rng = np.random.default_rng(seed)
    base_seed = int(rng.integers(1, 2**31 - 1))
    initial_wealth = float(rng.uniform(0.5, 2.0))
    config = _config(base_seed, initial_wealth)
    initial_total = config.n_agents * config.initial_wealth

    for key in _REGIMES:
        data = _valid_view(config, key, seed)
        report = validate_result_view(
            data,
            config,
            realization_id=seed,
            key=key,
            protocol_sha256="protocol-hash",
            common_hash="common-hash",
        )
        assert report.valid, report.diagnostics

        history = data["history_wealth"]
        final_wealth = data["final_wealth"]
        final_cash = float(data["final_cash"])
        history_totals = history.sum(axis=1) + final_cash
        assert np.all(
            np.abs(history_totals - initial_total) / initial_total
            <= config.conservation_tolerance
        )
        assert (
            abs(float(final_wealth.sum()) + final_cash - initial_total) / initial_total
            <= config.conservation_tolerance
        )
        assert np.all(history >= -config.nonnegative_tolerance)
        assert np.all(final_wealth >= -config.nonnegative_tolerance)
        assert abs(final_cash) <= config.cash_tolerance
        assert 0.0 <= float(data["max_conservation_error"]) <= config.conservation_tolerance
        assert float(data["min_wealth_observed"]) >= -config.nonnegative_tolerance
        assert float(data["max_cash"]) >= 0.0
        assert np.all(data["revenue"] >= -config.nonnegative_tolerance)

        conservation_corruption = _copy_data(data)
        conservation_corruption["history_wealth"][1, 0] += (
            initial_total * 2.0 * config.conservation_tolerance
        )
        negative_history_corruption = _copy_data(data)
        original = float(negative_history_corruption["history_wealth"][1, 0])
        negative_history_corruption["history_wealth"][1, 0] = (
            -2.0 * config.nonnegative_tolerance
        )
        negative_history_corruption["history_wealth"][1, 1] += (
            original + 2.0 * config.nonnegative_tolerance
        )
        negative_final_corruption = _copy_data(data)
        final_original = float(negative_final_corruption["final_wealth"][0])
        negative_final_corruption["final_wealth"][0] = (
            -2.0 * config.nonnegative_tolerance
        )
        negative_final_corruption["final_wealth"][1] += (
            final_original + 2.0 * config.nonnegative_tolerance
        )
        negative_final_corruption["history_wealth"][-1] = (
            negative_final_corruption["final_wealth"]
        )
        cash_corruption = _copy_data(data)
        cash_corruption["final_cash"] = np.array(
            2.0 * config.cash_tolerance, dtype=np.float64
        )
        conservation_diagnostic_corruption = _copy_data(data)
        conservation_diagnostic_corruption["max_conservation_error"] = np.array(
            2.0 * config.conservation_tolerance, dtype=np.float64
        )
        minimum_diagnostic_corruption = _copy_data(data)
        minimum_diagnostic_corruption["min_wealth_observed"] = np.array(
            -2.0 * config.nonnegative_tolerance, dtype=np.float64
        )
        cash_diagnostic_corruption = _copy_data(data)
        cash_diagnostic_corruption["max_cash"] = np.array(-1.0, dtype=np.float64)

        corruptions = (
            (
                "history conservation",
                conservation_corruption,
                "conservação inválida no histórico",
            ),
            (
                "negative history wealth",
                negative_history_corruption,
                "riqueza negativa no histórico",
            ),
            (
                "negative final wealth",
                negative_final_corruption,
                "riqueza final negativa",
            ),
            ("unsettled cash", cash_corruption, "caixa final inválido"),
            (
                "conservation diagnostic",
                conservation_diagnostic_corruption,
                "conservação inválida",
            ),
            (
                "minimum wealth diagnostic",
                minimum_diagnostic_corruption,
                "riqueza negativa observada",
            ),
            (
                "cash diagnostic",
                cash_diagnostic_corruption,
                "caixa máximo inválido",
            ),
        )
        for name, corrupted, diagnostic in corruptions:
            corrupted_report = validate_result_view(
                corrupted,
                config,
                realization_id=seed,
                key=key,
                protocol_sha256="protocol-hash",
                common_hash="common-hash",
            )
            assert not corrupted_report.valid, f"corrupção aceita: {name}"
            assert diagnostic in corrupted_report.diagnostics, (
                name,
                corrupted_report.diagnostics,
            )
