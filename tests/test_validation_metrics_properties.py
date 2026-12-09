from pathlib import Path

import numpy as np
import pytest

from experiments.configuration import ConfigurationKey, ExperimentConfig
from experiments.randomization import generate_all_randomness
from experiments.validation import scenario_output_view_from_result, validate_result_view
from simulation.engine import run_simulation
from simulation.metrics import summarize_wealth


_METRIC_FIELDS = (
    "final_total_wealth",
    "final_mean_wealth",
    "final_median_wealth",
    "final_min_wealth",
    "final_max_wealth",
    "final_gini",
    "final_max_share",
)


def _config(tmp_path: Path, seed: int, n_agents: int, n_steps: int) -> ExperimentConfig:
    return ExperimentConfig(
        experiment_id=f"metric-property-{seed}",
        results_root=str(tmp_path),
        n_realizations=2,
        n_agents=n_agents,
        n_steps=n_steps,
        base_seed=seed,
        transient_start=1,
        analysis_end=n_steps,
        mobility_delta=1,
        snapshot_interval=2,
    )


def _mutated(data: dict[str, np.ndarray], field: str) -> dict[str, np.ndarray]:
    mutated = {name: value.copy() for name, value in data.items()}
    if field in _METRIC_FIELDS:
        mutated[field] = np.array(mutated[field].item() + 0.25, dtype=np.float64)
    else:
        mutated[field][-1] += 0.25
    return mutated


# Feature: parallel-scenario-execution, Property 21: Consistência das métricas finais
@pytest.mark.parametrize("seed", range(100))
def test_final_metrics_match_generated_wealth_and_reject_metric_corruption(
    tmp_path: Path,
    seed: int,
) -> None:
    rng = np.random.default_rng(seed)
    n_agents = int(rng.choice(np.array([10, 15, 20], dtype=np.int64)))
    n_steps = int(rng.integers(4, 9))
    config = _config(tmp_path, seed + 10_000, n_agents, n_steps)
    key = ConfigurationKey("none", 0.0)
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
    data = scenario_output_view_from_result(
        result,
        realization_id=0,
        key=key,
        protocol_sha256="protocol-hash",
        common_hash="common-hash",
    ).as_dict()

    generated_wealth = rng.random(config.n_agents)
    generated_wealth *= config.n_agents * config.initial_wealth / generated_wealth.sum()
    data["final_wealth"] = generated_wealth.astype(np.float64)
    data["history_wealth"][-1] = generated_wealth
    data["final_cash"] = np.array(0.0, dtype=np.float64)
    data["max_conservation_error"] = np.array(0.0, dtype=np.float64)
    data["min_wealth_observed"] = np.array(
        min(float(data["min_wealth_observed"].item()), float(generated_wealth.min())),
        dtype=np.float64,
    )
    data["final_total_wealth"] = np.array(generated_wealth.sum(), dtype=np.float64)
    data["final_mean_wealth"] = np.array(generated_wealth.mean(), dtype=np.float64)
    data["final_median_wealth"] = np.array(np.median(generated_wealth), dtype=np.float64)
    data["final_min_wealth"] = np.array(generated_wealth.min(), dtype=np.float64)
    data["final_max_wealth"] = np.array(generated_wealth.max(), dtype=np.float64)
    expected = summarize_wealth(generated_wealth)
    data["final_gini"] = np.array(expected.gini, dtype=np.float64)
    data["final_max_share"] = np.array(expected.max_share, dtype=np.float64)
    data["gini"][-1] = expected.gini
    data["max_share"][-1] = expected.max_share

    report = validate_result_view(
        data,
        config,
        realization_id=0,
        key=key,
        protocol_sha256="protocol-hash",
        common_hash="common-hash",
    )
    assert report.valid, report.diagnostics

    persisted_metrics = {
        name: float(data[name].item())
        for name in _METRIC_FIELDS
    }
    expected_metrics = {
        "final_total_wealth": expected.total_wealth,
        "final_mean_wealth": expected.mean_wealth,
        "final_median_wealth": expected.median_wealth,
        "final_min_wealth": expected.min_wealth,
        "final_max_wealth": expected.max_wealth,
        "final_gini": expected.gini,
        "final_max_share": expected.max_share,
    }
    for name, expected_value in expected_metrics.items():
        assert persisted_metrics[name] == expected_value

    for field, diagnostic in (
        *((name, f"métrica final incompatível: {name}") for name in _METRIC_FIELDS),
        ("gini", "série de Gini incompatível com a métrica final"),
        ("max_share", "série de participação máxima incompatível"),
    ):
        corrupted_report = validate_result_view(
            _mutated(data, field),
            config,
            realization_id=0,
            key=key,
            protocol_sha256="protocol-hash",
            common_hash="common-hash",
        )
        assert not corrupted_report.valid
        assert diagnostic in corrupted_report.diagnostics
