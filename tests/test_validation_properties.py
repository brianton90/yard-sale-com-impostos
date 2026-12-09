from pathlib import Path

from pathlib import Path

import numpy as np
import pytest

from experiments import runner as runner_module
from experiments.configuration import (
    ConfigurationKey,
    ExperimentConfig,
    ScenarioIdentity,
    ScenarioWorkItem,
    scenario_output_path,
)
from experiments.manifest import ManifestManager
from experiments.randomization import generate_all_randomness
from experiments.storage import atomic_write_npz
from experiments.validation import (
    scenario_output_view_from_result,
    validate_result_file,
    validate_result_view,
)
from simulation.engine import run_simulation


_NUMERIC_RESULT_FIELDS = (
    "series_steps",
    "gini",
    "max_share",
    "volume",
    "revenue",
    "history_steps",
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
    "realization_id",
    "tax_rate",
)
_NONFINITE_VALUES = (np.nan, np.inf, -np.inf)


def _valid_result(seed: int, results_root: Path) -> tuple[
    ExperimentConfig, ConfigurationKey, dict[str, np.ndarray]
]:
    config = ExperimentConfig(
        experiment_id=f"validation-finiteness-{seed}",
        results_root=str(results_root),
        n_realizations=2,
        n_agents=10,
        n_steps=4,
        transient_start=1,
        analysis_end=4,
        mobility_delta=1,
        snapshot_interval=2,
        base_seed=seed,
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
    return config, key, scenario_output_view_from_result(
        result,
        realization_id=0,
        key=key,
        protocol_sha256="protocol-hash",
        common_hash="common-hash",
    ).as_dict()


def _nonfinite_mutation(
    data: dict[str, np.ndarray],
    field: str,
    replacement: float,
    rng: np.random.Generator,
) -> dict[str, np.ndarray]:
    mutated = {name: value.copy() for name, value in data.items()}
    value = mutated[field]
    if value.shape == ():
        mutated[field] = np.array(replacement, dtype=np.float64)
        return mutated

    # Cast integer step arrays to float so NaN and infinities are represented;
    # the validator must report both the schema violation and the non-finite field.
    changed = value.astype(np.float64, copy=True)
    changed.flat[int(rng.integers(changed.size))] = replacement
    mutated[field] = changed
    return mutated


@pytest.mark.parametrize("seed", range(100))
def test_property_numeric_nonfinite_values_are_rejected_in_memory_and_npz(
    tmp_path: Path,
    seed: int,
) -> None:
    # Feature: parallel-scenario-execution, Property 18: Finitude numérica integral
    rng = np.random.default_rng(seed)
    config, key, data = _valid_result(seed, tmp_path)

    mutation_index = seed % (len(_NUMERIC_RESULT_FIELDS) * len(_NONFINITE_VALUES))
    field = _NUMERIC_RESULT_FIELDS[mutation_index // len(_NONFINITE_VALUES)]
    replacement = float(_NONFINITE_VALUES[mutation_index % len(_NONFINITE_VALUES)])
    mutated = _nonfinite_mutation(data, field, replacement, rng)
    expected_diagnostic = f"resultado não finito: {field}"

    in_memory_report = validate_result_view(
        mutated,
        config,
        realization_id=0,
        key=key,
        protocol_sha256="protocol-hash",
        common_hash="common-hash",
    )
    assert not in_memory_report.valid
    assert expected_diagnostic in in_memory_report.diagnostics

    result_path = tmp_path / f"mutated-{seed}.npz"
    atomic_write_npz(result_path, **mutated)
    with pytest.raises(ValueError, match=expected_diagnostic):
        validate_result_file(
            result_path,
            config,
            realization_id=0,
            key=key,
            protocol_sha256="protocol-hash",
            common_hash="common-hash",
        )


_HISTORY_MUTATIONS = ("steps", "shape", "nonfinite", "final_row")


def _history_config(seed: int, results_root: Path) -> ExperimentConfig:
    rng = np.random.default_rng(seed)
    n_steps = int(rng.integers(6, 21))
    transient_start = int(rng.integers(1, n_steps - 1))
    analysis_end = int(rng.integers(transient_start + 1, n_steps + 1))
    mobility_delta = int(rng.integers(1, analysis_end - transient_start + 1))
    return ExperimentConfig(
        experiment_id=f"history-properties-{seed}",
        results_root=str(results_root),
        n_realizations=2,
        n_agents=int(rng.choice(np.array([10, 15, 20, 25], dtype=np.int64))),
        n_steps=n_steps,
        initial_wealth=float(rng.uniform(0.25, 4.0)),
        snapshot_interval=int(rng.integers(1, n_steps + 1)),
        base_seed=int(rng.integers(0, 2**32)),
        transient_start=transient_start,
        analysis_end=analysis_end,
        mobility_delta=mobility_delta,
    )


def _history_data(
    config: ExperimentConfig,
    seed: int,
) -> tuple[ConfigurationKey, dict[str, np.ndarray]]:
    key = ConfigurationKey("none", 0.0)
    randomness, _ = generate_all_randomness(
        config.base_seed + seed,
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
    return key, data


# Feature: parallel-scenario-execution, Property 20: Consistência estrutural do histórico
@pytest.mark.parametrize("seed", range(100))
def test_history_structure_property_and_invalid_mutations_are_rejected(
    tmp_path: Path,
    seed: int,
) -> None:
    rng = np.random.default_rng(seed)
    config = _history_config(seed, tmp_path)
    key, data = _history_data(config, seed)
    history_steps = data["history_steps"]
    history_wealth = data["history_wealth"]
    final_wealth = data["final_wealth"]

    expected_steps = np.array(
        sorted(
            set(range(0, config.n_steps + 1, config.snapshot_interval))
            | set(config.required_snapshot_steps)
        ),
        dtype=np.int64,
    )
    assert np.array_equal(history_steps, expected_steps)
    assert np.all(np.diff(history_steps) > 0)
    assert history_steps[0] == 0
    assert history_steps[-1] == config.n_steps
    assert history_wealth.shape == (len(expected_steps), config.n_agents)
    assert np.all(np.isfinite(history_wealth))
    assert np.array_equal(
        history_wealth[0],
        np.full(config.n_agents, config.initial_wealth, dtype=np.float64),
    )
    assert np.array_equal(final_wealth, history_wealth[-1])

    valid_report = validate_result_view(
        data,
        config,
        realization_id=0,
        key=key,
        protocol_sha256="protocol-hash",
        common_hash="common-hash",
    )
    assert valid_report.valid, valid_report.diagnostics

    mutation = _HISTORY_MUTATIONS[seed % len(_HISTORY_MUTATIONS)]
    mutated = {name: value.copy() for name, value in data.items()}
    if mutation == "steps":
        mutated["history_steps"][0] = 1
        expected_diagnostic = "passos do histórico incompatíveis"
    elif mutation == "shape":
        mutated["history_wealth"] = mutated["history_wealth"][:-1]
        expected_diagnostic = "history_wealth com shape incompatível"
    elif mutation == "nonfinite":
        mutated["history_wealth"][1, 0] = np.nan
        expected_diagnostic = "resultado não finito: history_wealth"
    else:
        mutated["final_wealth"][0] += 0.25
        expected_diagnostic = "riqueza final diverge do snapshot final"

    invalid_report = validate_result_view(
        mutated,
        config,
        realization_id=0,
        key=key,
        protocol_sha256="protocol-hash",
        common_hash="common-hash",
    )
    assert not invalid_report.valid
    assert any(expected_diagnostic in item for item in invalid_report.diagnostics)


def _corruption_mutations(
    data: dict[str, np.ndarray],
    rng: np.random.Generator,
) -> tuple[tuple[str, dict[str, np.ndarray] | None, str], ...]:
    def copied() -> dict[str, np.ndarray]:
        return {name: value.copy() for name, value in data.items()}

    missing = copied()
    del missing["final_gini"]

    unexpected = copied()
    unexpected["unexpected_field"] = np.array(1, dtype=np.int64)

    wrong_realization = copied()
    wrong_realization["realization_id"] = np.array(1, dtype=np.int64)

    wrong_configuration = copied()
    wrong_configuration["configuration_tag"] = np.array("none")

    wrong_regime = copied()
    wrong_regime["regime"] = np.array("transaction")

    wrong_tax_rate = copied()
    wrong_tax_rate["tax_rate"] = np.array(0.1, dtype=np.float64)

    wrong_protocol = copied()
    wrong_protocol["protocol_sha256"] = np.array("other-protocol")

    wrong_common_hash = copied()
    wrong_common_hash["common_randomness_sha256"] = np.array("other-common")

    wrong_shape = copied()
    wrong_shape["final_wealth"] = np.zeros(9, dtype=np.float64)

    wrong_dtype = copied()
    wrong_dtype["history_wealth"] = wrong_dtype["history_wealth"].astype(np.float32)

    wrong_value = copied()
    index = int(rng.integers(0, wrong_value["final_wealth"].size))
    wrong_value["final_wealth"][index] += 0.25

    return (
        ("missing field", missing, "campos ausentes"),
        ("unexpected field", unexpected, "campos inesperados"),
        ("metadata realization", wrong_realization, "realization_id incompatível"),
        ("metadata configuration", wrong_configuration, "configuration_tag incompatível"),
        ("metadata regime", wrong_regime, "regime incompatível"),
        ("metadata tax rate", wrong_tax_rate, "tax_rate incompatível"),
        ("protocol hash", wrong_protocol, "protocol_sha256 incompatível"),
        ("common hash", wrong_common_hash, "common_randomness_sha256 incompatível"),
        ("shape", wrong_shape, "final_wealth com shape incompatível"),
        ("dtype", wrong_dtype, "history_wealth com dtype incompatível"),
        ("scientific value", wrong_value, "riqueza final diverge do snapshot final"),
        ("archive contents", None, "artefato final inválido"),
    )


def _compact_valid_result(
    tmp_path: Path,
    seed: int,
) -> tuple[ExperimentConfig, ConfigurationKey, dict[str, np.ndarray]]:
    config = ExperimentConfig(
        experiment_id=f"validation-corruption-{seed}",
        results_root=str(tmp_path),
        n_realizations=2,
        n_agents=10,
        n_steps=4,
        transient_start=1,
        analysis_end=4,
        mobility_delta=1,
        snapshot_interval=2,
        base_seed=seed,
        conservation_tolerance=1e-6,
        nonnegative_tolerance=1e-6,
        cash_tolerance=1e-6,
    )
    key = ConfigurationKey("wealth", 0.05)
    wealth = np.full(config.n_agents, config.initial_wealth, dtype=np.float64)
    history = np.repeat(wealth[None, :], 4, axis=0)
    return config, key, {
        "series_steps": np.arange(1, 5, dtype=np.int64),
        "gini": np.zeros(4, dtype=np.float64),
        "max_share": np.full(4, 1.0 / config.n_agents, dtype=np.float64),
        "volume": np.zeros(4, dtype=np.float64),
        "revenue": np.zeros(4, dtype=np.float64),
        "history_steps": np.array([0, 1, 2, 4], dtype=np.int64),
        "history_wealth": history,
        "final_wealth": wealth.copy(),
        "final_cash": np.array(0.0, dtype=np.float64),
        "final_total_wealth": np.array(config.n_agents * config.initial_wealth, dtype=np.float64),
        "final_mean_wealth": np.array(config.initial_wealth, dtype=np.float64),
        "final_median_wealth": np.array(config.initial_wealth, dtype=np.float64),
        "final_min_wealth": np.array(config.initial_wealth, dtype=np.float64),
        "final_max_wealth": np.array(config.initial_wealth, dtype=np.float64),
        "final_gini": np.array(0.0, dtype=np.float64),
        "final_max_share": np.array(1.0 / config.n_agents, dtype=np.float64),
        "max_conservation_error": np.array(0.0, dtype=np.float64),
        "min_wealth_observed": np.array(config.initial_wealth, dtype=np.float64),
        "max_cash": np.array(0.0, dtype=np.float64),
        "duration_seconds": np.array(0.0, dtype=np.float64),
        "realization_id": np.array(0, dtype=np.int64),
        "configuration_tag": np.array(key.tag),
        "regime": np.array(key.regime),
        "tax_rate": np.array(key.tax_rate, dtype=np.float64),
        "protocol_sha256": np.array("protocol-hash"),
        "common_randomness_sha256": np.array("common-hash"),
    }


# Feature: parallel-scenario-execution, Property 14: Validação de artefato detecta toda corrupção modelada
@pytest.mark.parametrize("seed", range(100))
def test_validate_result_file_rejects_corruption_and_blocks_completed(
    tmp_path: Path,
    seed: int,
) -> None:
    rng = np.random.default_rng(seed)
    config, key, data = _compact_valid_result(tmp_path, seed)
    identity = ScenarioIdentity(0, key.tag)
    item = ScenarioWorkItem(
        identity=identity,
        key=key,
        output_path=scenario_output_path(config.experiment_dir, identity),
        common_hash="common-hash",
    )
    final_path = item.output_path
    relative_file = f"raw/realization_000/{key.tag}.npz"

    # First verify that the compact source fixture is accepted by the file API.
    atomic_write_npz(final_path, **data)
    validate_result_file(
        final_path,
        config,
        realization_id=0,
        key=key,
        protocol_sha256="protocol-hash",
        common_hash="common-hash",
    )
    final_path.unlink()

    manager = ManifestManager.create(
        config.experiment_dir,
        config,
        "protocol-hash",
        final_validator=runner_module._final_validator(config, "protocol-hash"),
    )
    manager.mark_running([item])

    for name, mutated, expected_diagnostic in _corruption_mutations(data, rng):
        if mutated is None:
            # Deliberately bypass the NPZ writer to model a truncated archive.
            final_path.parent.mkdir(parents=True, exist_ok=True)
            final_path.write_bytes(b"PK\\x03\\x04corrupted-archive")
        else:
            atomic_write_npz(final_path, **mutated)

        with pytest.raises(Exception) as validation_error:
            validate_result_file(
                final_path,
                config,
                realization_id=0,
                key=key,
                protocol_sha256="protocol-hash",
                common_hash="common-hash",
            )
        assert str(validation_error.value), name
        if mutated is not None:
            assert expected_diagnostic in str(validation_error.value), name

        with pytest.raises(ValueError) as completion_error:
            manager.complete(item, relative_file)
        assert str(completion_error.value), name
        entry = manager.manifest["realizations"]["000"]["configurations"][key.tag]
        assert entry["status"] == "running", name
        assert entry["status"] != "completed", name
