from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, TYPE_CHECKING

import numpy as np

from experiments.configuration import ConfigurationKey, ExperimentConfig
from experiments.randomization import (
    SimulationRandomness,
    common_randomness_sha256,
    validate_mobility_tiebreak,
)
from experiments.storage import load_npz
from simulation.metrics import compute_gini, compute_max_share

if TYPE_CHECKING:
    from simulation.engine import SimulationResult


COMMON_FIELDS = {
    "aversion",
    "pairs",
    "first_agent_wins",
    "mobility_tiebreak",
    "realization_id",
    "protocol_sha256",
    "common_randomness_sha256",
}
RESULT_FIELDS = {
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
    "configuration_tag",
    "regime",
    "tax_rate",
    "protocol_sha256",
    "common_randomness_sha256",
}

_INTEGER_ARRAY_FIELDS = {"series_steps", "history_steps"}
_FLOAT_ARRAY_FIELDS = {
    "gini",
    "max_share",
    "volume",
    "revenue",
    "history_wealth",
    "final_wealth",
}
_FLOAT_SCALAR_FIELDS = {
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
}
_INTEGER_SCALAR_FIELDS = {"realization_id"}
_STRING_SCALAR_FIELDS = {
    "configuration_tag",
    "regime",
    "protocol_sha256",
    "common_randomness_sha256",
}
_NUMERIC_FIELDS = (
    tuple(sorted(_INTEGER_ARRAY_FIELDS))
    + tuple(sorted(_FLOAT_ARRAY_FIELDS))
    + tuple(sorted(_FLOAT_SCALAR_FIELDS))
    + tuple(sorted(_INTEGER_SCALAR_FIELDS))
)


@dataclass(frozen=True)
class ScenarioOutputView:
    """Normalized view of one scenario result used by all result validators.

    The view deliberately keeps NumPy arrays rather than converting values to
    Python scalars. That makes dtype, shape, and finiteness checks identical for
    in-memory simulation results and NPZ files.
    """

    data: Mapping[str, np.ndarray]

    def __post_init__(self) -> None:
        if not isinstance(self.data, Mapping):
            raise TypeError("data deve ser um mapeamento de arrays")
        normalized: dict[str, np.ndarray] = {}
        for name, value in self.data.items():
            if not isinstance(name, str):
                raise TypeError("os nomes dos campos devem ser strings")
            normalized[name] = value if isinstance(value, np.ndarray) else np.asarray(value)
        object.__setattr__(self, "data", normalized)

    @classmethod
    def from_mapping(cls, data: Mapping[str, Any]) -> "ScenarioOutputView":
        """Build a view from an NPZ-like mapping without changing its values."""
        return cls(data)

    def __getitem__(self, name: str) -> np.ndarray:
        return self.data[name]

    def __contains__(self, name: str) -> bool:
        return name in self.data

    def __getattr__(self, name: str) -> np.ndarray:
        try:
            return self.data[name]
        except KeyError as error:
            raise AttributeError(name) from error

    def keys(self) -> Any:
        return self.data.keys()

    def as_dict(self) -> dict[str, np.ndarray]:
        return dict(self.data)

    to_mapping = as_dict


@dataclass(frozen=True)
class ValidationReport:
    """All violations found while validating one scenario result."""

    violations: tuple[str, ...] = ()

    @property
    def valid(self) -> bool:
        return not self.violations

    @property
    def ok(self) -> bool:
        return self.valid

    @property
    def is_valid(self) -> bool:
        return self.valid

    @property
    def diagnostics(self) -> tuple[str, ...]:
        return self.violations

    @property
    def errors(self) -> tuple[str, ...]:
        return self.violations

    def raise_if_invalid(self) -> None:
        if self.violations:
            raise ValueError("; ".join(self.violations))


def scalar(data: Mapping[str, np.ndarray], name: str) -> Any:
    if name not in data or not isinstance(data[name], np.ndarray) or data[name].shape != ():
        raise ValueError(f"campo escalar ausente ou inválido: {name}")
    return data[name].item()


def _readonly_c_copy(array: np.ndarray, dtype: np.dtype[Any] | None = None) -> np.ndarray:
    result = np.array(array, dtype=dtype, order="C", copy=True)
    result.setflags(write=False)
    return result


def _metadata_integer(value: Any, name: str) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"{name} deve ser um escalar inteiro não booleano")
    return int(value)


def _metadata_string(value: Any, name: str) -> str:
    if not isinstance(value, str) or not value:
        raise ValueError(f"{name} deve ser uma string não vazia")
    return value


def common_metadata(config: ExperimentConfig, realization_id: int) -> dict[str, object]:
    return {
        "base_seed": config.base_seed,
        "realization_id": realization_id,
        "n_agents": config.n_agents,
        "n_steps": config.n_steps,
    }


def load_and_validate_common(
    path: Path,
    config: ExperimentConfig,
    realization_id: int,
    protocol_sha256: str,
) -> tuple[SimulationRandomness, np.ndarray, str]:
    data = load_npz(path)
    if set(data) != COMMON_FIELDS:
        raise ValueError(f"esquema de entrada comum incompatível em {path}")
    stored_realization_id = _metadata_integer(scalar(data, "realization_id"), "realization_id")
    if stored_realization_id != realization_id:
        raise ValueError(f"realização incompatível em {path}")
    stored_protocol_hash = _metadata_string(scalar(data, "protocol_sha256"), "protocol_sha256")
    if stored_protocol_hash != protocol_sha256:
        raise ValueError(f"protocolo incompatível em {path}")

    randomness = SimulationRandomness(
        aversion=_readonly_c_copy(data["aversion"]),
        pairs=_readonly_c_copy(data["pairs"]),
        first_agent_wins=_readonly_c_copy(data["first_agent_wins"]),
    )
    randomness.validate(config.n_agents, config.n_steps)

    tiebreak = _readonly_c_copy(data["mobility_tiebreak"])
    try:
        validate_mobility_tiebreak(tiebreak, config.n_agents)
    except ValueError as error:
        raise ValueError(f"chave de desempate inválida em {path}: {error}") from error

    expected_hash = common_randomness_sha256(
        randomness,
        tiebreak,
        common_metadata(config, realization_id),
    )
    stored_hash = _metadata_string(
        scalar(data, "common_randomness_sha256"),
        "common_randomness_sha256",
    )
    if stored_hash != expected_hash:
        raise ValueError(f"hash de aleatoriedade comum inválido em {path}")
    return randomness, tiebreak, expected_hash


def _expected_history_steps(config: ExperimentConfig) -> np.ndarray:
    steps = set(range(0, config.n_steps + 1, config.snapshot_interval))
    steps.update(config.required_snapshot_steps)
    steps.update((0, config.n_steps))
    return np.array(sorted(steps), dtype=np.int64)


def scenario_output_view_from_result(
    result: "SimulationResult",
    realization_id: int,
    key: ConfigurationKey,
    protocol_sha256: str,
    common_hash: str,
) -> ScenarioOutputView:
    """Convert a ``SimulationResult`` to the persisted scientific schema."""
    return ScenarioOutputView.from_mapping(
        {
            "series_steps": result.series.steps,
            "gini": result.series.gini,
            "max_share": result.series.max_share,
            "volume": result.series.volume,
            "revenue": result.series.revenue,
            "history_steps": result.history.steps,
            "history_wealth": result.history.wealth,
            "final_wealth": result.state.wealth,
            "final_cash": np.array(result.state.cash),
            "final_total_wealth": np.array(result.metrics.total_wealth),
            "final_mean_wealth": np.array(result.metrics.mean_wealth),
            "final_median_wealth": np.array(result.metrics.median_wealth),
            "final_min_wealth": np.array(result.metrics.min_wealth),
            "final_max_wealth": np.array(result.metrics.max_wealth),
            "final_gini": np.array(result.metrics.gini),
            "final_max_share": np.array(result.metrics.max_share),
            "max_conservation_error": np.array(result.metrics.max_conservation_error),
            "min_wealth_observed": np.array(result.metrics.min_wealth_observed),
            "max_cash": np.array(result.metrics.max_cash),
            "duration_seconds": np.array(result.duration_seconds),
            "realization_id": np.array(realization_id, dtype=np.int64),
            "configuration_tag": np.array(key.tag),
            "regime": np.array(key.regime),
            "tax_rate": np.array(key.tax_rate),
            "protocol_sha256": np.array(protocol_sha256),
            "common_randomness_sha256": np.array(common_hash),
        }
    )


def _expected_shape(config: ExperimentConfig, name: str) -> tuple[int, ...] | None:
    if name == "series_steps" or name in {"gini", "max_share", "volume", "revenue"}:
        return (config.n_steps,)
    if name == "history_steps":
        return (len(_expected_history_steps(config)),)
    if name == "history_wealth":
        return (len(_expected_history_steps(config)), config.n_agents)
    if name == "final_wealth":
        return (config.n_agents,)
    if name in _FLOAT_SCALAR_FIELDS or name in _INTEGER_SCALAR_FIELDS or name in _STRING_SCALAR_FIELDS:
        return ()
    return None


def _is_expected_dtype(name: str, value: np.ndarray) -> bool:
    if name in _INTEGER_ARRAY_FIELDS or name in _INTEGER_SCALAR_FIELDS:
        return value.dtype == np.dtype(np.int64)
    if name in _FLOAT_ARRAY_FIELDS or name in _FLOAT_SCALAR_FIELDS:
        return value.dtype == np.dtype(np.float64)
    if name in _STRING_SCALAR_FIELDS:
        return value.dtype.kind in {"U", "S"}
    return False


def _safe_scalar(data: Mapping[str, np.ndarray], name: str) -> Any | None:
    value = data.get(name)
    if not isinstance(value, np.ndarray) or value.shape != ():
        return None
    return value.item()


def _safe_numeric_scalar(data: Mapping[str, np.ndarray], name: str) -> float | None:
    value = data.get(name)
    if not isinstance(value, np.ndarray) or value.shape != () or value.dtype != np.dtype(np.float64):
        return None
    return float(value.item())


def _metadata_violation(
    violations: list[str],
    data: Mapping[str, np.ndarray],
    name: str,
    expected: Any,
) -> None:
    actual = _safe_scalar(data, name)
    if actual is not None and actual != expected:
        violations.append(f"{name} incompatível")


def out_of_regime_violation(
    data: Mapping[str, np.ndarray],
    config: Any,
) -> str | None:
    """Mensagem se a tag persistida não pertence às configurações esperadas.

    Usa só ``config.configurations`` e ``config.regime``; não exige campos
    novos no resultado (compatível com ``Legacy_Directory``).
    """
    stored_tag = _safe_scalar(data, "configuration_tag")
    if stored_tag is None:
        return None
    if isinstance(stored_tag, bytes):
        stored_tag = stored_tag.decode("utf-8", errors="replace")
    expected_tags = {key.tag for key in config.configurations}
    if stored_tag in expected_tags:
        return None
    expected_regime = getattr(config, "regime", None) or "all"
    return (
        f"configuração fora do regime: {stored_tag!r} não pertence às "
        f"configurações do regime esperado {expected_regime!r}"
    )


def validate_scenario_output(
    view: ScenarioOutputView | Mapping[str, Any],
    config: ExperimentConfig,
    realization_id: int | None = None,
    key: ConfigurationKey | None = None,
    protocol_sha256: str | None = None,
    common_hash: str | None = None,
) -> ValidationReport:
    """Validate an in-memory or loaded scenario result and collect violations.

    Metadata expectations are optional for compatibility with callers that only
    have a ``SimulationResult``. File and completion paths always provide them.
    The returned report contains every independent violation that can be
    diagnosed safely. Call ``raise_if_invalid`` before publishing/completing.
    """
    if not isinstance(config, ExperimentConfig):
        raise TypeError("config deve ser uma ExperimentConfig")
    normalized = view if isinstance(view, ScenarioOutputView) else ScenarioOutputView.from_mapping(view)
    data = normalized.data
    violations: list[str] = []

    missing = RESULT_FIELDS - set(data)
    unexpected = set(data) - RESULT_FIELDS
    if missing:
        violations.append("esquema de resultado incompatível: campos ausentes " + ", ".join(sorted(missing)))
    if unexpected:
        violations.append("esquema de resultado incompatível: campos inesperados " + ", ".join(sorted(unexpected)))

    for name in sorted(RESULT_FIELDS & set(data)):
        value = data[name]
        expected_shape = _expected_shape(config, name)
        if expected_shape is not None and value.shape != expected_shape:
            violations.append(f"{name} com shape incompatível: esperado {expected_shape}, recebido {value.shape}")
        if not _is_expected_dtype(name, value):
            violations.append(f"{name} com dtype incompatível: esperado compatível com o esquema")

    foreign = out_of_regime_violation(data, config)
    if foreign is not None:
        violations.append(foreign)

    if realization_id is not None:
        _metadata_violation(violations, data, "realization_id", realization_id)
    if key is not None:
        _metadata_violation(violations, data, "configuration_tag", key.tag)
        _metadata_violation(violations, data, "regime", key.regime)
        _metadata_violation(violations, data, "tax_rate", key.tax_rate)
    if protocol_sha256 is not None:
        _metadata_violation(violations, data, "protocol_sha256", protocol_sha256)
    if common_hash is not None:
        _metadata_violation(violations, data, "common_randomness_sha256", common_hash)

    finite_fields: list[str] = []
    for name in _NUMERIC_FIELDS:
        value = data.get(name)
        if isinstance(value, np.ndarray) and np.issubdtype(value.dtype, np.number):
            if not np.all(np.isfinite(value)):
                finite_fields.append(name)
    for name in finite_fields:
        violations.append(f"resultado não finito: {name}")

    series_steps = data.get("series_steps")
    expected_series_steps = np.arange(1, config.n_steps + 1, dtype=np.int64)
    if isinstance(series_steps, np.ndarray) and series_steps.shape == ():
        violations.append("passos da série com shape incompatível")
    elif isinstance(series_steps, np.ndarray) and not np.array_equal(series_steps, expected_series_steps):
        violations.append("passos da série incompatíveis")

    history_steps = data.get("history_steps")
    expected_history_steps = _expected_history_steps(config)
    if isinstance(history_steps, np.ndarray) and history_steps.shape == ():
        violations.append("passos do histórico com shape incompatível")
    elif isinstance(history_steps, np.ndarray) and not np.array_equal(history_steps, expected_history_steps):
        violations.append("passos do histórico incompatíveis")

    history = data.get("history_wealth")
    final_wealth = data.get("final_wealth")
    valid_history = (
        isinstance(history, np.ndarray)
        and history.shape == (len(expected_history_steps), config.n_agents)
        and history.dtype == np.dtype(np.float64)
    )
    valid_final = (
        isinstance(final_wealth, np.ndarray)
        and final_wealth.shape == (config.n_agents,)
        and final_wealth.dtype == np.dtype(np.float64)
    )
    if valid_history and valid_final:
        if not np.array_equal(final_wealth, history[-1]):
            violations.append("riqueza final diverge do snapshot final")
        expected_initial = np.full(config.n_agents, config.initial_wealth, dtype=np.float64)
        if not np.array_equal(history[0], expected_initial):
            violations.append("estado inicial incompatível")

        initial_total = config.n_agents * config.initial_wealth
        history_errors = np.abs(history.sum(axis=1) - initial_total) / initial_total
        if np.any(history_errors > config.conservation_tolerance):
            violations.append("conservação inválida no histórico")
        if float(np.min(history)) < -config.nonnegative_tolerance:
            violations.append("riqueza negativa no histórico")
        if float(np.min(final_wealth)) < -config.nonnegative_tolerance:
            violations.append("riqueza final negativa")

        expected_summary = {
            "final_total_wealth": float(final_wealth.sum()),
            "final_mean_wealth": float(final_wealth.mean()),
            "final_median_wealth": float(np.median(final_wealth)),
            "final_min_wealth": float(final_wealth.min()),
            "final_max_wealth": float(final_wealth.max()),
            "final_gini": compute_gini(final_wealth),
            "final_max_share": compute_max_share(final_wealth),
        }
        for name, expected in expected_summary.items():
            actual = _safe_numeric_scalar(data, name)
            if actual is not None and not np.isclose(actual, expected, rtol=1e-12, atol=1e-15):
                violations.append(f"métrica final incompatível: {name}")

        final_gini = _safe_numeric_scalar(data, "final_gini")
        final_max_share = _safe_numeric_scalar(data, "final_max_share")
        gini = data.get("gini")
        max_share = data.get("max_share")
        if isinstance(gini, np.ndarray) and gini.shape == (config.n_steps,) and final_gini is not None:
            if not np.isclose(gini[-1], final_gini, rtol=1e-12, atol=1e-15):
                violations.append("série de Gini incompatível com a métrica final")
        if isinstance(max_share, np.ndarray) and max_share.shape == (config.n_steps,) and final_max_share is not None:
            if not np.isclose(max_share[-1], final_max_share, rtol=1e-12, atol=1e-15):
                violations.append("série de participação máxima incompatível")

    for name in ("gini", "max_share", "volume", "revenue"):
        value = data.get(name)
        if isinstance(value, np.ndarray) and value.ndim == 1 and np.issubdtype(value.dtype, np.number):
            if np.any(value < -config.nonnegative_tolerance):
                violations.append(f"série contém indicador negativo: {name}")

    max_conservation_error = _safe_numeric_scalar(data, "max_conservation_error")
    if max_conservation_error is not None and (
        max_conservation_error < 0.0 or max_conservation_error > config.conservation_tolerance
    ):
        violations.append("conservação inválida")
    min_wealth_observed = _safe_numeric_scalar(data, "min_wealth_observed")
    if min_wealth_observed is not None and min_wealth_observed < -config.nonnegative_tolerance:
        violations.append("riqueza negativa observada")
    final_cash = _safe_numeric_scalar(data, "final_cash")
    if final_cash is not None and abs(final_cash) > config.cash_tolerance:
        violations.append("caixa final inválido")
    max_cash = _safe_numeric_scalar(data, "max_cash")
    if max_cash is not None and max_cash < 0.0:
        violations.append("caixa máximo inválido")
    duration = _safe_numeric_scalar(data, "duration_seconds")
    if duration is not None and duration < 0.0:
        violations.append("duração inválida")

    return ValidationReport(tuple(dict.fromkeys(violations)))


def validate_result_view(
    view: ScenarioOutputView | Mapping[str, Any],
    config: ExperimentConfig,
    realization_id: int,
    key: ConfigurationKey,
    protocol_sha256: str,
    common_hash: str,
) -> ValidationReport:
    """Validate a result view with all scenario identity expectations."""
    return validate_scenario_output(
        view,
        config,
        realization_id,
        key,
        protocol_sha256,
        common_hash,
    )


def validate_result_file(
    path: Path,
    config: ExperimentConfig,
    realization_id: int,
    key: ConfigurationKey,
    protocol_sha256: str,
    common_hash: str,
) -> dict[str, np.ndarray]:
    """Load and validate a staged or published NPZ result.

    The return value remains the original mapping for analysis compatibility;
    invalid artifacts still raise ``ValueError`` as existing callers expect.
    """
    data = load_npz(path)
    report = validate_result_view(
        ScenarioOutputView.from_mapping(data),
        config,
        realization_id,
        key,
        protocol_sha256,
        common_hash,
    )
    if not report.valid:
        report.raise_if_invalid()
    return data
