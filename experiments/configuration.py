from dataclasses import asdict, dataclass
from numbers import Integral
from pathlib import Path
import re
from typing import Any, Iterable

import numpy as np

from config import REGIMES, TAX_GRID, SimulationConfig
from experiments.regime_flow import regime_flow_directory
from experiments.storage import json_sha256


SCHEMA_VERSION = 1
_EXPERIMENT_ID_PATTERN = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*")


@dataclass(frozen=True)
class ExecutionConfig:
    """Operational settings that do not belong to the scientific protocol."""

    max_workers: int = 1

    def __post_init__(self) -> None:
        if isinstance(self.max_workers, (bool, np.bool_)) or not isinstance(
            self.max_workers, Integral
        ):
            raise ValueError("max_workers deve ser um inteiro não booleano")
        if self.max_workers < 1:
            raise ValueError("max_workers deve ser >= 1")
        if not isinstance(self.max_workers, int):
            object.__setattr__(self, "max_workers", int(self.max_workers))


@dataclass(frozen=True)
class MemoryEstimate:
    """Conservative peak-memory estimate for one bounded numerical batch."""

    batch_size: int
    worst_case_unique_realizations: int
    input_bytes: int
    output_bytes: int
    scratch_bytes: int
    serialization_margin_bytes: int
    total_bytes: int


_SERIALIZATION_MARGIN_FRACTION = 0.10
_MIN_SERIALIZATION_MARGIN_BYTES = 1 << 20


def common_input_bytes(config: "ExperimentConfig") -> int:
    """Bytes de uma entrada comum residente (aversion, pairs, first_agent_wins, tiebreak)."""
    float_bytes = np.dtype(np.float64).itemsize
    integer_bytes = np.dtype(np.int64).itemsize
    bool_bytes = np.dtype(np.bool_).itemsize
    trades_per_step = config.n_agents // 2
    return (
        config.n_agents * float_bytes  # aversion
        + config.n_steps * trades_per_step * 2 * integer_bytes  # pairs
        + config.n_steps * trades_per_step * bool_bytes  # first_agent_wins
        + config.n_agents * integer_bytes  # mobility_tiebreak
    )


def estimate_batch_memory(
    config: "ExperimentConfig",
    execution: ExecutionConfig,
    unique_realizations: int | None = None,
) -> MemoryEstimate:
    """Estimate the peak bytes required by a full bounded scenario batch.

    The estimate follows the numerical buffers described by the parallel
    executor design. Common inputs are counted once per distinct realization,
    while output and scratch buffers are counted once per scenario slot. The
    returned value is intentionally conservative and does not allocate arrays
    or touch the experiment directory.
    """
    if not isinstance(config, ExperimentConfig):
        raise TypeError("config deve ser uma ExperimentConfig")
    if not isinstance(execution, ExecutionConfig):
        raise TypeError("execution deve ser uma ExecutionConfig")

    batch_size = min(execution.max_workers, config.n_realizations * len(config.configurations))
    worst_case_unique = min(batch_size, config.n_realizations)
    if unique_realizations is None:
        unique_realizations = worst_case_unique
    else:
        if isinstance(unique_realizations, bool) or unique_realizations < 1:
            raise ValueError("unique_realizations deve ser >= 1")
        unique_realizations = min(unique_realizations, worst_case_unique)
    n_agents = config.n_agents
    n_steps = config.n_steps
    history_steps = len(
        set(range(0, config.n_steps + 1, config.snapshot_interval))
        | set(config.required_snapshot_steps)
        | {0, config.n_steps}
    )

    float_bytes = np.dtype(np.float64).itemsize
    integer_bytes = np.dtype(np.int64).itemsize
    status_bytes = np.dtype(np.int16).itemsize

    packed_batch_metadata_bytes = (
        unique_realizations * integer_bytes  # common_realization_ids
        + batch_size * integer_bytes  # scenario_common_index
        + batch_size * np.dtype(np.int8).itemsize  # regime_codes
        + batch_size * float_bytes  # tax_rates
        + history_steps * integer_bytes  # snapshot_steps
    )
    input_bytes = unique_realizations * common_input_bytes(config) + packed_batch_metadata_bytes

    per_scenario_output_bytes = (
        history_steps * n_agents * float_bytes
        + n_steps * 4 * float_bytes  # gini, max_share, volume, revenue
        + 11 * float_bytes  # final metrics and diagnostics
    )
    output_bytes = batch_size * per_scenario_output_bytes
    per_scenario_scratch_bytes = n_agents * float_bytes + status_bytes
    scratch_bytes = batch_size * per_scenario_scratch_bytes

    accounted_bytes = input_bytes + output_bytes + scratch_bytes
    serialization_margin_bytes = max(
        _MIN_SERIALIZATION_MARGIN_BYTES,
        int(np.ceil(accounted_bytes * _SERIALIZATION_MARGIN_FRACTION)),
    )
    total_bytes = accounted_bytes + serialization_margin_bytes
    return MemoryEstimate(
        batch_size=batch_size,
        worst_case_unique_realizations=unique_realizations,
        input_bytes=input_bytes,
        output_bytes=output_bytes,
        scratch_bytes=scratch_bytes,
        serialization_margin_bytes=serialization_margin_bytes,
        total_bytes=total_bytes,
    )


def validate_experiment_id(experiment_id: str) -> str:
    if not isinstance(experiment_id, str) or not _EXPERIMENT_ID_PATTERN.fullmatch(experiment_id):
        raise ValueError(
            "experiment_id deve começar com caractere alfanumérico e conter somente "
            "letras ASCII, números, ponto, sublinhado ou hífen"
        )
    return experiment_id


@dataclass(frozen=True)
class ConfigurationKey:
    regime: str
    tax_rate: float

    def __post_init__(self) -> None:
        if self.regime not in REGIMES:
            raise ValueError(f"regime inválido: {self.regime!r}")
        if self.regime == "none" and self.tax_rate != 0.0:
            raise ValueError("a configuração none deve usar tax_rate=0.0")
        if self.regime != "none" and self.tax_rate not in TAX_GRID:
            raise ValueError(f"alíquota fora da grade canônica: {self.tax_rate}")

    @property
    def tag(self) -> str:
        return configuration_tag(self.regime, self.tax_rate)


def configuration_tag(regime: str, tax_rate: float) -> str:
    if regime not in REGIMES:
        raise ValueError(f"regime inválido: {regime!r}")
    if regime == "none":
        if float(tax_rate) != 0.0:
            raise ValueError("a configuração none deve usar tax_rate=0.0")
        return "none"
    if float(tax_rate) not in TAX_GRID:
        raise ValueError(f"alíquota fora da grade canônica: {tax_rate}")
    return f"{regime}_tau{float(tax_rate):g}"


@dataclass(frozen=True, order=True)
class ScenarioIdentity:
    """Stable identity of one realization/configuration scenario."""

    realization_id: int
    configuration_tag: str

    def __post_init__(self) -> None:
        if isinstance(self.realization_id, (bool, np.bool_)) or not isinstance(
            self.realization_id, Integral
        ):
            raise ValueError("realization_id deve ser um inteiro não booleano")
        if self.realization_id < 0:
            raise ValueError("realization_id deve ser >= 0")
        if not isinstance(self.configuration_tag, str) or not _EXPERIMENT_ID_PATTERN.fullmatch(
            self.configuration_tag
        ):
            raise ValueError(
                "configuration_tag deve começar com caractere alfanumérico e conter somente "
                "letras ASCII, números, ponto, sublinhado ou hífen"
            )
        if not isinstance(self.realization_id, int):
            object.__setattr__(self, "realization_id", int(self.realization_id))


@dataclass(frozen=True)
class ScenarioWorkItem:
    """Canonical work item and its exclusive final artifact path."""

    identity: ScenarioIdentity
    key: ConfigurationKey
    output_path: Path
    common_hash: str

    def __post_init__(self) -> None:
        if not isinstance(self.identity, ScenarioIdentity):
            raise TypeError("identity deve ser uma ScenarioIdentity")
        if not isinstance(self.key, ConfigurationKey):
            raise TypeError("key deve ser uma ConfigurationKey")
        if self.identity.configuration_tag != self.key.tag:
            raise ValueError("identity e key devem usar a mesma configuration_tag")
        if not isinstance(self.output_path, Path):
            object.__setattr__(self, "output_path", Path(self.output_path))
        if not isinstance(self.common_hash, str) or not self.common_hash:
            raise ValueError("common_hash deve ser uma string não vazia")


def validate_scenario_identities(
    identities: Iterable[ScenarioIdentity],
) -> tuple[ScenarioIdentity, ...]:
    """Validate uniqueness while preserving the supplied canonical order."""
    normalized = tuple(identities)
    if not all(isinstance(identity, ScenarioIdentity) for identity in normalized):
        raise TypeError("a grade deve conter somente ScenarioIdentity")
    seen: set[ScenarioIdentity] = set()
    duplicates: list[ScenarioIdentity] = []
    for identity in normalized:
        if identity in seen:
            duplicates.append(identity)
        seen.add(identity)
    if duplicates:
        duplicate_text = ", ".join(
            f"({item.realization_id}, {item.configuration_tag!r})" for item in duplicates
        )
        raise ValueError(f"identidades de cenário duplicadas: {duplicate_text}")
    return normalized


def build_scenario_grid(config: "ExperimentConfig") -> tuple[ScenarioIdentity, ...]:
    """Build the product grid in realization/configuration canonical order."""
    if not isinstance(config, ExperimentConfig):
        raise TypeError("config deve ser uma ExperimentConfig")
    identities = tuple(
        ScenarioIdentity(realization_id, key.tag)
        for realization_id in range(config.n_realizations)
        for key in config.configurations
    )
    return validate_scenario_identities(identities)


def validate_scenario_grid(config: "ExperimentConfig") -> tuple[ScenarioIdentity, ...]:
    """Return the validated canonical scenario grid for an experiment."""
    return build_scenario_grid(config)


def scenario_output_path(
    experiment_dir: Path | str,
    identity: ScenarioIdentity,
) -> Path:
    """Return the final NPZ path assigned exclusively to a scenario."""
    if not isinstance(identity, ScenarioIdentity):
        raise TypeError("identity deve ser uma ScenarioIdentity")
    return (
        Path(experiment_dir)
        / "raw"
        / f"realization_{identity.realization_id:03d}"
        / f"{identity.configuration_tag}.npz"
    )


def build_configurations(tax_rates: tuple[float, ...] = TAX_GRID) -> tuple[ConfigurationKey, ...]:
    if tuple(tax_rates) != TAX_GRID:
        raise ValueError(f"tax_rates deve ser exatamente {TAX_GRID}")
    return (
        ConfigurationKey("none", 0.0),
        *(ConfigurationKey("wealth", rate) for rate in tax_rates),
        *(ConfigurationKey("transaction", rate) for rate in tax_rates),
    )


def filter_configurations_by_regime(
    configurations: Iterable[ConfigurationKey],
    regime: str | None,
) -> tuple[ConfigurationKey, ...]:
    """Subsequência com ``.regime == regime``, preservando a ordem canônica.

    ``regime=None`` devolve a sequência completa.
    """
    keys = tuple(configurations)
    if regime is None:
        return keys
    return tuple(key for key in keys if key.regime == regime)


_PROTOCOL_ENVELOPE_KEYS = frozenset({"schema_version", "protocol_sha256"})
_DERIVED_KEYS = frozenset({
    "configuration_tags",
    "stability_status_by_configuration",
    "required_snapshot_steps",
    "temporal_parameters_provisional",
})


@dataclass(frozen=True)
class ExperimentConfig:
    experiment_id: str = "main"
    results_root: str = "Results/experiments"
    n_realizations: int = 10
    n_agents: int = 10000
    n_steps: int = 2000
    initial_wealth: float = 1.0
    snapshot_interval: int = 10
    base_seed: int = 2025
    transient_start: int = 1000
    analysis_end: int = 2000
    mobility_delta: int = 500
    tax_rates: tuple[float, ...] = TAX_GRID
    conservation_tolerance: float = 1e-12
    nonnegative_tolerance: float = 1e-12
    cash_tolerance: float = 1e-12
    stability_status: str = "not_assessed"
    interpretation: str = "finite_time"
    regime: str | None = None

    def __post_init__(self) -> None:
        validate_experiment_id(self.experiment_id)
        if self.regime is not None and (
            not isinstance(self.regime, str) or self.regime not in REGIMES
        ):
            raise ValueError(
                f"regime deve ser um de {REGIMES} ou None, recebido: {self.regime!r}"
            )
        if self.n_realizations < 2:
            raise ValueError("n_realizations deve ser >= 2")
        if self.n_agents < 2 or self.n_agents % 5 != 0:
            raise ValueError("n_agents deve ser >= 2 e divisível por 5")
        if self.n_steps < 1:
            raise ValueError("n_steps deve ser >= 1")
        if self.snapshot_interval < 1:
            raise ValueError("snapshot_interval deve ser >= 1")
        if self.initial_wealth <= 0.0:
            raise ValueError("initial_wealth deve ser positivo")
        if tuple(self.tax_rates) != TAX_GRID:
            raise ValueError(f"tax_rates deve ser exatamente {TAX_GRID}")
        if not 1 <= self.transient_start < self.analysis_end <= self.n_steps:
            raise ValueError("exigir 1 <= transient_start < analysis_end <= n_steps")
        if self.mobility_delta <= 0:
            raise ValueError("mobility_delta deve ser positivo")
        if self.transient_start + self.mobility_delta > self.analysis_end:
            raise ValueError("transient_start + mobility_delta deve ser <= analysis_end")
        if min(self.conservation_tolerance, self.nonnegative_tolerance, self.cash_tolerance) < 0.0:
            raise ValueError("tolerâncias devem ser não negativas")
        if self.stability_status != "not_assessed" or self.interpretation != "finite_time":
            raise ValueError("esta fase exige status not_assessed e interpretação finite_time")

    @property
    def configurations(self) -> tuple[ConfigurationKey, ...]:
        return filter_configurations_by_regime(
            build_configurations(self.tax_rates), self.regime
        )

    @property
    def experiment_dir(self) -> Path:
        return regime_flow_directory(Path(self.results_root) / self.experiment_id, self.regime)

    @property
    def required_snapshot_steps(self) -> tuple[int, ...]:
        return tuple(sorted({
            0,
            self.transient_start,
            self.transient_start + self.mobility_delta,
            self.analysis_end,
            self.n_steps,
        }))

    def simulation_config(self, key: ConfigurationKey) -> SimulationConfig:
        return SimulationConfig(
            n_agents=self.n_agents,
            n_steps=self.n_steps,
            initial_wealth=self.initial_wealth,
            seed=self.base_seed,
            snapshot_interval=self.snapshot_interval,
            regime=key.regime,
            tax_rate=key.tax_rate,
        )

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        if self.regime is None:
            del data["regime"]
        data["tax_rates"] = list(self.tax_rates)
        data["configuration_tags"] = [key.tag for key in self.configurations]
        data["stability_status_by_configuration"] = {
            key.tag: self.stability_status for key in self.configurations
        }
        data["required_snapshot_steps"] = list(self.required_snapshot_steps)
        data["temporal_parameters_provisional"] = True
        return data

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ExperimentConfig":
        if not isinstance(data, dict):
            raise ValueError("documento de protocolo deve ser um objeto")
        field_names = set(cls.__dataclass_fields__)
        required = (field_names - {"regime"}) | _DERIVED_KEYS
        allowed = field_names | _DERIVED_KEYS | _PROTOCOL_ENVELOPE_KEYS
        missing = sorted(required - set(data))
        if missing:
            raise ValueError("protocolo com campos ausentes: " + ", ".join(missing))
        unknown = sorted(set(data) - allowed)
        if unknown:
            raise ValueError("protocolo com campos desconhecidos: " + ", ".join(unknown))
        present_envelope = _PROTOCOL_ENVELOPE_KEYS & set(data)
        if present_envelope and present_envelope != _PROTOCOL_ENVELOPE_KEYS:
            absent = sorted(_PROTOCOL_ENVELOPE_KEYS - present_envelope)
            raise ValueError("protocolo com campos ausentes: " + ", ".join(absent))
        fields = {name: data[name] for name in field_names if name in data}
        fields["tax_rates"] = tuple(float(value) for value in fields["tax_rates"])
        fields.setdefault("regime", None)
        return cls(**fields)


def protocol_document(config: ExperimentConfig) -> dict[str, Any]:
    fields = config.to_dict()
    return {
        "schema_version": SCHEMA_VERSION,
        "protocol_sha256": json_sha256(fields),
        **fields,
    }
