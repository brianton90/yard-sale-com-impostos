import time
from collections import Counter
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import numpy as np

from experiments.configuration import (
    ExecutionConfig,
    ExperimentConfig,
    ScenarioIdentity,
    ScenarioWorkItem,
    scenario_output_path,
)
from experiments.manifest import ManifestManager
from experiments.pilot_configuration import (
    PILOT_SCHEMA_VERSION,
    PilotConfig,
    StabilityMargins,
    protocol_document,
    stability_margins_document,
    stability_margins_from_document,
    validate_pilot_protocol_document,
)
from experiments.numba_kernel import (
    BatchOutputs,
    execute_numba_batch,
    status_message,
    warm_numba_kernels,
)
from experiments.pilot_memory import plan_pilot_memory
from experiments.pilot_validation import (
    PilotScenarioOutputView,
    common_metadata,
    load_and_validate_common,
    validate_pilot_scenario_output,
    validate_result_file,
)
from experiments.randomization import (
    CommonInput,
    SimulationRandomness,
    common_randomness_sha256,
    generate_realization_randomness,
    pack_common_inputs,
)
from experiments.scheduler import BoundedScenarioScheduler
from experiments.storage import (
    DirectoryLease,
    atomic_write_json,
    atomic_write_npz,
    create_staged_npz,
    publish_staged_npz,
    read_json,
)

# Not used operationally: the pilot runs on the Numba batch kernel. The name is
# kept as the equivalence oracle's patch point for the resumption tests.
from simulation.engine import run_simulation  # noqa: F401


@dataclass(frozen=True)
class PilotScenarioFailure:
    realization_id: int
    configuration_tag: str
    stage: str
    cause: str

    def __post_init__(self) -> None:
        if isinstance(self.realization_id, bool) or not isinstance(self.realization_id, int):
            raise TypeError("realization_id deve ser um inteiro")
        if self.realization_id < 0:
            raise ValueError("realization_id deve ser não negativo")
        for name in ("configuration_tag", "stage", "cause"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{name} deve ser uma string não vazia")


@dataclass(frozen=True)
class PilotRunSummary:
    completed: int
    skipped: int
    total: int
    pilot_dir: Path
    simulation_seconds: float
    failed: int = 0
    slots: int = 1
    threads_numba: int = 1
    failures: tuple[PilotScenarioFailure, ...] = ()
    memory_estimate_bytes: int | None = None
    memory_budget_bytes: int = 0
    memory_available_bytes: int | None = None

    def __post_init__(self) -> None:
        counts = (
            self.completed, self.skipped, self.total, self.failed,
            self.slots, self.threads_numba, self.memory_budget_bytes,
        )
        for optional in (self.memory_estimate_bytes, self.memory_available_bytes):
            if optional is not None and (
                isinstance(optional, bool) or not isinstance(optional, int) or optional < 0
            ):
                raise ValueError("campos de memória do resumo devem ser inteiros não negativos ou None")
        if any(isinstance(value, bool) or not isinstance(value, int) for value in counts):
            raise TypeError("as contagens do resumo devem ser inteiros")
        if any(value < 0 for value in counts):
            raise ValueError("as contagens do resumo devem ser não negativas")
        if self.completed + self.skipped + self.failed != self.total:
            raise ValueError("completed + skipped + failed deve ser igual a total")
        if not isinstance(self.pilot_dir, Path):
            object.__setattr__(self, "pilot_dir", Path(self.pilot_dir))
        normalized = tuple(self.failures)
        if not all(isinstance(failure, PilotScenarioFailure) for failure in normalized):
            raise TypeError("failures deve conter PilotScenarioFailure")
        if len(normalized) != self.failed:
            raise ValueError("failures deve conter uma entrada para cada cenário failed")
        keys = [(f.realization_id, f.configuration_tag) for f in normalized]
        if len(set(keys)) != len(keys):
            raise ValueError("failures não pode repetir cenários")
        if [k[0] for k in keys] != sorted(k[0] for k in keys):
            raise ValueError("failures deve estar em ordem canônica")
        object.__setattr__(self, "failures", normalized)


def _initial_manifest(config: PilotConfig, protocol_sha256: str, margins_sha256: str) -> dict[str, Any]:
    return {
        "schema_version": PILOT_SCHEMA_VERSION,
        "protocol_sha256": protocol_sha256,
        "stability_margins_sha256": margins_sha256,
        "realizations": {
            f"{realization_id:03d}": {
                "common_randomness_sha256": None,
                "configurations": {
                    key.tag: {"status": "pending"} for key in config.configurations
                },
            }
            for realization_id in range(config.n_realizations)
        },
    }


def _prepare_pilot(
    config: PilotConfig,
    margins: StabilityMargins,
) -> tuple[Path, dict[str, Any], dict[str, Any]]:
    pilot_dir = config.pilot_dir
    protocol_path = pilot_dir / "protocol.json"
    margins_path = pilot_dir / "stability_margins.json"
    manifest_path = pilot_dir / "manifest.json"
    expected_protocol = protocol_document(config, margins)
    expected_margins = stability_margins_document(margins)

    if protocol_path.exists():
        try:
            validate_pilot_protocol_document(read_json(protocol_path), config, margins)
        except ValueError as error:
            raise ValueError(f"protocolo incompatível em {pilot_dir}; use outro pilot_id") from error
    else:
        pilot_dir.mkdir(parents=True, exist_ok=True)
        atomic_write_json(protocol_path, expected_protocol)

    if margins_path.exists():
        try:
            persisted_margins = stability_margins_from_document(read_json(margins_path))
        except ValueError as error:
            raise ValueError(f"margens de estabilidade incompatíveis em {pilot_dir}") from error
        if persisted_margins != margins:
            raise ValueError(f"margens de estabilidade incompatíveis em {pilot_dir}")
    else:
        atomic_write_json(margins_path, expected_margins)

    if manifest_path.exists():
        manifest = read_json(manifest_path)
        if (
            manifest.get("schema_version") != PILOT_SCHEMA_VERSION
            or manifest.get("protocol_sha256") != expected_protocol["protocol_sha256"]
            or manifest.get("stability_margins_sha256") != expected_margins["margins_sha256"]
        ):
            raise ValueError("manifesto incompatível com o protocolo do piloto")
    else:
        manifest = _initial_manifest(
            config,
            expected_protocol["protocol_sha256"],
            expected_margins["margins_sha256"],
        )
        atomic_write_json(manifest_path, manifest)
    return pilot_dir, expected_protocol, manifest


def _pilot_scenario_grid(config: PilotConfig) -> tuple[ScenarioIdentity, ...]:
    """Canonical pilot grid: realization-major, configuration order."""
    return tuple(
        ScenarioIdentity(realization_id, key.tag)
        for realization_id in range(config.n_realizations)
        for key in config.configurations
    )


def _pilot_output_path(config: PilotConfig, identity: ScenarioIdentity) -> Path:
    return scenario_output_path(config.pilot_dir, identity)


def _pilot_work_items(
    config: PilotConfig,
    common_hashes: Mapping[int, str],
) -> tuple[ScenarioWorkItem, ...]:
    """Work items in canonical order for realizations with a known common hash."""
    keys = {key.tag: key for key in config.configurations}
    return tuple(
        ScenarioWorkItem(
            identity=identity,
            key=keys[identity.configuration_tag],
            output_path=_pilot_output_path(config, identity),
            common_hash=common_hashes[identity.realization_id],
        )
        for identity in _pilot_scenario_grid(config)
        if identity.realization_id in common_hashes
    )


def _manifest_config(config: PilotConfig) -> ExperimentConfig:
    """Adapter exposing the pilot grid to ``ManifestManager``.

    The manager only reads ``n_realizations`` and ``configurations``; the other
    fields are valid placeholders that satisfy ``ExperimentConfig`` validation.
    """
    return ExperimentConfig(
        experiment_id=config.pilot_id,
        results_root=config.results_root,
        n_realizations=config.n_realizations,
        n_agents=10,
        n_steps=config.n_steps,
        transient_start=1,
        analysis_end=config.n_steps,
        mobility_delta=1,
        tax_rates=config.tax_rates,
    )


def _pilot_final_validator(
    config: PilotConfig,
    protocol_sha256: str,
    margins_sha256: str,
) -> Callable[[Path, ScenarioWorkItem], None]:
    def validate(path: Path, item: ScenarioWorkItem) -> None:
        # The returned arrays are dropped as soon as this function returns.
        validate_result_file(
            path, config, item.identity.realization_id, item.key,
            protocol_sha256, margins_sha256, item.common_hash,
        )

    return validate


def _pilot_manifest_manager(
    config: PilotConfig,
    protocol_sha256: str,
    margins_sha256: str,
) -> ManifestManager:
    """Manager over the manifest prepared by ``_prepare_pilot`` (never rewrites it)."""
    return ManifestManager(
        config.pilot_dir / "manifest.json",
        _manifest_config(config),
        protocol_sha256,
        final_validator=_pilot_final_validator(config, protocol_sha256, margins_sha256),
        extra_top_level={"stability_margins_sha256": margins_sha256},
        extra_completed_fields=lambda item: {"stability_margins_sha256": margins_sha256},
    )


def _set_pilot_entry(
    manifest_path: Path,
    manifest: dict[str, Any],
    identity: ScenarioIdentity,
    **values: Any,
) -> None:
    entry = manifest["realizations"][f"{identity.realization_id:03d}"]["configurations"][
        identity.configuration_tag
    ]
    entry.clear()
    entry.update(values)
    atomic_write_json(manifest_path, manifest)


def _mark_pilot_failed(
    manifest_path: Path,
    manifest: dict[str, Any],
    identity: ScenarioIdentity,
    stage: str,
    error: str,
) -> None:
    _set_pilot_entry(
        manifest_path, manifest, identity,
        status="failed", stage=stage, error=str(error).strip() or "falha sem descrição",
    )


def _classify_pilot_resumption(
    *,
    config: PilotConfig,
    protocol_sha256: str,
    margins_sha256: str,
    manifest_manager: ManifestManager,
    common_hashes: Mapping[int, str],
) -> tuple[list[ScenarioWorkItem], int, list[ScenarioIdentity]]:
    """Classify pilot finals and manifest states in canonical order.

    Returns ``(executable, skipped, failures)``. Exactly one final artifact is
    validated at a time (arrays are released on return from the validator).
    Staged temporaries are ignored because only canonical final paths are
    inspected. Compatible protocol, margins and manifest are never rewritten;
    only entries that change state are persisted.
    """
    manifest_path = manifest_manager.manifest_path
    validator = _pilot_final_validator(config, protocol_sha256, margins_sha256)
    keys = {key.tag: key for key in config.configurations}
    executable: list[ScenarioWorkItem] = []
    skipped = 0
    failures: list[ScenarioIdentity] = []

    for identity in _pilot_scenario_grid(config):
        manifest = manifest_manager.load()
        entry = manifest["realizations"][f"{identity.realization_id:03d}"]["configurations"][
            identity.configuration_tag
        ]
        status = entry["status"]
        output_path = _pilot_output_path(config, identity)
        relative_file = output_path.relative_to(config.pilot_dir).as_posix()
        common_hash = common_hashes.get(identity.realization_id)

        if common_hash is None:
            # Invalid common input blocks only unfinished dependents; a valid
            # completed final stays reusable and counts as skipped.
            if status == "completed" and output_path.exists():
                recorded = entry.get("common_randomness_sha256")
                try:
                    if not isinstance(recorded, str) or not recorded:
                        raise ValueError("hash comum ausente no estado completed")
                    if entry.get("stability_margins_sha256") != margins_sha256:
                        raise ValueError("margens incompatíveis no estado completed")
                    validator(output_path, ScenarioWorkItem(
                        identity, keys[identity.configuration_tag], output_path, recorded,
                    ))
                except Exception as error:
                    _mark_pilot_failed(manifest_path, manifest, identity, "validation", str(error))
                    failures.append(identity)
                else:
                    skipped += 1
            continue

        item = ScenarioWorkItem(
            identity=identity,
            key=keys[identity.configuration_tag],
            output_path=output_path,
            common_hash=common_hash,
        )

        if status == "completed" and output_path.exists():
            try:
                if entry.get("file") != relative_file:
                    raise ValueError("caminho incompatível no estado completed")
                if entry.get("protocol_sha256") != protocol_sha256:
                    raise ValueError("protocolo incompatível no estado completed")
                if entry.get("stability_margins_sha256") != margins_sha256:
                    raise ValueError("margens incompatíveis no estado completed")
                if entry.get("common_randomness_sha256") != common_hash:
                    raise ValueError("hash comum incompatível no estado completed")
                validator(output_path, item)
            except Exception as error:
                _mark_pilot_failed(manifest_path, manifest, identity, "validation", str(error))
                failures.append(identity)
            else:
                skipped += 1
            continue

        if status == "running" and output_path.exists():
            try:
                validator(output_path, item)
                manifest_manager.recover_completed(item, relative_file)
            except Exception as error:
                _mark_pilot_failed(manifest_path, manifest, identity, "validation", str(error))
                failures.append(identity)
            else:
                skipped += 1
            continue

        if output_path.exists():
            _mark_pilot_failed(
                manifest_path, manifest, identity, "resumption",
                "artefato final existente sem estado running ou completed válido",
            )
            failures.append(identity)
            continue

        if status == "completed":
            _set_pilot_entry(manifest_path, manifest, identity, status="pending")
        executable.append(item)

    return executable, skipped, failures


def _write_common(
    path: Path,
    randomness: SimulationRandomness,
    tiebreak: np.ndarray,
    realization_id: int,
    protocol_sha256: str,
    common_hash: str,
) -> None:
    atomic_write_npz(
        path,
        aversion=randomness.aversion,
        pairs=randomness.pairs,
        first_agent_wins=randomness.first_agent_wins,
        mobility_tiebreak=tiebreak,
        realization_id=np.array(realization_id, dtype=np.int64),
        protocol_sha256=np.array(protocol_sha256),
        common_randomness_sha256=np.array(common_hash),
    )


def _preserve_or_fail_pilot_for_invalid_common(
    *,
    config: PilotConfig,
    manifest_path: Path,
    manifest: dict[str, Any],
    realization_id: int,
    protocol_sha256: str,
    margins_sha256: str,
    error: str,
) -> list[ScenarioIdentity]:
    """Fail only incomplete dependents of an invalid common input.

    Valid completed finals are preserved; invalid ones are failed with stage
    ``preparation`` (pilot counterpart of ``runner._preserve_or_fail_for_invalid_common``).
    """
    failures: list[ScenarioIdentity] = []
    realization = manifest["realizations"][f"{realization_id:03d}"]
    for key in config.configurations:
        identity = ScenarioIdentity(realization_id, key.tag)
        entry = realization["configurations"][key.tag]
        output_path = _pilot_output_path(config, identity)
        diagnostic = error
        if entry.get("status") == "completed" and output_path.exists():
            recorded = entry.get("common_randomness_sha256")
            try:
                if not isinstance(recorded, str) or not recorded:
                    raise ValueError("hash comum ausente no estado completed")
                if entry.get("stability_margins_sha256") != margins_sha256:
                    raise ValueError("margens incompatíveis no estado completed")
                validate_result_file(
                    output_path, config, realization_id, key, protocol_sha256,
                    margins_sha256, recorded,
                )
            except Exception as validation_error:
                diagnostic = f"{error}; artefato completed inválido: {validation_error}"
            else:
                continue
        _mark_pilot_failed(manifest_path, manifest, identity, "preparation", diagnostic)
        failures.append(identity)
    return failures


class PilotCommonInputCache:
    """Bounded cache of validated common inputs, loaded one realization at a time.

    ``ensure`` first evicts every realization that is neither needed by the next
    batch nor in flight, then loads/generates the missing ones sequentially, so
    residents never exceed ``max_unique_realizations`` (the generation path holds
    at most one extra transient copy, released before the validating reload).
    A realization that fails is remembered, never retried, and only its
    incomplete dependents are failed with stage ``preparation``.
    """

    def __init__(
        self,
        config: PilotConfig,
        protocol_sha256: str,
        margins_sha256: str,
        manifest_manager: ManifestManager,
        max_unique_realizations: int,
    ) -> None:
        if (
            isinstance(max_unique_realizations, bool)
            or not isinstance(max_unique_realizations, int)
            or max_unique_realizations < 1
        ):
            raise ValueError("max_unique_realizations deve ser inteiro >= 1")
        self._config = config
        self._protocol_sha256 = protocol_sha256
        self._margins_sha256 = margins_sha256
        self._manager = manager = manifest_manager
        self._manifest_path = manager.manifest_path
        self._max_unique = max_unique_realizations
        self._loaded: dict[int, CommonInput] = {}
        self._failed: dict[int, str] = {}
        self._seeds: list[np.random.SeedSequence] | None = None

    @property
    def loaded(self) -> Mapping[int, CommonInput]:
        """Resident inputs, usable directly as ``pack_common_inputs`` ``loaded``."""
        return self._loaded

    @property
    def failed(self) -> Mapping[int, str]:
        return self._failed

    def evict_except(self, keep: Iterable[int]) -> None:
        keep_set = set(keep)
        for realization_id in [rid for rid in self._loaded if rid not in keep_set]:
            del self._loaded[realization_id]

    def ensure(
        self,
        next_batch_realizations: Iterable[int],
        in_flight_realizations: Iterable[int] = (),
    ) -> list[ScenarioIdentity]:
        """Make the next batch's common inputs resident; return new failures."""
        needed = sorted(set(next_batch_realizations))
        protected = set(in_flight_realizations) | set(needed)
        self.evict_except(protected)
        failures: list[ScenarioIdentity] = []
        for realization_id in needed:
            if realization_id in self._loaded or realization_id in self._failed:
                continue
            if len(self._loaded) >= self._max_unique:
                raise RuntimeError(
                    "limite de realizações distintas excedido no cache de entradas comuns"
                )
            try:
                self._loaded[realization_id] = self._load_one(realization_id)
            except Exception as error:
                diagnostic = str(error) or "falha ao preparar entrada comum"
                self._failed[realization_id] = diagnostic
                failures.extend(self._fail_realization(realization_id, diagnostic))
        return failures

    def _realization_seed(self, realization_id: int) -> np.random.SeedSequence:
        if self._seeds is None:
            self._seeds = np.random.SeedSequence(self._config.base_seed).spawn(
                self._config.n_realizations
            )
        return self._seeds[realization_id]

    def _load_one(self, realization_id: int) -> CommonInput:
        config = self._config
        realization_name = f"{realization_id:03d}"
        common_path = (
            config.pilot_dir / "raw" / f"realization_{realization_name}" / "common_inputs.npz"
        )
        if not common_path.exists():
            randomness, tiebreak = generate_realization_randomness(
                self._realization_seed(realization_id), config.n_agents, config.n_steps
            )
            generated_hash = common_randomness_sha256(
                randomness, tiebreak, common_metadata(config, realization_id)
            )
            _write_common(
                common_path, randomness, tiebreak, realization_id,
                self._protocol_sha256, generated_hash,
            )
            # Release the generated copy before the validating reload.
            del randomness, tiebreak
        randomness, tiebreak, common_hash = load_and_validate_common(
            common_path, config, realization_id, self._protocol_sha256
        )
        manifest = self._manager.load()
        realization_manifest = manifest["realizations"][realization_name]
        recorded = realization_manifest.get("common_randomness_sha256")
        if recorded not in (None, common_hash):
            raise ValueError("hash comum incompatível com o manifesto")
        if recorded is None:
            realization_manifest["common_randomness_sha256"] = common_hash
            atomic_write_json(self._manifest_path, manifest)
        return CommonInput(randomness, tiebreak, common_hash)

    def _fail_realization(self, realization_id: int, error: str) -> list[ScenarioIdentity]:
        return _preserve_or_fail_pilot_for_invalid_common(
            config=self._config,
            manifest_path=self._manifest_path,
            manifest=self._manager.load(),
            realization_id=realization_id,
            protocol_sha256=self._protocol_sha256,
            margins_sha256=self._margins_sha256,
            error=f"realização {realization_id:03d}: {error}",
        )


class _FinalizationError(RuntimeError):
    """Wrap a scenario finalization failure with its observable pipeline stage."""

    def __init__(self, stage: str, cause: BaseException) -> None:
        self.stage = stage
        self.cause = cause
        super().__init__(str(cause) or "falha sem descrição")


def _pilot_snapshot_steps(config: PilotConfig) -> np.ndarray:
    """Snapshot union: ``range(0, 2T+1, interval)`` plus the required steps."""
    return np.array(
        sorted(
            set(range(0, config.n_steps + 1, config.snapshot_interval))
            | set(config.required_snapshot_steps)
            | {0, config.n_steps}
        ),
        dtype=np.int64,
    )


def _pilot_result_arrays(
    outputs: BatchOutputs,
    row: int,
    item: ScenarioWorkItem,
    config: PilotConfig,
    protocol_sha256: str,
    margins_sha256: str,
    duration_seconds: float,
) -> dict[str, np.ndarray]:
    """Project one kernel row onto the persisted pilot result schema."""
    return {
        "series_steps": np.arange(1, config.n_steps + 1, dtype=np.int64),
        "gini": outputs.gini[row].copy(),
        "max_share": outputs.max_share[row].copy(),
        "volume": outputs.volume[row].copy(),
        "revenue": outputs.revenue[row].copy(),
        "history_steps": _pilot_snapshot_steps(config),
        "history_wealth": outputs.history_wealth[row].copy(),
        "final_wealth": outputs.final_wealth[row].copy(),
        "final_cash": np.array(outputs.final_cash[row], dtype=np.float64),
        "final_total_wealth": np.array(outputs.final_total_wealth[row], dtype=np.float64),
        "final_mean_wealth": np.array(outputs.final_mean_wealth[row], dtype=np.float64),
        "final_median_wealth": np.array(outputs.final_median_wealth[row], dtype=np.float64),
        "final_min_wealth": np.array(outputs.final_min_wealth[row], dtype=np.float64),
        "final_max_wealth": np.array(outputs.final_max_wealth[row], dtype=np.float64),
        "final_gini": np.array(outputs.final_gini[row], dtype=np.float64),
        "final_max_share": np.array(outputs.final_max_share[row], dtype=np.float64),
        "max_conservation_error": np.array(outputs.max_conservation_error[row], dtype=np.float64),
        "min_wealth_observed": np.array(outputs.min_wealth_observed[row], dtype=np.float64),
        "max_cash": np.array(outputs.max_cash[row], dtype=np.float64),
        "duration_seconds": np.array(duration_seconds, dtype=np.float64),
        "realization_id": np.array(item.identity.realization_id, dtype=np.int64),
        "configuration_tag": np.array(item.key.tag),
        "regime": np.array(item.key.regime),
        "tax_rate": np.array(item.key.tax_rate, dtype=np.float64),
        "protocol_sha256": np.array(protocol_sha256),
        "stability_margins_sha256": np.array(margins_sha256),
        "common_randomness_sha256": np.array(item.common_hash),
    }


def _finalize_pilot_batch_row(
    outputs: BatchOutputs,
    row: int,
    item: ScenarioWorkItem,
    config: PilotConfig,
    protocol_sha256: str,
    margins_sha256: str,
    manifest_manager: ManifestManager,
    duration_seconds: float,
) -> None:
    """Validate in memory, stage, re-validate, publish and complete one row.

    Only this row's projected arrays are alive (one result at a time).
    """
    status = int(outputs.status_code[row])
    if status != 0:
        raise _FinalizationError("simulation", ValueError(status_message(status)))

    arrays = _pilot_result_arrays(
        outputs, row, item, config, protocol_sha256, margins_sha256, duration_seconds
    )
    try:
        validate_pilot_scenario_output(
            PilotScenarioOutputView.from_mapping(arrays),
            config, item.identity.realization_id, item.key,
            protocol_sha256, margins_sha256, item.common_hash,
        ).raise_if_invalid()
    except Exception as error:
        raise _FinalizationError("validation", error) from error

    try:
        staged_path = create_staged_npz(item.output_path, **arrays)
    except Exception as error:
        raise _FinalizationError("write", error) from error
    del arrays

    try:
        validate_result_file(
            staged_path, config, item.identity.realization_id, item.key,
            protocol_sha256, margins_sha256, item.common_hash,
        )
    except Exception as error:
        raise _FinalizationError("validation", error) from error
    try:
        publish_staged_npz(staged_path, item.output_path)
    except Exception as error:
        raise _FinalizationError("publication", error) from error
    try:
        manifest_manager.complete(
            item, item.output_path.relative_to(config.pilot_dir).as_posix()
        )
    except Exception as error:
        raise _FinalizationError("publication", error) from error


def _record_pilot_failure(
    manifest_manager: ManifestManager,
    item: ScenarioWorkItem,
    stage: str,
    cause: object,
) -> None:
    """Persist one terminal failure without interrupting independent scenarios."""
    diagnostic = str(cause).strip() or "falha sem descrição"
    try:
        manifest_manager.fail(item, stage, diagnostic)
    except Exception as persistence_error:
        try:
            _mark_pilot_failed(
                manifest_manager.manifest_path,
                manifest_manager.load(),
                item.identity,
                stage,
                f"{diagnostic}; falha ao registrar estado: {persistence_error}",
            )
        except Exception:
            return


def _collect_pilot_failures(
    config: PilotConfig, manifest_manager: ManifestManager
) -> tuple[PilotScenarioFailure, ...]:
    """Failed manifest entries in canonical grid order; also closes non-terminal ones."""
    manifest = manifest_manager.load()
    failures: list[PilotScenarioFailure] = []
    for identity in _pilot_scenario_grid(config):
        entry = manifest["realizations"][f"{identity.realization_id:03d}"]["configurations"][
            identity.configuration_tag
        ]
        if entry.get("status") not in {"completed", "failed"}:
            _mark_pilot_failed(
                manifest_manager.manifest_path, manifest, identity,
                "execution", "cenário não alcançou estado terminal",
            )
            manifest = manifest_manager.load()
            entry = manifest["realizations"][f"{identity.realization_id:03d}"][
                "configurations"
            ][identity.configuration_tag]
        if entry.get("status") == "failed":
            failures.append(PilotScenarioFailure(
                identity.realization_id, identity.configuration_tag,
                str(entry.get("stage") or "execution"),
                str(entry.get("error") or "falha sem descrição"),
            ))
    return tuple(failures)


def _resolve_common_hashes(
    config: PilotConfig, cache: PilotCommonInputCache
) -> dict[int, str]:
    """Common hash of every realization, holding at most one input in memory.

    The scheduler's work items carry ``common_hash`` and resumption needs it,
    so hashes must be known before dispatch. Each realization is validated (or
    generated, when its ``common_inputs.npz`` is missing) through the bounded
    cache, its hash is read and the input is evicted before the next one is
    touched. Realizations whose input is invalid are absent from the result;
    the cache has already failed their incomplete dependents. The per-batch
    ``cache.ensure`` later reloads (and re-validates) only what a batch needs.
    """
    hashes: dict[int, str] = {}
    for realization_id in range(config.n_realizations):
        cache.ensure([realization_id])
        resident = cache.loaded.get(realization_id)
        if resident is not None:
            hashes[realization_id] = resident.common_hash
        cache.evict_except(())
    return hashes


def run_pilot(
    config: PilotConfig,
    margins: StabilityMargins,
    execution: ExecutionConfig = ExecutionConfig(),
) -> PilotRunSummary:
    """Run or resume a pilot with bounded, canonical batch execution.

    Order: validate inputs, memory plan (no disk effect; may raise
    ``ValueError``), Numba warm-up, directory lease, protocol/manifest
    preparation, common-hash resolution, resumption classification, then
    batch dispatch. Scenario failures are persisted in the manifest and
    counted in ``failed`` without aborting independent scenarios.
    """
    if not isinstance(config, PilotConfig):
        raise TypeError("config deve ser uma PilotConfig")
    if not isinstance(margins, StabilityMargins):
        raise TypeError("margins deve ser uma StabilityMargins")
    if not isinstance(execution, ExecutionConfig):
        raise TypeError("execution deve ser uma ExecutionConfig")
    plan = plan_pilot_memory(config, execution)
    compilation = warm_numba_kernels()
    lease = DirectoryLease.acquire(config.pilot_dir)
    scheduler: BoundedScenarioScheduler | None = None
    cache: PilotCommonInputCache | None = None
    try:
        pilot_dir, protocol, _ = _prepare_pilot(config, margins)
        protocol_sha256 = str(protocol["protocol_sha256"])
        margins_sha256 = margins.sha256
        manager = _pilot_manifest_manager(config, protocol_sha256, margins_sha256)
        cache = PilotCommonInputCache(
            config, protocol_sha256, margins_sha256, manager,
            plan.max_unique_realizations,
        )
        common_hashes = _resolve_common_hashes(config, cache)
        executable, skipped, _ = _classify_pilot_resumption(
            config=config,
            protocol_sha256=protocol_sha256,
            margins_sha256=margins_sha256,
            manifest_manager=manager,
            common_hashes=common_hashes,
        )
        scheduler = BoundedScenarioScheduler(
            executable, execution=execution,
            max_unique_realizations=plan.max_unique_realizations,
        )
        remaining = Counter(item.identity.realization_id for item in executable)
        snapshot_steps = _pilot_snapshot_steps(config)
        simulation_seconds = 0.0

        def run_rows(
            batch_items: tuple[ScenarioWorkItem, ...], workers: int
        ) -> tuple[BatchOutputs, float]:
            nonlocal simulation_seconds
            started = time.perf_counter()
            packed = pack_common_inputs(batch_items, cache.loaded)
            try:
                outputs = execute_numba_batch(
                    packed, workers,
                    initial_wealth=config.initial_wealth,
                    snapshot_steps=snapshot_steps,
                )
            finally:
                del packed
            duration = time.perf_counter() - started
            simulation_seconds += duration
            return outputs, duration

        while True:
            batch = scheduler.next_batch()
            if batch is None:
                break
            items = batch.items
            for item in items:
                remaining[item.identity.realization_id] -= 1
            try:
                cache.ensure({item.identity.realization_id for item in items})
            except Exception as error:
                for item in items:
                    try:
                        _record_pilot_failure(manager, item, "preparation", error)
                    finally:
                        scheduler.record_terminal(item)
                continue
            runnable: list[ScenarioWorkItem] = []
            for item in items:
                if item.identity.realization_id in cache.failed:
                    # The cache already persisted the failure for this dependent.
                    scheduler.record_terminal(item)
                else:
                    runnable.append(item)
            if not runnable:
                continue
            try:
                manager.mark_running(tuple(runnable))
            except Exception as error:
                # mark_running is atomic and reports only the first offending
                # item, so label the batch-level cause for each item's own record.
                for item in runnable:
                    try:
                        _record_pilot_failure(
                            manager, item, "preparation",
                            f"falha ao marcar o lote como running "
                            f"(cenário {item.identity.realization_id}/"
                            f"{item.identity.configuration_tag}): {error}",
                        )
                    finally:
                        scheduler.record_terminal(item)
                continue

            keep = {rid for rid, count in remaining.items() if count > 0}
            try:
                outputs, duration = run_rows(tuple(runnable), execution.max_workers)
            except Exception as batch_error:
                # Localize a batch-level failure with serial retries.
                for item in runnable:
                    try:
                        retry_outputs, retry_duration = run_rows((item,), 1)
                        _finalize_pilot_batch_row(
                            retry_outputs, 0, item, config, protocol_sha256,
                            margins_sha256, manager, retry_duration,
                        )
                    except _FinalizationError as error:
                        _record_pilot_failure(manager, item, error.stage, error)
                    except Exception as error:
                        _record_pilot_failure(
                            manager, item, "simulation",
                            f"falha no batch ({batch_error}); {error}",
                        )
                    finally:
                        scheduler.record_terminal(item)
                cache.evict_except(keep)
                continue

            # Physical memory: inputs are no longer needed once the kernel is
            # done; drop every realization without pending scenarios before
            # finalization writes anything.
            cache.evict_except(keep)
            for row, item in enumerate(runnable):
                try:
                    _finalize_pilot_batch_row(
                        outputs, row, item, config, protocol_sha256,
                        margins_sha256, manager, duration,
                    )
                except _FinalizationError as error:
                    _record_pilot_failure(manager, item, error.stage, error)
                except Exception as error:
                    _record_pilot_failure(manager, item, "validation", error)
                finally:
                    scheduler.record_terminal(item)
            del outputs

        failures = _collect_pilot_failures(config, manager)
        total = config.n_realizations * len(config.configurations)
        failed = len(failures)
        completed = total - skipped - failed
        if completed < 0:
            raise RuntimeError("contagens terminais inconsistentes no manifesto")
        if not scheduler.idle:
            raise RuntimeError("scheduler terminou com slots em flight")
        return PilotRunSummary(
            completed=completed,
            skipped=skipped,
            total=total,
            pilot_dir=pilot_dir,
            simulation_seconds=simulation_seconds,
            failed=failed,
            slots=execution.max_workers,
            threads_numba=compilation.threads_numba,
            failures=failures,
            memory_estimate_bytes=plan.estimate.total_bytes,
            memory_budget_bytes=plan.budget_bytes,
            memory_available_bytes=plan.available_bytes,
        )
    finally:
        try:
            if cache is not None:
                cache.evict_except(())
            if scheduler is not None:
                for identity in tuple(scheduler.in_flight):
                    scheduler.record_terminal(identity)
        finally:
            lease.release()
