from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
import time
from typing import Any, Callable

import numpy as np

from experiments.common_cache import BoundedCommonInputCache, resolve_common_hashes
from experiments.configuration import (
    SCHEMA_VERSION,
    ExecutionConfig,
    ExperimentConfig,
    ScenarioIdentity,
    ScenarioWorkItem,
    estimate_batch_memory,
    protocol_document,
    scenario_output_path,
    validate_scenario_grid,
)
from experiments.experiment_memory import ExperimentMemoryPlan, plan_experiment_memory
from experiments.manifest import ManifestManager
from experiments.numba_kernel import (
    BatchOutputs,
    execute_numba_batch,
    status_message,
    warm_numba_kernels,
)
from experiments.randomization import (
    CommonInput,
    SimulationRandomness,
    common_randomness_sha256,
    generate_realization_randomness,
    pack_common_inputs,
)
from experiments.regime_flow import protocol_mismatch_message
from experiments.scheduler import BoundedScenarioScheduler
from experiments.storage import (
    DirectoryLease,
    atomic_write_json,
    atomic_write_npz,
    create_staged_npz,
    publish_staged_npz,
    read_json,
)
from experiments.validation import (
    ScenarioOutputView,
    common_metadata,
    load_and_validate_common,
    validate_result_file,
    validate_scenario_output,
)
from simulation.engine import run_simulation  # noqa: F401


@dataclass(frozen=True)
class ScenarioFailure:
    """Canonical diagnostic for one scenario that reached ``failed``."""

    identity: ScenarioIdentity
    stage: str
    cause: str

    def __post_init__(self) -> None:
        if not isinstance(self.identity, ScenarioIdentity):
            raise TypeError("identity deve ser uma ScenarioIdentity")
        if not isinstance(self.stage, str) or not self.stage.strip():
            raise ValueError("stage deve ser uma string não vazia")
        if not isinstance(self.cause, str) or not self.cause.strip():
            raise ValueError("cause deve ser uma string não vazia")


@dataclass(frozen=True)
class RunSummary:
    completed: int
    skipped: int
    total: int
    experiment_dir: Path
    failed: int = 0
    failures: tuple[ScenarioFailure, ...] = ()
    regime: str | None = None

    def __post_init__(self) -> None:
        counts = (self.completed, self.skipped, self.total, self.failed)
        if any(isinstance(value, bool) or not isinstance(value, int) for value in counts):
            raise TypeError("as contagens do resumo devem ser inteiros")
        if any(value < 0 for value in counts):
            raise ValueError("as contagens do resumo devem ser não negativas")
        if self.completed + self.skipped + self.failed != self.total:
            raise ValueError("completed + skipped + failed deve ser igual a total")
        if not isinstance(self.experiment_dir, Path):
            object.__setattr__(self, "experiment_dir", Path(self.experiment_dir))
        normalized = tuple(self.failures)
        if not all(isinstance(failure, ScenarioFailure) for failure in normalized):
            raise TypeError("failures deve conter ScenarioFailure")
        if len(normalized) != self.failed:
            raise ValueError("failures deve conter uma entrada para cada cenário failed")
        object.__setattr__(self, "failures", normalized)



def _initial_manifest(config: ExperimentConfig, protocol_sha256: str) -> dict[str, Any]:
    return {
        "schema_version": SCHEMA_VERSION,
        "protocol_sha256": protocol_sha256,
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


def _prepare_experiment(config: ExperimentConfig) -> tuple[Path, dict[str, Any], dict[str, Any]]:
    """Prepare protocol and manifest after the caller has acquired the lease."""
    experiment_dir = config.experiment_dir
    protocol_path = experiment_dir / "protocol.json"
    manifest_path = experiment_dir / "manifest.json"
    expected_protocol = protocol_document(config)

    if protocol_path.exists():
        existing_protocol = read_json(protocol_path)
        if existing_protocol != expected_protocol:
            raise ValueError(
                protocol_mismatch_message(
                    experiment_dir, existing_protocol, expected_protocol, "experiment_id"
                )
            )
    else:
        experiment_dir.mkdir(parents=True, exist_ok=True)
        atomic_write_json(protocol_path, expected_protocol)

    if manifest_path.exists():
        manifest = read_json(manifest_path)
        if (
            manifest.get("schema_version") != SCHEMA_VERSION
            or manifest.get("protocol_sha256") != expected_protocol["protocol_sha256"]
        ):
            raise ValueError("manifesto incompatível com o protocolo")
    else:
        manifest = _initial_manifest(config, expected_protocol["protocol_sha256"])
        atomic_write_json(manifest_path, manifest)
    return experiment_dir, expected_protocol, manifest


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


class _FinalizationError(RuntimeError):
    """Wrap a scenario finalization failure with its observable pipeline stage."""

    def __init__(self, stage: str, cause: BaseException) -> None:
        self.stage = stage
        self.cause = cause
        super().__init__(str(cause) or "falha sem descrição")


def _expected_snapshot_steps(config: ExperimentConfig) -> np.ndarray:
    """Return the exact snapshot union required by the persisted schema."""
    return np.array(
        sorted(
            set(range(0, config.n_steps + 1, config.snapshot_interval))
            | set(config.required_snapshot_steps)
            | {0, config.n_steps}
        ),
        dtype=np.int64,
    )


def _batch_result_arrays(
    outputs: BatchOutputs,
    row: int,
    item: ScenarioWorkItem,
    config: ExperimentConfig,
    protocol_sha256: str,
    duration_seconds: float,
) -> dict[str, np.ndarray]:
    """Project one kernel row onto the persisted scientific result schema."""
    return {
        "series_steps": np.arange(1, config.n_steps + 1, dtype=np.int64),
        "gini": outputs.gini[row].copy(),
        "max_share": outputs.max_share[row].copy(),
        "volume": outputs.volume[row].copy(),
        "revenue": outputs.revenue[row].copy(),
        "history_steps": _expected_snapshot_steps(config),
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
        "common_randomness_sha256": np.array(item.common_hash),
    }


def _finalize_batch_row(
    outputs: BatchOutputs,
    row: int,
    item: ScenarioWorkItem,
    config: ExperimentConfig,
    experiment_dir: Path,
    protocol_sha256: str,
    manifest_manager: ManifestManager,
    duration_seconds: float,
) -> None:
    """Validate, stage, publish, and complete one row in canonical order."""
    status = int(outputs.status_code[row])
    if status != 0:
        raise _FinalizationError("simulation", ValueError(status_message(status)))

    arrays = _batch_result_arrays(
        outputs, row, item, config, protocol_sha256, duration_seconds
    )
    try:
        report = validate_scenario_output(
            ScenarioOutputView.from_mapping(arrays),
            config,
            item.identity.realization_id,
            item.key,
            protocol_sha256,
            item.common_hash,
        )
        report.raise_if_invalid()
    except Exception as error:
        raise _FinalizationError("validation", error) from error

    staged_path: Path | None = None
    try:
        try:
            staged_path = create_staged_npz(item.output_path, **arrays)
        except Exception as error:
            raise _FinalizationError("write", error) from error

        try:
            validate_result_file(
                staged_path,
                config,
                item.identity.realization_id,
                item.key,
                protocol_sha256,
                item.common_hash,
            )
        except Exception as error:
            raise _FinalizationError("validation", error) from error

        try:
            publish_staged_npz(staged_path, item.output_path)
            staged_path = None
        except Exception as error:
            raise _FinalizationError("publication", error) from error

        try:
            manifest_manager.complete(
                item, _relative_output_path(item, experiment_dir)
            )
        except Exception as error:
            raise _FinalizationError("publication", error) from error
    finally:
        # A failed staged file is intentionally retained for diagnosis. A
        # successfully published file has already been atomically renamed.
        pass


def _relative_output_path(item: ScenarioWorkItem, experiment_dir: Path) -> str:
    return scenario_output_path(experiment_dir, item.identity).relative_to(experiment_dir).as_posix()


def _set_manifest_entry(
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


def _mark_entry_failed(
    manifest_path: Path,
    manifest: dict[str, Any],
    identity: ScenarioIdentity,
    stage: str,
    error: str,
) -> None:
    _set_manifest_entry(
        manifest_path,
        manifest,
        identity,
        status="failed",
        stage=stage,
        error=str(error).strip() or "falha sem descrição",
    )


def _failure_from_entry(
    identity: ScenarioIdentity,
    entry: dict[str, Any],
) -> ScenarioFailure:
    """Convert a failed manifest entry into a non-empty diagnostic."""
    return ScenarioFailure(
        identity=identity,
        stage=str(entry.get("stage") or "execution"),
        cause=str(entry.get("error") or "falha sem descrição"),
    )


def _collect_failures(
    config: ExperimentConfig,
    manifest_manager: ManifestManager,
) -> tuple[ScenarioFailure, ...]:
    """Read failed entries in the exact canonical grid order."""
    manifest = manifest_manager.load()
    failures: list[ScenarioFailure] = []
    for identity in validate_scenario_grid(config):
        entry = manifest["realizations"][f"{identity.realization_id:03d}"][
            "configurations"
        ][identity.configuration_tag]
        if entry.get("status") == "failed":
            failures.append(_failure_from_entry(identity, entry))
    return tuple(failures)


def _record_failure(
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
        # A failed scenario must not leave its scheduler slot occupied. The
        # manifest manager normally succeeds; this fallback preserves the
        # diagnostic when a transient manager error occurs.
        try:
            manifest = manifest_manager.load()
            _mark_entry_failed(
                manifest_manager.manifest_path,
                manifest,
                item.identity,
                stage,
                f"{diagnostic}; falha ao registrar estado: {persistence_error}",
            )
        except Exception:
            # The caller still releases the scheduler slot in ``finally``.
            # The original cause remains the useful failure report if the
            # manifest itself cannot be written.
            return


def _final_validator(
    config: ExperimentConfig,
    protocol_sha256: str,
) -> Callable[[Path, ScenarioWorkItem], None]:
    def validate(path: Path, item: ScenarioWorkItem) -> None:
        validate_result_file(
            path,
            config,
            item.identity.realization_id,
            item.key,
            protocol_sha256,
            item.common_hash,
        )

    return validate


def _preserve_or_fail_for_invalid_common(
    *,
    config: ExperimentConfig,
    manifest_path: Path,
    manifest: dict[str, Any],
    experiment_dir: Path,
    realization_id: int,
    protocol_sha256: str,
    error: str,
) -> list[ScenarioIdentity]:
    """Block only incomplete dependents while preserving valid completed finals."""
    realization_name = f"{realization_id:03d}"
    failures: list[ScenarioIdentity] = []
    realization = manifest["realizations"][realization_name]
    for key in config.configurations:
        identity = ScenarioIdentity(realization_id, key.tag)
        entry = realization["configurations"][key.tag]
        output_path = scenario_output_path(experiment_dir, identity)

        if entry.get("status") == "completed" and output_path.exists():
            recorded_hash = entry.get("common_randomness_sha256")
            try:
                if not isinstance(recorded_hash, str) or not recorded_hash:
                    raise ValueError("hash comum ausente no estado completed")
                validate_result_file(
                    output_path,
                    config,
                    realization_id,
                    key,
                    protocol_sha256,
                    recorded_hash,
                )
            except Exception as validation_error:
                diagnostic = f"{error}; artefato completed inválido: {validation_error}"
                _mark_entry_failed(
                    manifest_path, manifest, identity, "preparation", diagnostic
                )
                failures.append(identity)
            continue

        diagnostic = error
        _mark_entry_failed(manifest_path, manifest, identity, "preparation", diagnostic)
        failures.append(identity)
    return failures


def _prepare_common_inputs(
    *,
    config: ExperimentConfig,
    experiment_dir: Path,
    protocol_sha256: str,
    manifest_manager: ManifestManager,
    manifest_path: Path,
    realization_seeds: list[np.random.SeedSequence],
) -> tuple[dict[int, CommonInput], list[ScenarioIdentity], list[str]]:
    """Create or validate one immutable common input for every realization."""
    loaded: dict[int, CommonInput] = {}
    preparation_failures: list[ScenarioIdentity] = []
    preparation_errors: list[str] = []

    for realization_id, realization_seed in enumerate(realization_seeds):
        realization_name = f"{realization_id:03d}"
        realization_dir = experiment_dir / "raw" / f"realization_{realization_name}"
        common_path = realization_dir / "common_inputs.npz"
        try:
            if common_path.exists():
                randomness, tiebreak, common_hash = load_and_validate_common(
                    common_path, config, realization_id, protocol_sha256
                )
            else:
                randomness, tiebreak = generate_realization_randomness(
                    realization_seed, config.n_agents, config.n_steps
                )
                common_hash = common_randomness_sha256(
                    randomness,
                    tiebreak,
                    common_metadata(config, realization_id),
                )
                _write_common(
                    common_path,
                    randomness,
                    tiebreak,
                    realization_id,
                    protocol_sha256,
                    common_hash,
                )
                randomness, tiebreak, common_hash = load_and_validate_common(
                    common_path, config, realization_id, protocol_sha256
                )

            manifest = manifest_manager.load()
            realization_manifest = manifest["realizations"][realization_name]
            recorded_hash = realization_manifest.get("common_randomness_sha256")
            if recorded_hash not in (None, common_hash):
                raise ValueError("hash comum incompatível com o manifesto")
            realization_manifest["common_randomness_sha256"] = common_hash
            atomic_write_json(manifest_path, manifest)
            loaded[realization_id] = CommonInput(randomness, tiebreak, common_hash)
        except Exception as error:
            diagnostic = str(error) or "falha ao preparar entrada comum"
            preparation_errors.append(
                f"realização {realization_id:03d}: {diagnostic}"
            )
            manifest = manifest_manager.load()
            preparation_failures.extend(
                _preserve_or_fail_for_invalid_common(
                    config=config,
                    manifest_path=manifest_path,
                    manifest=manifest,
                    experiment_dir=experiment_dir,
                    realization_id=realization_id,
                    protocol_sha256=protocol_sha256,
                    error=diagnostic,
                )
            )

    return loaded, preparation_failures, preparation_errors


def _make_common_cache(
    *,
    config: ExperimentConfig,
    experiment_dir: Path,
    protocol_sha256: str,
    manifest_manager: ManifestManager,
    manifest_path: Path,
    realization_seeds: list[np.random.SeedSequence],
    max_unique_realizations: int,
) -> BoundedCommonInputCache:
    """Cache limitado que gera/valida entradas comuns sob demanda (uma por vez)."""

    def load_one(realization_id: int) -> CommonInput:
        realization_name = f"{realization_id:03d}"
        common_path = (
            experiment_dir / "raw" / f"realization_{realization_name}" / "common_inputs.npz"
        )
        if not common_path.exists():
            randomness, tiebreak = generate_realization_randomness(
                realization_seeds[realization_id], config.n_agents, config.n_steps
            )
            generated_hash = common_randomness_sha256(
                randomness, tiebreak, common_metadata(config, realization_id)
            )
            _write_common(
                common_path, randomness, tiebreak, realization_id,
                protocol_sha256, generated_hash,
            )
            # Libera a cópia gerada antes da recarga com validação.
            del randomness, tiebreak
        randomness, tiebreak, common_hash = load_and_validate_common(
            common_path, config, realization_id, protocol_sha256
        )
        manifest = manifest_manager.load()
        realization_manifest = manifest["realizations"][realization_name]
        recorded_hash = realization_manifest.get("common_randomness_sha256")
        if recorded_hash not in (None, common_hash):
            raise ValueError("hash comum incompatível com o manifesto")
        realization_manifest["common_randomness_sha256"] = common_hash
        atomic_write_json(manifest_path, manifest)
        return CommonInput(randomness, tiebreak, common_hash)

    def fail_realization(realization_id: int, error: str) -> list[ScenarioIdentity]:
        return _preserve_or_fail_for_invalid_common(
            config=config,
            manifest_path=manifest_path,
            manifest=manifest_manager.load(),
            experiment_dir=experiment_dir,
            realization_id=realization_id,
            protocol_sha256=protocol_sha256,
            error=error,
        )

    return BoundedCommonInputCache(load_one, fail_realization, max_unique_realizations)


def _classify_resumption(
    *,
    config: ExperimentConfig,
    execution: ExecutionConfig,
    experiment_dir: Path,
    protocol_sha256: str,
    manifest_manager: ManifestManager,
    manifest_path: Path,
    common_hashes: Mapping[int, str],
) -> tuple[list[ScenarioWorkItem], int, list[ScenarioIdentity]]:
    """Classify finals and manifest states in canonical grid order."""
    executable: list[ScenarioWorkItem] = []
    skipped = 0
    failures: list[ScenarioIdentity] = []
    final_validator = _final_validator(config, protocol_sha256)

    for identity in validate_scenario_grid(config):
        manifest = manifest_manager.load()
        entry = manifest["realizations"][f"{identity.realization_id:03d}"]["configurations"][
            identity.configuration_tag
        ]
        status = entry["status"]
        common_hash = common_hashes.get(identity.realization_id)
        key = next(item for item in config.configurations if item.tag == identity.configuration_tag)

        if common_hash is None:
            # An invalid common input blocks only unfinished dependents. A
            # previously completed, valid final remains reusable and counts as
            # skipped even though its realization cannot be dispatched again.
            if status == "completed" and scenario_output_path(experiment_dir, identity).exists():
                recorded_hash = entry.get("common_randomness_sha256")
                try:
                    if not isinstance(recorded_hash, str) or not recorded_hash:
                        raise ValueError("hash comum ausente no estado completed")
                    item = ScenarioWorkItem(
                        identity=identity,
                        key=key,
                        output_path=scenario_output_path(experiment_dir, identity),
                        common_hash=recorded_hash,
                    )
                    final_validator(item.output_path, item)
                except Exception as error:
                    _mark_entry_failed(manifest_path, manifest, identity, "validation", str(error))
                    failures.append(identity)
                else:
                    skipped += 1
            continue

        item = ScenarioWorkItem(
            identity=identity,
            key=key,
            output_path=scenario_output_path(experiment_dir, identity),
            common_hash=common_hash,
        )
        output_path = item.output_path
        relative_file = _relative_output_path(item, experiment_dir)

        if status == "completed" and output_path.exists():
            try:
                if entry.get("file") != relative_file:
                    raise ValueError("caminho incompatível no estado completed")
                if entry.get("protocol_sha256") != protocol_sha256:
                    raise ValueError("protocolo incompatível no estado completed")
                if entry.get("common_randomness_sha256") != common_hash:
                    raise ValueError("hash comum incompatível no estado completed")
                final_validator(output_path, item)
            except Exception as error:
                _mark_entry_failed(manifest_path, manifest, identity, "validation", str(error))
                failures.append(identity)
            else:
                skipped += 1
            continue

        if status == "running" and output_path.exists():
            try:
                final_validator(output_path, item)
                manifest_manager.recover_completed(item, relative_file)
            except Exception as error:
                _mark_entry_failed(manifest_path, manifest, identity, "validation", str(error))
                failures.append(identity)
            else:
                skipped += 1
            continue

        if output_path.exists():
            _mark_entry_failed(
                manifest_path,
                manifest,
                identity,
                "resumption",
                "artefato final existente sem estado running ou completed válido",
            )
            failures.append(identity)
            continue

        if status == "completed":
            _set_manifest_entry(manifest_path, manifest, identity, status="pending")
        executable.append(item)

    return executable, skipped, failures


def _preflight(config: ExperimentConfig, execution: ExecutionConfig) -> tuple[ScenarioIdentity, ...]:
    if not isinstance(config, ExperimentConfig):
        raise TypeError("config deve ser uma ExperimentConfig")
    if not isinstance(execution, ExecutionConfig):
        raise TypeError("execution deve ser uma ExecutionConfig")
    grid = validate_scenario_grid(config)
    estimate_batch_memory(config, execution)
    return grid


def _plan_memory(config: ExperimentConfig, execution: ExecutionConfig) -> ExperimentMemoryPlan:
    """Compara a estimativa com a memória disponível; rejeita antes de qualquer efeito em disco."""
    return plan_experiment_memory(config, execution)


def _ensure_terminal_manifest(
    config: ExperimentConfig,
    manifest_manager: ManifestManager,
) -> None:
    """Convert an unexpected non-terminal entry into a diagnostic failure."""
    manifest = manifest_manager.load()
    for identity in validate_scenario_grid(config):
        entry = manifest["realizations"][f"{identity.realization_id:03d}"][
            "configurations"
        ][identity.configuration_tag]
        if entry.get("status") not in {"completed", "failed"}:
            _mark_entry_failed(
                manifest_manager.manifest_path,
                manifest,
                identity,
                "execution",
                "cenário não alcançou estado terminal",
            )
            manifest = manifest_manager.load()


def _release_scheduler_slots(scheduler: BoundedScenarioScheduler | None) -> None:
    """Release every reserved logical slot during coordinator cleanup."""
    if scheduler is None:
        return
    for identity in tuple(scheduler.in_flight):
        scheduler.record_terminal(identity)


def run_experiment(
    config: ExperimentConfig,
    execution: ExecutionConfig = ExecutionConfig(),
) -> RunSummary:
    """Run or resume an experiment with bounded, canonical execution.

    Scenario failures are terminal and isolated. They are persisted in the
    manifest and returned in canonical grid order instead of aborting unrelated
    scenarios. Preflight and lease failures still raise before a run summary
    can be produced because they prevent the experiment coordinator from
    operating safely.
    """
    _preflight(config, execution)
    plan = _plan_memory(config, execution)
    warm_numba_kernels()
    lease = DirectoryLease.acquire(config.experiment_dir)
    scheduler: BoundedScenarioScheduler | None = None
    cache: BoundedCommonInputCache | None = None
    try:
        experiment_dir, protocol, _ = _prepare_experiment(config)
        protocol_sha256 = str(protocol["protocol_sha256"])
        manifest_path = experiment_dir / "manifest.json"
        manifest_manager = ManifestManager(
            manifest_path,
            config,
            protocol_sha256,
            final_validator=_final_validator(config, protocol_sha256),
        )
        manifest_manager.create_initial()

        realization_seeds = list(
            np.random.SeedSequence(config.base_seed).spawn(config.n_realizations)
        )
        cache = _make_common_cache(
            config=config,
            experiment_dir=experiment_dir,
            protocol_sha256=protocol_sha256,
            manifest_manager=manifest_manager,
            manifest_path=manifest_path,
            realization_seeds=realization_seeds,
            max_unique_realizations=plan.max_unique_realizations,
        )
        common_hashes = resolve_common_hashes(cache, config.n_realizations)
        executable, skipped, _ = _classify_resumption(
            config=config,
            execution=execution,
            experiment_dir=experiment_dir,
            protocol_sha256=protocol_sha256,
            manifest_manager=manifest_manager,
            manifest_path=manifest_path,
            common_hashes=common_hashes,
        )
        completed = 0
        scheduler = BoundedScenarioScheduler(
            executable,
            execution=execution,
            max_unique_realizations=plan.max_unique_realizations,
        )
        remaining = Counter(item.identity.realization_id for item in executable)

        while True:
            batch = scheduler.next_batch()
            if batch is None:
                break
            for item in batch.items:
                remaining[item.identity.realization_id] -= 1
            try:
                cache.ensure({item.identity.realization_id for item in batch.items})
            except Exception as error:
                for item in batch.items:
                    try:
                        _record_failure(manifest_manager, item, "preparation", error)
                    finally:
                        scheduler.record_terminal(item)
                continue
            runnable: list[ScenarioWorkItem] = []
            for item in batch.items:
                if item.identity.realization_id in cache.failed:
                    # O cache já persistiu a falha deste dependente.
                    scheduler.record_terminal(item)
                else:
                    runnable.append(item)
            if not runnable:
                continue
            keep = {rid for rid, count in remaining.items() if count > 0}
            try:
                # Reserve all slots and persist running before the numerical
                # dispatcher starts. A preparation failure affects only this
                # batch, and all its slots are released below.
                manifest_manager.mark_running(tuple(runnable))
            except Exception as error:
                for item in runnable:
                    try:
                        _record_failure(manifest_manager, item, "preparation", error)
                    finally:
                        scheduler.record_terminal(item)
                continue

            batch_started = time.perf_counter()
            try:
                packed = pack_common_inputs(tuple(runnable), cache.loaded)
                outputs = execute_numba_batch(
                    packed,
                    execution.max_workers,
                    initial_wealth=config.initial_wealth,
                    snapshot_steps=_expected_snapshot_steps(config),
                )
            except Exception as batch_error:
                # A batch-level runtime error is localized by serial retries;
                # successful independent rows still publish normally.
                for item in runnable:
                    try:
                        retry_started = time.perf_counter()
                        retry_packed = pack_common_inputs((item,), cache.loaded)
                        retry_outputs = execute_numba_batch(
                            retry_packed,
                            1,
                            initial_wealth=config.initial_wealth,
                            snapshot_steps=_expected_snapshot_steps(config),
                        )
                        _finalize_batch_row(
                            retry_outputs,
                            0,
                            item,
                            config,
                            experiment_dir,
                            protocol_sha256,
                            manifest_manager,
                            time.perf_counter() - retry_started,
                        )
                        completed += 1
                    except _FinalizationError as error:
                        _record_failure(manifest_manager, item, error.stage, error)
                    except Exception as error:
                        _record_failure(
                            manifest_manager,
                            item,
                            "simulation",
                            f"falha no batch ({batch_error}); {error}",
                        )
                    finally:
                        scheduler.record_terminal(item)
                cache.evict_except(keep)
                continue

            # As entradas já não são necessárias após o kernel: libera toda
            # realização sem cenários pendentes antes de finalizar.
            cache.evict_except(keep)
            duration_seconds = time.perf_counter() - batch_started
            for row, item in enumerate(runnable):
                try:
                    # Finalization stays canonical even when a parallel
                    # dispatcher completes physical iterations out of order.
                    _finalize_batch_row(
                        outputs,
                        row,
                        item,
                        config,
                        experiment_dir,
                        protocol_sha256,
                        manifest_manager,
                        duration_seconds,
                    )
                    completed += 1
                except _FinalizationError as error:
                    _record_failure(manifest_manager, item, error.stage, error)
                except Exception as error:
                    _record_failure(manifest_manager, item, "validation", error)
                finally:
                    scheduler.record_terminal(item)

        # A coordinator bug must not leave pending/running identities in a
        # nominally finished experiment. Turn any such entry into a diagnostic
        # failure before constructing the partitioned summary.
        _ensure_terminal_manifest(config, manifest_manager)
        failures = _collect_failures(config, manifest_manager)
        total = config.n_realizations * len(config.configurations)
        failed = len(failures)
        completed = total - skipped - failed
        if completed < 0:
            raise RuntimeError("contagens terminais inconsistentes no manifesto")
        if scheduler is not None and not scheduler.idle:
            raise RuntimeError("scheduler terminou com slots em flight")

        return RunSummary(
            completed=completed,
            skipped=skipped,
            total=total,
            experiment_dir=experiment_dir,
            failed=failed,
            failures=failures,
            regime=config.regime,
        )
    finally:
        # The Numba dispatcher restores its thread mask in its own finally.
        # Here we release Python-side common-input buffers and any logical
        # slots still reserved if an unexpected coordinator exception escapes.
        if cache is not None:
            cache.evict_except(())
        _release_scheduler_slots(scheduler)
        lease.release()
