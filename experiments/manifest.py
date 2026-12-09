"""Serialized, atomic management of experiment manifest transitions.

The experiment coordinator is the only writer of a manifest.  This class still
reloads the document before every transition so that conclusions made by
separate coordinator components in the same process are applied to the latest
state rather than to a stale snapshot.  The process-local lock serializes the
read/modify/write transaction; :class:`DirectoryLease` is responsible for
cross-process ownership of an experiment directory.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
import copy
from pathlib import Path
import threading
from typing import Any, Callable

from experiments.configuration import (
    SCHEMA_VERSION,
    ExperimentConfig,
    ScenarioIdentity,
    ScenarioWorkItem,
    scenario_output_path,
)
from experiments.storage import atomic_write_json, load_npz, read_json


ManifestValidator = Callable[[Path, ScenarioWorkItem], None]


_LOCKS_GUARD = threading.Lock()
_MANIFEST_LOCKS: dict[Path, threading.RLock] = {}
_ALLOWED_STATUSES = frozenset({"pending", "running", "completed", "failed"})


def _manifest_lock(path: Path) -> threading.RLock:
    """Return the process-local lock associated with one manifest path."""
    key = path.resolve()
    with _LOCKS_GUARD:
        lock = _MANIFEST_LOCKS.get(key)
        if lock is None:
            lock = threading.RLock()
            _MANIFEST_LOCKS[key] = lock
        return lock


_CORE_TOP_LEVEL_KEYS = frozenset({"schema_version", "protocol_sha256", "realizations"})
_CORE_COMPLETED_KEYS = frozenset(
    {"status", "file", "protocol_sha256", "common_randomness_sha256"}
)


def _normalize_extra_top_level(
    extra_top_level: Mapping[str, Any] | None,
) -> dict[str, Any]:
    if extra_top_level is None:
        return {}
    if not isinstance(extra_top_level, Mapping):
        raise TypeError("extra_top_level deve ser um mapeamento")
    extra = dict(extra_top_level)
    for key in extra:
        if not isinstance(key, str) or not key:
            raise ValueError("chaves de extra_top_level devem ser strings não vazias")
        if key in _CORE_TOP_LEVEL_KEYS:
            raise ValueError(f"extra_top_level não pode redefinir a chave {key!r}")
    return extra


def initial_manifest(
    config: ExperimentConfig,
    protocol_sha256: str,
    *,
    extra_top_level: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Build the initial pending manifest without touching the filesystem.

    ``extra_top_level`` adds fixed keys (for example
    ``stability_margins_sha256``) to the document root.
    """
    _validate_protocol_hash(protocol_sha256)
    if not isinstance(config, ExperimentConfig):
        raise TypeError("config deve ser uma ExperimentConfig")
    extra = _normalize_extra_top_level(extra_top_level)
    return {
        "schema_version": SCHEMA_VERSION,
        "protocol_sha256": protocol_sha256,
        **extra,
        "realizations": {
            f"{realization_id:03d}": {
                "common_randomness_sha256": None,
                "configurations": {
                    key.tag: {"status": "pending"}
                    for key in config.configurations
                },
            }
            for realization_id in range(config.n_realizations)
        },
    }


def _validate_protocol_hash(protocol_sha256: str) -> None:
    if not isinstance(protocol_sha256, str) or not protocol_sha256.strip():
        raise ValueError("protocol_sha256 deve ser uma string não vazia")


def _non_empty_text(value: str, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} deve ser uma string não vazia")
    return value.strip()


class ManifestManager:
    """Manage manifest transitions as serialized atomic read/modify/write operations.

    ``manifest_path`` may point directly to ``manifest.json`` or to the
    experiment directory.  The latter form is accepted for convenience and
    keeps callers from duplicating the conventional filename.
    """

    def __init__(
        self,
        manifest_path: Path | str,
        config: ExperimentConfig,
        protocol_sha256: str,
        *,
        final_validator: ManifestValidator | None = None,
        extra_top_level: Mapping[str, Any] | None = None,
        extra_completed_fields: (
            Callable[[ScenarioWorkItem], Mapping[str, Any]] | None
        ) = None,
    ) -> None:
        if not isinstance(config, ExperimentConfig):
            raise TypeError("config deve ser uma ExperimentConfig")
        _validate_protocol_hash(protocol_sha256)
        candidate = Path(manifest_path)
        if candidate.name != "manifest.json":
            candidate = candidate / "manifest.json"
        self.manifest_path = candidate
        self.experiment_dir = candidate.parent.resolve()
        self.config = config
        self.protocol_sha256 = protocol_sha256
        self.final_validator = final_validator
        self.extra_top_level = _normalize_extra_top_level(extra_top_level)
        if extra_completed_fields is not None and not callable(extra_completed_fields):
            raise TypeError("extra_completed_fields deve ser chamável")
        self.extra_completed_fields = extra_completed_fields
        self._lock = _manifest_lock(self.manifest_path)

    @classmethod
    def create(
        cls,
        manifest_path: Path | str,
        config: ExperimentConfig,
        protocol_sha256: str,
        *,
        final_validator: ManifestValidator | None = None,
        extra_top_level: Mapping[str, Any] | None = None,
        extra_completed_fields: (
            Callable[[ScenarioWorkItem], Mapping[str, Any]] | None
        ) = None,
    ) -> "ManifestManager":
        """Construct a manager and create the initial manifest if absent."""
        manager = cls(
            manifest_path,
            config,
            protocol_sha256,
            final_validator=final_validator,
            extra_top_level=extra_top_level,
            extra_completed_fields=extra_completed_fields,
        )
        manager.create_initial()
        return manager

    def create_initial(self) -> dict[str, Any]:
        """Create exactly one pending entry per canonical scenario.

        Existing manifests are never overwritten.  They are loaded and
        checked against the expected schema, protocol hash, realizations, and
        configuration tags instead.
        """
        with self._lock:
            if self.manifest_path.exists():
                return self._load_latest()
            document = initial_manifest(
                self.config,
                self.protocol_sha256,
                extra_top_level=self.extra_top_level,
            )
            atomic_write_json(self.manifest_path, document)
            return copy.deepcopy(document)

    # ``initialize`` is a descriptive alias useful to coordinators that do not
    # want to depend on the method name used by the task specification.
    initialize = create_initial

    @property
    def manifest(self) -> dict[str, Any]:
        """Return a validated snapshot of the latest on-disk manifest."""
        with self._lock:
            return self._load_latest()

    def load(self) -> dict[str, Any]:
        """Return the latest validated manifest snapshot."""
        return self.manifest

    def mark_running(self, items: Iterable[ScenarioWorkItem]) -> None:
        """Atomically mark a batch as running before its worker starts."""
        normalized = self._normalize_items(items)
        if not normalized:
            raise ValueError("o batch deve conter pelo menos um cenário")
        with self._lock:
            document = self._load_latest()
            updates: list[tuple[dict[str, Any], dict[str, Any]]] = []
            realization_hashes: dict[str, str] = {}
            for item in normalized:
                realization_name, entry = self._entry(document, item.identity)
                self._validate_item_path(item)
                final_path = scenario_output_path(self.experiment_dir, item.identity)
                if final_path.exists():
                    raise ValueError(
                        "artefato final existente impede novo despacho: "
                        f"{final_path}"
                    )
                self._validate_common_hash(
                    document,
                    realization_name,
                    item.common_hash,
                    realization_hashes,
                )
                status = entry["status"]
                if status == "completed":
                    raise ValueError(
                        "não é possível marcar cenário completed como running: "
                        f"{item.identity}"
                    )
                if status not in {"pending", "running", "failed"}:
                    raise ValueError(f"estado inválido para despacho: {status!r}")
                updates.append((entry, {"status": "running"}))

            for entry, replacement in updates:
                entry.clear()
                entry.update(replacement)
            for realization_name, common_hash in realization_hashes.items():
                document["realizations"][realization_name][
                    "common_randomness_sha256"
                ] = common_hash
            atomic_write_json(self.manifest_path, document)

    def complete(self, item: ScenarioWorkItem, relative_file: str) -> None:
        """Publish a completed transition after the final artifact is valid.

        The final path must be the canonical path for ``item``, must already
        exist as a regular file, and must not be a staged temporary.  The
        default structural check also reads the NPZ and verifies its identity
        and both hashes.  A coordinator may provide ``final_validator`` for
        the complete scientific validation performed before publication.
        """
        self._finalize(item, relative_file, allow_completed=True)

    def recover_completed(self, item: ScenarioWorkItem, relative_file: str) -> None:
        """Recover a running scenario whose already-published final is valid."""
        self._finalize(item, relative_file, allow_completed=True, recovery=True)

    def fail(self, item: ScenarioWorkItem, stage: str, cause: str) -> None:
        """Record a diagnostic terminal failure without deleting artifacts."""
        stage = _non_empty_text(stage, "stage")
        cause = _non_empty_text(cause, "cause")
        self._validate_item_path(item)
        with self._lock:
            document = self._load_latest()
            realization_name, entry = self._entry(document, item.identity)
            self._validate_common_hash(
                document,
                realization_name,
                item.common_hash,
                {},
            )
            if entry["status"] == "completed":
                raise ValueError("um cenário completed não pode ser marcado como failed")
            entry.clear()
            entry.update({"status": "failed", "stage": stage, "error": cause})
            atomic_write_json(self.manifest_path, document)

    def _finalize(
        self,
        item: ScenarioWorkItem,
        relative_file: str,
        *,
        allow_completed: bool,
        recovery: bool = False,
    ) -> None:
        self._validate_item_path(item)
        relative_path = self._canonical_relative_path(item, relative_file)
        final_path = self.experiment_dir / relative_path
        with self._lock:
            document = self._load_latest()
            realization_name, entry = self._entry(document, item.identity)
            self._validate_common_hash(document, realization_name, item.common_hash, {})
            if document["realizations"][realization_name][
                "common_randomness_sha256"
            ] is None:
                document["realizations"][realization_name][
                    "common_randomness_sha256"
                ] = item.common_hash
            self._validate_published_final(final_path, item)
            status = entry["status"]
            if status == "completed":
                expected = {
                    "file": relative_path.as_posix(),
                    "protocol_sha256": self.protocol_sha256,
                    "common_randomness_sha256": item.common_hash,
                    **self._completed_extras(item),
                }
                if all(entry.get(key) == value for key, value in expected.items()):
                    return
                raise ValueError(
                    "estado completed incompatível com o artefato final: "
                    f"{item.identity}"
                )
            if status != "running":
                action = "recuperar" if recovery else "completar"
                raise ValueError(
                    f"não é possível {action} cenário no estado {status!r}: {item.identity}"
                )
            if not allow_completed:
                raise ValueError("transição completed não permitida")
            entry.clear()
            entry.update(
                {
                    "status": "completed",
                    "file": relative_path.as_posix(),
                    "protocol_sha256": self.protocol_sha256,
                    "common_randomness_sha256": item.common_hash,
                    **self._completed_extras(item),
                }
            )
            atomic_write_json(self.manifest_path, document)

    def _completed_extras(self, item: ScenarioWorkItem) -> dict[str, Any]:
        if self.extra_completed_fields is None:
            return {}
        extras = dict(self.extra_completed_fields(item))
        for key in extras:
            if not isinstance(key, str) or not key:
                raise ValueError(
                    "chaves de extra_completed_fields devem ser strings não vazias"
                )
            if key in _CORE_COMPLETED_KEYS:
                raise ValueError(
                    f"extra_completed_fields não pode redefinir a chave {key!r}"
                )
        return extras

    def _validate_published_final(
        self,
        final_path: Path,
        item: ScenarioWorkItem,
    ) -> None:
        if not final_path.exists() or not final_path.is_file():
            raise ValueError(f"artefato final não publicado: {final_path}")
        if ".staged-" in final_path.name or final_path.name.startswith("."):
            raise ValueError(f"artefato temporário não pode ser completed: {final_path}")
        try:
            data = load_npz(final_path)
        except Exception as error:
            raise ValueError(f"artefato final inválido: {final_path}: {error}") from error

        expected = {
            "realization_id": item.identity.realization_id,
            "configuration_tag": item.identity.configuration_tag,
            "protocol_sha256": self.protocol_sha256,
            "common_randomness_sha256": item.common_hash,
        }
        for name, expected_value in expected.items():
            if name not in data or data[name].shape != ():
                raise ValueError(f"artefato final sem metadado escalar: {name}")
            actual_value = data[name].item()
            if actual_value != expected_value:
                raise ValueError(f"{name} incompatível no artefato final: {final_path}")
        if self.final_validator is not None:
            self.final_validator(final_path, item)

    def _canonical_relative_path(
        self,
        item: ScenarioWorkItem,
        relative_file: str,
    ) -> Path:
        if not isinstance(relative_file, str) or not relative_file.strip():
            raise ValueError("relative_file deve ser uma string não vazia")
        candidate = Path(relative_file)
        if candidate.is_absolute() or ".." in candidate.parts:
            raise ValueError("relative_file deve ser relativo ao diretório do experimento")
        expected = scenario_output_path(self.experiment_dir, item.identity)
        if expected.resolve() != (self.experiment_dir / candidate).resolve():
            raise ValueError(
                "caminho do artefato incompatível com a identidade do cenário: "
                f"{relative_file!r}"
            )
        return expected.relative_to(self.experiment_dir)

    def _validate_item_path(self, item: ScenarioWorkItem) -> None:
        if not isinstance(item, ScenarioWorkItem):
            raise TypeError("item deve ser um ScenarioWorkItem")
        expected = scenario_output_path(self.experiment_dir, item.identity).resolve()
        supplied = Path(item.output_path)
        if supplied.is_absolute():
            candidates = (supplied.resolve(),)
        else:
            # A relative path is either relative to the process CWD (e.g. built
            # from a relative results_root) or relative to the experiment dir.
            candidates = (supplied.resolve(), (self.experiment_dir / supplied).resolve())
        if expected not in candidates:
            raise ValueError(
                "output_path incompatível com a identidade do cenário: "
                f"{item.identity}"
            )

    def _entry(
        self,
        document: dict[str, Any],
        identity: ScenarioIdentity,
    ) -> tuple[str, dict[str, Any]]:
        realization_name = f"{identity.realization_id:03d}"
        realizations = document["realizations"]
        realization = realizations.get(realization_name)
        if realization is None:
            raise ValueError(f"realização ausente no manifesto: {realization_name}")
        configurations = realization["configurations"]
        entry = configurations.get(identity.configuration_tag)
        if entry is None:
            raise ValueError(
                "configuração ausente no manifesto: "
                f"{identity.configuration_tag}"
            )
        return realization_name, entry

    def _validate_common_hash(
        self,
        document: dict[str, Any],
        realization_name: str,
        common_hash: str,
        pending_hashes: dict[str, str],
    ) -> None:
        _non_empty_text(common_hash, "common_hash")
        recorded = document["realizations"][realization_name].get(
            "common_randomness_sha256"
        )
        batch_recorded = pending_hashes.get(realization_name)
        if recorded not in (None, common_hash):
            raise ValueError(f"hash comum incompatível na realização {realization_name}")
        if batch_recorded not in (None, common_hash):
            raise ValueError(f"hash comum conflitante no batch: {realization_name}")
        pending_hashes[realization_name] = common_hash

    def _normalize_items(
        self,
        items: Iterable[ScenarioWorkItem],
    ) -> tuple[ScenarioWorkItem, ...]:
        normalized = tuple(items)
        if not all(isinstance(item, ScenarioWorkItem) for item in normalized):
            raise TypeError("o batch deve conter somente ScenarioWorkItem")
        identities = tuple(item.identity for item in normalized)
        if len(set(identities)) != len(identities):
            raise ValueError("o batch não pode conter identidades duplicadas")
        return normalized

    def _load_latest(self) -> dict[str, Any]:
        if not self.manifest_path.exists():
            raise FileNotFoundError(f"manifesto ausente: {self.manifest_path}")
        document = read_json(self.manifest_path)
        self._validate_document(document)
        return document

    def _validate_document(self, document: Any) -> None:
        if not isinstance(document, dict):
            raise ValueError("manifesto deve ser um objeto JSON")
        if document.get("schema_version") != SCHEMA_VERSION:
            raise ValueError("versão de manifesto incompatível")
        if document.get("protocol_sha256") != self.protocol_sha256:
            raise ValueError("manifesto incompatível com o protocolo")
        for key, value in self.extra_top_level.items():
            if key not in document or document[key] != value:
                raise ValueError(f"manifesto incompatível em {key!r}")
        expected_realizations = {
            f"{realization_id:03d}" for realization_id in range(self.config.n_realizations)
        }
        realizations = document.get("realizations")
        if not isinstance(realizations, dict) or set(realizations) != expected_realizations:
            raise ValueError("realizações incompatíveis no manifesto")
        expected_tags = {key.tag for key in self.config.configurations}
        for realization_name, realization in realizations.items():
            if not isinstance(realization, dict):
                raise ValueError(f"realização inválida no manifesto: {realization_name}")
            common_hash = realization.get("common_randomness_sha256")
            if common_hash is not None and (
                not isinstance(common_hash, str) or not common_hash.strip()
            ):
                raise ValueError(f"hash comum inválido na realização {realization_name}")
            configurations = realization.get("configurations")
            if not isinstance(configurations, dict) or set(configurations) != expected_tags:
                raise ValueError(
                    f"configurações incompatíveis na realização {realization_name}"
                )
            for tag, entry in configurations.items():
                if not isinstance(entry, dict):
                    raise ValueError(f"entrada inválida no manifesto: {tag}")
                status = entry.get("status")
                if status not in _ALLOWED_STATUSES:
                    raise ValueError(f"estado inválido no manifesto: {status!r}")
                if status == "failed":
                    _non_empty_text(entry.get("stage", ""), "stage")
                    _non_empty_text(entry.get("error", ""), "error")
                if status == "completed":
                    for field in (
                        "file",
                        "protocol_sha256",
                        "common_randomness_sha256",
                    ):
                        _non_empty_text(entry.get(field, ""), field)
                    if entry["protocol_sha256"] != self.protocol_sha256:
                        raise ValueError(f"protocolo incompatível na entrada {tag}")
                    expected_file = (
                        Path("raw")
                        / f"realization_{realization_name}"
                        / f"{tag}.npz"
                    ).as_posix()
                    if entry["file"] != expected_file:
                        raise ValueError(f"caminho incompatível na entrada {tag}")
                    if entry["common_randomness_sha256"] != common_hash:
                        raise ValueError(f"hash comum incompatível na entrada {tag}")


__all__ = ["ManifestManager", "initial_manifest"]
