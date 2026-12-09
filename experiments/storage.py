import hashlib
import json
import os
from pathlib import Path
import secrets
import socket
import tempfile
import time
from dataclasses import dataclass
from typing import Any

import numpy as np


def canonical_json_bytes(data: Any) -> bytes:
    return json.dumps(
        data,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")


def json_sha256(data: Any) -> str:
    return hashlib.sha256(canonical_json_bytes(data)).hexdigest()


def atomic_write_json(path: Path, data: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(canonical_json_bytes(data))
            handle.write(b"\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary_name, path)
    except BaseException:
        try:
            os.unlink(temporary_name)
        except FileNotFoundError:
            pass
        raise


def atomic_write_text(path: Path, text: str) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="") as handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary_name, path)
    except BaseException:
        try:
            os.unlink(temporary_name)
        except FileNotFoundError:
            pass
        raise


def read_json(path: Path) -> Any:
    with Path(path).open("r", encoding="utf-8") as handle:
        return json.load(handle)


def atomic_write_npz(path: Path, **arrays: np.ndarray) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary_name = tempfile.mkstemp(prefix=f".{path.stem}.", suffix=".npz", dir=path.parent)
    os.close(fd)
    try:
        np.savez_compressed(temporary_name, **arrays)
        with np.load(temporary_name, allow_pickle=False) as archive:
            for name in arrays:
                archive[name]
        os.replace(temporary_name, path)
    except BaseException:
        try:
            os.unlink(temporary_name)
        except FileNotFoundError:
            pass
        raise


def _sync_directory(directory: Path) -> None:
    """Synchronize a directory when the platform exposes directory fsync."""
    try:
        descriptor = os.open(directory, os.O_RDONLY)
    except OSError:
        return
    try:
        try:
            os.fsync(descriptor)
        except OSError:
            # Directory fsync is not available on every supported platform.
            pass
    finally:
        os.close(descriptor)


def _validate_npz_archive(path: Path) -> None:
    """Read every member so malformed staged archives fail before publication."""
    with np.load(path, allow_pickle=False) as archive:
        for name in archive.files:
            archive[name]


def create_staged_npz(final_path: Path, **arrays: np.ndarray) -> Path:
    """Write an NPZ beside its final path and return the staged file.

    The staged file is hidden, uniquely named, and fully flushed to stable
    storage before this function returns. Domain-specific validation must be
    performed on the returned path before calling :func:`publish_staged_npz`.
    """
    final_path = Path(final_path)
    final_path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{final_path.stem}.staged-",
        suffix=".npz",
        dir=final_path.parent,
    )
    staged_path = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "wb") as handle:
            np.savez_compressed(handle, **arrays)
            handle.flush()
            os.fsync(handle.fileno())
    except BaseException:
        try:
            staged_path.unlink()
        except FileNotFoundError:
            pass
        raise
    return staged_path


def publish_staged_npz(staged_path: Path, final_path: Path) -> None:
    """Publish a validated staged NPZ by atomic replacement.

    The staged file must be in the final file's directory. The archive is
    read immediately before replacement as a final structural integrity check;
    callers remain responsible for domain-specific validation before invoking
    this function. The staged file is retained when validation or replacement
    fails so recovery code can diagnose the failure.
    """
    staged_path = Path(staged_path)
    final_path = Path(final_path)
    if staged_path.parent.resolve() != final_path.parent.resolve():
        raise ValueError("o arquivo staged deve estar no diretório do arquivo final")
    _validate_npz_archive(staged_path)
    os.replace(staged_path, final_path)
    _sync_directory(final_path.parent)


def load_npz(path: Path) -> dict[str, np.ndarray]:
    with np.load(Path(path), allow_pickle=False) as archive:
        return {name: archive[name].copy() for name in archive.files}


class ExperimentActiveError(RuntimeError):
    """Raised when another live coordinator owns an experiment directory."""


class LeaseOwnershipError(RuntimeError):
    """Raised when a lease cannot be released by its recorded owner."""


def _process_identity(pid: int) -> str | None:
    """Return a process-start identity when the host exposes ``/proc``."""
    stat_path = Path(f"/proc/{pid}/stat")
    try:
        contents = stat_path.read_text(encoding="utf-8")
    except (OSError, UnicodeError):
        return None
    closing_parenthesis = contents.rfind(")")
    if closing_parenthesis < 0:
        return None
    fields = contents[closing_parenthesis + 2 :].split()
    if len(fields) <= 19:
        return None
    return fields[19]


def _process_is_zombie(pid: int) -> bool:
    """Return whether a Linux process entry is a terminated zombie."""
    stat_path = Path(f"/proc/{pid}/stat")
    try:
        contents = stat_path.read_text(encoding="utf-8")
    except (OSError, UnicodeError):
        return False
    closing_parenthesis = contents.rfind(")")
    if closing_parenthesis < 0:
        return False
    fields = contents[closing_parenthesis + 2 :].split()
    return bool(fields) and fields[0] == "Z"


def _pid_is_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return False
    return True


def _owner_is_live(owner: dict[str, Any]) -> bool:
    try:
        pid = int(owner["pid"])
    except (KeyError, TypeError, ValueError):
        return False
    if owner.get("host") != socket.gethostname():
        # A process on another host cannot be probed safely.  Keep the lease
        # rather than risking concurrent writes to a shared filesystem.
        return True
    if _process_is_zombie(pid):
        return False
    recorded_identity = owner.get("process_id")
    current_identity = _process_identity(pid)
    if recorded_identity is not None and current_identity is not None:
        return str(recorded_identity) == current_identity
    return _pid_is_alive(pid)


def _read_lease_owner(path: Path) -> dict[str, Any]:
    try:
        owner = read_json(path)
    except FileNotFoundError:
        raise
    except (OSError, json.JSONDecodeError) as error:
        raise ExperimentActiveError(
            f"a propriedade do experimento está ilegível: {path}"
        ) from error
    if not isinstance(owner, dict) or not isinstance(owner.get("token"), str):
        raise ExperimentActiveError(f"a propriedade do experimento é inválida: {path}")
    return owner


def _write_exclusive_lease(path: Path, owner: dict[str, Any]) -> bool:
    """Publish a complete owner record without replacing an existing lease."""
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=path.parent
    )
    temporary_path = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(canonical_json_bytes(owner))
            handle.write(b"\n")
            handle.flush()
            os.fsync(handle.fileno())
        try:
            # Hard-link creation is atomic and fails if another owner already
            # published the lease.  Unlike os.replace, it cannot clobber it.
            os.link(temporary_path, path)
        except FileExistsError:
            return False
        _sync_directory(path.parent)
        return True
    finally:
        try:
            temporary_path.unlink()
        except FileNotFoundError:
            pass


def _recover_orphan_lease(path: Path) -> bool:
    """Unlink one stale lease without racing a second recovery contender."""
    recovery_path = path.with_name(f"{path.name}.recovery-{secrets.token_hex(12)}")
    try:
        try:
            # Linking first gives this contender its own reference to the old
            # inode.  Multiple contenders can do this safely; only one can
            # subsequently create the replacement lease.
            os.link(path, recovery_path)
        except FileNotFoundError:
            return False
        try:
            os.unlink(path)
        except FileNotFoundError:
            return False
        _sync_directory(path.parent)
        return True
    finally:
        try:
            recovery_path.unlink()
        except FileNotFoundError:
            pass


@dataclass
class DirectoryLease:
    """Exclusive, parent-directory ownership for one experiment.

    The lease is kept outside ``experiment_dir`` so it can be acquired before
    the experiment directory or any of its artifacts exists.  Acquisition and
    orphan recovery never replace a live owner's record.  ``release`` removes
    the record only when its token still matches this lease.
    """

    experiment_dir: Path
    lease_path: Path
    token: str
    _released: bool = False

    @classmethod
    def acquire(cls, experiment_dir: Path) -> "DirectoryLease":
        experiment_dir = Path(experiment_dir)
        parent = experiment_dir.parent
        parent.mkdir(parents=True, exist_ok=True)
        lease_path = parent / f".{experiment_dir.name}.lease"
        owner = {
            "token": secrets.token_hex(24),
            "pid": os.getpid(),
            "process_id": _process_identity(os.getpid()),
            "host": socket.gethostname(),
            "started_at": time.time(),
        }

        while True:
            if _write_exclusive_lease(lease_path, owner):
                return cls(experiment_dir, lease_path, str(owner["token"]))
            try:
                current_owner = _read_lease_owner(lease_path)
            except FileNotFoundError:
                continue
            if _owner_is_live(current_owner):
                pid = current_owner.get("pid", "desconhecido")
                raise ExperimentActiveError(
                    f"o diretório do experimento possui uma Execução_Ativa "
                    f"(pid={pid}, path={experiment_dir})"
                )
            # A stale record is removed by an atomic link/unlink sequence.  A
            # concurrent contender simply retries and exactly one creates the
            # replacement record.
            _recover_orphan_lease(lease_path)

    def release(self) -> None:
        if self._released:
            return
        try:
            current_owner = _read_lease_owner(self.lease_path)
        except FileNotFoundError:
            self._released = True
            return
        if current_owner.get("token") != self.token:
            raise LeaseOwnershipError(
                f"a propriedade do experimento mudou antes da liberação: {self.lease_path}"
            )
        try:
            self.lease_path.unlink()
        except FileNotFoundError:
            self._released = True
            return
        _sync_directory(self.lease_path.parent)
        self._released = True

    def __enter__(self) -> "DirectoryLease":
        return self

    def __exit__(self, exc_type: object, exc_value: object, traceback: object) -> None:
        self.release()
