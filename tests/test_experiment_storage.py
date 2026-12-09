import numpy as np

from experiments.storage import (
    atomic_write_json,
    atomic_write_npz,
    create_staged_npz,
    load_npz,
    publish_staged_npz,
    read_json,
)


def test_atomic_json_and_npz_roundtrip(tmp_path) -> None:
    json_path = tmp_path / "metadata.json"
    npz_path = tmp_path / "arrays.npz"
    atomic_write_json(json_path, {"b": 2, "a": 1})
    assert read_json(json_path) == {"a": 1, "b": 2}
    atomic_write_npz(npz_path, values=np.arange(5), label=np.array("ok"))
    loaded = load_npz(npz_path)
    np.testing.assert_array_equal(loaded["values"], np.arange(5))
    assert loaded["label"].item() == "ok"
    assert not list(tmp_path.glob(".*.tmp"))


import multiprocessing
import socket
import zipfile
from pathlib import Path
from typing import Any

import pytest

from experiments.storage import (
    DirectoryLease,
    ExperimentActiveError,
    LeaseOwnershipError,
)


def test_directory_lease_is_acquired_before_experiment_directory_and_released(tmp_path) -> None:
    experiment_dir = tmp_path / "new-experiment"
    lease = DirectoryLease.acquire(experiment_dir)
    try:
        assert not experiment_dir.exists()
        assert lease.lease_path == tmp_path / ".new-experiment.lease"
        assert lease.lease_path.exists()
        with pytest.raises(ExperimentActiveError):
            DirectoryLease.acquire(experiment_dir)
    finally:
        lease.release()
    assert not lease.lease_path.exists()


def test_directory_lease_recovers_stale_owner(tmp_path) -> None:
    experiment_dir = tmp_path / "orphaned"
    lease_path = tmp_path / ".orphaned.lease"
    atomic_write_json(
        lease_path,
        {
            "token": "orphan-token",
            "pid": 2_147_483_647,
            "process_id": "missing-process",
            "host": socket.gethostname(),
            "started_at": 0.0,
        },
    )

    lease = DirectoryLease.acquire(experiment_dir)
    try:
        assert lease.token != "orphan-token"
        assert read_json(lease_path)["token"] == lease.token
    finally:
        lease.release()
    assert not lease_path.exists()


def test_directory_lease_release_does_not_remove_foreign_owner(tmp_path) -> None:
    lease = DirectoryLease.acquire(tmp_path / "foreign-owner")
    atomic_write_json(
        lease.lease_path,
        {
            "token": "different-owner",
            "pid": 2_147_483_647,
            "process_id": "missing-process",
            "host": socket.gethostname(),
            "started_at": 0.0,
        },
    )

    with pytest.raises(LeaseOwnershipError):
        lease.release()
    assert read_json(lease.lease_path)["token"] == "different-owner"
    lease.lease_path.unlink()


def _join_processes(processes: list[multiprocessing.Process], timeout: float = 10.0) -> None:
    """Join spawned workers and terminate any worker that ignored the bound."""
    try:
        for process in processes:
            process.join(timeout=timeout)
    finally:
        for process in processes:
            if process.is_alive():
                process.terminate()
        for process in processes:
            process.join(timeout=timeout)
    assert all(process.exitcode == 0 for process in processes)


def _snapshot_files(root: Path) -> dict[str, bytes]:
    return {
        str(path.relative_to(root)): path.read_bytes()
        for path in root.rglob("*")
        if path.is_file()
    }


def _acquire_lease_worker(
    experiment_dir: str,
    started: Any,
    output: Any,
) -> None:
    try:
        lease = DirectoryLease.acquire(Path(experiment_dir))
    except ExperimentActiveError:
        output.put("rejected")
        return
    output.put("acquired")
    started.wait(10)
    lease.release()


def _contend_for_lease_worker(
    experiment_dir: str,
    start: Any,
    release: Any,
    ready: Any,
    output: Any,
) -> None:
    ready.put("ready")
    start.wait(10)
    try:
        lease = DirectoryLease.acquire(Path(experiment_dir))
    except ExperimentActiveError:
        output.put("rejected")
        return
    output.put("acquired")
    release.wait(10)
    lease.release()
    output.put("released")


def _reject_live_owner_worker(
    experiment_dir: str,
    start: Any,
    output: Any,
) -> None:
    start.wait(10)
    try:
        lease = DirectoryLease.acquire(Path(experiment_dir))
    except ExperimentActiveError:
        output.put("rejected")
        return
    output.put("unexpected-acquired")
    lease.release()


def _release_after_replacement_worker(
    experiment_dir: str,
    ready: Any,
    release: Any,
    output: Any,
) -> None:
    lease = DirectoryLease.acquire(Path(experiment_dir))
    ready.set()
    release.wait(10)
    try:
        lease.release()
    except LeaseOwnershipError:
        output.put("ownership-error")
    else:
        output.put("released")


def test_directory_lease_two_spawned_contenders_have_one_live_owner(tmp_path) -> None:
    """Concurrent live contenders cannot both acquire the same directory."""
    context = multiprocessing.get_context("spawn")
    start = context.Event()
    release = context.Event()
    ready = context.Queue()
    output = context.Queue()
    experiment_dir = tmp_path / "concurrent-live"
    processes = [
        context.Process(
            target=_contend_for_lease_worker,
            args=(str(experiment_dir), start, release, ready, output),
        )
        for _ in range(2)
    ]

    try:
        for process in processes:
            process.start()
        assert [ready.get(timeout=10) for _ in processes] == ["ready", "ready"]
        start.set()
        outcomes = [output.get(timeout=10) for _ in processes]
        assert sorted(outcomes) == ["acquired", "rejected"]
        assert (tmp_path / ".concurrent-live.lease").exists()
        release.set()
        assert output.get(timeout=10) == "released"
    finally:
        release.set()
        _join_processes(processes)

    assert not (tmp_path / ".concurrent-live.lease").exists()
    assert not list(tmp_path.glob(".concurrent-live.lease*"))


def test_directory_lease_live_rejection_does_not_mutate_artifacts(tmp_path) -> None:
    """A rejected live contender leaves experiment artifacts and ownership intact."""
    experiment_dir = tmp_path / "live-owner"
    artifact = experiment_dir / "raw" / "sentinel.bin"
    artifact.parent.mkdir(parents=True)
    artifact.write_bytes(b"untouched")
    lease = DirectoryLease.acquire(experiment_dir)
    files_before = _snapshot_files(tmp_path)
    lease_bytes_before = lease.lease_path.read_bytes()
    artifact_bytes_before = artifact.read_bytes()
    context = multiprocessing.get_context("spawn")
    start = context.Event()
    output = context.Queue()
    process = context.Process(
        target=_reject_live_owner_worker,
        args=(str(experiment_dir), start, output),
    )

    try:
        process.start()
        start.set()
        assert output.get(timeout=10) == "rejected"
    finally:
        _join_processes([process])

    try:
        assert _snapshot_files(tmp_path) == files_before
        assert artifact.read_bytes() == artifact_bytes_before
        assert lease.lease_path.read_bytes() == lease_bytes_before
        assert lease.lease_path.exists()
    finally:
        lease.release()
    assert not lease.lease_path.exists()
    assert not list(tmp_path.glob(".live-owner.lease*"))


def test_directory_lease_token_safe_release_preserves_replacement_owner(tmp_path) -> None:
    """A lease cannot remove a different token published before release."""
    context = multiprocessing.get_context("spawn")
    ready = context.Event()
    release = context.Event()
    output = context.Queue()
    experiment_dir = tmp_path / "replacement-owner"
    lease_path = tmp_path / ".replacement-owner.lease"
    process = context.Process(
        target=_release_after_replacement_worker,
        args=(str(experiment_dir), ready, release, output),
    )

    try:
        process.start()
        assert ready.wait(timeout=10)
        atomic_write_json(
            lease_path,
            {
                "token": "replacement-token",
                "pid": 2_147_483_647,
                "process_id": "missing-process",
                "host": socket.gethostname(),
                "started_at": 0.0,
            },
        )
        release.set()
        assert output.get(timeout=10) == "ownership-error"
    finally:
        release.set()
        _join_processes([process])

    assert read_json(lease_path)["token"] == "replacement-token"
    lease_path.unlink()
    assert not lease_path.exists()
    assert not list(tmp_path.glob(".replacement-owner.lease*"))


def test_directory_lease_orphan_recovery_has_one_winner(tmp_path) -> None:
    experiment_dir = tmp_path / "concurrent-orphan"
    lease_path = tmp_path / ".concurrent-orphan.lease"
    atomic_write_json(
        lease_path,
        {
            "token": "orphan-token",
            "pid": 2_147_483_647,
            "process_id": "missing-process",
            "host": socket.gethostname(),
            "started_at": 0.0,
        },
    )
    context = multiprocessing.get_context("spawn")
    started = context.Event()
    output = context.Queue()
    processes = [
        context.Process(
            target=_acquire_lease_worker,
            args=(str(experiment_dir), started, output),
        )
        for _ in range(2)
    ]
    try:
        for process in processes:
            process.start()
        outcomes = [output.get(timeout=10) for _ in processes]
        started.set()
        assert sorted(outcomes) == ["acquired", "rejected"]
    finally:
        started.set()
        _join_processes(processes)
    assert not lease_path.exists()
    assert not list(tmp_path.glob(".concurrent-orphan.lease*"))


def test_staged_npz_is_validated_before_atomic_publication(tmp_path: Path) -> None:
    final_path = tmp_path / "raw" / "scenario.npz"
    staged_path = create_staged_npz(final_path, values=np.arange(5), label=np.array("staged"))

    assert staged_path.parent == final_path.parent
    assert staged_path.name.startswith(".scenario.staged-")
    assert not final_path.exists()
    np.testing.assert_array_equal(load_npz(staged_path)["values"], np.arange(5))

    publish_staged_npz(staged_path, final_path)
    assert final_path.exists()
    assert not staged_path.exists()
    published = load_npz(final_path)
    np.testing.assert_array_equal(published["values"], np.arange(5))
    assert published["label"].item() == "staged"


def test_staged_npz_validation_failure_preserves_stage_and_final(tmp_path: Path) -> None:
    final_path = tmp_path / "raw" / "scenario.npz"
    staged_path = create_staged_npz(final_path, values=np.arange(2))
    staged_path.write_bytes(b"not an npz archive")

    with pytest.raises((ValueError, OSError, zipfile.BadZipFile)):
        publish_staged_npz(staged_path, final_path)

    assert staged_path.exists()
    assert not final_path.exists()


def test_staged_npz_rejects_cross_directory_publication(tmp_path: Path) -> None:
    staged_path = create_staged_npz(tmp_path / "one" / "scenario.npz", values=np.arange(2))
    final_path = tmp_path / "two" / "scenario.npz"

    with pytest.raises(ValueError, match="diretório do arquivo final"):
        publish_staged_npz(staged_path, final_path)

    assert staged_path.exists()
    assert not final_path.exists()
