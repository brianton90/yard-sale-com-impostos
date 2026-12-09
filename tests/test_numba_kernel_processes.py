"""Clean-process coverage for Numba compilation and runtime state."""

from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys
from typing import Any

import pytest

numba = pytest.importorskip("numba")


_ROOT = Path(__file__).resolve().parents[1]


_CLEAN_PROCESS_SCRIPT = r'''
import json
import os
from types import SimpleNamespace

import numba
import numpy as np

from experiments.numba_kernel import execute_numba_batch, warm_numba_kernels


def signature_names(info):
    return {
        "sequential": [repr(signature) for signature in info.sequential_signatures],
        "parallel": [repr(signature) for signature in info.parallel_signatures],
    }


initial_mask = int(numba.get_num_threads())
first_info = warm_numba_kernels()
first_signatures = signature_names(first_info)
repeat_info = warm_numba_kernels()
repeat_signatures = signature_names(repeat_info)

batch = SimpleNamespace(
    scenario_common_index=np.array([0], dtype=np.int64),
    regime_codes=np.array([0], dtype=np.int8),
    tax_rates=np.array([0.0], dtype=np.float64),
    aversion=np.array([[0.25, 0.5]], dtype=np.float64),
    pairs=np.array([[[[0, 1]]]], dtype=np.int64),
    first_agent_wins=np.array([[[True]]], dtype=np.bool_),
)

# Use a reduced mask when possible, then verify execute_numba_batch restores it.
runtime_limit = int(numba.config.NUMBA_NUM_THREADS)
requested_mask = 1 if runtime_limit > 1 else runtime_limit
numba.set_num_threads(requested_mask)
mask_before_execute = int(numba.get_num_threads())
outputs = execute_numba_batch(
    batch,
    max_workers=2,
    initial_wealth=1.0,
    snapshot_steps=np.array([0, 1], dtype=np.int64),
)
mask_after_execute = int(numba.get_num_threads())

print(json.dumps({
    "pid": os.getpid(),
    "initial_mask": initial_mask,
    "mask_before_execute": mask_before_execute,
    "mask_after_execute": mask_after_execute,
    "threads_numba": int(first_info.threads_numba),
    "numba_available": bool(first_info.numba_available),
    "first_signatures": first_signatures,
    "repeat_signatures": repeat_signatures,
    "status": int(outputs.status_code[0]),
}, sort_keys=True))
'''


def _run_clean_process(work_dir: Path) -> dict[str, Any]:
    """Run the warm-up script in a fresh interpreter with bounded runtime state."""
    environment = os.environ.copy()
    environment.pop("NUMBA_CACHE_DIR", None)
    environment.update(
        {
            "NUMBA_NUM_THREADS": "2",
            "PYTHONDONTWRITEBYTECODE": "1",
            "PYTHONPATH": str(_ROOT),
        }
    )
    completed = subprocess.run(
        [sys.executable, "-c", _CLEAN_PROCESS_SCRIPT],
        cwd=work_dir,
        env=environment,
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    if completed.returncode != 0:
        pytest.fail(
            "clean Numba process failed "
            f"(exit {completed.returncode})\nstdout:\n{completed.stdout}\nstderr:\n{completed.stderr}"
        )
    output_lines = completed.stdout.strip().splitlines()
    assert output_lines, f"clean process produced no JSON output; stderr={completed.stderr!r}"
    try:
        return json.loads(output_lines[-1])
    except json.JSONDecodeError as error:
        pytest.fail(
            f"clean process did not produce JSON: {completed.stdout!r}; "
            f"stderr={completed.stderr!r}"
        )
        raise AssertionError from error


def test_numba_warmup_and_cache_are_stable_across_clean_processes(
    tmp_path: Path,
) -> None:
    """Warm-up compiles both dispatchers without touching experiment artifacts."""
    first = _run_clean_process(tmp_path)
    second = _run_clean_process(tmp_path)

    assert first["pid"] != second["pid"]
    assert first["numba_available"] is True
    assert first["status"] == second["status"] == 0
    assert first["first_signatures"] == first["repeat_signatures"]
    assert second["first_signatures"] == second["repeat_signatures"]
    assert first["first_signatures"]["sequential"]
    assert first["first_signatures"]["parallel"]
    assert second["first_signatures"] == first["first_signatures"]
    assert second["threads_numba"] == first["threads_numba"]
    assert first["initial_mask"] == first["threads_numba"]
    assert second["initial_mask"] == second["threads_numba"]
    assert first["mask_after_execute"] == first["mask_before_execute"]
    assert second["mask_after_execute"] == second["mask_before_execute"]
    if first["threads_numba"] > 1:
        assert first["mask_before_execute"] == 1
        assert second["initial_mask"] > first["mask_before_execute"]

    # The source cache is persistent across the two fresh interpreters. The
    # cache files are implementation artifacts, not experiment outputs.
    source_cache_files = tuple(
        path
        for path in (_ROOT / "experiments" / "__pycache__").glob("numba_kernel*.nb*")
        if path.is_file()
    )
    assert source_cache_files

    experiment_artifacts = tuple(tmp_path.iterdir())
    assert experiment_artifacts == ()
