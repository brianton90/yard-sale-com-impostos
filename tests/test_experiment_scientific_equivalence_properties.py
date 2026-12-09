from pathlib import Path

import numpy as np
import pytest

from experiments import runner as runner_module
from experiments.configuration import (
    ExecutionConfig,
    ExperimentConfig,
    ScenarioIdentity,
    ScenarioWorkItem,
    protocol_document,
    scenario_output_path,
    validate_scenario_grid,
)
from experiments.numba_kernel import execute_numba_batch
from experiments.randomization import CommonInput, pack_common_inputs
from experiments.runner import _batch_result_arrays, run_experiment
from experiments.storage import load_npz, read_json
from experiments.validation import (
    RESULT_FIELDS,
    load_and_validate_common,
    scenario_output_view_from_result,
)
from simulation.engine import run_simulation


_SCIENTIFIC_FIELDS = tuple(sorted(RESULT_FIELDS - {"duration_seconds"}))


def _schedule_for_seed(seed: int) -> tuple[int, int, int, int, int]:
    """Derive valid, deterministic temporal parameters from one local RNG."""
    rng = np.random.default_rng(seed)
    n_steps = int(rng.choice(np.array([6, 7, 8, 9], dtype=np.int64)))
    transient_start = int(rng.integers(1, n_steps - 1))
    analysis_end = int(rng.integers(transient_start + 1, n_steps + 1))
    mobility_delta = int(rng.integers(1, analysis_end - transient_start + 1))
    snapshot_interval = int(rng.integers(1, n_steps + 1))
    return n_steps, transient_start, analysis_end, mobility_delta, snapshot_interval


def _config(tmp_path: Path, seed: int) -> ExperimentConfig:
    n_steps, transient_start, analysis_end, mobility_delta, snapshot_interval = (
        _schedule_for_seed(seed)
    )
    return ExperimentConfig(
        experiment_id=f"scientific-equivalence-{seed}",
        results_root=str(tmp_path),
        n_realizations=2,
        n_agents=10,
        n_steps=n_steps,
        base_seed=seed + 10_000,
        transient_start=transient_start,
        analysis_end=analysis_end,
        mobility_delta=mobility_delta,
        snapshot_interval=snapshot_interval,
    )


def _expected_snapshot_steps(config: ExperimentConfig) -> np.ndarray:
    return np.array(
        sorted(
            set(range(0, config.n_steps + 1, config.snapshot_interval))
            | set(config.required_snapshot_steps)
            | {0, config.n_steps}
        ),
        dtype=np.int64,
    )


def _items(
    config: ExperimentConfig,
    common_inputs: dict[int, CommonInput],
) -> tuple[ScenarioWorkItem, ...]:
    return tuple(
        ScenarioWorkItem(
            identity=identity,
            key=next(key for key in config.configurations if key.tag == identity.configuration_tag),
            output_path=scenario_output_path(config.experiment_dir, identity),
            common_hash=common_inputs[identity.realization_id].common_hash,
        )
        for identity in validate_scenario_grid(config)
    )


def _run_kernel_grid(
    config: ExperimentConfig,
    items: tuple[ScenarioWorkItem, ...],
    common_inputs: dict[int, CommonInput],
    max_workers: int,
) -> dict[ScenarioIdentity, dict[str, np.ndarray]]:
    """Run every item in bounded batches and project scientific fields."""
    projected: dict[ScenarioIdentity, dict[str, np.ndarray]] = {}
    snapshot_steps = _expected_snapshot_steps(config)
    protocol_sha256 = str(protocol_document(config)["protocol_sha256"])
    for start in range(0, len(items), max_workers):
        batch_items = items[start : start + max_workers]

        packed = pack_common_inputs(batch_items, common_inputs)
        outputs = execute_numba_batch(
            packed,
            max_workers=max_workers,
            initial_wealth=config.initial_wealth,
            snapshot_steps=snapshot_steps,
        )
        for row, item in enumerate(batch_items):
            assert int(outputs.status_code[row]) == 0
            projected[item.identity] = _batch_result_arrays(
                outputs,
                row,
                item,
                config,
                protocol_sha256,
                0.0,
            )
    assert tuple(projected) == tuple(item.identity for item in items)
    return projected


def _assert_arrays_equal(
    actual: dict[str, np.ndarray],
    expected: dict[str, np.ndarray],
    *,
    context: str,
) -> None:
    assert set(actual) == set(expected) == set(RESULT_FIELDS), context
    for name in _SCIENTIFIC_FIELDS:
        assert actual[name].dtype == expected[name].dtype, f"{context}: dtype {name}"
        np.testing.assert_array_equal(
            actual[name],
            expected[name],
            err_msg=f"{context}: campo científico divergente: {name}",
        )


# Feature: parallel-scenario-execution, Property 12: Equivalência científica sequencial e paralela
@pytest.mark.parametrize("seed", range(100))
def test_scientific_equivalence_reference_dispatchers_persistence_and_resume(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    seed: int,
) -> None:
    """Scientific fields remain exact across all execution and resume paths."""
    config = _config(tmp_path, seed)
    parallel_workers = 2 + (seed % 4)

    first = run_experiment(config, ExecutionConfig(max_workers=parallel_workers))
    total = config.n_realizations * len(config.configurations)
    assert (first.completed, first.skipped, first.failed, first.total) == (
        total,
        0,
        0,
        total,
    )

    protocol = read_json(config.experiment_dir / "protocol.json")
    protocol_sha256 = str(protocol["protocol_sha256"])
    common_inputs: dict[int, CommonInput] = {}
    common_bytes: dict[int, bytes] = {}
    for realization_id in range(config.n_realizations):
        common_path = (
            config.experiment_dir
            / "raw"
            / f"realization_{realization_id:03d}"
            / "common_inputs.npz"
        )
        randomness, tiebreak, common_hash = load_and_validate_common(
            common_path, config, realization_id, protocol_sha256
        )
        common_inputs[realization_id] = CommonInput(
            randomness=randomness,
            mobility_tiebreak=tiebreak,
            common_hash=common_hash,
        )
        common_bytes[realization_id] = common_path.read_bytes()

    items = _items(config, common_inputs)
    serial = _run_kernel_grid(config, items, common_inputs, max_workers=1)
    parallel = _run_kernel_grid(
        config,
        items,
        common_inputs,
        max_workers=parallel_workers,
    )
    for identity in (item.identity for item in items):
        _assert_arrays_equal(
            serial[identity],
            parallel[identity],
            context=f"seed={seed}, identity={identity}, serial-vs-parallel",
        )

    persisted_bytes: dict[ScenarioIdentity, bytes] = {}
    manifest = read_json(config.experiment_dir / "manifest.json")
    for item in items:
        identity = item.identity
        key = item.key
        reference = run_simulation(
            config.simulation_config(key),
            randomness=common_inputs[identity.realization_id].randomness,
            required_snapshot_steps=config.required_snapshot_steps,
        )
        reference_view = scenario_output_view_from_result(
            reference,
            identity.realization_id,
            key,
            protocol_sha256,
            item.common_hash,
        ).as_dict()
        _assert_arrays_equal(
            serial[identity],
            reference_view,
            context=f"seed={seed}, identity={identity}, serial-vs-reference",
        )
        _assert_arrays_equal(
            parallel[identity],
            reference_view,
            context=f"seed={seed}, identity={identity}, parallel-vs-reference",
        )

        artifact = scenario_output_path(config.experiment_dir, identity)
        persisted_bytes[identity] = artifact.read_bytes()
        reloaded = load_npz(artifact)
        _assert_arrays_equal(
            reloaded,
            reference_view,
            context=f"seed={seed}, identity={identity}, persisted-vs-reference",
        )
        assert np.isfinite(reloaded["duration_seconds"]).item()
        assert reloaded["duration_seconds"].item() >= 0.0
        assert reloaded["common_randomness_sha256"].item() == item.common_hash
        manifest_entry = manifest["realizations"][f"{identity.realization_id:03d}"][
            "configurations"
        ][identity.configuration_tag]
        assert manifest_entry["common_randomness_sha256"] == item.common_hash
        assert manifest_entry["protocol_sha256"] == protocol_sha256

    # A valid resume must not invoke a numerical worker and must preserve all
    # reloaded scientific artifacts, including their original durations.
    def fail_if_resimulated(*args: object, **kwargs: object) -> object:
        raise AssertionError("a valid scientific artifact was resimulated")

    monkeypatch.setattr(runner_module, "execute_numba_batch", fail_if_resimulated)
    resumed = run_experiment(config, ExecutionConfig(max_workers=1))
    assert (resumed.completed, resumed.skipped, resumed.failed, resumed.total) == (
        0,
        total,
        0,
        total,
    )
    for item in items:
        assert item.output_path.read_bytes() == persisted_bytes[item.identity]
    for realization_id, before in common_bytes.items():
        common_path = (
            config.experiment_dir
            / "raw"
            / f"realization_{realization_id:03d}"
            / "common_inputs.npz"
        )
        assert common_path.read_bytes() == before

