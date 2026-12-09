from pathlib import Path

import numpy as np
import pytest

from experiments import runner as runner_module
from experiments.configuration import (
    ExperimentConfig,
    ScenarioIdentity,
    ScenarioWorkItem,
    protocol_document,
    scenario_output_path,
)
from experiments.manifest import ManifestManager
from experiments.numba_kernel import BatchOutputs, allocate_batch_outputs
from experiments.storage import load_npz, read_json


_BOUNDARIES = (
    "validation",
    "staged_write",
    "staged_validation",
    "publication",
    "manifest_completion",
)
_TARGET_TAGS = (
    "wealth_tau0.05",
    "wealth_tau0.1",
    "wealth_tau0.2",
    "wealth_tau0.3",
    "transaction_tau0.05",
)


def _config(tmp_path: Path, seed: int) -> ExperimentConfig:
    return ExperimentConfig(
        experiment_id=f"finalization-{seed}",
        results_root=str(tmp_path),
        n_realizations=2,
        n_agents=10,
        n_steps=4,
        base_seed=seed,
        transient_start=1,
        analysis_end=4,
        mobility_delta=1,
        snapshot_interval=2,
    )


def _items(config: ExperimentConfig) -> tuple[ScenarioWorkItem, ...]:
    items = []
    for tag in ("none", *_TARGET_TAGS):
        key = next(key for key in config.configurations if key.tag == tag)
        identity = ScenarioIdentity(0, tag)
        items.append(
            ScenarioWorkItem(
                identity=identity,
                key=key,
                output_path=scenario_output_path(config.experiment_dir, identity),
                common_hash="fixture-placeholder",
            )
        )
    return tuple(items)


def _prepare_fixture(
    tmp_path: Path,
    seed: int,
) -> tuple[ExperimentConfig, tuple[ScenarioWorkItem, ...], ManifestManager, tuple[BatchOutputs, str]]:
    config = _config(tmp_path, seed)
    protocol_sha256 = str(protocol_document(config)["protocol_sha256"])
    common_hash = "a" * 64
    raw_items = _items(config)
    items = tuple(
        ScenarioWorkItem(
            identity=item.identity,
            key=item.key,
            output_path=item.output_path,
            common_hash=common_hash,
        )
        for item in raw_items
    )

    snapshot_steps = np.array(
        sorted(
            set(range(0, config.n_steps + 1, config.snapshot_interval))
            | set(config.required_snapshot_steps)
        ),
        dtype=np.int64,
    )
    outputs = allocate_batch_outputs(
        len(items), config.n_agents, config.n_steps, len(snapshot_steps)
    )
    outputs.history_wealth.fill(config.initial_wealth)
    outputs.gini.fill(0.0)
    outputs.max_share.fill(1.0 / config.n_agents)
    outputs.volume.fill(0.0)
    outputs.revenue.fill(0.0)
    outputs.final_cash.fill(0.0)
    outputs.final_total_wealth.fill(config.n_agents * config.initial_wealth)
    outputs.final_mean_wealth.fill(config.initial_wealth)
    outputs.final_median_wealth.fill(config.initial_wealth)
    outputs.final_min_wealth.fill(config.initial_wealth)
    outputs.final_max_wealth.fill(config.initial_wealth)
    outputs.final_gini.fill(0.0)
    outputs.final_max_share.fill(1.0 / config.n_agents)
    outputs.max_conservation_error.fill(0.0)
    outputs.min_wealth_observed.fill(config.initial_wealth)
    outputs.max_cash.fill(0.0)
    outputs.status_code.fill(0)
    outputs.scratch_sorted.fill(config.initial_wealth)

    manager = ManifestManager.create(
        config.experiment_dir,
        config,
        protocol_sha256,
        final_validator=runner_module._final_validator(config, protocol_sha256),
    )
    manager.mark_running(items)
    return config, items, manager, (outputs, protocol_sha256)


# Feature: parallel-scenario-execution, Property 17: Falha de finalização produz estado terminal diagnosticável
@pytest.mark.parametrize("seed", range(100))
def test_finalization_failures_never_publish_invalid_finals_and_preserve_diagnostics(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    seed: int,
) -> None:
    rng = np.random.default_rng(seed)
    config, items, manager, execution = _prepare_fixture(
        tmp_path, int(rng.integers(1, 2**31 - 1))
    )
    outputs, protocol_sha256 = execution
    experiment_dir = config.experiment_dir

    baseline = items[0]
    runner_module._finalize_batch_row(
        outputs,
        0,
        baseline,
        config,
        experiment_dir,
        protocol_sha256,
        manager,
        0.001,
    )
    baseline_bytes = baseline.output_path.read_bytes()

    for row, boundary in enumerate(_BOUNDARIES, start=1):
        item = items[row]
        original_complete = manager.complete

        if boundary == "validation":
            def fail_validation(*args: object, **kwargs: object) -> object:
                raise ValueError("falha de validacao injetada")

            monkeypatch.setattr(runner_module, "validate_scenario_output", fail_validation)
        elif boundary == "staged_write":
            def fail_staged_write(*args: object, **kwargs: object) -> object:
                raise OSError("falha de escrita staged injetada")

            monkeypatch.setattr(runner_module, "create_staged_npz", fail_staged_write)
        elif boundary == "staged_validation":
            def fail_staged_validation(*args: object, **kwargs: object) -> object:
                raise ValueError("falha de validacao staged injetada")

            monkeypatch.setattr(runner_module, "validate_result_file", fail_staged_validation)
        elif boundary == "publication":
            def fail_publication(*args: object, **kwargs: object) -> object:
                raise OSError("falha de publicacao injetada")

            monkeypatch.setattr(runner_module, "publish_staged_npz", fail_publication)
        else:
            def fail_manifest_completion(*args: object, **kwargs: object) -> object:
                raise OSError("falha de conclusao do manifesto injetada")

            monkeypatch.setattr(manager, "complete", fail_manifest_completion)

        with pytest.raises(runner_module._FinalizationError) as raised:
            runner_module._finalize_batch_row(
                outputs,
                row,
                item,
                config,
                experiment_dir,
                protocol_sha256,
                manager,
                0.001,
            )

        runner_module._record_failure(manager, item, raised.value.stage, raised.value.cause)
        entry = read_json(manager.manifest_path)["realizations"]["000"]["configurations"][item.key.tag]
        assert entry["status"] == "failed"
        assert entry["stage"] in {"validation", "write", "publication"}
        assert entry["stage"] == raised.value.stage
        assert entry["error"]
        assert baseline.output_path.read_bytes() == baseline_bytes

        staged_files = tuple(item.output_path.parent.glob(f".{item.output_path.stem}.staged-*.npz"))
        if boundary in {"staged_validation", "publication"}:
            assert len(staged_files) == 1
            assert not item.output_path.exists()
        elif boundary == "manifest_completion":
            assert item.output_path.exists()
            assert not staged_files
            published = load_npz(item.output_path)
            assert published["realization_id"].item() == item.identity.realization_id
            assert published["configuration_tag"].item() == item.identity.configuration_tag
            assert published["protocol_sha256"].item() == protocol_sha256
            assert published["common_randomness_sha256"].item() == item.common_hash
            runner_module._final_validator(config, protocol_sha256)(item.output_path, item)
        else:
            assert not item.output_path.exists()
            assert not staged_files

        monkeypatch.undo()
        manager.complete = original_complete  # type: ignore[method-assign]
