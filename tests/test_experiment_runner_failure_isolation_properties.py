from pathlib import Path
from typing import Any

import numpy as np
import pytest

from experiments import runner as runner_module
from experiments.configuration import (
    ExecutionConfig,
    ExperimentConfig,
    ScenarioIdentity,
    ScenarioWorkItem,
    scenario_output_path,
)
from experiments.manifest import ManifestManager
from experiments.numba_kernel import BatchOutputs, allocate_batch_outputs
from experiments.storage import DirectoryLease, read_json


_RETRY_TAGS = (
    "none",
    "wealth_tau0.05",
    "wealth_tau0.1",
)
_PRESERVED_TAG = "transaction_tau0.3"


def _config(tmp_path: Path, seed: int) -> ExperimentConfig:
    return ExperimentConfig(
        experiment_id=f"scenario-failure-property-{seed}",
        results_root=str(tmp_path),
        n_realizations=2,
        n_agents=10,
        n_steps=2,
        base_seed=seed,
        transient_start=1,
        analysis_end=2,
        mobility_delta=1,
        snapshot_interval=2,
    )


def _identity_from_packed(packed: Any, row: int) -> ScenarioIdentity:
    realization_index = int(packed.scenario_common_index[row])
    realization_id = int(packed.common_realization_ids[realization_index])
    regime_code = int(packed.regime_codes[row])
    regime = ("none", "wealth", "transaction")[regime_code]
    tax_rate = float(packed.tax_rates[row])
    if regime == "none":
        tag = "none"
    else:
        tag = f"{regime}_tau{tax_rate:g}"
    return ScenarioIdentity(realization_id, tag)


def _valid_outputs(
    batch_size: int,
    config: ExperimentConfig,
) -> BatchOutputs:
    snapshot_steps = sorted(
        set(range(0, config.n_steps + 1, config.snapshot_interval))
        | set(config.required_snapshot_steps)
        | {0, config.n_steps}
    )
    outputs = allocate_batch_outputs(
        batch_size,
        config.n_agents,
        config.n_steps,
        len(snapshot_steps),
    )
    wealth = np.full(config.n_agents, config.initial_wealth, dtype=np.float64)
    outputs.history_wealth[:] = wealth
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
    outputs.scratch_sorted[:] = wealth
    return outputs


class _TrackingScheduler(runner_module.BoundedScenarioScheduler):
    instances: list["_TrackingScheduler"] = []

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.instances.append(self)


# Feature: parallel-scenario-execution, Property 23: Isolamento e terminalidade diante de falha de cenário
@pytest.mark.parametrize("seed", range(100))
def test_scenario_failures_are_isolated_and_retried_serially(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    seed: int,
) -> None:
    rng = np.random.default_rng(seed)
    config = _config(tmp_path, int(rng.integers(1, 2**31 - 1)))
    monkeypatch.setattr(runner_module, "warm_numba_kernels", lambda: None)
    monkeypatch.setattr(runner_module, "BoundedScenarioScheduler", _TrackingScheduler)
    _TrackingScheduler.instances.clear()

    phase = "initial"
    batch_failure_injected = False
    calls: list[tuple[str, int, int, tuple[ScenarioIdentity, ...]]] = []

    def execute_batch(
        packed: Any,
        max_workers: int,
        *,
        initial_wealth: float,
        snapshot_steps: np.ndarray,
    ) -> BatchOutputs:
        nonlocal batch_failure_injected
        identities = tuple(
            _identity_from_packed(packed, row) for row in range(packed.batch_size)
        )
        calls.append((phase, packed.batch_size, max_workers, identities))
        if (
            phase == "resume"
            and packed.batch_size > 1
            and not batch_failure_injected
        ):
            batch_failure_injected = True
            assert ScenarioIdentity(0, "wealth_tau0.05") in identities
            raise RuntimeError("falha de kernel do batch injetada")

        outputs = _valid_outputs(packed.batch_size, config)
        if phase == "resume" and packed.batch_size == 1:
            identity = identities[0]
            if identity == ScenarioIdentity(0, "wealth_tau0.05"):
                outputs.status_code[0] = 1
        return outputs

    monkeypatch.setattr(runner_module, "execute_numba_batch", execute_batch)
    original_finalize = runner_module._finalize_batch_row

    def finalize_with_injected_failure(*args: Any, **kwargs: Any) -> None:
        item = args[2]
        if phase == "resume" and item.identity == ScenarioIdentity(0, "wealth_tau0.1"):
            raise runner_module._FinalizationError(
                "publication", RuntimeError("falha de finalização injetada")
            )
        original_finalize(*args, **kwargs)

    monkeypatch.setattr(runner_module, "_finalize_batch_row", finalize_with_injected_failure)

    runner_module._preflight(config, ExecutionConfig(max_workers=3))
    lease = DirectoryLease.acquire(config.experiment_dir)
    try:
        experiment_dir, protocol, _ = runner_module._prepare_experiment(config)
        protocol_sha256 = str(protocol["protocol_sha256"])
        manifest_path = experiment_dir / "manifest.json"
        manager = ManifestManager(
            manifest_path,
            config,
            protocol_sha256,
            final_validator=runner_module._final_validator(config, protocol_sha256),
        )
        manager.create_initial()
        realization_seeds = list(
            np.random.SeedSequence(config.base_seed).spawn(config.n_realizations)
        )
        common_inputs, preparation_failures, preparation_errors = (
            runner_module._prepare_common_inputs(
                config=config,
                experiment_dir=experiment_dir,
                protocol_sha256=protocol_sha256,
                manifest_manager=manager,
                manifest_path=manifest_path,
                realization_seeds=realization_seeds,
            )
        )
        assert not preparation_failures
        assert not preparation_errors
        key = next(
            key for key in config.configurations if key.tag == _PRESERVED_TAG
        )
        identity = ScenarioIdentity(0, _PRESERVED_TAG)
        preserved_item = runner_module.ScenarioWorkItem(
            identity=identity,
            key=key,
            output_path=scenario_output_path(experiment_dir, identity),
            common_hash=common_inputs[0].common_hash,
        )
        manager.mark_running([preserved_item])
        preserved_outputs = _valid_outputs(1, config)
        original_finalize(
            preserved_outputs,
            0,
            preserved_item,
            config,
            experiment_dir,
            protocol_sha256,
            manager,
            0.0,
        )
        preserved_path = preserved_item.output_path
        preserved_bytes = preserved_path.read_bytes()
    finally:
        lease.release()

    phase = "resume"
    resumed = runner_module.run_experiment(config, ExecutionConfig(max_workers=3))

    total = config.n_realizations * len(config.configurations)
    assert (resumed.completed, resumed.skipped, resumed.failed, resumed.total) == (
        total - 3,
        1,
        2,
        total,
    )
    assert [failure.identity for failure in resumed.failures] == [
        ScenarioIdentity(0, "wealth_tau0.05"),
        ScenarioIdentity(0, "wealth_tau0.1"),
    ]
    assert all(failure.stage and failure.cause for failure in resumed.failures)
    assert [failure.identity for failure in resumed.failures] == sorted(
        failure.identity for failure in resumed.failures
    )

    final_manifest = read_json(manifest_path)
    resumed_entries = final_manifest["realizations"]["000"]["configurations"]
    assert resumed_entries["none"]["status"] == "completed"
    assert resumed_entries["wealth_tau0.05"]["status"] == "failed"
    assert resumed_entries["wealth_tau0.1"]["status"] == "failed"
    for tag in _RETRY_TAGS[1:]:
        assert resumed_entries[tag]["stage"]
        assert resumed_entries[tag]["error"]

    assert (
        config.experiment_dir
        / "raw"
        / "realization_000"
        / "none.npz"
    ).is_file()
    assert not (
        config.experiment_dir
        / "raw"
        / "realization_000"
        / "wealth_tau0.05.npz"
    ).exists()
    assert not (
        config.experiment_dir
        / "raw"
        / "realization_000"
        / "wealth_tau0.1.npz"
    ).exists()
    assert preserved_path.read_bytes() == preserved_bytes

    resume_calls = [call for call in calls if call[0] == "resume"]
    assert [call[1:3] for call in resume_calls[:4]] == [
        (3, 3),
        (1, 1),
        (1, 1),
        (1, 1),
    ]
    assert sum(call[1:3] == (1, 1) for call in resume_calls) == 3
    assert all(call[1] <= 3 for call in resume_calls)
    assert _TrackingScheduler.instances[-1].idle
    assert _TrackingScheduler.instances[-1].in_flight_count == 0
