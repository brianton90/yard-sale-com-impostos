from dataclasses import replace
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
    validate_scenario_grid,
)
from experiments.manifest import ManifestManager
from experiments.randomization import CommonInput, pack_common_inputs
from experiments.storage import atomic_write_npz, load_npz
from experiments.validation import load_and_validate_common


def _generated_config(tmp_path: Path, seed: int) -> ExperimentConfig:
    rng = np.random.default_rng(seed)
    n_steps = int(rng.integers(4, 8))
    return ExperimentConfig(
        experiment_id=f"common-binding-property-{seed}",
        results_root=str(tmp_path),
        n_realizations=int(rng.integers(2, 5)),
        n_agents=int(rng.choice(np.array([10, 15, 20], dtype=np.int64))),
        n_steps=n_steps,
        base_seed=int(rng.integers(0, 2**31)),
        transient_start=1,
        analysis_end=n_steps,
        mobility_delta=1,
        snapshot_interval=int(rng.integers(1, 4)),
    )


def _prepare_common_inputs(
    config: ExperimentConfig,
) -> tuple[dict[int, CommonInput], list[np.random.SeedSequence], str, ManifestManager]:
    experiment_dir = config.experiment_dir
    experiment_dir.mkdir(parents=True, exist_ok=True)
    protocol_hash = str(protocol_document(config)["protocol_sha256"])
    manager = ManifestManager.create(experiment_dir, config, protocol_hash)
    realization_seeds = list(
        np.random.SeedSequence(config.base_seed).spawn(config.n_realizations)
    )
    loaded, failures, errors = runner_module._prepare_common_inputs(
        config=config,
        experiment_dir=experiment_dir,
        protocol_sha256=protocol_hash,
        manifest_manager=manager,
        manifest_path=manager.manifest_path,
        realization_seeds=realization_seeds,
    )
    assert failures == []
    assert errors == []
    return loaded, realization_seeds, protocol_hash, manager


def _scenario_items(
    config: ExperimentConfig,
    loaded: dict[int, CommonInput],
) -> tuple[ScenarioWorkItem, ...]:
    keys = {key.tag: key for key in config.configurations}
    return tuple(
        ScenarioWorkItem(
            identity=identity,
            key=keys[identity.configuration_tag],
            output_path=scenario_output_path(config.experiment_dir, identity),
            common_hash=loaded[identity.realization_id].common_hash,
        )
        for identity in validate_scenario_grid(config)
    )


def _assert_packed_scenario_matches_common(
    packed: object,
    row: int,
    item: ScenarioWorkItem,
    loaded: dict[int, CommonInput],
) -> None:
    realization_id = item.identity.realization_id
    common = loaded[realization_id]
    common_index = int(packed.scenario_common_index[row])
    assert int(packed.common_realization_ids[common_index]) == realization_id
    assert packed.scenario_common_hashes[row] == common.common_hash
    np.testing.assert_array_equal(
        packed.aversion[common_index], common.randomness.aversion
    )
    np.testing.assert_array_equal(packed.pairs[common_index], common.randomness.pairs)
    np.testing.assert_array_equal(
        packed.first_agent_wins[common_index], common.randomness.first_agent_wins
    )
    np.testing.assert_array_equal(
        packed.mobility_tiebreak[common_index], common.mobility_tiebreak
    )


# Feature: parallel-scenario-execution, Property 10: Vínculo dos números aleatórios comuns e hashes
@pytest.mark.parametrize("seed", range(100))
def test_common_randomness_is_bound_by_realization_across_resume_and_batch_packing(
    tmp_path: Path,
    seed: int,
) -> None:
    config = _generated_config(tmp_path, seed)
    loaded, realization_seeds, protocol_hash, manager = _prepare_common_inputs(config)
    items = _scenario_items(config, loaded)

    # The canonical grid contains every configuration exactly once per realization.
    assert len(items) == config.n_realizations * len(config.configurations)
    assert len({item.identity for item in items}) == len(items)

    packed = pack_common_inputs(items, loaded)
    assert tuple(packed.common_realization_ids) == tuple(range(config.n_realizations))
    assert packed.unique_realizations == config.n_realizations
    for row, item in enumerate(items):
        _assert_packed_scenario_matches_common(packed, row, item, loaded)

    # Every configuration in one realization must point to one immutable row/hash.
    for realization_id in range(config.n_realizations):
        rows = [
            row
            for row, item in enumerate(items)
            if item.identity.realization_id == realization_id
        ]
        indices = {int(packed.scenario_common_index[row]) for row in rows}
        hashes = {packed.scenario_common_hashes[row] for row in rows}
        assert indices == {realization_id}
        assert hashes == {loaded[realization_id].common_hash}
        assert packed.common_hashes[realization_id] == loaded[realization_id].common_hash

    # Distinct realizations remain independent in both payload and hash.
    for left in range(config.n_realizations):
        for right in range(left + 1, config.n_realizations):
            assert loaded[left].common_hash != loaded[right].common_hash
            assert any(
                not np.array_equal(left_array, right_array)
                for left_array, right_array in (
                    (loaded[left].randomness.aversion, loaded[right].randomness.aversion),
                    (loaded[left].randomness.pairs, loaded[right].randomness.pairs),
                    (
                        loaded[left].randomness.first_agent_wins,
                        loaded[right].randomness.first_agent_wins,
                    ),
                    (loaded[left].mobility_tiebreak, loaded[right].mobility_tiebreak),
                )
            )

    # Re-reading the same files during resume gives byte-identical packed inputs.
    resumed, resumed_seeds, resumed_protocol_hash, resumed_manager = _prepare_common_inputs(
        config
    )
    assert tuple(
        (sequence.entropy, sequence.spawn_key)
        for sequence in resumed_seeds
    ) == tuple(
        (sequence.entropy, sequence.spawn_key)
        for sequence in realization_seeds
    )
    assert resumed_protocol_hash == protocol_hash
    assert resumed_manager.manifest_path == manager.manifest_path
    resumed_packed = pack_common_inputs(items, resumed)
    for field in (
        "common_realization_ids",
        "scenario_common_index",
        "regime_codes",
        "tax_rates",
        "aversion",
        "pairs",
        "first_agent_wins",
        "mobility_tiebreak",
    ):
        np.testing.assert_array_equal(getattr(resumed_packed, field), getattr(packed, field))
    assert resumed_packed.common_hashes == packed.common_hashes
    assert resumed_packed.scenario_common_hashes == packed.scenario_common_hashes

    # Packing bounded batches, as a parallel scheduler does, preserves each identity's link.
    for max_workers in (1, 2, 7, len(config.configurations) + 1):
        for start in range(0, len(items), max_workers):
            batch_items = items[start : start + max_workers]
            batch = pack_common_inputs(batch_items, resumed)
            for row, item in enumerate(batch_items):
                _assert_packed_scenario_matches_common(batch, row, item, resumed)

    # A scenario identity carrying another realization's hash is rejected before packing.
    wrong_hash_item = replace(items[0], common_hash=loaded[1].common_hash)
    with pytest.raises(ValueError, match="hash comum incompatível"):
        pack_common_inputs((wrong_hash_item,), loaded)

    # A persisted realization identity mismatch is rejected before it can be packed.
    mismatch_id = 0
    mismatch_path = (
        config.experiment_dir
        / "raw"
        / f"realization_{mismatch_id:03d}"
        / "common_inputs.npz"
    )
    corrupted = load_npz(mismatch_path)
    corrupted["realization_id"] = np.array(1, dtype=np.int64)
    atomic_write_npz(mismatch_path, **corrupted)
    with pytest.raises(ValueError, match="realização incompatível"):
        load_and_validate_common(
            mismatch_path,
            config,
            mismatch_id,
            protocol_hash,
        )
