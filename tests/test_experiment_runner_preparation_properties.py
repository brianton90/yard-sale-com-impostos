from pathlib import Path

import numpy as np
import pytest

from experiments import runner as runner_module
from experiments.configuration import ExperimentConfig, protocol_document
from experiments.manifest import ManifestManager
from experiments.randomization import common_randomness_sha256
from experiments.storage import atomic_write_npz, load_npz, read_json
from experiments.validation import common_metadata, load_and_validate_common


def _generated_config(tmp_path: Path, seed: int) -> ExperimentConfig:
    """Create a small valid experimental configuration from one property seed."""
    rng = np.random.default_rng(seed)
    n_steps = int(rng.integers(4, 8))
    return ExperimentConfig(
        experiment_id=f"common-preparation-property-{seed}",
        results_root=str(tmp_path),
        n_realizations=int(rng.integers(2, 4)),
        n_agents=int(rng.choice(np.array([10, 15, 20], dtype=np.int64))),
        n_steps=n_steps,
        base_seed=int(rng.integers(0, 2**31)),
        transient_start=1,
        analysis_end=n_steps,
        mobility_delta=1,
        snapshot_interval=int(rng.integers(1, 3)),
    )


def _prepare_manager(
    config: ExperimentConfig,
) -> tuple[ManifestManager, str, list[np.random.SeedSequence]]:
    experiment_dir = config.experiment_dir
    experiment_dir.mkdir(parents=True)
    protocol_hash = str(protocol_document(config)["protocol_sha256"])
    manager = ManifestManager.create(experiment_dir, config, protocol_hash)
    seeds = list(np.random.SeedSequence(config.base_seed).spawn(config.n_realizations))
    return manager, protocol_hash, seeds


# Feature: parallel-scenario-execution, Property 8: Preparação única da Entrada_Comum antes do despacho
@pytest.mark.parametrize("seed", range(100))
def test_common_preparation_is_single_deterministic_immutable_and_isolated(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    seed: int,
) -> None:
    config = _generated_config(tmp_path, seed)
    manager, protocol_hash, realization_seeds = _prepare_manager(config)
    generated: list[int] = []
    original_generate = runner_module.generate_realization_randomness

    def generate_once(
        realization_seed: np.random.SeedSequence,
        n_agents: int,
        n_steps: int,
    ) -> tuple[object, np.ndarray]:
        generated.append(len(generated))
        return original_generate(realization_seed, n_agents, n_steps)

    monkeypatch.setattr(runner_module, "generate_realization_randomness", generate_once)
    loaded, failures, errors = runner_module._prepare_common_inputs(
        config=config,
        experiment_dir=config.experiment_dir,
        protocol_sha256=protocol_hash,
        manifest_manager=manager,
        manifest_path=manager.manifest_path,
        realization_seeds=realization_seeds,
    )

    assert failures == []
    assert errors == []
    assert set(loaded) == set(range(config.n_realizations))
    assert generated == list(range(config.n_realizations))

    common_paths = tuple(
        config.experiment_dir.glob("raw/realization_*/common_inputs.npz")
    )
    assert len(common_paths) == config.n_realizations
    first_bytes = {path: path.read_bytes() for path in common_paths}
    first_hashes: dict[int, str] = {}
    for realization_id, common in loaded.items():
        expected_hash = common_randomness_sha256(
            common.randomness,
            common.mobility_tiebreak,
            common_metadata(config, realization_id),
        )
        assert common.common_hash == expected_hash
        first_hashes[realization_id] = common.common_hash
        for array in (
            common.randomness.aversion,
            common.randomness.pairs,
            common.randomness.first_agent_wins,
            common.mobility_tiebreak,
        ):
            assert array.flags.writeable is False
            with pytest.raises(ValueError):
                array.flat[0] = array.flat[0]

    # A resume reuses every validated file and does not generate a second input.
    loaded_again, failures_again, errors_again = runner_module._prepare_common_inputs(
        config=config,
        experiment_dir=config.experiment_dir,
        protocol_sha256=protocol_hash,
        manifest_manager=manager,
        manifest_path=manager.manifest_path,
        realization_seeds=realization_seeds,
    )
    assert generated == list(range(config.n_realizations))
    assert failures_again == []
    assert errors_again == []
    assert {
        realization_id: common.common_hash
        for realization_id, common in loaded_again.items()
    } == first_hashes
    assert {path: path.read_bytes() for path in common_paths} == first_bytes

    # Corrupting one realization is rejected, while unrelated realizations remain usable.
    failed_realization = seed % config.n_realizations
    unaffected_realization = (failed_realization + 1) % config.n_realizations
    failed_path = (
        config.experiment_dir
        / "raw"
        / f"realization_{failed_realization:03d}"
        / "common_inputs.npz"
    )
    failed_data = load_npz(failed_path)
    failed_data["common_randomness_sha256"] = np.array("0" * 64)
    atomic_write_npz(failed_path, **failed_data)

    with pytest.raises(ValueError, match="hash de aleatoriedade comum inválido"):
        load_and_validate_common(
            failed_path,
            config,
            failed_realization,
            protocol_hash,
        )

    resumed_loaded, preparation_failures, preparation_errors = (
        runner_module._prepare_common_inputs(
            config=config,
            experiment_dir=config.experiment_dir,
            protocol_sha256=protocol_hash,
            manifest_manager=manager,
            manifest_path=manager.manifest_path,
            realization_seeds=realization_seeds,
        )
    )
    assert set(resumed_loaded) == set(range(config.n_realizations)) - {failed_realization}
    assert all(identity.realization_id == failed_realization for identity in preparation_failures)
    assert len(preparation_failures) == len(config.configurations)
    assert len(preparation_errors) == 1
    assert preparation_errors[0]
    assert resumed_loaded[unaffected_realization].common_hash == first_hashes[unaffected_realization]
    assert all(
        entry["status"] == "failed"
        for entry in read_json(manager.manifest_path)["realizations"][f"{failed_realization:03d}"]["configurations"].values()
    )
