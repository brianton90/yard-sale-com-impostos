"""Property 8: equivalência científica entre execução isolada e conjunta.

**Validates: Requirements 5.1, 5.2, 5.3**
"""
import csv
from pathlib import Path

import numpy as np
import pytest

from analysis.pilot_reporting import generate_pilot_report
from config import REGIMES
from experiments.configuration import ExperimentConfig
from experiments.pilot_configuration import PilotConfig, load_stability_margins
from experiments.pilot_runner import run_pilot
from experiments.runner import run_experiment

EXAMPLE = Path(__file__).resolve().parents[1] / "config" / "stability_margins.example.json"
N_REALIZATIONS = 2
N_AGENTS = 20
N_STEPS = 8
SEEDS = (11, 2025)
COMPARED = (
    "gini", "max_share", "volume", "revenue",
    "history_wealth", "final_wealth", "common_randomness_sha256",
)


def _experiment(root: Path, seed: int, regime: str | None) -> ExperimentConfig:
    return ExperimentConfig(
        experiment_id=f"equiv-{seed}",
        results_root=str(root / ("joint" if regime is None else regime)),
        n_realizations=N_REALIZATIONS,
        n_agents=N_AGENTS,
        n_steps=N_STEPS,
        base_seed=seed,
        transient_start=4,
        analysis_end=N_STEPS,
        mobility_delta=2,
        snapshot_interval=4,
        regime=regime,
    )


def _pilot(root: Path, seed: int, regime: str | None) -> PilotConfig:
    return PilotConfig(
        pilot_id=f"equiv-{seed}",
        results_root=str(root / ("joint" if regime is None else regime)),
        n_realizations=N_REALIZATIONS,
        n_agents=N_AGENTS,
        t_horizon=N_STEPS,
        snapshot_interval=4,
        base_seed=seed,
        regime=regime,
    )


def _load_raw(directory: Path, tag: str) -> list[dict[str, np.ndarray]]:
    loaded = []
    for realization in range(N_REALIZATIONS):
        with np.load(directory / "raw" / f"realization_{realization:03d}" / f"{tag}.npz") as data:
            loaded.append({name: np.array(data[name]) for name in COMPARED})
    return loaded


def _assert_same_raw(joint_dir: Path, isolated_dir: Path, config: ExperimentConfig | PilotConfig) -> None:
    keys = [key for key in config.configurations]
    assert keys
    for key in keys:
        joint = _load_raw(joint_dir, key.tag)
        isolated = _load_raw(isolated_dir, key.tag)
        for joint_data, isolated_data in zip(joint, isolated):
            for name in COMPARED:
                assert np.array_equal(joint_data[name], isolated_data[name]), (key.tag, name)


def _status_table(pilot_dir: Path) -> dict[tuple[str, str], tuple[str, str]]:
    path = pilot_dir / "tables" / "stability_status.csv"
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    return {
        (row["configuration_tag"], row["metric"]): (row["metric_status"], row["joint_status"])
        for row in rows
    }


@pytest.mark.parametrize("seed", SEEDS)
def test_experiment_isolated_equals_joint(tmp_path: Path, seed: int) -> None:
    joint_config = _experiment(tmp_path, seed, None)
    assert run_experiment(joint_config).failed == 0
    for regime in REGIMES:
        isolated_config = _experiment(tmp_path, seed, regime)
        assert run_experiment(isolated_config).failed == 0
        _assert_same_raw(joint_config.experiment_dir, isolated_config.experiment_dir, isolated_config)
        # a realização comum também coincide byte a byte nos arrays
        for realization in range(N_REALIZATIONS):
            name = f"realization_{realization:03d}"
            with np.load(joint_config.experiment_dir / "raw" / name / "common_inputs.npz") as a, \
                    np.load(isolated_config.experiment_dir / "raw" / name / "common_inputs.npz") as b:
                assert set(a.files) == set(b.files)
                # protocol_sha256 difere por desenho: o protocolo inclui o regime
                for field in set(a.files) - {"protocol_sha256"}:
                    assert np.array_equal(a[field], b[field]), field


@pytest.mark.parametrize("seed", SEEDS)
def test_pilot_isolated_equals_joint(tmp_path: Path, seed: int) -> None:
    margins = load_stability_margins(EXAMPLE)
    joint_config = _pilot(tmp_path, seed, None)
    assert run_pilot(joint_config, margins).failed == 0
    generate_pilot_report(joint_config.pilot_dir)
    joint_status = _status_table(joint_config.pilot_dir)
    for regime in REGIMES:
        isolated_config = _pilot(tmp_path, seed, regime)
        assert run_pilot(isolated_config, margins).failed == 0
        _assert_same_raw(joint_config.pilot_dir, isolated_config.pilot_dir, isolated_config)
        generate_pilot_report(isolated_config.pilot_dir)
        isolated_status = _status_table(isolated_config.pilot_dir)
        assert isolated_status
        for entry, statuses in isolated_status.items():
            assert joint_status[entry] == statuses, entry
