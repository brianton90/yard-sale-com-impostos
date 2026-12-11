"""Property 1: filtragem por regime é exata e sem sobreposição.

**Validates: Requirements 1.3, 1.4, 4.2, 5.7**
"""

from pathlib import Path

import numpy as np
import pytest

from config import REGIMES, TAX_GRID
from experiments.configuration import (
    ExperimentConfig,
    build_configurations,
    filter_configurations_by_regime,
)
from experiments.pilot_configuration import PilotConfig

EXPECTED_COUNT = {"none": 1, "wealth": len(TAX_GRID), "transaction": len(TAX_GRID)}
SEEDS = range(25)


def _experiment(tmp_path: Path, rng: np.random.Generator, regime: str | None) -> ExperimentConfig:
    return ExperimentConfig(
        experiment_id=f"regime-filter-{int(rng.integers(0, 10**6))}",
        results_root=str(tmp_path),
        n_realizations=int(rng.integers(2, 6)),
        n_agents=5 * int(rng.integers(1, 10)),
        base_seed=int(rng.integers(0, 10**6)),
        regime=regime,
    )


def _pilot(tmp_path: Path, rng: np.random.Generator, regime: str | None) -> PilotConfig:
    return PilotConfig(
        pilot_id=f"regime-filter-{int(rng.integers(0, 10**6))}",
        results_root=str(tmp_path),
        n_realizations=int(rng.integers(2, 6)),
        n_agents=int(rng.integers(2, 50)),
        t_horizon=int(rng.integers(1, 20)),
        base_seed=int(rng.integers(0, 10**6)),
        regime=regime,
    )


def _check_partition(per_regime: dict[str, tuple], full: tuple) -> None:
    assert len(full) == 9
    for regime, keys in per_regime.items():
        assert len(keys) == EXPECTED_COUNT[regime]
        assert all(key.regime == regime for key in keys)
        # ordem canônica preservada
        assert keys == tuple(key for key in full if key.regime == regime)
    union = [key for keys in per_regime.values() for key in keys]
    assert len(union) == len(full)  # sem duplicata
    assert len(set(union)) == len(union)
    assert set(union) == set(full)  # sem omissão
    # sem sobreposição entre regimes
    for a in REGIMES:
        for b in REGIMES:
            if a != b:
                assert not set(per_regime[a]) & set(per_regime[b])


@pytest.mark.parametrize("seed", SEEDS)
def test_filter_function_is_exact_and_disjoint(seed: int) -> None:
    full = build_configurations(TAX_GRID)
    per_regime = {r: filter_configurations_by_regime(full, r) for r in REGIMES}
    _check_partition(per_regime, full)
    assert filter_configurations_by_regime(full, None) == full


@pytest.mark.parametrize("seed", SEEDS)
def test_experiment_config_filtering_partitions_nine_configurations(
    tmp_path: Path, seed: int
) -> None:
    rng = np.random.default_rng(seed)
    full = _experiment(tmp_path, rng, None).configurations
    per_regime = {r: _experiment(tmp_path, rng, r).configurations for r in REGIMES}
    _check_partition(per_regime, full)
    assert full == build_configurations(TAX_GRID)


@pytest.mark.parametrize("seed", SEEDS)
def test_pilot_config_filtering_partitions_nine_configurations(
    tmp_path: Path, seed: int
) -> None:
    rng = np.random.default_rng(seed)
    full = _pilot(tmp_path, rng, None).configurations
    per_regime = {r: _pilot(tmp_path, rng, r).configurations for r in REGIMES}
    _check_partition(per_regime, full)
    assert full == build_configurations(TAX_GRID)
