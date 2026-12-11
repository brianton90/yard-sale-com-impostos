"""Property 14: planejamento de memória considera só o próprio regime.

**Validates: Requirements 7.6, 7.7**
"""
# Feature: separate-regime-execution-flows, Property 14: Planejamento de memória considera só o próprio regime
from math import ceil
from pathlib import Path

import numpy as np
import pytest

from config import REGIMES
from experiments import pilot_memory as pilot_memory_module
from experiments import experiment_memory as experiment_memory_module
from experiments import pilot_runner as pilot_runner_module
from experiments import runner as runner_module
from experiments.configuration import (
    ExecutionConfig,
    ExperimentConfig,
    estimate_batch_memory,
)
from experiments.pilot_configuration import PilotConfig, load_stability_margins
from experiments.pilot_memory import estimate_pilot_memory, plan_pilot_memory
from experiments.experiment_memory import plan_experiment_memory
from experiments.pilot_runner import run_pilot
from experiments.runner import run_experiment

EXAMPLE = Path(__file__).resolve().parents[1] / "config" / "stability_margins.example.json"
EXPECTED_SIZE = {"none": 1, "wealth": 4, "transaction": 4}
N_CASES = 100
GIB = 1 << 30


def _random_params(seed: int) -> tuple[int, int, int, int, str]:
    rng = np.random.default_rng(seed)
    n_realizations = int(rng.integers(2, 13))
    n_agents = 5 * int(rng.integers(1, 9))
    n_steps_half = int(rng.integers(2, 9))
    workers = int(rng.integers(1, 40))
    regime = REGIMES[int(rng.integers(0, len(REGIMES)))]
    return n_realizations, n_agents, n_steps_half, workers, regime


def _experiment(tmp_path: Path, regime: str | None, r: int, n: int, t: int) -> ExperimentConfig:
    return ExperimentConfig(
        experiment_id="mem",
        results_root=str(tmp_path),
        n_realizations=r,
        n_agents=n,
        n_steps=t,
        transient_start=t // 2,
        analysis_end=t,
        mobility_delta=1,
        snapshot_interval=max(1, t // 2),
        regime=regime,
    )


def _pilot(tmp_path: Path, regime: str | None, r: int, n: int, t: int) -> PilotConfig:
    return PilotConfig(
        pilot_id="mem",
        results_root=str(tmp_path),
        n_realizations=r,
        n_agents=n,
        t_horizon=t,
        regime=regime,
    )


def test_regime_configuration_sizes_are_one_or_four() -> None:
    assert set(REGIMES) == set(EXPECTED_SIZE)


def test_experiment_planning_uses_regime_grid_size(tmp_path: Path) -> None:
    for seed in range(N_CASES):
        r, n, t2, workers, regime = _random_params(seed)
        config = _experiment(tmp_path, regime, r, n, 2 * t2)
        size = EXPECTED_SIZE[regime]
        assert len(config.configurations) == size
        execution = ExecutionConfig(max_workers=workers)
        grid = r * size
        estimate = estimate_batch_memory(config, execution)
        assert estimate.batch_size == min(workers, grid)
        assert estimate.worst_case_unique_realizations == min(workers, grid, r)
        plan = plan_experiment_memory(config, execution)
        expected_u = min(r, ceil((workers - 1) / size) + 1)
        assert plan.requested_max_unique_realizations == expected_u
        assert plan.estimate.batch_size == min(workers, grid)
        # Nunca o grid de 9 configurações.
        assert plan.estimate.batch_size <= min(workers, r * 9)
        if grid < min(workers, r * 9):
            assert plan.estimate.batch_size < min(workers, r * 9)


def test_pilot_planning_uses_regime_grid_size(tmp_path: Path) -> None:
    for seed in range(N_CASES):
        r, n, t2, workers, regime = _random_params(seed)
        config = _pilot(tmp_path, regime, r, n, 2 * t2)
        size = EXPECTED_SIZE[regime]
        assert len(config.configurations) == size
        grid = r * size
        estimate = estimate_pilot_memory(config, workers, 1)
        assert estimate.batch_size == min(workers, grid)
        plan = plan_pilot_memory(config, ExecutionConfig(max_workers=workers))
        assert plan.estimate.batch_size == min(workers, grid)


@pytest.mark.parametrize("regime", ["none", "wealth", "transaction"])
def test_pilot_unique_realization_bound_uses_regime_size(
    tmp_path: Path, regime: str
) -> None:
    """U máximo deve depender de |configurações do regime|, não de 9.

    Hoje ``plan_pilot_memory`` usa a constante ``_SCENARIOS_PER_REALIZATION = 9``;
    para regimes com 1 ou 4 configurações isso subestima U (ver relatório).
    """
    size = EXPECTED_SIZE[regime]
    config = _pilot(tmp_path, regime, 12, 20, 10)
    plan = plan_pilot_memory(config, ExecutionConfig(max_workers=10))
    assert plan.requested_max_unique_realizations == min(12, ceil(9 / size) + 1)


def _tiny_budget(monkeypatch: pytest.MonkeyPatch) -> None:
    for module in (pilot_memory_module, experiment_memory_module):
        monkeypatch.setattr(module, "read_available_memory_bytes", lambda: 1 << 20)


def _forbid_lease_and_warmup(monkeypatch: pytest.MonkeyPatch, module: object) -> list[str]:
    events: list[str] = []

    def lease(path: Path) -> object:
        events.append("lease")
        raise AssertionError("lease não deve ser adquirido")

    def warmup() -> None:
        events.append("warmup")
        raise AssertionError("warm-up não deve ocorrer")

    monkeypatch.setattr(module.DirectoryLease, "acquire", lease)  # type: ignore[attr-defined]
    monkeypatch.setattr(module, "warm_numba_kernels", warmup)  # type: ignore[attr-defined]
    return events


@pytest.mark.parametrize("regime", REGIMES)
def test_pilot_memory_failure_creates_no_lease_or_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, regime: str
) -> None:
    root = tmp_path / "root"
    root.mkdir()
    config = _pilot(root, regime, 3, 20, 4)
    margins = load_stability_margins(EXAMPLE)
    _tiny_budget(monkeypatch)
    events = _forbid_lease_and_warmup(monkeypatch, pilot_runner_module)
    expected = None
    with pytest.raises(ValueError, match="memória insuficiente para o piloto") as direct:
        plan_pilot_memory(config, ExecutionConfig(max_workers=2))
    expected = str(direct.value)
    with pytest.raises(ValueError) as raised:
        run_pilot(config, margins, ExecutionConfig(max_workers=2))
    assert str(raised.value) == expected
    assert events == []
    assert not config.pilot_dir.exists()
    assert list(root.iterdir()) == []
    assert not any(tmp_path.glob("*.lease"))


@pytest.mark.parametrize("regime", REGIMES)
def test_experiment_memory_failure_creates_no_lease_or_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, regime: str
) -> None:
    root = tmp_path / "root"
    root.mkdir()
    config = _experiment(root, regime, 3, 20, 8)
    _tiny_budget(monkeypatch)
    events = _forbid_lease_and_warmup(monkeypatch, runner_module)
    with pytest.raises(MemoryError, match="memória insuficiente para o experimento") as direct:
        plan_experiment_memory(config, ExecutionConfig(max_workers=2))
    with pytest.raises(MemoryError) as raised:
        run_experiment(config, ExecutionConfig(max_workers=2))
    assert str(raised.value) == str(direct.value)
    assert events == []
    assert not config.experiment_dir.exists()
    assert list(root.iterdir()) == []
