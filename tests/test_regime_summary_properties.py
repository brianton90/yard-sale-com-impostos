"""Property 13: contagem de resumo é consistente e determina o código de saída."""
from pathlib import Path

import numpy as np
import pytest

from config import REGIMES
from experiments import pilot_runner as pilot_runner_module
from experiments import runner as runner_module
from experiments.configuration import ExperimentConfig
from experiments.pilot_configuration import PilotConfig, load_stability_margins
from experiments.pilot_runner import run_pilot
from experiments.regime_flow import (
    exit_code_for_failed,
    format_run_summary,
)
from experiments.runner import run_experiment

EXAMPLE = Path(__file__).resolve().parents[1] / "config" / "stability_margins.example.json"
REGIME_VALUES: tuple[str | None, ...] = (None, *REGIMES)
N_REALIZATIONS = 2


def _pilot_config(tmp_path: Path, regime: str | None) -> PilotConfig:
    return PilotConfig(
        pilot_id="summary", results_root=str(tmp_path), n_realizations=N_REALIZATIONS,
        n_agents=20, t_horizon=8, snapshot_interval=4, regime=regime,
    )


def _experiment_config(tmp_path: Path, regime: str | None) -> ExperimentConfig:
    return ExperimentConfig(
        experiment_id="summary", results_root=str(tmp_path), n_realizations=N_REALIZATIONS,
        n_agents=10, n_steps=2, base_seed=7, transient_start=1, analysis_end=2,
        mobility_delta=1, snapshot_interval=2, regime=regime,
    )


def _expected_total(config: PilotConfig | ExperimentConfig) -> int:
    return len(config.configurations) * config.n_realizations


def _assert_summary_line(summary: object, directory: Path, regime: str | None) -> None:
    line = format_run_summary(
        regime, summary.total, summary.completed, summary.skipped, summary.failed, directory,
    )
    assert f"regime={'all' if regime is None else regime}" in line
    assert f"total={summary.total}" in line
    assert f"completed={summary.completed}" in line
    assert f"skipped={summary.skipped}" in line
    assert f"failed={summary.failed}" in line
    assert str(directory) in line


# Feature: separate-regime-execution-flows, Property 13: Contagem de resumo é consistente e determina o código de saída
# **Validates: Requirements 12.1, 12.2, 12.3**
@pytest.mark.parametrize("regime", REGIME_VALUES)
def test_pilot_summary_counts_consistent_with_resume(tmp_path: Path, regime: str | None) -> None:
    config = _pilot_config(tmp_path, regime)
    margins = load_stability_margins(EXAMPLE)

    first = run_pilot(config, margins)
    assert first.total == _expected_total(config)
    assert first.total == first.completed + first.skipped + first.failed
    assert (first.completed, first.skipped, first.failed) == (first.total, 0, 0)
    _assert_summary_line(first, first.pilot_dir, regime)
    assert exit_code_for_failed(first.failed) == 0

    second = run_pilot(config, margins)
    assert second.total == first.total
    assert second.total == second.completed + second.skipped + second.failed
    assert (second.completed, second.skipped, second.failed) == (0, second.total, 0)
    _assert_summary_line(second, second.pilot_dir, regime)


@pytest.mark.parametrize("regime", REGIME_VALUES)
def test_experiment_summary_counts_consistent_with_resume(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, regime: str | None
) -> None:
    monkeypatch.setattr(runner_module, "warm_numba_kernels", lambda: None)
    config = _experiment_config(tmp_path, regime)

    first = run_experiment(config)
    assert first.total == _expected_total(config)
    assert first.total == first.completed + first.skipped + first.failed
    assert (first.completed, first.skipped, first.failed) == (first.total, 0, 0)
    _assert_summary_line(first, first.experiment_dir, regime)
    assert exit_code_for_failed(first.failed) == 0

    second = run_experiment(config)
    assert second.total == first.total
    assert second.total == second.completed + second.skipped + second.failed
    assert (second.completed, second.skipped, second.failed) == (0, second.total, 0)
    _assert_summary_line(second, second.experiment_dir, regime)


def _boom(*args: object, **kwargs: object) -> None:
    raise RuntimeError("falha de kernel injetada")


@pytest.mark.parametrize("regime", REGIME_VALUES)
def test_pilot_injected_failure_counts_as_failed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, regime: str | None
) -> None:
    monkeypatch.setattr(pilot_runner_module, "execute_numba_batch", _boom)
    config = _pilot_config(tmp_path, regime)

    summary = run_pilot(config, load_stability_margins(EXAMPLE))

    assert summary.total == _expected_total(config)
    assert summary.total == summary.completed + summary.skipped + summary.failed
    assert summary.failed > 0
    assert exit_code_for_failed(summary.failed) == 1
    _assert_summary_line(summary, summary.pilot_dir, regime)


@pytest.mark.parametrize("regime", REGIME_VALUES)
def test_experiment_injected_failure_counts_as_failed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, regime: str | None
) -> None:
    monkeypatch.setattr(runner_module, "warm_numba_kernels", lambda: None)
    monkeypatch.setattr(runner_module, "execute_numba_batch", _boom)
    config = _experiment_config(tmp_path, regime)

    summary = run_experiment(config)

    assert summary.total == _expected_total(config)
    assert summary.total == summary.completed + summary.skipped + summary.failed
    assert summary.failed > 0
    assert exit_code_for_failed(summary.failed) == 1
    _assert_summary_line(summary, summary.experiment_dir, regime)


@pytest.mark.parametrize("seed", range(50))
def test_summary_line_and_exit_code_over_random_counts(seed: int) -> None:
    rng = np.random.default_rng(seed)
    completed, skipped, failed = (int(v) for v in rng.integers(0, 40, size=3))
    if seed % 3 == 0:
        failed = 0
    total = completed + skipped + failed
    regime = REGIME_VALUES[seed % len(REGIME_VALUES)]
    directory = Path(f"Results/dir-{seed}")

    line = format_run_summary(regime, total, completed, skipped, failed, directory)

    assert f"regime={'all' if regime is None else regime}," in line
    assert f"total={total}," in line
    assert f"completed={completed}," in line
    assert f"skipped={skipped}," in line
    assert f"failed={failed}," in line
    assert str(directory) in line
    assert exit_code_for_failed(failed) == (1 if failed > 0 else 0)
    assert (exit_code_for_failed(failed) != 0) == (failed > 0)
