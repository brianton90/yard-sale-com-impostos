"""Property 3: executar um fluxo nunca altera outro diretório de fluxo nem o Legacy_Directory."""
import os
from pathlib import Path
from typing import Callable

import numpy as np
import pytest

from experiments import pilot_runner as pilot_runner_module
from experiments import runner as runner_module
from experiments.configuration import ExperimentConfig
from experiments.pilot_configuration import PilotConfig, load_stability_margins
from experiments.pilot_runner import run_pilot
from experiments.regime_flow import REGIMES_SUBDIRECTORY
from experiments.runner import run_experiment

MARGINS_PATH = Path(__file__).resolve().parents[1] / "config" / "stability_margins.example.json"
REGIME_VALUES: tuple[str | None, ...] = (None, "wealth", "transaction")
OLD_MTIME_NS = 1_500_000_000_000_000_000

Snapshot = dict[str, tuple[str, bytes | None, int | None]]


def _snapshot(root: Path, exclude: Path | None = None) -> Snapshot:
    """Caminho relativo -> (tipo, bytes, mtime_ns); mtime de diretórios não é comparado."""
    state: Snapshot = {}
    if not root.exists():
        return state
    for path in sorted(root.rglob("*")):
        if exclude is not None and (path == exclude or exclude in path.parents):
            continue
        relative = path.relative_to(root).as_posix()
        if path.is_dir():
            state[relative] = ("dir", None, None)
        else:
            state[relative] = ("file", path.read_bytes(), path.stat().st_mtime_ns)
    return state


def _write_arbitrary(directory: Path, seed: int) -> None:
    """Cria arquivos aleatórios (nomes, aninhamento e bytes) com mtime antigo."""
    rng = np.random.default_rng(seed)
    for index in range(int(rng.integers(2, 6))):
        depth = int(rng.integers(0, 3))
        target = directory.joinpath(*(f"d{int(rng.integers(0, 3))}" for _ in range(depth)))
        target.mkdir(parents=True, exist_ok=True)
        path = target / f"arquivo_{index}.bin"
        path.write_bytes(rng.bytes(int(rng.integers(1, 64))))
        os.utime(path, ns=(OLD_MTIME_NS, OLD_MTIME_NS))


def _experiment(root: Path, regime: str | None, experiment_id: str = "iso") -> ExperimentConfig:
    return ExperimentConfig(
        experiment_id=experiment_id, results_root=str(root), n_realizations=2, n_agents=10,
        n_steps=2, base_seed=7, transient_start=1, analysis_end=2, mobility_delta=1,
        snapshot_interval=2, regime=regime,
    )


def _pilot(root: Path, regime: str | None, pilot_id: str = "iso") -> PilotConfig:
    return PilotConfig(
        pilot_id=pilot_id, results_root=str(root), n_realizations=2, n_agents=20,
        t_horizon=8, snapshot_interval=4, regime=regime,
    )


def _runner(flow: str, root: Path, regime: str | None, flow_id: str = "iso") -> tuple[Callable[[], object], Path]:
    margins = load_stability_margins(MARGINS_PATH)
    if flow == "experiment":
        config = _experiment(root, regime, flow_id)
        return (lambda: run_experiment(config)), config.experiment_dir
    pilot = _pilot(root, regime, flow_id)
    return (lambda: run_pilot(pilot, margins)), pilot.pilot_dir


def _boom(*args: object, **kwargs: object) -> None:
    raise RuntimeError("falha de kernel injetada")


def _interrupt(*args: object, **kwargs: object) -> None:
    raise KeyboardInterrupt("interrupção injetada")


def _patch_kernel(monkeypatch: pytest.MonkeyPatch, flow: str, replacement: Callable[..., None]) -> None:
    module = runner_module if flow == "experiment" else pilot_runner_module
    monkeypatch.setattr(module, "execute_numba_batch", replacement)


def _run_with_mode(monkeypatch: pytest.MonkeyPatch, flow: str, mode: str, run: Callable[[], object]) -> None:
    if mode == "success":
        summary = run()
        assert summary.failed == 0 and summary.completed > 0
    elif mode == "failed":
        _patch_kernel(monkeypatch, flow, _boom)
        assert run().failed > 0
    else:
        _patch_kernel(monkeypatch, flow, _interrupt)
        with pytest.raises(KeyboardInterrupt):
            run()


def _prepare(flow: str, root: Path, regime: str | None, flow_id: str, prep: str, seed: int) -> Path:
    """Cria o conteúdo pré-existente de outro diretório e devolve esse diretório."""
    run, directory = _runner(flow, root, regime, flow_id)
    if prep == "real":
        summary = run()
        assert summary.failed == 0
    directory.mkdir(parents=True, exist_ok=True)
    _write_arbitrary(directory, seed)
    return directory


@pytest.mark.parametrize("seed", range(3))
@pytest.mark.parametrize("prep", ["arbitrary", "real"])
@pytest.mark.parametrize("mode", ["success", "failed", "interrupted"])
@pytest.mark.parametrize("regime", REGIME_VALUES)
@pytest.mark.parametrize("flow", ["experiment", "pilot"])
def test_flow_run_leaves_other_flow_directories_untouched(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    flow: str, regime: str | None, mode: str, prep: str, seed: int,
) -> None:
    # Feature: separate-regime-execution-flows, Property 3: Isolamento de diretório entre fluxos
    # **Validates: Requirements 1.7, 1.8, 2.3, 2.4, 2.7, 3.9, 4.1, 4.3, 4.6, 8.1, 8.2, 9.1, 9.5**
    if flow == "experiment":
        monkeypatch.setattr(runner_module, "warm_numba_kernels", lambda: None)
    other_flow = "pilot" if flow == "experiment" else "experiment"
    run, flow_dir = _runner(flow, tmp_path, regime)

    # (diretório, trecho excluído) cujo conteúdo deve ficar intacto.
    watched: list[tuple[Path, Path | None]] = []
    for other_regime in REGIME_VALUES:
        if other_regime == regime:
            continue
        directory = _prepare(flow, tmp_path, other_regime, "iso", prep, seed)
        if other_regime is None:
            # Legacy_Directory do mesmo id: tudo, exceto o subdiretório dos regimes.
            watched.append((directory, directory / REGIMES_SUBDIRECTORY))
        else:
            watched.append((directory, None))
    # Fluxo de outro tipo (outro identificador) com o mesmo regime.
    cross = _prepare(other_flow, tmp_path, regime, "cruzado", prep, seed)
    watched.append((cross, None))

    before = [_snapshot(directory, exclude) for directory, exclude in watched]
    assert all(before)

    _run_with_mode(monkeypatch, flow, mode, run)

    assert flow_dir.exists()
    after = [_snapshot(directory, exclude) for directory, exclude in watched]
    assert after == before


@pytest.mark.parametrize("flow", ["experiment", "pilot"])
def test_regime_run_does_not_alter_legacy_protocol_and_manifest(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, flow: str,
) -> None:
    # Feature: separate-regime-execution-flows, Property 3: Isolamento de diretório entre fluxos
    # **Validates: Requirements 8.1, 8.2, 9.1, 9.5**
    if flow == "experiment":
        monkeypatch.setattr(runner_module, "warm_numba_kernels", lambda: None)
    legacy_run, legacy_dir = _runner(flow, tmp_path, None)
    legacy_run()
    assert (legacy_dir / "protocol.json").is_file() and (legacy_dir / "manifest.json").is_file()
    before = _snapshot(legacy_dir, legacy_dir / REGIMES_SUBDIRECTORY)

    for regime in ("wealth", "transaction"):
        run, _ = _runner(flow, tmp_path, regime)
        assert run().failed == 0

    assert _snapshot(legacy_dir, legacy_dir / REGIMES_SUBDIRECTORY) == before
