import dataclasses
import shutil
from pathlib import Path
from typing import Callable

import pytest

from experiments import pilot_runner as pilot_runner_module
from experiments import runner as runner_module
from experiments.configuration import ExperimentConfig
from experiments.pilot_configuration import PilotConfig, load_stability_margins
from experiments.pilot_runner import run_pilot
from experiments.runner import run_experiment

MARGINS_PATH = Path(__file__).resolve().parents[1] / "config" / "stability_margins.example.json"

Snapshot = dict[str, tuple[str, bytes | None, int]]


def _snapshot(root: Path, flow_dir: Path) -> Snapshot:
    """Mapa caminho relativo -> (tipo, bytes, mtime_ns).

    O diretório do fluxo e tudo sob ele são comparados em bytes e mtime. Os
    ancestrais só têm os nomes comparados: o arquivo de lease transitório vive
    no pai do diretório do fluxo e altera o mtime do pai, mas não deve sobrar.
    """
    state: Snapshot = {}
    for path in sorted(root.rglob("*")):
        relative = path.relative_to(root).as_posix()
        inside = path == flow_dir or flow_dir in path.parents
        if path.is_dir():
            state[relative] = ("dir", None, path.stat().st_mtime_ns if inside else 0)
        else:
            state[relative] = (
                "file",
                path.read_bytes(),
                path.stat().st_mtime_ns,
            )
    return state


def _experiment(tmp_path: Path, regime: str | None, **overrides: object) -> ExperimentConfig:
    fields: dict[str, object] = dict(
        experiment_id="incompat",
        results_root=str(tmp_path),
        n_realizations=2,
        n_agents=20,
        n_steps=8,
        transient_start=3,
        analysis_end=8,
        mobility_delta=2,
        snapshot_interval=4,
        regime=regime,
    )
    fields.update(overrides)
    return ExperimentConfig(**fields)  # type: ignore[arg-type]


def _pilot(tmp_path: Path, regime: str | None, **overrides: object) -> PilotConfig:
    fields: dict[str, object] = dict(
        pilot_id="incompat",
        results_root=str(tmp_path),
        n_realizations=2,
        n_agents=20,
        t_horizon=8,
        snapshot_interval=4,
        regime=regime,
    )
    fields.update(overrides)
    return PilotConfig(**fields)  # type: ignore[arg-type]


def _forbid_simulation(monkeypatch: pytest.MonkeyPatch) -> None:
    def fail(*args: object, **kwargs: object) -> None:
        raise AssertionError("simulação executada apesar do protocolo incompatível")

    for module in (runner_module, pilot_runner_module):
        monkeypatch.setattr(module, "execute_numba_batch", fail, raising=False)
        monkeypatch.setattr(module, "run_simulation", fail, raising=False)


PARAMETER_CHANGES: list[dict[str, object]] = [
    {"n_agents": 30},
    {"base_seed": 12345},
    {"n_realizations": 3},
    {"initial_wealth": 2.0},
    {"snapshot_interval": 2},
]


@pytest.mark.parametrize("regime", ["wealth", "transaction", None])
@pytest.mark.parametrize("change", range(len(PARAMETER_CHANGES)))
@pytest.mark.parametrize("flow", ["experiment", "pilot"])
def test_changed_scientific_parameter_is_rejected_without_effect(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    flow: str,
    change: int,
    regime: str,
) -> None:
    # Feature: separate-regime-execution-flows, Property 6: Protocolo incompatível é rejeitado sem efeito
    overrides = PARAMETER_CHANGES[change]
    margins = load_stability_margins(MARGINS_PATH)
    if flow == "experiment":
        first = _experiment(tmp_path, regime)
        summary = run_experiment(first)
        other = _experiment(tmp_path, regime, **overrides)
        rerun: Callable[[], object] = lambda: run_experiment(other)
        directory = first.experiment_dir
        id_option = "experiment_id"
    else:
        first_pilot = _pilot(tmp_path, regime)
        summary = run_pilot(first_pilot, margins)
        other_pilot = _pilot(tmp_path, regime, **overrides)
        rerun = lambda: run_pilot(other_pilot, margins)
        directory = first_pilot.pilot_dir
        id_option = "pilot_id"
    assert summary.failed == 0 and summary.completed > 0

    before = _snapshot(tmp_path, directory)
    _forbid_simulation(monkeypatch)
    with pytest.raises(ValueError, match="protocolo incompatível") as raised:
        rerun()

    message = str(raised.value)
    label = regime or "all"
    assert f"regime persistido={label}" in message
    assert f"regime solicitado={label}" in message
    assert str(directory) in message
    assert id_option in message
    assert next(iter(overrides)) in message
    assert _snapshot(tmp_path, directory) == before


@pytest.mark.parametrize("persisted,requested", [("wealth", "transaction"), ("transaction", "wealth"), (None, "wealth"), ("wealth", None)])
@pytest.mark.parametrize("flow", ["experiment", "pilot"])
def test_different_regime_in_same_identifier_is_rejected_without_effect(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    flow: str,
    persisted: str | None,
    requested: str | None,
) -> None:
    # Feature: separate-regime-execution-flows, Property 6: Protocolo incompatível é rejeitado sem efeito
    # Os regimes usam subdiretórios distintos; o diretório de ``persisted`` é copiado para o
    # de ``requested`` para forçar o encontro de um protocolo de outro regime no mesmo local.
    margins = load_stability_margins(MARGINS_PATH)
    if flow == "experiment":
        source = _experiment(tmp_path, persisted)
        run_experiment(source)
        target = _experiment(tmp_path, requested)
        source_dir, target_dir = source.experiment_dir, target.experiment_dir
        rerun: Callable[[], object] = lambda: run_experiment(target)
    else:
        source_pilot = _pilot(tmp_path, persisted)
        run_pilot(source_pilot, margins)
        target_pilot = _pilot(tmp_path, requested)
        source_dir, target_dir = source_pilot.pilot_dir, target_pilot.pilot_dir
        rerun = lambda: run_pilot(target_pilot, margins)
    shutil.copytree(source_dir, target_dir, dirs_exist_ok=True)

    before = _snapshot(tmp_path, target_dir)
    _forbid_simulation(monkeypatch)
    with pytest.raises(ValueError, match="protocolo incompatível") as raised:
        rerun()

    message = str(raised.value)
    assert f"regime persistido={persisted or 'all'}" in message
    assert f"regime solicitado={requested or 'all'}" in message
    assert _snapshot(tmp_path, target_dir) == before


def test_dataclass_replace_sanity() -> None:
    # Garante que as sobrescritas usadas acima são campos reais das configurações.
    for config_type in (ExperimentConfig, PilotConfig):
        names = {field.name for field in dataclasses.fields(config_type)}
        for overrides in PARAMETER_CHANGES:
            assert set(overrides) <= names
