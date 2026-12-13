"""Testes de integração e regressão dos fluxos por regime (tarefa 7.1).

(a) compatibilidade das CLIs sem ``--regime``; (b) retomada idempotente por regime;
(c) lease por diretório e concorrência entre regimes; (d) equivalência conjunto x isolado.

**Validates: Requirements 2.1, 2.2, 6.2, 7.2, 7.4, 13.1-13.7**
"""
import hashlib
import os
import subprocess
import sys
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pytest

from config import REGIMES, TAX_GRID
from experiments import pilot_runner, run_experiment, run_pilot, runner
from experiments.configuration import ExperimentConfig, build_configurations
from experiments.pilot_configuration import PilotConfig, load_stability_margins
from experiments.pilot_runner import run_pilot as run_pilot_api
from experiments.runner import run_experiment as run_experiment_api
from experiments.storage import DirectoryLease, json_sha256, read_json
from tests.test_regime_protocol_properties import (
    _legacy_experiment_fields,
    _legacy_pilot_fields,
)
from tests.test_regime_scientific_equivalence_properties import (
    N_AGENTS,
    N_REALIZATIONS,
    N_STEPS,
    _assert_same_raw,
    _experiment,
    _pilot,
    _status_table,
)
from analysis.pilot_reporting import generate_pilot_report

ROOT = Path(__file__).resolve().parents[1]
MARGINS = ROOT / "config" / "stability_margins.example.json"
SEED = 2025
KINDS = ("pilot", "experiment")
ALL_TAGS = tuple(key.tag for key in build_configurations(TAX_GRID))


# ---------------------------------------------------------------- helpers de CLI


def _cli_args(kind: str, command: str, root: Path, regime: str | None) -> list[str]:
    """Argumentos pequenos (R=2, N=20, T=8) para a CLI de ``kind``."""
    if kind == "pilot":
        args = [command, "--pilot-id", "it", "--results-root", str(root)]
        if command != "analyze":
            args += [
                "--stability-config", str(MARGINS), "--n-realizations", "2",
                "--n-agents", "20", "--t-horizon", "8", "--base-seed", str(SEED),
                "--max-workers", "1",
            ]
    else:
        args = [command, "--experiment-id", "it", "--results-root", str(root)]
        if command != "analyze":
            args += [
                "--n-realizations", "2", "--n-agents", "20", "--n-steps", "8",
                "--transient-start", "4", "--analysis-end", "8", "--mobility-delta", "2",
                "--snapshot-interval", "4", "--base-seed", str(SEED), "--max-workers", "1",
            ]
    if regime is not None:
        args += ["--regime", regime]
    return args


def _main(kind: str) -> Callable[[list[str]], int]:
    return run_pilot.main if kind == "pilot" else run_experiment.main


def _flow_dir(root: Path, regime: str | None) -> Path:
    base = root / "it"
    return base if regime is None else base / "regimes" / regime


def _relative_files(directory: Path) -> set[str]:
    return {p.relative_to(directory).as_posix() for p in directory.rglob("*") if p.is_file()}


def _file_sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _snapshot(root: Path) -> dict[str, tuple[bytes, int]]:
    """Bytes e mtime de todo arquivo sob ``root`` (inclui registros de lease ocultos)."""
    return {
        p.relative_to(root).as_posix(): (p.read_bytes(), p.stat().st_mtime_ns)
        for p in sorted(root.rglob("*")) if p.is_file()
    }


def _content_hashes(directory: Path) -> dict[str, str]:
    """Hash de conteúdo dos artefatos determinísticos (``.npz`` sem duração, JSON).

    ``np.savez`` grava datas no zip e ``duration_seconds`` é tempo de parede; ambos
    são ignorados. ``timing.json`` também é excluído por conter tempos.
    """
    hashes: dict[str, str] = {}
    for path in sorted(directory.rglob("*")):
        if not path.is_file():
            continue
        rel = path.relative_to(directory).as_posix()
        if path.suffix == ".npz":
            digest = hashlib.sha256()
            with np.load(path) as data:
                for name in sorted(data.files):
                    if name == "duration_seconds":
                        continue
                    array = np.asarray(data[name])
                    digest.update(f"{name}|{array.dtype}|{array.shape}|".encode())
                    digest.update(array.tobytes())
            hashes[rel] = digest.hexdigest()
        elif rel in ("protocol.json", "manifest.json"):
            hashes[rel] = _file_sha(path)
    return hashes


# ------------------------------------------------- (a) compatibilidade sem --regime


@pytest.fixture(scope="module")
def legacy_runs(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Path]:
    roots: dict[str, Path] = {}
    for kind in KINDS:
        root = tmp_path_factory.mktemp(f"legacy-{kind}")
        assert _main(kind)(_cli_args(kind, "all", root, None)) == 0
        roots[kind] = root
    return roots


def _expected_legacy_files(kind: str) -> set[str]:
    raw = {
        f"raw/realization_{r:03d}/{name}.npz"
        for r in range(2) for name in ("common_inputs", *ALL_TAGS)
    }
    if kind == "pilot":
        fixed = {
            "protocol.json", "manifest.json", "stability_margins.json", "report.md", "timing.json",
            "figures/final_windows_comparison.png", "figures/series_to_2t.png",
            "figures/series_to_2t_loglog.png", "figures/stabilization_process.png",
            "tables/window_realization_means.csv", "tables/window_summary.csv",
            "tables/stability_comparisons.csv", "tables/stability_status.csv",
        }
    else:
        fixed = {
            "protocol.json", "manifest.json",
            "figures/lorenz_selected.png", "figures/mobility_none.png",
            "figures/metrics_vs_tau.png", "figures/series_mean_se.png",
            "figures/mobility_wealth_tau0.05.png", "figures/mobility_transaction_tau0.05.png",
            "tables/metric_summary.csv", "tables/metric_summary.md",
            "tables/paired_differences.md", "tables/paired_differences.csv",
            "tables/boundary_ties.csv", "tables/lorenz_mean_se.csv",
            "tables/mobility_matrices.csv", "tables/series_mean_se.csv",
            "tables/diagnostics.csv",
        }
    return raw | fixed


@pytest.mark.parametrize("kind", KINDS)
def test_cli_without_regime_keeps_legacy_directory_and_file_set(
    legacy_runs: dict[str, Path], kind: str
) -> None:
    """Requisitos 2.1, 2.2, 13.6: nove cenários em ``results_root/id`` com o conjunto legado."""
    directory = _flow_dir(legacy_runs[kind], None)
    assert _relative_files(directory) == _expected_legacy_files(kind)
    assert not (directory / "regimes").exists()
    manifest = read_json(directory / "manifest.json")
    for realization in manifest["realizations"].values():
        assert set(realization["configurations"]) == set(ALL_TAGS)
        assert all(e["status"] == "completed" for e in realization["configurations"].values())


@pytest.mark.parametrize("kind", KINDS)
def test_cli_without_regime_protocol_hash_matches_legacy_construction(
    legacy_runs: dict[str, Path], kind: str
) -> None:
    """Requisitos 2.5, 2.6, 13.6: hash igual ao da construção legada (sem a chave ``regime``)."""
    protocol = read_json(_flow_dir(legacy_runs[kind], None) / "protocol.json")
    assert "regime" not in protocol
    if kind == "pilot":
        margins = load_stability_margins(MARGINS)
        config = PilotConfig(
            pilot_id="it", results_root=str(legacy_runs[kind]), n_realizations=2,
            n_agents=20, t_horizon=8, base_seed=SEED,
        )
        legacy = _legacy_pilot_fields(config, margins.sha256)
    else:
        config = ExperimentConfig(
            experiment_id="it", results_root=str(legacy_runs[kind]), n_realizations=2,
            n_agents=20, n_steps=8, transient_start=4, analysis_end=8, mobility_delta=2,
            snapshot_interval=4, base_seed=SEED,
        )
        legacy = _legacy_experiment_fields(config)
    assert protocol["protocol_sha256"] == json_sha256(legacy)
    for name, value in legacy.items():
        assert protocol[name] == value, name


# ---------------------------------------------------------- (b) retomada idempotente


def _interrupt_after(monkeypatch: pytest.MonkeyPatch, module: Any, calls_allowed: int) -> list[int]:
    """Faz ``execute_numba_batch`` do runner levantar ``KeyboardInterrupt`` após N chamadas."""
    real = module.execute_numba_batch
    counter = [0]

    def wrapper(*args: Any, **kwargs: Any) -> Any:
        if counter[0] >= calls_allowed:
            raise KeyboardInterrupt("interrupção simulada")
        counter[0] += 1
        return real(*args, **kwargs)

    monkeypatch.setattr(module, "execute_numba_batch", wrapper)
    return counter


def _completed_tags(directory: Path) -> int:
    manifest = read_json(directory / "manifest.json")
    return sum(
        1
        for realization in manifest["realizations"].values()
        for entry in realization["configurations"].values()
        if entry["status"] == "completed"
    )


@pytest.mark.parametrize("regime", REGIMES)
@pytest.mark.parametrize("kind", KINDS)
def test_interrupted_run_resumes_to_same_content_as_uninterrupted(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, kind: str, regime: str
) -> None:
    """Requisitos 6.2, 13.4: retomada idempotente por regime, sem refazer cenários concluídos."""
    module = pilot_runner if kind == "pilot" else runner
    main = _main(kind)

    # ``results_root`` entra no protocolo (e no hash); usa-se a mesma raiz relativa
    # em dois diretórios de trabalho distintos para comparar bytes de protocolo.
    reference_cwd = tmp_path / "reference"
    resumed_cwd = tmp_path / "resumed"
    reference_cwd.mkdir()
    resumed_cwd.mkdir()
    relative_root = Path("res")
    monkeypatch.chdir(reference_cwd)
    assert main(_cli_args(kind, "simulate", relative_root, regime)) == 0
    reference = _content_hashes(reference_cwd / _flow_dir(relative_root, regime))

    monkeypatch.chdir(resumed_cwd)
    resumed_root = relative_root
    directory = resumed_cwd / _flow_dir(relative_root, regime)
    with monkeypatch.context() as patch:
        _interrupt_after(patch, module, 1)
        with pytest.raises(KeyboardInterrupt):
            main(_cli_args(kind, "simulate", resumed_root, regime))
    total = len(reference_files := [k for k in reference if k.startswith("raw/") and "common_inputs" not in k])
    done = _completed_tags(directory)
    assert 0 < done < total, "a interrupção deve deixar execução parcial"

    finished_before = {
        rel: (directory / rel).stat().st_mtime_ns
        for rel in reference_files
        if (directory / rel).exists()
    }
    assert len(finished_before) == done

    assert main(_cli_args(kind, "simulate", resumed_root, regime)) == 0
    assert _content_hashes(directory) == reference
    # nenhum cenário já concluído foi simulado de novo
    for rel, mtime in finished_before.items():
        assert (directory / rel).stat().st_mtime_ns == mtime, rel

    # reexecução com tudo concluído: código 0 e Scenario_Results intactos (Requisito 6.2);
    # o manifesto pode ser regravado, mas com os mesmos bytes.
    snapshot = _snapshot(directory)
    assert main(_cli_args(kind, "simulate", resumed_root, regime)) == 0
    after = _snapshot(directory)
    assert set(after) == set(snapshot)
    for rel, (data, mtime) in snapshot.items():
        if rel == "timing.json":
            continue
        assert after[rel][0] == data, rel
        if rel.endswith(".npz"):
            assert after[rel][1] == mtime, rel


# ------------------------------------------------------ (c) lease e concorrência


def _spawn(kind: str, root: Path, regime: str) -> subprocess.Popen[str]:
    module = "experiments.run_pilot" if kind == "pilot" else "experiments.run_experiment"
    command = [sys.executable, "-m", module, *_cli_args(kind, "simulate", root, regime)]
    return subprocess.Popen(
        command, cwd=ROOT, text=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
    )


@pytest.mark.parametrize("kind", KINDS)
def test_second_run_of_same_regime_is_rejected_without_changing_directory(
    tmp_path: Path, kind: str
) -> None:
    """Requisitos 7.2, 13.5(a): lease ativo => saída != 0, com pid e diretório, sem escrever."""
    regime = "wealth"
    directory = _flow_dir(tmp_path, regime)
    lease = DirectoryLease.acquire(directory)
    try:
        before = _snapshot(tmp_path)
        assert any(name.endswith(".lease") for name in before)
        process = _spawn(kind, tmp_path, regime)
        _, stderr = process.communicate(timeout=300)
        assert process.returncode != 0
        assert f"pid={os.getpid()}" in stderr
        assert str(directory) in stderr
        assert not directory.exists()
        assert _snapshot(tmp_path) == before
    finally:
        lease.release()

    # liberado o lease, uma nova execução o adquire imediatamente (Requisito 7.5)
    assert _main(kind)(_cli_args(kind, "simulate", tmp_path, regime)) == 0


@pytest.mark.parametrize("kind", KINDS)
def test_concurrent_runs_of_different_regimes_all_exit_zero(tmp_path: Path, kind: str) -> None:
    """Requisitos 7.4, 13.5(b): regimes distintos não se bloqueiam."""
    processes = {regime: _spawn(kind, tmp_path, regime) for regime in REGIMES}
    outputs = {regime: process.communicate(timeout=600) for regime, process in processes.items()}
    for regime, process in processes.items():
        assert process.returncode == 0, (regime, outputs[regime][1])
    for regime in REGIMES:
        directory = _flow_dir(tmp_path, regime)
        expected = {key.tag for key in build_configurations(TAX_GRID) if key.regime == regime}
        manifest = read_json(directory / "manifest.json")
        for realization in manifest["realizations"].values():
            assert set(realization["configurations"]) == expected
        assert _completed_tags(directory) == 2 * len(expected)


# ---------------------------------------------------- (d) equivalência R=2, N=20, T=8


@pytest.fixture(scope="module")
def joint_pilot(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, PilotConfig, dict]:
    root = tmp_path_factory.mktemp("equiv-pilot")
    config = _pilot(root, SEED, None)
    assert run_pilot_api(config, load_stability_margins(MARGINS)).failed == 0
    generate_pilot_report(config.pilot_dir)
    return root, config, _status_table(config.pilot_dir)


@pytest.fixture(scope="module")
def joint_experiment(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, ExperimentConfig]:
    root = tmp_path_factory.mktemp("equiv-experiment")
    config = _experiment(root, SEED, None)
    assert run_experiment_api(config).failed == 0
    return root, config


def test_equivalence_parameters_are_the_specified_ones() -> None:
    assert (N_REALIZATIONS, N_AGENTS, N_STEPS) == (2, 20, 8)


@pytest.mark.parametrize("regime", REGIMES)
def test_pilot_regime_flow_equals_joint_run(
    joint_pilot: tuple[Path, PilotConfig, dict], regime: str
) -> None:
    """Requisitos 13.1, 13.2: só as configurações do regime e arrays idênticos bit a bit."""
    root, joint_config, joint_status = joint_pilot
    config = _pilot(root, SEED, regime)
    assert run_pilot_api(config, load_stability_margins(MARGINS)).failed == 0
    expected = {k.tag for k in joint_config.configurations if k.regime == regime}
    assert {k.tag for k in config.configurations} == expected
    assert {
        p.stem for p in config.pilot_dir.glob("raw/realization_*/*.npz")
        if p.stem != "common_inputs"
    } == expected
    _assert_same_raw(joint_config.pilot_dir, config.pilot_dir, config)
    generate_pilot_report(config.pilot_dir)
    status = _status_table(config.pilot_dir)
    assert status and {tag for tag, _ in status} == expected
    for entry, values in status.items():
        assert joint_status[entry] == values, entry


@pytest.mark.parametrize("regime", REGIMES)
def test_experiment_regime_flow_equals_joint_run(
    joint_experiment: tuple[Path, ExperimentConfig], regime: str
) -> None:
    root, joint_config = joint_experiment
    config = _experiment(root, SEED, regime)
    assert run_experiment_api(config).failed == 0
    expected = {k.tag for k in joint_config.configurations if k.regime == regime}
    assert {
        p.stem for p in config.experiment_dir.glob("raw/realization_*/*.npz")
        if p.stem != "common_inputs"
    } == expected
    _assert_same_raw(joint_config.experiment_dir, config.experiment_dir, config)


def test_union_of_regime_flows_covers_joint_scenarios_exactly() -> None:
    """Requisito 5.7: os três fluxos particionam as nove configurações, sem duplicatas."""
    tags: list[str] = []
    for regime in REGIMES:
        config = PilotConfig(
            pilot_id="u", results_root="unused", n_realizations=2, n_agents=20,
            t_horizon=8, regime=regime,
        )
        tags.extend(k.tag for k in config.configurations)
    assert sorted(tags) == sorted(ALL_TAGS)
    assert len(tags) == len(set(tags)) == 9
