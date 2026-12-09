from pathlib import Path
from types import SimpleNamespace

import pytest

from experiments.configuration import ExecutionConfig, ScenarioIdentity
from experiments.runner import RunSummary, ScenarioFailure


@pytest.fixture
def cli_module():
    import importlib

    return importlib.import_module("experiments.run_experiment")


def _simulation_args(results_root: Path, experiment_id: str, max_workers: int | str = 1) -> list[str]:
    return [
        "simulate",
        "--results-root",
        str(results_root),
        "--experiment-id",
        experiment_id,
        "--max-workers",
        str(max_workers),
        "--n-realizations",
        "2",
        "--n-agents",
        "10",
        "--n-steps",
        "4",
        "--transient-start",
        "1",
        "--analysis-end",
        "4",
        "--mobility-delta",
        "1",
    ]


def _summary(tmp_path: Path, *, failed: int = 0) -> RunSummary:
    failures = ()
    if failed:
        failures = (
            ScenarioFailure(
                ScenarioIdentity(0, "none"),
                "validation",
                "artefato inválido",
            ),
        )
    return RunSummary(
        completed=18 - failed,
        skipped=0,
        total=18,
        experiment_dir=tmp_path / "experiment",
        failed=failed,
        failures=failures,
    )


def test_parser_exposes_max_workers_with_default_for_simulate_and_all(cli_module) -> None:
    parser = cli_module.build_parser()

    simulate_default = parser.parse_args(["simulate"])
    all_default = parser.parse_args(["all"])
    simulate_explicit = parser.parse_args(["simulate", "--max-workers", "4"])
    all_explicit = parser.parse_args(["all", "--max-workers", "3"])

    assert simulate_default.max_workers == 1
    assert all_default.max_workers == 1
    assert simulate_explicit.max_workers == 4
    assert all_explicit.max_workers == 3


@pytest.mark.parametrize("value", ["0", "-1"])
def test_invalid_max_workers_is_rejected_before_disk_effects(
    cli_module,
    tmp_path: Path,
    value: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    called = False

    def unexpected_runner(*args: object, **kwargs: object) -> RunSummary:
        nonlocal called
        called = True
        raise AssertionError("o executor não deve ser chamado")

    monkeypatch.setattr("experiments.runner.run_experiment", unexpected_runner)

    with pytest.raises(ValueError, match="max_workers"):
        cli_module.main(_simulation_args(tmp_path, "invalid", int(value)))

    assert called is False
    assert list(tmp_path.iterdir()) == []


def test_non_integer_max_workers_is_rejected_by_parser_before_disk_effects(
    cli_module,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    with pytest.raises(SystemExit) as error:
        cli_module.main(_simulation_args(tmp_path, "invalid-text", "not-an-integer"))

    assert error.value.code == 2
    assert list(tmp_path.iterdir()) == []
    assert "invalid int value" in capsys.readouterr().err


def test_simulate_success_returns_zero_and_prints_summary(
    cli_module,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    calls: list[tuple[object, ExecutionConfig]] = []
    expected = _summary(tmp_path)

    def fake_runner(config: object, execution: ExecutionConfig) -> RunSummary:
        calls.append((config, execution))
        return expected

    monkeypatch.setattr("experiments.runner.run_experiment", fake_runner)

    code = cli_module.main(_simulation_args(tmp_path, "success", max_workers=3))

    assert code == 0
    assert len(calls) == 1
    assert calls[0][1] == ExecutionConfig(max_workers=3)
    output = capsys.readouterr().out
    assert "total=18" in output
    assert "completed=18" in output
    assert "skipped=0" in output
    assert "failed=0" in output
    assert "slots=3" in output


def test_simulate_failure_returns_one_and_prints_failure_summary(
    cli_module,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    expected = _summary(tmp_path, failed=1)
    monkeypatch.setattr("experiments.runner.run_experiment", lambda *args, **kwargs: expected)

    code = cli_module.main(_simulation_args(tmp_path, "failure", max_workers=2))

    assert code == 1
    output = capsys.readouterr().out
    assert "total=18" in output
    assert "completed=17" in output
    assert "skipped=0" in output
    assert "failed=1" in output
    assert "slots=2" in output


def test_analyze_invokes_report_generation_once(cli_module, tmp_path: Path, monkeypatch) -> None:
    calls: list[Path] = []
    report = SimpleNamespace(
        tables=(tmp_path / "tables.csv",),
        figures=(tmp_path / "figure.png",),
        experiment_dir=tmp_path / "analyze",
    )

    def fake_report(experiment_dir: Path) -> object:
        calls.append(experiment_dir)
        return report

    monkeypatch.setattr("analysis.reporting.generate_report", fake_report)

    code = cli_module.main(
        ["analyze", "--results-root", str(tmp_path), "--experiment-id", "analyze"]
    )

    assert code == 0
    assert calls == [tmp_path / "analyze"]


def test_all_validates_disk_then_invokes_analysis_exactly_once(
    cli_module,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    events: list[str] = []
    expected = _summary(tmp_path)
    monkeypatch.setattr("experiments.runner.run_experiment", lambda *args, **kwargs: expected)

    def validate(experiment_dir: Path) -> None:
        events.append(f"validate:{experiment_dir.name}")

    def report(experiment_dir: Path) -> object:
        events.append(f"report:{experiment_dir.name}")
        return SimpleNamespace(tables=(), figures=(), experiment_dir=experiment_dir)

    monkeypatch.setattr(cli_module, "_validate_analysis_inputs", validate)
    monkeypatch.setattr("analysis.reporting.generate_report", report)

    arguments = _simulation_args(tmp_path, "all-valid", max_workers=2)
    arguments[0] = "all"
    code = cli_module.main(arguments)

    assert code == 0
    assert events == ["validate:all-valid", "report:all-valid"]


def test_all_blocks_analysis_when_simulation_has_failed_scenarios(
    cli_module,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    events: list[str] = []
    expected = _summary(tmp_path, failed=1)
    monkeypatch.setattr("experiments.runner.run_experiment", lambda *args, **kwargs: expected)
    monkeypatch.setattr(cli_module, "_validate_analysis_inputs", lambda *_: events.append("validate"))
    monkeypatch.setattr(
        "analysis.reporting.generate_report",
        lambda *_: events.append("report"),
    )

    arguments = _simulation_args(tmp_path, "all-failed", max_workers=2)
    arguments[0] = "all"
    code = cli_module.main(arguments)

    assert code == 1
    assert events == []


@pytest.mark.parametrize("reason", ["grade incompleta", "hash incompatível"])
def test_all_blocks_analysis_when_disk_validation_fails(
    cli_module,
    tmp_path: Path,
    reason: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    events: list[str] = []
    expected = _summary(tmp_path)
    monkeypatch.setattr("experiments.runner.run_experiment", lambda *args, **kwargs: expected)

    def invalid_disk(experiment_dir: Path) -> None:
        events.append("validate")
        raise ValueError(reason)

    monkeypatch.setattr(cli_module, "_validate_analysis_inputs", invalid_disk)
    monkeypatch.setattr(
        "analysis.reporting.generate_report",
        lambda *_: events.append("report"),
    )

    arguments = _simulation_args(tmp_path, "all-invalid", max_workers=2)
    arguments[0] = "all"
    code = cli_module.main(arguments)

    assert code == 1
    assert events == ["validate"]
