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


@pytest.mark.parametrize("command", ["simulate", "analyze", "all"])
@pytest.mark.parametrize("regime", ["none", "wealth", "transaction"])
def test_regime_option_accepted_by_all_commands(cli_module, command: str, regime: str) -> None:
    assert cli_module.build_parser().parse_args([command, "--regime", regime]).regime == regime
    assert cli_module.build_parser().parse_args([command]).regime is None


@pytest.mark.parametrize("command", ["simulate", "analyze", "all"])
def test_invalid_regime_exits_2_listing_valid_values(
    cli_module, tmp_path: Path, command: str, capsys: pytest.CaptureFixture[str]
) -> None:
    arguments = _simulation_args(tmp_path, "bad-regime")
    arguments[0] = command
    with pytest.raises(SystemExit) as error:
        cli_module.main([*arguments, "--regime", "bogus"])
    assert error.value.code == 2
    err = capsys.readouterr().err
    assert "bogus" in err
    for regime in ("none", "wealth", "transaction"):
        assert regime in err
    assert list(tmp_path.iterdir()) == []


def test_simulate_with_regime_summary_names_regime(
    cli_module, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    code = cli_module.main([*_simulation_args(tmp_path, "named"), "--regime", "none"])
    out = capsys.readouterr().out
    assert code == 0
    assert "regime=none" in out
    assert "total=2" in out and "failed=0" in out
    assert (tmp_path / "named" / "regimes" / "none" / "protocol.json").is_file()


def test_simulate_summary_without_regime_says_all(
    cli_module, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr("experiments.runner.run_experiment", lambda *a, **k: _summary(tmp_path))
    assert cli_module.main(_simulation_args(tmp_path, "all-regimes")) == 0
    assert "regime=all" in capsys.readouterr().out


@pytest.mark.parametrize("regime", ["none", "wealth", "transaction"])
def test_analyze_with_regime_without_results_fails_and_creates_nothing(
    cli_module, tmp_path: Path, regime: str, capsys: pytest.CaptureFixture[str]
) -> None:
    code = cli_module.main(
        ["analyze", "--results-root", str(tmp_path), "--experiment-id", "empty", "--regime", regime]
    )
    captured = capsys.readouterr()
    assert code != 0
    assert regime in captured.err
    assert list(tmp_path.iterdir()) == []


def test_protocol_stability_status_is_not_assessed_only_for_regime_configurations() -> None:
    from experiments.configuration import ExperimentConfig

    document = ExperimentConfig(regime="wealth").to_dict()
    status = document["stability_status_by_configuration"]
    assert status
    assert all(tag.startswith("wealth") for tag in status)
    assert set(status.values()) == {"not_assessed"}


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


def test_metrics_vs_tau_defaults_to_requested_window(cli_module) -> None:
    args = cli_module.build_parser().parse_args(["metrics-vs-tau"])
    assert args.window_start == 1751
    assert args.window_end == 2000


def test_metrics_vs_tau_refuses_missing_window_without_plotting(
    cli_module,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    from analysis.metrics_vs_tau import WindowCoverageError

    error = WindowCoverageError(
        1751,
        2000,
        {"none": (1, 300)},
        {"none": tuple(range(1751, 2001))},
    )
    monkeypatch.setattr(
        "analysis.metrics_vs_tau.aggregate_metrics_vs_tau",
        lambda *args, **kwargs: (_ for _ in ()).throw(error),
    )
    plotted = False

    def unexpected_plot(*args: object, **kwargs: object) -> object:
        nonlocal plotted
        plotted = True
        raise AssertionError("a figura não deve ser iniciada")

    monkeypatch.setattr(
        "visualization.experiment_plots.plot_metrics_vs_tau_publication",
        unexpected_plot,
    )
    code = cli_module.main(
        [
            "metrics-vs-tau",
            "--results-root",
            str(tmp_path),
            "--experiment-id",
            "missing-window",
        ]
    )
    assert code == 1
    assert plotted is False
    assert "lacuna de dados" in capsys.readouterr().err
    assert list(tmp_path.iterdir()) == []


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
