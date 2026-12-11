"""Testes unitários da CLI do piloto (`--regime`, resumo, analyze sem resultados)."""

from pathlib import Path

import pytest

from config import REGIMES
from experiments import run_pilot
from experiments.pilot_configuration import PilotConfig

MARGINS = Path(__file__).resolve().parents[1] / "config" / "stability_margins.example.json"
COMMANDS = ("simulate", "analyze", "all")


def _small_args(command: str, tmp_path: Path, *extra: str) -> list[str]:
    args = [command, "--pilot-id", "cli", "--results-root", str(tmp_path)]
    if command != "analyze":
        args += [
            "--stability-config", str(MARGINS),
            "--n-realizations", "2", "--n-agents", "20", "--t-horizon", "8",
        ]
    return args + list(extra)


@pytest.mark.parametrize("command", COMMANDS)
@pytest.mark.parametrize("regime", REGIMES)
def test_regime_option_is_accepted_by_all_commands(command: str, regime: str) -> None:
    args = run_pilot.build_parser().parse_args([command, "--regime", regime])
    assert args.regime == regime


@pytest.mark.parametrize("command", COMMANDS)
def test_regime_defaults_to_none(command: str) -> None:
    assert run_pilot.build_parser().parse_args([command]).regime is None


@pytest.mark.parametrize("command", COMMANDS)
def test_invalid_regime_exits_2_listing_valid_values_without_disk_effects(
    command: str, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    with pytest.raises(SystemExit) as error:
        run_pilot.main(_small_args(command, tmp_path, "--regime", "bogus"))
    assert error.value.code == 2
    err = capsys.readouterr().err
    assert "bogus" in err
    for regime in REGIMES:
        assert regime in err
    assert list(tmp_path.iterdir()) == []


def test_simulate_summary_names_regime_and_exit_code_zero(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    code = run_pilot.main(_small_args("simulate", tmp_path, "--regime", "none"))
    out = capsys.readouterr().out
    assert code == 0
    assert "regime=none" in out
    assert "failed=0" in out
    assert (tmp_path / "cli" / "regimes" / "none" / "protocol.json").is_file()


def test_simulate_without_regime_summary_says_all(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    code = run_pilot.main(_small_args("simulate", tmp_path))
    assert code == 0
    assert "regime=all" in capsys.readouterr().out


def test_failed_scenarios_yield_nonzero_exit_code(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    class Summary:
        total, completed, skipped, failed = 3, 2, 0, 1
        simulation_seconds = 0.0
        slots = 1
        threads_numba = 1
        memory_estimate_bytes = None
        memory_budget_bytes = 0
        memory_available_bytes = None

        def __init__(self, pilot_dir: Path) -> None:
            self.pilot_dir = pilot_dir

    def fake(config: PilotConfig, margins: object, execution: object = None) -> Summary:
        directory = config.pilot_dir
        directory.mkdir(parents=True, exist_ok=True)
        return Summary(directory)

    monkeypatch.setattr("experiments.pilot_runner.run_pilot", fake)
    code = run_pilot.main(_small_args("simulate", tmp_path, "--regime", "wealth"))
    out = capsys.readouterr().out
    assert code != 0
    assert "regime=wealth" in out and "failed=1" in out


@pytest.mark.parametrize("regime", [None, *REGIMES])
def test_analyze_without_results_fails_with_stderr_and_creates_nothing(
    regime: str | None, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    extra = ["--regime", regime] if regime else []
    code = run_pilot.main(_small_args("analyze", tmp_path, *extra))
    captured = capsys.readouterr()
    assert code != 0
    assert "sem resultados simulados" in captured.err
    assert f"regime={regime or 'all'}" in captured.err
    assert list(tmp_path.iterdir()) == []


def test_analyze_of_other_regime_does_not_use_sibling_results(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert run_pilot.main(_small_args("simulate", tmp_path, "--regime", "none")) == 0
    capsys.readouterr()
    before = sorted(p.relative_to(tmp_path) for p in tmp_path.rglob("*"))
    code = run_pilot.main(_small_args("analyze", tmp_path, "--regime", "wealth"))
    assert code != 0
    assert "sem resultados simulados" in capsys.readouterr().err
    assert sorted(p.relative_to(tmp_path) for p in tmp_path.rglob("*")) == before


def test_all_with_regime_reports_stability_status_for_regime_only(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    code = run_pilot.main(_small_args("all", tmp_path, "--regime", "none"))
    out = capsys.readouterr().out
    assert code == 0
    assert "regime=none" in out
    flow = tmp_path / "cli" / "regimes" / "none"
    status = (flow / "tables" / "stability_status.csv").read_text(encoding="utf-8")
    assert "none" in status
    assert "wealth" not in status and "transaction" not in status
