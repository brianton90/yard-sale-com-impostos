"""Testes dos alvos do Makefile por regime (usa ``make -n``)."""
from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
REGIMES = ("none", "transaction", "wealth")

pytestmark = pytest.mark.skipif(
    shutil.which("make") is None, reason="make não está disponível"
)


def _make(*args: str, dry_run: bool = True, timeout: int = 60) -> subprocess.CompletedProcess:
    cmd = ["make"]
    if dry_run:
        cmd.append("-n")
    cmd.extend(args)
    return subprocess.run(
        cmd, cwd=ROOT, capture_output=True, text=True, timeout=timeout, check=False
    )


def _dry(target: str, *overrides: str) -> str:
    result = _make(target, *overrides)
    assert result.returncode == 0, result.stderr
    return result.stdout


@pytest.mark.parametrize("regime", REGIMES)
@pytest.mark.parametrize(
    "prefix, module, subcommand",
    [
        ("pilot", "run_pilot", "all"),
        ("experiment", "run_experiment", "all"),
        ("analyze-pilot", "run_pilot", "analyze"),
        ("analyze-experiment", "run_experiment", "analyze"),
    ],
)
def test_regime_target_uses_correct_regime(
    regime: str, prefix: str, module: str, subcommand: str
) -> None:
    out = _dry(f"{prefix}-{regime}")
    assert f"experiments.{module} {subcommand} --regime {regime} " in out
    for other in REGIMES:
        if other != regime:
            assert f"--regime {other}" not in out


@pytest.mark.parametrize("regime", REGIMES)
def test_pilot_target_default_variables(regime: str) -> None:
    out = _dry(f"pilot-{regime}")
    assert '--pilot-id "main"' in out
    assert '--t-horizon "300"' in out
    assert '--n-realizations "10"' in out
    assert '--n-agents "10000"' in out
    assert '--base-seed "2025"' in out
    assert '--max-workers "1"' in out
    assert '--stability-config "config/stability_margins.example.json"' in out


def test_pilot_target_overrides_variables() -> None:
    out = _dry(
        "pilot-wealth",
        "PILOT_ID=x",
        "PILOT_T=7",
        "PILOT_R=3",
        "PILOT_N=50",
        "PILOT_SEED=1",
        "PILOT_MAX_WORKERS=2",
        "STABILITY_CONFIG=a.json",
    )
    for fragment in (
        '--pilot-id "x"',
        '--t-horizon "7"',
        '--n-realizations "3"',
        '--n-agents "50"',
        '--base-seed "1"',
        '--max-workers "2"',
        '--stability-config "a.json"',
    ):
        assert fragment in out


@pytest.mark.parametrize("regime", REGIMES)
def test_analyze_and_experiment_targets_use_ids(regime: str) -> None:
    assert '--pilot-id "main"' in _dry(f"analyze-pilot-{regime}")
    assert '--experiment-id "main"' in _dry(f"experiment-{regime}")
    assert '--experiment-id "main"' in _dry(f"analyze-experiment-{regime}")


def test_help_lists_new_targets() -> None:
    out = _make("help", dry_run=False).stdout
    names = ["regime-flows-smoke"]
    for r in REGIMES:
        names += [
            f"pilot-{r}",
            f"experiment-{r}",
            f"analyze-pilot-{r}",
            f"analyze-experiment-{r}",
        ]
    listed = {line.split()[1] for line in out.splitlines() if line.strip().startswith("make ")}
    for name in names:
        assert name in listed, name


@pytest.mark.parametrize(
    "target, module, subcommand",
    [
        ("pilot", "run_pilot", "all"),
        ("analyze-pilot", "run_pilot", "analyze"),
        ("experiment", "run_experiment", "all"),
        ("analyze-experiment", "run_experiment", "analyze"),
        ("pilot-smoke", "run_pilot", "all"),
        ("experiment-smoke", "run_experiment", "all"),
    ],
)
def test_legacy_targets_have_no_regime_flag(
    target: str, module: str, subcommand: str
) -> None:
    out = _dry(target)
    assert f"experiments.{module} {subcommand} " in out
    assert "--regime" not in out


@pytest.mark.slow
@pytest.mark.skipif(
    os.environ.get("RUN_SLOW") == "0", reason="RUN_SLOW=0 desativa testes lentos"
)
def test_regime_flows_smoke_executes(tmp_path: Path) -> None:
    results_root = tmp_path / "pilots"
    args = ["regime-flows-smoke", f"PILOT_RESULTS_ROOT={results_root}"]
    if "pip install" in _make(*args).stdout:
        pytest.skip("ambiente virtual não instalado")
    result = _make(*args, dry_run=False, timeout=900)
    assert result.returncode == 0, result.stdout[-2000:] + result.stderr[-2000:]
    assert results_root.exists() and any(results_root.rglob("*"))
