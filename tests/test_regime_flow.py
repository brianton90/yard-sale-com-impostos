from pathlib import Path

import pytest

from config import REGIMES
from experiments.regime_flow import (
    InvalidRegimeSelectorError,
    exit_code_for_failed,
    format_run_summary,
    regime_flow_directory,
    regime_label,
    timing_fields,
    validate_regime_selector,
)


def test_validate_regime_selector_accepts_none_and_valid_values() -> None:
    assert validate_regime_selector(None) is None
    for regime in REGIMES:
        assert validate_regime_selector(regime) == regime


@pytest.mark.parametrize("value", ["", "NONE", "Wealth", "TRANSACTION", " none", "none ", "x"])
def test_validate_regime_selector_rejects_empty_and_wrong_case(value: str) -> None:
    with pytest.raises(InvalidRegimeSelectorError) as error:
        validate_regime_selector(value)
    message = str(error.value)
    assert repr(value) in message
    for regime in REGIMES:
        assert regime in message


@pytest.mark.parametrize("value", ["", "WEALTH"])
def test_regime_flow_directory_and_label_reject_invalid_without_disk_effects(
    tmp_path: Path, value: str
) -> None:
    with pytest.raises(InvalidRegimeSelectorError):
        regime_flow_directory(tmp_path, value)
    with pytest.raises(InvalidRegimeSelectorError):
        regime_label(value)
    assert list(tmp_path.iterdir()) == []


def test_regime_flow_directory_none_returns_base(tmp_path: Path) -> None:
    assert regime_flow_directory(tmp_path, None) == tmp_path
    assert regime_flow_directory(tmp_path, "wealth") == tmp_path / "regimes" / "wealth"


def test_regime_label_uses_all_for_none() -> None:
    assert regime_label(None) == "all"
    assert regime_label("wealth") == "wealth"


def test_format_run_summary_contains_all_fields() -> None:
    text = format_run_summary("none", 2, 1, 0, 1, Path("/x/regimes/none"))
    assert "regime=none" in text
    assert "total=2" in text and "completed=1" in text
    assert "skipped=0" in text and "failed=1" in text
    assert "/x/regimes/none" in text


def test_exit_code_nonzero_iff_failed() -> None:
    assert exit_code_for_failed(0) == 0
    assert exit_code_for_failed(3) != 0


def test_timing_fields_omit_missing_stages() -> None:
    assert timing_fields(None, 1.5) == {"regime": "all", "simulation_seconds": 1.5}
    assert timing_fields("wealth", 1.0, 2.0) == {
        "regime": "wealth", "simulation_seconds": 1.0, "analysis_seconds": 2.0,
    }
