from pathlib import Path

import numpy as np
import pytest

from config import REGIMES
from experiments.configuration import ExperimentConfig
from experiments.pilot_configuration import PilotConfig
from experiments.regime_flow import (
    InvalidRegimeSelectorError,
    regime_flow_directory,
    validate_regime_selector,
)

_FIXED_INVALID = ("", " ", "None", "NONE", "Wealth", "wealth ", " none", "tax", "all", "transaction\n")
_ALPHABET = np.array(list("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789 _-./"))


def _invalid_regime(seed: int) -> str:
    rng = np.random.default_rng(seed)
    if seed < len(_FIXED_INVALID):
        return _FIXED_INVALID[seed]
    while True:
        length = int(rng.integers(1, 16))
        value = "".join(rng.choice(_ALPHABET, size=length))
        if value not in REGIMES:
            return value


def _snapshot(root: Path) -> list[tuple[str, bytes | None]]:
    entries: list[tuple[str, bytes | None]] = []
    for path in sorted(root.rglob("*")):
        entries.append(
            (str(path.relative_to(root)), path.read_bytes() if path.is_file() else None)
        )
    return entries


def _assert_message(error: Exception, value: str) -> None:
    message = str(error)
    assert repr(value) in message
    for regime in REGIMES:
        assert regime in message


@pytest.mark.parametrize("seed", range(30))
def test_invalid_regime_has_no_effect_on_disk(seed: int, tmp_path: Path) -> None:
    # Feature: separate-regime-execution-flows, Property 2: Regime inválido não tem efeito em disco
    # Validates: Requirements 1.5, 1.6
    value = _invalid_regime(seed)
    results_root = tmp_path / "pilots-root"
    experiments_root = tmp_path / "experiments-root"
    (tmp_path / "existing").mkdir()
    (tmp_path / "existing" / "marker.txt").write_text("conteudo")
    before = _snapshot(tmp_path)

    with pytest.raises(ValueError) as experiment_error:
        ExperimentConfig(
            experiment_id=f"invalid-{seed}", results_root=str(experiments_root), regime=value
        )
    _assert_message(experiment_error.value, value)

    with pytest.raises(ValueError) as pilot_error:
        PilotConfig(pilot_id=f"invalid-{seed}", results_root=str(results_root), regime=value)
    _assert_message(pilot_error.value, value)

    with pytest.raises(InvalidRegimeSelectorError) as selector_error:
        validate_regime_selector(value)
    _assert_message(selector_error.value, value)

    with pytest.raises(InvalidRegimeSelectorError) as directory_error:
        regime_flow_directory(tmp_path / "base", value)
    _assert_message(directory_error.value, value)

    assert _snapshot(tmp_path) == before
    assert not results_root.exists()
    assert not experiments_root.exists()
    assert not (tmp_path / "base").exists()


@pytest.mark.parametrize("regime", [None, *REGIMES])
def test_valid_regime_is_accepted_without_disk_effect(regime: str | None, tmp_path: Path) -> None:
    # Feature: separate-regime-execution-flows, Property 2: Regime inválido não tem efeito em disco
    # Validates: Requirements 1.5, 1.6
    assert validate_regime_selector(regime) == regime
    ExperimentConfig(experiment_id="valid", results_root=str(tmp_path / "e"), regime=regime)
    PilotConfig(pilot_id="valid", results_root=str(tmp_path / "p"), regime=regime)
    assert _snapshot(tmp_path) == []
