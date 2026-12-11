"""Property 4: o layout de diretórios nunca colide nem se sobrepõe.

**Validates: Requirements 3.1, 3.2, 4.4**
"""

from itertools import combinations
from pathlib import Path

import numpy as np
import pytest

from config import REGIMES
from experiments.configuration import ExperimentConfig
from experiments.pilot_configuration import PilotConfig
from experiments.regime_flow import regime_flow_directory

KINDS = ("pilot", "experiment")
REGIME_OPTIONS: tuple[str | None, ...] = (None, *REGIMES)
_FIRST = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"
_REST = _FIRST + "._-"
N_CASES = 8


def _random_identifier(rng: np.random.Generator) -> str:
    length = int(rng.integers(1, 12))
    first = _FIRST[int(rng.integers(len(_FIRST)))]
    rest = "".join(_REST[int(rng.integers(len(_REST)))] for _ in range(length - 1))
    return first + rest


def _identifiers(seed: int) -> list[str]:
    rng = np.random.default_rng(seed)
    ids = {_random_identifier(rng) for _ in range(6)}
    # Identificadores adversariais: nomes reservados e prefixos um do outro.
    ids.update({"regimes", "none", "wealth", "transaction", "a", "a.b", "a-regimes"})
    return sorted(ids)


def _is_related(first: Path, second: Path) -> bool:
    return first == second or first in second.parents or second in first.parents


def _resolve(root: Path, kind: str, identifier: str, regime: str | None) -> Path:
    """Resolve o diretório via a configuração do tipo (ou via regime_flow_directory)."""
    if kind == "pilot":
        return PilotConfig(
            pilot_id=identifier, results_root=str(root / "pilots"), regime=regime
        ).pilot_dir
    return ExperimentConfig(
        experiment_id=identifier, results_root=str(root / "experiments"), regime=regime
    ).experiment_dir


@pytest.mark.parametrize("seed", range(N_CASES))
def test_layout_is_unique_and_never_overlaps_improperly(tmp_path: Path, seed: int) -> None:
    ids = _identifiers(seed)
    entries = [
        (kind, identifier, regime)
        for kind in KINDS
        for identifier in ids
        for regime in REGIME_OPTIONS
    ]
    paths = {entry: _resolve(tmp_path, *entry) for entry in entries}

    # (a) Entradas diferentes produzem caminhos diferentes (injetividade).
    assert len(set(paths.values())) == len(entries)

    for first, second in combinations(entries, 2):
        kind_a, id_a, regime_a = first
        kind_b, id_b, regime_b = second
        related = _is_related(paths[first], paths[second])
        if (kind_a, id_a) != (kind_b, id_b):
            # (b) Outro id ou outro tipo: nunca ancestral/descendente, nem do legado.
            assert not related, (first, second)
        elif regime_a is not None and regime_b is not None:
            # (c) Mesmo id, regimes distintos e não nulos: nenhum é prefixo do outro.
            assert not related, (first, second)
        else:
            # Único parentesco permitido: legado (regime=None) como ancestral do fluxo.
            legacy, flow = (first, second) if regime_a is None else (second, first)
            assert paths[legacy] in paths[flow].parents


@pytest.mark.parametrize("seed", range(N_CASES))
def test_regime_flow_directory_matches_config_and_is_deterministic(
    tmp_path: Path, seed: int
) -> None:
    for identifier in _identifiers(seed):
        for regime in REGIME_OPTIONS:
            base = tmp_path / "experiments" / identifier
            expected = regime_flow_directory(base, regime)
            assert expected == regime_flow_directory(base, regime)
            assert expected == _resolve(tmp_path, "experiment", identifier, regime)
            if regime is None:
                assert expected == base
            else:
                assert expected == base / "regimes" / regime
