from collections.abc import Mapping
from dataclasses import dataclass
import hashlib
import json
from numbers import Integral
from typing import Any, TypeAlias

import numpy as np


@dataclass(frozen=True)
class SimulationRandomness:
    aversion: np.ndarray
    pairs: np.ndarray
    first_agent_wins: np.ndarray

    def validate(self, n_agents: int, n_steps: int) -> None:
        """Validate the common random numbers consumed by one realization."""
        if not isinstance(n_agents, Integral) or isinstance(n_agents, (bool, np.bool_)):
            raise ValueError("n_agents deve ser um inteiro não booleano")
        if not isinstance(n_steps, Integral) or isinstance(n_steps, (bool, np.bool_)):
            raise ValueError("n_steps deve ser um inteiro não booleano")
        if n_agents < 2:
            raise ValueError("n_agents deve ser >= 2")
        if n_steps < 1:
            raise ValueError("n_steps deve ser >= 1")

        trades_per_step = n_agents // 2
        if not isinstance(self.aversion, np.ndarray) or self.aversion.shape != (n_agents,):
            raise ValueError("aversion tem shape incompatível")
        if not isinstance(self.pairs, np.ndarray) or self.pairs.shape != (
            n_steps,
            trades_per_step,
            2,
        ):
            raise ValueError("pairs tem shape incompatível")
        if not isinstance(self.first_agent_wins, np.ndarray) or self.first_agent_wins.shape != (
            n_steps,
            trades_per_step,
        ):
            raise ValueError("first_agent_wins tem shape incompatível")
        if not np.issubdtype(self.aversion.dtype, np.floating):
            raise ValueError("aversion deve ter dtype de ponto flutuante")
        if not np.issubdtype(self.pairs.dtype, np.integer):
            raise ValueError("pairs deve ter dtype inteiro")
        if self.first_agent_wins.dtype != np.dtype(np.bool_):
            raise ValueError("first_agent_wins deve ter dtype bool")
        if not np.all(np.isfinite(self.aversion)):
            raise ValueError("aversion contém valor não finito")
        if np.any(self.aversion < 0.0) or np.any(self.aversion >= 1.0):
            raise ValueError("aversion deve estar em [0, 1)")
        if np.any(self.pairs < 0) or np.any(self.pairs >= n_agents):
            raise ValueError("pairs contém índice inválido")
        if np.any(self.pairs[..., 0] == self.pairs[..., 1]):
            raise ValueError("pairs deve conter agentes distintos")


def _readonly(array: np.ndarray, dtype: np.dtype[Any] | None = None) -> np.ndarray:
    """Return an independent C-contiguous read-only copy of an array."""
    result = np.array(array, dtype=dtype, order="C", copy=True)
    result.setflags(write=False)
    return result


def validate_mobility_tiebreak(tiebreak: np.ndarray, n_agents: int) -> None:
    """Validate the permutation used to break mobility-ranking ties."""
    if not isinstance(tiebreak, np.ndarray) or tiebreak.shape != (n_agents,):
        raise ValueError("chave de desempate tem shape incompatível")
    if not np.issubdtype(tiebreak.dtype, np.integer):
        raise ValueError("chave de desempate deve ter dtype inteiro")
    expected = np.arange(n_agents, dtype=tiebreak.dtype)
    if not np.array_equal(np.sort(tiebreak), expected):
        raise ValueError("chave de desempate deve ser uma permutação de [0, n_agents)")


@dataclass(frozen=True)
class CommonInput:
    """Validated common input and its persisted content hash."""

    randomness: SimulationRandomness
    mobility_tiebreak: np.ndarray
    common_hash: str


CommonInputCache: TypeAlias = Mapping[int, CommonInput | tuple[SimulationRandomness, np.ndarray, str]]


@dataclass(frozen=True)
class PackedCommonInputs:
    """Deduplicated, bounded common inputs for one scenario batch.

    The arrays are indexed by unique realization first, then by scenario through
    ``scenario_common_index``. All arrays are independent C-contiguous read-only
    buffers, so a numerical worker cannot mutate the cache or another scenario's
    input.
    """

    common_realization_ids: np.ndarray
    scenario_common_index: np.ndarray
    regime_codes: np.ndarray
    tax_rates: np.ndarray
    aversion: np.ndarray
    pairs: np.ndarray
    first_agent_wins: np.ndarray
    mobility_tiebreak: np.ndarray
    common_hashes: tuple[str, ...]
    scenario_common_hashes: tuple[str, ...]

    @property
    def batch_size(self) -> int:
        return int(self.scenario_common_index.shape[0])

    @property
    def unique_realizations(self) -> int:
        return int(self.common_realization_ids.shape[0])


def _item_realization_id(item: Any) -> int:
    identity = getattr(item, "identity", item)
    value = getattr(identity, "realization_id", None)
    if value is None:
        value = getattr(item, "realization_id", None)
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Integral):
        raise ValueError("item do cenário sem realization_id inteiro")
    if value < 0:
        raise ValueError("realization_id deve ser não negativo")
    return int(value)


def _item_common_hash(item: Any) -> str | None:
    value = getattr(item, "common_hash", None)
    if value is None:
        value = getattr(item, "common_randomness_sha256", None)
    if value is None:
        return None
    if not isinstance(value, str) or not value:
        raise ValueError("common_hash do cenário deve ser uma string não vazia")
    return value


def _item_key(item: Any) -> Any:
    key = getattr(item, "key", None)
    if key is None:
        key = item
    return key


def _item_regime_and_tax_rate(item: Any) -> tuple[str, float]:
    key = _item_key(item)
    regime = getattr(key, "regime", getattr(item, "regime", None))
    tax_rate = getattr(key, "tax_rate", getattr(item, "tax_rate", None))
    if not isinstance(regime, str):
        raise ValueError("item do cenário sem regime")
    if tax_rate is None or isinstance(tax_rate, (bool, np.bool_)):
        raise ValueError("item do cenário sem tax_rate numérica")
    try:
        tax_rate_float = float(tax_rate)
    except (TypeError, ValueError) as error:
        raise ValueError("item do cenário sem tax_rate numérica") from error
    if not np.isfinite(tax_rate_float):
        raise ValueError("tax_rate deve ser finita")
    return regime, tax_rate_float


def _unpack_common_input(value: CommonInput | tuple[SimulationRandomness, np.ndarray, str]) -> CommonInput:
    if isinstance(value, CommonInput):
        return value
    if not isinstance(value, tuple) or len(value) != 3:
        raise ValueError("cache de entradas comuns contém payload incompatível")
    randomness, tiebreak, common_hash = value
    return CommonInput(randomness, tiebreak, common_hash)


def pack_common_inputs(
    items: tuple[Any, ...],
    loaded: CommonInputCache,
) -> PackedCommonInputs:
    """Pack only the common inputs referenced by a bounded scenario batch.

    ``items`` is kept in scheduler order. Distinct realizations are copied once
    in first-seen order, and ``scenario_common_index`` maps every item back to
    that deduplicated row. The cache is never modified.
    """
    if not isinstance(items, tuple):
        items = tuple(items)
    if not items:
        raise ValueError("o batch deve conter ao menos um cenário")
    if not isinstance(loaded, Mapping):
        raise TypeError("loaded deve ser um mapeamento de entradas comuns")

    realization_to_index: dict[int, int] = {}
    common_values: list[CommonInput] = []
    scenario_indexes: list[int] = []
    scenario_hashes: list[str] = []
    regime_codes: list[int] = []
    tax_rates: list[float] = []
    regime_code_by_name = {"none": 0, "wealth": 1, "transaction": 2}

    n_agents: int | None = None
    n_steps: int | None = None
    for item in items:
        realization_id = _item_realization_id(item)
        if realization_id not in loaded:
            raise ValueError(f"entrada comum ausente para realização {realization_id}")
        value = _unpack_common_input(loaded[realization_id])
        if not isinstance(value.common_hash, str) or not value.common_hash:
            raise ValueError("hash comum deve ser uma string não vazia")

        current_agents = value.randomness.aversion.shape[0] if isinstance(
            value.randomness.aversion, np.ndarray
        ) and value.randomness.aversion.ndim == 1 else -1
        current_steps = value.randomness.pairs.shape[0] if isinstance(
            value.randomness.pairs, np.ndarray
        ) and value.randomness.pairs.ndim >= 1 else -1
        if n_agents is None:
            n_agents = current_agents
            n_steps = current_steps
        if n_agents is None or n_steps is None or current_agents != n_agents or current_steps != n_steps:
            raise ValueError("entradas comuns do batch têm dimensões incompatíveis")
        value.randomness.validate(n_agents, n_steps)
        validate_mobility_tiebreak(value.mobility_tiebreak, n_agents)

        item_hash = _item_common_hash(item)
        if item_hash is not None and item_hash != value.common_hash:
            raise ValueError(f"hash comum incompatível para realização {realization_id}")

        if realization_id not in realization_to_index:
            realization_to_index[realization_id] = len(common_values)
            common_values.append(value)
        common_index = realization_to_index[realization_id]
        scenario_indexes.append(common_index)
        scenario_hashes.append(value.common_hash)

        regime, tax_rate = _item_regime_and_tax_rate(item)
        if regime not in regime_code_by_name:
            raise ValueError(f"regime inválido: {regime!r}")
        regime_codes.append(regime_code_by_name[regime])
        tax_rates.append(tax_rate)

    assert n_agents is not None
    assert n_steps is not None
    common_realization_ids = np.array(
        list(realization_to_index), dtype=np.int64, order="C", copy=True
    )
    scenario_common_index = np.array(scenario_indexes, dtype=np.int64, order="C", copy=True)
    packed_regime_codes = np.array(regime_codes, dtype=np.int8, order="C", copy=True)
    packed_tax_rates = np.array(tax_rates, dtype=np.float64, order="C", copy=True)
    packed_aversion = np.stack(
        [_readonly(value.randomness.aversion, np.dtype(np.float64)) for value in common_values],
        axis=0,
    )
    packed_pairs = np.stack(
        [_readonly(value.randomness.pairs, np.dtype(np.int64)) for value in common_values],
        axis=0,
    )
    packed_first_agent_wins = np.stack(
        [_readonly(value.randomness.first_agent_wins, np.dtype(np.bool_)) for value in common_values],
        axis=0,
    )
    packed_tiebreak = np.stack(
        [_readonly(value.mobility_tiebreak, np.dtype(np.int64)) for value in common_values],
        axis=0,
    )
    for array in (
        common_realization_ids,
        scenario_common_index,
        packed_regime_codes,
        packed_tax_rates,
        packed_aversion,
        packed_pairs,
        packed_first_agent_wins,
        packed_tiebreak,
    ):
        array.setflags(write=False)

    return PackedCommonInputs(
        common_realization_ids=common_realization_ids,
        scenario_common_index=scenario_common_index,
        regime_codes=_readonly(packed_regime_codes),
        tax_rates=_readonly(packed_tax_rates),
        aversion=_readonly(packed_aversion),
        pairs=_readonly(packed_pairs),
        first_agent_wins=_readonly(packed_first_agent_wins),
        mobility_tiebreak=_readonly(packed_tiebreak),
        common_hashes=tuple(value.common_hash for value in common_values),
        scenario_common_hashes=tuple(scenario_hashes),
    )


def generate_realization_randomness(
    realization_seed: np.random.SeedSequence,
    n_agents: int,
    n_steps: int,
) -> tuple[SimulationRandomness, np.ndarray]:
    if n_agents < 2:
        raise ValueError("n_agents deve ser >= 2")
    if n_steps < 1:
        raise ValueError("n_steps deve ser >= 1")
    population_seed, events_seed, tiebreak_seed = realization_seed.spawn(3)
    population_rng = np.random.default_rng(population_seed)
    events_rng = np.random.default_rng(events_seed)
    tiebreak_rng = np.random.default_rng(tiebreak_seed)

    aversion = population_rng.uniform(0.0, 1.0, size=n_agents)
    shape = (n_steps, n_agents // 2)
    first = events_rng.integers(0, n_agents, size=shape, dtype=np.int64)
    second = events_rng.integers(0, n_agents - 1, size=shape, dtype=np.int64)
    second += second >= first
    pairs = np.stack((first, second), axis=-1)
    first_agent_wins = events_rng.integers(0, 2, size=shape, dtype=np.int8).astype(bool)
    mobility_tiebreak = tiebreak_rng.permutation(n_agents).astype(np.int64)

    randomness = SimulationRandomness(
        aversion=_readonly(aversion),
        pairs=_readonly(pairs),
        first_agent_wins=_readonly(first_agent_wins),
    )
    randomness.validate(n_agents, n_steps)
    validate_mobility_tiebreak(mobility_tiebreak, n_agents)
    return randomness, _readonly(mobility_tiebreak)


def generate_all_randomness(
    base_seed: int,
    n_realizations: int,
    n_agents: int,
    n_steps: int,
) -> list[tuple[SimulationRandomness, np.ndarray]]:
    if n_realizations < 1:
        raise ValueError("n_realizations deve ser >= 1")
    realization_seeds = np.random.SeedSequence(base_seed).spawn(n_realizations)
    return [
        generate_realization_randomness(seed, n_agents, n_steps)
        for seed in realization_seeds
    ]


def common_randomness_sha256(
    randomness: SimulationRandomness,
    mobility_tiebreak: np.ndarray,
    metadata: dict[str, object] | None = None,
) -> str:
    digest = hashlib.sha256()
    digest.update(json.dumps(metadata or {}, sort_keys=True, separators=(",", ":")).encode("utf-8"))
    for name, array in (
        ("aversion", randomness.aversion),
        ("pairs", randomness.pairs),
        ("first_agent_wins", randomness.first_agent_wins),
        ("mobility_tiebreak", mobility_tiebreak),
    ):
        contiguous = np.ascontiguousarray(array)
        digest.update(name.encode("ascii"))
        digest.update(str(contiguous.shape).encode("ascii"))
        digest.update(contiguous.dtype.str.encode("ascii"))
        digest.update(contiguous.tobytes(order="C"))
    return digest.hexdigest()
