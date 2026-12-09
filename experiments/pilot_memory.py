"""Plano de memória do piloto: estimativa em função de U e auto-degradação."""

from dataclasses import dataclass
from math import ceil, floor
from pathlib import Path
import sys

import numpy as np

from experiments.configuration import ExecutionConfig, MemoryEstimate
from experiments.pilot_configuration import PilotConfig


_MEMINFO_PATH = Path("/proc/meminfo")
_CGROUP_LIMIT_PATHS = (
    Path("/sys/fs/cgroup/memory.max"),  # cgroup v2
    Path("/sys/fs/cgroup/memory.high"),  # cgroup v2
    Path("/sys/fs/cgroup/memory/memory.limit_in_bytes"),  # cgroup v1
)

# RSS medida (/proc/self/status, VmRSS) de um processo que importa numpy, numba,
# matplotlib, experiments.* e simulation.engine: ~100 MiB (9 MiB do interpretador
# puro, ~88 MiB após importar numpy/numba/experiments). Arredondada para 128 MiB.
_INTERPRETER_BASE_BYTES = 128 << 20
# Geração: o pico excede o array final `pairs` em ~0.7x (first/second + stack).
_GENERATION_EXTRA_PAIRS_FACTOR = 0.7
# Carga: load_npz faz np.load + .copy() por array, então o pico excede a cópia
# residual em ~1x o maior array (pairs ~ common); a validação/hash (tobytes de
# pairs) tem o mesmo excesso, mas ocorre depois que os originais foram liberados.
_LOAD_EXTRA_COMMON_FACTOR = 1.0
_SERIALIZATION_MARGIN_FRACTION = 0.10
_MIN_SERIALIZATION_MARGIN_BYTES = 1 << 20
_SCENARIOS_PER_REALIZATION = 9

_FLOAT = np.dtype(np.float64).itemsize
_INT = np.dtype(np.int64).itemsize
_BOOL = np.dtype(np.bool_).itemsize
_STATUS = np.dtype(np.int16).itemsize
_INT8 = np.dtype(np.int8).itemsize


@dataclass(frozen=True)
class PilotMemoryPlan:
    """Plano de memória escolhido para a execução do piloto.

    ``budget_bytes`` é 0 quando a memória disponível não pôde ser lida
    (``available_bytes is None``); nesse caso só vale a restrição estrutural.
    """

    max_workers: int
    requested_max_unique_realizations: int
    max_unique_realizations: int
    estimate: MemoryEstimate
    budget_bytes: int
    available_bytes: int | None
    degraded: bool


def _parse_limit(text: str) -> int | None:
    """Devolve o limite em bytes, ou None quando ilimitado (`max`)."""
    value = text.strip()
    if value == "max":
        return None
    parsed = int(value)
    if parsed < 0:
        raise ValueError("limite negativo")
    return parsed


def read_available_memory_bytes() -> int | None:
    """Lê MemAvailable, limitado pelo cgroup quando menor; None em qualquer falha."""
    try:
        available: int | None = None
        for line in _MEMINFO_PATH.read_text(encoding="ascii").splitlines():
            if line.startswith("MemAvailable:"):
                fields = line.split()
                if len(fields) != 3 or fields[2] != "kB":
                    return None
                available = int(fields[1]) * 1024
                break
        if available is None or available < 0:
            return None
        for path in _CGROUP_LIMIT_PATHS:
            if not path.exists():
                continue
            limit = _parse_limit(path.read_text(encoding="ascii"))
            if limit is not None and limit < available:
                available = limit
        return available
    except Exception:
        return None


def estimate_pilot_memory(
    config: PilotConfig,
    max_workers: int,
    unique_realizations: int,
) -> MemoryEstimate:
    """Estimativa de pico de um lote com ``U`` realizações distintas.

    A parcela de entrada cresce com ``U``; saída e scratch usam
    ``batch_size = min(max_workers, grade)`` fixo, e ``U`` é limitado ao lote.
    """
    if max_workers < 1:
        raise ValueError("max_workers deve ser >= 1")
    if unique_realizations < 1:
        raise ValueError("unique_realizations deve ser >= 1")
    grid_size = config.n_realizations * len(config.configurations)
    batch_size = min(max_workers, grid_size)
    unique = min(unique_realizations, batch_size, config.n_realizations)

    n_agents = config.n_agents
    n_steps = config.n_steps
    trades = n_agents // 2
    history_steps = len(
        set(range(0, n_steps + 1, config.snapshot_interval))
        | set(config.required_snapshot_steps)
        | {0, n_steps}
    )

    pairs_bytes = n_steps * trades * 2 * _INT
    common_bytes = (
        n_agents * _FLOAT  # aversion
        + pairs_bytes
        + n_steps * trades * _BOOL  # first_agent_wins
        + n_agents * _INT  # mobility_tiebreak
    )
    metadata_bytes = (
        unique * _INT + batch_size * (_INT + _INT8 + _FLOAT) + history_steps * _INT
    )
    input_bytes = unique * common_bytes + metadata_bytes

    per_scenario_output = (
        history_steps * n_agents * _FLOAT  # history_wealth
        + n_steps * 4 * _FLOAT  # quatro séries
        + 11 * _FLOAT
    )
    output_bytes = batch_size * per_scenario_output

    # Pico = máximo sobre fases (não soma de transitórios não simultâneos).
    # A realização em carga/geração já está contada em `input_bytes` (é uma das U
    # residentes); só o excesso de trabalho sobre a cópia final é somado.
    batch_scratch = batch_size * (n_agents * _FLOAT + _STATUS)  # scratch_sorted + status
    load_phase = input_bytes + ceil(_LOAD_EXTRA_COMMON_FACTOR * common_bytes)
    generation_phase = input_bytes + ceil(_GENERATION_EXTRA_PAIRS_FACTOR * pairs_bytes)
    execution_phase = input_bytes + output_bytes + batch_scratch
    # Buffers de entrada do lote são liberados antes de finalizar (req. 10.11).
    finalization_phase = output_bytes + per_scenario_output
    peak = max(load_phase, generation_phase, execution_phase, finalization_phase)
    scratch_bytes = (
        max(peak - input_bytes - output_bytes, batch_scratch) + _INTERPRETER_BASE_BYTES
    )

    accounted = input_bytes + output_bytes + scratch_bytes
    margin = max(
        _MIN_SERIALIZATION_MARGIN_BYTES,
        ceil(accounted * _SERIALIZATION_MARGIN_FRACTION),
    )
    return MemoryEstimate(
        batch_size=batch_size,
        worst_case_unique_realizations=unique,
        input_bytes=input_bytes,
        output_bytes=output_bytes,
        scratch_bytes=scratch_bytes,
        serialization_margin_bytes=margin,
        total_bytes=accounted + margin,
    )


def _mib(value: int) -> str:
    return f"{value / (1 << 20):.1f} MiB"


def _warn(message: str) -> None:
    print(f"aviso: {message}", file=sys.stderr)


def plan_pilot_memory(
    config: PilotConfig,
    execution: ExecutionConfig,
    *,
    memory_budget_fraction: float = 0.80,
) -> PilotMemoryPlan:
    """Escolhe o maior U que cabe no orçamento; rejeita só se U=1 não couber."""
    if not isinstance(config, PilotConfig):
        raise TypeError("config deve ser uma PilotConfig")
    if not isinstance(execution, ExecutionConfig):
        raise TypeError("execution deve ser uma ExecutionConfig")
    if not 0.0 < memory_budget_fraction <= 1.0:
        raise ValueError("memory_budget_fraction deve estar em (0, 1]")

    max_workers = execution.max_workers
    u_max = min(
        config.n_realizations,
        ceil((max_workers - 1) / _SCENARIOS_PER_REALIZATION) + 1,
    )
    available = read_available_memory_bytes()

    if available is None:
        _warn(
            "não foi possível ler a memória disponível; aplicando apenas a "
            "restrição estrutural de memória por lote, sem verificação de orçamento."
        )
        return PilotMemoryPlan(
            max_workers=max_workers,
            requested_max_unique_realizations=u_max,
            max_unique_realizations=u_max,
            estimate=estimate_pilot_memory(config, max_workers, u_max),
            budget_bytes=0,
            available_bytes=None,
            degraded=False,
        )

    budget = floor(memory_budget_fraction * available)
    for unique in range(u_max, 0, -1):
        estimate = estimate_pilot_memory(config, max_workers, unique)
        if estimate.total_bytes <= budget:
            degraded = unique < u_max
            if degraded:
                _warn(
                    f"memória insuficiente para {u_max} realizações distintas por lote "
                    f"(orçamento de {_mib(budget)}); reduzindo para {unique}. "
                    f"Estimativa adotada: {_mib(estimate.total_bytes)}."
                )
            return PilotMemoryPlan(
                max_workers=max_workers,
                requested_max_unique_realizations=u_max,
                max_unique_realizations=unique,
                estimate=estimate,
                budget_bytes=budget,
                available_bytes=available,
                degraded=degraded,
            )

    single = estimate_pilot_memory(config, max_workers, 1)
    fitting_workers = next(
        (
            workers
            for workers in range(max_workers - 1, 0, -1)
            if estimate_pilot_memory(config, workers, 1).total_bytes <= budget
        ),
        None,
    )
    if fitting_workers is not None:
        suggestion = f"use no máximo max_workers={fitting_workers}"
    else:
        minimum = estimate_pilot_memory(config, 1, 1).total_bytes
        needed_available = ceil(minimum / memory_budget_fraction)
        suggestion = (
            "nem max_workers=1 cabe; são necessários pelo menos "
            f"{_mib(needed_available)} de memória disponível "
            f"(estimativa mínima de {_mib(minimum)})"
        )
    raise ValueError(
        f"memória insuficiente para o piloto: estimativa com 1 realização distinta "
        f"e max_workers={max_workers} é {_mib(single.total_bytes)}, acima do "
        f"orçamento de {_mib(budget)} ({memory_budget_fraction:.0%} de "
        f"{_mib(available)} disponíveis). Sugestão: {suggestion}."
    )
