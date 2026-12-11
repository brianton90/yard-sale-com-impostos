"""Plano de memória do experimento principal: escolha de U e rejeição por orçamento.

O piloto usa ``plan_pilot_memory`` (modelo de fases próprio, fixado por testes);
o experimento principal usa a estimativa estrutural ``estimate_batch_memory``
acrescida da margem de carga de uma entrada comum e da base do interpretador.
Por isso os dois planejadores coexistem.
"""
from dataclasses import dataclass
from math import ceil, floor
import warnings

from experiments.configuration import (
    ExecutionConfig,
    ExperimentConfig,
    MemoryEstimate,
    common_input_bytes,
    estimate_batch_memory,
)
from experiments.memory import _INTERPRETER_BASE_BYTES, read_available_memory_bytes


@dataclass(frozen=True)
class ExperimentMemoryPlan:
    """Plano de memória do experimento principal.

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


def _mib(value: int) -> str:
    return f"{value / (1 << 20):.1f} MiB"


def _total_bytes(
    config: ExperimentConfig, workers: int, unique: int
) -> tuple[MemoryEstimate, int]:
    """Estimativa com U residentes e total com margem de carga e base do interpretador."""
    estimate = estimate_batch_memory(
        config, ExecutionConfig(max_workers=workers), unique_realizations=unique
    )
    total = estimate.total_bytes + common_input_bytes(config) + _INTERPRETER_BASE_BYTES
    return estimate, total


def plan_experiment_memory(
    config: ExperimentConfig,
    execution: ExecutionConfig,
    *,
    memory_budget_fraction: float = 0.80,
) -> ExperimentMemoryPlan:
    """Escolhe o maior U que cabe no orçamento; levanta MemoryError se U=1 não couber."""
    if not isinstance(config, ExperimentConfig):
        raise TypeError("config deve ser uma ExperimentConfig")
    if not isinstance(execution, ExecutionConfig):
        raise TypeError("execution deve ser uma ExecutionConfig")
    if not 0.0 < memory_budget_fraction <= 1.0:
        raise ValueError("memory_budget_fraction deve estar em (0, 1]")
    max_workers = execution.max_workers
    u_max = min(
        config.n_realizations,
        ceil((max_workers - 1) / len(config.configurations)) + 1,
    )
    available = read_available_memory_bytes()
    if available is None:
        warnings.warn(
            "não foi possível ler a memória disponível; aplicando apenas a "
            "restrição estrutural de memória por lote, sem verificação de orçamento.",
            UserWarning,
            stacklevel=2,
        )
        estimate, _ = _total_bytes(config, max_workers, u_max)
        return ExperimentMemoryPlan(
            max_workers=max_workers,
            requested_max_unique_realizations=u_max,
            max_unique_realizations=u_max,
            estimate=estimate,
            budget_bytes=0,
            available_bytes=None,
            degraded=False,
        )
    budget = floor(memory_budget_fraction * available)
    for unique in range(u_max, 0, -1):
        estimate, total = _total_bytes(config, max_workers, unique)
        if total <= budget:
            degraded = unique < u_max
            if degraded:
                warnings.warn(
                    f"memória insuficiente para {u_max} realizações distintas por lote "
                    f"(orçamento de {_mib(budget)}); reduzindo para {unique}. "
                    f"Estimativa adotada: {_mib(total)}.",
                    UserWarning,
                    stacklevel=2,
                )
            return ExperimentMemoryPlan(
                max_workers=max_workers,
                requested_max_unique_realizations=u_max,
                max_unique_realizations=unique,
                estimate=estimate,
                budget_bytes=budget,
                available_bytes=available,
                degraded=degraded,
            )
    _, single = _total_bytes(config, max_workers, 1)
    fitting_workers = next(
        (
            workers
            for workers in range(max_workers - 1, 0, -1)
            if _total_bytes(config, workers, 1)[1] <= budget
        ),
        None,
    )
    if fitting_workers is not None:
        suggestion = f"reduza max_workers para no máximo {fitting_workers}"
    else:
        minimum = _total_bytes(config, 1, 1)[1]
        suggestion = (
            "nem max_workers=1 cabe; reduza n_steps ou libere memória "
            f"(são necessários pelo menos {_mib(ceil(minimum / memory_budget_fraction))} "
            f"disponíveis, estimativa mínima de {_mib(minimum)})"
        )
    raise MemoryError(
        f"memória insuficiente para o experimento: estimativa com 1 realização "
        f"distinta e max_workers={max_workers} é {_mib(single)}, acima do orçamento "
        f"de {_mib(budget)} ({memory_budget_fraction:.0%} de {_mib(available)} "
        f"disponíveis). Sugestão: {suggestion}."
    )
