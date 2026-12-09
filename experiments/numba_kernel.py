"""Núcleo numérico serial para batches de cenários experimentais.

O módulo não gera aleatoriedade nem acessa o sistema de arquivos. As entradas
comuns são somente lidas e cada cenário escreve exclusivamente na sua linha
dos buffers de saída.
"""

from __future__ import annotations

from dataclasses import dataclass
from numbers import Integral
from typing import Any

import numpy as np

try:  # Numba é uma dependência de produção, mas mantém-se um fallback importável.
    import numba
    from numba import get_num_threads, njit, prange, set_num_threads

    _NUMBA_AVAILABLE = True
except ImportError:  # pragma: no cover - usado somente em ambientes sem a dependência.
    numba = None  # type: ignore[assignment]
    _NUMBA_AVAILABLE = False

    def njit(*args: Any, **kwargs: Any) -> Any:
        """Decorator compatível para permitir smoke tests sem Numba instalado."""
        if args and callable(args[0]) and len(args) == 1 and not kwargs:
            return args[0]

        def decorate(function: Any) -> Any:
            return function

        return decorate

    def prange(*args: Any) -> range:
        return range(*args)

    def get_num_threads() -> int:
        return 1

    def set_num_threads(value: int) -> None:
        if value != 1:
            raise RuntimeError("Numba não está disponível")


REGIME_NONE = 0
REGIME_WEALTH = 1
REGIME_TRANSACTION = 2

STATUS_OK = 0
STATUS_INVALID_INPUT = 1
STATUS_INVALID_REGIME = 2
STATUS_INVALID_INDEX = 3
STATUS_DUPLICATE_PAIR = 4
STATUS_INVALID_SNAPSHOT = 5
STATUS_NONFINITE = 6


@dataclass
class BatchOutputs:
    """Buffers mutáveis pré-alocados para um batch de cenários.

    A primeira dimensão de todos os buffers pertence ao cenário. O histórico
    final é reutilizado como ``final_wealth`` para evitar uma cópia adicional.
    ``scratch_sorted`` é transitório e não deve ser persistido.
    """

    history_wealth: np.ndarray
    gini: np.ndarray
    max_share: np.ndarray
    volume: np.ndarray
    revenue: np.ndarray
    final_cash: np.ndarray
    final_total_wealth: np.ndarray
    final_mean_wealth: np.ndarray
    final_median_wealth: np.ndarray
    final_min_wealth: np.ndarray
    final_max_wealth: np.ndarray
    final_gini: np.ndarray
    final_max_share: np.ndarray
    max_conservation_error: np.ndarray
    min_wealth_observed: np.ndarray
    max_cash: np.ndarray
    status_code: np.ndarray
    scratch_sorted: np.ndarray

    @property
    def final_wealth(self) -> np.ndarray:
        """Retorna a riqueza final de cada cenário sem alocar outro buffer."""
        return self.history_wealth[:, -1, :]

    @property
    def batch_size(self) -> int:
        """Quantidade de cenários representados pelos buffers."""
        return int(self.history_wealth.shape[0])


def allocate_batch_outputs(
    batch_size: int,
    n_agents: int,
    n_steps: int,
    n_snapshots: int,
) -> BatchOutputs:
    """Aloca buffers C-contíguos para um batch numérico.

    Os argumentos descrevem somente dimensões. A validação de conteúdo das
    entradas comuns ocorre antes de chamar o núcleo compilado.
    """
    for name, value in (
        ("batch_size", batch_size),
        ("n_agents", n_agents),
        ("n_steps", n_steps),
        ("n_snapshots", n_snapshots),
    ):
        if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
            raise TypeError(f"{name} deve ser inteiro")
        if int(value) < 1:
            raise ValueError(f"{name} deve ser >= 1")

    b = int(batch_size)
    n = int(n_agents)
    t = int(n_steps)
    s = int(n_snapshots)
    zeros_float_b = lambda: np.zeros(b, dtype=np.float64)
    return BatchOutputs(
        history_wealth=np.empty((b, s, n), dtype=np.float64),
        gini=np.empty((b, t), dtype=np.float64),
        max_share=np.empty((b, t), dtype=np.float64),
        volume=np.empty((b, t), dtype=np.float64),
        revenue=np.empty((b, t), dtype=np.float64),
        final_cash=zeros_float_b(),
        final_total_wealth=zeros_float_b(),
        final_mean_wealth=zeros_float_b(),
        final_median_wealth=zeros_float_b(),
        final_min_wealth=zeros_float_b(),
        final_max_wealth=zeros_float_b(),
        final_gini=zeros_float_b(),
        final_max_share=zeros_float_b(),
        max_conservation_error=zeros_float_b(),
        min_wealth_observed=zeros_float_b(),
        max_cash=zeros_float_b(),
        status_code=np.full(b, STATUS_INVALID_INPUT, dtype=np.int16),
        scratch_sorted=np.empty((b, n), dtype=np.float64),
    )


@njit(cache=True, fastmath=False)
def _sum_serial(values: np.ndarray) -> float:
    """Soma com a redução de ponto flutuante usada pelo ``numpy.sum`` 1-D."""
    length = values.shape[0]
    if length == 0:
        return 0.0
    if length < 8:
        result = 0.0
        for index in range(length):
            result += values[index]
        return result
    if length > 128:
        split = (length // 2) - ((length // 2) % 8)
        return _sum_serial(values[:split]) + _sum_serial(values[split:])

    accumulators = np.empty(8, dtype=np.float64)
    for index in range(8):
        accumulators[index] = values[index]
    index = 8
    while index + 8 <= length:
        for offset in range(8):
            accumulators[offset] += values[index + offset]
        index += 8
    result = (
        (accumulators[0] + accumulators[1])
        + (accumulators[2] + accumulators[3])
    ) + (
        (accumulators[4] + accumulators[5])
        + (accumulators[6] + accumulators[7])
    )
    while index < length:
        result += values[index]
        index += 1
    return result


@njit(cache=True, fastmath=False)
def _gini_from_sorted(sorted_wealth: np.ndarray, total: float) -> float:
    if total == 0.0:
        return 0.0
    n_agents = sorted_wealth.shape[0]
    weighted_values = np.empty(n_agents, dtype=np.float64)
    for index in range(n_agents):
        weighted_values[index] = float(index + 1) * sorted_wealth[index]
    weighted_sum = _sum_serial(weighted_values)
    return (2.0 * weighted_sum / (float(n_agents) * total)) - (
        float(n_agents + 1) / float(n_agents)
    )


@njit(cache=True, fastmath=False)
def _max_share(wealth: np.ndarray, total: float) -> float:
    if total == 0.0:
        return 0.0
    maximum = wealth[0]
    for index in range(1, wealth.shape[0]):
        if wealth[index] > maximum:
            maximum = wealth[index]
    return maximum / total


@njit(cache=True, fastmath=False)
def _conservation_error(wealth: np.ndarray, cash: float, initial_total: float) -> float:
    return abs(_sum_serial(wealth) + cash - initial_total) / initial_total


@njit(cache=True, fastmath=False)
def _run_one_scenario(
    scenario_index: int,
    common_index: int,
    regime_code: int,
    tax_rate: float,
    initial_wealth: float,
    aversion: np.ndarray,
    pairs: np.ndarray,
    first_agent_wins: np.ndarray,
    snapshot_steps: np.ndarray,
    history_wealth: np.ndarray,
    gini: np.ndarray,
    max_share: np.ndarray,
    volume: np.ndarray,
    revenue: np.ndarray,
    final_cash: np.ndarray,
    final_total_wealth: np.ndarray,
    final_mean_wealth: np.ndarray,
    final_median_wealth: np.ndarray,
    final_min_wealth: np.ndarray,
    final_max_wealth: np.ndarray,
    final_gini: np.ndarray,
    final_max_share: np.ndarray,
    max_conservation_error: np.ndarray,
    min_wealth_observed: np.ndarray,
    max_cash: np.ndarray,
    status_code: np.ndarray,
    scratch_sorted: np.ndarray,
) -> int:
    """Executa um cenário completo usando somente entradas injetadas.

    O retorno é ``STATUS_OK`` ou um código numérico de falha estrutural. A
    função não usa RNG, relógio, arquivos, objetos Python ou estado de outro
    cenário.
    """
    if (
        scenario_index < 0
        or scenario_index >= history_wealth.shape[0]
        or scenario_index >= gini.shape[0]
        or scenario_index >= status_code.shape[0]
    ):
        return STATUS_INVALID_INPUT
    status_code[scenario_index] = STATUS_INVALID_INPUT

    n_agents = aversion.shape[1]
    if (
        n_agents < 2
        or aversion.ndim != 2
        or pairs.ndim != 4
        or aversion.shape[0] != pairs.shape[0]
        or pairs.shape[3] != 2
        or pairs.shape[2] != n_agents // 2
        or first_agent_wins.ndim != 3
        or first_agent_wins.shape[0] != pairs.shape[0]
        or first_agent_wins.shape[1] != pairs.shape[1]
        or first_agent_wins.shape[2] != pairs.shape[2]
        or history_wealth.shape[1] != snapshot_steps.shape[0]
        or history_wealth.shape[2] != n_agents
        or gini.shape[1] != pairs.shape[1]
        or max_share.shape[1] != pairs.shape[1]
        or volume.shape[1] != pairs.shape[1]
        or revenue.shape[1] != pairs.shape[1]
        or scratch_sorted.shape[1] != n_agents
        or common_index < 0
        or common_index >= pairs.shape[0]
    ):
        return STATUS_INVALID_INPUT
    if regime_code < REGIME_NONE or regime_code > REGIME_TRANSACTION:
        status_code[scenario_index] = STATUS_INVALID_REGIME
        return STATUS_INVALID_REGIME
    if not np.isfinite(initial_wealth) or initial_wealth <= 0.0:
        status_code[scenario_index] = STATUS_NONFINITE
        return STATUS_NONFINITE
    if not np.isfinite(tax_rate) or tax_rate < 0.0 or tax_rate > 1.0:
        status_code[scenario_index] = STATUS_INVALID_INPUT
        return STATUS_INVALID_INPUT
    if snapshot_steps.shape[0] < 1 or snapshot_steps[0] != 0:
        status_code[scenario_index] = STATUS_INVALID_SNAPSHOT
        return STATUS_INVALID_SNAPSHOT
    if snapshot_steps[-1] != pairs.shape[1]:
        status_code[scenario_index] = STATUS_INVALID_SNAPSHOT
        return STATUS_INVALID_SNAPSHOT
    for snapshot_index in range(snapshot_steps.shape[0]):
        step = snapshot_steps[snapshot_index]
        if step < 0 or step > pairs.shape[1]:
            status_code[scenario_index] = STATUS_INVALID_SNAPSHOT
            return STATUS_INVALID_SNAPSHOT
        if snapshot_index > 0 and step <= snapshot_steps[snapshot_index - 1]:
            status_code[scenario_index] = STATUS_INVALID_SNAPSHOT
            return STATUS_INVALID_SNAPSHOT
    for agent in range(n_agents):
        if (
            not np.isfinite(aversion[common_index, agent])
            or aversion[common_index, agent] < 0.0
            or aversion[common_index, agent] >= 1.0
        ):
            status_code[scenario_index] = STATUS_NONFINITE
            return STATUS_NONFINITE

    wealth = np.empty(n_agents, dtype=np.float64)
    for agent in range(n_agents):
        wealth[agent] = initial_wealth
        history_wealth[scenario_index, 0, agent] = initial_wealth

    initial_total = initial_wealth * float(n_agents)
    cash = 0.0
    maximum_cash = 0.0
    minimum_wealth = initial_wealth
    conservation = 0.0
    snapshot_index = 1
    trades_per_step = n_agents // 2
    n_steps = pairs.shape[1]
    transaction_tax_rate = tax_rate if regime_code == REGIME_TRANSACTION else 0.0
    wealth_tax_rate = tax_rate if regime_code == REGIME_WEALTH else 0.0

    for step_index in range(n_steps):
        step_volume = 0.0
        for trade_index in range(trades_per_step):
            first = int(pairs[common_index, step_index, trade_index, 0])
            second = int(pairs[common_index, step_index, trade_index, 1])
            if first < 0 or first >= n_agents or second < 0 or second >= n_agents:
                status_code[scenario_index] = STATUS_INVALID_INDEX
                return STATUS_INVALID_INDEX
            if first == second:
                status_code[scenario_index] = STATUS_DUPLICATE_PAIR
                return STATUS_DUPLICATE_PAIR

            available_first = (1.0 - aversion[common_index, first]) * wealth[first]
            available_second = (1.0 - aversion[common_index, second]) * wealth[second]
            stake = available_first if available_first < available_second else available_second
            winner = first if first_agent_wins[common_index, step_index, trade_index] else second
            loser = second if first_agent_wins[common_index, step_index, trade_index] else first
            tax = transaction_tax_rate * stake
            wealth[winner] += stake - tax
            wealth[loser] -= stake
            cash += tax
            step_volume += stake

        if regime_code == REGIME_WEALTH:
            taxes = np.empty(n_agents, dtype=np.float64)
            for agent in range(n_agents):
                taxes[agent] = wealth_tax_rate * wealth[agent]
                wealth[agent] -= taxes[agent]
            cash += _sum_serial(taxes)

        step_revenue = cash
        if step_revenue > maximum_cash:
            maximum_cash = step_revenue
        for agent in range(n_agents):
            if wealth[agent] < minimum_wealth:
                minimum_wealth = wealth[agent]

        current_error = _conservation_error(wealth, cash, initial_total)
        if current_error > conservation:
            conservation = current_error

        share = cash / float(n_agents)
        for agent in range(n_agents):
            wealth[agent] += share
        cash = 0.0

        for agent in range(n_agents):
            if not np.isfinite(wealth[agent]):
                status_code[scenario_index] = STATUS_NONFINITE
                return STATUS_NONFINITE

        current_error = _conservation_error(wealth, cash, initial_total)
        if current_error > conservation:
            conservation = current_error

        total = _sum_serial(wealth)
        maximum = wealth[0]
        minimum = wealth[0]
        for agent in range(1, n_agents):
            if wealth[agent] > maximum:
                maximum = wealth[agent]
            if wealth[agent] < minimum:
                minimum = wealth[agent]
        scratch_sorted[scenario_index, :] = wealth
        scratch_sorted[scenario_index, :].sort()
        sorted_values = scratch_sorted[scenario_index]
        sorted_total = _sum_serial(sorted_values)
        gini_value = _gini_from_sorted(sorted_values, sorted_total)
        max_share_value = _max_share(wealth, total)
        output_step = step_index
        gini[scenario_index, output_step] = gini_value
        max_share[scenario_index, output_step] = max_share_value
        volume[scenario_index, output_step] = step_volume / initial_total
        revenue[scenario_index, output_step] = step_revenue / initial_total

        if snapshot_index < snapshot_steps.shape[0] and snapshot_steps[snapshot_index] == step_index + 1:
            for agent in range(n_agents):
                history_wealth[scenario_index, snapshot_index, agent] = wealth[agent]
            snapshot_index += 1

    if snapshot_index != snapshot_steps.shape[0]:
        status_code[scenario_index] = STATUS_INVALID_SNAPSHOT
        return STATUS_INVALID_SNAPSHOT

    total = _sum_serial(wealth)
    maximum = wealth[0]
    minimum = wealth[0]
    for agent in range(1, n_agents):
        if wealth[agent] > maximum:
            maximum = wealth[agent]
        if wealth[agent] < minimum:
            minimum = wealth[agent]
    scratch_sorted[scenario_index, :] = wealth
    scratch_sorted[scenario_index, :].sort()
    sorted_values = scratch_sorted[scenario_index]
    sorted_total = _sum_serial(sorted_values)
    final_gini_value = _gini_from_sorted(sorted_values, sorted_total)
    final_max_share_value = _max_share(wealth, total)

    final_cash[scenario_index] = cash
    final_total_wealth[scenario_index] = total
    final_mean_wealth[scenario_index] = total / float(n_agents)
    if n_agents % 2 == 0:
        final_median_wealth[scenario_index] = (
            sorted_values[n_agents // 2 - 1] + sorted_values[n_agents // 2]
        ) / 2.0
    else:
        final_median_wealth[scenario_index] = sorted_values[n_agents // 2]
    final_min_wealth[scenario_index] = minimum
    final_max_wealth[scenario_index] = maximum
    final_gini[scenario_index] = final_gini_value
    final_max_share[scenario_index] = final_max_share_value
    max_conservation_error[scenario_index] = conservation
    min_wealth_observed[scenario_index] = minimum_wealth
    max_cash[scenario_index] = maximum_cash
    status_code[scenario_index] = STATUS_OK
    return STATUS_OK


def run_one_scenario_serial(
    scenario_index: int,
    common_index: int,
    regime_code: int,
    tax_rate: float,
    initial_wealth: float,
    aversion: np.ndarray,
    pairs: np.ndarray,
    first_agent_wins: np.ndarray,
    snapshot_steps: np.ndarray,
    outputs: BatchOutputs,
) -> int:
    """Adaptador Python para executar um cenário nos buffers fornecidos."""
    return int(
        _run_one_scenario(
            scenario_index,
            common_index,
            regime_code,
            tax_rate,
            initial_wealth,
            np.ascontiguousarray(aversion[None, :]) if aversion.ndim == 1 else aversion,
            pairs,
            first_agent_wins,
            snapshot_steps,
            outputs.history_wealth,
            outputs.gini,
            outputs.max_share,
            outputs.volume,
            outputs.revenue,
            outputs.final_cash,
            outputs.final_total_wealth,
            outputs.final_mean_wealth,
            outputs.final_median_wealth,
            outputs.final_min_wealth,
            outputs.final_max_wealth,
            outputs.final_gini,
            outputs.final_max_share,
            outputs.max_conservation_error,
            outputs.min_wealth_observed,
            outputs.max_cash,
            outputs.status_code,
            outputs.scratch_sorted,
        )
    )


@njit(cache=True, fastmath=False)
def run_batch_sequential_kernel(
    scenario_common_index: np.ndarray,
    regime_codes: np.ndarray,
    tax_rates: np.ndarray,
    initial_wealth: float,
    aversion: np.ndarray,
    pairs: np.ndarray,
    first_agent_wins: np.ndarray,
    snapshot_steps: np.ndarray,
    history_wealth: np.ndarray,
    gini: np.ndarray,
    max_share: np.ndarray,
    volume: np.ndarray,
    revenue: np.ndarray,
    final_cash: np.ndarray,
    final_total_wealth: np.ndarray,
    final_mean_wealth: np.ndarray,
    final_median_wealth: np.ndarray,
    final_min_wealth: np.ndarray,
    final_max_wealth: np.ndarray,
    final_gini: np.ndarray,
    final_max_share: np.ndarray,
    max_conservation_error: np.ndarray,
    min_wealth_observed: np.ndarray,
    max_cash: np.ndarray,
    status_code: np.ndarray,
    scratch_sorted: np.ndarray,
) -> None:
    """Execute a bounded batch with a serial outer loop.

    The dispatcher deliberately contains no work-sharing or nested parallelism.
    All arithmetic for an individual scenario remains in ``_run_one_scenario``.
    """
    for scenario_index in range(scenario_common_index.shape[0]):
        _run_one_scenario(
            scenario_index,
            int(scenario_common_index[scenario_index]),
            int(regime_codes[scenario_index]),
            tax_rates[scenario_index],
            initial_wealth,
            aversion,
            pairs,
            first_agent_wins,
            snapshot_steps,
            history_wealth,
            gini,
            max_share,
            volume,
            revenue,
            final_cash,
            final_total_wealth,
            final_mean_wealth,
            final_median_wealth,
            final_min_wealth,
            final_max_wealth,
            final_gini,
            final_max_share,
            max_conservation_error,
            min_wealth_observed,
            max_cash,
            status_code,
            scratch_sorted,
        )


@njit(parallel=True, cache=True, fastmath=False)
def run_batch_parallel_kernel(
    scenario_common_index: np.ndarray,
    regime_codes: np.ndarray,
    tax_rates: np.ndarray,
    initial_wealth: float,
    aversion: np.ndarray,
    pairs: np.ndarray,
    first_agent_wins: np.ndarray,
    snapshot_steps: np.ndarray,
    history_wealth: np.ndarray,
    gini: np.ndarray,
    max_share: np.ndarray,
    volume: np.ndarray,
    revenue: np.ndarray,
    final_cash: np.ndarray,
    final_total_wealth: np.ndarray,
    final_mean_wealth: np.ndarray,
    final_median_wealth: np.ndarray,
    final_min_wealth: np.ndarray,
    final_max_wealth: np.ndarray,
    final_gini: np.ndarray,
    final_max_share: np.ndarray,
    max_conservation_error: np.ndarray,
    min_wealth_observed: np.ndarray,
    max_cash: np.ndarray,
    status_code: np.ndarray,
    scratch_sorted: np.ndarray,
) -> None:
    """Execute a bounded batch with ``prange`` only across scenarios."""
    for scenario_index in prange(scenario_common_index.shape[0]):
        _run_one_scenario(
            scenario_index,
            int(scenario_common_index[scenario_index]),
            int(regime_codes[scenario_index]),
            tax_rates[scenario_index],
            initial_wealth,
            aversion,
            pairs,
            first_agent_wins,
            snapshot_steps,
            history_wealth,
            gini,
            max_share,
            volume,
            revenue,
            final_cash,
            final_total_wealth,
            final_mean_wealth,
            final_median_wealth,
            final_min_wealth,
            final_max_wealth,
            final_gini,
            final_max_share,
            max_conservation_error,
            min_wealth_observed,
            max_cash,
            status_code,
            scratch_sorted,
        )


@dataclass(frozen=True)
class CompilationInfo:
    """Information returned after the two dispatcher signatures are warmed."""

    numba_available: bool
    sequential_signatures: tuple[Any, ...]
    parallel_signatures: tuple[Any, ...]
    threads_numba: int


class KernelCompilationError(RuntimeError):
    """Raised when the dispatcher warm-up cannot compile its signatures."""

    def __init__(self, message: str, cause: BaseException | None = None) -> None:
        super().__init__(message)
        self.cause = cause


class BatchExecutionError(RuntimeError):
    """Raised when the Numba runtime fails for an entire batch."""

    def __init__(self, message: str, cause: BaseException | None = None) -> None:
        super().__init__(message)
        self.cause = cause


_STATUS_MESSAGES = {
    STATUS_OK: "ok",
    STATUS_INVALID_INPUT: "entrada estrutural inválida",
    STATUS_INVALID_REGIME: "regime inválido",
    STATUS_INVALID_INDEX: "índice de agente inválido",
    STATUS_DUPLICATE_PAIR: "par de agentes contém o mesmo agente duas vezes",
    STATUS_INVALID_SNAPSHOT: "passos de snapshot inválidos",
    STATUS_NONFINITE: "valor não finito ou domínio numérico inválido",
}


def translate_status_code(status_code: int) -> str:
    """Translate a numeric kernel status into a non-empty Python diagnostic."""
    try:
        code = int(status_code)
    except (TypeError, ValueError):
        return f"status do kernel inválido: {status_code!r}"
    return _STATUS_MESSAGES.get(code, f"status do kernel desconhecido: {code}")


def translate_statuses(status_codes: np.ndarray) -> tuple[str, ...]:
    """Translate one status diagnostic for every scenario in a batch."""
    values = np.asarray(status_codes)
    if values.ndim != 1:
        raise ValueError("status_codes deve ser um vetor")
    return tuple(translate_status_code(int(value)) for value in values)


def status_message(status_code: int) -> str:
    """Compatibility alias for translating one scenario status."""
    return translate_status_code(status_code)


def status_messages(status_codes: np.ndarray) -> tuple[str, ...]:
    """Compatibility alias for translating all scenario statuses."""
    return translate_statuses(status_codes)


def _batch_field(batch: Any, name: str, *aliases: str) -> Any:
    """Read a field from a ScenarioBatch or a PackedCommonInputs-compatible object."""
    for field_name in (name, *aliases):
        if hasattr(batch, field_name):
            return getattr(batch, field_name)
    packed = getattr(batch, "packed", None)
    if packed is not None:
        for field_name in (name, *aliases):
            if hasattr(packed, field_name):
                return getattr(packed, field_name)
    raise TypeError(f"batch não fornece o campo {name!r}")


def _as_contiguous_array(value: Any, name: str, dtype: np.dtype[Any]) -> np.ndarray:
    array = np.asarray(value)
    if array.dtype != dtype:
        raise TypeError(f"{name} deve ter dtype {dtype}")
    return np.ascontiguousarray(array)


def _validate_batch_arrays(
    scenario_common_index: np.ndarray,
    regime_codes: np.ndarray,
    tax_rates: np.ndarray,
    aversion: np.ndarray,
    pairs: np.ndarray,
    first_agent_wins: np.ndarray,
    snapshot_steps: np.ndarray,
) -> tuple[int, int, int]:
    """Validate and return ``(batch_size, n_agents, n_steps)`` before dispatch."""
    if scenario_common_index.ndim != 1 or regime_codes.ndim != 1 or tax_rates.ndim != 1:
        raise ValueError("índices, regimes e alíquotas devem ser vetores")
    batch_size = scenario_common_index.shape[0]
    if batch_size < 1:
        raise ValueError("o batch deve conter ao menos um cenário")
    if regime_codes.shape != (batch_size,) or tax_rates.shape != (batch_size,):
        raise ValueError("metadados do cenário têm dimensões incompatíveis")
    if aversion.ndim != 2 or aversion.shape[0] < 1 or aversion.shape[1] < 2:
        raise ValueError("aversion deve ter shape (realizações, agentes), com ao menos 2 agentes")
    if pairs.ndim != 4 or pairs.shape[0] != aversion.shape[0] or pairs.shape[3] != 2:
        raise ValueError("pairs deve ter shape (realizações, passos, agentes/2, 2)")
    n_agents = aversion.shape[1]
    n_steps = pairs.shape[1]
    if pairs.shape[2] != n_agents // 2 or n_steps < 1:
        raise ValueError("pairs tem dimensões incompatíveis com aversion")
    if first_agent_wins.shape != (aversion.shape[0], n_steps, n_agents // 2):
        raise ValueError("first_agent_wins tem dimensões incompatíveis")
    if snapshot_steps.ndim != 1 or snapshot_steps.shape[0] < 1:
        raise ValueError("snapshot_steps deve ser um vetor não vazio")
    if snapshot_steps[0] != 0 or snapshot_steps[-1] != n_steps:
        raise ValueError("snapshot_steps deve começar em 0 e terminar em n_steps")
    if np.any(snapshot_steps[1:] <= snapshot_steps[:-1]):
        raise ValueError("snapshot_steps deve ser estritamente crescente")
    if np.any(scenario_common_index < 0) or np.any(scenario_common_index >= aversion.shape[0]):
        raise ValueError("scenario_common_index contém realização inválida")
    if np.any(regime_codes < REGIME_NONE) or np.any(regime_codes > REGIME_TRANSACTION):
        raise ValueError("regime_codes contém código inválido")
    if np.any(~np.isfinite(tax_rates)) or np.any(tax_rates < 0.0) or np.any(tax_rates > 1.0):
        raise ValueError("tax_rates deve estar em [0, 1] e ser finita")
    return batch_size, n_agents, n_steps


def _kernel_arguments(
    scenario_common_index: np.ndarray,
    regime_codes: np.ndarray,
    tax_rates: np.ndarray,
    initial_wealth: float,
    aversion: np.ndarray,
    pairs: np.ndarray,
    first_agent_wins: np.ndarray,
    snapshot_steps: np.ndarray,
    outputs: BatchOutputs,
) -> tuple[Any, ...]:
    return (
        scenario_common_index,
        regime_codes,
        tax_rates,
        initial_wealth,
        aversion,
        pairs,
        first_agent_wins,
        snapshot_steps,
        outputs.history_wealth,
        outputs.gini,
        outputs.max_share,
        outputs.volume,
        outputs.revenue,
        outputs.final_cash,
        outputs.final_total_wealth,
        outputs.final_mean_wealth,
        outputs.final_median_wealth,
        outputs.final_min_wealth,
        outputs.final_max_wealth,
        outputs.final_gini,
        outputs.final_max_share,
        outputs.max_conservation_error,
        outputs.min_wealth_observed,
        outputs.max_cash,
        outputs.status_code,
        outputs.scratch_sorted,
    )


def warm_numba_kernels() -> CompilationInfo:
    """Compile both dispatchers using a minimal valid input without disk effects."""
    if not _NUMBA_AVAILABLE:
        return CompilationInfo(False, (), (), 1)

    aversion = np.array([[0.25, 0.5]], dtype=np.float64)
    pairs = np.array([[[[0, 1]]]], dtype=np.int64)
    first_agent_wins = np.array([[[True]]], dtype=np.bool_)
    snapshot_steps = np.array([0, 1], dtype=np.int64)
    common_index = np.array([0], dtype=np.int64)
    regime_codes = np.array([REGIME_NONE], dtype=np.int8)
    tax_rates = np.array([0.0], dtype=np.float64)

    try:
        sequential_outputs = allocate_batch_outputs(1, 2, 1, 2)
        run_batch_sequential_kernel(
            *(_kernel_arguments(
                common_index, regime_codes, tax_rates, 1.0, aversion,
                pairs, first_agent_wins, snapshot_steps, sequential_outputs
            ))
        )
        parallel_outputs = allocate_batch_outputs(1, 2, 1, 2)
        run_batch_parallel_kernel(
            *(_kernel_arguments(
                common_index, regime_codes, tax_rates, 1.0, aversion,
                pairs, first_agent_wins, snapshot_steps, parallel_outputs
            ))
        )
    except Exception as error:
        raise KernelCompilationError("falha ao aquecer os kernels Numba", error) from error
    return CompilationInfo(
        True,
        tuple(getattr(run_batch_sequential_kernel, "signatures", ())),
        tuple(getattr(run_batch_parallel_kernel, "signatures", ())),
        int(getattr(numba.config, "NUMBA_NUM_THREADS", get_num_threads())),
    )


def execute_numba_batch(
    batch: Any,
    max_workers: int,
    *,
    initial_wealth: float | None = None,
    snapshot_steps: np.ndarray | None = None,
) -> BatchOutputs:
    """Allocate bounded outputs and execute one serial or parallel scenario batch.

    ``batch`` may be ``PackedCommonInputs`` or a ``ScenarioBatch`` exposing the
    same packed fields. ``initial_wealth`` and ``snapshot_steps`` can be supplied
    explicitly when the batch object does not carry them.
    """
    if isinstance(max_workers, (bool, np.bool_)) or not isinstance(max_workers, Integral):
        raise ValueError("max_workers deve ser um inteiro não booleano")
    max_workers = int(max_workers)
    if max_workers < 1:
        raise ValueError("max_workers deve ser >= 1")

    scenario_common_index = _as_contiguous_array(
        _batch_field(batch, "scenario_common_index", "common_index"),
        "scenario_common_index", np.dtype(np.int64)
    )
    regime_codes = _as_contiguous_array(
        _batch_field(batch, "regime_codes"), "regime_codes", np.dtype(np.int8)
    )
    tax_rates = _as_contiguous_array(
        _batch_field(batch, "tax_rates"), "tax_rates", np.dtype(np.float64)
    )
    aversion = _as_contiguous_array(_batch_field(batch, "aversion"), "aversion", np.dtype(np.float64))
    pairs = _as_contiguous_array(_batch_field(batch, "pairs"), "pairs", np.dtype(np.int64))
    first_agent_wins = _as_contiguous_array(
        _batch_field(batch, "first_agent_wins"), "first_agent_wins", np.dtype(np.bool_)
    )
    if snapshot_steps is None:
        snapshot_steps = getattr(batch, "snapshot_steps", None)
    if snapshot_steps is None:
        raise TypeError("snapshot_steps deve ser fornecido pelo batch ou como argumento")
    snapshot_steps = _as_contiguous_array(snapshot_steps, "snapshot_steps", np.dtype(np.int64))
    if initial_wealth is None:
        initial_wealth = getattr(batch, "initial_wealth", None)
        if initial_wealth is None:
            config = getattr(batch, "config", getattr(batch, "experiment_config", None))
            initial_wealth = getattr(config, "initial_wealth", 1.0)
    if isinstance(initial_wealth, (bool, np.bool_)):
        raise TypeError("initial_wealth deve ser numérico")
    try:
        initial_wealth = float(initial_wealth)
    except (TypeError, ValueError) as error:
        raise TypeError("initial_wealth deve ser numérico") from error
    if not np.isfinite(initial_wealth) or initial_wealth <= 0.0:
        raise ValueError("initial_wealth deve ser finito e positivo")

    batch_size, n_agents, n_steps = _validate_batch_arrays(
        scenario_common_index, regime_codes, tax_rates, aversion, pairs,
        first_agent_wins, snapshot_steps
    )
    if batch_size > max_workers:
        raise ValueError("o tamanho do batch não pode exceder max_workers")
    outputs = allocate_batch_outputs(batch_size, n_agents, n_steps, snapshot_steps.shape[0])
    arguments = _kernel_arguments(
        scenario_common_index, regime_codes, tax_rates, initial_wealth,
        aversion, pairs, first_agent_wins, snapshot_steps, outputs
    )

    previous_threads = int(get_num_threads())
    try:
        if max_workers == 1:
            run_batch_sequential_kernel(*arguments)
        else:
            runtime_limit = int(
                getattr(numba.config, "NUMBA_NUM_THREADS", previous_threads)
                if numba is not None else 1
            )
            physical_threads = min(max_workers, batch_size, runtime_limit)
            if physical_threads < 1:
                raise RuntimeError("o runtime Numba não oferece threads disponíveis")
            set_num_threads(physical_threads)
            run_batch_parallel_kernel(*arguments)
    except Exception as error:
        raise BatchExecutionError("falha do runtime Numba durante a execução do batch", error) from error
    finally:
        if max_workers > 1:
            try:
                set_num_threads(previous_threads)
            except Exception as restore_error:
                raise BatchExecutionError("não foi possível restaurar a máscara de threads Numba", restore_error) from restore_error
    return outputs


__all__ = [
    "BatchExecutionError",
    "BatchOutputs",
    "CompilationInfo",
    "KernelCompilationError",
    "REGIME_NONE",
    "REGIME_TRANSACTION",
    "REGIME_WEALTH",
    "STATUS_DUPLICATE_PAIR",
    "STATUS_INVALID_INDEX",
    "STATUS_INVALID_INPUT",
    "STATUS_INVALID_REGIME",
    "STATUS_INVALID_SNAPSHOT",
    "STATUS_NONFINITE",
    "STATUS_OK",
    "_run_one_scenario",
    "allocate_batch_outputs",
    "execute_numba_batch",
    "run_batch_parallel_kernel",
    "run_batch_sequential_kernel",
    "run_one_scenario_serial",
    "status_message",
    "status_messages",
    "translate_status_code",
    "translate_statuses",
    "warm_numba_kernels",
]
