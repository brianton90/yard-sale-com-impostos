"""Cache limitado de entradas comuns validadas, carregadas uma realização por vez."""
from typing import Callable, Iterable, Mapping

from experiments.configuration import ScenarioIdentity
from experiments.randomization import CommonInput


class BoundedCommonInputCache:
    """Cache limitado de entradas comuns validadas.

    ``ensure`` remove primeiro toda realização que não é necessária ao próximo
    lote nem está em voo, e carrega/gera as ausentes sequencialmente, de modo
    que as residentes nunca excedam ``max_unique_realizations``. Uma realização
    que falha é lembrada, nunca repetida, e só seus dependentes incompletos são
    marcados como falhos (via ``fail_realization``) no estágio ``preparation``.

    ``load_one(realization_id)`` gera/valida/reconcilia com o manifesto e devolve
    o ``CommonInput``; ``fail_realization(realization_id, diagnostico)`` persiste
    a falha dos dependentes e devolve suas identidades.
    """

    def __init__(
        self,
        load_one: Callable[[int], CommonInput],
        fail_realization: Callable[[int, str], list[ScenarioIdentity]],
        max_unique_realizations: int,
    ) -> None:
        if (
            isinstance(max_unique_realizations, bool)
            or not isinstance(max_unique_realizations, int)
            or max_unique_realizations < 1
        ):
            raise ValueError("max_unique_realizations deve ser inteiro >= 1")
        self._load_one = load_one
        self._fail_realization = fail_realization
        self._max_unique = max_unique_realizations
        self._loaded: dict[int, CommonInput] = {}
        self._failed: dict[int, str] = {}

    @property
    def loaded(self) -> Mapping[int, CommonInput]:
        """Entradas residentes, usáveis direto em ``pack_common_inputs``."""
        return self._loaded

    @property
    def failed(self) -> Mapping[int, str]:
        return self._failed

    def evict_except(self, keep: Iterable[int]) -> None:
        keep_set = set(keep)
        for realization_id in [rid for rid in self._loaded if rid not in keep_set]:
            del self._loaded[realization_id]

    def ensure(
        self,
        next_batch_realizations: Iterable[int],
        in_flight_realizations: Iterable[int] = (),
    ) -> list[ScenarioIdentity]:
        """Torna residentes as entradas do próximo lote; devolve novas falhas."""
        needed = sorted(set(next_batch_realizations))
        protected = set(in_flight_realizations) | set(needed)
        self.evict_except(protected)
        failures: list[ScenarioIdentity] = []
        for realization_id in needed:
            if realization_id in self._loaded or realization_id in self._failed:
                continue
            if len(self._loaded) >= self._max_unique:
                raise RuntimeError(
                    "limite de realizações distintas excedido no cache de entradas comuns"
                )
            try:
                self._loaded[realization_id] = self._load_one(realization_id)
            except Exception as error:
                diagnostic = str(error) or "falha ao preparar entrada comum"
                self._failed[realization_id] = diagnostic
                failures.extend(self._fail_realization(realization_id, diagnostic))
        return failures


def resolve_common_hashes(
    cache: BoundedCommonInputCache, n_realizations: int
) -> dict[int, str]:
    """Valida cada entrada comum, uma residente por vez, e devolve os hashes.

    Realizações inválidas ficam ausentes do resultado (o cache já falhou seus
    dependentes incompletos). O ``ensure`` por lote recarrega e revalida só o
    necessário.
    """
    hashes: dict[int, str] = {}
    for realization_id in range(n_realizations):
        cache.ensure([realization_id])
        resident = cache.loaded.get(realization_id)
        if resident is not None:
            hashes[realization_id] = resident.common_hash
        cache.evict_except(())
    return hashes
