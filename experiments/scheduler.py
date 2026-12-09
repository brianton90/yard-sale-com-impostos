"""Canonical, bounded scheduling of independent experiment scenarios.

The scheduler is deliberately independent of simulation execution.  It only
selects already-classified executable work items and tracks which identities
occupy logical execution slots.  The coordinator calls :meth:`record_terminal`
after a scenario reaches either ``completed`` or ``failed``.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from typing import overload

from experiments.configuration import (
    ExecutionConfig,
    ScenarioIdentity,
    ScenarioWorkItem,
    build_configurations,
)


_CANONICAL_CONFIGURATION_ORDER = {
    key.tag: index for index, key in enumerate(build_configurations())
}


@dataclass(frozen=True)
class ScenarioBatch:
    """A bounded, canonical batch of work items.

    ``ScenarioBatch`` keeps the Python identity metadata together while
    remaining tuple-like for callers that only need to iterate over work
    items.  Numerical input packing is intentionally left to the randomization
    layer, so this object does not copy or mutate simulation arrays.
    """

    items: tuple[ScenarioWorkItem, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.items, tuple):
            object.__setattr__(self, "items", tuple(self.items))
        if not all(isinstance(item, ScenarioWorkItem) for item in self.items):
            raise TypeError("o batch deve conter somente ScenarioWorkItem")
        identities = tuple(item.identity for item in self.items)
        if len(set(identities)) != len(identities):
            raise ValueError("o batch não pode conter identidades duplicadas")

    @property
    def identities(self) -> tuple[ScenarioIdentity, ...]:
        """Return the stable identities in dispatch order."""
        return tuple(item.identity for item in self.items)

    @property
    def batch_size(self) -> int:
        """Return the number of scenarios in the batch."""
        return len(self.items)

    @property
    def work_items(self) -> tuple[ScenarioWorkItem, ...]:
        """Alias useful to coordinators that name the payload explicitly."""
        return self.items

    def __iter__(self) -> Iterator[ScenarioWorkItem]:
        return iter(self.items)

    def __len__(self) -> int:
        return len(self.items)

    @overload
    def __getitem__(self, index: int) -> ScenarioWorkItem:
        ...

    @overload
    def __getitem__(self, index: slice) -> tuple[ScenarioWorkItem, ...]:
        ...

    def __getitem__(
        self, index: int | slice
    ) -> ScenarioWorkItem | tuple[ScenarioWorkItem, ...]:
        return self.items[index]


class BoundedScenarioScheduler:
    """Select canonical executable scenarios within a worker-slot bound.

    The input is a collection of executable items in any order.  It is
    normalized once to the canonical order: increasing ``realization_id`` and
    then the canonical configuration order ``none``, wealth taxes, and
    transaction taxes.  A call to :meth:`next_batch` reserves slots by moving
    identities into ``in_flight``.  Those slots remain occupied until the
    coordinator calls :meth:`record_terminal` for each identity.
    """

    def __init__(
        self,
        items: Iterable[ScenarioWorkItem],
        max_workers: int | ExecutionConfig = 1,
        *,
        execution: ExecutionConfig | None = None,
        max_unique_realizations: int | None = None,
    ) -> None:
        if max_unique_realizations is not None and (
            isinstance(max_unique_realizations, bool)
            or not isinstance(max_unique_realizations, int)
            or max_unique_realizations < 1
        ):
            raise ValueError(
                "max_unique_realizations deve ser um inteiro >= 1 ou None"
            )
        if execution is not None:
            if max_workers != 1:
                raise ValueError("informe max_workers ou execution, não ambos")
            configured = execution
        elif isinstance(max_workers, ExecutionConfig):
            configured = max_workers
        else:
            configured = ExecutionConfig(max_workers=max_workers)
        if not isinstance(configured, ExecutionConfig):
            raise TypeError("execution deve ser uma ExecutionConfig")

        normalized = tuple(items)
        if not all(isinstance(item, ScenarioWorkItem) for item in normalized):
            raise TypeError("o scheduler deve receber ScenarioWorkItem")

        identities = tuple(item.identity for item in normalized)
        duplicates = _duplicates(identities)
        if duplicates:
            duplicate_text = ", ".join(
                f"({item.realization_id}, {item.configuration_tag!r})"
                for item in duplicates
            )
            raise ValueError(f"identidades de cenário duplicadas: {duplicate_text}")

        try:
            canonical_items = tuple(sorted(normalized, key=_canonical_item_key))
        except KeyError as error:
            raise ValueError(
                f"configuration_tag não pertence à grade canônica: {error.args[0]!r}"
            ) from error

        self._items = canonical_items
        self._max_workers = configured.max_workers
        self._max_unique_realizations = max_unique_realizations
        self._next_index = 0
        self._in_flight: set[ScenarioIdentity] = set()

    @property
    def max_workers(self) -> int:
        """Maximum number of simultaneously dispatched scenarios."""
        return self._max_workers

    @property
    def max_unique_realizations(self) -> int | None:
        """Maximum distinct realizations per batch (including in flight)."""
        return self._max_unique_realizations

    @property
    def in_flight(self) -> frozenset[ScenarioIdentity]:
        """Return a read-only snapshot of identities occupying slots."""
        return frozenset(self._in_flight)

    @property
    def in_flight_count(self) -> int:
        """Return the number of currently reserved slots."""
        return len(self._in_flight)

    @property
    def pending_count(self) -> int:
        """Return the number of not-yet-dispatched scenarios."""
        return len(self._items) - self._next_index

    @property
    def exhausted(self) -> bool:
        """Whether every item has been dispatched at least once."""
        return self._next_index == len(self._items)

    @property
    def idle(self) -> bool:
        """Whether no scenario is currently in flight."""
        return not self._in_flight

    def next_batch(self) -> ScenarioBatch | None:
        """Reserve and return the next canonical batch, if a slot is free.

        For ``max_workers=1`` this returns at most one item and returns
        ``None`` while that item is still running.  For larger limits it fills
        every currently free slot without waiting for other in-flight items.
        A final batch may therefore contain fewer than ``max_workers`` items.
        """
        available_slots = self._max_workers - len(self._in_flight)
        if available_slots <= 0 or self._next_index >= len(self._items):
            return None

        end = min(self._next_index + available_slots, len(self._items))
        if self._max_unique_realizations is not None:
            end = self._limit_by_unique_realizations(end)
            if end == self._next_index:
                return None
        selected = self._items[self._next_index:end]
        self._next_index = end
        identities = tuple(item.identity for item in selected)
        if self._in_flight.intersection(identities):
            # This is defensive because input uniqueness and the cursor make
            # the condition unreachable; keep it explicit if state changes in
            # a future scheduler extension.
            raise RuntimeError("uma identidade foi despachada simultaneamente")
        self._in_flight.update(identities)
        return ScenarioBatch(selected)

    def _limit_by_unique_realizations(self, end: int) -> int:
        """Return the exclusive end index honoring the distinct-realization cap.

        Realizations of identities already in flight count toward the cap.
        Items of an already counted realization are always admitted, and the
        canonical order is never skipped: selection stops at the first item
        that would exceed the cap.
        """
        limit = self._max_unique_realizations
        assert limit is not None
        realizations = {identity.realization_id for identity in self._in_flight}
        index = self._next_index
        while index < end:
            realization_id = self._items[index].identity.realization_id
            if realization_id not in realizations:
                if len(realizations) >= limit:
                    break
                realizations.add(realization_id)
            index += 1
        return index

    def record_terminal(self, identity: ScenarioIdentity | ScenarioWorkItem) -> None:
        """Release the slot for a scenario that reached a terminal state.

        ``completed`` and ``failed`` intentionally share this operation.  A
        second call, or a call for an item that was never dispatched, is
        rejected so that slot accounting cannot silently drift.
        """
        if isinstance(identity, ScenarioWorkItem):
            scenario_identity = identity.identity
        elif isinstance(identity, ScenarioIdentity):
            scenario_identity = identity
        else:
            raise TypeError("identity deve ser uma ScenarioIdentity")
        if scenario_identity not in self._in_flight:
            raise ValueError(
                "cenário não está em flight ou já teve o estado terminal registrado: "
                f"({scenario_identity.realization_id}, "
                f"{scenario_identity.configuration_tag!r})"
            )
        self._in_flight.remove(scenario_identity)


def _canonical_item_key(item: ScenarioWorkItem) -> tuple[int, int]:
    return (
        item.identity.realization_id,
        _CANONICAL_CONFIGURATION_ORDER[item.identity.configuration_tag],
    )


def _duplicates(
    identities: tuple[ScenarioIdentity, ...],
) -> tuple[ScenarioIdentity, ...]:
    seen: set[ScenarioIdentity] = set()
    duplicates: list[ScenarioIdentity] = []
    for identity in identities:
        if identity in seen:
            duplicates.append(identity)
        else:
            seen.add(identity)
    return tuple(duplicates)


__all__ = ["BoundedScenarioScheduler", "ScenarioBatch"]
