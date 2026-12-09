from pathlib import Path

import pytest

from experiments.configuration import (
    ScenarioIdentity,
    ScenarioWorkItem,
    build_configurations,
)
from experiments.scheduler import BoundedScenarioScheduler, ScenarioBatch


def _items(count: int = 9) -> tuple[ScenarioWorkItem, ...]:
    keys = build_configurations()
    return tuple(
        ScenarioWorkItem(
            identity=ScenarioIdentity(0, key.tag),
            key=key,
            output_path=Path("raw") / f"{key.tag}.npz",
            common_hash="common-hash",
        )
        for key in keys[:count]
    )


def test_scheduler_selects_canonical_order_and_partial_final_batch() -> None:
    items = _items()
    scheduler = BoundedScenarioScheduler(reversed(items), max_workers=3)

    first = scheduler.next_batch()
    assert isinstance(first, ScenarioBatch)
    assert [item.identity.configuration_tag for item in first] == [
        "none",
        "wealth_tau0.05",
        "wealth_tau0.1",
    ]
    assert scheduler.next_batch() is None

    scheduler.record_terminal(first.identities[1])
    second = scheduler.next_batch()
    assert second is not None
    assert [item.identity.configuration_tag for item in second] == ["wealth_tau0.2"]

    scheduler.record_terminal(first.identities[0])
    scheduler.record_terminal(first.identities[2])
    scheduler.record_terminal(second.identities[0])
    final = scheduler.next_batch()
    assert final is not None
    assert [item.identity.configuration_tag for item in final] == [
        "wealth_tau0.3",
        "transaction_tau0.05",
        "transaction_tau0.1",
    ]


def test_scheduler_max_workers_one_waits_for_terminal_state() -> None:
    scheduler = BoundedScenarioScheduler(_items(2), max_workers=1)

    first = scheduler.next_batch()
    assert first is not None
    assert len(first) == 1
    assert scheduler.next_batch() is None
    assert scheduler.in_flight_count == 1

    scheduler.record_terminal(first.identities[0])
    second = scheduler.next_batch()
    assert second is not None
    assert len(second) == 1
    assert scheduler.next_batch() is None


def test_scheduler_rejects_duplicate_identity_and_duplicate_terminal_release() -> None:
    items = _items(1)
    duplicate = items + items
    with pytest.raises(ValueError, match="duplicadas"):
        BoundedScenarioScheduler(duplicate)

    scheduler = BoundedScenarioScheduler(items)
    batch = scheduler.next_batch()
    assert batch is not None
    scheduler.record_terminal(batch.identities[0])
    with pytest.raises(ValueError, match="não está em flight"):
        scheduler.record_terminal(batch.identities[0])


def test_scheduler_orders_realizations_before_configurations_and_releases_slots() -> None:
    keys = build_configurations()
    items = tuple(
        ScenarioWorkItem(
            identity=ScenarioIdentity(realization_id, key.tag),
            key=key,
            output_path=Path("raw") / f"realization_{realization_id:03d}" / f"{key.tag}.npz",
            common_hash=f"common-{realization_id}",
        )
        for realization_id, key in (
            (1, keys[2]),
            (0, keys[8]),
            (1, keys[0]),
            (0, keys[0]),
        )
    )
    scheduler = BoundedScenarioScheduler(items, max_workers=2)

    first = scheduler.next_batch()
    assert first is not None
    assert first.identities == (
        ScenarioIdentity(0, "none"),
        ScenarioIdentity(0, "transaction_tau0.3"),
    )
    assert scheduler.in_flight_count == 2
    assert scheduler.next_batch() is None

    scheduler.record_terminal(first.items[0])
    assert scheduler.in_flight_count == 1
    second = scheduler.next_batch()
    assert second is not None
    assert second.identities == (ScenarioIdentity(1, "none"),)
    assert scheduler.in_flight_count == 2

    scheduler.record_terminal(first.items[1])
    scheduler.record_terminal(second.items[0])
    assert scheduler.idle
    assert scheduler.next_batch() is not None
