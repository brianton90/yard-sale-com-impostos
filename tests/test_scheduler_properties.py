from pathlib import Path

import numpy as np
import pytest

from experiments.configuration import (
    ConfigurationKey,
    ScenarioIdentity,
    ScenarioWorkItem,
    build_configurations,
)
from experiments.scheduler import BoundedScenarioScheduler


def _work_items(
    realization_count: int,
    selected_indices: np.ndarray,
    keys: tuple[ConfigurationKey, ...],
) -> tuple[ScenarioWorkItem, ...]:
    items: list[ScenarioWorkItem] = []
    for flat_index in selected_indices.tolist():
        realization_id, configuration_index = divmod(flat_index, len(keys))
        key = keys[configuration_index]
        identity = ScenarioIdentity(realization_id, key.tag)
        items.append(
            ScenarioWorkItem(
                identity=identity,
                key=key,
                output_path=(
                    Path("raw")
                    / f"realization_{realization_id:03d}"
                    / f"{key.tag}.npz"
                ),
                common_hash=f"common-{realization_id}",
            )
        )
    assert all(item.identity.realization_id < realization_count for item in items)
    return tuple(items)


@pytest.mark.parametrize("seed", range(100))
def test_scheduler_property_is_bounded_canonical_and_terminal(seed: int) -> None:
    # Feature: parallel-scenario-execution, Property 2: Escalonamento canônico, limitado e work-conserving
    rng = np.random.default_rng(seed)
    keys = build_configurations()
    realization_count = int(rng.integers(1, 5))
    total_items = realization_count * len(keys)
    item_count = int(rng.integers(2, total_items + 1))
    selected_indices = rng.choice(total_items, size=item_count, replace=False)
    items = _work_items(realization_count, selected_indices, keys)

    # Exercise both the strict serial path and partial final batches.
    if seed % 4 == 0:
        max_workers = 1
    else:
        non_divisors = [
            workers
            for workers in range(2, item_count)
            if item_count % workers != 0
        ]
        max_workers = int(rng.choice(non_divisors)) if non_divisors else 1

    shuffled_items = tuple(items[index] for index in rng.permutation(len(items)))
    scheduler = BoundedScenarioScheduler(shuffled_items, max_workers=max_workers)
    canonical_items = tuple(
        sorted(
            items,
            key=lambda item: (
                item.identity.realization_id,
                next(key_index for key_index, key in enumerate(keys) if key.tag == item.key.tag),
            ),
        )
    )
    expected_identities = tuple(item.identity for item in canonical_items)

    # Duplicate identities are rejected before any dispatch can reserve a slot.
    duplicate_source = shuffled_items[0]
    duplicate_item = ScenarioWorkItem(
        identity=duplicate_source.identity,
        key=duplicate_source.key,
        output_path=duplicate_source.output_path.with_name("duplicate.npz"),
        common_hash="different-common-hash",
    )
    with pytest.raises(ValueError, match="duplicadas"):
        BoundedScenarioScheduler(
            shuffled_items + (duplicate_item,), max_workers=max_workers
        )

    dispatched: list[ScenarioIdentity] = []
    terminal: set[ScenarioIdentity] = set()
    observed_batch_sizes: list[int] = []

    while not scheduler.exhausted:
        if scheduler.in_flight_count == max_workers:
            assert scheduler.next_batch() is None

        batch = scheduler.next_batch()
        assert batch is not None
        observed_batch_sizes.append(len(batch))
        assert 1 <= len(batch) <= max_workers
        assert len(batch) <= scheduler.in_flight_count
        assert len(set(batch.identities)) == len(batch.identities)
        assert not set(batch.identities).intersection(dispatched)
        assert batch.identities == expected_identities[
            len(dispatched) : len(dispatched) + len(batch)
        ]
        dispatched.extend(batch.identities)
        if scheduler.in_flight_count == max_workers and scheduler.pending_count > 0:
            assert scheduler.next_batch() is None

        # Release a random non-empty subset.  WorkItem represents completed and
        # ScenarioIdentity represents failed; both terminal states free a slot.
        release_count = int(rng.integers(1, len(batch) + 1))
        release_indices = rng.choice(len(batch), size=release_count, replace=False)
        for release_position in release_indices.tolist():
            released_item = batch.items[release_position]
            if (seed + release_position) % 2 == 0:
                scheduler.record_terminal(released_item)
            else:
                scheduler.record_terminal(released_item.identity)
            terminal.add(released_item.identity)

        assert scheduler.in_flight_count <= max_workers
        assert scheduler.in_flight.isdisjoint(terminal)
        # At least one terminal release leaves a slot available whenever work
        # remains, so the next loop must dispatch immediately without waiting.
        if scheduler.pending_count > 0:
            assert scheduler.in_flight_count < max_workers

    assert tuple(dispatched) == expected_identities
    assert len(dispatched) == len(set(dispatched)) == len(expected_identities)

    # No pending work remains, so only terminal releases can drain in-flight slots.
    assert scheduler.next_batch() is None
    for identity in tuple(scheduler.in_flight):
        scheduler.record_terminal(identity)
    assert scheduler.idle
    assert scheduler.in_flight_count == 0

    if max_workers > 1:
        assert any(batch_size < max_workers for batch_size in observed_batch_sizes)


@pytest.mark.parametrize("seed", range(100))
def test_scheduler_property_rejects_duplicate_identity_before_dispatch(seed: int) -> None:
    # Feature: parallel-scenario-execution, Property 2: Escalonamento canônico, limitado e work-conserving
    rng = np.random.default_rng(seed)
    key = build_configurations()[int(rng.integers(0, len(build_configurations())))]
    item = ScenarioWorkItem(
        identity=ScenarioIdentity(int(rng.integers(0, 4)), key.tag),
        key=key,
        output_path=Path("raw") / f"{key.tag}.npz",
        common_hash=f"common-{seed}",
    )

    duplicate_item = ScenarioWorkItem(
        identity=item.identity,
        key=item.key,
        output_path=item.output_path.with_name("duplicate.npz"),
        common_hash=f"different-common-{seed}",
    )
    with pytest.raises(ValueError, match="duplicadas"):
        BoundedScenarioScheduler((item, duplicate_item), max_workers=1)
