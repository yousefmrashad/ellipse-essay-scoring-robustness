"""Deterministic proportional stratified sampling for pipeline scripts.

Shared by ``dspy_prompt.py`` (stratified by Overall human score) and
``prepare_heldout.py`` (stratified by prompt) so the sampling
semantics -- allocation, seeding, and reproducibility -- live in one
place. Scripts are run as ``python src/<script>.py`` and import this
module as a sibling, like the other ``src`` modules.
"""

import random
from collections.abc import Callable
from typing import Any, TypeVar

T = TypeVar("T")


def stratified_sample(
    rows: list[T],
    size: int,
    seed: int,
    stratum_of: Callable[[T], Any],
    order_of: Callable[[T], Any],
) -> list[T]:
    """Proportional subsample of ``rows`` by stratum.

    Allocation per stratum is proportional to its share of ``rows``
    (largest-remainder rounding). ``stratum_of(row)`` returns the
    stratum key (strata must be mutually comparable for sorting);
    ``order_of(row)`` returns the within-stratum ordering key, by
    which rows are sorted before the seeded shuffle. The sample
    therefore depends only on the row set, strata, size, and seed --
    not on input row order. Selected rows keep their input order.
    """
    if size < 0 or size > len(rows):
        raise ValueError(f"Cannot draw sample of size {size} from {len(rows)} rows.")
    if size == 0:
        return []
    groups = {}
    for index, row in enumerate(rows):
        groups.setdefault(stratum_of(row), []).append(index)
    quotas = {}
    remainders = []
    allocated = 0
    for stratum in sorted(groups):
        exact = size * len(groups[stratum]) / len(rows)
        base = int(exact)
        quotas[stratum] = base
        allocated += base
        remainders.append((exact - base, stratum))
    remainders.sort(key=lambda item: (-item[0], item[1]))
    for _, stratum in remainders[: size - allocated]:
        quotas[stratum] += 1
    rng = random.Random(seed)
    picked = set()
    for stratum in sorted(groups):
        members = sorted(groups[stratum], key=lambda index: order_of(rows[index]))
        rng.shuffle(members)
        picked.update(members[: quotas[stratum]])
    return [row for index, row in enumerate(rows) if index in picked]
