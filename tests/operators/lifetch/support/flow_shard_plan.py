# SPDX-License-Identifier: Apache-2.0
"""Each physical server owns different rules. Only the unmodified control is shared."""
from cq_credit_arms import credit_arms

GROUPS = (7, 2, 10, 4, 17)
BATCHES = (32, 28, 24, 20)

# Start with a joint treatment, then isolate the two factors on the same device.
SHARDS = {
    "small3": ("both12288", "final", "pre12288", "both14336", "both10240", "both16384", "both8192"),
    "small2": ("two14336", "two", "pre14336", "two12288", "two16384", "two10240", "two8192"),
    "quarter3": ("quarter10240", "quarter", "pre10240", "quarter12288", "quarter14336", "quarter8192", "quarter16384"),
    "single": ("one8192", "one", "pre8192", "one10240", "one12288", "one14336", "pre16384", "one16384"),
}


def verify_partition():
    names = [arm for batch in SHARDS.values() for arm in batch]
    available = set(credit_arms(full=True, expanded=True)) - {"off"}
    if len(names) != len(set(names)) or set(names) != available:
        raise ValueError("Every experimental rule must belong to exactly one shard")
