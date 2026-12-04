# SPDX-License-Identifier: Apache-2.0
"""Pin the documented BS32 LIFetchV2 smoke and its scheduler comparisons."""

import json
from pathlib import Path


def manifest():
    config = json.loads(Path(__file__).with_name("post_group_ab_plans.json").read_text())
    fixture = dict(row_order=list(range(32)), row_misses=None, fixture_miss_percent=5, terminal_mode=0)

    def stock(batch_per_round):
        return dict(fixture, batch_per_round=batch_per_round, post_aivs=16, post_owners=None,
                    score_aics=[32] + [24] * (32 // batch_per_round - 1))

    return dict(
        arms=dict(
            main=stock(8),
            standard_p4=stock(4),
            standard_w8=dict(fixture, **config["g7_w8"], batch_per_round=4, post_aivs=28),
        ),
        comparisons=[["main", "standard_p4"], ["standard_p4", "standard_w8"], ["main", "standard_w8"]],
    )


if __name__ == "__main__":
    print(json.dumps(manifest(), indent=2))
