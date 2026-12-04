# SPDX-License-Identifier: Apache-2.0
"""Generate pinned W8 controls for independent CQ, reordering and WQE caps."""

import json
from pathlib import Path


def manifest():
    config = json.loads(Path(__file__).with_name("post_group_ab_plans.json").read_text())
    widths, owners = (config["g7_w8"][key] for key in ("score_aics", "post_owners"))
    identity = list(range(32))
    # Keep the same canonical fixture. Move the four late heavy requests to
    # W4, where all four Post groups can process them while subsequent Score runs.
    heavy_first = identity[:12] + identity[28:] + identity[12:28]
    heterogeneous = [5] * 28 + [85] * 4

    def arm(mode, order=identity, misses=None):
        return dict(score_aics=widths, post_owners=owners, row_order=order,
                    fixture_miss_percent=15 if misses is not None else 10,
                    row_misses=misses, terminal_mode=mode)

    return dict(
        arms=dict(
            global_posted=arm(0),
            independent_cq=arm(1),
            late_heavy=arm(1, misses=heterogeneous),
            heavy_first=arm(1, heavy_first, heterogeneous),
            packet_1024=arm(1 | (1024 << 16), misses=heterogeneous),
            packet_2048=arm(1 | (2048 << 16), misses=heterogeneous),
        ),
        comparisons=[
            ["global_posted", "independent_cq"],
            ["late_heavy", "heavy_first"],
            ["late_heavy", "packet_1024"],
            ["late_heavy", "packet_2048"],
            ["packet_1024", "packet_2048"],
        ],
    )


if __name__ == "__main__":
    print(json.dumps(manifest(), indent=2))
