# SPDX-License-Identifier: Apache-2.0
"""Record the first private CQ and retain the early successful prefetch CQEs in the ordinary receipt."""
from pathlib import Path
import sys

from prepare_stages import replace


def install(op_kernel, source, build):
    worker = (op_kernel / "staged_fetch_worker.h").read_text()
    original = "        auto status=reinterpret_cast<__gm__ KvafBatchGetCoreStatus*>(args->core_status);"
    # The preceding device node always overwrites completed_batch_count for this call, including off=0.
    # The live cursor only advances for CQEs consumed by either this owner or that preceding node.
    worker = replace(worker, original, "")
    worker = replace(worker, "        uint64_t error=row->error;", original + """
        kvaf_device::CleanCacheLines(reinterpret_cast<__gm__ uint8_t*>(status), 64);
        kvaf_device::CleanCacheLines(reinterpret_cast<__gm__ uint8_t*>(row->epochCount), 4*sizeof(uint32_t));
        const uint64_t early = status->completed_batch_count;
        uint32_t posted = 0;
        for (uint32_t w=0; w<4; ++w) posted += row->epochCount[w] != 0;
        const bool validPrefix = early <= posted && posted - early == row->pending;
        uint64_t error=row->error;""")
    worker = replace(worker, "        row->error=uint32_t(error);", """
        if (validPrefix) completed += uint32_t(early);
        else if (!error) error = kvaf_device::kInvalidArgs;
        row->error=uint32_t(error);""")
    (build / "staged_fetch_worker.h").write_text(worker)

    progress = (source / "fine_progress.h").read_text()
    progress = replace(progress, "if (r->reserved[8]) {", "if (r->reserved[6]) {")
    progress = replace(progress, "    uint32_t refillMask{};", """
    uint64_t firstSeen[2]{};
    uint32_t refillMask{};""")
    progress = replace(progress, "        joint_tail::PollOne(s, port[i]);", """
        joint_tail::PollOne(s, port[i]);
        if (seen == 0 && s.success == 1) firstSeen[i] = GetSystemCycle();""")
    retire = "            joint_tail::Retire(r, a, ctx, saved[i], port[i]);"
    progress = replace(progress, retire, retire + """
            auto tick = reinterpret_cast<__gm__ uint64_t*>(r->reserved[6])
                      + (saved[i].row * 4 + saved[i].query) * 16;
            tick[0] = firstSeen[i];
            kvaf_device::CleanCacheLines(reinterpret_cast<__gm__ uint8_t*>(tick), sizeof(uint64_t));""")
    (build / "fine_progress.h").write_text(progress)


if __name__ == "__main__":
    install(*(Path(arg).resolve() for arg in sys.argv[1:]))
