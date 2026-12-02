#!/usr/bin/env bash
set -euo pipefail
device=${1:-4}
out=${2:-/tmp/native-li-bs32}
repeats=${3:-5}
assets=$(cd -- "$(dirname -- "$0")" && pwd)
repo=$PWD
cann=${ASCEND_HOME_PATH:-/usr/local/Ascend/cann}
soc=${LIFETCH_SOC:-Ascend950PR_9599}
mkdir -p "$out"
out=$(cd "$out" && pwd)
upstream=${LIFETCH_OPS_TRANSFORMER:-$(dirname "$out")/ops-transformer-v9.2.0}
revision=dff221330eecd2132233b1e73ed1072cd8925140
if [[ ! -d "$upstream" ]]; then
    git -c http.version=HTTP/1.1 clone --filter=blob:none --sparse \
        --depth 1 --branch v9.2.0 https://gitcode.com/cann/ops-transformer.git "$upstream"
fi
actual_revision=$(git -C "$upstream" rev-parse HEAD)
if [[ "$actual_revision" != "$revision" ]]; then
    echo "Expected ops-transformer v9.2.0 ($revision), got $actual_revision in $upstream" >&2
    exit 1
fi
git -C "$upstream" diff --quiet HEAD || { echo "Source checkout has tracked changes: $upstream" >&2; exit 1; }
echo "Native LI source: $upstream at $actual_revision"
work=$out/source
mkdir -p "$work/fixture"
git -C "$upstream" -c http.version=HTTP/1.1 archive "$revision" \
    attention/quant_lightning_indexer/op_kernel attention/lightning_indexer/op_kernel \
    attention/lightning_indexer_v2/op_kernel | tar -xf - -C "$work"
cp "$assets"/{main.cpp,native_li_profile.cpp,CMakeLists.txt} "$work/"
native_arch=$work/attention/quant_lightning_indexer/op_kernel/arch35
python3 - "$native_arch/quant_lightning_indexer_kernel_arch35.h" "$native_arch/quant_lightning_indexer_service_vector_arch35.h" "$work/native_li_profile.cpp" <<'PY'
from pathlib import Path
import re
import sys
p, vector, wrapper = map(Path, sys.argv[1:])
s = p.read_text()
needle = '    __aicore__ inline void Process();'
kernel = re.search(r'\b(\w+)<QLIT>::ProcessBaseBlock\s*\(', s)
if not kernel or s.count(needle) != 1:
    raise SystemExit(f'Unsupported kernel declarations in {p}')
wrapper.write_text(wrapper.read_text()
    .replace('arch35/quant_lightning_indexer_kernel.h', f'arch35/{p.name}')
    .replace('QLIKernel::QuantLightningIndexerKernel<NativeType>', f'QLIKernel::{kernel[1]}<NativeType>'))
s = s.replace(needle, needle + '''
    GM_ADDR profileOutput = nullptr;
    uint64_t scoreBegin = 0;
''')
kernel_start = s.index('::ProcessBaseBlock(')
calls = re.search(
    r'(?m)^        vectorService\.ProcessVec1\((\w+)\);[^\n]*\n'
    r'        if \(\1\.isLastS2InnerLoop\) \{[^\n]*\n'
    r'            vectorService\.ProcessTopK\(\1\);[^\n]*\n        }',
    s[kernel_start:],
)
if not calls:
    raise SystemExit(f'Cannot locate score-to-TopK transition in {p}')
a, b = (kernel_start + offset for offset in calls.span())
s = s[:a] + '''        if (profileOutput && runInfo.isFirstS2InnerLoop) scoreBegin = GetSystemCycle();
        vectorService.ProcessVec1(runInfo);
        if (runInfo.isLastS2InnerLoop) {
            if (!profileOutput) {
                vectorService.ProcessTopK(runInfo);
            } else {
                const uint64_t enter = GetSystemCycle();
                uint64_t scoreReady = 0;
                vectorService.ProcessTopK(runInfo, &scoreReady);
                const uint64_t issued = GetSystemCycle();
                PipeBarrier<PIPE_ALL>();
                const uint64_t done = GetSystemCycle();
                GlobalTensor<uint64_t> output;
                output.SetGlobalBuffer(reinterpret_cast<__gm__ uint64_t *>(profileOutput));
                const uint32_t slot = GetBlockIdx() * 16;
                output.SetValue(slot, scoreBegin);
                output.SetValue(slot + 1, enter);
                output.SetValue(slot + 2, scoreReady);
                output.SetValue(slot + 3, issued);
                output.SetValue(slot + 4, done);
                DataCacheCleanAndInvalid<uint64_t, CacheLine::SINGLE_CACHE_LINE, DcciDst::CACHELINE_OUT>(output[slot]);
            }
        }'''.replace('runInfo', calls[1]) + s[b:]
p.write_text(s)
p = vector
s = p.read_text()
s = s.replace('void ProcessTopK(const QLICommon::RunInfo &info);',
              'void ProcessTopK(const QLICommon::RunInfo &info, uint64_t *profileReady = nullptr);')
signature = '::ProcessTopK(const QLICommon::RunInfo &info)'
if signature not in s:
    raise SystemExit(f'Unsupported ProcessTopK signature in {p}')
a = s.index(signature)
s = s[:a] + s[a:].replace('::ProcessTopK(const QLICommon::RunInfo &info)',
                           '::ProcessTopK(const QLICommon::RunInfo &info, uint64_t *profileReady)', 1)
a = s.index('    WaitFlag<HardEvent::MTE3_MTE2>(MTE3_MTE2_EVENT);', a)
b = s.index('\n', a)
s = s[:b] + '''
    if (profileReady) {
        PipeBarrier<PIPE_ALL>();
        *profileReady = GetSystemCycle();
    }''' + s[b:]
p.write_text(s)
PY
if [[ ! -s "$work/fixture/weights16.bin" ]]; then
    PYTHONPATH="$repo/tests/operators/lifetch/support:$repo/python${PYTHONPATH:+:$PYTHONPATH}" python3 - "$work/fixture" <<'PY'
from pathlib import Path
from workloads import prepare_compact_fixture
import sys
import numpy as np

root = Path(sys.argv[1])
prepare_compact_fixture(root, 131072, 16384, 5, 32, 43)
raw = root / 'arg2.bin'
if raw.stat().st_size == 4 * 32 * 2:
    (root / 'weights16.bin').write_bytes(raw.read_bytes())
else:
    a = np.fromfile(raw, dtype=np.uint32)
    assert a.size == 4 * 32
    (a >> 16).astype(np.uint16).tofile(root/'weights16.bin')
PY
fi
# Some CANN environment scripts reference unset variables.
set +u
source "$cann/set_env.sh"
set -u
if [[ ${LIFETCH_RUN_MODE:-npu} == sim ]]; then
    export LD_LIBRARY_PATH="$cann/aarch64-linux/simulator/dav_3510/lib:${LD_LIBRARY_PATH:-}"
fi
{ cmake -S "$work" -B "$out/build" -DCANN_ROOT="$cann" -DSOC_VERSION="$soc" -DRUN_MODE="${LIFETCH_RUN_MODE:-npu}"
  cmake --build "$out/build" -j2
} >"$out/build.log" 2>&1 || { tail -n 100 "$out/build.log" >&2; exit 1; }
cd "$out"
"$out/build/native_li_split" "$device" "$work/fixture" "$repeats" > "$out/measurements.csv"
python3 "$assets/report.py" "$out/measurements.csv"
echo "Raw records: $out/measurements.csv"
