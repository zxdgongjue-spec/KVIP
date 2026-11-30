#!/usr/bin/env bash
set -Eeuo pipefail
umask 077
ROOT=$(git -C "$(dirname "$0")" rev-parse --show-toplevel)
SRC="$ROOT/csrc/operators/lightning_indexer_with_fetch"
EXP="$ROOT/tests/operators/lifetch/experiments"
PROD="$SRC/op_host/nextgen"
CANN=/usr/local/Ascend/cann-9.2.1
SOC=Ascend950DT_9582
B1_CACHE=/tmp/kvip-nextgen-v4b1-finalizer-build/CMakeCache.txt
KVAF_INCLUDE=$(sed -n 's/^KVAF_INCLUDE:[^=]*=//p' "$B1_CACHE")
test -n "$KVAF_INCLUDE"
test -f "$KVAF_INCLUDE/kvaf_batch_get_device.h"
test -f "$CANN/set_env.sh"
test -z "$(git -C "$ROOT" status --porcelain)"
LEGACY=/tmp/nextgen-b3-3a-stack-controlled/legacy_o3.o
NORMAL=/tmp/nextgen-b3-3a-stack-controlled/prod_o3.o
printf '%s  %s\n' \
  1387feb5ebe74d8ba34a20dee69dd3f932869d5baa6f65801dbc4b6a278a315a "$LEGACY" \
  0ebfaece43de03211cb2e28c6fbe7922be91c6d1898862e0ad5a61d31dbb49cf "$NORMAL" \
  d02ffa6d8cbf68815ad741d26c52c2d8fb2c535903553310bd5e88f55eac6770 "$PROD/planner_core.hpp" \
  c2355597df0838afd495826aaa2ae66c21d6257ed75c6fdc2c09c0f07a25e0e2 "$PROD/mtp_planner.h" \
  3f8e508caacd2f47704cfaeee9f1438c31b81c9cfbf87fe530be7171fd171df1 "$PROD/mtp_planner.cpp" \
  | sha256sum --strict -c -
OUT=$(mktemp -d /tmp/nextgen-b3-bridge-build.XXXXXX)
echo "OUTPUT_DIR=$OUT"
exec > >(tee "$OUT/run.log") 2>&1
git -C "$ROOT" rev-parse HEAD
echo "KVAF_INCLUDE=$KVAF_INCLUDE"
export USER="$(id -un)"
set +u
source "$CANN/set_env.sh"
set -u
g++ --version | sed -n '1p'
args=(-DRUN_MODE=npu "-DSOC_VERSION=$SOC" "-DASCEND_CANN_PACKAGE_PATH=$CANN" "-DKVAF_INCLUDE=$KVAF_INCLUDE" -DCMAKE_EXPORT_COMPILE_COMMANDS=ON)
echo "===== CONFIGURE OFF/ON ====="
cmake -S "$SRC" -B "$OUT/off" "${args[@]}" -DKVIP_ENABLE_NEXTGEN_DYNAMIC=OFF
cmake -S "$SRC" -B "$OUT/on" "${args[@]}" -DKVIP_ENABLE_NEXTGEN_DYNAMIC=ON
cmake --build "$OUT/off" --target help > "$OUT/off-targets.txt"
if grep -Fq nextgen_host_planner "$OUT/off-targets.txt"; then
    echo "Unexpected planner target in OFF build" >&2
    exit 2
fi
echo "B3_DEFAULT_OFF_TARGET_ABSENT"
echo "===== BUILD ACTUAL HOST PIC OBJECT ====="
cmake --build "$OUT/on" --target nextgen_host_planner --parallel 2
PIC="$OUT/on/CMakeFiles/nextgen_host_planner.dir/op_host/nextgen/mtp_planner.cpp.o"
test -s "$PIC"
python3 - "$OUT/on/compile_commands.json" "$OUT/off/compile_commands.json" <<'CHECK'
import json, shlex, sys
from pathlib import Path
def entries(path):
    return [x for x in json.loads(Path(path).read_text()) if Path(x["file"]).name == "mtp_planner.cpp"]
on, off = entries(sys.argv[1]), entries(sys.argv[2])
assert len(on)==1 and not off, (on,off)
flags = on[0].get("arguments") or shlex.split(on[0]["command"])
for f in ("-O3","-fPIC","-ffp-contract=off","-std=c++17"):
    assert f in flags, (f,flags)
print("B3_PIC_COMPILE_FLAGS_PASS", " ".join(flags))
CHECK
echo "===== EXACT PARITY AND CPU TIMING: LEGACY / O3 / PIC ====="
objcopy --redefine-sym mtp_plan=legacy_mtp_plan "$LEGACY" "$OUT/legacy.o"
objcopy --redefine-sym mtp_plan=ni_mtp_plan "$PIC" "$OUT/pic.o"
# Same test fixture and exact parity assertions. Only the third label changes.
sed 's/"prod_noinline"/"prod_pic"/g' "$EXP/nextgen_v4_b3_three_way.cpp" > "$OUT/harness.cpp"
g++ -std=c++17 -O3 -Wall -Wextra -Werror -ffp-contract=off \
  -I"$PROD" "$OUT/harness.cpp" "$OUT/legacy.o" "$NORMAL" "$OUT/pic.o" -o "$OUT/compare"
"$OUT/compare" "$OUT/raw.tsv" | tee "$OUT/pic-compare.log"
test "$(grep -c '^CASE_PARITY_PASS ' "$OUT/pic-compare.log")" = 11
test "$(grep -c '^CASE_REJECT_PASS ' "$OUT/pic-compare.log")" = 3
test "$(grep -c '^CPU .* rep=0 ' "$OUT/pic-compare.log")" = 66
test "$(wc -l < "$OUT/raw.tsv")" = 198001
grep -Fxq B3_THREE_WAY_HARNESS_PASS "$OUT/pic-compare.log"
echo "B3_PIC_DESCRIPTOR_PARITY_PASS"
echo "===== LINK OPT-IN BRIDGE ====="
cmake --build "$OUT/on" --target v9_bridge --parallel 2
LIB="$OUT/on/libv9_bridge.so"
test -s "$LIB"
nm -D --defined-only "$LIB" > "$OUT/bridge-symbols.txt"
grep -E '[[:space:]]T[[:space:]]mtp_plan$' "$OUT/bridge-symbols.txt"
grep -E '[[:space:]]kvip_nextgen_finalize_and_resolve$' "$OUT/bridge-symbols.txt"
if grep -E '[[:space:]](mtp_all|mtp_bench)$' "$OUT/bridge-symbols.txt"; then
    echo "Diagnostic ABI leaked" >&2; exit 3
fi
test -z "$(git -C "$ROOT" status --porcelain)"
sha256sum "$PIC" "$LIB" "$OUT/compare" "$OUT/raw.tsv" "$OUT/pic-compare.log" \
 "$OUT/on/compile_commands.json" "$OUT/off/compile_commands.json" "$OUT/bridge-symbols.txt" \
 > "$OUT/evidence-sha256.txt"
echo "B3_HOST_PLANNER_BRIDGE_BUILD_PASS"
echo "OUTPUT_DIR=$OUT"
