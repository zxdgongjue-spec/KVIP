#!/usr/bin/env bash
set -Eeuo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(git -C "$SCRIPT_DIR" rev-parse --show-toplevel)"
CXX="\${CXX:-g++}"
OUT="\${1:-/tmp/nextgen-prefetch-workspace-layout-test}"
INCLUDE="$ROOT/csrc/operators/lightning_indexer_with_fetch/include"
SOURCE="$ROOT/tests/operators/lifetch/experiments/nextgen_prefetch_workspace_layout_test.cpp"
BINARY="$OUT/nextgen_prefetch_workspace_layout_test"

test -f "$INCLUDE/nextgen_prefetch_abi.h"
test -f "$SOURCE"
test ! -e "$BINARY"

mkdir -p "$OUT"

"$CXX" -std=c++17 -O2 -Wall -Wextra -Werror \
    -I"$INCLUDE" \
    "$SOURCE" \
    -o "$BINARY"

"$BINARY" | tee "$OUT/test.stdout.log"

grep -Fx "NEXTGEN_PREFETCH_WORKSPACE_LAYOUT_PASS" "$OUT/test.stdout.log"

sha256sum \
    "$INCLUDE/nextgen_prefetch_abi.h" \
    "$SOURCE" \
    "$BINARY" \
    "$OUT/test.stdout.log" \
    > "$OUT/evidence-sha256.txt"

sha256sum -c "$OUT/evidence-sha256.txt"

echo "NEXTGEN_PREFETCH_WORKSPACE_LAYOUT_TEST_PASS"
