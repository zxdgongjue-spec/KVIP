#!/usr/bin/env bash
# Print the include directory on stdout. Keep diagnostics on stderr.
set -euo pipefail
area=${1:?build cache directory}
sdk=${2:?KVAF checkout}
cann=${3:?CANN root}
deb=libboost1.74-dev_1.74.0+ds1-21_arm64.deb
tgz=boost_1_87_0.tar.gz
repo=${4:?KVIP checkout}
launcher=${5:?launcher commit}

usable() {
    [[ -n $1 && -r "$1/boost/property_tree/json_parser.hpp" ]] || return 1
    # A number of bundled Boost trees have only a subset of the headers.
    # Instantiate the same PropertyTree JSON interface used by hbm_read_route.cc.
    "${CXX:-c++}" -std=c++17 -I"$1" -x c++ -fsyntax-only - >/dev/null 2>&1 <<'CPP'
#include <sstream>
#include <boost/property_tree/json_parser.hpp>
void check(std::istringstream& input) {
    boost::property_tree::ptree tree;
    boost::property_tree::read_json(input, tree);
    (void)tree.get<unsigned>("id", 0);
}
CPP
}

cache="$area/pr55-host-headers"
mkdir -p "$cache"
exec 7>"$cache/prepare.lock"
flock 7
old=
if [[ -f $sdk/build-npu/CMakeCache.txt ]]; then
    old=$(sed -n 's/^KVAF_BOOST_INCLUDE_DIR:PATH=//p' "$sdk/build-npu/CMakeCache.txt")
fi
for dir in "${BOOST_INCLUDEDIR:-}" "${BOOST_ROOT:+$BOOST_ROOT/include}" "${BOOST_ROOT:-}" "$old" \
    /usr/include /usr/local/include "${CONDA_PREFIX:+$CONDA_PREFIX/include}" \
    "$cann/include" "$cann/aarch64-linux/include" "$cache/debian-1.74" "$cache/upstream-1.87" "$cache"/recovered.*/include; do
    if usable "$dir"; then
        echo "BOOST_READY include=$dir existing=1" >&2
        printf '%s\n' "$dir"
        exit 0
    fi
done

scratch=$(mktemp -d "$cache/acquire.XXXXXX")
trap 'rm -rf "$scratch"' EXIT
checksum() {
    if ! printf '%s  %s\n' "$1" "$2" | sha256sum --check --status; then
        echo "Boost archive checksum mismatch: $2" >&2
        return 1
    fi
}
extract_headers() {
    local file=$1 member=$2
    [[ $file == /* ]] || file="$PWD/$file"
    # GNU tar -J starts an external xz process, which minimal replay hosts lack.
    # CMake uses libarchive in-process. Some CMake distributions omit XZ support.
    if (cd "$scratch" && cmake -E tar xf "$file" -- "$member"); then
        return
    fi
    echo "Retrying Boost extraction with the replay Python standard library" >&2
    "${PYTHON:-python3}" -B - "$file" "$member" "$scratch" <<'PY'
import sys
import tarfile

source, subtree, destination = sys.argv[1:]
with tarfile.open(source, "r|*") as archive:
    members = (entry for entry in archive
               if entry.name == subtree or entry.name.startswith(subtree + "/"))
    archive.extractall(destination, members=members, filter="data")
PY
}
publish() {
    local include=$1 final=$2
    usable "$include" || { echo "Incomplete Boost headers: $include" >&2; return 1; }
    # Publish under the lock. Prior successful caches are reused above.
    if [[ -e $final ]]; then
        final=$(mktemp -d "$cache/recovered.XXXXXX")/include
    fi
    mv -- "$include" "$final" || return 1
    echo "BOOST_READY include=$final existing=0" >&2
    printf '%s\n' "$final"
}
# The checked-in blob is the unmodified Debian bookworm arm64 development
# package from deb.debian.org/debian/pool/main/b/boost1.74/ (copyright included).
# Use ar to read the data member. Only source headers are extracted.
archive=${PR55_BOOST_ARCHIVE:-}
if [[ -z $archive ]]; then
    name="tests/operators/lifetch/build_deps/$deb"
    archive="$scratch/$deb"
    git -C "$repo" cat-file blob "${launcher}:$name" > "$archive"
    echo "BOOST_SOURCE=git bytes=$(wc -c < "$archive")" >&2
fi
case "${archive##*/}" in
    "$deb")
        checksum eace6c077b48f97f66a47d07c31c3645d99ccd772a7ed857078faf6eb4d93bad "$archive"
        ar p "$archive" data.tar.xz > "$scratch/data.tar.xz"
        extract_headers "$scratch/data.tar.xz" ./usr/include/boost
        publish "$scratch/usr/include" "$cache/debian-1.74"
        ;;
    "$tgz")
        checksum f55c340aa49763b1925ccf02b2e83f35fdcf634c9d5164a2acb87540173c741d "$archive"
        extract_headers "$archive" boost_1_87_0/boost
        publish "$scratch/boost_1_87_0" "$cache/upstream-1.87"
        ;;
    *) echo "Unrecognized local Boost package: $archive" >&2; exit 1 ;;
esac
