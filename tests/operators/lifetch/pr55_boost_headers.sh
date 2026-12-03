#!/usr/bin/env bash
# Print the include directory on stdout. Keep diagnostics on stderr.
set -euo pipefail
area=${1:?build cache directory}
sdk=${2:?KVAF checkout}
cann=${3:?CANN root}
deb=libboost1.74-dev_1.74.0+ds1-21_arm64.deb
tgz=boost_1_87_0.tar.gz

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
acquire() {
    local url=$1 archive=$2
    if [[ -n ${PR55_BOOST_ARCHIVE:-} ]]; then
        [[ -r $PR55_BOOST_ARCHIVE && ${PR55_BOOST_ARCHIVE##*/} == "$archive" ]] || return 1
        cp -- "$PR55_BOOST_ARCHIVE" "$scratch/$archive"
    else
        echo "BOOST_FETCH $url" >&2
        curl --fail --location --silent --show-error --connect-timeout 8 --max-time 120 \
            --output "$scratch/$archive" "$url"
    fi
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
# This Debian archive is just a compact carrier for the portable Boost headers.
# GNU ar and tar are sufficient on RPM-based servers; no package is installed.
if command -v ar >/dev/null; then
    for mirror in https://repo.huaweicloud.com/debian https://deb.debian.org/debian; do
        if acquire "$mirror/pool/main/b/boost1.74/$deb" "$deb" \
            && checksum eace6c077b48f97f66a47d07c31c3645d99ccd772a7ed857078faf6eb4d93bad "$scratch/$deb" \
            && ar p "$scratch/$deb" data.tar.xz | tar -xJf - -C "$scratch" ./usr/include/boost \
            && publish "$scratch/usr/include" "$cache/debian-1.74"; then exit 0; fi
    done
fi
for url in "https://gitcode.com/cann-src-third-party/boost/releases/download/v1.87.0/$tgz" \
    "https://archives.boost.io/release/1.87.0/source/$tgz"; do
    if acquire "$url" "$tgz" \
        && checksum f55c340aa49763b1925ccf02b2e83f35fdcf634c9d5164a2acb87540173c741d "$scratch/$tgz" \
        && tar -xzf "$scratch/$tgz" -C "$scratch" boost_1_87_0/boost \
        && publish "$scratch/boost_1_87_0" "$cache/upstream-1.87"; then exit 0; fi
done
echo "Boost.PropertyTree headers unavailable. Set BOOST_INCLUDEDIR to a complete local include directory or PR55_BOOST_ARCHIVE to $deb or $tgz." >&2
exit 1
