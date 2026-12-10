#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Compare serial LI/LIDU/Get + SFA and LIFetchV2 + SFA on the same input."""
import sys

from test_lifetch import main


if __name__ == "__main__":
    raise SystemExit(main(["bench", "--operator", "lifetchv2", "--transport", "urma",
                           "--with-sfa", *sys.argv[1:]]))
