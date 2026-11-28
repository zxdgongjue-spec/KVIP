#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Select the installed CANN setup used by both ACL probes and benchmark workers.
if [[ -n ${PEER_CANN_ENV:-} ]]; then
    candidates=("$PEER_CANN_ENV")
else
    candidates=(/usr/local/Ascend/ascend-toolkit/set_env.sh
                /usr/local/Ascend/cann-9.2.1/bin/setenv.bash /usr/local/Ascend/cann-9.2.1/set_env.sh
                /usr/local/Ascend/cann-9.2.0/set_env.sh /usr/local/Ascend/cann-9.2.0/bin/setenv.bash)
fi
for cann_env in "${candidates[@]}"; do
    [[ -r $cann_env ]] || continue
    export PEER_CANN_ENV="$cann_env"
    source "$cann_env"
    cann_root=$(dirname "$cann_env")
    if [[ $cann_root == */bin ]]; then cann_root=${cann_root%/bin}; fi
    if [[ -f $cann_root/include/acl/acl.h ]]; then
        export ASCEND_HOME_PATH="$cann_root" ASCEND_CANN_PACKAGE_PATH="$cann_root"
    fi
    break
done
[[ -n ${PEER_CANN_ENV:-} && -r $PEER_CANN_ENV ]] || {
    echo 'No readable CANN setup script. Set PEER_CANN_ENV to the installed 9.2 setup script.' >&2
    return 1
}
if [[ -r /usr/local/Ascend/nnal/atb/set_env.sh ]]; then source /usr/local/Ascend/nnal/atb/set_env.sh; fi
