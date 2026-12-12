# SPDX-License-Identifier: Apache-2.0
# Called in the shell that spawned the local DDR peer, so wait can reap it.
b16_stop_owned_peer() {
    if [[ -n ${pid:-} ]]; then
        kill "${1:--TERM}" "$pid" 2>/dev/null || true
        wait "$pid" 2>/dev/null || true
        pid=
    fi
}

b16_stop_children() {
    b16_stop_owned_peer
    if [[ -n ${b16_worker_pid:-} ]]; then
        kill -KILL "$b16_worker_pid" 2>/dev/null || true
        wait "$b16_worker_pid" 2>/dev/null || true
    fi
}

b16_run_seed_worker() {
    local folder=$1 seconds=$2 message= read_status=0 status=0
    shift 2
    local request="$folder/seed-request" ack="$folder/seed-ack"
    mkfifo "$request" "$ack" || return 1
    RAGGED_SEED_GUARD_FD=4 B16_SEED_GUARD_WRITE_FD=3 "$@" 3>"$request" 4<"$ack" &
    b16_worker_pid=$!
    exec 7<"$request" 8>"$ack"
    rm -f -- "$request" "$ack"

    # A successful worker closes its request pipe on exit. If the CPU pull
    # disposition is unknown, it requests a fence and stays alive for the ACK.
    if ((seconds)); then
        local started=$SECONDS
        IFS= read -r -n 1 -t "$seconds" message <&7 || read_status=$?
        # Bash 3 also uses status 1 for a timeout. EOF normally means the
        # worker has exited, while a stalled worker still owns its write end.
        if ((read_status == 1 && SECONDS - started >= seconds)) && kill -0 "$b16_worker_pid" 2>/dev/null; then
            read_status=142
        fi
    else
        IFS= read -r -n 1 message <&7 || read_status=$?
    fi
    if [[ $message == '!' ]]; then
        b16_stop_owned_peer -KILL
        printf 'K' >&8
        status=70
    elif (( read_status != 1 )); then
        # A timeout or protocol error can occur while the CPU is reading HBM.
        b16_stop_owned_peer -KILL
        kill -KILL "$b16_worker_pid" 2>/dev/null || true
        if (( read_status > 128 )); then status=124; else status=70; fi
    fi
    exec 7<&- 8>&-
    local worker_status=0
    wait "$b16_worker_pid" || worker_status=$?
    b16_worker_pid=
    if ((status)); then return "$status"; fi
    return "$worker_status"
}
