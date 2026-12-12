# SPDX-License-Identifier: Apache-2.0
# Called in the shell that spawned the local DDR peer, so wait can reap it.
b16_start_owned_peer() {
    local service=$1 port=$2 log=$3 arm=$4 attempt
    if [[ -n ${pid:-} ]]; then
        echo "Cannot start $arm peer while peer pid=$pid is still owned" >&2
        return 1
    fi
    "$service" --listen 127.0.0.1 --port "$port" --memory-page-mode thp >"$log" 2>&1 &
    pid=$!
    for ((attempt=0; attempt<100; attempt++)); do
        kill -0 "$pid" 2>/dev/null || break
        # The service prints this only after its own bind/listen succeeds.
        if grep -Fxq "[KVAF_CPU] LISTEN address=127.0.0.1 port=$port" "$log" 2>/dev/null; then
            echo "PEER_READY arm=$arm pid=$pid address=127.0.0.1:$port LOG=$log"
            return 0
        fi
        sleep .1
    done
    echo "Local peer failed to listen for arm=$arm pid=$pid LOG=$log" >&2
    tail -40 "$log" >&2
    b16_stop_owned_peer
    return 1
}

b16_finish_owned_peer() {
    local arm=$1 log=$2 stopped_pid=$pid status=0
    if ! kill -TERM "$pid" 2>/dev/null; then
        echo "Local peer exited before arm=$arm finished, pid=$pid LOG=$log" >&2
        b16_stop_owned_peer
        return 1
    fi
    wait "$pid" || status=$?
    pid=
    if ((status != 0 && status != 143)); then
        echo "Local peer exit status=$status after arm=$arm pid=$stopped_pid LOG=$log" >&2
        return 1
    fi
    echo "PEER_REAPED arm=$arm pid=$stopped_pid LOG=$log"
}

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
