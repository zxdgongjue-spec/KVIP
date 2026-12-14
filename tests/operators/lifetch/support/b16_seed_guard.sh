# SPDX-License-Identifier: Apache-2.0
# Called in the shell that spawned the local DDR peer, so wait can reap it.
b16_start_owned_peer() {
    local service=$1 port=$2 log=$3 arm=$4 attempt
    if [[ -n ${pid:-} ]]; then
        echo "Cannot start $arm peer while peer pid=$pid is still owned" >&2
        return 1
    fi
    local launch=("$service")
    if [[ ${mode:-} == --pipeline-ccu || ${mode:-} == --hybrid-ccu ]]; then
        # exec replaces only this child. Keep the owned PID and its cleanup
        # contract across both initial launches and driver retries.
        launch=("${py:-python3}" "${BASH_SOURCE[0]%/*}/b16_peer_affinity.py"
                "$arm" "${card:-}" "${B16_PEER_NUMA:-auto}" "$service")
    fi
    "${launch[@]}" --listen 127.0.0.1 --port "$port" --memory-page-mode thp >"$log" 2>&1 &
    pid=$!
    for ((attempt=0; attempt<100; attempt++)); do
        kill -0 "$pid" 2>/dev/null || break
        # The service prints this only after its own bind/listen succeeds.
        if grep -Fxq "[KVAF_CPU] LISTEN address=127.0.0.1 port=$port" "$log" 2>/dev/null; then
            if [[ ${mode:-} == --pipeline-ccu || ${mode:-} == --hybrid-ccu ]]; then
                grep -m1 '^PEER_AFFINITY ' "$log" || true
            fi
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
    local folder=$1 seconds=$2 status=0 worker_status=0
    shift 2
    local request="$folder/seed-request" ack="$folder/seed-ack"
    mkfifo "$request" "$ack" || return 1
    B16_OWNED_PEER_PID=${pid:-} RAGGED_SEED_GUARD_FD=4 B16_SEED_GUARD_WRITE_FD=3 "$@" 3>"$request" 4<"$ack" &
    b16_worker_pid=$!
    # Scope both pipe descriptors to the handshake. The caller may already
    # own fd 8 (the Post runner saves its terminal there for archive output).
    b16_seed_handshake "$seconds" "$request" "$ack" 7<"$request" 8>"$ack" || status=$?
    wait "$b16_worker_pid" || worker_status=$?
    b16_worker_pid=
    if ((status)); then return "$status"; fi
    return "$worker_status"
}

b16_seed_handshake() {
    local seconds=$1 message= read_status=0 status=0
    rm -f -- "$2" "$3"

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
    return "$status"
}

# HCCP maps different failure sites to the same public return code. Only
# report numeric TLV diagnostics from this worker, never entire process logs.
b16_ccu_driver_detail() {
    local log=$1 started=$2 worker file
    local root=${ASCEND_PROCESS_LOG_PATH:-${HOME:-}/ascend/log}
    [[ -f "$log" && -f "$started" ]] || return 0
    grep -q '^RuntimeError: RaTlvRequest(CCU_DISPATCH_CMD) failed:' "$log" || return 0
    worker=$(sed -nE 's/^\[ERROR\] .* \(PID:([0-9]+), Device:.*/\1/p' "$log" | tail -1)
    [[ $worker =~ ^[0-9]+$ ]] || return 0
    for file in "$root/debug/plog/plog-${worker}_"*.log; do
        [[ -f "$file" && ! -L "$file" && "$file" -nt "$started" ]] || continue
        grep -Eo '(ra_tlv_request failed,|hdc message process failed|RaTlvRequestGetTlvMsg failed|hdc_send_recv_pkt opcode\([0-9]+\) failed) ret\(-?[0-9]+\)[, ]+phy(_id|Id)\([0-9]+\)( sendType\([0-9]+\))?' "$file" |
            tail -4 | sed "s/^/CCU_DRIVER_DETAIL pid=$worker /" || true
    done
}

# Only a rolled-back, pre-READY CCU initialization can be tried again.
# The seed worker has exited. The caller still owns the final peer via pid.
b16_run_ccu_worker() {
    local folder=$1 seconds=$2 arm=$3 service=$4 port=$5 rc=0
    shift 5
    local log="$folder/$arm.log" peer_log="$folder/$arm.peer.log" saved="$folder/$arm.attempt1"
    b16_run_seed_worker "$folder" "$seconds" "$@" >"$log" 2>&1 || rc=$?
    [[ $rc == 1 && ${mode:-} =~ ^--(post|flow|scale|stream|stripe|bank|fast|official|pipeline|hybrid)-ccu$ && -n ${pid:-} &&
       ( $arm == historical-ccu || $arm == ccu || $arm == ccu-* ) &&
       ! -e "$folder/$arm.json" && ! -e "$saved.log" && ! -e "$saved.peer.log" ]] || return "$rc"
    # A traceback can include Python source such as "raise RuntimeError(...)".
    local errors='(ERROR|EXCEPTION|FAILED|FATAL|ABORTED)([^A-Z0-9=(]|$)|FAILED=[1-9]'
    awk -v errors="$errors" '
        /^\[KVAF_CCU\] INIT_ROLLBACK op=54 teardown=ok$/ { rollback++; next }
        /^RuntimeError: RaTlvRequest\(CCU_DISPATCH_CMD\) failed: op=54 die=[01] rc=128300 op_ret=0$/ { failure++; next }
        # torch_npu appends this generic footer to an uncaught Python exception.
        /^\[ERROR\] [-0-9:]+ \(PID:[0-9]+, Device:[0-9]+, RankID:-?[0-9]+\) ERR99999 UNKNOWN (applicaiton|application) exception$/ && failure { footer++; next }
        /(^|[[:space:]])(READY|RESULT|CAPTURE|GRAPH[^ ]*)([[:space:]]|$)/ { bad=1 }
        /^Traceback / { traces++ }
        /INIT_ROLLBACK|KeyboardInterrupt|SystemExit/ { bad=1 }
        toupper($0) ~ errors { bad=1 }
        END { exit !(failure == 1 && rollback == 1 && traces <= 1 && footer <= 1 && !bad) }
    ' "$log" || return "$rc"
    b16_finish_owned_peer "$arm" "$peer_log" || return "$rc"
    awk -v errors="$errors" 'toupper($0) ~ errors { exit 1 }' "$peer_log" || return "$rc"
    mv -- "$log" "$saved.log" && mv -- "$peer_log" "$saved.peer.log" || return "$rc"
    echo "CCU_INIT_RETRY arm=$arm op=54 rc=128300 attempt=2 backoff_s=2 LOG=$saved.log PEER_LOG=$saved.peer.log"
    grep -E '^\[KVAF_CCU\] (INIT_CKE|MISSION|INIT_ROLLBACK) ' "$saved.log" || true
    b16_ccu_driver_detail "$saved.log" "$folder/${mode#--}" || true
    sleep 2 || return "$rc"
    if ! b16_start_owned_peer "$service" "$port" "$peer_log" "$arm"; then
        echo "Peer restart failed for $arm LOG=$peer_log" >"$log"
        return "$rc"
    fi
    b16_run_seed_worker "$folder" "$seconds" "$@" >"$log" 2>&1
}
