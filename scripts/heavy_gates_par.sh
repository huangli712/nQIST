#!/usr/bin/env bash
# Heavy NCA/OCA gates in parallel: the gate list of heavy_gates.sh
# (scripts/heavy_gates.list), built once, then run by a fixed number of
# workers. The machine (18 cores, 30 GB) fits at most 4 test processes
# at a time: 4 is the default, and the script refuses to run when other
# test processes would push the total above 4 (--allow-busy overrides).
# The gates are queued with the longest expected running time first.
#
#   scripts/heavy_gates_par.sh                    # build once, run the 20 gates with 4 workers
#   scripts/heavy_gates_par.sh --jobs 2 <filter>  # at most 2 workers; only the gates matching target::name
#                                                # (the filter is a comma-separated list of substrings)
#   scripts/heavy_gates_par.sh --no-build ...     # reuse the test binaries already built
#   scripts/heavy_gates_par.sh --dry-run ...      # print the queue and the binaries, run nothing (not the latest run)
#   scripts/heavy_gates_par.sh --background ...   # detached; prints the run directory
#   scripts/heavy_gates_par.sh --status [dir]     # results, running gates and queue of a run
#   scripts/heavy_gates_par.sh --list             # the gate list and ETAs (as heavy_gates.sh --list)
#
# Run directory <target dir>/heavy_gates_par/<time stamp>, where the
# target dir is CARGO_TARGET_DIR or `target`; the latest run is recorded
# in <target dir>/heavy_gates_par/latest:
#   queue.txt     the gates still to run, one "target|test|eta" per line, popped under a lock
#   logs/         the output of every gate, <target>__<test>.log
#   results.tsv   gate, exit code, seconds, end time
#   events.log    worker starts, gate starts and ends, the sha256 of every test binary
#   binaries.txt  target, path, sha256 of the test binaries (the code state of the run)
#   run.log       the output of a detached run
#
# The binaries are built and hashed before the first gate starts, so
# later source edits do not change a running run. Exit code: 0 when
# every selected gate passed, 1 otherwise, 2 for a usage error or a
# busy machine.
set -euo pipefail
self="$(cd "$(dirname "$0")" && pwd)/$(basename "$0")"
cd "$(dirname "$0")/.."
export NQIST_PROGRESS=1
source "$(dirname "$self")/heavy_gates.list"

usage() {
    sed -n '2,/^set -euo pipefail/p' "$self" | sed '$d' | sed 's/^# \{0,1\}//'
}

# "20 min" -> 20, "603 s (twin)" -> 11, "30-60 min" -> 60 (the upper end of a range)
eta_minutes() {
    local eta=$1
    if [[ $eta =~ ^([0-9]+)(-([0-9]+))?\ (min|s) ]]; then
        local n=${BASH_REMATCH[3]:-${BASH_REMATCH[1]}}
        if [[ ${BASH_REMATCH[4]} == s ]]; then n=$(( (n + 59) / 60 )); fi
        printf '%s' "$n"
    else
        printf '0'
    fi
}

# The number of test binaries (an executable under .../deps/) that run an
# ignored gate right now, whoever started them.
busy_count() {
    local pid n=0
    for pid in $(pgrep -f -- '--ignored --exact' 2>/dev/null || true); do
        if [[ "$(readlink "/proc/$pid/exe" 2>/dev/null || true)" == */deps/* ]]; then
            n=$((n + 1))
        fi
    done
    printf '%s' "$n"
}

check_busy() {
    local busy
    busy=$(busy_count)
    if [[ $((busy + jobs)) -gt 4 && $allow_busy -eq 0 ]]; then
        echo "$busy test process(es) are already running; with --jobs $jobs that is more than the 4 that fit." >&2
        echo "Wait for them, lower --jobs, or pass --allow-busy." >&2
        exit 2
    fi
}

jobs=4 build=1 dry_run=0 background=0 allow_busy=0 list_mode=0 status_mode=0
filter="" run_dir="" status_dir=""
args=("$@")
while [[ $# -gt 0 ]]; do
    case "$1" in
        --jobs) [[ $# -ge 2 ]] || { echo "--jobs needs a number" >&2; exit 2; }
            jobs=$2; shift 2 ;;
        --run-dir) [[ $# -ge 2 ]] || { echo "--run-dir needs a directory" >&2; exit 2; }
            run_dir=$2; shift 2 ;;
        --no-build) build=0; shift ;;
        --dry-run) dry_run=1; shift ;;
        --background) background=1; shift ;;
        --allow-busy) allow_busy=1; shift ;;
        --list) list_mode=1; shift ;;
        --status) status_mode=1; shift
            if [[ $# -gt 0 && "$1" != --* ]]; then status_dir=$1; shift; fi ;;
        -h|--help) usage; exit 0 ;;
        -*) echo "unknown option: $1" >&2; usage >&2; exit 2 ;;
        *) if [[ -n "$filter" ]]; then echo "one filter only" >&2; exit 2; fi
            filter=$1; shift ;;
    esac
done
if ! [[ "$jobs" =~ ^[1-9][0-9]*$ ]]; then
    echo "--jobs needs a positive integer, got '$jobs'" >&2
    exit 2
fi
target_dir="${CARGO_TARGET_DIR:-target}"
root_dir="$target_dir/heavy_gates_par"

if [[ "$list_mode" -eq 1 ]]; then
    for gate in "${gates[@]}"; do
        IFS='|' read -r target test eta <<< "$gate"
        printf '%-22s %-46s ~%s\n' "$target" "$test" "$eta"
    done
    exit 0
fi

if [[ "$status_mode" -eq 1 ]]; then
    dir=$status_dir
    if [[ -z "$dir" ]]; then dir=$(cat "$root_dir/latest" 2>/dev/null || true); fi
    if [[ -z "$dir" || ! -d "$dir" ]]; then
        echo "no run directory: pass one, or run the tier first" >&2
        exit 2
    fi
    echo "run: $dir"
    if [[ -f "$dir/run.pid" ]] && kill -0 "$(cat "$dir/run.pid")" 2>/dev/null; then
        echo "state: running (pid $(cat "$dir/run.pid"))"
    else
        echo "state: not running"
    fi
    echo "--- finished (gate, exit code, seconds, end) ---"
    if [[ -f "$dir/results.tsv" ]]; then
        awk -F'\t' '{printf "%-58s exit=%-3s %6s s  %s\n", $1, $2, $3, $4}' "$dir/results.tsv"
    fi
    echo "--- running ---"
    if [[ -f "$dir/events.log" ]]; then
        awk '/^START /{k=$3; s[k]=$0} /^END /{k=$3; delete s[k]} END{for (k in s) print s[k]}' "$dir/events.log"
    fi
    echo "--- queued ---"
    if [[ -f "$dir/queue.txt" ]]; then
        awk -F'|' '{print "  " $1 "::" $2}' "$dir/queue.txt"
    fi
    echo "--- summary ---"
    if [[ -f "$dir/summary.txt" ]]; then cat "$dir/summary.txt"; else echo "(not finished)"; fi
    exit 0
fi

overall=$(date +%s)

# Detached run: the parent fixes the run directory and starts the child
# with the same arguments; the child does everything from here on.
if [[ "$background" -eq 1 ]]; then
    check_busy
    mkdir -p "$root_dir"
    if [[ -z "$run_dir" ]]; then run_dir="$(cd "$root_dir" && pwd)/$(date +%Y%m%d_%H%M%S)"; fi
    mkdir -p "$run_dir"
    child=()
    i=0
    while [[ $i -lt ${#args[@]} ]]; do
        case "${args[$i]}" in
            --background) i=$((i + 1)) ;;
            --run-dir) i=$((i + 2)) ;;
            *) child+=("${args[$i]}"); i=$((i + 1)) ;;
        esac
    done
    nohup setsid "$self" "${child[@]}" --run-dir "$run_dir" > "$run_dir/run.log" 2>&1 < /dev/null &
    echo $! > "$run_dir/run.pid"
    echo "$run_dir" > "$root_dir/latest"
    echo "heavy tier (parallel): started detached (pid $!)"
    echo "run directory: $run_dir"
    echo "watch: scripts/heavy_gates_par.sh --status $run_dir"
    exit 0
fi

mkdir -p "$root_dir"
if [[ -z "$run_dir" ]]; then run_dir="$(cd "$root_dir" && pwd)/$(date +%Y%m%d_%H%M%S)"; fi
mkdir -p "$run_dir/logs"
if [[ "$dry_run" -eq 0 ]]; then
    echo "$run_dir" > "$root_dir/latest"
    echo $$ > "$run_dir/run.pid"
fi

# the filter is a comma-separated list of substrings of "target::test" (empty: every gate)
IFS=',' read -r -a filters <<< "$filter"
selected=()
for gate in "${gates[@]}"; do
    IFS='|' read -r target test eta <<< "$gate"
    if [[ -z "$filter" ]]; then
        selected+=("$(eta_minutes "$eta")|$gate")
        continue
    fi
    for f in "${filters[@]}"; do
        if [[ "$target::$test" == *"$f"* ]]; then
            selected+=("$(eta_minutes "$eta")|$gate")
            break
        fi
    done
done
if [[ ${#selected[@]} -eq 0 ]]; then
    echo "no gate matches the filter '$filter'" >&2
    exit 2
fi

echo "RUN_START $(date -Is) pid $$ jobs $jobs filter '${filter}'" >> "$run_dir/events.log"
if [[ "$build" -eq 1 && "$dry_run" -eq 0 ]]; then
    echo "=== building test binaries (release) started $(date -Is) ===" | tee -a "$run_dir/events.log"
    if ! cargo test --release --no-run --tests > "$run_dir/build.log" 2>&1; then
        tail -n 20 "$run_dir/build.log" >&2
        echo "build failed, see $run_dir/build.log" | tee "$run_dir/summary.txt"
        exit 1
    fi
fi

# The test binaries are fixed here: one per target, the newest in the
# target directory, with their hashes as the code state of the run.
declare -A bins
for entry in "${selected[@]}"; do
    target=${entry#*|}; target=${target%%|*}
    if [[ -z "${bins[$target]:-}" ]]; then
        bin=$(ls -t "$target_dir/release/deps/$target"-* 2>/dev/null | grep -v '\.d$' | head -1 || true)
        if [[ -z "$bin" ]]; then
            echo "no test binary of $target in $target_dir/release/deps (build first, or set CARGO_TARGET_DIR)" >&2
            exit 2
        fi
        bins[$target]=$bin
    fi
done
: > "$run_dir/binaries.txt"
for target in "${!bins[@]}"; do
    printf '%s\t%s\t%s\n' "$target" "${bins[$target]}" "$(sha256sum "${bins[$target]}" | cut -d' ' -f1)" >> "$run_dir/binaries.txt"
done
sort -o "$run_dir/binaries.txt" "$run_dir/binaries.txt"
echo "BINARIES $(date -Is) $(tr '\t' ' ' < "$run_dir/binaries.txt" | tr '\n' ';')" >> "$run_dir/events.log"

printf '%s\n' "${selected[@]}" | sort -t'|' -k1,1nr -s | cut -d'|' -f2- > "$run_dir/queue.txt"

if [[ "$dry_run" -eq 1 ]]; then
    echo "dry run: ${#selected[@]} gate(s), $jobs worker(s); run directory $run_dir"
    echo "--- binaries (target, path, sha256) ---"
    awk -F'\t' '{printf "%-22s %s\n%-22s sha256 %s\n", $1, $2, "", $3}' "$run_dir/binaries.txt"
    echo "--- queue (longest expected first) ---"
    awk -F'|' '{printf "%3d. %-22s %-46s ~%s\n", NR, $1, $2, $3}' "$run_dir/queue.txt"
    exit 0
fi

check_busy

pop() {
    # The first gate of the queue, removed from it under the lock; empty when done.
    local line
    exec 9>"$run_dir/lock"
    flock 9
    line=$(head -n 1 "$run_dir/queue.txt" 2>/dev/null || true)
    if [[ -n "$line" ]]; then sed -i '1d' "$run_dir/queue.txt"; fi
    flock -u 9
    exec 9>&-
    printf '%s\n' "$line"
}

worker() {
    local gate target test eta bin log t0 rc
    set +e
    echo "WORKER_START $(date -Is) pid $$" >> "$run_dir/events.log"
    while :; do
        gate=$(pop)
        [[ -z "$gate" ]] && break
        IFS='|' read -r target test eta <<< "$gate"
        bin=${bins[$target]}
        log="$run_dir/logs/${target}__${test}.log"
        echo "START $(date -Is) $target::$test (expected ~$eta) pid $$" >> "$run_dir/events.log"
        t0=$(date +%s)
        "$bin" --ignored --exact "$test" --nocapture > "$log" 2>&1
        rc=$?
        printf '%s\t%s\t%s\t%s\n' "$target::$test" "$rc" "$(( $(date +%s) - t0 ))" "$(date -Is)" >> "$run_dir/results.tsv"
        echo "END $(date -Is) $target::$test rc=$rc $(( $(date +%s) - t0 )) s" >> "$run_dir/events.log"
    done
    echo "WORKER_EXIT $(date -Is) pid $$" >> "$run_dir/events.log"
}

echo "=== heavy tier (parallel): ${#selected[@]} gate(s), $jobs worker(s); run directory $run_dir ==="
pids=()
for (( i = 0; i < jobs && i < ${#selected[@]}; i++ )); do
    worker &
    pids+=($!)
done
for pid in "${pids[@]}"; do wait "$pid"; done

passed=$(awk -F'\t' '$2 == 0' "$run_dir/results.tsv" | wc -l)
failed=$(awk -F'\t' '$2 != 0' "$run_dir/results.tsv" | wc -l)
{
    echo "selected ${#selected[@]} gate(s); passed $passed; failed $failed; workers $jobs; wall $(( $(date +%s) - overall )) s"
    if [[ "$failed" -gt 0 ]]; then
        echo "failed gate(s):"
        awk -F'\t' '$2 != 0 {print "  " $1 " (exit " $2 ")"}' "$run_dir/results.tsv"
    fi
} | tee "$run_dir/summary.txt"
echo "RUN_END $(date -Is) passed $passed failed $failed" >> "$run_dir/events.log"
[[ "$passed" -eq ${#selected[@]} ]]
