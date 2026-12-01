#!/usr/bin/env bash
# Heavy gates of the DLR-grid equilibrium XCA (src/xca_dlr and its bridge
# src/xca_bridge.rs): the #[ignore] tests of the library that compare the
# highest expansion orders, the normalization schemes, the Bethe DMFT
# solutions (with and without hybridization compression) and the
# closed-form evaluator with TRIQS/xca (data/triqs_xca, see its README),
# and the gates of the Solver::Xca bridge (docs/XCA_DLR_INTEGRATION.md).
# They are too slow for the default `cargo test` suite and run in release
# mode. scripts/heavy_gates.sh registers integration test targets only;
# these library tests have their own script.
#
#   scripts/xca_dlr_heavy_gates.sh                  # foreground, cargo test
#   scripts/xca_dlr_heavy_gates.sh --frozen         # build once, run the test binary
#   scripts/xca_dlr_heavy_gates.sh --background     # detached --frozen run
#   scripts/xca_dlr_heavy_gates.sh --status         # run state + last 20 progress lines
#   scripts/xca_dlr_heavy_gates.sh --list           # gate list and ETAs
#   scripts/xca_dlr_heavy_gates.sh <filter>         # only gates whose name contains <filter>
#
# Gates (one thread, reference machine; the tests print every iteration):
#   - xca_dlr::evaluator::tests::highest_orders_match_the_bare_reference   (~10 min)
#   - xca_dlr::solver::tests::highest_orders_match_triqs_xca               (~20 min, includes the normalization schemes)
#   - xca_dlr::analytic::tests::*_matches_the_dl_evaluator*                 (~seconds each: orders 5 / 4 / 3 in closed form)
#   - xca_dlr::dmft::tests::dmft_matches_triqs_xca                         (~3 min)
#   - xca_dlr::dmft::tests::dmft_third_order_matches_triqs_xca             (~35 min)
#   - xca_dlr::dmft::tests::dmft_two_band_third_order_matches_triqs_xca    (~14 min)
#   - xca_dlr::dmft::tests::dmft_with_compression_matches_triqs_xca                  (~4 min)
#   - xca_dlr::dmft::tests::dmft_two_band_third_order_with_compression_matches_triqs_xca  (~7 h)
#   - xca_bridge::tests::solver_xca_two_band_matches_the_native_oca        (~4 min: the native OCA kernels on ntau = 128)
#   - xca_bridge::tests::solver_xca_reproduces_xca_dlr_on_the_eg_metal_bath_at_order_2  (~seconds)
#   - dmft::tests::native_dmft_matches_the_xca_dlr_driver                   (~1 s)
set -euo pipefail
self="$(cd "$(dirname "$0")" && pwd)/$(basename "$0")"
cd "$(dirname "$0")/.."

gates=(
    "xca_dlr::evaluator::tests::highest_orders_match_the_bare_reference|10 min"
    "xca_dlr::solver::tests::highest_orders_match_triqs_xca|20 min"
    "xca_dlr::analytic::tests::degenerate_fifth_order_matches_the_dl_evaluator|seconds"
    "xca_dlr::analytic::tests::dimer_fourth_order_matches_the_dl_evaluator_and_the_reference|seconds"
    "xca_dlr::analytic::tests::triangle_third_order_matches_the_dl_evaluator_and_the_reference|seconds"
    "xca_dlr::dmft::tests::dmft_matches_triqs_xca|3 min"
    "xca_dlr::dmft::tests::dmft_third_order_matches_triqs_xca|35 min"
    "xca_dlr::dmft::tests::dmft_two_band_third_order_matches_triqs_xca|14 min"
    "xca_dlr::dmft::tests::dmft_with_compression_matches_triqs_xca|4 min"
    "xca_dlr::dmft::tests::dmft_two_band_third_order_with_compression_matches_triqs_xca|7 h"
    "xca_bridge::tests::solver_xca_two_band_matches_the_native_oca|4 min"
    "xca_bridge::tests::solver_xca_reproduces_xca_dlr_on_the_eg_metal_bath_at_order_2|seconds"
    "dmft::tests::native_dmft_matches_the_xca_dlr_driver|1 s"
)

log_dir="target/xca_dlr_heavy_gates"
latest_log="$log_dir/latest.log"
latest_pid="$log_dir/latest.pid"

if [[ "${1:-}" == "--list" ]]; then
    for gate in "${gates[@]}"; do
        IFS='|' read -r test eta <<< "$gate"
        printf '%-70s ~%s\n' "$test" "$eta"
    done
    exit 0
fi

if [[ "${1:-}" == "--status" ]]; then
    if [[ -f "$latest_pid" ]]; then
        pid=$(cat "$latest_pid")
        if kill -0 "$pid" 2>/dev/null; then
            echo "xca_dlr heavy tier: running (pid $pid)"
        else
            echo "xca_dlr heavy tier: not running (last pid $pid)"
        fi
    else
        echo "xca_dlr heavy tier: no detached run recorded"
    fi
    if [[ -f "$latest_log" ]]; then
        echo "--- $latest_log (last 20 lines) ---"
        tail -n 20 "$latest_log"
    fi
    exit 0
fi

if [[ "${1:-}" == "--background" ]]; then
    shift
    filter="${1:-}"
    mkdir -p "$log_dir"
    args=("$self" --frozen)
    if [[ -n "$filter" ]]; then
        args+=("$filter")
    fi
    nohup setsid "${args[@]}" > "$latest_log" 2>&1 < /dev/null &
    echo $! > "$latest_pid"
    echo "xca_dlr heavy tier: started detached (pid $!)"
    echo "log: $latest_log"
    echo "watch: scripts/xca_dlr_heavy_gates.sh --status"
    exit 0
fi

mode="cargo"
if [[ "${1:-}" == "--frozen" ]]; then
    mode="frozen"
    shift
fi
filter="${1:-}"

if [[ "$mode" == "frozen" ]]; then
    echo "=== building the library test binary (release) started $(date -Is) ==="
    cargo test --release --no-run --lib
    # the newest library test executable (several hashes can accumulate in deps/)
    bin=$(ls -t target/release/deps/nqist-* | grep -v '\.d$' | head -1)
    echo "=== test binary: $bin ==="
fi

overall=$(date +%s)
trap 'echo "=== xca_dlr heavy tier FAILED at $(date -Is) ==="' ERR
for gate in "${gates[@]}"; do
    IFS='|' read -r test eta <<< "$gate"
    if [[ -n "$filter" && "$test" != *"$filter"* ]]; then
        continue
    fi
    echo "=== heavy gate: $test (expected ~$eta) started $(date -Is) ==="
    start=$(date +%s)
    if [[ "$mode" == "frozen" ]]; then
        "$bin" --ignored --exact "$test" --nocapture
    else
        cargo test --release --lib -- --ignored --exact "$test" --nocapture
    fi
    echo "=== $test passed in $(( $(date +%s) - start )) s ==="
done
echo "=== xca_dlr heavy tier finished in $(( $(date +%s) - overall )) s ==="
