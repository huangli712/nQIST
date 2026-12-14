#!/usr/bin/env bash
# Heavy gates of the XCA solver family (src/xca): the #[ignore] tests of the library that compare the
# highest expansion orders, the normalization schemes, the Bethe DMFT
# solutions (with and without hybridization compression) and the
# closed-form evaluator with TRIQS/xca (data/triqs_xca, see its README),
# and the gates of the Solver::Xca bridge (docs/XCA_DLR_INTEGRATION.md).
# They are too slow for the default `cargo test` suite and run in release
# mode. scripts/heavy_gates.sh registers integration test targets only;
# these library tests have their own script.
# The heavy gates of the real-time chain evaluator of the skeleton
# expansion are library tests too and are registered here as well.
# as well.
#
#   scripts/xca_heavy_gates.sh                  # foreground, cargo test
#   scripts/xca_heavy_gates.sh --frozen         # build once, run the test binary
#   scripts/xca_heavy_gates.sh --background     # detached --frozen run
#   scripts/xca_heavy_gates.sh --status         # run state + last 20 progress lines
#   scripts/xca_heavy_gates.sh --list           # gate list and ETAs
#   scripts/xca_heavy_gates.sh <filter>         # only gates whose name contains <filter>
#
# Gates (one thread, reference machine; the tests print every iteration):
#   - xca::evaluator::tests::highest_orders_match_the_bare_reference   (~10 min)
#   - xca::solver::tests::highest_orders_match_triqs_xca               (~20 min, includes the normalization schemes)
#   - xca::analytic::tests::*_matches_the_dl_evaluator*                 (~seconds each: orders 5 / 4 / 3 in closed form)
#   - xca::dmft::tests::dmft_matches_triqs_xca                         (~3 min)
#   - xca::dmft::tests::dmft_third_order_matches_triqs_xca             (~35 min)
#   - xca::dmft::tests::dmft_two_band_third_order_matches_triqs_xca    (~14 min)
#   - xca::dmft::tests::dmft_with_compression_matches_triqs_xca                  (~4 min)
#   - xca::dmft::tests::dmft_two_band_third_order_with_compression_matches_triqs_xca  (~7 h)
#   - xca::bridge::tests::solver_xca_two_band_matches_the_native_oca        (~4 min: the native OCA kernels on ntau = 128)
#   - xca::bridge::tests::solver_xca_reproduces_xca_dlr_on_the_eg_metal_bath_at_order_2  (~seconds)
#   - dmft::tests::native_dmft_matches_the_xca_dlr_driver                   (~1 s)
#   Real-time chain evaluator (the reference recursion is the slow part):
#   - xca::tests::chain_m2_reproduces_the_reference_all_skeletons       (~4 s: the ten order-2 families)
#   - xca::tests::chain_matches_a_midpoint_rule                          (~20 s: an independent quadrature rule on sub-grids)
#   - xca::tests::recursion_matches_xca_dlr_at_order_4                   (~1 min: the reference recursion against TRIQS/xca on the Matsubara axis)
#   - xca::tests::chain_sigma3_matches_the_reference                      (~5 min: all 32 order-3 skeletons, two grids)
#   - xca::tests::chain_sigma4_matches_the_reference                      (~6 min: the 27 order-4 topologies, two of them on a finer imaginary grid)
#   - xca::tests::green_loop_matches_xca_dlr_at_order_4                (~15 s: the Green's function loop of the reference recursion against TRIQS/xca at order 4)
#   - xca::tests::chain_loops_converge_to_the_reference                (~45 s: the chain evaluator of the Green's function loops against the reference recursion at order 3, two grids)
#   - xca::tests::chain_sigma_order3_keeps_a_stationary_state           (~20 s: the chain evaluator of the self-energy at order 3 on a stationary state, the two-time kernels and the native OCA kernel as controls)
#   - xca::tests::chain_sigma_order2_matches_the_kernels_at_every_step_fine_grid   (~5 s: the chain evaluator of the self-energy at order 2 against the two-time kernels on every entry of every step of a stationary state, the start steps included)
#   - xca::tests::chain_green_order2_matches_the_kernels_at_every_step_fine_grid   (~16 s: the chain evaluator of the Green's function loops of the orders 1 and 2 against the kernels on every entry of every step of a stationary state, the start steps included)
#   - xca::tests::chain_twoband_sigma_order2_matches_the_kernels_at_every_step  (~8 min: the matrix chain evaluator of the self-energy at order 2 against the two-time kernels on every entry of every step, nine matrix sectors)
#   - xca::tests::chain_twoband_green_order2_matches_the_kernels_at_every_step  (~6 min: the matrix chain evaluator of the Green's function loops of the orders 1 and 2 against the kernels on every entry of every step, nine matrix sectors)
#   - xca::tests::chain_twoband_matches_xca_dlr_on_the_matsubara_axis (~30 s: the matrix chain evaluator at the orders 1..3 against TRIQS/xca on the Matsubara axis, nine matrix sectors)
#   - xca::tests::chain_twoband_matches_xca_dlr_on_the_matsubara_axis_at_later_steps  (~4 min: the matrix chain evaluator at the orders 1..3 against TRIQS/xca on the Matsubara axis on the later time steps, the start steps and the half grid step)
#   - xca::tests::twoband_realtime_sigma_order3_is_the_chain_evaluator  (~1 min: the order-3 self-energy through the solver against the chain evaluator alone on the two-band model, the 4224 skeletons)
#   - xca::tests::twoband_realtime_green_order3_is_the_chain_evaluator  (~45 s: the order-3 Green's function loops through the solver against the chain evaluator alone on the two-band model, the 1056 loops)
#   - xca::tests::columns_of_entries_are_the_entries_all_skeletons    (~20 s: the columns of the lesser and the left-mixing entries of the chain evaluator against the entries one by one, bitwise)
#   - xca::tests::rt_bethe_quench_u35_twotime_vs_native                   (~8 min: the full data/ppsc/quench_u35 case through both routes)
#   - solver::tests::realtime_gf_closure_of_order3_is_built_on_order2 (~35 to 70 s: the Green's functions of the orders 1, 2 and 3 at a real-time step, 128 imaginary-time points)
#   - xca::tests::chain_loops_with_phonons_converge_to_the_reference (~45 s: the reference recursion of the order 3 with the phonon on the density, two grids)
#   - xca::tests::even_pair_loops_with_phonons_converge_to_the_reference (~14 s: the reference recursion of the even pairs of the order 3 with phonons, two grids)
#   - xca::tests::chain_correlator_loops_with_phonons_converge_to_the_reference (~3 min: the reference recursion of the correlator loops of the order 3 with phonons, two grids)
set -euo pipefail
self="$(cd "$(dirname "$0")" && pwd)/$(basename "$0")"
cd "$(dirname "$0")/.."

gates=(
    "xca::evaluator::tests::highest_orders_match_the_bare_reference|10 min"
    "xca::solver::tests::highest_orders_match_triqs_xca|20 min"
    "xca::analytic::tests::degenerate_fifth_order_matches_the_dl_evaluator|seconds"
    "xca::analytic::tests::dimer_fourth_order_matches_the_dl_evaluator_and_the_reference|seconds"
    "xca::analytic::tests::triangle_third_order_matches_the_dl_evaluator_and_the_reference|seconds"
    "xca::dmft::tests::dmft_matches_triqs_xca|3 min"
    "xca::dmft::tests::dmft_third_order_matches_triqs_xca|35 min"
    "xca::dmft::tests::dmft_two_band_third_order_matches_triqs_xca|14 min"
    "xca::dmft::tests::dmft_with_compression_matches_triqs_xca|4 min"
    "xca::dmft::tests::dmft_two_band_third_order_with_compression_matches_triqs_xca|7 h"
    "xca::bridge::tests::solver_xca_two_band_matches_the_native_oca|4 min"
    "xca::bridge::tests::solver_xca_reproduces_xca_dlr_on_the_eg_metal_bath_at_order_2|seconds"
    "dmft::tests::native_dmft_matches_the_xca_dlr_driver|1 s"
    "xca::tests::chain_m2_reproduces_the_reference_all_skeletons|4 s"
    "xca::tests::chain_matches_a_midpoint_rule|20 s"
    "xca::tests::recursion_matches_xca_dlr_at_order_4|1 min"
    "xca::tests::chain_sigma3_matches_the_reference|5 min"
    "xca::tests::chain_sigma4_matches_the_reference|6 min"
    "xca::tests::green_loop_matches_xca_dlr_at_order_4|15 s"
    "xca::tests::chain_loops_converge_to_the_reference|45 s"
    "xca::tests::chain_sigma_order3_keeps_a_stationary_state|20 s"
    "xca::tests::chain_sigma_order2_matches_the_kernels_at_every_step_fine_grid|5 s"
    "xca::tests::chain_green_order2_matches_the_kernels_at_every_step_fine_grid|16 s"
    "xca::tests::chain_twoband_sigma_order2_matches_the_kernels_at_every_step|8 min"
    "xca::tests::chain_twoband_green_order2_matches_the_kernels_at_every_step|6 min"
    "xca::tests::chain_twoband_matches_xca_dlr_on_the_matsubara_axis|30 s"
    "xca::tests::chain_twoband_matches_xca_dlr_on_the_matsubara_axis_at_later_steps|4 min"
    "xca::tests::twoband_realtime_sigma_order3_is_the_chain_evaluator|1 min"
    "xca::tests::twoband_realtime_green_order3_is_the_chain_evaluator|45 s"
    "xca::tests::columns_of_entries_are_the_entries_all_skeletons|20 s"
    "xca::tests::rt_bethe_quench_u35_twotime_vs_native|8 min"
    "solver::tests::realtime_gf_closure_of_order3_is_built_on_order2|35 to 70 s"
    "xca::tests::chain_loops_with_phonons_converge_to_the_reference|45 s"
    "xca::tests::even_pair_loops_with_phonons_converge_to_the_reference|14 s"
    "xca::tests::chain_correlator_loops_with_phonons_converge_to_the_reference|3 min"
)

log_dir="target/xca_heavy_gates"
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
            echo "xca heavy tier: running (pid $pid)"
        else
            echo "xca heavy tier: not running (last pid $pid)"
        fi
    else
        echo "xca heavy tier: no detached run recorded"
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
    echo "xca heavy tier: started detached (pid $!)"
    echo "log: $latest_log"
    echo "watch: scripts/xca_heavy_gates.sh --status"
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
    bin=$(ls -t "${CARGO_TARGET_DIR:-target}"/release/deps/nqist-* | grep -v '\.d$' | head -1)
    echo "=== test binary: $bin ==="
fi

overall=$(date +%s)
trap 'echo "=== xca heavy tier FAILED at $(date -Is) ==="' ERR
for gate in "${gates[@]}"; do
    IFS='|' read -r test eta <<< "$gate"
    if [[ -n "$filter" && "$test" != *"$filter"* ]]; then
        continue
    fi
    echo "=== heavy gate: $test (expected ~$eta) started $(date -Is) ==="
    start=$(date +%s)
    out=$(mktemp)
    if [[ "$mode" == "frozen" ]]; then
        "$bin" --ignored --exact "$test" --nocapture 2>&1 | tee "$out"
    else
        cargo test --release --lib -- --ignored --exact "$test" --nocapture 2>&1 | tee "$out"
    fi
    # the gate must run its test: a name that matches nothing passes vacuously
    if ! grep -q "test result: ok. 1 passed" "$out"; then
        rm -f "$out"
        echo "=== $test FAILED: the gate did not run and pass its test ==="
        false
    fi
    rm -f "$out"
    echo "=== $test passed in $(( $(date +%s) - start )) s ==="
done
echo "=== xca heavy tier finished in $(( $(date +%s) - overall )) s ==="
