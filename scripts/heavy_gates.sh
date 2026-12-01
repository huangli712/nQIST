#!/usr/bin/env bash
# Heavy NCA/OCA gates: the OCA tier that is too slow for the default
# `cargo test` suite. Run it as a separate CI job, or detached so it
# does not block the session.
#
# The three native `*_realtime_oca_vs_ed` gates (two-band, three-band
# density, three-band full Kanamori) include the V/2
# hybridization-scaling leg of the OCA quench error (OCA ~ V^4), which
# is why they cost about twice the full-hybridization run alone.
#
#   scripts/heavy_gates.sh                  # foreground, cargo test
#   scripts/heavy_gates.sh --frozen         # build once, run the test binaries
#   scripts/heavy_gates.sh --background     # detached --frozen run
#   scripts/heavy_gates.sh --status         # run state + last 20 progress lines
#   scripts/heavy_gates.sh --list           # gate list and ETAs
#   scripts/heavy_gates.sh <filter>         # only gates matching target::name
#
# Gates (one thread, reference machine): every heavy OCA gate is
# followed by its XCA(2) twin (solver selection `Solver::Xca`, order 2;
# the twin ETAs are estimates until the first full tier run):
#   - xca_twoband_dimer::kanamori_dimer_realtime_oca_vs_ed        (~20 min)
#   - xca_twoband_dimer::kanamori_dimer_realtime_bz_quench_oca_vs_ed (~7 min)
#   - xca_twoband_dimer::kanamori_dimer_realtime_delta_quench_oca_vs_ed (~7 min)
#   - xca_twoband_dimer::kanamori_dimer_realtime_xca_oca_vs_ed    (~603 s)
#   - threeband_dimer::threeband_dimer_realtime_oca_vs_ed         (~90 min)
#   - threeband_dimer::threeband_kanamori_realtime_bz_quench_oca_vs_ed (~35 min)
#   - threeband_dimer::threeband_kanamori_realtime_delta_quench_oca_vs_ed (~35 min)
#   - threeband_dimer::threeband_dimer_realtime_xca_oca_vs_ed     (~56 min)
#   - threeband_dimer::threeband_dimer_oca_hybridization_scaling  (~8 min)
#   - threeband_dimer::threeband_kanamori_realtime_oca_vs_ed      (~160 min)
#   - threeband_dimer::threeband_kanamori_realtime_xca_oca_vs_ed  (~80 min)
#   - ppsc_ref::oca_realtime_matches_reference                    (~30-60 min)
#   - ppsc_ref::xca_oca_realtime_matches_reference                (~30-60 min)
#   - ppsc_ref::two_band_oca_matches_reference                    (~13 min)
#   - ppsc_ref::three_band_oca_matches_reference                  (~85 min)
#   - ppsc_ref::two_band_bz_delta_oca_matches_reference           (~13 min)
#   - ppsc_ref::two_band_hop_quench_oca_matches_reference         (~13 min)
#   - ppsc_ref::three_band_bz_delta_oca_matches_reference         (~85 min)
#   - ppsc_ref::three_band_hop_quench_oca_matches_reference       (~85 min)
#   - ppsc_ref::three_band_xca_refined_grid_matches_native       (~1 min)
#
# The six *_oca_matches_reference gates compare the native multi-band OCA
# solver with the C++ PPSC programs built with the statistics-sign patch
# (data/ppsc/ppsc_oca_gf_statistics_sign.patch) at the native
# tolerances. Their XCA twins stay out of the tier until XCA parity
# is settled. ppsc_ref::three_band_xca_refined_grid_matches_native is
# the XCA(1) parity gate on a Matsubara grid that resolves the case
# (Solver::Xca against the native kernel, both at ntau 256; the
# reference grid ntau 64 carries a grid error of 3.5e-5 in the double
# occupancies). The four *_bz_delta_oca / *_hop_quench_oca gates cover
# the parameter points outside the symmetric base cases: static
# Bz = 0.3 and delta = 0.5 (spin and orbital degeneracies lifted) and
# a hopping quench t 1.0 -> 0.8 (time-dependent Bethe Weiss field).
#
# Progress: the script exports NQIST_PROGRESS=1 and passes --nocapture;
# the DMFT drivers print `[dmft eq|start|rt] i/N (pct%) ... elapsed/eta`
# and the solver prints per-solve timings `[solver] pp_step(...) done in`.
set -euo pipefail
self="$(cd "$(dirname "$0")" && pwd)/$(basename "$0")"
cd "$(dirname "$0")/.."
export NQIST_PROGRESS=1

gates=(
    "xca_twoband_dimer|kanamori_dimer_realtime_oca_vs_ed|20 min"
    "xca_twoband_dimer|kanamori_dimer_realtime_bz_quench_oca_vs_ed|7 min"
    "xca_twoband_dimer|kanamori_dimer_realtime_delta_quench_oca_vs_ed|7 min"
    "xca_twoband_dimer|kanamori_dimer_realtime_xca_oca_vs_ed|603 s (twin)"
    "threeband_dimer|threeband_dimer_realtime_oca_vs_ed|90 min"
    "threeband_dimer|threeband_kanamori_realtime_bz_quench_oca_vs_ed|35 min"
    "threeband_dimer|threeband_kanamori_realtime_delta_quench_oca_vs_ed|35 min"
    "threeband_dimer|threeband_dimer_realtime_xca_oca_vs_ed|56 min (twin)"
    "threeband_dimer|threeband_dimer_oca_hybridization_scaling|8 min"
    "threeband_dimer|threeband_kanamori_realtime_oca_vs_ed|160 min"
    "threeband_dimer|threeband_kanamori_realtime_xca_oca_vs_ed|80 min (twin)"
    "ppsc_ref|oca_realtime_matches_reference|30-60 min"
    "ppsc_ref|xca_oca_realtime_matches_reference|30-60 min (twin)"
    "ppsc_ref|two_band_oca_matches_reference|13 min"
    "ppsc_ref|three_band_oca_matches_reference|85 min"
    "ppsc_ref|two_band_bz_delta_oca_matches_reference|13 min"
    "ppsc_ref|two_band_hop_quench_oca_matches_reference|13 min"
    "ppsc_ref|three_band_bz_delta_oca_matches_reference|85 min"
    "ppsc_ref|three_band_hop_quench_oca_matches_reference|85 min"
    "ppsc_ref|three_band_xca_refined_grid_matches_native|1 min (Xca(1) vs native)"
)

log_dir="target/heavy_gates"
latest_log="$log_dir/latest.log"
latest_pid="$log_dir/latest.pid"

if [[ "${1:-}" == "--list" ]]; then
    for gate in "${gates[@]}"; do
        IFS='|' read -r target test eta <<< "$gate"
        printf '%-22s %-46s ~%s\n' "$target" "$test" "$eta"
    done
    exit 0
fi

if [[ "${1:-}" == "--status" ]]; then
    if [[ -f "$latest_pid" ]]; then
        pid=$(cat "$latest_pid")
        if kill -0 "$pid" 2>/dev/null; then
            echo "heavy tier: running (pid $pid)"
        else
            echo "heavy tier: not running (last pid $pid)"
        fi
    else
        echo "heavy tier: no detached run recorded"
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
    echo "heavy tier: started detached (pid $!)"
    echo "log: $latest_log"
    echo "watch: scripts/heavy_gates.sh --status"
    exit 0
fi

mode="cargo"
if [[ "${1:-}" == "--frozen" ]]; then
    mode="frozen"
    shift
fi
filter="${1:-}"

if [[ "$mode" == "frozen" ]]; then
    echo "=== building test binaries (release) started $(date -Is) ==="
    cargo test --release --no-run --tests
    declare -A bins
    for gate in "${gates[@]}"; do
        IFS='|' read -r target _ _ <<< "$gate"
        if [[ -z "${bins[$target]:-}" ]]; then
            bins[$target]=$(ls -t target/release/deps/"$target"-* | grep -v '\.d$' | head -1)
        fi
    done
fi

overall=$(date +%s)
for gate in "${gates[@]}"; do
    IFS='|' read -r target test eta <<< "$gate"
    if [[ -n "$filter" && "$target::$test" != *"$filter"* ]]; then
        continue
    fi
    echo "=== heavy gate: $target::$test (expected ~$eta) started $(date -Is) ==="
    start=$(date +%s)
    if [[ "$mode" == "frozen" ]]; then
        "${bins[$target]}" --ignored --exact "$test" --nocapture
    else
        cargo test --release --test "$target" -- --ignored --exact "$test" --nocapture
    fi
    echo "=== $test passed in $(( $(date +%s) - start )) s ==="
done
echo "=== heavy tier finished in $(( $(date +%s) - overall )) s ==="
