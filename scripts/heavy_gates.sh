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
#   scripts/heavy_gates_par.sh              # the same gates with 4 parallel workers (~4 h instead of ~15 h)
#
# Gates (one thread, reference machine): every heavy OCA gate is
# followed by its XCA(2) twin (solver selection `Solver::Xca`, order 2;
# the twin ETAs are estimates until the first full tier run):
#   - xca_twoband_dimer::kanamori_dimer_realtime_oca_vs_ed        (~20 min)
#   - xca_twoband_dimer::kanamori_dimer_realtime_bz_quench_oca_vs_ed (~7 min)
#   - xca_twoband_dimer::kanamori_dimer_realtime_delta_quench_oca_vs_ed (~7 min)
#   - xca_twoband_dimer::kanamori_dimer_realtime_xca_oca_vs_ed    (~64 s)
#   - xca_twoband_dimer::kanamori_dimer_realtime_oca_stationarity_converges_with_ntau (~35 s: the stationarity drift of the OCA dimer against the imaginary-time grid)
#   - xca_twoband_dimer::kanamori_dimer_realtime_tci_oca_vs_ed     (~2 min: Solver::Tci at the second order in real time on the two-band Kanamori dimer, short grid nt=6, ntau=24, the J quench against ED)
#   - xca_twoband_dimer::kanamori_dimer_tci_nca_oca_vs_ed         (~5 min: Solver::Tci at the orders 1 and 2 in equilibrium on the two-band Kanamori dimer against ED)
#   - singleband_dimer::singleband_dimer_realtime_xca3_vs_ed       (~20 s: the real-time XCA series at the order 3 through its own chain evaluator, against the exact diagonalization)
#   - singleband_dimer::singleband_dimer_realtime_xca4_vs_ed       (~17 min: the same at the order 4; 14 of them in the two Matsubara Green's functions of the atomic-limit leg, where the engine falls back to its full DLR basis for an empty hybridization)
#   - singleband_dimer::singleband_dimer_realtime_xca3_correlators_vs_ed (~19 s: the real-time two-time correlators of the order 3 through the chain evaluator, against the exact evolution)
#   - xca_twoband_dimer::kanamori_dimer_realtime_xca3_vs_ed        (~20 min on six worker threads: the two-band real-time XCA series at the order 3 through the chain evaluator, against the exact diagonalization)
#   - holstein_dimer::holstein_dimer_xca3_xca4_vs_ed              (~11 s: the equilibrium XCA series with the phonon at the orders 3 and 4, against the exact diagonalization of the fermion + phonon space)
#   - holstein_dimer::holstein_dimer_correlators_vs_ed            (~10 s: the default correlators of the Holstein dimer at the orders 1 to 4, against the exact diagonalization of the fermion + phonon space)
#   - holstein_dimer::density_coupled_dimer_xca1_to_xca4_vs_ed    (~90 s: the dimer with the phonon coupled to the total density at the orders 1 to 4, Green's functions and default correlators, against the exact diagonalization)
#   - holstein_dimer::holstein_dimer_realtime_xca3_vs_ed          (~25 min: the dimer with the phonon in real time at the XCA order 3, the chain evaluator with the bosonic lines, against the exact evolution)
#   - holstein_dimer::two_band_atom_realtime_xca2_density_phonon_vs_ed (~4 min: the two-band atom with the phonon on the total density in real time at the XCA order 2, the two-time kernel next to the chain evaluator and to the exact evolution)
#   - holstein_dimer::two_band_atom_realtime_native_oca_density_phonon_vs_ed (~3 min: the same atom with the native OCA of the order 2, `Solver::Ppsc`, in equilibrium and in real time, against the exact equilibrium and the exact evolution)
#   - holstein_dimer::holstein_dimer_realtime_tci_oca_vs_ed        (~4 min: Solver::Tci at the order 2 in real time with the phonon, the chains and the rings, against the exact evolution)
#   - threeband_dimer::threeband_dimer_realtime_oca_vs_ed         (~90 min)
#   - threeband_dimer::threeband_kanamori_realtime_bz_quench_oca_vs_ed (~35 min)
#   - threeband_dimer::threeband_kanamori_realtime_delta_quench_oca_vs_ed (~35 min)
#   - threeband_dimer::threeband_dimer_realtime_xca_oca_vs_ed     (~56 min)
#   - threeband_dimer::threeband_dimer_oca_hybridization_scaling  (~8 min)
#   - threeband_dimer::threeband_kanamori_realtime_oca_vs_ed      (~160 min)
#   - threeband_dimer::threeband_kanamori_realtime_xca_oca_vs_ed  (~80 min)
#   - threeband_dimer::threeband_dimer_xca_series_vs_ed           (~25-32 min: the equilibrium XCA series at the orders 1 to 3 on the density-density dimer, against the exact diagonalization)
#   - threeband_dimer::threeband_kanamori_bz_xca_series_vs_ed     (~30-32 min: the same on the full Kanamori dimer with Bz = 0.2)
#   - threeband_dimer::threeband_dimer_realtime_xca3_vs_ed        (~170 min: the real-time XCA series at the orders 2 and 3 through the chain evaluator on the density dimer at (6, 64), against the exact evolution)
#   - ppsc_ref::oca_realtime_matches_reference                    (~30-60 min)
#   - ppsc_ref::xca_oca_realtime_matches_reference                (~30-60 min)
#   - ppsc_ref::two_band_oca_matches_reference                    (~13 min)
#   - ppsc_ref::two_band_xca_oca_matches_reference               (~20 min, twin)
#   - ppsc_ref::two_band_xca_is_the_grid_converged_native_oca_limit (~5 min: Xca(2) against native OCA on grid-converged imaginary-time points)
#   - ppsc_ref::three_band_oca_matches_reference                  (~85 min)
#   - ppsc_ref::three_band_xca_oca_matches_reference            (~342 min, twin)
#   - ppsc_ref::two_band_bz_delta_oca_matches_reference           (~13 min)
#   - ppsc_ref::two_band_hop_quench_oca_matches_reference         (~13 min)
#   - ppsc_ref::three_band_bz_delta_oca_matches_reference         (~85 min)
#   - ppsc_ref::three_band_hop_quench_oca_matches_reference       (~85 min)
#   - ppsc_ref::three_band_xca_refined_grid_matches_native       (~1 min)
#   - xca_dmft::xca_order3_equilibrium_dmft_converges             (~1 min: the XCA series at the order 3 in a Bethe DMFT loop)
#   - ipt_quench::ipt_quench_gates                                (~1 min: the IPT quench gates against the literature benchmark)
#   - tci_dimer::the_xca_series_through_order3_stands_against_the_exact_references (~10 s: the frozen states of Solver::Xca at the orders 1 to 3 on the small grid of the TCI dimer bench, the chain evaluator at the order 3, against the exact diagonalization)
#   - tci_dimer::the_equilibrium_of_the_chains_at_the_second_order_is_the_xca_one (~15 s: the equilibrium loop of the chains at the second order on the small grid of the TCI dimer bench, against the native OCA and the XCA engine)
#   - tci_dimer::the_real_time_steps_of_the_chains_at_the_second_order_stand_against_the_references (~23 s: the real-time steps of the chains at the second order on the small grid of the TCI dimer bench, against the native OCA, the exact references and the XCA engine)
#   - tci_dimer::the_second_order_rings_are_the_native_left_mixing_rows (~2 s: the left-mixing rows of the Green's function of the rings at the second order against the native rows)
#   - tci_dimer::the_tci_family_at_the_second_order_is_the_native_oca_through_the_steps_of_nqist (~40 s: Solver::Tci at the second order through the steps of nQIST against the native OCA on the small grid of the TCI dimer bench)
#   - tci_dimer::the_tci_family_in_the_dmft_loop_of_nqist_at_the_second_order_is_the_native_oca_run (~65 s: Solver::Tci at the second order through the DMFT loop of nQIST against the native OCA on the small grid of the TCI dimer bench)
#   - tci_dimer::the_third_order_self_energy_by_the_rule_of_the_grid_is_the_xca_one (~12 s: the self-energy of the third order by the rule of the grid against the XCA engine on a frozen real-time state of the third order)
#   - tci_dimer::the_rings_of_the_green_function_stand_with_the_native_kernel_on_the_bath_of_the_loop (~3 s: the rows of the Green's function of the rings at the second order against the native kernel on the inputs of the DMFT loop of nQIST, from the start window on)
#   - tci_dimer::the_third_order_self_energy_on_the_unit_cube_is_the_xca_one (~130 s: the self-energy of the third order on the unit cube against the XCA engine on a frozen real-time state of the third order)
#   - tci_dimer::the_rings_of_the_third_order_are_the_ones_of_the_xca_engine (~9 s: the rings of the third order of the Green's function by the rule of the grid against the XCA engine on frozen states of the third order, in real time and on the imaginary axis)
#
# The six *_oca_matches_reference gates compare the native multi-band OCA
# solver with the C++ PPSC programs built with the statistics-sign patch
# (data/ppsc/ppsc_oca_gf_statistics_sign.patch) at the native
# tolerances. The XCA(2) twins compare against references on coarse
# Matsubara grids whose own grid error is of order 1e-4 or larger, so
# they can only assert within that error and carry a self-calibration
# showing that the native kernel approaches the DLR value as the grid
# is refined, and the bands are absolute (a relative branch would
# loosen the particle number thirtyfold). The twin
# ppsc_ref::two_band_xca_oca_matches_reference is in the tier on these
# terms (native OCA E_int 2.0e-4 from the DLR value at ntau 64 and
# 6.5e-6 at ntau 128; the trajectory within 5e-4 of the reference,
# measured 2.3e-4). The twin
# ppsc_ref::three_band_xca_oca_matches_reference is the longest gate of
# the tier (5.7 h at ntau 64, almost all of it the native real-time
# stage): its reference grid (ntau 40) does not resolve the DLR basis,
# so it runs on ntau 64 with xca_w_max = 12 (at the default cutoff of 10
# the second-order self-consistency stalls at a 3e-10 plateau); a
# self-calibration is out of reach (a native OCA run on a finer
# three-band grid costs a day), so the trajectory is asserted to 5e-3
# (measured 3.1e-3) and the equilibrium rows to 3e-4 (measured 1.7e-4).
# ppsc_ref::three_band_xca_refined_grid_matches_native is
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

# The gate list is shared with scripts/heavy_gates_par.sh.
source "$(dirname "$self")/heavy_gates.list"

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
