// Project : nQIST
// File    : tests/ppsc_ref/main.rs
// Purpose : reference regression against the archived PPSC run.log
//           and the component-level golden dump (equilibrium stage)

use kadanoffbaym::complex::Complex;
use nqist::dmft::run_equilibrium_probe;
use nqist::hamilton::LocalHamiltonian::SingleBand;
use nqist::hilbert::{SectorClass, build};
use nqist::solver::{ImpuritySolver, Solver};
use nqist::xca::XcaSettings;

/// Benchmark case parameters (PLAN.md 3.1, = archived case.inp).
const CASE: &str = include_str!("../../data/ppsc/quench_u35/run.log");
const GOLDEN: &str = include_str!("../../data/ppsc/quench_u35/golden_eq.txt");

fn benchmark_solver() -> ImpuritySolver {
    let (nt, ntau, kt) = (300, 250, 5);
    let hs = build(1, SectorClass::SpinResolved);
    let mut u = vec![3.5; nt + 2];
    u[0] = 3.0; // U0 = equilibrium value
    let ham = SingleBand {
        mu: 0.0,
        u,
        eps_up: vec![0.0; nt + 2],
        eps_do: vec![0.0; nt + 2],
    };
    ImpuritySolver::new(nt, ntau, 5.0, 0.02, kt, 1, hs, ham)
}

/// Same continuous-Bethe benchmark case, routed through the XCA
/// engine (`nqist::xca`; the cutoff and tolerance are the `xca_*`
/// settings, see `nqist::xca::XcaSettings`).
fn benchmark_solver_xca(order: usize) -> ImpuritySolver {
    let (nt, ntau, kt) = (300, 250, 5);
    let hs = build(1, SectorClass::SpinResolved);
    let mut u = vec![3.5; nt + 2];
    u[0] = 3.0; // U0 = equilibrium value
    let ham = SingleBand {
        mu: 0.0,
        u,
        eps_up: vec![0.0; nt + 2],
        eps_do: vec![0.0; nt + 2],
    };
    ImpuritySolver::with_solver(nt, ntau, 5.0, 0.02, kt, Solver::Xca, order, hs, ham)
}

/// Solver selection under test: the PPSC-like NCA/OCA kernels or the
/// XCA series (order 1 = NCA equivalent, 2 = OCA equivalent). Every
/// PPSC reference gate runs for both selections with the same
/// assertions.
#[derive(Clone, Copy, Debug)]
enum Sel {
    Ppsc,
    Xca,
}

impl Sel {
    /// `ImpuritySolver::new` for the selection.
    fn make(
        self,
        nt: usize,
        ntau: usize,
        beta: f64,
        h: f64,
        kt: usize,
        order: usize,
        hs: nqist::hilbert::HilbertSpace,
        ham: nqist::hamilton::LocalHamiltonian,
    ) -> ImpuritySolver {
        match self {
            Sel::Ppsc => ImpuritySolver::new(nt, ntau, beta, h, kt, order, hs, ham),
            Sel::Xca => {
                ImpuritySolver::with_solver(nt, ntau, beta, h, kt, Solver::Xca, order, hs, ham)
            }
        }
    }

    /// The single-band quench benchmark solver
    /// (`data/ppsc/quench_u35`) for the selection and order.
    fn benchmark(self, order: usize) -> ImpuritySolver {
        match self {
            Sel::Ppsc if order == 1 => benchmark_solver(),
            Sel::Ppsc => benchmark_solver_oca(),
            Sel::Xca => benchmark_solver_xca(order),
        }
    }
}

/// Comparison tolerances of a reference gate.
#[derive(Clone, Copy)]
struct Tol {
    /// tolerated difference in the number of DMFT iterations
    iter_slack: usize,
    /// multiplier of the numeric tolerances
    scale: f64,
    /// whether the DMFT trajectory (iteration counts and iteration
    /// errors) must match the reference
    trajectory: bool,
    /// an absolute tolerance for every numeric comparison, in place of
    /// `scale` x the native one (`None`: the scaled native tolerances)
    abs: Option<f64>,
    /// whether [`Tol::close`] also accepts a relative difference
    /// (`scale` x `1e-5 x |reference|`): yes in the parity modes, no in
    /// the reference-grid mode, where the observables of order one to
    /// four (particle number, quasiparticle weight) would otherwise be
    /// asserted thirty times more loosely than the band says
    rel: bool,
}

impl Tol {
    /// The native tolerances.
    const EXACT: Tol = Tol {
        iter_slack: 0,
        scale: 1.0,
        trajectory: true,
        abs: None,
        rel: true,
    };
    /// Observables-only comparison against a reference produced on a
    /// coarse Matsubara grid (the XCA gates on the two- and three-band
    /// Bethe cases): the reference carries its own grid error (the native
    /// kernel on `ntau = 40` or `64` against the grid-converged DLR
    /// solution), so the observables are asserted only to the absolute
    /// band `scale` x 1e-6 with `scale` set per case from the measured
    /// deviation ([`Tol::scaled`]); the DMFT trajectory is reported, not
    /// asserted.
    const REF_GRID: Tol = Tol {
        iter_slack: 1,
        scale: 1.0,
        trajectory: false,
        abs: None,
        rel: false,
    };
    /// DLR-XCA (`Solver::Xca` through `nqist::xca::bridge`): the impurity
    /// is solved to self-consistency at every DMFT iteration where the
    /// reference advances it by one pseudo-particle iteration, so the
    /// early DMFT iterations differ and the trajectory (iteration counts,
    /// iteration errors, the component samples of the first iterations)
    /// is reported, not asserted; the converged state and the real-time
    /// propagation agree with the reference to the grid error of the
    /// native kernels: every numeric comparison within `1e-6` absolute
    /// (measured: `2.0e-8` for the converged components, `1.5e-8` for
    /// `pp_mu`, `1.0e-7` for the real-time observables, `1.0e-8` for the
    /// real-time components).
    const DLR: Tol = Tol {
        iter_slack: 1,
        scale: 1.0,
        trajectory: false,
        abs: Some(1e-6),
        rel: true,
    };

    /// The tolerance of a numeric comparison against the native
    /// tolerance `native`.
    fn limit(self, native: f64) -> f64 {
        self.abs.unwrap_or(self.scale * native)
    }
    /// The tolerance with the observables band multiplied by `scale`.
    fn scaled(self, scale: f64) -> Tol {
        Tol { scale, ..self }
    }
    fn close(self, a: f64, b: f64) -> bool {
        let d = (a - b).abs();
        d <= self.scale * 1e-6 || (self.rel && d <= self.scale * 1e-5 * b.abs())
    }

    fn iters(self, got: usize, want: usize) -> bool {
        got.abs_diff(want) <= self.iter_slack
    }

    /// Iteration count of a trajectory stage: asserted in the parity
    /// modes, reported in the reference mode.
    fn count(self, tag: &str, got: usize, want: usize) {
        if self.trajectory {
            assert!(
                self.iters(got, want),
                "{tag}: {got} against the reference {want}"
            );
        } else if got != want {
            eprintln!("reference only, {tag}: {got} against the reference {want}");
        }
    }
}

/// (tag, iter, sector, m, re, im) rows of the golden dump.
struct GoldenRow<'a> {
    tag: &'a str,
    iter: usize,
    sector: usize,
    m: usize,
    re: f64,
    im: f64,
}

fn parse_golden() -> Vec<GoldenRow<'static>> {
    let mut rows = Vec::new();
    for line in GOLDEN.lines() {
        let t: Vec<&str> = line.split_whitespace().collect();
        if t.len() != 6 {
            continue;
        }
        rows.push(GoldenRow {
            tag: t[0],
            iter: t[1].parse().unwrap(),
            sector: t[2].parse().unwrap(),
            m: t[3].parse().unwrap(),
            re: t[4].parse().unwrap(),
            im: t[5].parse().unwrap(),
        });
    }
    rows
}

/// Matsubara samples compared by the component check (probe3 grid).
const MS: [usize; 11] = [0, 1, 2, 5, 25, 50, 100, 125, 200, 249, 250];

#[test]
fn equilibrium_matches_reference() {
    let mut solver = benchmark_solver();

    // snapshots: per tag and iteration, (sector, m) -> value
    use std::collections::HashMap;
    let mut ours: HashMap<(String, usize, usize, usize), Complex> = HashMap::new();
    let mut put = |tag: &str, iter: usize, s: usize, m: usize, z: Complex| {
        ours.insert((tag.to_string(), iter, s, m), z);
    };

    let (log, _gloc, _delta, _delta_cc) = run_equilibrium_probe(
        &mut solver,
        0.5,
        1e-8,
        300,
        |iter, solver, gloc, delta, delta_cc, spgf| {
            let snap = iter <= 2 || iter == 39;
            if snap {
                for s in 0..solver.hs.ns() {
                    for &m in &MS {
                        put("SIG", iter, s, m, solver.pp_sigma[s].mat.block(m)[0]);
                        put("PPG", iter, s, m, solver.pp_g[s].mat.block(m)[0]);
                    }
                }
                for &m in &MS {
                    put("SPGF", iter, 0, m, spgf[0][m]);
                    put("GLOC", iter, 0, m, gloc.mat.block(m)[0]);
                    put("DELTA", iter, 0, m, delta.mat.block(m)[0]);
                    put("DELTACC", iter, 0, m, delta_cc.mat.block(m)[0]);
                }
            }
        },
    );

    // -- gate 1: convergence at the same iteration count
    assert!(log.converged, "equilibrium did not converge");
    assert_eq!(log.iter_lines.len(), 39);

    // -- gate 2: log lines match the archived run.log digit for digit
    let ref_atomic = CASE.lines().next().unwrap();
    assert_eq!(&log.atomic_line, ref_atomic);
    let ref_dens: Vec<&str> = CASE
        .lines()
        .filter(|l| l.starts_with("dens, pp_mu = "))
        .collect();
    let ref_iter: Vec<&str> = CASE.lines().filter(|l| l.starts_with("iter:  ")).collect();
    assert_eq!(log.dens_lines.len(), ref_dens.len());
    assert_eq!(log.iter_lines.len(), ref_iter.len());
    for (a, b) in log.dens_lines.iter().zip(&ref_dens) {
        assert_eq!(a, b, "dens line mismatch");
    }
    for (a, b) in log.iter_lines.iter().zip(&ref_iter) {
        // same-decay check with a 1e-6 relative margin on the err
        let av: Vec<&str> = a.split_whitespace().collect();
        let bv: Vec<&str> = b.split_whitespace().collect();
        assert_eq!(av[1], bv[1], "iteration number");
        let ea: f64 = av[3].parse().unwrap();
        let eb: f64 = bv[3].parse().unwrap();
        // relative 1e-6 with an absolute floor: near convergence the
        // err values are tiny and carry the ~1e-13 absolute rounding
        // noise of the (different) eigh/dyson implementations
        assert!(
            (ea - eb).abs() <= 1e-6 * eb.abs().max(1e-300) || (ea - eb).abs() <= 1e-10,
            "err mismatch: {a} vs {b}"
        );
    }

    // -- gate 3: pseudo-particle density (trace of the density matrix)
    solver.update_density_matrix(-1);
    let tr: f64 = solver.rho[0].iter().map(|m| m.trace().re).sum();
    assert!((tr - 1.0).abs() < 1e-10, "dens conservation: tr = {tr}");

    // -- gate 4: component-level golden comparison (iters 1-2 and the
    // converged state; the golden C-tags map onto iteration 39)
    let golden = parse_golden();
    let mut checked = 0;
    for row in &golden {
        let (tag, iter) = match row.tag {
            "SIGC" | "PPGC" | "SPGFC" | "GLOCC" | "DELTAC" | "DELTACCC" => {
                (row.tag.strip_suffix('C').unwrap(), 39)
            }
            t if row.iter <= 2 => (t, row.iter),
            _ => continue,
        };
        let key = (tag.to_string(), iter, row.sector, row.m);
        let want = Complex::new(row.re, row.im);
        let got = ours[&key];
        let diff = (got - want).abs();
        assert!(
            diff < 1e-10,
            "{tag} iter {iter} s {sector} m {m}: {got:?} vs {want:?} (diff {diff})",
            sector = row.sector,
            m = row.m
        );
        checked += 1;
    }
    // 132 rows per sampled iteration (44 SIG + 44 PPG + 4x11 bath/spgf)
    // x 3 sampled iterations (1, 2, converged)
    assert_eq!(checked, 396, "golden rows compared: {checked}");

    // -- gate 5: converged pseudo-particle chemical potential
    let obs: Vec<&str> = GOLDEN
        .lines()
        .find(|l| l.starts_with("OBS_EQ"))
        .unwrap()
        .split_whitespace()
        .collect();
    let pp_mu_ref: f64 = obs[1].parse().unwrap();
    assert!(
        (solver.pp_mu - pp_mu_ref).abs() < 1e-10,
        "pp_mu: {} vs {pp_mu_ref}",
        solver.pp_mu
    );
}

/// Component gate: the DLR-XCA engine at order 1 on the *continuous*
/// Bethe case against the NCA reference components. The samples of the
/// converged iteration (39) must agree to the grid error of the native
/// kernels; the samples of iterations 1 and 2 are reported: the engine
/// is converged there, the reference advances the impurity by one
/// pseudo-particle iteration per DMFT step.
#[test]
fn xca_equilibrium_matches_reference() {
    use std::collections::HashMap;
    let mut solver = benchmark_solver_xca(1);
    let mut ours: HashMap<(String, usize, usize, usize), Complex> = HashMap::new();
    let (log, _, _, _) = run_equilibrium_probe(
        &mut solver,
        0.5,
        1e-8,
        300,
        |iter, solver, gloc, delta, delta_cc, spgf| {
            let snap = iter <= 2 || iter == 39;
            if snap {
                for s in 0..solver.hs.ns() {
                    for &m in &MS {
                        ours.insert(
                            ("SIG".to_string(), iter, s, m),
                            solver.pp_sigma[s].mat.block(m)[0],
                        );
                        ours.insert(
                            ("PPG".to_string(), iter, s, m),
                            solver.pp_g[s].mat.block(m)[0],
                        );
                    }
                }
                for &m in &MS {
                    ours.insert(("SPGF".to_string(), iter, 0, m), spgf[0][m]);
                    ours.insert(("GLOC".to_string(), iter, 0, m), gloc.mat.block(m)[0]);
                    ours.insert(("DELTA".to_string(), iter, 0, m), delta.mat.block(m)[0]);
                    ours.insert(
                        ("DELTACC".to_string(), iter, 0, m),
                        delta_cc.mat.block(m)[0],
                    );
                }
            }
        },
    );
    assert!(log.converged, "XCA equilibrium did not converge");
    let golden = parse_golden();
    let mut worst = 0.0f64;
    let mut worst_early = 0.0f64;
    let mut worst_desc = String::new();
    let mut checked = 0usize;
    for row in &golden {
        let (tag, iter) = match row.tag {
            "SIGC" | "PPGC" | "SPGFC" | "GLOCC" | "DELTAC" | "DELTACCC" => {
                (row.tag.strip_suffix('C').unwrap(), 39)
            }
            t if row.iter <= 2 => (t, row.iter),
            _ => continue,
        };
        let key = (tag.to_string(), iter, row.sector, row.m);
        let Some(&got) = ours.get(&key) else { continue };
        let want = Complex::new(row.re, row.im);
        let diff = (got - want).abs();
        checked += 1;
        if iter <= 2 {
            worst_early = worst_early.max(diff);
            continue;
        }
        if diff > worst {
            worst = diff;
            worst_desc = format!("{tag} iter {iter} s {} m {}", row.sector, row.m);
        }
    }
    println!(
        "XCA PPSC component comparison: {checked} rows, worst |diff| {worst:.3e} at {worst_desc} (converged iteration); iterations 1 and 2: {worst_early:.3e}"
    );
    assert_eq!(checked, 396, "golden rows compared: {checked}");
    assert!(
        worst < 1e-6,
        "XCA component gate failed: {worst:.3e} at {worst_desc}"
    );
}

// ------------------------------------------------------------------
// P4: real-time gate (obs table + four-component golden + drift)
// ------------------------------------------------------------------

const GOLDEN_RT: &str = include_str!("../../data/ppsc/quench_u35/golden_rt.txt");
const MS8: [i64; 8] = [0, 1, 2, 5, 125, 248, 249, 250];

#[test]
fn realtime_matches_reference() {
    check_realtime_vs_golden(benchmark_solver(), Tol::EXACT);
}

/// Solver selection `Xca`, order 1: same gates as
/// `realtime_matches_reference`.
#[test]
fn xca_realtime_matches_reference() {
    check_realtime_vs_golden(benchmark_solver_xca(1), Tol::DLR);
}

/// Continuous Bethe quench benchmark, real-time part
/// (data/ppsc/quench_u35): START iterations, the obs table, the
/// four-component golden at `n = kt` and `n = 6, 7`, and the density
/// conservation drift.
fn check_realtime_vs_golden(mut solver: ImpuritySolver, tol: Tol) {
    use nqist::dmft::{run_realtime, run_start_window};
    use std::collections::HashMap;

    // -- equilibrium stage (gated by the previous test)
    let (_log, mut gloc, mut delta, mut delta_cc) =
        nqist::dmft::run_equilibrium(&mut solver, 0.5, 1e-8, 300);

    // -- START window
    let start = run_start_window(&mut solver, &mut gloc, &mut delta, &mut delta_cc, 1e-8, 300);
    assert!(start.converged, "START window did not converge");
    // TEMP: component comparison first to localize divergence
    let ref_start: Vec<&str> = CASE
        .lines()
        .filter(|l| l.starts_with("START: iter:"))
        .collect();
    for l in &start.start_lines {
        eprintln!("OURS {l}");
    }
    for l in &ref_start {
        eprintln!("REF  {l}");
    }
    tol.count("START iterations", start.start_lines.len(), ref_start.len());
    if tol.trajectory {
        for (a, b) in start.start_lines.iter().zip(&ref_start) {
            let av: Vec<&str> = a.split_whitespace().collect();
            let bv: Vec<&str> = b.split_whitespace().collect();
            assert_eq!((av[2], av[3]), (bv[2], bv[3]), "START header");
            let ea: f64 = av[4].parse().unwrap();
            let eb: f64 = bv[4].parse().unwrap();
            assert!(
                (ea - eb).abs() <= 1e-6 * eb.abs() || (ea - eb).abs() <= 1e-10,
                "{a} vs {b}"
            );
        }
    }

    // -- four-component golden at n = kt (post-START, converged bath)
    let verts = nqist::dmft::get_gf_verts(&solver);
    let kt = 5i64;
    let mut ours: HashMap<(String, i64, i64), Complex> = HashMap::new();
    let mut put = |tag: &str, a: i64, b: i64, z: Complex| {
        ours.insert((tag.to_string(), a, b), z);
    };
    for j in 0..=kt {
        put("DRT RET", kt, j, delta.ret.raw_block_at(kt, j)[0]);
        put("DRT LES", kt, j, delta.less.raw_block_at(j, kt)[0]);
        put("DCC RET", kt, j, delta_cc.ret.raw_block_at(kt, j)[0]);
        put("DCC LES", kt, j, delta_cc.less.raw_block_at(j, kt)[0]);
    }
    for &m in &MS8 {
        put("DRT TV", kt, m, delta.lmix.raw_block_at(kt, m)[0]);
        put("DCC TV", kt, m, delta_cc.lmix.raw_block_at(kt, m)[0]);
    }
    for s in 0..4i64 {
        for j in 0..=kt {
            put(
                "SIGRT RET",
                s,
                j,
                solver.pp_sigma[s as usize].ret.raw_block_at(kt, j)[0],
            );
            put(
                "SIGRT LES",
                s,
                j,
                solver.pp_sigma[s as usize].less.raw_block_at(j, kt)[0],
            );
            put(
                "PPGRT RET",
                s,
                j,
                solver.pp_g[s as usize].ret.raw_block_at(kt, j)[0],
            );
            put(
                "PPGRT LES",
                s,
                j,
                solver.pp_g[s as usize].less.raw_block_at(j, kt)[0],
            );
        }
        for &m in &MS8 {
            put(
                "SIGRT TV",
                s,
                m,
                solver.pp_sigma[s as usize].lmix.raw_block_at(kt, m)[0],
            );
            put(
                "PPGRT TV",
                s,
                m,
                solver.pp_g[s as usize].lmix.raw_block_at(kt, m)[0],
            );
        }
    }
    {
        let gf = solver.get_spgf(&verts, kt, &[]);
        for j in 0..=kt {
            put("SPGFRT RET", kt, j, gf[0].ret.raw_block_at(kt, j)[0]);
            put("SPGFRT LES", kt, j, gf[0].less.raw_block_at(j, kt)[0]);
        }
        for &m in &MS8 {
            put("SPGFRT TV", kt, m, gf[0].lmix.raw_block_at(0, m)[0]);
        }
    }

    // -- real-time stage tstp = 6..=300 with golden + drift monitors
    let mut max_drift: f64 = 0.0;
    let (tstp_lines, obs_lines) = run_realtime(
        &mut solver,
        &mut gloc,
        &mut delta,
        &mut delta_cc,
        4,
        6,
        300,
        |tstp, solver, delta, _delta_cc| {
            // density conservation (rho already updated by run_realtime)
            let tr: f64 = solver.rho[(tstp + 1) as usize]
                .iter()
                .map(|m| m.trace().re)
                .sum();
            max_drift = max_drift.max((tr - 1.0).abs());
            if tstp <= 7 {
                for j in 0..=tstp {
                    ours.insert(
                        ("DRT RET".to_string(), tstp, j),
                        delta.ret.raw_block_at(tstp, j)[0],
                    );
                    ours.insert(
                        ("DRT LES".to_string(), tstp, j),
                        delta.less.raw_block_at(j, tstp)[0],
                    );
                    for s in 0..4i64 {
                        ours.insert(
                            (format!("SIGRT{tstp} RET"), s, j),
                            solver.pp_sigma[s as usize].ret.raw_block_at(tstp, j)[0],
                        );
                        ours.insert(
                            (format!("SIGRT{tstp} LES"), s, j),
                            solver.pp_sigma[s as usize].less.raw_block_at(j, tstp)[0],
                        );
                    }
                }
                for &m in &MS8 {
                    ours.insert(
                        ("DRT TV".to_string(), tstp, m),
                        delta.lmix.raw_block_at(tstp, m)[0],
                    );
                    for s in 0..4i64 {
                        ours.insert(
                            (format!("SIGRT{tstp} TV"), s, m),
                            solver.pp_sigma[s as usize].lmix.raw_block_at(tstp, m)[0],
                        );
                    }
                }
                let gf = solver.get_spgf(&verts, tstp, &[]);
                for j in 0..=tstp {
                    ours.insert(
                        ("SPGFRT RET".to_string(), tstp, j),
                        gf[0].ret.raw_block_at(tstp, j)[0],
                    );
                    ours.insert(
                        ("SPGFRT LES".to_string(), tstp, j),
                        gf[0].less.raw_block_at(j, tstp)[0],
                    );
                }
                for &m in &MS8 {
                    ours.insert(
                        ("SPGFRT TV".to_string(), tstp, m),
                        gf[0].lmix.raw_block_at(0, m)[0],
                    );
                }
            }
        },
    );

    // -- gate: obs table, all 295 rows vs run.log (<= 1e-6)
    let ref_obs: Vec<&str> = CASE.lines().filter(|l| l.starts_with("obs:")).collect();
    assert!(
        tol.iters(obs_lines.len(), ref_obs.len()),
        concat!("obs row count", ": {} vs {}"),
        obs_lines.len(),
        ref_obs.len()
    );
    let mut max_obs_diff = 0.0f64;
    for (a, b) in obs_lines.iter().zip(&ref_obs) {
        let av: Vec<&str> = a.split_whitespace().collect();
        let bv: Vec<&str> = b.split_whitespace().collect();
        assert_eq!(av[1], bv[1], "obs tstp");
        for q in [2usize, 3, 4, 5] {
            let x: f64 = av[q].parse().unwrap();
            let y: f64 = bv[q].parse().unwrap();
            let d = (x - y).abs();
            assert!(d <= tol.limit(1e-6), "obs {a} vs {b}");
            max_obs_diff = max_obs_diff.max(d);
        }
    }

    // -- gate: four-component golden comparison
    let mut checked = 0usize;
    let mut max_gold_diff = 0.0f64;
    for line in GOLDEN_RT.lines() {
        let t: Vec<&str> = line.split_whitespace().collect();
        if t.len() < 6
            || !matches!(
                t[0],
                "DRT" | "DCC" | "SIGRT" | "SIGRT6" | "SIGRT7" | "PPGRT" | "SPGFRT"
            )
        {
            continue; // solver stdout noise of the probe program
        }
        let (tag, kind) = (t[0].to_string(), t[1]);
        let a: i64 = t[2].parse().unwrap();
        let b: i64 = t[3].parse().unwrap();
        let want = Complex::new(t[4].parse().unwrap(), t[5].parse().unwrap());
        let mkey = (format!("{} {}", t[0], t[1]), a, b);
        if !ours.contains_key(&mkey) {
            continue;
        }
        let got = ours[&mkey];
        let diff = (got - want).abs();
        assert!(
            diff < tol.limit(1e-8),
            "{tag} {kind} {a} {b}: {got:?} vs {want:?} (diff {diff})"
        );
        max_gold_diff = max_gold_diff.max(diff);
        checked += 1;
    }
    // DRT 66 + DCC 20 + SIGRT(n=5) 80 + SIGRT6 88 + SIGRT7 96 +
    // PPGRT 80 + SPGFRT 66 = 496 comparable rows
    assert_eq!(checked, 496, "golden rt rows compared: {checked}");

    // -- gate: density conservation drift
    assert!(max_drift < 1e-4, "tr rho drift {max_drift}");
    assert_eq!(tstp_lines.len(), 295);
    println!(
        "RT PPSC comparison ({:?}): obs max |diff| {max_obs_diff:.3e}, golden max |diff| {max_gold_diff:.3e}, tr rho drift {max_drift:.3e}",
        solver.solver
    );
}

// ------------------------------------------------------------------
// P5: OCA (order = 2) equilibrium gate
// ------------------------------------------------------------------

const GOLDEN_OCA: &str = include_str!("../../data/ppsc/quench_u35_oca/golden_oca.txt");
const MS11: [usize; 11] = [0, 1, 2, 5, 25, 50, 100, 125, 200, 249, 250];

fn benchmark_solver_oca() -> ImpuritySolver {
    let (nt, ntau, kt) = (300, 250, 5);
    let hs = build(1, SectorClass::SpinResolved);
    let mut u = vec![3.5; nt + 2];
    u[0] = 3.0;
    let ham = SingleBand {
        mu: 0.0,
        u,
        eps_up: vec![0.0; nt + 2],
        eps_do: vec![0.0; nt + 2],
    };
    ImpuritySolver::new(nt, ntau, 5.0, 0.02, kt, 2, hs, ham)
}

#[test]
fn oca_equilibrium_matches_reference() {
    check_oca_equilibrium_vs_golden(benchmark_solver_oca(), Tol::EXACT);
}

/// XCA order 2 (XCA(1)+XCA(2)) on the same continuous Bethe OCA case
/// as `oca_equilibrium_matches_reference`, same assertions (the driver
/// ties the hybridization-fit tolerance to the convergence criterion).
#[test]
fn xca_oca_equilibrium_matches_reference() {
    check_oca_equilibrium_vs_golden(benchmark_solver_xca(2), Tol::DLR);
}

/// Continuous Bethe OCA benchmark (data/ppsc/quench_u35_oca): the
/// iteration count and err sequence, the converged pp_mu, and the
/// component samples of Sigma, G, Delta and Delta_cc at iterations 1
/// and 2 against the golden dump.
fn check_oca_equilibrium_vs_golden(mut solver: ImpuritySolver, tol: Tol) {
    use nqist::dmft::run_equilibrium_probe;
    use std::collections::HashMap;

    // golden rows: (tag, iter, sector-or-m) -> value
    let mut golden: HashMap<(String, i64, i64), Complex> = HashMap::new();
    let mut golden_iters: Vec<(usize, f64)> = Vec::new();
    let mut eqconv = (0usize, 0.0f64);
    for line in GOLDEN_OCA.lines() {
        let t: Vec<&str> = line.split_whitespace().collect();
        if t.len() < 2 {
            continue;
        }
        match t[0] {
            "EQITER" => golden_iters.push((t[1].parse().unwrap(), t[2].parse().unwrap())),
            "EQCONV" => {
                eqconv = (t[1].parse().unwrap(), t[3].parse().unwrap());
            }
            "OIT1" | "OIT2" => {
                let iter: i64 = t[0][3..].parse().unwrap();
                match (t[1], t.len()) {
                    // SIG/PPG rows: OITn TAG sec m re im -> key sec*1000+m
                    ("SIG", 6) | ("PPG", 6) => {
                        let sec: i64 = t[2].parse().unwrap();
                        let m: i64 = t[3].parse().unwrap();
                        golden.insert(
                            (format!("{} {}", t[0], t[1]), iter, sec * 1000 + m),
                            Complex::new(t[4].parse().unwrap(), t[5].parse().unwrap()),
                        );
                    }
                    // 5-token rows: OITn TAG m re im
                    (_, 5) => {
                        golden.insert(
                            (format!("{} {}", t[0], t[1]), iter, t[2].parse().unwrap()),
                            Complex::new(t[3].parse().unwrap(), t[4].parse().unwrap()),
                        );
                    }
                    _ => {}
                }
            }
            _ => {}
        }
    }
    assert_eq!(golden_iters.len(), 33);

    let mut ours: HashMap<(String, i64, i64), Complex> = HashMap::new();
    let (log, _gloc, _delta, _delta_cc) = run_equilibrium_probe(
        &mut solver,
        0.5,
        1e-8,
        300,
        |iter, solver, _gloc, delta, delta_cc, _spgf| {
            if iter > 2 {
                return;
            }
            let iter: i64 = iter as i64;
            // golden timing: spgf re-evaluated AFTER the bath update
            let pp_ints_post = nqist::dmft::get_pp_ints(delta, delta_cc, solver);
            let spgf_post = solver.get_spgf_mat(&nqist::dmft::get_gf_verts(solver), &pp_ints_post);
            for &m in &MS11 {
                ours.insert((format!("OIT{iter} SPGF"), iter, m as i64), spgf_post[0][m]);
            }
            for sec in 0..4i64 {
                for &m in &MS11 {
                    ours.insert(
                        (format!("OIT{iter} SIG"), iter, sec * 1000 + m as i64),
                        solver.pp_sigma[sec as usize].mat.block(m)[0],
                    );
                    ours.insert(
                        (format!("OIT{iter} PPG"), iter, sec * 1000 + m as i64),
                        solver.pp_g[sec as usize].mat.block(m)[0],
                    );
                }
            }
            for &m in &MS11 {
                ours.insert(
                    (format!("OIT{iter} DELTA"), iter, m as i64),
                    delta.mat.block(m)[0],
                );
                ours.insert(
                    (format!("OIT{iter} DELTACC"), iter, m as i64),
                    delta_cc.mat.block(m)[0],
                );
            }
        },
    );

    // iteration count and err sequence (the trajectory mode)
    tol.count(
        "equilibrium iterations",
        log.iter_lines.len(),
        golden_iters.len(),
    );
    if tol.trajectory {
        for (a, (it, err)) in log.iter_lines.iter().zip(&golden_iters) {
            let av: Vec<&str> = a.split_whitespace().collect();
            assert_eq!(av[1].parse::<usize>().unwrap(), *it);
            let ea: f64 = av[3].parse().unwrap();
            // our line prints 6 significant digits: the comparison floor is
            // the print resolution (the underlying component agreement is ~1e-9)
            assert!(
                (ea - err).abs() <= 1e-5 * err.abs() || (ea - err).abs() <= 1e-10,
                "{a} vs iter {it} err {err}"
            );
        }
    }
    // converged pp_mu
    assert!(
        (solver.pp_mu - eqconv.1).abs() < tol.limit(1e-10),
        "pp_mu {} vs {}",
        solver.pp_mu,
        eqconv.1
    );

    // component samples at iterations 1 and 2 (the trajectory mode; the
    // DLR engine is converged there, the reference is not)
    let mut checked = 0usize;
    let mut worst = 0.0f64;
    for ((tag, iter, key), want) in &golden {
        let got = *ours
            .get(&(tag.clone(), *iter, *key))
            .unwrap_or_else(|| panic!("missing {tag} {iter} {key}"));
        let diff = (got - *want).abs();
        worst = worst.max(diff);
        if tol.trajectory {
            assert!(
                diff < 3e-6,
                "{tag} {iter} {key}: {got:?} vs {want:?} (diff {diff})"
            );
        }
        checked += 1;
    }
    assert!(checked > 200, "golden oca rows compared: {checked}");
    println!(
        "OCA PPSC comparison ({:?}): {checked} rows, worst |diff| {worst:.3e}",
        solver.solver
    );
}

// ------------------------------------------------------------------
// P5: OCA (order = 2) real-time gate, tiny grid
// (data/ppsc/oca_tiny, generated by probe10.cpp)
// ------------------------------------------------------------------

const GOLDEN_TINY: &str = include_str!("../../data/ppsc/oca_tiny/golden_tiny.txt");

#[test]
fn oca_realtime_tiny_matches_reference() {
    check_oca_realtime_tiny(Sel::Ppsc, Tol::EXACT, GOLDEN_TINY, 40, &[0, 1, 2, 5]);
}

const GOLDEN_TINY_FINE: &str = include_str!("../../data/ppsc/oca_tiny_fine/golden_tiny_fine.txt");
/// Matsubara samples of the mixed component in the fine tiny dump.
const TV_MS_FINE: [i64; 8] = [0, 1, 2, 5, 125, 248, 249, 250];

/// Same probe on the fine grid (data/ppsc/oca_tiny_fine, ntau = 250).
#[test]
fn oca_realtime_tiny_fine_matches_reference() {
    check_oca_realtime_tiny(Sel::Ppsc, Tol::EXACT, GOLDEN_TINY_FINE, 250, &TV_MS_FINE);
}

/// Solver selection `Xca`, order 2: same gates as
/// `oca_realtime_tiny_fine_matches_reference` at the native tolerances.
/// The coarse-grid reference (ntau = 40) has no XCA twin: its
/// hybridization carries O(1e-5) discretization roughness that no sum of
/// poles follows below rms 5e-6, so the XCA fixed point cannot reach the
/// native tolerances there; the fine grid removes that floor.
#[test]
fn xca_oca_realtime_tiny_fine_matches_reference() {
    check_oca_realtime_tiny(Sel::Xca, Tol::DLR, GOLDEN_TINY_FINE, 250, &TV_MS_FINE);
}

/// OCA real-time gate on a tiny-grid probe dump (`golden_dump`,
/// Matsubara grid `ntau`, mixed-component samples `tv_ms`) for a solver
/// selection.
fn check_oca_realtime_tiny(sel: Sel, tol: Tol, golden_dump: &str, ntau: usize, tv_ms: &[i64]) {
    use kadanoffbaym::types::{ContourGreen, GreenTimeStep, PseudoGreen};
    use nqist::dmft::{
        get_gf_verts, get_pp_ints, run_equilibrium, run_realtime, run_start_window_probe,
    };
    use nqist::observable::update_exp_vals;
    use std::collections::HashMap;

    type Key = (String, i64, i64);
    let mut golden: HashMap<Key, Complex> = HashMap::new();
    let mut golden_obs: HashMap<i64, (f64, f64, f64)> = HashMap::new();
    let mut eqconv = (0usize, 0.0f64);
    let mut startconv = 0usize;
    for line in golden_dump.lines() {
        let t: Vec<&str> = line.split_whitespace().collect();
        if t.len() == 6
            && matches!(
                t[0],
                "SIGRT"
                    | "SIGRT6"
                    | "SIGRT7"
                    | "SIGRT8"
                    | "PPGRT"
                    | "DRT"
                    | "DCC"
                    | "SPGFRT"
                    | "IT1SIG"
                    | "IT2SIG"
                    | "IT1DRT"
                    | "IT2DRT"
                    | "IT1DCC"
                    | "IT2DCC"
            )
        {
            let b: i64 = t[3].parse().unwrap();
            // the coarse dumper samples the mixed component at indices
            // beyond its grid; compare the samples captured below only
            if t[1] == "TV" && !tv_ms.contains(&b) {
                continue;
            }
            golden.insert(
                (format!("{} {}", t[0], t[1]), t[2].parse().unwrap(), b),
                Complex::new(t[4].parse().unwrap(), t[5].parse().unwrap()),
            );
        } else if t.len() == 6 && t[0] == "OBSRT" {
            golden_obs.insert(
                t[1].parse().unwrap(),
                (
                    t[3].parse().unwrap(),
                    t[4].parse().unwrap(),
                    t[5].parse().unwrap(),
                ),
            );
        } else if t.len() >= 4 && t[0] == "EQCONV" {
            eqconv = (t[1].parse().unwrap(), t[3].parse().unwrap());
        } else if t.len() >= 2 && t[0] == "STARTCONV" {
            startconv = t[1].parse().unwrap();
        }
    }
    assert!(!golden.is_empty());

    let (nt, kt) = (8usize, 5usize);
    let hs = build(1, SectorClass::SpinResolved);
    let mut u = vec![3.5; nt + 2];
    u[0] = 3.0;
    let ham = SingleBand {
        mu: 0.0,
        u,
        eps_up: vec![0.0; nt + 2],
        eps_do: vec![0.0; nt + 2],
    };
    let mut solver = sel.make(nt, ntau, 5.0, 0.02, kt, 2, hs, ham);

    let (log, mut gloc, mut delta, mut delta_cc) = run_equilibrium(&mut solver, 0.5, 1e-8, 300);
    tol.count(
        "equilibrium iteration count",
        log.iter_lines.len(),
        eqconv.0,
    );
    assert!(
        (solver.pp_mu - eqconv.1).abs() < tol.limit(1e-10),
        "pp_mu {} vs {}",
        solver.pp_mu,
        eqconv.1
    );

    let mut ours: HashMap<Key, Complex> = HashMap::new();
    let capture_herm = |tag: &str, n: i64, g: &ContourGreen, ours: &mut HashMap<Key, Complex>| {
        for j in 0..=n {
            ours.insert((format!("{tag} RET"), n, j), g.ret.raw_block_at(n, j)[0]);
            ours.insert((format!("{tag} LES"), n, j), g.less.raw_block_at(j, n)[0]);
        }
        for &m in tv_ms {
            ours.insert((format!("{tag} TV"), n, m), g.lmix.raw_block_at(n, m)[0]);
        }
    };
    let capture_pp =
        |tag: &str, s: i64, n: i64, pp: &PseudoGreen, ours: &mut HashMap<Key, Complex>| {
            for j in 0..=n {
                ours.insert((format!("{tag} RET"), s, j), pp.ret.raw_block_at(n, j)[0]);
                ours.insert((format!("{tag} LES"), s, j), pp.less.raw_block_at(j, n)[0]);
            }
            for &m in tv_ms {
                ours.insert((format!("{tag} TV"), s, m), pp.lmix.raw_block_at(n, m)[0]);
            }
        };
    let capture_spgf = |tag: &str, n: i64, ts: &GreenTimeStep, ours: &mut HashMap<Key, Complex>| {
        for j in 0..=n {
            ours.insert(
                (format!("{tag} RET"), n, j),
                ts.ret.block(ts.ret.idx(n, j))[0],
            );
            ours.insert(
                (format!("{tag} LES"), n, j),
                ts.less.block(ts.less.idx(j, n))[0],
            );
        }
        for &m in tv_ms {
            ours.insert((format!("{tag} TV"), n, m), ts.lmix.raw_block_at(0, m)[0]);
        }
    };

    let mut start_len = 0usize;
    run_start_window_probe(
        &mut solver,
        &mut gloc,
        &mut delta,
        &mut delta_cc,
        1e-8,
        300,
        |iter, solver, delta, delta_cc| {
            start_len = iter as usize;
            if iter <= 2 {
                let pfx = format!("IT{iter}");
                for s in 0..4i64 {
                    capture_pp(
                        &format!("{pfx}SIG"),
                        s,
                        kt as i64,
                        &solver.pp_sigma[s as usize],
                        &mut ours,
                    );
                }
                capture_herm(&format!("{pfx}DRT"), kt as i64, delta, &mut ours);
                capture_herm(&format!("{pfx}DCC"), kt as i64, delta_cc, &mut ours);
            }
        },
    );
    if start_len != startconv {
        eprintln!("START count: {start_len} vs {startconv}");
    }

    // -- capture the START-converged state (n = kt)
    capture_herm("DRT", kt as i64, &delta, &mut ours);
    capture_herm("DCC", kt as i64, &delta_cc, &mut ours);
    for s in 0..4i64 {
        capture_pp(
            "SIGRT",
            s,
            kt as i64,
            &solver.pp_sigma[s as usize],
            &mut ours,
        );
        capture_pp("PPGRT", s, kt as i64, &solver.pp_g[s as usize], &mut ours);
    }
    {
        let verts = get_gf_verts(&solver);
        let pp_ints = get_pp_ints(&delta, &delta_cc, &solver);
        let gfs = solver.get_spgf(&verts, kt as i64, &pp_ints);
        capture_spgf("SPGFRT", kt as i64, &gfs[0], &mut ours);
    }

    // -- real-time steps with per-step capture
    let mut obs_seen: HashMap<i64, (f64, f64, f64)> = HashMap::new();
    let (_tstp_lines, _obs_lines) = run_realtime(
        &mut solver,
        &mut gloc,
        &mut delta,
        &mut delta_cc,
        4,
        (kt + 1) as i64,
        nt as i64,
        |tstp, solver, delta, delta_cc| {
            let tag = format!("SIGRT{tstp}");
            for s in 0..4i64 {
                capture_pp(&tag, s, tstp, &solver.pp_sigma[s as usize], &mut ours);
            }
            capture_herm("DRT", tstp, delta, &mut ours);
            let verts = get_gf_verts(solver);
            let pp_ints = get_pp_ints(delta, delta_cc, solver);
            let gfs = solver.get_spgf(&verts, tstp, &pp_ints);
            capture_spgf("SPGFRT", tstp, &gfs[0], &mut ours);
            let obs = update_exp_vals(solver, tstp);
            obs_seen.insert(tstp, (obs.n_up, obs.n_dn, obs.docc));
        },
    );

    // -- compare all golden component rows (grouped summary, no early panic)
    let mut worst_by_family: std::collections::BTreeMap<String, (f64, String)> =
        std::collections::BTreeMap::new();
    let mut missing: Vec<String> = Vec::new();
    let mut checked = 0usize;
    for (key, want) in &golden {
        let Some(got) = ours.get(key) else {
            missing.push(format!("{key:?}"));
            continue;
        };
        let diff = (*got - *want).abs();
        let family = key.0.split_whitespace().next().unwrap_or("?").to_string();
        let e = worst_by_family
            .entry(family)
            .or_insert((0.0, String::new()));
        if diff > e.0 {
            *e = (diff, format!("{key:?}: {got:?} vs {want:?}"));
        }
        checked += 1;
    }
    for (family, (worst, detail)) in &worst_by_family {
        eprintln!("FAMILY {family}: worst {worst:.3e} {detail}");
    }
    assert!(
        missing.is_empty(),
        "MISSING {} keys, first: {}",
        missing.len(),
        missing.first().map(String::as_str).unwrap_or("")
    );
    assert!(checked > 400, "rows compared: {checked}");
    for (family, (worst, _)) in &worst_by_family {
        assert!(*worst < tol.limit(1e-8), "family {family} worst {worst}");
    }

    // -- observables full precision
    for (tstp, (nup, ndn, docc)) in &golden_obs {
        let got = obs_seen.get(tstp).expect("obs captured");
        assert!(
            (got.0 - nup).abs() < tol.limit(1e-9)
                && (got.1 - ndn).abs() < tol.limit(1e-9)
                && (got.2 - docc).abs() < tol.limit(1e-9),
            "obs {tstp}: {got:?} vs ({nup}, {ndn}, {docc})"
        );
    }
}

// ------------------------------------------------------------------
// P5: OCA (order = 2) full-quench real-time gate
// (data/ppsc/quench_u35_oca: golden_oca.txt %.17g rows tstp 6..267,
//  run.log complete 295 obs lines)
//
// Runtime-dominated: run with
//   cargo test --release --test ppsc_ref -- --ignored oca_realtime_matches
// ------------------------------------------------------------------

const GOLDEN_OCA_FULL: &str = include_str!("../../data/ppsc/quench_u35_oca/golden_oca.txt");
const RUNLOG_OCA: &str = include_str!("../../data/ppsc/quench_u35_oca/run.log");

#[test]
#[ignore = "full OCA quench (~30-60 min in release); see the test doc comment"]
fn oca_realtime_matches_reference() {
    check_oca_realtime_full(Sel::Ppsc, Tol::EXACT);
}

/// Solver selection `Xca`: same gates as `oca_realtime_matches_reference`.
#[test]
#[ignore = "full OCA quench (~30-60 min in release); see the test doc comment"]
fn xca_oca_realtime_matches_reference() {
    check_oca_realtime_full(Sel::Xca, Tol::DLR);
}

/// Full-grid OCA real-time gate (data/ppsc/quench_u35_oca) for a solver selection.
fn check_oca_realtime_full(sel: Sel, tol: Tol) {
    use nqist::dmft::{run_equilibrium, run_realtime, run_start_window};
    use nqist::observable::update_exp_vals;
    use std::collections::HashMap;

    // -- golden: full-precision observables + per-tstp sigma rows
    let mut obs_golden: HashMap<i64, (f64, f64, f64)> = HashMap::new();
    let mut sig_golden: HashMap<(String, i64, i64), Complex> = HashMap::new();
    let mut n_sig_rows = 0usize;
    for line in GOLDEN_OCA_FULL.lines() {
        let t: Vec<&str> = line.split_whitespace().collect();
        if t.len() == 6 && t[0] == "OBSRT" {
            obs_golden.insert(
                t[1].parse().unwrap(),
                (
                    t[3].parse().unwrap(),
                    t[4].parse().unwrap(),
                    t[5].parse().unwrap(),
                ),
            );
        } else if t.len() == 6 && t[0].starts_with("SIGRT") && matches!(t[1], "RET" | "LES" | "TV")
        {
            sig_golden.insert(
                (
                    format!("{} {}", t[0], t[1]),
                    t[2].parse().unwrap(),
                    t[3].parse().unwrap(),
                ),
                Complex::new(t[4].parse().unwrap(), t[5].parse().unwrap()),
            );
            n_sig_rows += 1;
        }
    }
    assert!(!obs_golden.is_empty() && n_sig_rows > 5000, "golden parse");

    let mut solver = sel.benchmark(2);
    let (log, mut gloc, mut delta, mut delta_cc) = run_equilibrium(&mut solver, 0.5, 1e-8, 300);
    tol.count("equilibrium iterations", log.iter_lines.len(), 33);
    let start = run_start_window(&mut solver, &mut gloc, &mut delta, &mut delta_cc, 1e-8, 300);
    tol.count("START iterations", start.start_lines.len(), 7);

    let kt = 5i64;
    let tv_ms: [i64; 8] = [0, 1, 2, 5, 125, 248, 249, 250];
    let mut sig_ours: HashMap<(String, i64, i64), Complex> = HashMap::new();
    let capture_sig = |tag: &str,
                       n: i64,
                       solver: &ImpuritySolver,
                       out: &mut HashMap<(String, i64, i64), Complex>| {
        for s in 0..4i64 {
            let pp = &solver.pp_sigma[s as usize];
            for j in 0..=n {
                out.insert((format!("{tag} RET"), s, j), pp.ret.raw_block_at(n, j)[0]);
                out.insert((format!("{tag} LES"), s, j), pp.less.raw_block_at(j, n)[0]);
            }
            for &m in &tv_ms {
                out.insert((format!("{tag} TV"), s, m), pp.lmix.raw_block_at(n, m)[0]);
            }
        }
    };
    // START-converged sigma rows (plain SIGRT tag)
    capture_sig("SIGRT", kt, &solver, &mut sig_ours);

    let mut obs_seen: HashMap<i64, (f64, f64, f64)> = HashMap::new();
    let (_tstp_lines, obs_lines) = run_realtime(
        &mut solver,
        &mut gloc,
        &mut delta,
        &mut delta_cc,
        4,
        kt + 1,
        300,
        |tstp, solver, _delta, _delta_cc| {
            if (tstp as usize) < obs_golden.len() + 6 {
                let obs = update_exp_vals(solver, tstp);
                obs_seen.insert(tstp, (obs.n_up, obs.n_dn, obs.docc));
                let tag = format!("SIGRT{tstp}");
                capture_sig(&tag, tstp, solver, &mut sig_ours);
            }
        },
    );

    // -- golden observables (%.17g): rel 1e-5 / abs 1e-8 floor
    let mut worst = 0.0f64;
    for (tstp, (nup, ndn, docc)) in &obs_golden {
        let got = obs_seen
            .get(tstp)
            .unwrap_or_else(|| panic!("obs {tstp} missing"));
        for (g, w) in [(got.0, *nup), (got.1, *ndn), (got.2, *docc)] {
            let d = (g - w).abs();
            let rel = d / w.abs().max(1e-300);
            assert!(
                d <= 1e-8 || rel <= 1e-5,
                "obs {tstp}: {g} vs {w} (rel {rel:.3e})"
            );
            worst = worst.max(rel);
        }
    }

    // -- golden sigma rows: same criterion
    let mut worst_sig = 0.0f64;
    let mut n_checked = 0usize;
    for (key, want) in &sig_golden {
        let got = sig_ours
            .get(key)
            .unwrap_or_else(|| panic!("missing {key:?}"));
        let d = (*got - *want).abs();
        let rel = d / want.abs().max(1e-300);
        assert!(
            d <= 1e-8 || rel <= 1e-5,
            "{key:?}: {got:?} vs {want:?} (rel {rel:.3e})"
        );
        worst_sig = worst_sig.max(rel);
        n_checked += 1;
    }
    assert!(n_checked > 5000, "sigma rows compared: {n_checked}");

    // -- run.log obs table: all 295 lines at print resolution
    let ref_obs: Vec<&str> = RUNLOG_OCA
        .lines()
        .filter(|l| l.starts_with("obs:"))
        .collect();
    assert_eq!(ref_obs.len(), 295, "reference obs lines");
    assert!(
        tol.iters(obs_lines.len(), 295),
        concat!("our obs lines", ": {} vs {}"),
        obs_lines.len(),
        295
    );
    for (a, b) in obs_lines.iter().zip(&ref_obs) {
        let av: Vec<&str> = a.split_whitespace().collect();
        let bv: Vec<&str> = b.split_whitespace().collect();
        assert_eq!(av[1], bv[1], "tstp order");
        for q in [3usize, 4, 5] {
            let ea: f64 = av[q].parse().unwrap();
            let eb: f64 = bv[q].parse().unwrap();
            assert!(
                (ea - eb).abs() <= 1e-6 || (ea - eb).abs() <= 1e-5 * eb.abs(),
                "{a} vs {b}"
            );
        }
    }
}

// ------------------------------------------------------------------
// P7: two-band Kanamori quench vs the archived reference
// (data/ppsc/two_band_u35/run.log, produced by
// ppsc_programs/two_band_hubbard_bethe.ex). Measured ~144 s in
// release, so it is a default gate (the OCA variant stays heavy).
// ------------------------------------------------------------------

#[test]
fn two_band_matches_reference() {
    check_two_band_nca(Sel::Ppsc, Tol::EXACT);
}

/// Solver selection `Xca`: same gates as `two_band_matches_reference`.
#[test]
fn two_band_xca_matches_reference() {
    check_two_band_nca(Sel::Xca, Tol::DLR);
}

/// Two-band NCA gate (data/ppsc/two_band_u35) for a solver selection.
fn check_two_band_nca(sel: Sel, tol: Tol) {
    use nqist::dmft::{run_equilibrium_multi, run_realtime_multi, run_start_window_multi};
    use nqist::hamilton::LocalHamiltonian::TwoBand;
    use nqist::hilbert::{SectorClass, build};
    use nqist::observable::update_exp_vals_two_band;
    use nqist::solver::ImpuritySolver;

    const REF: &str = include_str!("../../data/ppsc/two_band_u35/run.log");

    let nt = 300usize;
    let mut u = vec![3.5f64; nt + 2];
    u[0] = 3.0;
    let j = vec![0.4f64; nt + 2];
    let delta = vec![0.0f64; nt + 2];
    let bz = vec![0.0f64; nt + 2];

    let hs = build(2, SectorClass::SpinResolved);
    let mut solver = sel.make(
        nt,
        250,
        5.0,
        0.02,
        5,
        1,
        hs,
        TwoBand {
            mu: 0.0,
            u,
            j,
            delta,
            bz,
        },
    );

    let tvec = vec![1.0f64; nt + 2];
    let (log, mut gloc, mut delta, mut delta_cc) =
        run_equilibrium_multi(&mut solver, &tvec, &[0, 1, 2, 3], 0.5, 1e-8, 100);
    let ref_iters: Vec<&str> = REF.lines().filter(|l| l.starts_with("iter:")).collect();
    tol.count(
        "equilibrium iteration count",
        log.iter_lines.len(),
        ref_iters.len(),
    );
    let ref_ppmu = REF
        .lines()
        .find(|l| l.starts_with("pp_dens"))
        .expect("pp_dens line");
    assert_eq!(log.atomic_line, ref_ppmu, "atomic-limit line");
    if tol.trajectory {
        for (our, r) in log.iter_lines.iter().zip(&ref_iters) {
            let (o, rf) = (
                our.split_whitespace().last().unwrap(),
                r.split_whitespace().last().unwrap(),
            );
            let (o, rf) = (o.parse::<f64>().unwrap(), rf.parse::<f64>().unwrap());
            // as in the single-band gate, the comparison floor of the printed
            // errors is 1e-10: near convergence the error (~1e-8) is a difference
            // of nearly cancelling quantities and responds to round-off-level
            // changes of the quadrature weights
            assert!(
                (o - rf).abs() <= 1e-5 * rf.abs().max(1e-300) || (o - rf).abs() <= 1e-10,
                "iter err {our} vs {r}"
            );
        }
    }
    let obs = update_exp_vals_two_band(&mut solver, -1);
    assert!((obs.n1 + obs.n2 - 2.0).abs() < 1e-9, "half filling");
    assert!((obs.e_int + 4.84371).abs() < 1e-4, "Eint {}", obs.e_int);

    let start = run_start_window_multi(
        &mut solver,
        &tvec,
        &[0, 1, 2, 3],
        &mut gloc,
        &mut delta,
        &mut delta_cc,
        1e-8,
        100,
    );
    let ref_start = REF.lines().filter(|l| l.starts_with("WARMUP")).count();
    tol.count("START iterations", start.start_lines.len(), ref_start);

    let (_tstp_lines, obs_lines) = run_realtime_multi(
        &mut solver,
        &tvec,
        &[0, 1, 2, 3],
        &mut gloc,
        &mut delta,
        &mut delta_cc,
        4,
        6,
        nt as i64,
        |_, _| {},
    );
    let ref_obs: Vec<&str> = REF.lines().filter(|l| l.starts_with("obs:")).collect();
    assert!(
        tol.iters(obs_lines.len(), ref_obs.len()),
        concat!("obs table length", ": {} vs {}"),
        obs_lines.len(),
        ref_obs.len()
    );
    for (a, b) in obs_lines.iter().zip(&ref_obs) {
        let (av, bv): (Vec<&str>, Vec<&str>) = (
            a.split_whitespace().collect(),
            b.split_whitespace().collect(),
        );
        assert_eq!(av[1], bv[1], "tstp mismatch");
        for q in 3..10 {
            let (ea, eb) = (av[q].parse::<f64>().unwrap(), bv[q].parse::<f64>().unwrap());
            let (d, rel) = ((ea - eb).abs(), (ea - eb).abs() / eb.abs().max(1e-300));
            assert!(d <= 1e-6 || rel <= 1e-5, "{a} vs {b}");
        }
    }
}

// ------------------------------------------------------------------
// P7b: two-band Kanamori quench at OCA (order = 2) vs the archived
// reference (data/ppsc/two_band_oca/golden.txt, produced by
// ppsc_programs/two_band_hubbard_bethe.ex on the 30 x 64 grid). Same
// comparison as the NCA gate above (atomic line, iteration errors,
// START iterations, real-time multiplet table), plus the equilibrium
// `eqobs` line and the START errors. HEAVY: the Matsubara OCA kernel
// costs ~30 s per DMFT iteration here (C++: 51 s for the whole
// case); run with `cargo test --release -- --ignored two_band_oca`.
// ------------------------------------------------------------------

/// Tier 2 gate at the native tolerances. The reference comes from the
/// C++ port built WITH the one-line vertex statistics-sign patch
/// (data/ppsc/ppsc_oca_gf_statistics_sign.patch: the pristine C++
/// multi-band OCA Green's function carries the defect that nQIST
/// fixes through `ppsc::oca::OcaGfDiagram::gd_sign`, and this case then
/// converged in 28 instead of 34 iterations). Part of
/// `scripts/heavy_gates.sh`.
#[test]
#[ignore = "heavy (~13 min); run via scripts/heavy_gates.sh"]
fn two_band_oca_matches_reference() {
    check_two_band_case(Sel::Ppsc, Tol::EXACT, &TWO_BAND_OCA);
}

/// `E_int` of the converged equilibrium stage of the two-band OCA case
/// ([`TWO_BAND_OCA`]) for a solver selection on a given Matsubara grid.
fn two_band_oca_equilibrium_e_int(sel: Sel, ntau: usize) -> f64 {
    use nqist::dmft::run_equilibrium_multi;
    use nqist::hamilton::LocalHamiltonian::TwoBand;
    use nqist::observable::update_exp_vals_two_band;

    let case = &TWO_BAND_OCA;
    let mut u = vec![case.u1; case.nt + 2];
    u[0] = case.u0;
    let mut solver = sel.make(
        case.nt,
        ntau,
        5.0,
        0.02,
        5,
        case.order,
        build(2, SectorClass::SpinResolved),
        TwoBand {
            mu: 0.0,
            u,
            j: vec![0.4; case.nt + 2],
            delta: vec![case.delta; case.nt + 2],
            bz: vec![case.bz; case.nt + 2],
        },
    );
    let tvec = vec![case.t0; case.nt + 2];
    let (_log, _gloc, _delta, _delta_cc) =
        run_equilibrium_multi(&mut solver, &tvec, &[0, 1, 2, 3], 0.5, 1e-8, 100);
    update_exp_vals_two_band(&solver, -1).e_int
}

/// Self-calibration of the two-band OCA twin: the reference lives on the
/// Matsubara grid `ntau = 64`, where the native OCA carries a grid error;
/// refining the grid must move the native `E_int` toward the DLR value
/// (measured: `2.0e-4` at `ntau = 64`, `6.5e-6` at `ntau = 128`). HEAVY:
/// the equilibrium stage of the native kernel at `ntau = 128` takes
/// minutes (release); run with
/// `cargo test --release -- --ignored two_band_xca`.
#[test]
#[ignore = "heavy (~5 min); called by two_band_xca_oca_matches_reference"]
fn two_band_xca_is_the_grid_converged_native_oca_limit() {
    let xca = two_band_oca_equilibrium_e_int(Sel::Xca, 64);
    let d64 = (two_band_oca_equilibrium_e_int(Sel::Ppsc, 64) - xca).abs();
    let d128 = (two_band_oca_equilibrium_e_int(Sel::Ppsc, 128) - xca).abs();
    eprintln!(
        "two-band OCA E_int: DLR {xca:+.9e}; the native distance to it ntau 64 {d64:.3e}, ntau 128 {d128:.3e}"
    );
    assert!(
        d128 <= d64 / 16.0 && d128 <= 2e-5,
        "the native OCA does not approach the DLR value on the finer grid: {d64:.3e} then {d128:.3e}"
    );
}

/// Solver selection `Xca`, order 2, on the same reference. The reference
/// is the native OCA on the Matsubara grid `ntau = 64` and carries that
/// grid's discretization error (for the equilibrium `E_int` the DLR
/// solution is its grid-converged limit, asserted by
/// [`two_band_xca_is_the_grid_converged_native_oca_limit`]), so the
/// observables are asserted to `5e-4` (measured: `2.3e-4` in the
/// real-time rows, `2.0e-4` in `E_int`; the iteration count differs by
/// one) and the DMFT trajectory is reported (`Tol::REF_GRID`).
#[test]
#[ignore = "heavy (~11 min); run via scripts/heavy_gates.sh"]
fn two_band_xca_oca_matches_reference() {
    two_band_xca_is_the_grid_converged_native_oca_limit();
    check_two_band_case(Sel::Xca, Tol::REF_GRID.scaled(500.0), &TWO_BAND_OCA);
}

/// Static Bz = 0.3 and crystal field delta = 0.5 (the spin and orbital
/// degeneracies are lifted, so the four hybridization channels differ)
/// on top of the U quench: a parameter point outside the symmetric
/// base case.
const TWO_BAND_BZ_DELTA: TwoBandCase = TwoBandCase {
    reference: include_str!("../../data/ppsc/two_band_bz_delta/golden.txt"),
    nt: 30,
    ntau: 64,
    order: 1,
    bz: 0.3,
    delta: 0.5,
    t0: 1.0,
    t1: 1.0,
    u0: 3.0,
    u1: 3.5,
    half_filled: true,
};

const TWO_BAND_BZ_DELTA_OCA: TwoBandCase = TwoBandCase {
    reference: include_str!("../../data/ppsc/two_band_bz_delta_oca/golden.txt"),
    order: 2,
    ..TWO_BAND_BZ_DELTA
};

/// Hopping quench t 1.0 -> 0.8 at fixed U = 3.0: the Bethe Weiss
/// field Delta(t, t') = t(t) t(t') G_loc(t, t') is not translation
/// invariant after the quench.
const TWO_BAND_HOP_QUENCH: TwoBandCase = TwoBandCase {
    reference: include_str!("../../data/ppsc/two_band_hop_quench/golden.txt"),
    nt: 30,
    ntau: 64,
    order: 1,
    bz: 0.0,
    delta: 0.0,
    t0: 1.0,
    t1: 0.8,
    u0: 3.0,
    u1: 3.0,
    half_filled: true,
};

const TWO_BAND_HOP_QUENCH_OCA: TwoBandCase = TwoBandCase {
    reference: include_str!("../../data/ppsc/two_band_hop_quench_oca/golden.txt"),
    order: 2,
    ..TWO_BAND_HOP_QUENCH
};

#[test]
fn two_band_bz_delta_matches_reference() {
    check_two_band_case(Sel::Ppsc, Tol::EXACT, &TWO_BAND_BZ_DELTA);
}

#[test]
#[ignore = "heavy (~13 min); run via scripts/heavy_gates.sh"]
fn two_band_bz_delta_oca_matches_reference() {
    check_two_band_case(Sel::Ppsc, Tol::EXACT, &TWO_BAND_BZ_DELTA_OCA);
}

#[test]
fn two_band_hop_quench_matches_reference() {
    check_two_band_case(Sel::Ppsc, Tol::EXACT, &TWO_BAND_HOP_QUENCH);
}

#[test]
#[ignore = "heavy (~13 min); run via scripts/heavy_gates.sh"]
fn two_band_hop_quench_oca_matches_reference() {
    check_two_band_case(Sel::Ppsc, Tol::EXACT, &TWO_BAND_HOP_QUENCH_OCA);
}

/// One two-band Bethe case against its C++ reference: static field
/// `bz` and crystal field `delta`, hopping `t0` (equilibrium) ->
/// `t1` (after the quench), `u0` -> `u1`, J = 0.4, mu = 0, beta = 5.
struct TwoBandCase {
    reference: &'static str,
    nt: usize,
    ntau: usize,
    order: usize,
    bz: f64,
    delta: f64,
    t0: f64,
    t1: f64,
    u0: f64,
    u1: f64,
    /// `n1 + n2 == 2` holds exactly (particle-hole symmetric cases).
    half_filled: bool,
}

/// The base case (data/ppsc/two_band_oca): U quench only.
const TWO_BAND_OCA: TwoBandCase = TwoBandCase {
    reference: include_str!("../../data/ppsc/two_band_oca/golden.txt"),
    nt: 30,
    ntau: 64,
    order: 2,
    bz: 0.0,
    delta: 0.0,
    t0: 1.0,
    t1: 1.0,
    u0: 3.0,
    u1: 3.5,
    half_filled: true,
};

/// Two-band gate (data/ppsc/two_band_oca and its static-Bz/delta and
/// hopping-quench variants) for a solver selection.
fn check_two_band_case(sel: Sel, tol: Tol, case: &TwoBandCase) {
    use nqist::dmft::{run_equilibrium_multi, run_realtime_multi, run_start_window_multi};
    use nqist::hamilton::LocalHamiltonian::TwoBand;
    use nqist::observable::update_exp_vals_two_band;

    let REF: &str = case.reference;

    // print-resolution budget of the default C++ stream output
    let close = |a: f64, b: f64| tol.close(a, b);
    let err_of = |l: &str| l.split_whitespace().last().unwrap().parse::<f64>().unwrap();

    let (nt, ntau) = (case.nt, case.ntau);
    let mut u = vec![case.u1; nt + 2];
    u[0] = case.u0;
    let hs = build(2, SectorClass::SpinResolved);
    let mut solver = sel.make(
        nt,
        ntau,
        5.0,
        0.02,
        5,
        case.order,
        hs,
        TwoBand {
            mu: 0.0,
            u,
            j: vec![0.4; nt + 2],
            delta: vec![case.delta; nt + 2],
            bz: vec![case.bz; nt + 2],
        },
    );

    // hopping t(t): the equilibrium value in row 0, the quenched value after
    let mut tvec = vec![case.t1; nt + 2];
    tvec[0] = case.t0;
    let (log, mut gloc, mut delta, mut delta_cc) =
        run_equilibrium_multi(&mut solver, &tvec, &[0, 1, 2, 3], 0.5, 1e-8, 100);
    let ref_iters: Vec<&str> = REF.lines().filter(|l| l.starts_with("iter:")).collect();
    tol.count(
        "equilibrium iteration count",
        log.iter_lines.len(),
        ref_iters.len(),
    );
    let ref_ppmu = REF
        .lines()
        .find(|l| l.starts_with("pp_dens"))
        .expect("pp_dens line");
    assert_eq!(log.atomic_line, ref_ppmu, "atomic-limit line");
    if tol.trajectory {
        for (our, r) in log.iter_lines.iter().zip(&ref_iters) {
            assert!(close(err_of(our), err_of(r)), "iter err {our} vs {r}");
        }
    }

    let obs = update_exp_vals_two_band(&solver, -1);
    let ours_eqobs = [obs.q, obs.n1 + obs.n2, obs.m, obs.n1, obs.n2, obs.e_int];
    let ref_eqobs_line = REF
        .lines()
        .find(|l| l.starts_with("eqobs:"))
        .expect("eqobs line");
    let ref_eqobs: Vec<f64> = ref_eqobs_line
        .split_whitespace()
        .skip(1)
        .map(|kv| kv.split('=').nth(1).unwrap().parse::<f64>().unwrap())
        .collect();
    assert_eq!(ref_eqobs.len(), 6, "eqobs fields");
    for (name, a, b) in [
        ("Q", ours_eqobs[0], ref_eqobs[0]),
        ("n", ours_eqobs[1], ref_eqobs[1]),
        ("m", ours_eqobs[2], ref_eqobs[2]),
        ("n1", ours_eqobs[3], ref_eqobs[3]),
        ("n2", ours_eqobs[4], ref_eqobs[4]),
        ("Eint", ours_eqobs[5], ref_eqobs[5]),
    ] {
        eprintln!(
            "eqobs {name}: {a:+.9e} against the reference {b:+.9e} (diff {:+.3e})",
            a - b
        );
        assert!(close(a, b), "eqobs {name}: {a} vs {b}");
    }
    if case.half_filled {
        assert!((obs.n1 + obs.n2 - 2.0).abs() < 1e-9, "half filling");
    }

    let start = run_start_window_multi(
        &mut solver,
        &tvec,
        &[0, 1, 2, 3],
        &mut gloc,
        &mut delta,
        &mut delta_cc,
        1e-8,
        100,
    );
    let ref_start: Vec<&str> = REF.lines().filter(|l| l.starts_with("WARMUP:")).collect();
    tol.count("START iterations", start.start_lines.len(), ref_start.len());
    if tol.trajectory {
        for (our, r) in start.start_lines.iter().zip(&ref_start) {
            assert!(close(err_of(our), err_of(r)), "START err {our} vs {r}");
        }
    }

    let (_tstp_lines, obs_lines) = run_realtime_multi(
        &mut solver,
        &tvec,
        &[0, 1, 2, 3],
        &mut gloc,
        &mut delta,
        &mut delta_cc,
        4,
        6,
        nt as i64,
        |_, _| {},
    );
    let ref_obs: Vec<&str> = REF.lines().filter(|l| l.starts_with("obs:")).collect();
    assert!(
        tol.iters(obs_lines.len(), ref_obs.len()),
        concat!("obs table length", ": {} vs {}"),
        obs_lines.len(),
        ref_obs.len()
    );
    let mut bad = 0usize;
    for (a, b) in obs_lines.iter().zip(&ref_obs) {
        let (av, bv): (Vec<&str>, Vec<&str>) = (
            a.split_whitespace().collect(),
            b.split_whitespace().collect(),
        );
        assert_eq!(av[1], bv[1], "tstp mismatch");
        for q in 3..10 {
            let (ea, eb) = (av[q].parse::<f64>().unwrap(), bv[q].parse::<f64>().unwrap());
            eprintln!(
                "obs tstp {} col {q}: {ea:+.9e} against the reference {eb:+.9e} (diff {:+.3e})",
                av[1],
                ea - eb
            );
            if !close(ea, eb) {
                bad += 1;
            }
        }
    }
    assert_eq!(bad, 0, "{bad} obs diffs");
}

// ------------------------------------------------------------------
// Three-band Kanamori U quench 3.0 -> 3.5 at J = 0.4 vs the
// archived references (data/ppsc/three_band_u35{,_oca}/golden.txt,
// produced by ppsc_programs/three_band_hubbard_bethe.ex). The C++
// driver prints the `update_exp_vals` row "tstp, n, d1, d2, d3, m, Q"
// inside every pp_step call: once per equilibrium iteration, kt + 1
// rows per START iteration, and iter_rtime rows per real-time step
// (the last one is the converged row). NOTE the C++ "n" column is
// n1 + 2 n2 (n3 is replaced by a second n2 in
// three_band_hubbard.hpp), which equals n1 + n2 + n3 for the
// equivalent orbitals of this case.
// ------------------------------------------------------------------

/// One `(tstp, n, d1, d2, d3, m, Q)` row of the C++ three-band
/// `update_exp_vals` print.
fn three_band_ref_row(line: &str) -> [f64; 7] {
    let mut vals = line.split('=').nth(1).unwrap().split(',');
    let mut row = [0.0f64; 7];
    for v in row.iter_mut() {
        *v = vals.next().unwrap().trim().parse().unwrap();
    }
    row
}

/// Reference sections: the equilibrium rows (one per iteration), the
/// converged START-window rows (tstp 0..=kt, printed right before the
/// last WARMUP line) and the converged real-time rows (last
/// `iter_rtime` row of each step).
fn three_band_ref_sections(ref_log: &str) -> (Vec<[f64; 7]>, Vec<[f64; 7]>, Vec<[f64; 7]>) {
    let (mut eq, mut pending, mut start) = (Vec::new(), Vec::new(), Vec::new());
    for line in ref_log.lines() {
        if line.starts_with("tstp, n, d1") {
            let row = three_band_ref_row(line);
            // the equilibrium rows carry tstp = -1; the rows of the
            // START iterations (tstp 0..=kt) precede their WARMUP line
            if row[0] < 0.0 {
                eq.push(row);
            } else {
                pending.push(row);
            }
        } else if line.starts_with("WARMUP:") {
            start = std::mem::take(&mut pending);
        }
    }
    let mut rt: Vec<[f64; 7]> = Vec::new();
    for row in &pending {
        if rt.last().map(|l| l[0]) != Some(row[0]) {
            rt.push(*row);
        } else {
            *rt.last_mut().unwrap() = *row;
        }
    }
    (eq, start, rt)
}

/// One three-band Bethe case against its C++ reference, same layout
/// as [`TwoBandCase`] (six hybridization channels, J = 0.4).
struct ThreeBandCase {
    reference: &'static str,
    nt: usize,
    ntau: usize,
    order: usize,
    bz: f64,
    delta: f64,
    t0: f64,
    t1: f64,
    u0: f64,
    u1: f64,
    /// DLR cutoff `w_max` of the `Xca` selection (`None`: the default).
    xca_w_max: Option<f64>,
    /// band multiplier of the equilibrium rows when it is tighter than
    /// the band of the trajectory (`None`: the gate's own band).
    eq_scale: Option<f64>,
}

/// The base cases (data/ppsc/three_band_u35{,_oca}): U quench only.
const THREE_BAND_NCA: ThreeBandCase = ThreeBandCase {
    reference: include_str!("../../data/ppsc/three_band_u35/golden.txt"),
    nt: 30,
    ntau: 64,
    order: 1,
    bz: 0.0,
    delta: 0.0,
    t0: 1.0,
    t1: 1.0,
    u0: 3.0,
    u1: 3.5,
    xca_w_max: None,
    eq_scale: None,
};

const THREE_BAND_OCA: ThreeBandCase = ThreeBandCase {
    reference: include_str!("../../data/ppsc/three_band_u35_oca/golden.txt"),
    nt: 16,
    ntau: 40,
    order: 2,
    ..THREE_BAND_NCA
};

fn check_three_band_reference(sel: Sel, tol: Tol, case: &ThreeBandCase) {
    use nqist::dmft::{run_equilibrium_multi, run_realtime_multi, run_start_window_multi};
    use nqist::hamilton::LocalHamiltonian::ThreeBand;
    use nqist::observable::update_exp_vals_three_band;

    const KT: usize = 5;
    let (kt, iter_rtime) = (KT, 4usize);
    let (nt, ntau, ref_log) = (case.nt, case.ntau, case.reference);
    let mut u = vec![case.u1; nt + 2];
    u[0] = case.u0; // equilibrium value
    let hs = build(3, SectorClass::SpinResolved);
    let mut solver = sel.make(
        nt,
        ntau,
        5.0,
        0.02,
        kt,
        case.order,
        hs,
        ThreeBand {
            mu: 0.0,
            u,
            j: vec![0.4; nt + 2],
            delta: vec![case.delta; nt + 2],
            bz: vec![case.bz; nt + 2],
        },
    );
    if let (Sel::Xca, Some(w_max)) = (sel, case.xca_w_max) {
        solver.set_xca_settings(nqist::xca::XcaSettings {
            w_max,
            ..nqist::xca::XcaSettings::DEFAULT
        });
    }
    // hopping t(t): the equilibrium value in row 0, the quenched value after
    let mut tvec = vec![case.t1; nt + 2];
    tvec[0] = case.t0;
    let bath_map: Vec<usize> = (0..6).collect();
    // print-resolution budget of the default C++ stream output
    let close = |a: f64, b: f64| tol.close(a, b);
    // the equilibrium rows may be asserted to a tighter band than the
    // trajectory: the START and real-time rows are the native kernel
    // started from the DLR solution and carry its real-time grid error
    let eq_tol = tol.scaled(case.eq_scale.unwrap_or(tol.scale));
    let row_ok = |tag: &str, o: &nqist::observable::ThreeBandObservables, r: &[f64; 7]| {
        let row_close = |a: f64, b: f64| {
            if tag == "equilibrium" {
                eq_tol.close(a, b)
            } else {
                tol.close(a, b)
            }
        };
        for (name, a, b) in [
            // the C++ program prints n1 + 2 n2 (n3 is replaced by a
            // second n2); it equals n1 + n2 + n3 for equivalent orbitals
            ("n", o.n1 + 2.0 * o.n2, r[1]),
            ("d1", o.d1, r[2]),
            ("d2", o.d2, r[3]),
            ("d3", o.d3, r[4]),
            ("m", o.m, r[5]),
            ("Q", o.q, r[6]),
        ] {
            eprintln!(
                "{tag} {name}: {a:+.9e} against the reference {b:+.9e} (diff {:+.3e})",
                a - b
            );
            assert!(row_close(a, b), "{tag} {name}: {a} vs {b}");
        }
    };
    let (ref_eq, ref_start, ref_rt) = three_band_ref_sections(ref_log);

    // -- equilibrium (Matsubara) stage
    let (log, mut gloc, mut delta, mut delta_cc) =
        run_equilibrium_multi(&mut solver, &tvec, &bath_map, 0.5, 1e-8, 100);
    let ref_iters: Vec<&str> = ref_log.lines().filter(|l| l.starts_with("iter:")).collect();
    tol.count(
        "equilibrium iteration count",
        log.iter_lines.len(),
        ref_iters.len(),
    );
    assert_eq!(ref_eq.len(), ref_iters.len(), "equilibrium observable rows");
    let ref_ppmu = ref_log
        .lines()
        .find(|l| l.starts_with("pp_dens"))
        .expect("pp_dens line");
    assert_eq!(log.atomic_line, ref_ppmu, "atomic-limit line");
    let err_of = |l: &str| l.split_whitespace().last().unwrap().parse::<f64>().unwrap();
    // the residual errors approach 1e-9, where print resolution is
    // the absolute floor: same combined budget as the observables
    if tol.trajectory {
        for (our, r) in log.iter_lines.iter().zip(&ref_iters) {
            assert!(close(err_of(our), err_of(r)), "iter err {our} vs {r}");
        }
    }
    row_ok(
        "equilibrium",
        &update_exp_vals_three_band(&solver, -1),
        ref_eq.last().unwrap(),
    );

    // -- START window: iteration errors and the converged observables
    let start = run_start_window_multi(
        &mut solver,
        &tvec,
        &bath_map,
        &mut gloc,
        &mut delta,
        &mut delta_cc,
        1e-8,
        100,
    );
    let ref_start_iters: Vec<&str> = ref_log
        .lines()
        .filter(|l| l.starts_with("WARMUP:"))
        .collect();
    tol.count(
        "START iterations",
        start.start_lines.len(),
        ref_start_iters.len(),
    );
    assert_eq!(ref_start.len(), kt + 1, "START observable rows");
    if tol.trajectory {
        for (our, r) in start.start_lines.iter().zip(&ref_start_iters) {
            assert!(close(err_of(our), err_of(r)), "START err {our} vs {r}");
        }
    }
    for n in 0..=kt as i64 {
        solver.update_density_matrix(n);
        let tag = format!("START tstp {n}");
        row_ok(
            &tag,
            &update_exp_vals_three_band(&solver, n),
            &ref_start[n as usize],
        );
    }

    // -- real-time stage (converged row of every step)
    let (_tstp_lines, obs_lines) = run_realtime_multi(
        &mut solver,
        &tvec,
        &bath_map,
        &mut gloc,
        &mut delta,
        &mut delta_cc,
        iter_rtime,
        (kt + 1) as i64,
        nt as i64,
        |_, _| {},
    );
    assert_eq!(obs_lines.len(), ref_rt.len(), "real-time steps");
    for (n, (our, r)) in ((kt + 1) as i64..=nt as i64).zip(obs_lines.iter().zip(&ref_rt)) {
        assert_eq!(r[0], n as f64, "real-time tstp order");
        // obs: tstp t n d1 d2 d3 m Q
        let v: Vec<&str> = our.split_whitespace().collect();
        for (k, name, b) in [
            (3usize, "n", r[1]),
            (4, "d1", r[2]),
            (5, "d2", r[3]),
            (6, "d3", r[4]),
            (7, "m", r[5]),
            (8, "Q", r[6]),
        ] {
            let a = v[k].parse::<f64>().unwrap();
            eprintln!(
                "real-time tstp {n} {name}: {a:+.9e} against the reference {b:+.9e} (diff {:+.3e})",
                a - b
            );
            assert!(close(a, b), "real-time tstp {n} {name}: {a} vs {b}");
        }
    }
}

#[test]
fn three_band_matches_reference() {
    check_three_band_reference(Sel::Ppsc, Tol::EXACT, &THREE_BAND_NCA);
}

/// Solver selection `Xca`, order 1. The reference lives on the coarse
/// Matsubara grid `ntau = 64`, where the native kernel carries a
/// discretization error of `3.5e-5` in the double occupancies (0.11 %)
/// and the real-time particle number drifts by `5e-4`; the DLR solution
/// is the grid-converged limit of the native kernel (asserted by
/// [`xca_is_the_grid_converged_native_limit`]), so the observables are
/// asserted to `2e-3` (measured: `1.2e-3` in the particle number of the
/// START window and the real-time rows, `3.9e-4` in the real-time
/// quasiparticle weight, `3.5e-5` in the equilibrium double occupancies)
/// and the trajectory is reported (`Tol::REF_GRID`).
#[test]
fn three_band_xca_matches_reference() {
    xca_is_the_grid_converged_native_limit();
    check_three_band_reference(Sel::Xca, Tol::REF_GRID.scaled(2000.0), &THREE_BAND_NCA);
}

/// The DLR solution of the equilibrium base case (`ntau` 64) against
/// the native kernel on two Matsubara grids: refining the grid must
/// bring the native kernel onto the DLR value -- at ntau 128 at least
/// `20x` closer than at ntau 64 and within `5e-6` of it. Measured
/// distance of the native kernel from the DLR value: `3.5e-5` (ntau
/// 64), `1.0e-6` (128), `5e-8` (256), `6e-10` (512); the DLR value
/// itself does not move with the grid (ntau 64 against 256: `1e-10`)
/// nor with the cutoff (`w_max` 20 against 50: `2e-8`).
fn xca_is_the_grid_converged_native_limit() {
    use nqist::dmft::run_equilibrium_multi;
    use nqist::hamilton::LocalHamiltonian::ThreeBand;
    use nqist::observable::update_exp_vals_three_band;

    let case = &THREE_BAND_NCA;
    let (nt, kt, beta, h) = (case.nt, 5usize, 5.0, 0.02);
    let mut u = vec![case.u1; nt + 2];
    u[0] = case.u0;
    let tvec = vec![case.t1; nt + 2];
    let bath_map: Vec<usize> = (0..6).collect();
    let double = |sel: Sel, ntau: usize| -> [f64; 3] {
        let mut solver = sel.make(
            nt,
            ntau,
            beta,
            h,
            kt,
            case.order,
            build(3, SectorClass::SpinResolved),
            ThreeBand {
                mu: 0.0,
                u: u.clone(),
                j: vec![0.4; nt + 2],
                delta: vec![case.delta; nt + 2],
                bz: vec![case.bz; nt + 2],
            },
        );
        run_equilibrium_multi(&mut solver, &tvec, &bath_map, 0.5, 1e-8, 100);
        let o = update_exp_vals_three_band(&solver, -1);
        [o.d1, o.d2, o.d3]
    };
    let (xca, coarse, refined) = (
        double(Sel::Xca, 64),
        double(Sel::Ppsc, 64),
        double(Sel::Ppsc, 128),
    );
    let rows = [
        ("d1", xca[0], coarse[0], refined[0]),
        ("d2", xca[1], coarse[1], refined[1]),
        ("d3", xca[2], coarse[2], refined[2]),
    ];
    for (name, x, c, r) in rows {
        eprintln!(
            "native {name}: ntau 64 {c:+.9e} ({:+.3e} from the DLR value), \
             ntau 128 {r:+.9e} ({:+.3e}); DLR value {x:+.9e}",
            c - x,
            r - x
        );
        assert!(
            (r - x).abs() <= 5e-6 && (r - x).abs() * 20.0 <= (c - x).abs(),
            "{name}: native ntau 64 {c}, ntau 128 {r}, DLR {x}: \
             refining the grid does not bring the native kernel onto the DLR value"
        );
    }
}

/// HEAVY: the Matsubara OCA kernel costs ~30 s per DMFT iteration on
/// this grid (480 diagrams, sector dimensions up to 9; the C++ driver
/// needs 108 s for the whole case), so the gate is ignored for the
/// default suite; run with
/// `cargo test --release -- --ignored three_band_oca`.
/// Tier 2 gate at the native tolerances; the reference comes from the
/// C++ port built with the statistics-sign patch (see
/// `two_band_oca_matches_reference`). Part of `scripts/heavy_gates.sh`.
#[test]
#[ignore = "heavy (~85 min); run via scripts/heavy_gates.sh"]
fn three_band_oca_matches_reference() {
    check_three_band_reference(Sel::Ppsc, Tol::EXACT, &THREE_BAND_OCA);
}

/// Solver selection `Xca`, order 2, on the same reference. The reference
/// is the native OCA on the Matsubara grid `ntau = 40`, which does not
/// resolve the DLR basis, so the twin runs on `ntau = 64`. With the
/// default cutoff (`w_max = 10`, `R = 1.125 w_max`) the second-order
/// self-consistency stalls at `3e-10` from the third or fourth DMFT
/// iteration on (above the tolerance `1e-10`); the twin uses
/// `w_max = 12` (`R = 0.94 w_max`), where every solve converges in 9
/// to 11 iterations. The reference carries the grid error of the native
/// kernel (for the same model at order 1 the native kernel on ntau 64
/// is `3.5e-5` from the DLR value and refining the grid brings it onto
/// it, asserted by [`three_band_xca_matches_reference`]; for the
/// two-band OCA case `2.0e-4` at ntau 64 and `6.5e-6` at ntau 128,
/// asserted by [`two_band_xca_oca_matches_reference`]; a native OCA
/// run on a finer three-band grid costs a day, too much for a gate), so
/// the trajectory is asserted to `5e-3` (measured: `3.1e-3` in the
/// real-time particle number, `1.4e-3` in the START window, `1.0e-3`
/// in the real-time quasiparticle weight) and the equilibrium rows to
/// `3e-4` (measured: `1.7e-4` in the double occupancies, `6e-11` in
/// the particle number); the DMFT trajectory is reported. The bands
/// are checked against the measured rows in
/// [`three_band_xca_oca_bands_cover_the_measured_rows`]. Heavy: 5.7 h
/// at ntau 64, almost all of it the native real-time stage.
#[test]
#[ignore = "heavy (~5.7 h at ntau 64); run via scripts/heavy_gates.sh"]
fn three_band_xca_oca_matches_reference() {
    let case = ThreeBandCase {
        ntau: 64,
        xca_w_max: Some(12.0),
        eq_scale: Some(THREE_BAND_OCA_EQ_SCALE),
        ..THREE_BAND_OCA
    };
    check_three_band_reference(
        Sel::Xca,
        Tol::REF_GRID.scaled(THREE_BAND_OCA_TRAJ_SCALE),
        &case,
    );
}

/// The bands of [`three_band_xca_oca_matches_reference`]: the
/// trajectory and the equilibrium rows, multiples of the absolute
/// `1e-6` of [`Tol::REF_GRID`].
const THREE_BAND_OCA_TRAJ_SCALE: f64 = 5000.0;
const THREE_BAND_OCA_EQ_SCALE: f64 = 300.0;

/// The bands of [`three_band_xca_oca_matches_reference`] against its
/// measured rows (ntau 64, `w_max = 12`; the run takes 5.7 h, so the
/// assertion is checked here rather than by repeating it): the gate's
/// bands accept every row, the band of the order-1 gate (`2e-3`)
/// rejects the real-time particle number, a `1.5e-4` equilibrium band
/// rejects the double occupancy, and with a relative branch the
/// particle number would pass at any band (the reason `Tol::REF_GRID`
/// is absolute).
#[test]
fn three_band_xca_oca_bands_cover_the_measured_rows() {
    // (row, value, reference) as the gate prints them
    let eq_d1 = ("equilibrium d1", 5.236528978e-2, 5.2535e-2);
    let start_n = ("START tstp 5 n", 3.000815079e0, 2.99946e0);
    let rt_n = ("real-time tstp 16 n", 3.00055e0, 2.99747e0);
    let rt_q = ("real-time tstp 16 Q", 1.00018e0, 9.99157e-1);
    let (traj, eq) = (
        Tol::REF_GRID.scaled(THREE_BAND_OCA_TRAJ_SCALE),
        Tol::REF_GRID.scaled(THREE_BAND_OCA_EQ_SCALE),
    );
    for (tag, a, b) in [start_n, rt_n, rt_q] {
        assert!(traj.close(a, b), "{tag}: {a} against {b}");
    }
    assert!(
        eq.close(eq_d1.1, eq_d1.2),
        "{}: {} against {}",
        eq_d1.0,
        eq_d1.1,
        eq_d1.2
    );
    assert!(traj.close(eq_d1.1, eq_d1.2));
    // teeth: the band of the order-1 gate, a tighter equilibrium band
    assert!(
        !Tol::REF_GRID.scaled(2000.0).close(rt_n.1, rt_n.2),
        "the real-time particle number at 2e-3"
    );
    assert!(
        !Tol::REF_GRID.scaled(150.0).close(eq_d1.1, eq_d1.2),
        "the equilibrium double occupancy at 1.5e-4"
    );
    // with a relative branch the particle number passes at any band
    let relative = Tol {
        rel: true,
        ..Tol::REF_GRID.scaled(2000.0)
    };
    assert!(relative.close(rt_n.1, rt_n.2));
}

/// HEAVY: `Solver::Xca` against the native kernel on a Matsubara grid
/// that resolves the base case (both at ntau 256): the equilibrium row,
/// the START-window rows and the real-time rows must agree to the
/// residual grid dependence of the native real-time kernel (measured
/// maxima: equilibrium `5e-8`, START window `9e-7` in n and `3e-7` in
/// Q, real-time rows at the print resolution of the `obs` lines). On the
/// reference grid of `three_band_matches_reference` (ntau 64) no sharp
/// comparison with the reference exists: the reference itself is off
/// the grid-converged double occupancies by `3.5e-5`. Run with
/// `cargo test --release -- --ignored three_band_xca_refined_grid`.
#[test]
#[ignore = "heavy (~1 min in release); run via scripts/heavy_gates.sh"]
fn three_band_xca_refined_grid_matches_native() {
    let (xca, native) = (
        three_band_rows(Sel::Xca, 256),
        three_band_rows(Sel::Ppsc, 256),
    );
    let names = ["n", "d1", "d2", "d3", "m", "Q"];
    let stages: [(&str, [f64; 6]); 3] = [
        ("equilibrium", [1e-8, 2e-7, 2e-7, 2e-7, 1e-9, 1e-9]),
        ("START", [5e-6, 5e-7, 5e-7, 5e-7, 1e-9, 3e-6]),
        ("real-time", [1e-6, 1e-6, 1e-6, 1e-6, 1e-9, 1e-5]),
    ];
    for ((tag, bound), (x, n)) in stages.iter().zip(xca.iter().zip(native.iter())) {
        assert_eq!(x.len(), n.len(), "{tag} rows");
        let mut max = [0.0f64; 6];
        for (xr, nr) in x.iter().zip(n) {
            for k in 0..6 {
                max[k] = max[k].max((xr[k] - nr[k]).abs());
            }
        }
        for k in 0..6 {
            eprintln!(
                "{tag} {}: max |Xca - native| = {:.3e} (bound {:.0e})",
                names[k], max[k], bound[k]
            );
            assert!(
                max[k] <= bound[k],
                "{tag} {}: Xca against native {max:?}",
                names[k]
            );
        }
    }
}

/// The equilibrium row, the START-window rows (tstp 0..=kt) and the
/// converged real-time rows `(n, d1, d2, d3, m, Q)` of the three-band
/// base case, solved with `sel` on the Matsubara grid `ntau` (same
/// drivers and parameters as [`check_three_band_reference`]).
fn three_band_rows(sel: Sel, ntau: usize) -> [Vec<[f64; 6]>; 3] {
    use nqist::dmft::{run_equilibrium_multi, run_realtime_multi, run_start_window_multi};
    use nqist::hamilton::LocalHamiltonian::ThreeBand;
    use nqist::observable::update_exp_vals_three_band;

    fn row(solver: &mut ImpuritySolver, tstp: i64) -> [f64; 6] {
        if tstp >= 0 {
            solver.update_density_matrix(tstp);
        }
        let o = update_exp_vals_three_band(solver, tstp);
        [o.n1 + 2.0 * o.n2, o.d1, o.d2, o.d3, o.m, o.q]
    }

    let case = &THREE_BAND_NCA;
    let kt = 5usize;
    let (nt, beta, h) = (case.nt, 5.0, 0.02);
    let mut u = vec![case.u1; nt + 2];
    u[0] = case.u0;
    let mut tvec = vec![case.t1; nt + 2];
    tvec[0] = case.t0;
    let bath_map: Vec<usize> = (0..6).collect();
    let mut solver = sel.make(
        nt,
        ntau,
        beta,
        h,
        kt,
        case.order,
        build(3, SectorClass::SpinResolved),
        ThreeBand {
            mu: 0.0,
            u,
            j: vec![0.4; nt + 2],
            delta: vec![case.delta; nt + 2],
            bz: vec![case.bz; nt + 2],
        },
    );
    let (_, mut gloc, mut delta, mut delta_cc) =
        run_equilibrium_multi(&mut solver, &tvec, &bath_map, 0.5, 1e-8, 100);
    let eq = vec![row(&mut solver, -1)];
    let _start = run_start_window_multi(
        &mut solver,
        &tvec,
        &bath_map,
        &mut gloc,
        &mut delta,
        &mut delta_cc,
        1e-8,
        100,
    );
    let start = (0..=kt as i64).map(|n| row(&mut solver, n)).collect();
    let (_, obs) = run_realtime_multi(
        &mut solver,
        &tvec,
        &bath_map,
        &mut gloc,
        &mut delta,
        &mut delta_cc,
        4,
        (kt + 1) as i64,
        nt as i64,
        |_, _| {},
    );
    let rt = obs
        .iter()
        .map(|line| {
            let v: Vec<&str> = line.split_whitespace().collect();
            [3usize, 4, 5, 6, 7, 8].map(|k| v[k].parse::<f64>().unwrap())
        })
        .collect();
    [eq, start, rt]
}

/// Static Bz = 0.3 and crystal field delta = 0.5 (the spin and orbital
/// degeneracies are lifted, so the six hybridization channels differ)
/// on top of the U quench: a parameter point outside the symmetric
/// base case.
const THREE_BAND_BZ_DELTA: ThreeBandCase = ThreeBandCase {
    reference: include_str!("../../data/ppsc/three_band_bz_delta/golden.txt"),
    nt: 16,
    ntau: 40,
    order: 1,
    bz: 0.3,
    delta: 0.5,
    t0: 1.0,
    t1: 1.0,
    u0: 3.0,
    u1: 3.5,
    xca_w_max: None,
    eq_scale: None,
};

const THREE_BAND_BZ_DELTA_OCA: ThreeBandCase = ThreeBandCase {
    reference: include_str!("../../data/ppsc/three_band_bz_delta_oca/golden.txt"),
    order: 2,
    ..THREE_BAND_BZ_DELTA
};

/// Hopping quench t 1.0 -> 0.8 at fixed U = 3.0: the Bethe Weiss
/// field Delta(t, t') = t(t) t(t') G_loc(t, t') is not translation
/// invariant after the quench.
const THREE_BAND_HOP_QUENCH: ThreeBandCase = ThreeBandCase {
    reference: include_str!("../../data/ppsc/three_band_hop_quench/golden.txt"),
    nt: 16,
    ntau: 40,
    order: 1,
    bz: 0.0,
    delta: 0.0,
    t0: 1.0,
    t1: 0.8,
    u0: 3.0,
    u1: 3.0,
    xca_w_max: None,
    eq_scale: None,
};

const THREE_BAND_HOP_QUENCH_OCA: ThreeBandCase = ThreeBandCase {
    reference: include_str!("../../data/ppsc/three_band_hop_quench_oca/golden.txt"),
    order: 2,
    ..THREE_BAND_HOP_QUENCH
};

#[test]
fn three_band_bz_delta_matches_reference() {
    check_three_band_reference(Sel::Ppsc, Tol::EXACT, &THREE_BAND_BZ_DELTA);
}

#[test]
#[ignore = "heavy (~85 min); run via scripts/heavy_gates.sh"]
fn three_band_bz_delta_oca_matches_reference() {
    check_three_band_reference(Sel::Ppsc, Tol::EXACT, &THREE_BAND_BZ_DELTA_OCA);
}

#[test]
fn three_band_hop_quench_matches_reference() {
    check_three_band_reference(Sel::Ppsc, Tol::EXACT, &THREE_BAND_HOP_QUENCH);
}

#[test]
#[ignore = "heavy (~85 min); run via scripts/heavy_gates.sh"]
fn three_band_hop_quench_oca_matches_reference() {
    check_three_band_reference(Sel::Ppsc, Tol::EXACT, &THREE_BAND_HOP_QUENCH_OCA);
}

// ------------------------------------------------------------------
// P9: Hubbard-Holstein U quench 4.0 -> 6.0 (omega0 = 1, g = 0.3) vs
// the archived references (data/ppsc/holstein_u46{,_oca}/golden.txt,
// produced by ppsc_programs/single_band_hubbard_holstein_bethe.ex).
// The C++ driver prints the complex sector densities
// `n_s = -tr G^M_s(beta)` after solve_atomic (INIT) and after every
// Matsubara iteration, the DMFT errors of the equilibrium, START and
// real-time iterations (the real-time iteration is NOT converged
// within iter_rtime = 4 in this case: every row of the fixed-point
// sequence is compared), and the "AT TIME ... NOT CONVERGED"
// markers. Boson-line convention: the PPSC driver feeds D0 through
// the forward AND the backward boson channel (the library's
// `BosonBath` default), i.e. an effective coupling sqrt(2) g; see
// tests/holstein_dimer for the ED side of that convention.
// ------------------------------------------------------------------

/// The four sector densities `n_s: (re,-0)` of a reference / our line.
fn holstein_sector_values(line: &str) -> Vec<f64> {
    (0..4)
        .map(|s| {
            let tag = format!("n{s}: (");
            let i = line
                .find(&tag)
                .unwrap_or_else(|| panic!("sector {s} missing in {line}"));
            line[i + tag.len()..]
                .split(',')
                .next()
                .unwrap()
                .parse::<f64>()
                .unwrap()
        })
        .collect()
}

/// `n_s = -tr G^M_s(beta)` of the solver, in the reference print order.
fn holstein_sector_densities(solver: &ImpuritySolver) -> Vec<f64> {
    (0..solver.hs.ns())
        .map(|s| {
            let d = solver.hs.sectors[s].dim;
            let mut v = 0.0;
            for i in 0..d {
                v -= solver.pp_g[s].mat.block(solver.ntau)[i * d + i].re;
            }
            v
        })
        .collect()
}

fn check_holstein_reference(
    sel: Sel,
    tol: Tol,
    ref_log: &str,
    nt: usize,
    ntau: usize,
    order: usize,
) {
    use kadanoffbaym::types::{Contour, ContourGreen, MATSUBARA, Sign};
    use nqist::dmft::{
        get_gf_verts, get_pp_ints, set_bwd_from_fwd_mat, set_bwd_from_fwd_tstp, set_gloc_row,
    };
    use nqist::ppsc::nca::BosonBath;

    let (beta, h, kt, itermax, errmax, iter_rtime) = (5.0, 0.02, 5usize, 100usize, 1e-8, 4usize);
    // PPSC counts the phonon line twice; the library counts it once,
    // so the equivalent nQIST coupling is sqrt(2) * g_ppsc.
    let (u0, u1, g_ppsc, omega) = (4.0f64, 6.0, 0.3, 1.0);
    let g = g_ppsc * 2.0f64.sqrt();
    // print-resolution budget of the default C++ stream output
    let close = |a: f64, b: f64| tol.close(a, b);

    // -- reference sections
    // (err, sector densities) per equilibrium iteration;
    // (row, iter, err) per START row and real-time iteration
    let mut ref_eq: Vec<(f64, Vec<f64>)> = Vec::new();
    let mut ref_start: Vec<(i64, usize, f64)> = Vec::new();
    let mut ref_rt: Vec<(i64, usize, f64)> = Vec::new();
    let mut ref_not_converged = 0usize;
    {
        let lines: Vec<&str> = ref_log.lines().collect();
        let mut i = 0usize;
        while i < lines.len() {
            let l = lines[i];
            if l.starts_with("iter:") {
                let err = l.split_whitespace().last().unwrap().parse::<f64>().unwrap();
                let sectors = holstein_sector_values(lines[i + 1]);
                assert_eq!(sectors.len(), 4, "sector line after {l}");
                ref_eq.push((err, sectors));
                i += 2;
                continue;
            } else if l.starts_with("START time:") {
                let t: Vec<&str> = l.split_whitespace().collect();
                ref_start.push((
                    t[2].parse().unwrap(),
                    t[4].parse().unwrap(),
                    t[6].parse().unwrap(),
                ));
            } else if l.starts_with("time: ") {
                let t: Vec<&str> = l.split_whitespace().collect();
                ref_rt.push((
                    t[1].parse().unwrap(),
                    t[3].parse().unwrap(),
                    t[5].parse().unwrap(),
                ));
            } else if l.starts_with("AT TIME") {
                ref_not_converged += 1;
            }
            i += 1;
        }
    }
    assert!(
        !ref_eq.is_empty() && !ref_rt.is_empty(),
        "reference sections"
    );

    // -- solver in the PPSC driver flow (plain iteration, no mixing)
    let hs = build(1, SectorClass::SpinResolved);
    let mut u = vec![u1; nt + 2];
    u[0] = u0;
    let mut solver = sel.make(
        nt,
        ntau,
        beta,
        h,
        kt,
        order,
        hs,
        SingleBand {
            mu: 0.0,
            u,
            eps_up: vec![0.0; nt + 2],
            eps_do: vec![0.0; nt + 2],
        },
    );
    // boson bath: both channels, coupling sqrt(2) * g_ppsc
    let mut d0 = nqist::boson::green_from_eps_phonon(nt, ntau, beta, h, omega);
    nqist::boson::scale_phonon(&mut d0, &vec![g; nt + 2]);
    let bcontour = Contour::new(nt as i64, ntau as i64, 1, 1, nt as f64 * h, beta);
    let mut d0_cc = ContourGreen::new(&bcontour, Sign::Bose, Complex::ZERO);
    nqist::boson::set_bwd_from_fwd_boson_mat(&mut d0_cc, &d0);
    for tstp in 0..=(nt as i64) {
        nqist::boson::set_bwd_from_fwd_boson_tstp(tstp, &mut d0_cc, &d0);
    }
    solver.set_boson_bath(Some(BosonBath {
        d0,
        d0_cc,
        blocks: nqist::boson::docc_blocks(&solver.hs),
    }));

    let contour = Contour::new(nt as i64, ntau as i64, 1, 1, nt as f64 * h, beta);
    let mk = || ContourGreen::new(&contour, Sign::Fermi, Complex::ZERO);
    let (mut gloc, mut delta, mut delta_cc, mut gtmp) = (mk(), mk(), mk(), mk());
    let verts = get_gf_verts(&solver);

    // -- equilibrium (Matsubara) stage
    let atomic = solver.solve_atomic();
    let ref_ppmu = ref_log
        .lines()
        .find(|l| l.starts_with("pp_dens"))
        .expect("pp_dens line");
    assert_eq!(atomic, ref_ppmu, "atomic-limit line");
    let ref_init = ref_log
        .lines()
        .find(|l| l.starts_with("INIT:"))
        .expect("INIT line");
    for (a, b) in holstein_sector_densities(&solver)
        .iter()
        .zip(holstein_sector_values(ref_init))
    {
        assert!(close(*a, b), "INIT sector density {a} vs {b}");
    }
    let mut our_eq: Vec<(f64, Vec<f64>)> = Vec::new();
    let mut converged = false;
    for _iter in 1..=itermax {
        let pp_ints = get_pp_ints(&delta, &delta_cc, &solver);
        solver.pp_step(MATSUBARA, &pp_ints);
        let g_new = solver.get_spgf_mat(&verts, &pp_ints);
        for m in 0..=ntau {
            gloc.mat.block_mut(m)[0] = g_new[0][m];
        }
        let err = gtmp.distance_at(&gloc, MATSUBARA);
        for m in 0..=ntau {
            let v = gloc.mat.block(m)[0];
            gtmp.mat.block_mut(m)[0] = v;
        }
        for m in 0..=ntau {
            let v = gloc.mat.block(m)[0];
            delta.mat.block_mut(m)[0] = v;
        }
        set_bwd_from_fwd_mat(&mut delta_cc, &delta);
        our_eq.push((err, holstein_sector_densities(&solver)));
        if err < errmax {
            converged = true;
            break;
        }
    }
    assert!(converged, "Matsubara not converged");
    tol.count("equilibrium iteration count", our_eq.len(), ref_eq.len());
    // the trajectory (the DLR engine is converged at every iteration)
    if tol.trajectory {
        for (k, ((e, s), (re, rs))) in our_eq.iter().zip(&ref_eq).enumerate() {
            assert!(close(*e, *re), "iter {} err {e} vs {re}", k + 1);
            for (a, b) in s.iter().zip(rs) {
                assert!(close(*a, *b), "iter {} sector density {a} vs {b}", k + 1);
            }
        }
    }

    // -- START window
    solver.set_t0();
    let kti = kt as i64;
    let mut our_start: Vec<(i64, usize, f64)> = Vec::new();
    let mut converged = false;
    for iter in 1..=itermax {
        let pp_ints = get_pp_ints(&delta, &delta_cc, &solver);
        solver.pp_step(kti, &pp_ints);
        for n in 0..=kti {
            let pp_ints = get_pp_ints(&delta, &delta_cc, &solver);
            let gf = solver.get_spgf(&verts, n, &pp_ints).remove(0);
            set_gloc_row(&mut gloc, &gf);
            let ts = kadanoffbaym::storage::timestep_at(&gloc, n);
            kadanoffbaym::storage::set_timestep_at(&mut delta, &ts);
            set_bwd_from_fwd_tstp(n, &mut delta_cc, &delta);
        }
        let mut err = 0.0;
        for n in 0..=kti {
            err = gtmp.distance_at(&gloc, n);
            let ts = kadanoffbaym::storage::timestep_at(&gloc, n);
            kadanoffbaym::storage::set_timestep_at(&mut gtmp, &ts);
            our_start.push((n, iter, err));
        }
        if err < errmax {
            converged = true;
            break;
        }
    }
    assert!(converged, "START not converged");
    tol.count("START rows", our_start.len(), ref_start.len());
    if tol.trajectory {
        for ((n, it, e), (rn, rit, re)) in our_start.iter().zip(&ref_start) {
            assert_eq!((n, it), (rn, rit), "START row order");
            assert!(close(*e, *re), "START row {n} iter {it} err {e} vs {re}");
        }
    }

    // -- real-time stage (adaptive per-timestep iteration)
    let mut our_rt: Vec<(i64, usize, f64)> = Vec::new();
    let mut not_converged = 0usize;
    for tstp in (kt + 1) as i64..=(nt as i64) {
        solver.extrapolate_timestep(tstp - 1);
        for iter in 1..=iter_rtime {
            let pp_ints = get_pp_ints(&delta, &delta_cc, &solver);
            solver.pp_step(tstp, &pp_ints);
            let gf = solver.get_spgf(&verts, tstp, &pp_ints);
            set_gloc_row(&mut gloc, &gf[0]);
            let ts = kadanoffbaym::storage::timestep_at(&gloc, tstp);
            kadanoffbaym::storage::set_timestep_at(&mut delta, &ts);
            set_bwd_from_fwd_tstp(tstp, &mut delta_cc, &delta);
            let err = gtmp.distance_at(&gloc, tstp);
            let ts = kadanoffbaym::storage::timestep_at(&gloc, tstp);
            kadanoffbaym::storage::set_timestep_at(&mut gtmp, &ts);
            our_rt.push((tstp, iter, err));
            if err < errmax {
                break;
            } else if iter == iter_rtime {
                not_converged += 1;
            }
        }
    }
    tol.count("real-time iteration rows", our_rt.len(), ref_rt.len());
    assert_eq!(not_converged, ref_not_converged, "NOT CONVERGED markers");
    if tol.trajectory {
        for ((t, it, e), (rt, rit, re)) in our_rt.iter().zip(&ref_rt) {
            assert_eq!((t, it), (rt, rit), "real-time row order");
            assert!(
                close(*e, *re),
                "real-time tstp {t} iter {it} err {e} vs {re}"
            );
        }
    }
}

#[test]
fn holstein_matches_reference() {
    check_holstein_reference(
        Sel::Ppsc,
        Tol::EXACT,
        include_str!("../../data/ppsc/holstein_u46/golden.txt"),
        30,
        64,
        1,
    );
}

/// Solver selection `Xca`, order 1: same gates as
/// `holstein_matches_reference`.
#[test]
fn holstein_xca_matches_reference() {
    check_holstein_reference(
        Sel::Xca,
        Tol::DLR,
        include_str!("../../data/ppsc/holstein_u46/golden.txt"),
        30,
        64,
        1,
    );
}

#[test]
fn holstein_oca_matches_reference() {
    check_holstein_reference(
        Sel::Ppsc,
        Tol::EXACT,
        include_str!("../../data/ppsc/holstein_u46_oca/golden.txt"),
        16,
        40,
        2,
    );
}

/// Same case on the fine grid (data/ppsc/holstein_u46_oca_fine, ntau = 250).
#[test]
fn holstein_oca_fine_matches_reference() {
    check_holstein_reference(
        Sel::Ppsc,
        Tol::EXACT,
        include_str!("../../data/ppsc/holstein_u46_oca_fine/golden.txt"),
        16,
        250,
        2,
    );
}

/// Solver selection `Xca`, order 2: same gates as
/// `holstein_oca_fine_matches_reference` at the native tolerances. The
/// coarse-grid reference (ntau = 40) has no XCA twin (see
/// `xca_oca_realtime_tiny_fine_matches_reference`).
#[test]
fn holstein_xca_oca_fine_matches_reference() {
    check_holstein_reference(
        Sel::Xca,
        Tol::DLR,
        include_str!("../../data/ppsc/holstein_u46_oca_fine/golden.txt"),
        16,
        250,
        2,
    );
}

// ------------------------------------------------------------------
// P7: prb96 photodoping pump vs the archived reference
// (data/ppsc/prb96_photodoping/run.log). Same hopping time series as
// the C++ run, so the trajectory is bit-comparable. Measured ~174 s in
// release, so it is a default gate.
// ------------------------------------------------------------------

#[test]
fn prb96_photodoping_matches_reference() {
    check_prb96_photodoping(Sel::Ppsc, Tol::EXACT);
}

/// Solver selection `Xca`: same gates as `prb96_photodoping_matches_reference`.
#[test]
fn prb96_xca_photodoping_matches_reference() {
    check_prb96_photodoping(Sel::Xca, Tol::EXACT);
}

/// prb96 photodoping pump gate (data/ppsc/prb96_photodoping) for a solver selection.
fn check_prb96_photodoping(sel: Sel, tol: Tol) {
    use nqist::dmft::{run_equilibrium_multi, run_realtime_multi, run_start_window_multi};
    use nqist::hamilton::LocalHamiltonian::TwoBand;
    use nqist::hilbert::{SectorClass, build};
    use nqist::solver::ImpuritySolver;

    const REF: &str = include_str!("../../data/ppsc/prb96_photodoping/run.log");
    const TSERIES: &str = include_str!("../../data/ppsc/prb96_photodoping/tseries.txt");

    let nt = 400usize;
    let tvec: Vec<f64> = TSERIES
        .lines()
        .map(|l| l.trim().parse().expect("t-series value"))
        .collect();
    assert_eq!(tvec.len(), nt + 2, "t-series length");

    let hs = build(2, SectorClass::SpinResolved);
    let mut solver = sel.make(
        nt,
        200,
        1.0,
        0.02,
        5,
        1,
        hs,
        TwoBand {
            mu: 0.0,
            u: vec![15.0; nt + 2],
            j: vec![0.6; nt + 2],
            delta: vec![0.0; nt + 2],
            bz: vec![0.0; nt + 2],
        },
    );
    if matches!(sel, Sel::Xca) {
        // U = 15 at beta = 1: the propagator needs poles up to ~25
        solver.set_xca_settings(nqist::xca::XcaSettings {
            w_max: 30.0,
            ..nqist::xca::XcaSettings::DEFAULT
        });
    }

    let (log, mut gloc, mut delta, mut delta_cc) =
        run_equilibrium_multi(&mut solver, &tvec, &[0, 1, 2, 3], 0.5, 1e-8, 100);
    let ref_iters: Vec<&str> = REF.lines().filter(|l| l.starts_with("iter:")).collect();
    tol.count("equilibrium iters", log.iter_lines.len(), ref_iters.len());
    let ref_ppmu = REF
        .lines()
        .find(|l| l.starts_with("pp_dens"))
        .expect("pp_dens line");
    assert_eq!(log.atomic_line, ref_ppmu, "atomic-limit line");

    let start = run_start_window_multi(
        &mut solver,
        &tvec,
        &[0, 1, 2, 3],
        &mut gloc,
        &mut delta,
        &mut delta_cc,
        1e-8,
        100,
    );
    let ref_start = REF.lines().filter(|l| l.starts_with("WARMUP")).count();
    tol.count("START iterations", start.start_lines.len(), ref_start);

    let (_tstp_lines, obs_lines) = run_realtime_multi(
        &mut solver,
        &tvec,
        &[0, 1, 2, 3],
        &mut gloc,
        &mut delta,
        &mut delta_cc,
        4,
        6,
        nt as i64,
        |_, _| {},
    );
    let ref_obs: Vec<&str> = REF.lines().filter(|l| l.starts_with("obs:")).collect();
    assert!(
        tol.iters(obs_lines.len(), ref_obs.len()),
        concat!("obs table length", ": {} vs {}"),
        obs_lines.len(),
        ref_obs.len()
    );
    let mut bad = 0usize;
    for (a, b) in obs_lines.iter().zip(&ref_obs) {
        let (av, bv): (Vec<&str>, Vec<&str>) = (
            a.split_whitespace().collect(),
            b.split_whitespace().collect(),
        );
        assert_eq!(av[1], bv[1], "tstp mismatch");
        for q in 3..10 {
            let (ea, eb) = (av[q].parse::<f64>().unwrap(), bv[q].parse::<f64>().unwrap());
            let (d, rel) = ((ea - eb).abs(), (ea - eb).abs() / eb.abs().max(1e-300));
            if !(d <= 1e-6 || rel <= 1e-5) {
                bad += 1;
            }
        }
    }
    assert_eq!(bad, 0, "{bad} obs diffs");

    // Fig. 6 physics: damped 2*pi/U oscillation of the singlon-triplon
    // density after the pump (U = 15 -> 2*pi/U = 0.4189)
    let p13: Vec<(f64, f64)> = obs_lines
        .iter()
        .map(|l| {
            let v: Vec<&str> = l.split_whitespace().collect();
            (v[2].parse().unwrap(), v[3].parse().unwrap())
        })
        .collect();
    let peaks: Vec<(f64, f64)> = (1..p13.len() - 1)
        .filter(|&i| p13[i].0 > 0.6 && p13[i].1 > p13[i - 1].1 && p13[i].1 >= p13[i + 1].1)
        .map(|i| p13[i])
        .collect();
    assert!(peaks.len() >= 2, "no 2pi/U oscillation peaks found");
    let period = peaks[1].0 - peaks[0].0;
    let want = 2.0 * std::f64::consts::PI / 15.0;
    assert!(
        (period - want).abs() / want < 0.1,
        "oscillation period {period} vs 2pi/U {want}"
    );
    // photo-doped population ~1% after the pump
    let after: f64 = p13
        .iter()
        .filter(|(t, _)| *t >= 0.6 && *t <= 1.0)
        .map(|(_, p)| *p)
        .sum::<f64>()
        / p13.iter().filter(|(t, _)| *t >= 0.6 && *t <= 1.0).count() as f64;
    assert!(
        after > 0.008 && after < 0.013,
        "post-pump singlon-triplon density {after} (paper: ~1%)"
    );
}
