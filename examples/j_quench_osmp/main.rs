// Project : nQIST
// File    : examples/j_quench_osmp/main.rs
// Purpose : two-band rotationally invariant Kanamori J-quench DMFT driver on
//           the Bethe lattice with orbital-dependent hopping (t1 != t2).
//           Equilibrium, START window, and real-time stages use the
//           per-channel self-consistency of dmft_channels.rs. Observables,
//           equilibrium Matsubara Green's functions, and Wigner spectral
//           snapshots are written to the output directory.

mod dmft_channels;

use dmft_channels::{
    EqResult, run_equilibrium_channels, run_realtime_channels, run_start_window_channels,
};
use kadanoffbaym::complex::Complex;
use kadanoffbaym::convolution::convolution;
use kadanoffbaym::types::{Contour, ContourGreen, MATSUBARA, Sign};
use kadanoffbaym::weights::Integrator;
use nqist::hamilton::LocalHamiltonian;
use nqist::hilbert::{SectorClass, build};
use nqist::observable::update_exp_vals_two_band;
use nqist::solver::{ImpuritySolver, Solver};
use nqist::xca::XcaSettings;
use nqist::xca::solver::Normalization;
use nqist::spectral::{Window, omega_grid, wigner_spectral_from_ret};
use std::io::{BufWriter, Write};
use std::time::Instant;

const PI: f64 = std::f64::consts::PI;

#[derive(Clone, Debug)]
struct Args {
    mode: String,
    solver: String,
    xca_w_max: f64,
    xca_eps: f64,
    xca_tol: f64,
    xca_maxiter: usize,
    xca_hyb_tol: f64,
    xca_compress: bool,
    xca_norm: String,
    rt_twotime_tol: f64,
    rt_twotime_max_rank: usize,
    init_glr: Option<String>,
    t1: f64,
    t2: f64,
    beta: f64,
    u_eq: f64,
    j_eq: f64,
    u_post: Option<f64>,
    j_post: Option<f64>,
    nt: usize,
    ntau: usize,
    h: f64,
    kt: usize,
    order: usize,
    itermax: usize,
    errmax: f64,
    mixing: f64,
    inner: usize,
    iter_rtime: usize,
    from: Option<i64>,
    to: Option<i64>,
    out: String,
    spec_times: Vec<i64>,
    tau_max: usize,
    omega_max: f64,
    n_omega: usize,
    eta: f64,
}

impl Default for Args {
    fn default() -> Self {
        Args {
            mode: "eq".to_string(),
            solver: "ppsc".to_string(),
            xca_w_max: 10.0,
            xca_eps: 1e-10,
            xca_tol: 1e-10,
            xca_maxiter: 200,
            xca_hyb_tol: 1e-10,
            xca_compress: true,
            xca_norm: "OdeGClassic".to_string(),
            rt_twotime_tol: 1e-9,
            rt_twotime_max_rank: usize::MAX,
            init_glr: None,
            t1: 1.0,
            t2: 0.25,
            beta: 40.0,
            u_eq: 2.0,
            j_eq: 0.2,
            u_post: None,
            j_post: None,
            nt: 8,
            ntau: 256,
            h: 0.05,
            kt: 5,
            order: 1,
            itermax: 100,
            errmax: 1e-8,
            mixing: 0.5,
            inner: 1,
            iter_rtime: 4,
            from: None,
            to: None,
            out: "j_quench_out".to_string(),
            spec_times: Vec::new(),
            tau_max: 0,
            omega_max: 8.0,
            n_omega: 401,
            eta: 0.0,
        }
    }
}

fn load_eq_gloc_file(path: &str, nchan: usize, ntau: usize) -> Vec<Vec<Complex>> {
    let text = std::fs::read_to_string(path).unwrap_or_else(|e| panic!("read {path}: {e}"));
    let mut out = vec![vec![Complex::ZERO; ntau + 1]; nchan];
    let mut rows = 0usize;
    for line in text.lines() {
        let line = line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let vals: Vec<f64> = line
            .split_whitespace()
            .map(|v| v.parse().unwrap())
            .collect();
        assert_eq!(vals.len(), 1 + 2 * nchan, "init_glr column count");
        assert!(rows <= ntau, "init_glr has more than ntau+1 rows");
        for c in 0..nchan {
            out[c][rows] = Complex::new(vals[1 + 2 * c], vals[2 + 2 * c]);
        }
        rows += 1;
    }
    assert_eq!(rows, ntau + 1, "init_glr row count must be ntau+1");
    out
}

fn parse_args() -> Args {
    let mut a = Args::default();
    let args: Vec<String> = std::env::args().skip(1).collect();
    let mut i = 0;
    while i < args.len() {
        let key = &args[i];
        let val = args
            .get(i + 1)
            .unwrap_or_else(|| panic!("missing value for {key}"));
        match key.as_str() {
            "--mode" => a.mode = val.clone(),
            "--solver" => a.solver = val.clone(),
            "--xca-w-max" => a.xca_w_max = val.parse().unwrap(),
            "--xca-eps" => a.xca_eps = val.parse().unwrap(),
            "--xca-tol" => a.xca_tol = val.parse().unwrap(),
            "--xca-maxiter" => a.xca_maxiter = val.parse().unwrap(),
            "--xca-hyb-tol" => a.xca_hyb_tol = val.parse().unwrap(),
            "--xca-compress" => a.xca_compress = val.parse::<u8>().unwrap() != 0,
            "--xca-norm" => a.xca_norm = val.clone(),
            "--rt-twotime-tol" => a.rt_twotime_tol = val.parse().unwrap(),
            "--rt-twotime-max-rank" => a.rt_twotime_max_rank = val.parse().unwrap(),
            "--init-glr" => a.init_glr = Some(val.clone()),
            "--t1" => a.t1 = val.parse().unwrap(),
            "--t2" => a.t2 = val.parse().unwrap(),
            "--beta" => a.beta = val.parse().unwrap(),
            "--u" | "--u-eq" => a.u_eq = val.parse().unwrap(),
            "--j" | "--j-eq" => a.j_eq = val.parse().unwrap(),
            "--u-post" => a.u_post = Some(val.parse().unwrap()),
            "--j-post" => a.j_post = Some(val.parse().unwrap()),
            "--nt" => a.nt = val.parse().unwrap(),
            "--ntau" => a.ntau = val.parse().unwrap(),
            "--h" => a.h = val.parse().unwrap(),
            "--kt" => a.kt = val.parse().unwrap(),
            "--order" => a.order = val.parse().unwrap(),
            "--itermax" => a.itermax = val.parse().unwrap(),
            "--errmax" => a.errmax = val.parse().unwrap(),
            "--mixing" => a.mixing = val.parse().unwrap(),
            "--inner" => a.inner = val.parse().unwrap(),
            "--iter-rtime" => a.iter_rtime = val.parse().unwrap(),
            "--from" => a.from = Some(val.parse().unwrap()),
            "--to" => a.to = Some(val.parse().unwrap()),
            "--out" => a.out = val.clone(),
            "--spec-times" => {
                a.spec_times = val
                    .split(',')
                    .filter(|s| !s.trim().is_empty())
                    .map(|s| s.trim().parse().unwrap())
                    .collect()
            }
            "--tau-max" => a.tau_max = val.parse().unwrap(),
            "--omega-max" => a.omega_max = val.parse().unwrap(),
            "--n-omega" => a.n_omega = val.parse().unwrap(),
            "--eta" => a.eta = val.parse().unwrap(),
            _ => panic!("unknown argument {key}"),
        }
        i += 2;
    }
    a
}

/// Orbital-resolved intra-orbital double occupancies from the density matrix.
/// Bit convention: bit = spin * norb + orb (norb = 2): up bits 0,1; down bits 2,3.
fn orbital_doubles(solver: &ImpuritySolver, tstp: i64) -> (f64, f64) {
    let hs = &solver.hs;
    let rho = &solver.rho[(tstp + 1) as usize];
    let (mut d1, mut d2) = (0.0f64, 0.0f64);
    for s in 0..hs.ns() {
        let d = hs.sectors[s].dim;
        for i in 0..d {
            let w = rho[s].get(i, i).re;
            let st = hs.sectors[s].states[i];
            let n0u = ((st >> 0) & 1) as f64;
            let n1u = ((st >> 1) & 1) as f64;
            let n0d = ((st >> 2) & 1) as f64;
            let n1d = ((st >> 3) & 1) as f64;
            d1 += w * n0u * n0d;
            d2 += w * n1u * n1d;
        }
    }
    (d1, d2)
}

/// Orbital-averaged zero-frequency proxy from the Matsubara Green's function:
/// A0_m = -(beta/pi) Re G_m(beta/2). For a metal this is O(1); for a gapped
/// orbital it is exponentially suppressed at beta = 40.
fn a0_proxy(gloc: &[kadanoffbaym::types::ContourGreen], beta: f64) -> (f64, f64) {
    let ntau = gloc[0].ntau;
    let m = ntau / 2;
    let g1 = 0.5 * (gloc[0].mat.block(m)[0].re + gloc[1].mat.block(m)[0].re);
    let g2 = 0.5 * (gloc[2].mat.block(m)[0].re + gloc[3].mat.block(m)[0].re);
    (-(beta / PI) * g1, -(beta / PI) * g2)
}

fn write_eq_gloc(
    path: &std::path::Path,
    gloc: &[kadanoffbaym::types::ContourGreen],
    ntau: usize,
    beta: f64,
) {
    let f = std::fs::File::create(path).unwrap();
    let mut w = BufWriter::new(f);
    writeln!(
        w,
        "# tau G0_re G0_im G1_re G1_im G2_re G2_im G3_re G3_im"
    )
    .unwrap();
    for m in 0..=ntau {
        let tau = beta * m as f64 / ntau as f64;
        write!(w, "{:.10e}", tau).unwrap();
        for c in 0..4 {
            let z = gloc[c].mat.block(m)[0];
            write!(w, " {:.10e} {:.10e}", z.re, z.im).unwrap();
        }
        writeln!(w).unwrap();
    }
}

/// Wigner spectral function of orbital `orb` at step `t` using causal samples
/// up to `jmax` (tau_j = 2 j h). Channels are 2*orb (up) and 2*orb+1 (down).
fn orbital_wigner_spectrum(
    gloc: &[kadanoffbaym::types::ContourGreen],
    orb: usize,
    t: i64,
    jmax: usize,
    h: f64,
    omega: &[f64],
    eta: f64,
) -> Vec<f64> {
    let mut out = vec![0.0f64; omega.len()];
    for spin in 0..2 {
        let c = 2 * orb + spin;
        let mut samples: Vec<Complex> = (0..=jmax)
            .map(|j| {
                let jj = j as i64;
                gloc[c].ret.raw_block_at(t + jj, t - jj)[0]
            })
            .collect();
        samples[0] = Complex::new(0.0, -1.0);
        let a = wigner_spectral_from_ret(&samples, h, omega, eta, Window::Hann);
        for (o, v) in out.iter_mut().zip(a) {
            *o += 0.5 * v;
        }
    }
    out
}

/// Orbital-resolved kinetic energy along the real branch from the local
/// Green's function and hybridization: `Ekin_m(t) = Im Tr[(G_m * Delta_m)^<(t,t)]`.
/// The t = 0 value is the equilibrium kinetic energy of the initial state.
fn compute_ekin(
    gloc: &[ContourGreen],
    delta: &[ContourGreen],
    nt: usize,
    ntau: usize,
    beta: f64,
    h: f64,
    kt: usize,
) -> Vec<Vec<f64>> {
    let contour = Contour::new(nt as i64, ntau as i64, 1, 1, nt as f64 * h, beta);
    let integ = Integrator::new(kt as i64);
    let mut ekin_t = vec![vec![0.0f64; 2]; nt + 1];
    for orb in 0..2 {
        for spin in 0..2 {
            let c = 2 * orb + spin;
            let mut tmp = ContourGreen::new(&contour, Sign::Fermi, Complex::ZERO);
            convolution(
                &mut tmp,
                &gloc[c],
                &gloc[c],
                None,
                &delta[c],
                &delta[c],
                &integ,
                beta,
                h,
            );
            for t in 0..=nt {
                ekin_t[t][orb] += tmp.less.raw_block_at(t as i64, t as i64)[0].im;
            }
        }
    }
    ekin_t
}

fn write_ekin(
    out_dir: &std::path::Path,
    gloc: &[ContourGreen],
    delta: &[ContourGreen],
    nt: usize,
    ntau: usize,
    beta: f64,
    h: f64,
    kt: usize,
) {
    let ekin_t = compute_ekin(gloc, delta, nt, ntau, beta, h, kt);
    let f = std::fs::File::create(out_dir.join("ekin.dat")).unwrap();
    let mut w = BufWriter::new(f);
    writeln!(w, "# tstp t Ekin1 Ekin2 Ekin_tot").unwrap();
    for tstp in 0..=nt {
        let e1 = ekin_t[tstp][0];
        let e2 = ekin_t[tstp][1];
        writeln!(
            w,
            "{} {:.10e} {:.10e} {:.10e} {:.10e}",
            tstp,
            tstp as f64 * h,
            e1,
            e2,
            e1 + e2
        )
        .unwrap();
    }
}

fn main() {
    let args = parse_args();
    let mode = args.mode.as_str();
    assert!(
        mode == "eq" || mode == "quench",
        "mode must be eq or quench, got {mode}"
    );
    let nt = args.nt;
    let u_post = args.u_post.unwrap_or(args.u_eq);
    let j_post = args.j_post.unwrap_or(0.0);
    let out_dir = std::path::PathBuf::from(&args.out);
    std::fs::create_dir_all(&out_dir).unwrap();
    let t_start = Instant::now();

    let len = nt + 2;
    let mut u = vec![u_post; len];
    u[0] = args.u_eq;
    let mut j = vec![j_post; len];
    j[0] = args.j_eq;
    let delta = vec![0.0f64; len];
    let bz = vec![0.0f64; len];
    let ham = LocalHamiltonian::TwoBandKanamori {
        mu: 0.0,
        u,
        j,
        delta,
        bz,
    };
    let hs = build(2, SectorClass::SpinResolved);
    let family = match args.solver.as_str() {
        "ppsc" => Solver::Ppsc,
        "xca" => Solver::Xca,
        other => panic!("solver must be ppsc or xca, got {other}"),
    };
    let mut solver = ImpuritySolver::with_solver(
        nt,
        args.ntau,
        args.beta,
        args.h,
        args.kt,
        family,
        args.order,
        hs,
        ham,
    );
    if matches!(family, Solver::Xca) {
        let normalization = match args.xca_norm.as_str() {
            "Classic" => Normalization::Classic,
            "Root" => Normalization::Root,
            "OdeRoot" => Normalization::OdeRoot,
            "OdeClassic" => Normalization::OdeClassic,
            "OdeGRoot" => Normalization::OdeGRoot,
            "OdeGClassic" => Normalization::OdeGClassic,
            other => panic!("unknown xca normalization {other}"),
        };
        solver.set_xca_settings(XcaSettings {
            w_max: args.xca_w_max,
            eps: args.xca_eps,
            compress: args.xca_compress,
            hyb_tol: args.xca_hyb_tol,
            tol: args.xca_tol,
            maxiter: args.xca_maxiter,
            normalization,
            auto_w_max: false,
        });
    }

    solver.rt_twotime_tol = args.rt_twotime_tol;
    solver.rt_twotime_max_rank = args.rt_twotime_max_rank;

    let nchan = 4usize;
    let tvecs: Vec<Vec<f64>> = (0..nchan)
        .map(|c| {
            let tc = if c / 2 == 0 { args.t1 } else { args.t2 };
            vec![tc; nt + 2]
        })
        .collect();
    let bath_map = [0usize, 1, 2, 3];

    // -- equilibrium stage
    let init_gloc = args
        .init_glr
        .as_ref()
        .map(|p| load_eq_gloc_file(p, nchan, args.ntau));
    let EqResult {
        mut gloc,
        mut delta,
        mut delta_cc,
        iterations: eq_iters,
        err: eq_err,
        converged: eq_conv,
    } = run_equilibrium_channels(
        &mut solver,
        &tvecs,
        &bath_map,
        args.mixing,
        args.errmax,
        args.itermax,
        args.inner,
        init_gloc.as_deref(),
    );
    let obs = update_exp_vals_two_band(&solver, MATSUBARA);
    let (d1, d2) = orbital_doubles(&solver, MATSUBARA);
    let (a0_1, a0_2) = a0_proxy(&gloc, args.beta);

    {
        let f = std::fs::File::create(out_dir.join("eq_obs.txt")).unwrap();
        let mut w = BufWriter::new(f);
        writeln!(
            w,
            "# t1 t2 beta u_eq j_eq u_post j_post order ntau n1 n2 m q d1 d2 e_int p13 puu pud pdd p04 a0_1 a0_2 converged iterations err"
        )
        .unwrap();
        writeln!(
            w,
            "{:.10e} {:.10e} {:.10e} {:.10e} {:.10e} {:.10e} {:.10e} {} {} {:.10e} {:.10e} {:.10e} {:.10e} {:.10e} {:.10e} {:.10e} {:.10e} {:.10e} {:.10e} {:.10e} {:.10e} {:.10e} {:.10e} {} {} {:.10e}",
            args.t1,
            args.t2,
            args.beta,
            args.u_eq,
            args.j_eq,
            u_post,
            j_post,
            args.order,
            args.ntau,
            obs.n1,
            obs.n2,
            obs.m,
            obs.q,
            d1,
            d2,
            obs.e_int,
            obs.p13,
            obs.puu,
            obs.pud,
            obs.pdd,
            obs.p04,
            a0_1,
            a0_2,
            u8::from(eq_conv),
            eq_iters,
            eq_err
        )
        .unwrap();
    }
    write_eq_gloc(&out_dir.join("eq_gloc.txt"), &gloc, args.ntau, args.beta);

    println!(
        "eq: n1={:.8e} n2={:.8e} d1={:.8e} d2={:.8e} a0_1={:.8e} a0_2={:.8e} conv={} iters={} err={:.3e}",
        obs.n1, obs.n2, d1, d2, a0_1, a0_2, eq_conv, eq_iters, eq_err
    );

    if mode == "eq" {
        let mut mf = std::fs::File::create(out_dir.join("meta.txt")).unwrap();
        writeln!(
            mf,
            "mode={}\nt1={}\nt2={}\nbeta={}\nu_eq={}\nj_eq={}\nnt={}\nntau={}\norder={}\neq_converged={}\neq_iterations={}\neq_err={:.10e}\nelapsed_s={:.3}",
            mode,
            args.t1,
            args.t2,
            args.beta,
            args.u_eq,
            args.j_eq,
            nt,
            args.ntau,
            args.order,
            eq_conv,
            eq_iters,
            eq_err,
            t_start.elapsed().as_secs_f64()
        )
        .unwrap();
        return;
    }

    // -- START window (tstp = 0..=kt, post-quench Hamiltonian)
    let (start_iters, start_err, start_conv) = run_start_window_channels(
        &mut solver,
        &tvecs,
        &bath_map,
        &mut gloc,
        &mut delta,
        &mut delta_cc,
        args.errmax,
        args.itermax,
    );
    let rt_path = out_dir.join("rt_obs.txt");
    let f = std::fs::File::create(&rt_path).unwrap();
    let mut w = BufWriter::new(f);
    writeln!(
        w,
        "# tstp t n1 n2 m q d1 d2 e_int p13 puu pud pdd p04"
    )
    .unwrap();
    let write_row = |w: &mut BufWriter<std::fs::File>, tstp: i64, solver: &ImpuritySolver| {
        let o = update_exp_vals_two_band(solver, tstp);
        let (d1, d2) = orbital_doubles(solver, tstp);
        writeln!(
            w,
            "{} {:.10e} {:.10e} {:.10e} {:.10e} {:.10e} {:.10e} {:.10e} {:.10e} {:.10e} {:.10e} {:.10e} {:.10e} {:.10e}",
            tstp,
            tstp as f64 * args.h,
            o.n1,
            o.n2,
            o.m,
            o.q,
            d1,
            d2,
            o.e_int,
            o.p13,
            o.puu,
            o.pud,
            o.pdd,
            o.p04
        )
        .unwrap();
    };
    for tstp in 0..=(args.kt as i64) {
        write_row(&mut w, tstp, &solver);
    }

    // -- real-time stage
    let from = args.from.unwrap_or((args.kt + 1) as i64);
    let to = args.to.unwrap_or(nt as i64);
    run_realtime_channels(
        &mut solver,
        &tvecs,
        &bath_map,
        &mut gloc,
        &mut delta,
        &mut delta_cc,
        args.iter_rtime,
        from,
        to,
        |tstp, solver| {
            write_row(&mut w, tstp, solver);
        },
    );
    w.flush().unwrap();

    // -- kinetic energy and total-energy conservation check
    write_ekin(&out_dir, &gloc, &delta, nt, args.ntau, args.beta, args.h, args.kt);

    // -- spectral snapshots and time-resolved Wigner weight at omega = 0
    let tau_cap = if args.tau_max == 0 {
        (nt / 4).clamp(1, 80)
    } else {
        args.tau_max
    }
    .min(nt / 2);
    let eta = if args.eta > 0.0 {
        args.eta
    } else if tau_cap > 0 {
        3.0 / (2.0 * tau_cap as f64 * args.h)
    } else {
        0.1
    };
    let omega = omega_grid(args.omega_max, args.n_omega);
    let spec_times: Vec<i64> = if args.spec_times.is_empty() {
        let mut v = vec![
            (nt as f64 * 0.15).round() as i64,
            (nt as f64 * 0.30).round() as i64,
            (nt as f64 * 0.50).round() as i64,
            (nt as f64 * 0.75).round() as i64,
            (nt as f64 * 0.90).round() as i64,
        ];
        v.retain(|&t| t >= 1 && t <= nt as i64 - 1);
        v.sort_unstable();
        v.dedup();
        v
    } else {
        args.spec_times
            .iter()
            .copied()
            .filter(|&t| t >= 1 && t <= nt as i64 - 1)
            .collect()
    };

    if tau_cap > 0 && !spec_times.is_empty() {
        let f = std::fs::File::create(out_dir.join("spectra.dat")).unwrap();
        let mut w = BufWriter::new(f);
        writeln!(w, "# t omega A1 A2").unwrap();
        for &t in &spec_times {
            let edge = (t.min(nt as i64 - t)).max(0) as usize;
            let jmax = edge.min(tau_cap);
            if jmax < 1 {
                continue;
            }
            let a1 = orbital_wigner_spectrum(&gloc, 0, t, jmax, args.h, &omega, eta);
            let a2 = orbital_wigner_spectrum(&gloc, 1, t, jmax, args.h, &omega, eta);
            for k in 0..omega.len() {
                writeln!(
                    w,
                    "{} {:.6e} {:.10e} {:.10e}",
                    t, omega[k], a1[k], a2[k]
                )
                .unwrap();
            }
        }
    }

    if tau_cap > 0 && (nt as i64) > 2 * tau_cap as i64 {
        let f = std::fs::File::create(out_dir.join("wigner_a0.dat")).unwrap();
        let mut w = BufWriter::new(f);
        writeln!(w, "# t A1(0) A2(0)").unwrap();
        let zero = [0.0f64];
        for t in (tau_cap as i64)..=(nt as i64 - tau_cap as i64) {
            let a1 = orbital_wigner_spectrum(&gloc, 0, t, tau_cap, args.h, &zero, eta);
            let a2 = orbital_wigner_spectrum(&gloc, 1, t, tau_cap, args.h, &zero, eta);
            writeln!(w, "{} {:.10e} {:.10e}", t, a1[0], a2[0]).unwrap();
        }
    }

    let mut mf = std::fs::File::create(out_dir.join("meta.txt")).unwrap();
    writeln!(
        mf,
        "mode={}\nt1={}\nt2={}\nbeta={}\nu_eq={}\nj_eq={}\nu_post={}\nj_post={}\nnt={}\nntau={}\nh={}\nkt={}\norder={}\neq_converged={}\neq_iterations={}\neq_err={:.10e}\nstart_converged={}\nstart_iterations={}\nstart_err={:.10e}\nfrom={}\nto={}\niter_rtime={}\ntau_cap={}\neta={:.6e}\nelapsed_s={:.3}",
        mode,
        args.t1,
        args.t2,
        args.beta,
        args.u_eq,
        args.j_eq,
        u_post,
        j_post,
        nt,
        args.ntau,
        args.h,
        args.kt,
        args.order,
        eq_conv,
        eq_iters,
        eq_err,
        start_conv,
        start_iters,
        start_err,
        from,
        to,
        args.iter_rtime,
        tau_cap,
        eta,
        t_start.elapsed().as_secs_f64()
    )
    .unwrap();
    println!(
        "quench: eq_conv={} start_conv={} start_err={:.3e} elapsed={:.1}s",
        eq_conv,
        start_conv,
        start_err,
        t_start.elapsed().as_secs_f64()
    );
}
