// Project : nQIST
// File    : tests/units/dmft/tests.rs
// Purpose : the `tests` module of `src/dmft.rs`, included there through
//           `#[path]` (a child of the module it tests, so that it reads
//           its private items); the large tests live under tests/.

use super::*;
use crate::hamilton::LocalHamiltonian::SingleBand;
use crate::hilbert::{SectorClass, build};
use crate::solver::Solver;
use crate::xca::XcaSettings;
use crate::xca::dmft::run_equilibrium_xca_native;
use crate::xca::imtime::ImTimeOps;
use crate::xca::sectors::FockSpace;
use crate::xca::solver::Solver as DlrSolver;
use crate::xca::{dmft::BetheDmft, testdata};

/// `Solver::Xca` of `order` for the half-filled single-band Hubbard
/// atom (`U`; half filling is `mu = 0` in nQIST's convention, the
/// level sits at `eps - mu - U / 2`) on the Bethe lattice (`t = 1`) at `beta`
/// with the DLR cutoff `w_max`, on `ntau` imaginary-time points, with
/// a staggered seed of `seed` on the Matsubara step: `(solver, hopping
/// per time index)`.
fn bethe_case(
    order: usize,
    beta: f64,
    w_max: f64,
    u: f64,
    ntau: usize,
    seed: f64,
) -> (ImpuritySolver, Vec<f64>) {
    let nt = 4;
    let hs = build(1, SectorClass::SpinResolved);
    let mut eps_up = vec![0.0; nt + 2];
    let mut eps_do = vec![0.0; nt + 2];
    eps_up[0] = seed;
    eps_do[0] = -seed;
    let ham = SingleBand {
        mu: 0.0,
        u: vec![u; nt + 2],
        eps_up,
        eps_do,
    };
    let mut solver =
        ImpuritySolver::with_solver(nt, ntau, beta, 0.02, 5, Solver::Xca, order, hs, ham);
    solver.set_xca_settings(XcaSettings {
        w_max,
        ..XcaSettings::DEFAULT
    });
    (solver, vec![1.0; nt + 2])
}

/// Largest entry-wise difference of two lists of scalar contour
/// functions on their Matsubara components.
fn matsubara_difference(a: &[ContourGreen], b: &[ContourGreen]) -> f64 {
    let ntau = a[0].ntau;
    a.iter()
        .zip(b)
        .map(|(x, y)| {
            (0..=ntau)
                .map(|m| (x.mat.block(m)[0] - y.mat.block(m)[0]).abs())
                .fold(0.0f64, f64::max)
        })
        .fold(0.0f64, f64::max)
}

fn density_difference(a: &ImpuritySolver, b: &ImpuritySolver) -> f64 {
    a.rho[0]
        .iter()
        .zip(&b.rho[0])
        .map(|(x, y)| {
            x.raw()
                .iter()
                .zip(y.raw())
                .map(|(p, q)| (*p - *q).abs())
                .fold(0.0f64, f64::max)
        })
        .fold(0.0f64, f64::max)
}

/// The DLR-native driver and the adapter ([`run_equilibrium_multi`]
/// through the Matsubara step of the solver) converge to the same
/// DMFT solution: bath Green's functions, density matrix, and `pp_mu`.
#[test]
fn native_dmft_matches_the_adapter() {
    for (order, bath_map, seed) in [(1, [0, 1], 0.0), (2, [0, 1], 0.0), (1, [1, 0], 0.1)] {
        let case = bethe_case(order, 5.0, 10.0, 5.0, 250, seed);
        let (mut native, _) = bethe_case(order, 5.0, 10.0, 5.0, 250, seed);
        let (mut adapter, tvec) = case;
        let (log_a, gloc_a, delta_a, delta_cc_a) =
            run_equilibrium_multi(&mut adapter, &tvec, &bath_map, 0.5, 1e-10, 100);
        let (log_n, gloc_n, delta_n, delta_cc_n) =
            run_equilibrium_xca_native(&mut native, &tvec, &bath_map, 0.5, 1e-10, 100);
        assert!(
            log_a.converged && log_n.converged,
            "order {order}: DMFT did not converge (adapter {}, native {})",
            log_a.converged,
            log_n.converged
        );
        let dev = matsubara_difference(&gloc_a, &gloc_n)
            .max(matsubara_difference(&delta_a, &delta_n))
            .max(matsubara_difference(&delta_cc_a, &delta_cc_n));
        let (dev_mu, dev_rho) = (
            (adapter.pp_mu - native.pp_mu).abs(),
            density_difference(&adapter, &native),
        );
        eprintln!(
            "order {order}, bath map {bath_map:?}: adapter {} iterations, native {}; max |Gloc, Delta difference| = {dev:e}, max |rho difference| = {dev_rho:e}, |pp_mu difference| = {dev_mu:e}",
            log_a.iter_lines.len(),
            log_n.iter_lines.len()
        );
        assert!(dev <= 1e-8, "order {order}: bath {dev:e}");
        assert!(dev_rho <= 1e-8, "order {order}: rho {dev_rho:e}");
        assert!(dev_mu <= 1e-8, "order {order}: pp_mu {dev_mu:e}");
        if seed != 0.0 {
            // the seeded AFM solution is ordered (the paramagnetic one is not)
            let obs = update_exp_vals(&mut native, MATSUBARA);
            let m = 0.5 * (obs.n_up - obs.n_dn);
            eprintln!("AFM cross Bethe: magnetization {m:.6}");
            assert!(m.abs() > 1e-3, "magnetization {m:e}");
        }
    }
}

/// The DLR-native driver against the DMFT driver of `crate::xca::dmft`
/// (validated against TRIQS/xca on this case) on the reference inputs
/// of `dmft_single/beta10` (`U = 6`, `mu = 3`, `w_max = 20`) at order
/// 1: the converged local Green's function of channel 0 on the
/// imaginary-time grid.
#[test]
#[ignore = "heavy: the DLR basis of Lambda = 200"]
fn native_dmft_matches_the_xca_dlr_driver() {
    let dir = testdata::dir("dmft_single", "beta10");
    let h_loc: Vec<Complex> = testdata::read_complex(&dir, "H_loc.txt")
        .iter()
        .flatten()
        .copied()
        .collect();
    let c_mats: Vec<Vec<Complex>> = (0..2)
        .map(|a| {
            testdata::read_real(&dir, &format!("fundamental_{a}.txt"))
                .iter()
                .flatten()
                .map(|&x| Complex::new(x, 0.0))
                .collect()
        })
        .collect();
    let fock = FockSpace::new(&h_loc, &c_mats, &[0, 1]).unwrap();
    let itops = ImTimeOps::new(10.0, 200.0, 1e-10);
    let mut dmft = BetheDmft::new(1.0);
    dmft.tol = 1e-10;
    let initial = dmft.free_bath(&itops, 2);
    let poles: Vec<f64> = itops.rf.iter().map(|&w| w / 10.0).collect();
    let mut solver = DlrSolver::new(&itops, &fock, &h_loc, &poles, &initial, 1).unwrap();
    let sol = dmft.run(&mut solver, 1, &initial, &mut |_| {}).unwrap();
    // the reference driver's channel 0 on the grid of the native driver
    let (mut native, tvec) = bethe_case(1, 10.0, 20.0, 6.0, 400, 0.0);
    let (log, gloc, _, _) =
        run_equilibrium_xca_native(&mut native, &tvec, &[0, 1], 0.5, 1e-10, 100);
    assert!(log.converged);
    let (n, r) = (2, itops.r);
    let mut nodes = vec![Complex::ZERO; r];
    for t in 0..r {
        nodes[t] = sol.g_tau[(t * n + 0) * n + 0];
    }
    let mut coefs = vec![Complex::ZERO; r];
    itops.vals2coefs_columns_into(&nodes, 1, &mut coefs);
    let mut dev = 0.0f64;
    let mut value = vec![Complex::ZERO; 1];
    for m in 0..=400 {
        let tau = 10.0 * m as f64 / 400.0;
        itops.coefs2eval_columns_into(&coefs, 1, tau, &mut value);
        dev = dev.max((value[0] - gloc[0].mat.block(m)[0]).abs());
    }
    eprintln!(
        "native driver vs the xca driver ({} DMFT iterations): max |G difference| = {dev:e}",
        sol.iterations
    );
    assert!(dev <= 1e-9, "{dev:e}");
}
