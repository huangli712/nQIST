// Project : nQIST
// File    : src/solver.rs
// Purpose : PPSC pseudo-particle impurity solver state machine
//           (blueprint ppsc/solver.hpp + ppsc.cpp)

use crate::hamilton::LocalHamiltonian;
use crate::hilbert::HilbertSpace;
use crate::io::{dens_pp_mu_line, pp_dens_pp_mu_line};
use crate::nca::{self, GfVertex, Hybridization, adjoint_raw};
use crate::oca;
use crate::xca_dlr::solver::Normalization;
use crate::xca_rt;
use crate::xca_rt::twotime::{LineCache, TwoTimeLine};
use kadanoffbaym::complex::Complex;
use kadanoffbaym::dyson::{pseudo_dyson_mat, pseudo_dyson_start, pseudo_dyson_timestep};
use kadanoffbaym::linalg::{DenseMat, eigh};
use kadanoffbaym::types::{Contour, GreenTimeStep, MATSUBARA, PseudoGreen, Sign, TimeFunction};
use kadanoffbaym::weights::Integrator;

/// Initialize the `t = 0` row (ret/les/lmix) of a pseudo-particle
/// green from its Matsubara component: `lmix(0,m) = i*sig*mat(ntau-m)`,
/// `less(0,0) = lmix(0,0)`, and `ret(0,0) = i*mat(0)`. Local copy of
/// the KB `variants::pseudo::set_t0_from_mat_pseudo` kernel, which the
/// KB module-surface narrowing made crate-private (identical body).
fn set_t0_from_mat_pseudo(g: &mut PseudoGreen) {
    let ntau = g.ntau;
    let s = Complex::new(0.0, g.sign.as_i64() as f64);
    for m in 0..=ntau {
        let src = g.mat.block(ntau - m).to_vec();
        for (d, x) in g.lmix.raw_block_at_mut(0, m as i64).iter_mut().zip(src) {
            *d = s * x;
        }
    }
    let l00 = g.lmix.raw_block_at(0, 0).to_vec();
    g.less.raw_block_at_mut(0, 0).copy_from_slice(&l00);
    let m0 = g.mat.block(0).to_vec();
    for (d, x) in g.ret.raw_block_at_mut(0, 0).iter_mut().zip(m0) {
        *d = Complex::I * x;
    }
}

/// Extrapolation weights `p_l` (`l = 0..k`) of the k-th order
/// polynomial row extrapolation. Local copy of the KB
/// `math::extrapolation_weights` kernel, which the KB module-surface
/// narrowing made crate-private (identical algorithm).
fn extrapolation_weights(integ: &Integrator) -> Vec<f64> {
    let k = integ.k;
    assert!(
        (0..=5).contains(&k),
        "extrapolation order 0 <= k <= 5, got {k}"
    );
    let piw = kadanoffbaym::weights::PolynomialInterpolationWeights::new(k);
    let n = (k + 1) as usize;
    let mut p = vec![0.0f64; n];
    for l in 0..n {
        let sign = 1.0 - 2.0 * (l % 2) as f64;
        for (m, pm) in p.iter_mut().enumerate() {
            *pm += sign * piw.at(l, m);
        }
    }
    p
}

/// PPSC impurity solver: per-sector pseudo-particle Green's functions
/// and self-energies, the density matrix, and the atomic-limit
/// initialization (blueprint `ppsc::solver`).
///
/// All Matsubara-axis operations follow the clean NESSi/KB grid
/// (`dtau = beta / ntau`, points `m = 0..=ntau`, density matrix at
/// `-mat[ntau]`), exactly like the C++ reference: the ppsc sources
/// appear to use `beta / (ntau() - 1)` and half-open `range(0, ntau())`
/// loops, but their `herm_matrix_matrix_ref` view reports `ntau() =
/// ntau + 1` (the number of POINTS), which resolves those expressions
/// to the clean grid.
/// Solver family for the strong-coupling impurity engine. The user
/// selects the family first and then the expansion `order` of that
/// family ([`ImpuritySolver::with_solver`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Solver {
    /// PPSC-like native kernels (the C++ PPSC port): `order = 1` is
    /// NCA, `order = 2` is NCA + native OCA. No crossing topologies.
    Ppsc,
    /// XCA backbone: in equilibrium the sum of crossing orders
    /// `m = 1..=order` on the DLR basis ([`crate::xca_dlr`] through
    /// [`crate::xca_bridge`]); order 1 reproduces NCA and order 2 OCA
    /// up to the discretization of the imaginary-time grid, orders
    /// >= 3 add the crossing topologies. Real-time steps take the
    /// xca_rt kernels at orders 1 and 2 and the chain evaluator
    /// (`crate::xca_rt::chain`) at the orders >= 3.
    Xca,
    /// IPT (weak-coupling second-order sunset on the Bethe lattice).
    /// Select it through [`crate::ipt::IptSolver`], not through
    /// [`ImpuritySolver`]; only `order = 2` is implemented today.
    Ipt,
}

/// The margin that [`XcaSettings::auto_w_max`] and
/// [`ImpuritySolver::xca_grid_for`] give the largest level difference `R`
/// of a model: `w_max >= 1.2 R` keeps `R <= 0.83 w_max`, inside the range
/// where the pseudo-particle self-consistency converges from the order 2
/// on ([`crate::xca_bridge::Engine::level_hint`]: it stalls from
/// `R = w_max` on; the `1.05` of that warning leaves `R = 0.95 w_max`).
const XCA_CUTOFF_MARGIN: f64 = 1.2;

/// The settings of `Solver::Xca` ([`ImpuritySolver::set_xca_settings`]).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct XcaSettings {
    /// DLR cutoff `w_max`: the imaginary-time grid must resolve the
    /// basis, `ntau >= beta w_max`.
    pub w_max: f64,
    /// DLR accuracy.
    pub eps: f64,
    /// Compress the hybridization at orders `>= 2` down to `hyb_tol`
    /// (TRIQS/xca's adapol step; off: the full DLR basis).
    pub compress: bool,
    /// Tolerance of that compression: largest error of the compressed
    /// hybridization relative to its largest magnitude. The DMFT
    /// drivers tie it to their convergence criterion (`0.1 x errmax`).
    pub hyb_tol: f64,
    /// Convergence criterion of the pseudo-particle self-consistency
    /// (the largest change of the propagator between two iterations)
    /// and its iteration limit.
    pub tol: f64,
    pub maxiter: usize,
    /// Normalization scheme of every iteration (TRIQS/xca `normalization`):
    /// how `eta` is adjusted so that the propagator is normalized,
    /// `-Tr G(beta) = 1`. `Classic` rescales the solution of the Dyson
    /// equation; `Root` solves `Z = 1` for `eta` with Halley's method; the
    /// `Ode*` and `OdeG*` schemes follow the root along the adiabatic
    /// switching of the self-energy first (robust at low temperature, where
    /// the direct root finder fails).
    pub normalization: Normalization,
    /// Raise the cutoff so that it covers the largest level difference
    /// `R` of the model on its own: `w_max` becomes `max(w_max, 1.2 R)`,
    /// never below the `w_max` given and never beyond what the
    /// imaginary-time grid resolves (`ntau >= beta w_max`); the cutoff
    /// taken is [`ImpuritySolver::xca_w_max`]. A solver on a grid that is
    /// too coarse for it keeps the warning of
    /// [`crate::xca_bridge::Engine::level_hint`];
    /// [`ImpuritySolver::xca_grid_for`] gives a grid and a cutoff that
    /// fit together. Off: `w_max` as given.
    pub auto_w_max: bool,
}

impl XcaSettings {
    /// The defaults: `w_max = 10`, `eps = 1e-10`, the compression on
    /// down to `1e-10`, `tol = 1e-10`, `maxiter = 200`, the `Classic`
    /// normalization, `auto_w_max` off.
    pub const DEFAULT: Self = Self {
        w_max: 10.0,
        eps: 1e-10,
        compress: true,
        hyb_tol: 1e-10,
        tol: 1e-10,
        maxiter: 200,
        normalization: Normalization::Classic,
        auto_w_max: false,
    };
}

/// The propagators and the bath lines a chain of the orders >= 3 reads,
/// for the report of `ImpuritySolver::chain_grid_report`: the sectors
/// of the propagators and, per bath line, its channel (by its index in
/// `pp_ints`; the two bosonic lines of the bath follow them, `d0` then
/// `d0_cc`) and whether the chain reads it running back.
type ChainFunctions = (
    std::collections::BTreeSet<usize>,
    std::collections::BTreeSet<(usize, bool)>,
);

pub struct ImpuritySolver {
    /// Solver-family selection; the meaning of `order` depends on it.
    pub solver: Solver,
    /// Real-time self-energy and single-particle Green's functions of
    /// `Solver::Xca` (orders 1 and 2) through the two-time separable
    /// lines of the bath components
    /// (`xca_rt::twotime::TwoTimeLine`: a truncated singular
    /// value decomposition of the stored greater / lesser / mixed data
    /// on the window of the step, completed from the previous window
    /// across the steps). Reads the bath as it is stored, so
    /// it does not need time-translation invariance: the route for
    /// self-consistent non-equilibrium DMFT. Fermion channels and
    /// boson lines alike. The self-energy of the orders >= 3
    /// (`xca_rt::chain`) is fitted to the same tolerance and rank cap,
    /// on the full window of the step, on the worker threads of the
    /// process (`NQIST_THREADS`, six at most by default;
    /// `xca_rt::chain::add_sigma_tstp_chain`).
    ///
    /// Tolerance of those lines: largest entry-wise error of each
    /// component relative to its largest magnitude; the rank grows
    /// until it is met, up to `rt_twotime_max_rank`.
    pub rt_twotime_tol: f64,
    /// Rank cap of those lines (`usize::MAX`: uncapped). A line that
    /// does not reach `rt_twotime_tol` within the cap is used at the
    /// cap and reported on stderr.
    pub rt_twotime_max_rank: usize,
    /// The lines of the steps so far ([`LineCache`]): a step completes
    /// them from the window of the previous one by the new row of the
    /// bath instead of decomposing the stored data again, and the
    /// self-energy and the Green's functions of a step share them.
    rt_lines: std::cell::RefCell<LineCache>,
    /// Whether the report of [`Self::chain_grid_report`] was printed at
    /// a Matsubara step already (once a run).
    chain_grid_warned: bool,
    /// DLR cutoff of the equilibrium engine of `Solver::Xca`; the
    /// imaginary-time grid must resolve its basis, `ntau >= beta
    /// xca_w_max`.
    pub xca_w_max: f64,
    /// [`XcaSettings::auto_w_max`] of the settings in force.
    xca_auto_w_max: bool,
    /// DLR accuracy of the hybridization expansion of `Solver::Xca`
    /// ([`crate::xca_bridge`]), of every order in equilibrium.
    pub xca_eps: f64,
    /// Compress the hybridization of `Solver::Xca` at orders `>= 2`
    /// down to `xca_hyb_tol` (TRIQS/xca's adapol step; off: the full
    /// DLR basis).
    pub xca_compress: bool,
    /// Tolerance of that compression: largest error of the compressed
    /// hybridization relative to its largest magnitude. The DMFT
    /// drivers tie it to their convergence criterion (`0.1 x errmax`).
    pub xca_hyb_tol: f64,
    /// Convergence criterion of the pseudo-particle self-consistency
    /// of `Solver::Xca` (the largest change of the propagator between
    /// two iterations) and its iteration limit.
    pub xca_tol: f64,
    pub xca_maxiter: usize,
    /// Normalization scheme of the engine behind `Solver::Xca`.
    pub xca_normalization: Normalization,
    /// The engine behind `Solver::Xca` ([`crate::xca_bridge::Engine`]),
    /// built by the constructors for that solver; `None` otherwise.
    pub xca: Option<crate::xca_bridge::Engine>,
    pub nt: usize,
    pub ntau: usize,
    pub beta: f64,
    pub h: f64,
    /// Gregory quadrature order / start-up window length (blueprint
    /// `kt`).
    pub kt: usize,
    /// Expansion order, interpreted by the selected [`Solver`]:
    /// [`Solver::Ppsc`] accepts 1 (NCA) and 2 (OCA); [`Solver::Xca`]
    /// accepts any order >= 1 (1 = XCA(1), the NCA equivalent, 2 =
    /// XCA(1)+XCA(2), the OCA equivalent, >= 3 = with the crossing
    /// topologies).
    pub order: usize,
    pub hs: HilbertSpace,
    pub ham: LocalHamiltonian,
    /// Pseudo-particle propagator per sector (matrix size = sector
    /// dimension, statistics sign = sector sign).
    pub pp_g: Vec<PseudoGreen>,
    /// Pseudo-particle self-energy per sector (zero until the NCA
    /// diagrams are attached in the next phase).
    pub pp_sigma: Vec<PseudoGreen>,
    /// Hamiltonian blocks `H_s(tstp)` per sector (blueprint
    /// `H` = list of `cntr::function`).
    pub h_func: Vec<TimeFunction>,
    /// Optional static boson bath (Holstein/Hirsch vertex): it feeds
    /// the NCA and OCA diagrams of `Solver::Ppsc`, the XCA diagrams in
    /// equilibrium at every order, and under `Solver::Xca` in real time
    /// the two-time kernels of the orders 1 and 2 (the chain evaluator
    /// of the orders >= 3 takes fermion lines only).
    pub boson: Option<crate::nca::BosonBath>,
    /// Density matrix per time step (`rho[tstp + 1][sector]`).
    pub rho: Vec<Vec<DenseMat>>,
    /// Pseudo-particle chemical potential.
    pub pp_mu: f64,
}

impl ImpuritySolver {
    /// Allocate the solver and fill the Hamiltonian time functions
    /// from `ham` for all `tstp = -1..=nt` (blueprint constructor +
    /// `update_hamiltonian`).
    ///
    /// Convenience entry point: `order <= 2` maps to
    /// [`Solver::Ppsc`] (1 = NCA, 2 = OCA), `order >= 3` maps to
    /// [`Solver::Xca`] (the pure XCA series). Use
    /// [`Self::with_solver`] to choose the family and the order
    /// explicitly.
    pub fn new(
        nt: usize,
        ntau: usize,
        beta: f64,
        h: f64,
        kt: usize,
        order: usize,
        hs: HilbertSpace,
        ham: LocalHamiltonian,
    ) -> Self {
        assert!(ntau >= 2, "ntau must be >= 2");
        assert!(beta > 0.0, "beta must be positive");
        let solver = if order <= 2 {
            Solver::Ppsc
        } else {
            Solver::Xca
        };
        let tmax = nt as f64 * h;
        let ns = hs.ns();
        let make_ppgf = |dim: usize, sig: Sign| {
            let c = Contour::new(nt as i64, ntau as i64, dim as i64, dim as i64, tmax, beta);
            PseudoGreen::new(&c, sig, Complex::ZERO)
        };
        let pp_g = hs.sectors.iter().map(|s| make_ppgf(s.dim, s.sig)).collect();
        let pp_sigma = hs.sectors.iter().map(|s| make_ppgf(s.dim, s.sig)).collect();
        let h_func = (0..ns)
            .map(|s| TimeFunction::zeros(nt, hs.sectors[s].dim, hs.sectors[s].dim))
            .collect();
        let rho = (0..nt + 2)
            .map(|_| {
                (0..ns)
                    .map(|s| DenseMat::zeros(hs.sectors[s].dim))
                    .collect()
            })
            .collect();
        let mut solver = ImpuritySolver {
            rt_twotime_tol: 1e-9,
            rt_twotime_max_rank: usize::MAX,
            rt_lines: std::cell::RefCell::new(LineCache::new()),
            chain_grid_warned: false,
            xca_w_max: XcaSettings::DEFAULT.w_max,
            xca_auto_w_max: XcaSettings::DEFAULT.auto_w_max,
            xca_eps: XcaSettings::DEFAULT.eps,
            xca_compress: XcaSettings::DEFAULT.compress,
            xca_hyb_tol: XcaSettings::DEFAULT.hyb_tol,
            xca_tol: XcaSettings::DEFAULT.tol,
            xca_maxiter: XcaSettings::DEFAULT.maxiter,
            xca_normalization: XcaSettings::DEFAULT.normalization,
            xca: None,
            solver,
            nt,
            ntau,
            beta,
            h,
            kt,
            order,
            hs,
            ham,
            pp_g,
            pp_sigma,
            h_func,
            rho,
            pp_mu: 0.0,
            boson: None,
        };
        solver.update_hamiltonian();
        solver.build_xca_engine();
        solver
    }

    /// Build the solver with an explicit solver-family/order selection.
    ///
    /// - `Solver::Ppsc` (PPSC-like native kernels): `order` 1 = NCA,
    ///   2 = NCA + OCA.
    /// - `Solver::Xca`: `order` 1 = XCA(1) (NCA equivalent), 2 =
    /// XCA(1)+XCA(2) (OCA equivalent), >= 3 = the full XCA series
    /// truncated at `order`. In equilibrium (the Matsubara step of
    /// [`Self::pp_step`]) every order is solved by the DLR engine
    /// ([`crate::xca_bridge::Engine`]) and the orders `1` and `2` agree
    /// with NCA and OCA up to the discretization of the grid. Real-time
    /// steps: orders 1 and 2 take the xca_rt kernels through the
    /// two-time separable lines of the bath components (no
    /// time-translation invariance needed); orders >= 3 the chain
    /// evaluator `xca_rt::chain` (blocks on the states of the sectors,
    /// single- and multi-band models; fermionic and bosonic bath
    /// lines), which reads every
    /// propagator and bath line as
    /// stored too.
    pub fn with_solver(
        nt: usize,
        ntau: usize,
        beta: f64,
        h: f64,
        kt: usize,
        solver: Solver,
        order: usize,
        hs: HilbertSpace,
        ham: LocalHamiltonian,
    ) -> Self {
        match solver {
            Solver::Ppsc => assert!(
                order == 1 || order == 2,
                "PPSC solver supports order 1 (NCA) and 2 (OCA)"
            ),
            Solver::Xca => assert!(order >= 1, "XCA solver needs order >= 1"),
            Solver::Ipt => {
                panic!("the IPT solver is a separate type: use ipt::IptSolver::with_solver")
            }
        }
        let mut s = Self::new(nt, ntau, beta, h, kt, order, hs, ham);
        s.solver = solver;
        s.build_xca_engine();
        s
    }

    /// Build the engine behind `Solver::Xca` (and drop it for the other
    /// solvers): the model on the DLR basis of cutoff `xca_w_max` and
    /// accuracy `xca_eps`, with the normalization scheme
    /// `xca_normalization`; under [`XcaSettings::auto_w_max`] the cutoff is
    /// raised to cover the largest level difference of the model first
    /// ([`Self::raise_xca_w_max`]). The imaginary-time grid must resolve the
    /// basis at the Matsubara step, `ntau >= beta xca_w_max`.
    fn build_xca_engine(&mut self) {
        self.xca = if self.solver == Solver::Xca {
            let mut engine = self.xca_engine(self.xca_w_max);
            if self.xca_auto_w_max && self.raise_xca_w_max(engine.largest_rate) {
                engine = self.xca_engine(self.xca_w_max);
            }
            Some(engine)
        } else {
            None
        };
    }

    /// The engine of the model on the DLR basis of cutoff `w_max` and
    /// accuracy `xca_eps`, with the normalization scheme in force.
    fn xca_engine(&self, w_max: f64) -> crate::xca_bridge::Engine {
        let mut engine = crate::xca_bridge::Engine::new(
            &self.hs,
            &self.ham,
            self.order,
            self.beta,
            w_max,
            self.xca_eps,
            self.ntau,
        )
        .unwrap_or_else(|e| panic!("Solver::Xca: {e}"));
        engine.normalization = self.xca_normalization;
        engine
    }

    /// [`XcaSettings::auto_w_max`]: raise `xca_w_max` to
    /// `max(xca_w_max, XCA_CUTOFF_MARGIN rate)`, `rate` the largest level
    /// difference of the model, as far as the imaginary-time grid resolves
    /// it (`ntau >= beta xca_w_max`). Whether the cutoff changed: the
    /// engine has to be rebuilt then.
    fn raise_xca_w_max(&mut self, rate: f64) -> bool {
        let covering = self.xca_w_max.max(XCA_CUTOFF_MARGIN * rate.max(0.0));
        let mut w_max = covering.min(self.ntau as f64 / self.beta);
        while self.beta * w_max > self.ntau as f64 {
            w_max = f64::from_bits(w_max.to_bits() - 1);
        }
        let changed = w_max > self.xca_w_max;
        if changed {
            self.xca_w_max = w_max;
        }
        changed
    }

    /// The imaginary-time grid and the DLR cutoff of `Solver::Xca` when
    /// they follow the model `(hs, ham)` at the order `order`: the cutoff
    /// covers the largest level difference `R` of the model without going
    /// below `w_max`, `max(w_max, 1.2 R)`, and the grid resolves it,
    /// `ntau = ceil(beta w_max)`. For
    /// `ImpuritySolver::with_solver(nt, ntau, beta, ..)` and
    /// `XcaSettings { w_max, .. }`: a solver built this way has a grid for
    /// [`XcaSettings::auto_w_max`] to act on.
    pub fn xca_grid_for(
        hs: &HilbertSpace,
        ham: &LocalHamiltonian,
        order: usize,
        beta: f64,
        w_max: f64,
    ) -> Result<(f64, usize), String> {
        let engine = crate::xca_bridge::Engine::new(
            hs,
            ham,
            order,
            beta,
            w_max,
            XcaSettings::DEFAULT.eps,
            0,
        )?;
        let w_max = w_max.max(XCA_CUTOFF_MARGIN * engine.largest_rate.max(0.0));
        Ok((w_max, ((beta * w_max).ceil() as usize).max(1)))
    }

    /// Apply the settings of `Solver::Xca`: the engine is rebuilt on the
    /// DLR basis of cutoff `w_max` and accuracy `eps`; the compression
    /// of the hybridization, the convergence criterion and iteration
    /// limit of the self-consistency and the normalization scheme take
    /// effect at the next Matsubara step. [`XcaSettings::DEFAULT`] is in
    /// place after construction.
    /// The two-time lines of the distinct bath functions of `sk` on the
    /// window `0..=n`, shared by the self-energy and the Green's functions
    /// of a step: every forward line is decomposed
    /// ([`LineCache::line`]); a backward fermion line is the mirror of the
    /// forward line of the same bath function
    /// ([`LineCache::mirror_line`]), which the driver keeps equal to its
    /// adjoint mirror; a boson line is decomposed like a forward one.
    fn rt_two_time_lines<'a>(
        &self,
        sk: &[xca_rt::skeleton::Line<'a>],
        n: usize,
    ) -> Vec<(&'a kadanoffbaym::types::ContourGreen, TwoTimeLine<'a>)> {
        let flavor = |v: &xca_rt::skeleton::Vertex| match v {
            xca_rt::skeleton::Vertex::Flavor(f) => Some(*f),
            _ => None,
        };
        let mut lines: Vec<(&kadanoffbaym::types::ContourGreen, TwoTimeLine)> = Vec::new();
        let mut cache = self.rt_lines.borrow_mut();
        for line in sk.iter().filter(|l| !l.backward) {
            if lines.iter().any(|(d, _)| std::ptr::eq(*d, line.delta)) {
                continue;
            }
            lines.push((
                line.delta,
                cache.line(line.delta, n, self.rt_twotime_tol, self.rt_twotime_max_rank),
            ));
        }
        for line in sk.iter().filter(|l| l.backward) {
            if lines.iter().any(|(d, _)| std::ptr::eq(*d, line.delta)) {
                continue;
            }
            // the forward line of the same bath function: the operators
            // at the ends of the backward one, swapped
            let forward = line
                .fermion
                .then(|| {
                    sk.iter().find(|f| {
                        !f.backward
                            && f.fermion
                            && flavor(&f.cre) == flavor(&line.ann)
                            && flavor(&f.ann) == flavor(&line.cre)
                    })
                })
                .flatten();
            let made = match forward {
                Some(f) => cache.mirror_line(
                    line.delta,
                    f.delta,
                    n,
                    self.rt_twotime_tol,
                    self.rt_twotime_max_rank,
                ),
                None => cache.line(line.delta, n, self.rt_twotime_tol, self.rt_twotime_max_rank),
            };
            lines.push((line.delta, made));
        }
        lines
    }

    /// Counters of the lines of the real-time steps, in the order
    /// decompositions from scratch, uses of a kept window, completed
    /// windows, failed completions, periodic rebuilds and backward lines
    /// made from their forward ones (the tests only).
    #[cfg(test)]
    pub(crate) fn rt_line_stats(&self) -> [usize; 6] {
        let c = self.rt_lines.borrow();
        [
            c.from_scratch,
            c.reused,
            c.extended,
            c.extend_failed,
            c.periodic,
            c.mirrored,
        ]
    }

    pub fn set_xca_settings(&mut self, settings: XcaSettings) {
        self.xca_w_max = settings.w_max;
        self.xca_auto_w_max = settings.auto_w_max;
        self.xca_eps = settings.eps;
        self.xca_compress = settings.compress;
        self.xca_hyb_tol = settings.hyb_tol;
        self.xca_tol = settings.tol;
        self.xca_maxiter = settings.maxiter;
        self.xca_normalization = settings.normalization;
        self.build_xca_engine();
    }

    /// The Matsubara step of `Solver::Xca`: the engine solves the
    /// pseudo-particle self-consistency for the hybridization `pp_ints`
    /// to convergence, and the solution replaces the Matsubara
    /// components of the propagator and the self-energy, `pp_mu`, and
    /// the density matrix. Returns the `dens, pp_mu = ...` log line
    /// (the density is 1 at self-consistency).
    fn xca_matsubara(&mut self, pp_ints: &[Hybridization]) -> String {
        let (iterations, diff, dens, pp_mu) = {
            let engine = self.xca.as_mut().expect("Solver::Xca without its engine");
            engine.tol = self.xca_tol;
            engine.maxiter = self.xca_maxiter;
            engine.hyb_tol = self.xca_compress.then_some(self.xca_hyb_tol);
            // the bosonic bath (Holstein) on the basis of the engine: the
            // lines enter the diagrams of every order
            let boson = self
                .boson
                .as_ref()
                .map(|bath| crate::xca_bridge::boson_on_basis(&engine.itops, bath, &engine.model))
                .transpose()
                .unwrap_or_else(|e| panic!("Solver::Xca: {e}"));
            let solution = engine
                .solve(pp_ints, boson.as_ref())
                .unwrap_or_else(|e| panic!("Solver::Xca: {e}"));
            (
                solution.iterations,
                solution.diff,
                engine.dens(),
                engine.pp_mu(),
            )
        };
        let engine = self.xca.as_ref().expect("Solver::Xca without its engine");
        engine.write_back(&mut self.pp_g, &mut self.pp_sigma);
        self.pp_mu = pp_mu;
        self.update_density_matrix(MATSUBARA);
        eprintln!("xca: {iterations} iterations, diff {diff:e}");
        // the premise of the real-time orders >= 3, said once, before a
        // real-time step stops on it
        if self.order >= 3 && !self.chain_grid_warned {
            let functions = self.sigma_chain_functions(pp_ints);
            if let Some(report) = self.chain_grid_report(pp_ints, &functions) {
                self.chain_grid_warned = true;
                eprintln!("xca: warning: the real-time steps will stop: {report}");
            }
        }
        dens_pp_mu_line(dens, pp_mu)
    }

    /// Attach (or detach) a static boson bath for Holstein/Hirsch
    /// calculations. The bath carries the coupling-scaled free phonon
    /// propagators and the diagonal vertex blocks; it contributes
    /// additional NCA/OCA/XCA diagrams to the pseudo-particle
    /// self-energies in [`Self::update_sigma`] and to the
    /// equilibrium single-particle Green's function.
    ///
    /// The diagram builders feed BOTH the forward `d0` and the
    /// backward `d0_cc` boson channel of the vertex. For bosons those
    /// two channels are the same physical line
    /// (`D(beta - tau) = D(tau)`, and the real-time mirror is the
    /// contour flip of the same propagator), so counting both would
    /// double the phonon self-energy and replace the Hamiltonian
    /// coupling `lambda` with `sqrt(2) lambda`. Each channel is
    /// therefore scaled by 1/2 on entry: the library convention is
    /// the physical `H_ph = omega0 b^dag b + lambda docc (b + b^dag)`
    /// with `lambda = g`. The PPSC Holstein driver counts the line
    /// twice, so reproducing it requires `g = sqrt(2) g_ppsc`.
    pub fn set_boson_bath(&mut self, bath: Option<crate::nca::BosonBath>) {
        // The real-time order gate lives in `update_sigma`
        // (`set_sigma_tstp_xca`: refused from the order 3 on); the
        // equilibrium engine takes the boson lines at every order.
        self.boson = bath.map(|mut b| {
            crate::boson::scale_boson_propagator(&mut b.d0, 0.5);
            crate::boson::scale_boson_propagator(&mut b.d0_cc, 0.5);
            b
        });
    }

    /// Fill `h_func[s](tstp)` from the local Hamiltonian for all
    /// sectors and `tstp = -1..=nt` (blueprint `update_hamiltonian`).
    pub fn update_hamiltonian(&mut self) {
        let ns = self.hs.ns();
        for s in 0..ns {
            for tstp in -1..=(self.nt as i64) {
                let blk = self.ham.sector_block(&self.hs, s, tstp);
                self.h_func[s].block_mut(tstp).copy_from_slice(blk.raw());
            }
        }
    }

    /// Atomic-limit initialization (blueprint `zeroth_order`):
    /// diagonalize `H_s(-1)` per sector, set the pseudo-particle
    /// chemical potential from the atomic partition function, and
    /// fill the Matsubara component with
    /// `mat[m] = V diag(-exp(-dtau m (E - pp_mu))) V^dagger` on the
    /// clean grid `dtau = beta / ntau`, `m = 0..=ntau`. Returns the
    /// `pp_dens, pp_mu = ...` log line.
    pub fn solve_atomic(&mut self) -> String {
        let _timed = crate::progress::Timed::new("solver", "solve_atomic");
        let ns = self.hs.ns();
        let mut evals: Vec<Vec<f64>> = Vec::with_capacity(ns);
        let mut evecs: Vec<DenseMat> = Vec::with_capacity(ns);
        let mut emin = f64::INFINITY;
        for s in 0..ns {
            let h0 = self.ham.sector_block(&self.hs, s, -1);
            let (w, v) = eigh(&h0);
            emin = emin.min(w[0]);
            evals.push(w);
            evecs.push(v);
        }

        // pp_dens = sum over ALL atomic eigenvalues of exp(-beta (E - emin))
        let mut pp_dens = 0.0;
        for w in &evals {
            for &e in w {
                pp_dens += (-self.beta * (e - emin)).exp();
            }
        }
        self.pp_mu = emin - pp_dens.ln() / self.beta;

        // Matsubara fill on the clean grid (see the struct docs on the
        // herm_matrix_matrix_ref convention)
        let dtau = self.beta / self.ntau as f64;
        for s in 0..ns {
            let d = self.pp_g[s].size1;
            for m in 0..=self.ntau {
                // D = diag(-exp(-dtau m (E - pp_mu)))
                let mut diag = DenseMat::zeros(d);
                for (i, &e) in evals[s].iter().enumerate() {
                    let x = -((-dtau) * m as f64 * (e - self.pp_mu)).exp();
                    diag.set(i, i, Complex::new(x, 0.0));
                }
                let g = evecs[s].mat_mul(&diag).mat_mul(&evecs[s].adjoint());
                self.pp_g[s].mat.block_mut(m).copy_from_slice(g.raw());
            }
        }
        pp_dens_pp_mu_line(pp_dens, self.pp_mu)
    }

    /// Initialize the `t = 0` row of every sector propagator from its
    /// Matsubara component (blueprint `init_real_time`).
    pub fn set_t0(&mut self) {
        for s in 0..self.hs.ns() {
            set_t0_from_mat_pseudo(&mut self.pp_g[s]);
        }
    }

    /// Sector density matrix at `tstp` (blueprint `density_matrix`):
    /// `-mat[ntau]` on the Matsubara axis, `i * sig * les(t, t)`
    /// otherwise.
    fn density_matrix(&self, s: usize, tstp: i64) -> DenseMat {
        let g = &self.pp_g[s];
        let d = g.size1;
        if tstp == MATSUBARA {
            let mut rho = DenseMat::from_slice(d, d, g.mat.block(self.ntau));
            for z in rho.raw_mut() {
                *z = -*z;
            }
            rho
        } else {
            let fac = Complex::I * Complex::new(g.sign.as_i64() as f64, 0.0);
            let mut rho = DenseMat::from_slice(d, d, g.less.raw_block_at(tstp, tstp));
            for z in rho.raw_mut() {
                *z = fac * *z;
            }
            rho
        }
    }

    /// Refresh `rho[tstp + 1]` for all sectors (blueprint
    /// `update_density_matrix`).
    pub fn update_density_matrix(&mut self, tstp: i64) {
        assert!(
            (-1..=(self.nt as i64)).contains(&tstp),
            "update_density_matrix: tstp out of range"
        );
        for s in 0..self.hs.ns() {
            self.rho[(tstp + 1) as usize][s] = self.density_matrix(s, tstp);
        }
    }

    /// Normalize the Matsubara components so that the pseudo-particle
    /// density becomes one and shift `pp_mu` accordingly (blueprint
    /// `normalize_ppgfs_mat`: rescale `m = 0..=ntau` with the clean
    /// grid `dtau = beta / ntau`). Returns the `dens, pp_mu = ...`
    /// log line (with the pre-normalization density, like the C++
    /// print).
    pub fn normalize_ppgf(&mut self) -> String {
        let mut dens = 0.0;
        for s in 0..self.hs.ns() {
            dens += self.density_matrix(s, MATSUBARA).trace().re;
        }
        assert!(dens > 0.0, "normalize_ppgf: cannot normalize dens <= 0");

        let dlam = -dens.ln() / self.beta;
        let dtau = self.beta / self.ntau as f64;
        for s in 0..self.hs.ns() {
            for m in 0..=self.ntau {
                let f = Complex::new((dlam * dtau * m as f64).exp(), 0.0);
                for z in self.pp_g[s].mat.block_mut(m) {
                    *z = *z * f;
                }
            }
        }
        self.pp_mu += dlam;
        dens_pp_mu_line(dens, self.pp_mu)
    }

    /// Symmetrize the Matsubara component
    /// `mat[m] = 0.5 * (mat[m] + mat[m]^dag)` for `m = 0..=ntau`
    /// (blueprint `force_matsubara_hermitian`).
    fn force_matsubara_hermitian(g: &mut PseudoGreen, ntau: usize) {
        for m in 0..=ntau {
            let d = g.size1;
            let a = DenseMat::from_slice(d, d, g.mat.block(m));
            let mut out = a.clone();
            out.axpy(1.0, &a.adjoint());
            out.scale(0.5);
            g.mat.block_mut(m).copy_from_slice(out.raw());
        }
    }

    /// Solve the pseudo-particle Dyson equation for all sectors at
    /// `tstp` (blueprint `solve_pp_dyson` window dispatch:
    /// `-1` Matsubara, `0` t0-from-mat, `1..=kt` start window,
    /// `> kt` single time step).
    pub fn solve_dyson(&mut self, tstp: i64) {
        let integ = Integrator::new(self.kt as i64);
        for s in 0..self.hs.ns() {
            if tstp == MATSUBARA {
                Self::force_matsubara_hermitian(&mut self.pp_sigma[s], self.ntau);
                let d = self.pp_g[s].size1;
                let h0 = DenseMat::from_slice(d, d, self.h_func[s].block(MATSUBARA));
                pseudo_dyson_mat(
                    &mut self.pp_g[s],
                    self.pp_mu,
                    &h0,
                    &self.pp_sigma[s],
                    &integ,
                    self.beta,
                );
                Self::force_matsubara_hermitian(&mut self.pp_g[s], self.ntau);
            } else if tstp == 0 {
                set_t0_from_mat_pseudo(&mut self.pp_g[s]);
            } else if tstp <= self.kt as i64 {
                pseudo_dyson_start(
                    &mut self.pp_g[s],
                    self.pp_mu,
                    &self.h_func[s],
                    &self.pp_sigma[s],
                    &integ,
                    self.beta,
                    self.h,
                );
            } else {
                pseudo_dyson_timestep(
                    tstp,
                    &mut self.pp_g[s],
                    self.pp_mu,
                    &self.h_func[s],
                    &self.pp_sigma[s],
                    &integ,
                    self.beta,
                    self.h,
                    None,
                );
            }
        }
    }

    /// Real-time self-energy of `Solver::Xca` at `tstp`: orders 1 and
    /// 2 through the two-time separable lines of the bath components
    /// ([`TwoTimeLine`]), one line per distinct component on the
    /// window `0..=max(tstp, kt)` (the order-2 families sample up to
    /// `kt`), shared by all the diagrams of that component. Fermion
    /// channels and boson lines are read as stored (no fit, no
    /// time-translation invariance). The lines are kept across the
    /// steps ([`LineCache`]): a step completes them from the window of
    /// the previous one by the new row of the bath, and the
    /// single-particle Green's functions of the step share them.
    fn set_sigma_tstp_xca(&mut self, tstp: i64, pp_ints: &[Hybridization]) {
        // fresh timestep: zero the touched rows (the stock
        // set_sigma_tstp semantics; the evaluators accumulate only)
        for si in 0..self.hs.ns() {
            for j in 0..=tstp {
                for z in self.pp_sigma[si].ret.raw_block_at_mut(tstp, j) {
                    *z = Complex::ZERO;
                }
                for z in self.pp_sigma[si].less.raw_block_at_mut(j, tstp) {
                    *z = Complex::ZERO;
                }
            }
            for m in 0..=(self.pp_sigma[si].ntau as i64) {
                for z in self.pp_sigma[si].lmix.raw_block_at_mut(tstp, m) {
                    *z = Complex::ZERO;
                }
            }
        }
        let n = tstp.max(self.kt as i64) as usize;
        let sk = xca_rt::skeleton::lines(pp_ints, self.boson.as_ref());
        let lines = self.rt_two_time_lines(&sk, n);
        let line_of = |delta: &kadanoffbaym::types::ContourGreen| {
            &lines
                .iter()
                .find(|(d, _)| std::ptr::eq(*d, delta))
                .expect("every skeleton line has a two-time line")
                .1
        };
        let pp_g = &self.pp_g;
        let h = self.h;
        for d in &xca_rt::skeleton::sigma1(&self.hs, &sk) {
            xca_rt::eval1::add_sigma_tstp_xca1_twotime_line(
                tstp,
                d,
                pp_g,
                line_of(d.delta),
                &mut self.pp_sigma,
            );
        }
        if self.order >= 2 {
            let integ = Integrator::new(self.kt as i64);
            let beta = self.beta;
            let kt = self.kt as i64;
            for d in &xca_rt::skeleton::sigma2(&self.hs, &sk) {
                xca_rt::eval2::add_sigma_tstp_xca2_twotime_line(
                    tstp,
                    d,
                    pp_g,
                    beta,
                    h,
                    kt,
                    &integ,
                    line_of(d.lam1),
                    line_of(d.lam2),
                    &mut self.pp_sigma,
                );
            }
        }
        if self.order >= 3 {
            // the crossing orders: the chain evaluator, every
            // propagator and bath line fitted once on the window
            let integ = Integrator::new(self.kt as i64);
            let mut cache = xca_rt::arc::WeightCache::new(self.h, self.beta / self.ntau as f64);
            let mut sks = Vec::new();
            for m in 3..=self.order {
                for d in &xca_rt::skeleton::sigma_m(&self.hs, &sk, m) {
                    sks.push(xca_rt::chain::SigmaSkeleton::from_sigma_m(d, &self.pp_g));
                }
            }
            // the grid of the solver must resolve the Matsubara components
            // the chains read: said before anything is fitted
            let functions = self.chain_functions(pp_ints, sks.iter().map(|sk| &sk.chain));
            if let Some(report) = self.chain_grid_report(pp_ints, &functions) {
                panic!("{report}");
            }
            xca_rt::chain::add_sigma_tstp_chain(
                tstp,
                &sks,
                self.beta,
                self.kt as i64,
                &integ,
                &mut cache,
                self.rt_twotime_tol,
                self.rt_twotime_max_rank,
                &mut self.pp_sigma,
            );
        }
    }

    /// Real-time steps need `nt >= kt`: the start window solves the
    /// steps `0..=kt` on the contour, and the real-time kernels of
    /// `Solver::Xca` read the bath on the window `0..=max(tstp, kt)`,
    /// so a contour with fewer time points than the integration order
    /// lacks the rows they need (an equilibrium-only run may use any
    /// `nt`; the native kernels of `Solver::Ppsc` read the rows up to
    /// `tstp` only).
    fn check_real_time_grid(&self) {
        assert!(
            self.nt as i64 >= self.kt as i64,
            "real-time steps need nt >= kt (the start window covers 0..=kt): nt = {}, kt = {}",
            self.nt,
            self.kt
        );
    }

    /// The propagators and the bath lines the self-energy skeletons of
    /// the orders >= 3 read (those of [`Self::set_sigma_tstp_xca`]), for
    /// [`Self::chain_grid_report`]: the sectors of the propagators and
    /// the channels of the lines, read along the chain.
    fn sigma_chain_functions(&self, pp_ints: &[Hybridization]) -> ChainFunctions {
        let sk = xca_rt::skeleton::lines(pp_ints, self.boson.as_ref());
        let mut out: ChainFunctions = Default::default();
        for m in 3..=self.order {
            for d in &xca_rt::skeleton::sigma_m(&self.hs, &sk, m) {
                out.0.extend(d.gs.iter().copied());
                for (_, _, delta) in &d.lines {
                    out.1.insert((self.chain_channel(pp_ints, *delta), false));
                }
            }
        }
        out
    }

    /// The channel of the bath line `delta` for [`ChainFunctions`]: its
    /// index in `pp_ints`, or, for a bosonic line of the bath, the one
    /// behind those of `pp_ints` (`d0`, then `d0_cc`).
    fn chain_channel(
        &self,
        pp_ints: &[Hybridization],
        delta: &kadanoffbaym::types::ContourGreen,
    ) -> usize {
        if let Some(c) = pp_ints.iter().position(|h| std::ptr::eq(h.delta, delta)) {
            return c;
        }
        let bath = self
            .boson
            .as_ref()
            .expect("every skeleton line is a channel");
        let c = if std::ptr::eq(&bath.d0, delta) {
            0
        } else if std::ptr::eq(&bath.d0_cc, delta) {
            1
        } else {
            panic!("every skeleton line is a channel")
        };
        pp_ints.len() + c
    }

    /// [`Self::sigma_chain_functions`] of chains built already (the
    /// skeletons of a step, the loops of the Green's functions): the
    /// propagators of the chains, found among `pp_g`, and their bath
    /// lines, read running back when the chain orders the start of a
    /// line behind its end.
    fn chain_functions<'a>(
        &self,
        pp_ints: &[Hybridization],
        chains: impl Iterator<Item = &'a xca_rt::arc::Chain<'a>>,
    ) -> ChainFunctions {
        let mut out: ChainFunctions = Default::default();
        for sk in chains {
            for g in &sk.gs {
                let s = self
                    .pp_g
                    .iter()
                    .position(|p| std::ptr::eq(p, *g))
                    .expect("the propagator of a chain is one of the solver");
                out.0.insert(s);
            }
            for &(start, end, delta) in &sk.lines {
                out.1
                    .insert((self.chain_channel(pp_ints, delta), start > end));
            }
        }
        out
    }

    /// `None` when the imaginary-time grid of the solver resolves the
    /// Matsubara component ([`xca_rt::chain::matsubara_resolved`]) of
    /// every propagator and every bath line of `functions`; otherwise
    /// the report of the chain evaluator of the orders >= 3, which stops
    /// on such a component: the components the grid does not resolve and
    /// the smallest imaginary-time grid that resolves all of them. The
    /// report is taken before anything is fitted. On the grid of the
    /// solver the components are those the evaluator reads; on a finer
    /// grid they are those of the solution of the engine, which
    /// represents the propagators and the hybridization in its DLR
    /// basis and a bosonic line by its Einstein pole form: the smallest
    /// grid is the first, one point beyond the grid of the solver, on
    /// which every component is resolved.
    fn chain_grid_report(
        &self,
        pp_ints: &[Hybridization],
        functions: &ChainFunctions,
    ) -> Option<String> {
        let (props, deltas) = functions;
        let (beta, eps, ntau) = (self.beta, self.rt_twotime_tol, self.ntau);
        let engine = self.xca.as_ref().expect("Solver::Xca without its engine");
        let n = engine.model.fock.n;
        // the bosonic lines of the bath behind the channels of `pp_ints`
        let boson: [Option<&kadanoffbaym::types::ContourGreen>; 2] = self
            .boson
            .as_ref()
            .map_or([None; 2], |b| [Some(&b.d0), Some(&b.d0_cc)]);
        // the channels of the lines with the entry of the hybridization
        // they fill (the flavour a line creates and the one it
        // annihilates; none for a bosonic line), whether they run
        // backward, whether the chain reads them running back, and the
        // two-point function itself
        let channels: Vec<(
            usize,
            Option<usize>,
            bool,
            bool,
            &kadanoffbaym::types::ContourGreen,
        )> = deltas
            .iter()
            .map(|&(c, back)| match pp_ints.get(c) {
                Some(h) => {
                    let (cre, ann) = if h.backward {
                        (h.op_cre_fl, h.op_ann_fl - n)
                    } else {
                        (h.op_cre_fl - n, h.op_ann_fl)
                    };
                    (c, Some(cre * n + ann), h.backward, back, h.delta)
                }
                None => {
                    let g = boson[c - pp_ints.len()]
                        .expect("every channel is a hybridization or a bosonic line");
                    (c, None, false, back, g)
                }
            })
            .collect();
        // the Matsubara component of every propagator (element by
        // element) and of every line on the grid of `points`
        // imaginary-time points: what it belongs to (a propagator: the
        // sector; a line: the channel) and the values on the distances.
        // On the grid of the solver they are those the evaluator reads;
        // on a finer grid `coefs` is the hybridization on the basis of
        // the engine ([`crate::xca_bridge::hybridization_on_basis`]).
        let components = |points: usize,
                          coefs: &[Vec<Complex>],
                          einstein: &[(f64, f64, f64)]|
         -> Vec<(usize, bool, Vec<Complex>)> {
            let mut out = Vec::new();
            // the propagators: as stored on the grid of the solver, as
            // the engine represents them on a finer one
            let stored: Vec<Vec<Complex>> = if points == ntau {
                props
                    .iter()
                    .map(|&s| self.pp_g[s].mat.raw().to_vec())
                    .collect()
            } else {
                let taus: Vec<f64> = (0..=points)
                    .map(|m| beta * m as f64 / points as f64)
                    .collect();
                let g = crate::xca_bridge::evaluate(
                    &engine.itops,
                    &engine.model.fock,
                    &engine.solution.ppgf,
                    &taus,
                );
                props
                    .iter()
                    .map(|&s| {
                        let b = engine
                            .model
                            .sector_of_block
                            .iter()
                            .position(|&t| t == s)
                            .expect("every sector has a block");
                        g[b].clone()
                    })
                    .collect()
            };
            for (raw, &s) in stored.iter().zip(props) {
                let d = self.pp_g[s].size1;
                for e in 0..d * d {
                    out.push((s, false, (0..=points).map(|m| raw[m * d * d + e]).collect()));
                }
            }
            for &(c, ab, backward, back, g) in &channels {
                let series: Vec<Complex> = if points == ntau {
                    g.mat.raw()[..=points].to_vec()
                } else if let Some(ab) = ab {
                    let value = |tau: f64| -> Complex {
                        engine
                            .itops
                            .basis(tau)
                            .iter()
                            .zip(coefs)
                            .map(|(&phi, c)| phi * c[ab])
                            .sum()
                    };
                    (0..=points)
                        .map(|m| {
                            let t = beta * m as f64 / points as f64;
                            if backward { -value(beta - t) } else { value(t) }
                        })
                        .collect()
                } else {
                    // a bosonic line: its Einstein pole form
                    let &(omega, a, b) = &einstein[c - pp_ints.len()];
                    (0..=points)
                        .map(|m| {
                            let t = beta * m as f64 / points as f64;
                            Complex::new(a * (-omega * t).exp() + b * (omega * t).exp(), 0.0)
                        })
                        .collect()
                };
                // a line the chain reads running back: the reference
                // reads the stored one with the opposite orientation
                let series = if back {
                    let sign = g.sign.as_i64() as f64;
                    series.iter().rev().map(|z| sign * *z).collect()
                } else {
                    series
                };
                out.push((c, true, series));
            }
            out
        };
        // the components of the grid `points` does not resolve: the
        // propagators by sector and the lines by channel
        let unresolved = |points: usize,
                          coefs: &[Vec<Complex>],
                          einstein: &[(f64, f64, f64)]|
         -> ChainFunctions {
            let mut out: ChainFunctions = Default::default();
            for (k, is_line, c) in components(points, coefs, einstein) {
                if !xca_rt::chain::matsubara_resolved(&c, points, beta, eps) {
                    if is_line {
                        out.1.insert((k, false));
                    } else {
                        out.0.insert(k);
                    }
                }
            }
            out
        };
        let bad = unresolved(ntau, &[], &[]);
        let coarse = bad.0.len() + bad.1.len();
        if coarse == 0 {
            return None;
        }
        // the hybridization on the grid of the solver, on the basis of the engine
        let coefs: Vec<Vec<Complex>> = if channels.is_empty() {
            Vec::new()
        } else {
            let delta = crate::xca_bridge::hybridization_on_grid(pp_ints, n, ntau)
                .unwrap_or_else(|e| panic!("Solver::Xca: {e}"));
            crate::xca_bridge::hybridization_on_basis(&engine.itops, &delta)
                .unwrap_or_else(|e| panic!("Solver::Xca: {e}"))
                .1
        };
        // the bosonic lines by the Einstein pole form fitted on the grid
        // of the solver, the form the engine represents them by
        let einstein: Vec<(f64, f64, f64)> = if boson[0].is_none() {
            Vec::new()
        } else {
            let taus: Vec<f64> = (0..=ntau).map(|m| beta * m as f64 / ntau as f64).collect();
            boson
                .iter()
                .map(|g| {
                    let reals: Vec<f64> = (0..=ntau)
                        .map(|m| g.expect("the two bosonic lines").mat.block(m)[0].re)
                        .collect();
                    crate::xca_dlr::boson::BosonLine::fit_einstein(&taus, &reals, self.xca_w_max)
                        .unwrap_or_else(|e| panic!("Solver::Xca: {e}"))
                })
                .collect()
        };
        // the smallest grid that resolves every component: a grid that
        // does is found by doubling, then the first one is taken from
        // one point beyond the grid of the solver
        let mut bound = 2 * ntau;
        while unresolved(bound, &coefs, &einstein) != Default::default() {
            assert!(
                bound < 64 * ntau.max(64),
                "Solver::Xca: no imaginary-time grid up to {} points resolves the Matsubara components of the orders >= 3 as the engine represents them (the largest level difference of the model or a bath pole lies beyond the DLR cutoff xca_w_max = {})",
                bound,
                self.xca_w_max
            );
            bound *= 2;
        }
        let least = (ntau + 1..bound)
            .find(|&points| unresolved(points, &coefs, &einstein) == Default::default())
            .unwrap_or(bound);
        let (mut what, lines) = (
            Vec::new(),
            bad.1.iter().map(|&(c, _)| c).collect::<Vec<_>>(),
        );
        if !bad.0.is_empty() {
            what.push(format!("the propagators of the sectors {:?}", bad.0));
        }
        if !lines.is_empty() {
            what.push(format!("the bath lines {lines:?}"));
        }
        Some(format!(
            "Solver::Xca: the real-time orders >= 3 need an imaginary-time grid that resolves the Matsubara components: {ntau} points cannot represent {coarse} of them within a hundredfold the tolerance {eps:.1e} by a well-determined fit ({}); the smallest imaginary-time grid that resolves all of them has {least} points (the solution of the engine sampled on finer grids, as its DLR cutoff xca_w_max = {} represents it): raise `ntau` to at least {least} or loosen `rt_twotime_tol`",
            what.join(" and "),
            self.xca_w_max
        ))
    }

    /// Refresh the pseudo-particle self-energies at `tstp` (blueprint
    /// `update_sigma`): Matsubara axis or real-time kernels, dispatched
    /// on `tstp`; the real-time kernels are the NCA/OCA ones under
    /// `Solver::Ppsc` and [`Self::set_sigma_tstp_xca`] under
    /// `Solver::Xca`.
    pub fn update_sigma(&mut self, tstp: i64, pp_ints: &[Hybridization]) {
        if tstp == MATSUBARA {
            match self.solver {
                Solver::Ppsc => {
                    assert!(
                        self.order == 1 || self.order == 2,
                        "PPSC solver supports order 1 (NCA) and 2 (OCA)"
                    );
                    nca::set_sigma_mat(&self.hs, &self.pp_g, pp_ints, &mut self.pp_sigma);
                    if let Some(bath) = &self.boson {
                        nca::add_boson_sigma_mat(bath, &self.pp_g, &mut self.pp_sigma);
                    }
                    if self.order == 2 {
                        self.add_sigma_mat_oca(pp_ints);
                    }
                }
                Solver::Xca => {
                    // the Matsubara self-energy is the self-consistent
                    // solution of the engine, written back by `pp_step`
                    panic!(
                        "Solver::Xca: the Matsubara self-energy is the self-consistent solution of `pp_step`; `update_sigma` has no Matsubara step for it"
                    );
                }
                Solver::Ipt => panic!("ImpuritySolver cannot run the IPT solver"),
            }
        } else {
            if matches!(self.solver, Solver::Xca) {
                self.check_real_time_grid();
                self.set_sigma_tstp_xca(tstp, pp_ints);
                return;
            }
            assert!(
                self.order == 1 || self.order == 2,
                "PPSC solver supports order 1 (NCA) and 2 (OCA)"
            );
            nca::set_sigma_tstp(tstp, &self.hs, &self.pp_g, pp_ints, &mut self.pp_sigma);
            if let Some(bath) = &self.boson {
                nca::add_boson_sigma_tstp(tstp, bath, &self.pp_g, &mut self.pp_sigma);
            }
            if self.order >= 2 {
                let channels = oca::channels_with_bath(pp_ints, self.boson.as_ref());
                let diagrams = oca::build_sigma_diagrams_oca_channels(&self.hs, &channels);
                let integ = Integrator::new(self.kt as i64);
                let pp_g = &self.pp_g;
                let beta = self.beta;
                let h = self.h;
                let kt = self.kt as i64;
                if std::env::var("NQIST_SKIP_OCA_SIGMA").is_ok() {
                    static WARNED: std::sync::Once = std::sync::Once::new();
                    WARNED.call_once(|| {
                        eprintln!(
                            "warning: NQIST_SKIP_OCA_SIGMA is set: the real-time OCA self-energy kernel is disabled (diagnostic switch)"
                        );
                    });
                }
                for d in &diagrams {
                    if std::env::var("NQIST_SKIP_OCA_SIGMA").is_err() {
                        oca::add_sigma_tstp_oca(
                            tstp,
                            d,
                            pp_g,
                            beta,
                            h,
                            kt,
                            &integ,
                            &mut self.pp_sigma,
                        );
                    }
                }
            }
        }
    }

    /// OCA Matsubara self-energy contribution (order = 2), added on
    /// top of the NCA values (blueprint `add_to_pp_self_energy`).
    fn add_sigma_mat_oca(&mut self, pp_ints: &[Hybridization]) {
        let channels = oca::channels_with_bath(pp_ints, self.boson.as_ref());
        let diagrams = oca::build_sigma_diagrams_oca_channels(&self.hs, &channels);
        let integ = Integrator::new(self.kt as i64);
        let hs_ptr = &self.hs;
        let pp_g = &self.pp_g;
        let beta = self.beta;
        let kt = self.kt as i64;
        for d in &diagrams {
            oca::add_sigma_mat_oca(d, pp_g, beta, kt, &integ, &mut self.pp_sigma);
        }
        let _ = hs_ptr;
    }

    /// Matsubara component of the NCA single-particle Green's
    /// functions per GF vertex (blueprint `get_spgf` at `tstp = -1`).
    pub fn get_spgf_mat(&self, verts: &[GfVertex], pp_ints: &[Hybridization]) -> Vec<Vec<Complex>> {
        let _timed = crate::progress::Timed::new("solver", "get_spgf_mat");
        match self.solver {
            Solver::Ppsc => {
                assert!(
                    self.order == 1 || self.order == 2,
                    "PPSC solver supports order 1 (NCA) and 2 (OCA)"
                );
                let mut out = nca::gf_mat(&self.hs, &self.pp_g, verts);
                if self.order == 2 {
                    let integ = Integrator::new(self.kt as i64);
                    let mut oca_part = vec![vec![Complex::ZERO; self.ntau + 1]; verts.len()];
                    oca::add_gf_mat_oca(
                        &self.hs,
                        &self.pp_g,
                        verts,
                        pp_ints,
                        self.boson.as_ref(),
                        self.beta,
                        self.kt as i64,
                        &integ,
                        &mut oca_part,
                    );
                    for (o, add) in out.iter_mut().zip(&oca_part) {
                        for q in 0..o.len() {
                            o[q] += add[q];
                        }
                    }
                }
                out
            }
            Solver::Xca => {
                // the Green's function of the solution of the last
                // Matsubara step, for the hybridization and the bosonic
                // bath of that step
                self.xca
                    .as_ref()
                    .expect("Solver::Xca without its engine")
                    .green_on_grid(verts)
                    .unwrap_or_else(|e| panic!("Solver::Xca: {e}"))
            }
            Solver::Ipt => panic!("ImpuritySolver cannot run the IPT solver"),
        }
    }

    /// The one-time correlators `<T A_i(tau_m) B_j(0)>` of the solution
    /// of the last Matsubara step on the imaginary-time grid, `m = 0..=ntau`
    /// (`Solver::Xca`): one row per `tau_m`, one column per pair `(i, j)`
    /// of the operators ([`crate::xca_bridge::Operator`]).
    pub fn get_correlator(
        &self,
        ops_tau: &[&crate::xca_bridge::Operator],
        ops_0: &[&crate::xca_bridge::Operator],
    ) -> Result<Vec<Vec<Complex>>, String> {
        let engine = self
            .xca
            .as_ref()
            .ok_or_else(|| "one-time correlators need Solver::Xca".to_string())?;
        engine.correlator_on_grid(ops_tau, ops_0)
    }

    /// The default set of one-time correlators of the model
    /// ([`crate::xca_bridge::default_correlators`]): `(name, one row per
    /// tau_m)` of `<T A(tau_m) B(0)>`.
    pub fn get_default_correlators(&self) -> Result<Vec<(String, Vec<Complex>)>, String> {
        let set = crate::xca_bridge::default_correlators(&self.hs)?;
        use crate::xca_bridge::Operator;
        let (ops_tau, ops_0): (Vec<&Operator>, Vec<&Operator>) = (
            set.iter().map(|(_, a, _)| a).collect(),
            set.iter().map(|(_, _, b)| b).collect(),
        );
        let rows = self.get_correlator(&ops_tau, &ops_0)?;
        let pairs = ops_0.len();
        Ok(set
            .iter()
            .enumerate()
            .map(|(i, (name, _, _))| {
                (
                    name.clone(),
                    rows.iter().map(|row| row[i * pairs + i]).collect(),
                )
            })
            .collect())
    }

    /// Real-time two-time correlators of the operator pairs
    /// `(A, B) = (ops_tau[k], ops_0[k])` at the real-time step `tstp >= 0`
    /// (`Solver::Xca`): one step per pair, the loops of the orders 1 to
    /// `order` through the chain evaluator of `xca_rt::chain` on the
    /// propagators and the bath of the last step, like the crossing
    /// orders of [`Self::get_spgf`]. The operators of a pair must share
    /// one fermion parity. The components are those of a Green's
    /// function with `A` and `B` in the roles of the annihilation and
    /// the creation operator (`s = -1` for a fermionic pair, `+1` for a
    /// bosonic one), stored the way the steps of [`Self::get_spgf`] are:
    /// `less(j, tstp) = i <B(t_tstp) A(t_j)>`;
    /// `ret(tstp, j) - conj(less(j, tstp)) = i s <A(t_tstp) B(t_j)>`;
    /// `lmix(0, ntau - m)` is the conjugate of
    /// `i s <T A(tau_m) B(t_tstp)>`. For a fermionic pair (the
    /// annihilation and the creation operator of a mode) these are the
    /// lesser, the greater (so the retarded) component and the Matsubara
    /// axis of the Green's function of the mode. The imaginary-time grid
    /// of the solver must resolve the Matsubara components the loops
    /// read (the error is the report of the chain evaluator).
    pub fn get_correlator_tstp(
        &self,
        ops_tau: &[&crate::xca_bridge::Operator],
        ops_0: &[&crate::xca_bridge::Operator],
        tstp: i64,
        pp_ints: &[Hybridization],
    ) -> Result<Vec<GreenTimeStep>, String> {
        if !matches!(self.solver, Solver::Xca) {
            return Err("two-time correlators in real time need Solver::Xca".to_string());
        }
        if ops_tau.len() != ops_0.len() {
            return Err(format!(
                "correlators: {} operators at the time tau against {} at the time 0",
                ops_tau.len(),
                ops_0.len()
            ));
        }
        if tstp < 0 {
            return Err(format!(
                "correlators: the step {tstp} is not on the real-time axis"
            ));
        }
        let contour = Contour::new(
            self.nt as i64,
            self.ntau as i64,
            1,
            1,
            self.nt as f64 * self.h,
            self.beta,
        );
        self.check_real_time_grid();
        self.get_correlator_xca(&contour, ops_tau, ops_0, tstp, pp_ints)
    }

    /// The default set of two-time correlators of the model
    /// ([`crate::xca_bridge::default_correlators`]) at the real-time
    /// step `tstp` ([`Self::get_correlator_tstp`]): `(name, step)` per
    /// pair.
    pub fn get_default_correlators_tstp(
        &self,
        tstp: i64,
        pp_ints: &[Hybridization],
    ) -> Result<Vec<(String, GreenTimeStep)>, String> {
        use crate::xca_bridge::Operator;
        let set = crate::xca_bridge::default_correlators(&self.hs)?;
        let (ops_tau, ops_0): (Vec<&Operator>, Vec<&Operator>) = (
            set.iter().map(|(_, a, _)| a).collect(),
            set.iter().map(|(_, _, b)| b).collect(),
        );
        let steps = self.get_correlator_tstp(&ops_tau, &ops_0, tstp, pp_ints)?;
        Ok(set
            .iter()
            .map(|(name, _, _)| name.clone())
            .zip(steps)
            .collect())
    }

    /// Real-time single-particle Green's functions per GF vertex at
    /// `tstp >= 0` (blueprint `get_spgf`): the NCA/OCA kernels under
    /// `Solver::Ppsc`, the xca_rt kernels under `Solver::Xca`
    /// ([`Self::get_spgf_xca`]).
    pub fn get_spgf(
        &self,
        verts: &[GfVertex],
        tstp: i64,
        pp_ints: &[Hybridization],
    ) -> Vec<GreenTimeStep> {
        let _timed = (tstp > self.kt as i64)
            .then(|| crate::progress::Timed::new("solver", format!("get_spgf(tstp={tstp})")));
        let contour = Contour::new(
            self.nt as i64,
            self.ntau as i64,
            1,
            1,
            self.nt as f64 * self.h,
            self.beta,
        );
        if matches!(self.solver, Solver::Xca) {
            self.check_real_time_grid();
            return self.get_spgf_xca(&contour, verts, tstp, pp_ints);
        }
        let mut out = nca::gf_tstp(&contour, tstp, &self.hs, &self.pp_g, verts);
        // OCA vertex diagrams for every order >= 2. The m >= 3
        // single-particle diagrams are not implemented in real time,
        // so order >= 3 uses the same NCA + OCA closure (the XCA
        // self-energy still enters through `pp_g`).
        if self.order >= 2 {
            let channels = oca::channels_with_bath(pp_ints, self.boson.as_ref());
            let diagrams = oca::build_gf_diagrams_oca_channels(&self.hs, verts, &channels);
            let integ = Integrator::new(self.kt as i64);
            let pp_g = &self.pp_g;
            let beta = self.beta;
            let h = self.h;
            let kt = self.kt as i64;
            if std::env::var("NQIST_SKIP_OCA_GF").is_ok() {
                static WARNED: std::sync::Once = std::sync::Once::new();
                WARNED.call_once(|| {
                    eprintln!(
                        "warning: NQIST_SKIP_OCA_GF is set: the real-time OCA vertex-correction kernel is disabled (diagnostic switch)"
                    );
                });
            }
            for d in &diagrams {
                if std::env::var("NQIST_SKIP_OCA_GF").is_err() {
                    oca::add_gf_tstp_oca(tstp, d, pp_g, beta, h, kt, &integ, &mut out[d.vertex]);
                }
            }
        }
        out
    }

    /// Real-time single-particle Green's functions per GF vertex of
    /// `Solver::Xca` at `tstp >= 0`: the bare chains and the vertex
    /// corrections of `xca_rt::skeleton::green2`, each read through a
    /// two-time separable line of its bath component on `0..=max(tstp, kt)`
    /// (fermion and boson lines alike), the lines kept across the
    /// steps ([`LineCache`]), shared with the self-energy of the step;
    /// for `order >= 3` the loops of the crossing orders through the
    /// chain evaluator of `xca_rt::chain` on the same propagators
    /// (blocks on the states of the sectors), fermion and boson lines
    /// alike.
    fn get_spgf_xca(
        &self,
        contour: &Contour,
        verts: &[GfVertex],
        tstp: i64,
        pp_ints: &[Hybridization],
    ) -> Vec<GreenTimeStep> {
        let sk = xca_rt::skeleton::lines(pp_ints, self.boson.as_ref());
        let n = tstp.max(self.kt as i64) as usize;
        let lines = self.rt_two_time_lines(&sk, n);
        let integ = Integrator::new(self.kt as i64);
        let mut out = xca_rt::green::green_tstp(
            contour,
            tstp,
            &self.hs,
            &self.pp_g,
            verts,
            self.order.min(2),
            &sk,
            &lines,
            self.beta,
            self.h,
            self.kt as i64,
            &integ,
        );
        if self.order >= 3 {
            // the crossing orders: the chain evaluator of the loops,
            // every propagator and bath line fitted once on the window
            let mut cache = xca_rt::arc::WeightCache::new(self.h, self.beta / self.ntau as f64);
            let mut loops = Vec::new();
            for k in 3..=self.order {
                let skeletons = xca_rt::skeleton::green_k(&self.hs, verts, &sk, k)
                    .unwrap_or_else(|e| panic!("Solver::Xca: {e}"));
                for g in &skeletons {
                    loops.push(xca_rt::chain::GreenLoop::from_green_k(g, &self.pp_g));
                }
            }
            // the grid of the solver must resolve the Matsubara components
            // the loops read: said before anything is fitted
            let functions = self.chain_functions(pp_ints, loops.iter().map(|l| &l.chain));
            if let Some(report) = self.chain_grid_report(pp_ints, &functions) {
                panic!("{report}");
            }
            xca_rt::chain::add_green_tstp_chain(
                tstp,
                &loops,
                self.beta,
                self.kt as i64,
                &integ,
                &mut cache,
                self.rt_twotime_tol,
                self.rt_twotime_max_rank,
                &mut out,
            );
        }
        out
    }

    /// The correlator loops of the orders 1 to `order` through the chain
    /// evaluator ([`Self::get_correlator_tstp`]): the skeletons of
    /// `xca_rt::skeleton::correlator_k` of the pairs on the lines of the
    /// step, wrapped as the loops of the Green's functions are in
    /// [`Self::get_spgf_xca`], one step per pair.
    fn get_correlator_xca(
        &self,
        contour: &Contour,
        ops_tau: &[&crate::xca_bridge::Operator],
        ops_0: &[&crate::xca_bridge::Operator],
        tstp: i64,
        pp_ints: &[Hybridization],
    ) -> Result<Vec<GreenTimeStep>, String> {
        let verts: Vec<xca_rt::skeleton::CorrelatorVertex> = ops_tau
            .iter()
            .zip(ops_0)
            .map(|(op_tau, op_0)| xca_rt::skeleton::correlator_vertex(&self.hs, op_0, op_tau))
            .collect::<Result<_, String>>()?;
        let sk = xca_rt::skeleton::lines(pp_ints, self.boson.as_ref());
        let mut out: Vec<GreenTimeStep> = (0..verts.len())
            .map(|_| GreenTimeStep::new(contour, tstp, Sign::Fermi, Complex::ZERO))
            .collect();
        let mut cache = xca_rt::arc::WeightCache::new(self.h, self.beta / self.ntau as f64);
        let mut loops = Vec::new();
        for k in 1..=self.order {
            loops.extend(
                xca_rt::skeleton::correlator_k(&self.hs, &verts, &sk, k)
                    .iter()
                    .map(|g| xca_rt::chain::GreenLoop::from_green_k(g, &self.pp_g)),
            );
        }
        // the grid of the solver must resolve the Matsubara components
        // the loops read: said before anything is fitted
        let functions = self.chain_functions(pp_ints, loops.iter().map(|l| &l.chain));
        if let Some(report) = self.chain_grid_report(pp_ints, &functions) {
            return Err(report);
        }
        let integ = Integrator::new(self.kt as i64);
        xca_rt::chain::add_green_tstp_chain(
            tstp,
            &loops,
            self.beta,
            self.kt as i64,
            &integ,
            &mut cache,
            self.rt_twotime_tol,
            self.rt_twotime_max_rank,
            &mut out,
        );
        Ok(out)
    }

    /// Full two-time single-particle Green's function on the real-time
    /// grid: evaluates the per-time row kernels and fills every retarded
    /// row and lesser column. The closure is the same as
    /// [`Self::get_spgf`] (NCA, plus OCA when `order >= 2`). Cost is
    /// O(nt) row evaluations; use [`Self::get_spgf`] for a single time.
    pub fn get_spgf_full(
        &self,
        verts: &[GfVertex],
        pp_ints: &[Hybridization],
        t_end: i64,
    ) -> Vec<GreenTimeStep> {
        assert!(
            t_end >= 0 && t_end <= self.nt as i64,
            "get_spgf_full: t_end out of range"
        );
        let mut full = self.get_spgf(verts, t_end, pp_ints);
        for n in 0..=t_end {
            let row = self.get_spgf(verts, n, pp_ints);
            for (f, r) in full.iter_mut().zip(&row) {
                for j in 0..=n {
                    f.ret.raw_block_at_mut(n, j)[0] = r.ret.raw_block_at(n, j)[0];
                    f.less.raw_block_at_mut(j, n)[0] = r.less.raw_block_at(j, n)[0];
                }
            }
        }
        full
    }

    /// k-th order polynomial extrapolation of the pseudo-particle
    /// rows to `n + 1` (blueprint `extrapolate_ppgf_timestep` with
    /// `kt_extrap = min(n, kt)`; `n = MATSUBARA` maps to `set_t0`).
    pub fn extrapolate_timestep(&mut self, n: i64) {
        if n == MATSUBARA {
            self.set_t0();
            return;
        }
        let k = n.min(self.kt as i64).min(5);
        assert!(
            n >= k && n + 1 <= self.nt as i64,
            "extrapolate_timestep: range"
        );
        let p = extrapolation_weights(&Integrator::new(k));
        for s in 0..self.hs.ns() {
            extrapolate_ppgf_row(n, k, &p, &mut self.pp_g[s]);
        }
    }

    /// One pseudo-particle sweep over the window (blueprint
    /// `pp_step`): for a start-window step `0 <= tstp <= kt` the
    /// window `0..=kt` is solved in one shot, otherwise the single
    /// step `tstp`. Returns the `dens, pp_mu = ...` line on the
    /// Matsubara axis, `None` otherwise.

    #[allow(dead_code)]
    fn debug_sigma_finite_pub(&self, tstp: i64, tag: &str) {
        let msub = tstp == -1;
        for sec in 0..self.hs.ns() {
            let sig = &self.pp_sigma[sec];
            if msub {
                for m in 0..=(sig.ntau) {
                    for z in sig.mat.block(m) {
                        assert!(
                            z.re.is_finite() && z.im.is_finite(),
                            "non-finite sigma mat sec={sec} m={m} [{tag}]"
                        );
                    }
                }
            } else {
                for j in 0..=tstp {
                    for z in sig.ret.raw_block_at(tstp, j) {
                        assert!(
                            z.re.is_finite() && z.im.is_finite(),
                            "non-finite sigma ret sec={sec} n={tstp} j={j} [{tag}]"
                        );
                    }
                }
                for m in 0..=(sig.ntau as i64) {
                    for z in sig.lmix.raw_block_at(tstp, m) {
                        assert!(
                            z.re.is_finite() && z.im.is_finite(),
                            "non-finite sigma lmix sec={sec} n={tstp} m={m} [{tag}]"
                        );
                    }
                }
            }
        }
    }

    pub fn pp_step(&mut self, tstp: i64, pp_ints: &[Hybridization]) -> Option<String> {
        let _timed = crate::progress::Timed::new("solver", format!("pp_step(tstp={tstp})"));
        if tstp == MATSUBARA && self.solver == Solver::Xca {
            return Some(self.xca_matsubara(pp_ints));
        }
        if tstp != MATSUBARA {
            self.check_real_time_grid();
        }
        let (n1, n2) = if tstp <= self.kt as i64 && tstp >= 0 {
            (0, self.kt as i64)
        } else {
            (tstp, tstp)
        };
        for n in n1..=n2 {
            self.update_sigma(n, pp_ints);
            #[cfg(debug_assertions)]
            {
                let tag = format!("pp_step n={n}");
                self.debug_sigma_finite_pub(n, &tag);
            }
        }
        self.solve_dyson(tstp);
        let mut line = None;
        if tstp == MATSUBARA {
            line = Some(self.normalize_ppgf());
        }
        for n in n1..=n2 {
            self.update_density_matrix(n);
        }
        line
    }
}

// ------------------------------------------------------------------
// pseudo-particle extrapolation (blueprint extrapolate_timestep_dispatch)
// ------------------------------------------------------------------

/// Polynomial extrapolation of the ret/less/lmix rows of a
/// pseudo-particle Green's function to the time step `n + 1`, with
/// the extrapolation weights `p` of order `k` and the hermitian
/// fallbacks of the blueprint (`-conj^dag` inside the triangles).
fn extrapolate_ppgf_row(n: i64, k: i64, p: &[f64], g: &mut PseudoGreen) {
    let n1 = n + 1;
    let (s1, s2) = (g.size1, g.size2);
    let b = s1 * s2;
    let mut gtmp = vec![Complex::ZERO; b];

    // lmix (= tv) row
    for m in 0..=(g.ntau as i64) {
        gtmp.fill(Complex::ZERO);
        for l in 0..=k {
            let src = g.lmix.raw_block_at(n - l, m);
            for (t, s) in gtmp.iter_mut().zip(src) {
                *t += *s * p[l as usize];
            }
        }
        g.lmix.raw_block_at_mut(n1, m).copy_from_slice(&gtmp);
    }

    // ret row, fixed relative time: j = 0..=(n - k)
    for j in 0..=(n - k) {
        gtmp.fill(Complex::ZERO);
        for l in 0..=k {
            let src = g.ret.block(g.ret.idx(n - l, n - l - j));
            for (t, s) in gtmp.iter_mut().zip(src) {
                *t += *s * p[l as usize];
            }
        }
        let dst = g.ret.idx(n1, n1 - j);
        g.ret.block_mut(dst).copy_from_slice(&gtmp);
    }

    // ret row, the first k + 1 columns (hermitian fallback)
    for c in 0..=k {
        gtmp.fill(Complex::ZERO);
        for l in 0..=k {
            if n + 1 - l <= c + 1 {
                let src = adjoint_raw(g.ret.block(g.ret.idx(c, n - l)), s1, s2);
                for (t, a) in gtmp.iter_mut().zip(&src) {
                    *t -= *a * p[l as usize];
                }
            } else {
                let src = g.ret.block(g.ret.idx(n - l, c));
                for (t, s) in gtmp.iter_mut().zip(src) {
                    *t += *s * p[l as usize];
                }
            }
        }
        let dst = g.ret.idx(n1, c);
        g.ret.block_mut(dst).copy_from_slice(&gtmp);
    }

    // less, the first k + 1 rows (hermitian fallback)
    for r in 0..=k {
        gtmp.fill(Complex::ZERO);
        for l in 0..=k {
            if n + 1 - l < r + 1 {
                let src = adjoint_raw(g.less.block(g.less.idx(n - l, r)), s1, s2);
                for (t, a) in gtmp.iter_mut().zip(&src) {
                    *t -= *a * p[l as usize];
                }
            } else {
                let src = g.less.block(g.less.idx(r, n - l));
                for (t, s) in gtmp.iter_mut().zip(src) {
                    *t += *s * p[l as usize];
                }
            }
        }
        let dst = g.less.idx(r, n1);
        g.less.block_mut(dst).copy_from_slice(&gtmp);
    }

    // less, fixed relative time rows r = k+1..=n+1
    for r in (k + 1)..=n1 {
        gtmp.fill(Complex::ZERO);
        for l in 0..=k {
            let src = g.less.block(g.less.idx(r - 1 - l, n - l));
            for (t, s) in gtmp.iter_mut().zip(src) {
                *t += *s * p[l as usize];
            }
        }
        let dst = g.less.idx(r, n1);
        g.less.block_mut(dst).copy_from_slice(&gtmp);
    }
}

// ------------------------------------------------------------------
// tests
// ------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hamilton::LocalHamiltonian::SingleBand;
    use crate::hilbert::{SectorClass, build};

    /// Small benchmark-like solver: same beta, U0, mu, eps as the
    /// reference case; the atomic limit is independent of nt/ntau.
    fn bench_solver(nt: usize, ntau: usize, kt: usize) -> ImpuritySolver {
        let hs = build(1, SectorClass::SpinResolved);
        let ham = SingleBand {
            mu: 0.0,
            u: vec![3.0; nt + 2],
            eps_up: vec![0.0; nt + 2],
            eps_do: vec![0.0; nt + 2],
        };
        ImpuritySolver::new(nt, ntau, 5.0, 0.02, kt, 1, hs, ham)
    }

    /// The real-time two-time correlators
    /// ([`ImpuritySolver::get_correlator_tstp`]) refuse what they cannot
    /// compute, before anything is evaluated: a solver that is not
    /// `Solver::Xca`, lists of different lengths, a step off the
    /// real-time axis, and a pair of both fermion parities.
    #[test]
    fn correlator_tstp_refuses_what_it_cannot_compute() {
        use crate::xca_bridge::Operator;
        let hs = build(1, SectorClass::SpinResolved);
        let ham = SingleBand {
            mu: 0.0,
            u: vec![3.0; 8],
            eps_up: vec![0.0; 8],
            eps_do: vec![0.0; 8],
        };
        let n_up = Operator::number(&hs, 0, 0).unwrap();
        let n_dn = Operator::number(&hs, 0, 1).unwrap();
        let c_up = Operator::from_terms(&hs, &[(Complex::ONE, vec![(0, false)])]).unwrap();
        let ppsc = bench_solver(6, 32, 3);
        let err = ppsc
            .get_correlator_tstp(&[&n_up], &[&n_dn], 0, &[])
            .unwrap_err();
        assert!(err.contains("Solver::Xca"), "{err}");
        let xca = ImpuritySolver::with_solver(6, 64, 5.0, 0.02, 3, Solver::Xca, 1, hs.clone(), ham);
        let err = xca
            .get_correlator_tstp(&[&n_up], &[&n_dn, &n_up], 0, &[])
            .unwrap_err();
        assert!(err.contains("operators at the time tau against"), "{err}");
        let err = xca
            .get_correlator_tstp(&[&n_up], &[&n_dn], -1, &[])
            .unwrap_err();
        assert!(err.contains("not on the real-time axis"), "{err}");
        let err = xca
            .get_correlator_tstp(&[&n_up], &[&c_up], 0, &[])
            .unwrap_err();
        assert!(
            err.contains("the operators must share one fermion parity"),
            "{err}"
        );
    }

    #[test]
    fn solve_atomic_matches_reference_first_line() {
        // gate: digit-for-digit match with the first line of the
        // archived reference run.log (independent of nt/ntau)
        let mut solver = bench_solver(6, 32, 3);
        let line = solver.solve_atomic();
        let reference = include_str!("../data/ppsc/quench_u35/run.log");
        let first = reference.lines().next().expect("run.log not empty");
        assert_eq!(&line, first);
        // analytic anchor (eigenvalues {0, -1.5, -1.5, 0}, beta = 5)
        let analytic = -1.5 - (2.0 + 2.0 * (-7.5f64).exp()).ln() / 5.0;
        assert!((solver.pp_mu - analytic).abs() < 1e-12);
    }

    #[test]
    fn solve_atomic_mat_fill_clean_grid() {
        // sector 2 (single up, E = -1.5): mat[m] = -exp(-dtau m (E - pp_mu))
        // on the clean grid dtau = beta/ntau, m = 0..=ntau (the C++
        // reference fills the full Matsubara axis, including mat[ntau])
        let ntau = 32;
        let mut solver = bench_solver(6, ntau, 3);
        solver.solve_atomic();
        let dtau = 5.0 / ntau as f64;
        let e = -1.5;
        for m in 0..=ntau {
            let want = -((-dtau) * m as f64 * (e - solver.pp_mu)).exp();
            let got = solver.pp_g[2].mat.block(m)[0].re;
            assert!((got - want).abs() < 1e-14, "m = {m}: {got} vs {want}");
        }
        // mat[ntau] carries the full beta Boltzmann weight
        let want = -((-5.0) * (e - solver.pp_mu)).exp();
        assert!((solver.pp_g[2].mat.block(ntau)[0].re - want).abs() < 1e-14);
        // mat[0] = -1 in every sector (V diag(-1) V^dag = -1)
        for s in 0..4 {
            let d = solver.pp_g[s].size1;
            for i in 0..d {
                assert_eq!(
                    solver.pp_g[s].mat.block(0)[i * (d + 1)],
                    Complex::new(-1.0, 0.0)
                );
            }
        }
    }

    #[test]
    fn normalize_rescales_mat_and_shifts_pp_mu() {
        // hand-set Matsubara components: single sector value c = -2
        let ntau = 16;
        let mut solver = bench_solver(4, ntau, 3);
        for s in 0..solver.hs.ns() {
            let d = solver.pp_g[s].size1;
            for m in 0..=ntau {
                for i in 0..d {
                    solver.pp_g[s].mat.block_mut(m)[i * (d + 1)] = Complex::new(-2.0, 0.0);
                }
            }
        }
        // dens = sum_s tr(-mat[ntau]) = 4 sectors * 1 * 2 = 8
        let pp_mu_before = solver.pp_mu;
        let line = solver.normalize_ppgf();
        let dens: f64 = 8.0;
        let dlam = -dens.ln() / 5.0;
        let dtau = 5.0 / ntau as f64;
        assert_eq!(
            line,
            format!(
                "dens, pp_mu = 8, {}",
                crate::io::fmt_g6(pp_mu_before + dlam)
            )
        );
        assert!((solver.pp_mu - (pp_mu_before + dlam)).abs() < 1e-15);
        // mat[m] = -2 * exp(dlam * dtau * m) on the full axis m = 0..=ntau
        for m in 0..=ntau {
            let want = -2.0 * (dlam * dtau * m as f64).exp();
            assert!((solver.pp_g[2].mat.block(m)[0].re - want).abs() < 1e-14);
        }
        // post-normalization invariant: sum of traces of rho(-1) is 1
        solver.update_density_matrix(-1);
        let tr: f64 = solver.rho[0].iter().map(|m| m.trace().re).sum();
        assert!((tr - 1.0).abs() < 1e-12);
    }

    #[test]
    fn density_matrix_branches() {
        // Matsubara branch: rho = -mat[ntau]
        let ntau = 8;
        let mut solver = bench_solver(4, ntau, 3);
        solver.pp_g[2]
            .mat
            .block_mut(ntau)
            .copy_from_slice(&[Complex::new(0.25, -0.5)]);
        solver.update_density_matrix(-1);
        assert_eq!(solver.rho[0][2].get(0, 0), Complex::new(-0.25, 0.5));
        // real-time branch: rho = i * sig * les(t, t); sector 2 has
        // Fermi sign (-1) -> rho = -i * les
        solver.pp_g[2]
            .less
            .raw_block_at_mut(2, 2)
            .copy_from_slice(&[Complex::new(1.0, 1.0)]);
        solver.update_density_matrix(2);
        assert_eq!(solver.rho[3][2].get(0, 0), Complex::new(1.0, -1.0));
        // Bose sector 0 (+1): rho = +i * les
        solver.pp_g[0]
            .less
            .raw_block_at_mut(2, 2)
            .copy_from_slice(&[Complex::new(1.0, 1.0)]);
        solver.update_density_matrix(2);
        assert_eq!(solver.rho[3][0].get(0, 0), Complex::new(-1.0, 1.0));
    }

    #[test]
    fn set_t0_wiring_from_atomic_mat() {
        let mut solver = bench_solver(4, 16, 3);
        solver.solve_atomic();
        solver.set_t0();
        // pseudo-particle t0 map per sector: lmix(0,m) = i*sig*mat[ntau-m],
        // less(0,0) = lmix(0,0), ret(0,0) = i*mat[0] (no -less correction)
        for s in 0..solver.hs.ns() {
            let g = &solver.pp_g[s];
            let sig = Complex::new(0.0, g.sign.as_i64() as f64);
            for m in [0usize, 5, 16] {
                let want = sig * g.mat.block(g.ntau - m)[0];
                assert!(
                    (g.lmix.raw_block_at(0, m as i64)[0] - want).abs() < 1e-14,
                    "s={s} m={m}"
                );
            }
            assert_eq!(g.less.raw_block_at(0, 0)[0], g.lmix.raw_block_at(0, 0)[0]);
            assert_eq!(g.ret.raw_block_at(0, 0)[0], Complex::I * g.mat.block(0)[0]);
        }
    }

    #[test]
    fn pp_step_matsubara_atomic_fixed_point() {
        // Zero self-energy: the Matsubara solve reproduces the atomic
        // Boltzmann form on the clean grid, and because the pp_mu of
        // solve_atomic satisfies sum_E exp(-beta (E - pp_mu)) = 1 as an
        // identity, the very first normalization is already at the
        // fixed point: dens = 1 exactly and pp_mu is unchanged (the
        // C++ reference prints "dens, pp_mu = 1, -1.63874" for
        // iteration 1 of the archived run.log).
        let nt = 6;
        // benchmark ntau: the dyson discretization error (~1e-13 here)
        // must stay below the identity tolerance
        let ntau = 250;
        let kt = 3;
        let mut solver = bench_solver(nt, ntau, kt);
        solver.solve_atomic();
        let pp_mu0 = solver.pp_mu;
        let line1 = solver.pp_step(-1, &[]).expect("matsubara line");
        assert_eq!(line1, "dens, pp_mu = 1, -1.63874");
        // dlam vanished: pp_mu is unchanged
        assert!((solver.pp_mu - pp_mu0).abs() < 1e-9);
        // total density matrix trace is exactly one after normalization
        let tr: f64 = solver.rho[0].iter().map(|m| m.trace().re).sum();
        assert!((tr - 1.0).abs() < 1e-12);

        // clean-grid Boltzmann form on the full Matsubara axis,
        // including the beta point m = ntau
        let dtau = 5.0 / ntau as f64;
        let e = -1.5;
        for m in [0usize, 1, 7, ntau - 1, ntau] {
            // mat[m] = -exp(-tau_m (E - pp_mu)), tau_m = dtau * m
            let exponent = -dtau * m as f64 * (e - solver.pp_mu);
            let want = -exponent.exp();
            let got = solver.pp_g[2].mat.block(m)[0].re;
            assert!((got - want).abs() < 1e-9, "m = {m}: {got} vs {want}");
        }

        // a second sweep stays at the fixed point
        let line2 = solver.pp_step(-1, &[]).expect("matsubara line");
        assert_eq!(line2, "dens, pp_mu = 1, -1.63874");
        assert!((solver.pp_mu - pp_mu0).abs() < 1e-9);
    }

    /// Equilibrium XCA(3) + Holstein: (1) the Matsubara G path must
    /// accept the boson channels - the old plumbing fitted 4 fermion
    /// + 2 boson channels but passed the fermion-only slice into
    /// `add_gf_mat_xca`, whose `one SOE fit per channel` assertion
    /// panicked; (2) the boson lines must actually enter the m >= 3
    /// XCA diagrams, not only the OCA part. The isolated m = 3 boson
    /// content is (G3_b - G2_b) - (G3_n - G2_n) at one fixed pp_g.
    /// Structural only: the XCA boson-pair calibration is still open
    /// (see `xca_holstein_m2_anchor_matches_oca_boson`).
    #[test]
    #[ignore = "the grid of 8 imaginary-time points predates the DLR engine, which needs ntau >= beta xca_w_max = 50 here"]
    fn equilibrium_xca_m3_holstein_gf_smoke() {
        use crate::nca::BosonBath;
        use kadanoffbaym::types::ContourGreen;

        let (nt, ntau, beta, h) = (2usize, 8usize, 5.0f64, 0.05f64);
        let make = |order: usize| {
            ImpuritySolver::new(
                nt,
                ntau,
                beta,
                h,
                3,
                order,
                build(1, SectorClass::SpinResolved),
                SingleBand {
                    mu: 0.0,
                    u: vec![3.0; nt + 2],
                    eps_up: vec![0.0; nt + 2],
                    eps_do: vec![0.0; nt + 2],
                },
            )
        };
        let contour = Contour::new(nt as i64, ntau as i64, 1, 1, nt as f64 * h, beta);
        let dtau = beta / ntau as f64;
        let mut delta = ContourGreen::new(&contour, Sign::Fermi, Complex::ZERO);
        for m in 0..=ntau {
            delta.mat.block_mut(m)[0] = Complex::new(-0.4 * (-0.5 * dtau * m as f64).exp(), 0.0);
        }
        let mut delta_cc = ContourGreen::new(&contour, Sign::Fermi, Complex::ZERO);
        crate::dmft::set_bwd_from_fwd_mat(&mut delta_cc, &delta);

        let mut s3b = make(3);
        let mut d0 = crate::boson::green_from_eps_phonon(nt, ntau, beta, h, 1.0);
        crate::boson::scale_phonon(&mut d0, &vec![0.3; nt + 2]);
        let mut d0_cc = ContourGreen::new(&contour, Sign::Bose, Complex::ZERO);
        crate::boson::set_bwd_from_fwd_boson_mat(&mut d0_cc, &d0);
        let blocks = crate::boson::docc_blocks(&s3b.hs);
        s3b.set_boson_bath(Some(BosonBath { d0, d0_cc, blocks }));
        s3b.solve_atomic();
        let pp_ints = crate::dmft::get_pp_ints(&delta, &delta_cc, &s3b);
        let verts = crate::dmft::get_gf_verts(&s3b);
        let _ = s3b.pp_step(MATSUBARA, &pp_ints);
        let g3b = s3b.get_spgf_mat(&verts, &pp_ints);
        assert!(
            g3b.iter()
                .flatten()
                .all(|z| z.re.is_finite() && z.im.is_finite()),
            "non-finite G"
        );
        let max = g3b.iter().flatten().map(|z| z.abs()).fold(0.0f64, f64::max);
        assert!(max > 1e-6, "empty G");

        // same pp_g, bath removed: the XCA m >= 3 path without boson
        let bath = s3b.boson.take();
        let g3n = s3b.get_spgf_mat(&verts, &pp_ints);
        let mut s2b = make(2);
        s2b.boson = bath;
        s2b.pp_g = s3b.pp_g.clone();
        let g2b = s2b.get_spgf_mat(&verts, &pp_ints);
        let mut s2n = make(2);
        s2n.pp_g = s3b.pp_g.clone();
        let g2n = s2n.get_spgf_mat(&verts, &pp_ints);

        // isolate the m = 3 XCA boson content (the OCA boson part is
        // common to g3b/g2b and cancels)
        let mut xca3_scale = 0.0f64;
        let mut boson_m3 = 0.0f64;
        for i in 0..g3b[0].len() {
            xca3_scale = xca3_scale.max((g3b[0][i] - g2b[0][i]).abs());
            let value = (g3b[0][i] - g2b[0][i]) - (g3n[0][i] - g2n[0][i]);
            boson_m3 = boson_m3.max(value.abs());
        }
        eprintln!(
            "[xca m3 holstein] XCA3 increment {xca3_scale:.3e}, boson m=3 content {boson_m3:.3e}"
        );
        assert!(xca3_scale > 1e-6, "XCA(3) increment is inert");
        assert!(
            boson_m3 > 1e-6,
            "boson channels do not enter the XCA m>=3 G: {boson_m3:.3e}"
        );
    }

    /// Real-time self-energy of `Solver::Xca` at order 3: beyond the
    /// orders 1 and 2 it is the chain evaluator (`xca_rt::chain`) of
    /// the order-3 skeletons on the same propagators. The solvers at
    /// orders 2 and 3 start from the same atomic propagators, so the
    /// difference of their self-energies is the order-3 part alone.
    #[test]
    fn realtime_sigma_order3_is_the_chain_evaluator() {
        use kadanoffbaym::types::ContourGreen;

        // 32 imaginary points: the chain evaluator of order 3 needs a
        // grid that resolves the Matsubara components
        let (nt, ntau, beta, h, kt) = (8usize, 32usize, 5.0f64, 0.05f64, 3usize);
        let make = |order: usize| {
            ImpuritySolver::with_solver(
                nt,
                ntau,
                beta,
                h,
                kt,
                Solver::Xca,
                order,
                build(1, SectorClass::SpinResolved),
                SingleBand {
                    mu: 0.0,
                    u: vec![0.0; nt + 2],
                    eps_up: vec![-1.0; nt + 2],
                    eps_do: vec![0.0; nt + 2],
                },
            )
        };

        let contour = Contour::new(nt as i64, ntau as i64, 1, 1, nt as f64 * h, beta);
        let dtau = beta / ntau as f64;
        let fb = |eps: f64| 1.0 / (1.0 + (beta * eps).exp());
        let bath: [(f64, f64); 2] = [(0.25, 0.5), (0.16, -0.8)];
        let mut d1 = ContourGreen::new(&contour, Sign::Fermi, Complex::ZERO);
        let mut d1c = ContourGreen::new(&contour, Sign::Fermi, Complex::ZERO);
        for n in 0..=nt as i64 {
            for j in 0..=n {
                let dt = h * (n - j) as f64;
                let (mut g, mut l) = (Complex::ZERO, Complex::ZERO);
                for &(v2, eps) in &bath {
                    let e = (-Complex::I * eps * dt).exp();
                    g += Complex::new(0.0, -1.0) * v2 * (1.0 - fb(eps)) * e;
                    l += Complex::new(0.0, 1.0) * v2 * fb(eps) * e;
                }
                d1.ret.block_mut(d1.ret.idx(n, j))[0] = g;
                d1.less.block_mut(d1.less.idx(j, n))[0] = l;
                d1c.ret.block_mut(d1c.ret.idx(n, j))[0] = l;
                d1c.less.block_mut(d1c.less.idx(j, n))[0] = g;
            }
            for m in 0..=ntau as i64 {
                let tau = dtau * m as f64;
                let mut tv = Complex::ZERO;
                for &(v2, eps) in &bath {
                    let e = (-Complex::I * eps * h * n as f64).exp();
                    tv += Complex::new(0.0, 1.0)
                        * v2
                        * (1.0 - fb(eps))
                        * e
                        * Complex::new((-eps * tau).exp(), 0.0);
                }
                d1.lmix.raw_block_at_mut(n, m)[0] = tv;
                d1c.lmix.raw_block_at_mut(n, m)[0] = tv.conj();
            }
        }
        for i in 0..=ntau {
            let t = dtau * i as f64;
            let mut val = Complex::ZERO;
            for &(v2, eps) in &bath {
                val += Complex::new(
                    -v2 * ((-(beta - t) * eps).exp() / (1.0 + (-beta * eps).exp())),
                    0.0,
                );
            }
            d1.mat.block_mut(i)[0] = val;
        }
        for i in 0..=ntau {
            let fwd = d1.mat.block(ntau - i)[0];
            d1c.mat.block_mut(i)[0] = -fwd;
        }

        let hs = build(1, SectorClass::SpinResolved);
        let cua = hs.flavor(0, 0, false);
        let cuc = hs.flavor(0, 0, true);
        let cda = hs.flavor(0, 1, false);
        let cdc = hs.flavor(0, 1, true);
        let pp_ints = [
            Hybridization {
                delta: &d1,
                op_cre_fl: cuc,
                op_ann_fl: cua,
                fermion: true,
                backward: false,
            },
            Hybridization {
                delta: &d1c,
                op_cre_fl: cua,
                op_ann_fl: cuc,
                fermion: true,
                backward: true,
            },
            Hybridization {
                delta: &d1,
                op_cre_fl: cdc,
                op_ann_fl: cda,
                fermion: true,
                backward: false,
            },
            Hybridization {
                delta: &d1c,
                op_cre_fl: cda,
                op_ann_fl: cdc,
                fermion: true,
                backward: true,
            },
        ];

        let (mut s2, mut s3) = (make(2), make(3));
        assert!(matches!(s2.solver, Solver::Xca));
        assert!(matches!(s3.solver, Solver::Xca));
        // the blueprint constructor and `solve_atomic` fill the
        // Matsubara component only: the real-time rows of every
        // sector propagator are filled with the atomic form of the
        // sector (energy `e`, `n = exp(-beta (e - pp_mu))`)
        s2.solve_atomic();
        s3.solve_atomic();
        for s in 0..s3.hs.ns() {
            let h0 = s3.ham.sector_block(&s3.hs, s, -1);
            let de = h0.get(0, 0).re - s3.pp_mu;
            let n_s = (-beta * de).exp();
            for sol in [&mut s2, &mut s3] {
                for n in 0..=nt as i64 {
                    for j in 0..=n {
                        let e = (-Complex::I * de * h * (n - j) as f64).exp();
                        sol.pp_g[s].ret.raw_block_at_mut(n, j)[0] =
                            Complex::new(0.0, -1.0) * (1.0 + n_s) * e;
                        sol.pp_g[s].less.raw_block_at_mut(j, n)[0] =
                            Complex::new(0.0, 1.0) * n_s * e;
                    }
                    for m in 0..=ntau as i64 {
                        let e = (-Complex::I * de * h * n as f64).exp();
                        sol.pp_g[s].lmix.raw_block_at_mut(n, m)[0] = Complex::new(0.0, 1.0)
                            * (1.0 + n_s)
                            * e
                            * Complex::new((-de * dtau * m as f64).exp(), 0.0);
                    }
                }
            }
        }
        let tstp = 6i64;
        s2.update_sigma(tstp, &pp_ints);
        s3.update_sigma(tstp, &pp_ints);

        // the order-3 part alone: the chain evaluator on the same
        // propagators, into fresh buffers
        let lines = crate::xca_rt::skeleton::lines(&pp_ints, None);
        let sks: Vec<crate::xca_rt::chain::SigmaSkeleton<'_>> =
            crate::xca_rt::skeleton::sigma_m(&s3.hs, &lines, 3)
                .iter()
                .map(|d| crate::xca_rt::chain::SigmaSkeleton::from_sigma_m(d, &s3.pp_g))
                .collect();
        let mut buf: Vec<PseudoGreen> = (0..s3.hs.ns())
            .map(|s| PseudoGreen::new(&contour, s3.hs.sectors[s].sig, Complex::ZERO))
            .collect();
        let integ = Integrator::new(kt as i64);
        let mut cache = crate::xca_rt::arc::WeightCache::new(h, dtau);
        crate::xca_rt::chain::add_sigma_tstp_chain(
            tstp,
            &sks,
            beta,
            kt as i64,
            &integ,
            &mut cache,
            s3.rt_twotime_tol,
            s3.rt_twotime_max_rank,
            &mut buf,
        );

        // the deviation is judged against the larger of the orders-1
        // and 2 part (cancelled in the difference) and the order-3
        // part itself: round-off of the accumulation
        let (mut worst, mut scale, mut scale12) = (0.0f64, 0.0f64, 0.0f64);
        let mut note = |a: Complex, b: Complex, s12: Complex| {
            assert!(
                a.re.is_finite() && a.im.is_finite() && b.re.is_finite() && b.im.is_finite(),
                "{a:?} vs {b:?}"
            );
            scale = scale.max(b.abs());
            scale12 = scale12.max(s12.abs());
            worst = worst.max((a - b).abs());
        };
        for s in 0..s3.hs.ns() {
            for j in 0..=tstp {
                note(
                    s3.pp_sigma[s].ret.raw_block_at(tstp, j)[0]
                        - s2.pp_sigma[s].ret.raw_block_at(tstp, j)[0],
                    buf[s].ret.raw_block_at(tstp, j)[0],
                    s2.pp_sigma[s].ret.raw_block_at(tstp, j)[0],
                );
                note(
                    s3.pp_sigma[s].less.raw_block_at(j, tstp)[0]
                        - s2.pp_sigma[s].less.raw_block_at(j, tstp)[0],
                    buf[s].less.raw_block_at(j, tstp)[0],
                    s2.pp_sigma[s].less.raw_block_at(j, tstp)[0],
                );
            }
            for m in 0..=ntau as i64 {
                note(
                    s3.pp_sigma[s].lmix.raw_block_at(tstp, m)[0]
                        - s2.pp_sigma[s].lmix.raw_block_at(tstp, m)[0],
                    buf[s].lmix.raw_block_at(tstp, m)[0],
                    s2.pp_sigma[s].lmix.raw_block_at(tstp, m)[0],
                );
            }
        }
        assert!(
            scale > 1.0e-14,
            "the order-3 part of the self-energy is zero"
        );
        eprintln!(
            "order-3 part: magnitude {scale:.3e}, orders 1 and 2: {scale12:.3e}, deviation {:.3e}",
            worst / scale.max(scale12)
        );
        assert!(
            worst <= 1.0e-12 * scale.max(scale12),
            "relative deviation {:.3e}",
            worst / scale.max(scale12)
        );
    }

    /// Real-time single-particle Green's functions of `Solver::Xca` at
    /// order 3: beyond the orders 1 and 2 they are the chain evaluator
    /// (`xca_rt::chain`) of the order-3 loops on the same propagators.
    /// The solvers at orders 2 and 3 start from the same atomic
    /// propagators, so the difference of their Green's functions is the
    /// order-3 part alone.
    #[test]
    fn realtime_green_order3_is_the_chain_evaluator() {
        use kadanoffbaym::types::{ContourGreen, GreenTimeStep};

        // 32 imaginary points: the chain evaluator of order 3 needs a
        // grid that resolves the Matsubara components
        let (nt, ntau, beta, h, kt) = (8usize, 32usize, 5.0f64, 0.05f64, 3usize);
        let make = |order: usize| {
            ImpuritySolver::with_solver(
                nt,
                ntau,
                beta,
                h,
                kt,
                Solver::Xca,
                order,
                build(1, SectorClass::SpinResolved),
                SingleBand {
                    mu: 0.0,
                    u: vec![0.0; nt + 2],
                    eps_up: vec![-1.0; nt + 2],
                    eps_do: vec![0.0; nt + 2],
                },
            )
        };

        let contour = Contour::new(nt as i64, ntau as i64, 1, 1, nt as f64 * h, beta);
        let dtau = beta / ntau as f64;
        let fb = |eps: f64| 1.0 / (1.0 + (beta * eps).exp());
        let bath: [(f64, f64); 2] = [(0.25, 0.5), (0.16, -0.8)];
        let mut d1 = ContourGreen::new(&contour, Sign::Fermi, Complex::ZERO);
        let mut d1c = ContourGreen::new(&contour, Sign::Fermi, Complex::ZERO);
        for n in 0..=nt as i64 {
            for j in 0..=n {
                let dt = h * (n - j) as f64;
                let (mut g, mut l) = (Complex::ZERO, Complex::ZERO);
                for &(v2, eps) in &bath {
                    let e = (-Complex::I * eps * dt).exp();
                    g += Complex::new(0.0, -1.0) * v2 * (1.0 - fb(eps)) * e;
                    l += Complex::new(0.0, 1.0) * v2 * fb(eps) * e;
                }
                d1.ret.block_mut(d1.ret.idx(n, j))[0] = g;
                d1.less.block_mut(d1.less.idx(j, n))[0] = l;
                d1c.ret.block_mut(d1c.ret.idx(n, j))[0] = l;
                d1c.less.block_mut(d1c.less.idx(j, n))[0] = g;
            }
            for m in 0..=ntau as i64 {
                let tau = dtau * m as f64;
                let mut tv = Complex::ZERO;
                for &(v2, eps) in &bath {
                    let e = (-Complex::I * eps * h * n as f64).exp();
                    tv += Complex::new(0.0, 1.0)
                        * v2
                        * (1.0 - fb(eps))
                        * e
                        * Complex::new((-eps * tau).exp(), 0.0);
                }
                d1.lmix.raw_block_at_mut(n, m)[0] = tv;
                d1c.lmix.raw_block_at_mut(n, m)[0] = tv.conj();
            }
        }
        for i in 0..=ntau {
            let t = dtau * i as f64;
            let mut val = Complex::ZERO;
            for &(v2, eps) in &bath {
                val += Complex::new(
                    -v2 * ((-(beta - t) * eps).exp() / (1.0 + (-beta * eps).exp())),
                    0.0,
                );
            }
            d1.mat.block_mut(i)[0] = val;
        }
        for i in 0..=ntau {
            let fwd = d1.mat.block(ntau - i)[0];
            d1c.mat.block_mut(i)[0] = -fwd;
        }

        let hs = build(1, SectorClass::SpinResolved);
        let cua = hs.flavor(0, 0, false);
        let cuc = hs.flavor(0, 0, true);
        let cda = hs.flavor(0, 1, false);
        let cdc = hs.flavor(0, 1, true);
        let pp_ints = [
            Hybridization {
                delta: &d1,
                op_cre_fl: cuc,
                op_ann_fl: cua,
                fermion: true,
                backward: false,
            },
            Hybridization {
                delta: &d1c,
                op_cre_fl: cua,
                op_ann_fl: cuc,
                fermion: true,
                backward: true,
            },
            Hybridization {
                delta: &d1,
                op_cre_fl: cdc,
                op_ann_fl: cda,
                fermion: true,
                backward: false,
            },
            Hybridization {
                delta: &d1c,
                op_cre_fl: cda,
                op_ann_fl: cdc,
                fermion: true,
                backward: true,
            },
        ];

        let (mut s2, mut s3) = (make(2), make(3));
        assert!(matches!(s2.solver, Solver::Xca));
        assert!(matches!(s3.solver, Solver::Xca));
        // the blueprint constructor and `solve_atomic` fill the
        // Matsubara component only: the real-time rows of every
        // sector propagator are filled with the atomic form of the
        // sector (energy `e`, `n = exp(-beta (e - pp_mu))`)
        s2.solve_atomic();
        s3.solve_atomic();
        for s in 0..s3.hs.ns() {
            let h0 = s3.ham.sector_block(&s3.hs, s, -1);
            let de = h0.get(0, 0).re - s3.pp_mu;
            let n_s = (-beta * de).exp();
            for sol in [&mut s2, &mut s3] {
                for n in 0..=nt as i64 {
                    for j in 0..=n {
                        let e = (-Complex::I * de * h * (n - j) as f64).exp();
                        sol.pp_g[s].ret.raw_block_at_mut(n, j)[0] =
                            Complex::new(0.0, -1.0) * (1.0 + n_s) * e;
                        sol.pp_g[s].less.raw_block_at_mut(j, n)[0] =
                            Complex::new(0.0, 1.0) * n_s * e;
                    }
                    for m in 0..=ntau as i64 {
                        let e = (-Complex::I * de * h * n as f64).exp();
                        sol.pp_g[s].lmix.raw_block_at_mut(n, m)[0] = Complex::new(0.0, 1.0)
                            * (1.0 + n_s)
                            * e
                            * Complex::new((-de * dtau * m as f64).exp(), 0.0);
                    }
                }
            }
        }
        let tstp = 6i64;
        let verts = crate::dmft::get_gf_verts(&s3);
        let g2 = s2.get_spgf(&verts, tstp, &pp_ints);
        let g3 = s3.get_spgf(&verts, tstp, &pp_ints);

        // the order-3 part alone: the chain evaluator on the same
        // propagators, into fresh time steps
        let lines = crate::xca_rt::skeleton::lines(&pp_ints, None);
        let loops: Vec<crate::xca_rt::chain::GreenLoop<'_>> =
            crate::xca_rt::skeleton::green_k(&s3.hs, &verts, &lines, 3)
                .expect("fermionic lines only")
                .iter()
                .map(|g| crate::xca_rt::chain::GreenLoop::from_green_k(g, &s3.pp_g))
                .collect();
        let mut buf: Vec<GreenTimeStep> = (0..verts.len())
            .map(|_| GreenTimeStep::new(&contour, tstp, Sign::Fermi, Complex::ZERO))
            .collect();
        let integ = Integrator::new(kt as i64);
        let mut cache = crate::xca_rt::arc::WeightCache::new(h, beta / ntau as f64);
        crate::xca_rt::chain::add_green_tstp_chain(
            tstp,
            &loops,
            beta,
            kt as i64,
            &integ,
            &mut cache,
            s3.rt_twotime_tol,
            s3.rt_twotime_max_rank,
            &mut buf,
        );

        // the deviation is judged against the larger of the orders-1
        // and 2 part (cancelled in the difference) and the order-3
        // part itself: round-off of the accumulation
        let (mut worst, mut scale, mut scale12) = (0.0f64, 0.0f64, 0.0f64);
        let mut note = |a: Complex, b: Complex, s12: Complex| {
            assert!(
                a.re.is_finite() && a.im.is_finite() && b.re.is_finite() && b.im.is_finite(),
                "{a:?} vs {b:?}"
            );
            scale = scale.max(b.abs());
            scale12 = scale12.max(s12.abs());
            worst = worst.max((a - b).abs());
        };
        for ((a3, a2), b) in g3.iter().zip(&g2).zip(&buf) {
            for j in 0..=tstp {
                note(
                    a3.ret.raw_block_at(tstp, j)[0] - a2.ret.raw_block_at(tstp, j)[0],
                    b.ret.raw_block_at(tstp, j)[0],
                    a2.ret.raw_block_at(tstp, j)[0],
                );
                note(
                    a3.less.raw_block_at(j, tstp)[0] - a2.less.raw_block_at(j, tstp)[0],
                    b.less.raw_block_at(j, tstp)[0],
                    a2.less.raw_block_at(j, tstp)[0],
                );
            }
            for m in 0..=ntau as i64 {
                note(
                    a3.lmix.raw_block_at(0, m)[0] - a2.lmix.raw_block_at(0, m)[0],
                    b.lmix.raw_block_at(0, m)[0],
                    a2.lmix.raw_block_at(0, m)[0],
                );
            }
        }
        assert!(
            scale > 1.0e-14,
            "the order-3 part of the Green's function is zero"
        );
        eprintln!(
            "order-3 part: magnitude {scale:.3e}, orders 1 and 2: {scale12:.3e}, deviation {:.3e}",
            worst / scale.max(scale12)
        );
        assert!(
            worst <= 1.0e-12 * scale.max(scale12),
            "relative deviation {:.3e}",
            worst / scale.max(scale12)
        );
    }

    /// Real-time single-particle G at the order 3 of `Solver::Xca` on
    /// the propagators of the order 2: the order 3 is built on the
    /// closure of the orders 1 and 2 (the native NCA and OCA kernels,
    /// which the two-time kernels of the XCA solver reproduce), and its
    /// own part is a small increment on them. The assertion used to be
    /// that the orders 2 and 3 give the same Green's function, from the
    /// time when one real-time kernel served every order and reached
    /// the order 2. Since the solvers are selected explicitly, the order
    /// 3 of the XCA solver is the series truncated at that order and
    /// carries the three-line diagrams as well: measured 2.052e-3 on the
    /// order-2 part of 3.907e-2. The grid has to resolve the Matsubara
    /// components for the chain evaluator, which asks for at least 65
    /// imaginary-time points on this model.
    #[test]
    #[ignore = "35 to 70 s in release (measured twice), 6.5 min in a debug build: the Green's functions of the orders 1, 2 and 3 at a real-time step on 128 imaginary-time points"]
    fn realtime_gf_closure_of_order3_is_built_on_order2() {
        use kadanoffbaym::types::ContourGreen;

        let (nt, ntau, beta, h, kt) = (6usize, 128usize, 5.0f64, 0.05f64, 3usize);
        let make = |order: usize| {
            ImpuritySolver::new(
                nt,
                ntau,
                beta,
                h,
                kt,
                order,
                build(1, SectorClass::SpinResolved),
                SingleBand {
                    mu: 0.0,
                    u: vec![0.0; nt + 2],
                    eps_up: vec![-1.0; nt + 2],
                    eps_do: vec![0.0; nt + 2],
                },
            )
        };

        let contour = Contour::new(nt as i64, ntau as i64, 1, 1, nt as f64 * h, beta);
        let dtau = beta / ntau as f64;
        let fb = |eps: f64| 1.0 / (1.0 + (beta * eps).exp());
        let bath: [(f64, f64); 2] = [(0.25, 0.5), (0.16, -0.8)];
        let mut d1 = ContourGreen::new(&contour, Sign::Fermi, Complex::ZERO);
        let mut d1c = ContourGreen::new(&contour, Sign::Fermi, Complex::ZERO);
        for n in 0..=nt as i64 {
            for j in 0..=n {
                let dt = h * (n - j) as f64;
                let (mut g, mut l) = (Complex::ZERO, Complex::ZERO);
                for &(v2, eps) in &bath {
                    let e = (-Complex::I * eps * dt).exp();
                    g += Complex::new(0.0, -1.0) * v2 * (1.0 - fb(eps)) * e;
                    l += Complex::new(0.0, 1.0) * v2 * fb(eps) * e;
                }
                d1.ret.block_mut(d1.ret.idx(n, j))[0] = g;
                d1.less.block_mut(d1.less.idx(j, n))[0] = l;
                d1c.ret.block_mut(d1c.ret.idx(n, j))[0] = l;
                d1c.less.block_mut(d1c.less.idx(j, n))[0] = g;
            }
            for m in 0..=(ntau as i64) {
                let tau = dtau * m as f64;
                let mut tv = Complex::ZERO;
                for &(v2, eps) in &bath {
                    let e = (-Complex::I * eps * h * n as f64).exp();
                    tv += Complex::new(0.0, 1.0)
                        * v2
                        * (1.0 - fb(eps))
                        * e
                        * Complex::new((-eps * tau).exp(), 0.0);
                }
                d1.lmix.raw_block_at_mut(n, m)[0] = tv;
                d1c.lmix.raw_block_at_mut(n, m)[0] = tv.conj();
            }
        }
        for i in 0..=ntau {
            let t = dtau * i as f64;
            let mut val = Complex::ZERO;
            for &(v2, eps) in &bath {
                val += Complex::new(
                    -v2 * ((-(beta - t) * eps).exp() / (1.0 + (-beta * eps).exp())),
                    0.0,
                );
            }
            d1.mat.block_mut(i)[0] = val;
        }
        for i in 0..=ntau {
            let fwd = d1.mat.block(ntau - i)[0];
            d1c.mat.block_mut(i)[0] = -fwd;
        }

        let hs = build(1, SectorClass::SpinResolved);
        let cua = hs.flavor(0, 0, false);
        let cuc = hs.flavor(0, 0, true);
        let cda = hs.flavor(0, 1, false);
        let cdc = hs.flavor(0, 1, true);
        let pp_ints = [
            Hybridization {
                delta: &d1,
                op_cre_fl: cuc,
                op_ann_fl: cua,
                fermion: true,
                backward: false,
            },
            Hybridization {
                delta: &d1c,
                op_cre_fl: cua,
                op_ann_fl: cuc,
                fermion: true,
                backward: true,
            },
            Hybridization {
                delta: &d1,
                op_cre_fl: cdc,
                op_ann_fl: cda,
                fermion: true,
                backward: false,
            },
            Hybridization {
                delta: &d1c,
                op_cre_fl: cda,
                op_ann_fl: cdc,
                fermion: true,
                backward: true,
            },
        ];

        let mut s2 = make(2);
        s2.solve_atomic();
        for _ in 0..4 {
            s2.pp_step(MATSUBARA, &pp_ints);
        }
        s2.set_t0();
        for tstp in 0..=2i64 {
            s2.pp_step(tstp, &pp_ints);
        }

        let mut s1 = make(1);
        s1.pp_g = s2.pp_g.clone();
        let mut s3 = make(3);
        s3.pp_g = s2.pp_g.clone();

        let verts = crate::dmft::get_gf_verts(&s2);
        let g1 = s1.get_spgf(&verts, 2, &pp_ints);
        let g2 = s2.get_spgf(&verts, 2, &pp_ints);
        let g3 = s3.get_spgf(&verts, 2, &pp_ints);

        let max_ret_les = |a: &GreenTimeStep, b: &GreenTimeStep| {
            let n = a.tstp as i64;
            let mut d = 0.0f64;
            for j in 0..=n {
                for (x, y) in a
                    .ret
                    .raw_block_at(n, j)
                    .iter()
                    .zip(b.ret.raw_block_at(n, j))
                {
                    d = d.max((*x - *y).abs());
                }
                for (x, y) in a
                    .less
                    .raw_block_at(j, n)
                    .iter()
                    .zip(b.less.raw_block_at(j, n))
                {
                    d = d.max((*x - *y).abs());
                }
            }
            d
        };
        let oca = max_ret_les(&g1[0], &g2[0]);
        assert!(oca > 1e-8, "order-2 OCA GF closure is inert: {oca:.3e}");
        // the part of the order 3: there is one, and it is a small
        // increment on the closure of the order 2, not a different one
        let third = max_ret_les(&g2[0], &g3[0]);
        eprintln!(
            "order-2 part {oca:.3e}, order-3 part {third:.3e} (ratio {:.3e})",
            third / oca
        );
        assert!(
            third > 1.0e-5,
            "the order-3 part of the Green's function is missing: {third:.3e}"
        );
        assert!(
            third < oca / 10.0,
            "the order 3 is not built on the closure of the order 2: its part {third:.3e} against the order-2 part {oca:.3e}"
        );
    }

    /// The imaginary-time grid the chain evaluator needs is reported
    /// before a chain is fitted, with the smallest grid that resolves
    /// the Matsubara components. The single-band atom `U = 4` on two
    /// bath levels under `Solver::Xca` of the order 3, the default
    /// settings: the grid of 28 imaginary-time points resolves the DLR
    /// basis of the cutoff `w_max = 4.8` (the Matsubara step runs and
    /// says the report once, as a warning), but not the Matsubara
    /// components of the orders >= 3 (their largest rate is `4`): the
    /// self-energy of a real-time step stops on the report.
    /// One point below the smallest grid of the report it still stops;
    /// on that grid the self-energy and the Green's functions of a step
    /// run. On this model the report names 30 points: 28 points leave
    /// 4 of the components unresolved, 29 one of them. Takes about
    /// 13 s in a debug build, about 1 s in release.
    #[test]
    fn chain_grid_report_gives_the_smallest_resolving_grid() {
        use kadanoffbaym::types::ContourGreen;

        let (nt, beta, h, kt) = (8usize, 5.0f64, 0.05f64, 3usize);
        let (w_max, coarse, u, tstp) = (4.8f64, 28usize, 4.0f64, 6i64);
        // the solver of the order 3 on `ntau` imaginary-time points
        let solver = |ntau: usize| {
            let mut s = ImpuritySolver::with_solver(
                nt,
                ntau,
                beta,
                h,
                kt,
                Solver::Xca,
                3,
                build(1, SectorClass::SpinResolved),
                SingleBand {
                    mu: 0.0,
                    u: vec![u; nt + 2],
                    eps_up: vec![-1.0; nt + 2],
                    eps_do: vec![0.0; nt + 2],
                },
            );
            s.set_xca_settings(XcaSettings {
                w_max,
                ..XcaSettings::DEFAULT
            });
            s
        };
        // two bath levels on the contour of `ntau` imaginary-time
        // points: the forward channel and the backward one
        let bath = |ntau: usize| -> [ContourGreen; 2] {
            let contour = Contour::new(nt as i64, ntau as i64, 1, 1, nt as f64 * h, beta);
            let dtau = beta / ntau as f64;
            let fb = |eps: f64| 1.0 / (1.0 + (beta * eps).exp());
            let levels: [(f64, f64); 2] = [(0.25, 0.5), (0.16, -0.8)];
            let mut d1 = ContourGreen::new(&contour, Sign::Fermi, Complex::ZERO);
            let mut d1c = ContourGreen::new(&contour, Sign::Fermi, Complex::ZERO);
            for n in 0..=nt as i64 {
                for j in 0..=n {
                    let dt = h * (n - j) as f64;
                    let (mut g, mut l) = (Complex::ZERO, Complex::ZERO);
                    for &(v2, eps) in &levels {
                        let e = (-Complex::I * eps * dt).exp();
                        g += Complex::new(0.0, -1.0) * v2 * (1.0 - fb(eps)) * e;
                        l += Complex::new(0.0, 1.0) * v2 * fb(eps) * e;
                    }
                    d1.ret.block_mut(d1.ret.idx(n, j))[0] = g;
                    d1.less.block_mut(d1.less.idx(j, n))[0] = l;
                    d1c.ret.block_mut(d1c.ret.idx(n, j))[0] = l;
                    d1c.less.block_mut(d1c.less.idx(j, n))[0] = g;
                }
                for m in 0..=ntau as i64 {
                    let tau = dtau * m as f64;
                    let mut tv = Complex::ZERO;
                    for &(v2, eps) in &levels {
                        let e = (-Complex::I * eps * h * n as f64).exp();
                        tv += Complex::new(0.0, 1.0)
                            * v2
                            * (1.0 - fb(eps))
                            * e
                            * Complex::new((-eps * tau).exp(), 0.0);
                    }
                    d1.lmix.raw_block_at_mut(n, m)[0] = tv;
                    d1c.lmix.raw_block_at_mut(n, m)[0] = tv.conj();
                }
            }
            for i in 0..=ntau {
                let t = dtau * i as f64;
                let mut val = Complex::ZERO;
                for &(v2, eps) in &levels {
                    val += Complex::new(
                        -v2 * ((-(beta - t) * eps).exp() / (1.0 + (-beta * eps).exp())),
                        0.0,
                    );
                }
                d1.mat.block_mut(i)[0] = val;
            }
            for i in 0..=ntau {
                let fwd = d1.mat.block(ntau - i)[0];
                d1c.mat.block_mut(i)[0] = -fwd;
            }
            [d1, d1c]
        };
        let hs = build(1, SectorClass::SpinResolved);
        let (cua, cuc, cda, cdc) = (
            hs.flavor(0, 0, false),
            hs.flavor(0, 0, true),
            hs.flavor(0, 1, false),
            hs.flavor(0, 1, true),
        );
        fn channels(
            d: &[ContourGreen; 2],
            cua: usize,
            cuc: usize,
            cda: usize,
            cdc: usize,
        ) -> [Hybridization<'_>; 4] {
            [
                Hybridization {
                    delta: &d[0],
                    op_cre_fl: cuc,
                    op_ann_fl: cua,
                    fermion: true,
                    backward: false,
                },
                Hybridization {
                    delta: &d[1],
                    op_cre_fl: cua,
                    op_ann_fl: cuc,
                    fermion: true,
                    backward: true,
                },
                Hybridization {
                    delta: &d[0],
                    op_cre_fl: cdc,
                    op_ann_fl: cda,
                    fermion: true,
                    backward: false,
                },
                Hybridization {
                    delta: &d[1],
                    op_cre_fl: cda,
                    op_ann_fl: cdc,
                    fermion: true,
                    backward: true,
                },
            ]
        }
        // the smallest grid of a report
        fn smallest(report: &str) -> usize {
            report
                .split(" has ")
                .nth(1)
                .and_then(|t| t.split(" points").next())
                .and_then(|t| t.parse().ok())
                .expect("the report gives the smallest grid")
        }
        // the real-time rows of the propagators: the atomic form of
        // every sector on the pseudo-particle level of the solver (the
        // Matsubara step fills the Matsubara component only)
        fn atomic_rows(s: &mut ImpuritySolver) {
            let (nt, ntau, beta, h) = (s.nt, s.ntau, s.beta, s.h);
            let dtau = beta / ntau as f64;
            for k in 0..s.hs.ns() {
                let h0 = s.ham.sector_block(&s.hs, k, -1);
                let de = h0.get(0, 0).re - s.pp_mu;
                let n_s = (-beta * de).exp();
                for n in 0..=nt as i64 {
                    for j in 0..=n {
                        let e = (-Complex::I * de * h * (n - j) as f64).exp();
                        s.pp_g[k].ret.raw_block_at_mut(n, j)[0] =
                            Complex::new(0.0, -1.0) * (1.0 + n_s) * e;
                        s.pp_g[k].less.raw_block_at_mut(j, n)[0] = Complex::new(0.0, 1.0) * n_s * e;
                    }
                    for m in 0..=ntau as i64 {
                        let e = (-Complex::I * de * h * n as f64).exp();
                        s.pp_g[k].lmix.raw_block_at_mut(n, m)[0] = Complex::new(0.0, 1.0)
                            * (1.0 + n_s)
                            * e
                            * Complex::new((-de * dtau * m as f64).exp(), 0.0);
                    }
                }
            }
        }
        // the message the self-energy of the step stops on, if it stops
        fn stopped_on(s: &mut ImpuritySolver, tstp: i64, ints: &[Hybridization]) -> Option<String> {
            std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| s.update_sigma(tstp, ints)))
                .err()
                .and_then(|p| p.downcast_ref::<String>().cloned())
        }

        // the coarse grid: the Matsubara step runs and says the report
        // once; the self-energy of the step stops on it
        let least = {
            let mut s = solver(coarse);
            let d = bath(coarse);
            let ints = channels(&d, cua, cuc, cda, cdc);
            s.pp_step(MATSUBARA, &ints);
            assert!(
                s.chain_grid_warned,
                "the Matsubara step says the report once, as a warning"
            );
            let report = s
                .chain_grid_report(&ints, &s.sigma_chain_functions(&ints))
                .expect("the coarse grid does not resolve the Matsubara components");
            eprintln!("the grid of {coarse} points: {report}");
            atomic_rows(&mut s);
            assert_eq!(
                stopped_on(&mut s, tstp, &ints).as_deref(),
                Some(report.as_str()),
                "the self-energy of the step stops on the report of the Matsubara step"
            );
            smallest(&report)
        };
        eprintln!("the smallest grid that resolves the components: {least} points");
        assert!(
            least > coarse,
            "the report names a grid beyond the one of the solver"
        );

        // one point below the smallest grid: the Matsubara step runs,
        // the self-energy of the step still stops on the report, of the
        // same grid
        {
            let mut s = solver(least - 1);
            let d = bath(least - 1);
            let ints = channels(&d, cua, cuc, cda, cdc);
            s.pp_step(MATSUBARA, &ints);
            let report = s
                .chain_grid_report(&ints, &s.sigma_chain_functions(&ints))
                .expect("one point below the smallest grid the components are not resolved");
            assert_eq!(smallest(&report), least, "{report}");
            atomic_rows(&mut s);
            assert!(
                stopped_on(&mut s, tstp, &ints).is_some(),
                "the self-energy of the step still stops on the report"
            );
        }

        // the smallest grid: the Matsubara step says nothing, the
        // self-energy and the Green's functions of a step run
        {
            let mut s = solver(least);
            let d = bath(least);
            let ints = channels(&d, cua, cuc, cda, cdc);
            s.pp_step(MATSUBARA, &ints);
            assert!(
                !s.chain_grid_warned,
                "the Matsubara step says nothing on the smallest grid"
            );
            let report = s
                .chain_grid_report(&ints, &s.sigma_chain_functions(&ints))
                .is_none();
            assert!(report, "the smallest grid resolves the components");
            atomic_rows(&mut s);
            s.update_sigma(tstp, &ints);
            eprintln!("the self-energy of the step {tstp} through the chain evaluator: done");
            let verts = crate::dmft::get_gf_verts(&s);
            let g = s.get_spgf(&verts, tstp, &ints);
            eprintln!(
                "the Green's functions of {} vertices at the step {tstp}: {} rows, done",
                verts.len(),
                g.len()
            );
        }
    }
}
