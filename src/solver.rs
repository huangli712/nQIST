// Project : nQIST
// File    : src/solver.rs
// Purpose : PPSC pseudo-particle impurity solver state machine
//           (blueprint ppsc/solver.hpp + ppsc.cpp)
//
//           The XCA side of the solver (`Solver::Xca`) lives with the XCA
//           code (`crate::xca::impurity`).

use crate::hamilton::LocalHamiltonian;
use crate::hilbert::HilbertSpace;
use crate::io::{dens_pp_mu_line, pp_dens_pp_mu_line};
use crate::ppsc::nca::{self, GfVertex, Hybridization, adjoint_raw};
use crate::ppsc::oca;
use crate::xca::XcaSettings;
use crate::xca::solver::Normalization;
use crate::xca::twotime::LineCache;
use std::fmt::{Display, Formatter};
use kadanoffbaym::complex::Complex;
use kadanoffbaym::dyson::{pseudo_dyson_mat, pseudo_dyson_start, pseudo_dyson_timestep};
use kadanoffbaym::linalg::{DenseMat, eigh};
use kadanoffbaym::types::{
    Contour, ContourGreen, GreenTimeStep, MATSUBARA, PseudoGreen, Sign, TimeFunction,
};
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
    /// `m = 1..=order` on the DLR basis ([`crate::xca`] through
    /// [`crate::xca::bridge`]); order 1 reproduces NCA and order 2 OCA
    /// up to the discretization of the imaginary-time grid, orders >= 3
    /// add the crossing topologies. Real-time steps take the real-time
    /// kernels of `xca` at orders 1 and 2 and its chain evaluator
    /// (`crate::xca::chain`) at the orders >= 3.
    Xca,
    /// IPT (weak-coupling second-order sunset on the Bethe lattice).
    /// Select it through [`crate::ipt::IptSolver`], not through
    /// [`ImpuritySolver`]; only `order = 2` is implemented today.
    Ipt,
    /// TCI ([`crate::tci`]): the self-energy by the chains and the
    /// Green's functions by the rings of the skeleton expansion of the
    /// hybridization on the stored propagators, the orders 1, 2 and 3 on
    /// every component; the options of its integrals in
    /// [`ImpuritySolver::tci_options`]. The equilibrium and the
    /// real-time steps take a bosonic bath too (the Holstein/Hirsch
    /// line).
    Tci,
}

/// A failure of one solver-family step or entry point.
///
/// The typed TCI error keeps its [`crate::tci::TciError`] payload; the
/// other families currently carry their message text. The legacy
/// `update_sigma`, `get_spgf`, `get_spgf_mat` and `pp_step` methods
/// remain panic wrappers around the `try_*` entries for compatibility.
#[derive(Clone, Debug, PartialEq)]
pub enum SolverError {
    /// A failure of `Solver::Ppsc`.
    Ppsc(String),
    /// A failure of `Solver::Xca`.
    Xca(String),
    /// A typed failure of `Solver::Tci`.
    Tci(crate::tci::TciError),
    /// A family-independent input or range error, or unsupported use.
    Unsupported(String),
}

impl Display for SolverError {
    fn fmt(&self, f: &mut Formatter<'_>) -> std::fmt::Result {
        match self {
            SolverError::Ppsc(message) => write!(f, "Solver::Ppsc: {message}"),
            SolverError::Xca(message) => write!(f, "Solver::Xca: {message}"),
            SolverError::Tci(error) => write!(f, "Solver::Tci: {error}"),
            SolverError::Unsupported(message) => write!(f, "{message}"),
        }
    }
}

impl std::error::Error for SolverError {}

impl From<crate::tci::TciError> for SolverError {
    fn from(error: crate::tci::TciError) -> Self {
        SolverError::Tci(error)
    }
}

/// The Matsubara values of one hybridization channel, kept from the last
/// Matsubara step for the frequency-axis entries of [`ImpuritySolver`].
#[derive(Clone, Debug)]
pub(crate) struct MatsubaraChannel {
    pub(crate) mat: Vec<Complex>,
    pub(crate) op_cre_fl: usize,
    pub(crate) op_ann_fl: usize,
    pub(crate) fermion: bool,
    pub(crate) backward: bool,
}

impl MatsubaraChannel {
    pub(crate) fn capture(h: &Hybridization<'_>) -> Self {
        Self {
            mat: (0..=h.delta.ntau)
                .map(|m| h.delta.mat.block(m)[0])
                .collect(),
            op_cre_fl: h.op_cre_fl,
            op_ann_fl: h.op_ann_fl,
            fermion: h.fermion,
            backward: h.backward,
        }
    }

    /// The stored Matsubara values as a contour with only that component
    /// filled, enough for the Matsubara entries of the solvers.
    pub(crate) fn contour(&self, beta: f64) -> ContourGreen {
        let ntau = (self.mat.len() - 1) as i64;
        let contour = Contour::new(1, ntau, 1, 1, beta, beta);
        let mut delta = ContourGreen::new(&contour, Sign::Fermi, Complex::ZERO);
        for (m, &value) in self.mat.iter().enumerate() {
            delta.mat.block_mut(m)[0] = value;
        }
        delta
    }
}

pub struct ImpuritySolver {
    /// Solver-family selection; the meaning of `order` depends on it.
    pub solver: Solver,
    /// Real-time self-energy and single-particle Green's functions of
    /// `Solver::Xca` (orders 1 and 2) through the two-time separable
    /// lines of the bath components
    /// (`xca::twotime::TwoTimeLine`: a truncated singular
    /// value decomposition of the stored greater / lesser / mixed data
    /// on the window of the step, completed from the previous window
    /// across the steps). Reads the bath as it is stored, so
    /// it does not need time-translation invariance: the route for
    /// self-consistent non-equilibrium DMFT. Fermion channels and
    /// boson lines alike. The self-energy of the orders >= 3
    /// (`xca::chain`) is fitted to the same tolerance and rank cap,
    /// on the full window of the step, on the worker threads of the
    /// process (`NQIST_THREADS`, six at most by default;
    /// `xca::chain::add_sigma_tstp_chain`).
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
    pub(crate) rt_lines: std::cell::RefCell<LineCache>,
    /// Whether the report of [`Self::chain_grid_report`] was printed at
    /// a Matsubara step already (once a run).
    pub(crate) chain_grid_warned: bool,
    /// DLR cutoff of the equilibrium engine of `Solver::Xca`; the
    /// imaginary-time grid must resolve its basis, `ntau >= beta
    /// xca_w_max`.
    pub xca_w_max: f64,
    /// [`XcaSettings::auto_w_max`] of the settings in force.
    pub(crate) xca_auto_w_max: bool,
    /// DLR accuracy of the hybridization expansion of `Solver::Xca`
    /// ([`crate::xca::bridge`]), of every order in equilibrium.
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
    /// Normalization scheme of the Matsubara step of `Solver::Ppsc` and
    /// `Solver::Tci`.
    pub normalization: Normalization,
    /// The engine behind `Solver::Xca` ([`crate::xca::bridge::Engine`]),
    /// built by the constructors for that solver; `None` otherwise.
    pub xca: Option<crate::xca::bridge::Engine>,
    /// Explicit multi-pole lines for the equilibrium bosonic bath of
    /// `Solver::Xca` (physical poles and coefficients, the convention of
    /// [`crate::xca::boson::BosonLine::new`]); when set, the Matsubara
    /// step uses these lines with the vertex blocks of [`Self::boson`]
    /// instead of fitting `d0`/`d0_cc` as single Einstein modes.
    pub xca_boson_lines: Option<Vec<crate::xca::boson::BosonPoleLine>>,
    /// The integral settings of `Solver::Tci` ([`crate::tci`]): the
    /// Gauss-Legendre nodes per coordinate and the random check tuples of
    /// the integrals on the unit cube.
    pub tci_options: crate::tci::forms::FormOptions,
    /// The settings of the tensor cross interpolation of `Solver::Tci`:
    /// tolerance, rank and sweep limits, pivot search, rook rounds and
    /// seed.
    pub tci_fit: crate::tci::options::TciOptions,
    /// The integration and interpolation settings of the real-time rule
    /// of the grid of `Solver::Tci`: the rows of the chains and the rings
    /// of the Green's function. `None` fields keep the defaults of the
    /// solver (`kt` as the window, 16 as the degree).
    pub tci_realtime: crate::tci::options::TciRealtimeOptions,
    /// The Matsubara hybridization channels of the last Matsubara step of
    /// `Solver::Ppsc` and `Solver::Tci`, for the frequency-axis entries
    /// ([`Self::get_gf_poles`], [`Self::get_gf_iw`], [`Self::get_sigma_iw`]).
    pub(crate) last_matsubara: Option<Vec<MatsubaraChannel>>,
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
    /// topologies); [`Solver::Tci`] accepts 1, 2 and 3.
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
    /// the NCA and OCA diagrams of `Solver::Ppsc` and the XCA diagrams
    /// under `Solver::Xca` at every order, in equilibrium and in real
    /// time (the two-time kernels of the orders 1 and 2 and the chain
    /// evaluator of the orders >= 3 both take the boson lines), and
    /// the chains and the rings of `Solver::Tci` in equilibrium and in
    /// real time.
    pub boson: Option<crate::ppsc::nca::BosonBath>,
    /// Density matrix per time step (`rho[tstp + 1][sector]`).
    pub rho: Vec<Vec<DenseMat>>,
    /// Pseudo-particle chemical potential.
    pub pp_mu: f64,
    /// The cumulative report of the Form S integrals of `Solver::Tci`.
    pub(crate) tci_report: std::cell::RefCell<crate::tci::TciReport>,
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
            normalization: Normalization::Classic,
            xca: None,
            xca_boson_lines: None,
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
            tci_report: std::cell::RefCell::new(crate::tci::TciReport::default()),
            boson: None,
            tci_options: crate::tci::forms::FormOptions::DEFAULT,
            tci_fit: crate::tci::options::TciOptions::SOLVER_DEFAULT,
            tci_realtime: crate::tci::options::TciRealtimeOptions::default(),
            last_matsubara: None,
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
    ///   XCA(1)+XCA(2) (OCA equivalent), >= 3 = the full XCA series
    ///   truncated at `order`. In equilibrium (the Matsubara step of
    ///   [`Self::pp_step`]) every order is solved by the DLR engine
    ///   ([`crate::xca::bridge::Engine`]) and the orders `1` and `2` agree
    ///   with NCA and OCA up to the discretization of the grid. Real-time
    ///   steps: orders 1 and 2 take the real-time kernels of `xca` through the
    ///   two-time separable lines of the bath components (no
    ///   time-translation invariance needed); orders >= 3 the chain
    ///   evaluator `xca::chain` (blocks on the states of the sectors,
    ///   single- and multi-band models; fermionic and bosonic bath
    ///   lines), which reads every
    ///   propagator and bath line as
    ///   stored too.
    /// - `Solver::Tci`: `order` 1, 2 or 3, the chains and the rings of
    ///   [`crate::tci`] on the stored propagators with fermionic and
    ///   bosonic bath lines; the Matsubara steps by the integrals of
    ///   Form S ([`Self::tci_options`]) at the evaluated orders, the
    ///   real-time rows by the rule of the grid ([`Self::tci_realtime`]),
    ///   with the cumulative interpolation report in
    ///   [`ImpuritySolver::tci_report`].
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
            Solver::Tci => assert!(
                (1..=3).contains(&order),
                "TCI solver supports the orders 1, 2 and 3"
            ),
            Solver::Ipt => {
                panic!("the IPT solver is a separate type: use ipt::IptSolver::with_solver")
            }
        }
        let mut s = Self::new(nt, ntau, beta, h, kt, order, hs, ham);
        s.solver = solver;
        s.build_xca_engine();
        s
    }

    /// Attach (or detach) a static boson bath for Holstein/Hirsch
    /// calculations. The bath carries the coupling-scaled free phonon
    /// propagators and the diagonal vertex blocks; it contributes
    /// additional NCA/OCA/XCA diagrams to the pseudo-particle
    /// self-energies in [`Self::update_sigma`] and to the
    /// equilibrium single-particle Green's function, and the boson
    /// lines of the chains and the rings of `Solver::Tci` in
    /// equilibrium and in real time.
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
    pub fn set_boson_bath(&mut self, bath: Option<crate::ppsc::nca::BosonBath>) {
        // The boson lines enter the XCA kernels at every order, in
        // equilibrium and in real time (`set_sigma_tstp_xca`,
        // `get_spgf_xca`); the equilibrium engine and the precheck of
        // the orders >= 3 take a single Einstein mode unless explicit
        // multi-pole lines are set with `set_xca_boson_lines`.
        self.boson = bath.map(|mut b| {
            crate::boson::scale_boson_propagator(&mut b.d0, 0.5);
            crate::boson::scale_boson_propagator(&mut b.d0_cc, 0.5);
            b
        });
    }

    /// Attach a multi-mode Holstein/Hirsch bosonic bath with one shared
    /// vertex: the modes `(omega_k, lambda_k^2)` are summed into the
    /// stored `d0` and mirrored `d0_cc` of [`Self::boson`] (used by
    /// `Solver::Ppsc`, `Solver::Tci` and the real-time paths of
    /// `Solver::Xca`), and the explicit multi-pole line of the XCA
    /// equilibrium engine is set at the same time. The coupling is the
    /// physical `lambda_k` counted once.
    pub fn set_boson_modes(&mut self, modes: &[(f64, f64)]) -> Result<(), String> {
        let d0 = crate::boson::multi_mode_phonon(
            self.nt,
            self.ntau,
            self.beta,
            self.h,
            modes,
        )?;
        let contour = Contour::new(
            self.nt as i64,
            self.ntau as i64,
            1,
            1,
            self.nt as f64 * self.h,
            self.beta,
        );
        let mut d0_cc = ContourGreen::new(&contour, Sign::Bose, Complex::ZERO);
        crate::boson::set_bwd_from_fwd_boson_mat(&mut d0_cc, &d0);
        for tstp in 0..=self.nt as i64 {
            crate::boson::set_bwd_from_fwd_boson_tstp(tstp, &mut d0_cc, &d0);
        }
        let bath = crate::ppsc::nca::BosonBath {
            d0,
            d0_cc,
            blocks: crate::boson::docc_blocks(&self.hs),
        };
        self.set_boson_bath(Some(bath));
        let (mut poles, mut coefs) = (Vec::new(), Vec::new());
        for &(omega, coupling_sq) in modes {
            if !omega.is_finite() || omega <= 0.0 {
                return Err(format!(
                    "bosonic mode: the frequency {omega} is not a finite positive number"
                ));
            }
            if !coupling_sq.is_finite() || coupling_sq < 0.0 {
                return Err(format!(
                    "bosonic mode: the coupling squared {coupling_sq} is not a finite non-negative number"
                ));
            }
            let n_b = 1.0 / ((self.beta * omega).exp() - 1.0);
            poles.push(omega);
            coefs.push(-0.5 * coupling_sq * (n_b + 1.0));
            poles.push(-omega);
            coefs.push(-0.5 * coupling_sq * n_b);
        }
        let line = crate::xca::boson::BosonPoleLine::new(poles, coefs)?;
        self.set_xca_boson_lines(Some(vec![line.clone(), line]));
        Ok(())
    }

    /// Set explicit multi-pole lines for the equilibrium bosonic bath of
    /// `Solver::Xca`. The lines are in physical units (the convention of
    /// [`crate::xca::boson::BosonLine::new`]) and each line is a separate
    /// boson channel of the engine. The vertex blocks still come from
    /// [`Self::boson`], so [`Self::set_boson_bath`] must be called as
    /// well; when `lines` is `Some`, the Matsubara step uses these lines
    /// instead of fitting `d0`/`d0_cc` as single Einstein modes.
    pub fn set_xca_boson_lines(&mut self, lines: Option<Vec<crate::xca::boson::BosonPoleLine>>) {
        self.xca_boson_lines = lines;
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
        if matches!(self.solver, Solver::Ppsc | Solver::Tci)
            && self.normalization != Normalization::Classic
        {
            return crate::normalization::normalize_matsubara(self);
        }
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
                    *z *= f;
                }
            }
        }
        self.pp_mu += dlam;
        dens_pp_mu_line(dens, self.pp_mu)
    }

    /// Symmetrize the Matsubara component
    /// `mat[m] = 0.5 * (mat[m] + mat[m]^dag)` for `m = 0..=ntau`
    /// (blueprint `force_matsubara_hermitian`).
    pub(crate) fn force_matsubara_hermitian(g: &mut PseudoGreen, ntau: usize) {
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

    /// Refresh the pseudo-particle self-energies at `tstp` (blueprint
    /// `update_sigma`): Matsubara axis or real-time kernels, dispatched
    /// on `tstp`; the real-time kernels are the NCA/OCA ones under
    /// `Solver::Ppsc`, [`Self::set_sigma_tstp_xca`] under `Solver::Xca`
    /// and the chains under `Solver::Tci` ([`crate::tci::impurity`]).
    pub fn update_sigma(&mut self, tstp: i64, pp_ints: &[Hybridization]) {
        if tstp == MATSUBARA && matches!(self.solver, Solver::Ppsc | Solver::Tci) {
            self.last_matsubara = Some(pp_ints.iter().map(MatsubaraChannel::capture).collect());
        }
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
                Solver::Tci => crate::tci::impurity::update_sigma(self, tstp, pp_ints),
                Solver::Ipt => panic!("ImpuritySolver cannot run the IPT solver"),
            }
        } else {
            if self.solver == Solver::Tci {
                crate::tci::impurity::update_sigma(self, tstp, pp_ints);
                return;
            }
            if matches!(self.solver, Solver::Xca) {
                self.check_real_time_grid();
                self.set_sigma_tstp_xca(tstp, pp_ints)
                    .unwrap_or_else(|e| panic!("{e}"));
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
                let skip = diagnostic_switch(SKIP_OCA_SIGMA);
                for d in &diagrams {
                    if !skip {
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

    /// Matsubara single-particle Green's functions per GF vertex as a
    /// `Result`: on `Solver::Xca` the failures of the engine fit and on
    /// `Solver::Tci` the typed errors of the rings come back as
    /// [`SolverError`]; `Solver::Ppsc` validates its order.
    pub fn try_get_spgf_mat(
        &self,
        verts: &[GfVertex],
        pp_ints: &[Hybridization],
    ) -> Result<Vec<Vec<Complex>>, SolverError> {
        let _timed = crate::progress::Timed::new("solver", "get_spgf_mat");
        match self.solver {
            Solver::Ppsc => {
                if self.order != 1 && self.order != 2 {
                    return Err(SolverError::Ppsc(format!(
                        "PPSC solver supports order 1 (NCA) and 2 (OCA), got {}",
                        self.order
                    )));
                }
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
                Ok(out)
            }
            Solver::Xca => self
                .xca
                .as_ref()
                .ok_or_else(|| SolverError::Xca("Solver::Xca without its engine".to_string()))?
                .green_on_grid(verts)
                .map_err(SolverError::Xca),
            Solver::Tci => crate::tci::impurity::try_green_matsubara_typed(self, verts, pp_ints)
                .map_err(SolverError::Tci),
            Solver::Ipt => Err(SolverError::Unsupported(
                "ImpuritySolver cannot run the IPT solver".to_string(),
            )),
        }
    }

    /// Matsubara component of the NCA single-particle Green's
    /// functions per GF vertex (blueprint `get_spgf` at `tstp = -1`).
    /// Panics on an error of [`Self::try_get_spgf_mat`].
    pub fn get_spgf_mat(&self, verts: &[GfVertex], pp_ints: &[Hybridization]) -> Vec<Vec<Complex>> {
        self.try_get_spgf_mat(verts, pp_ints)
            .unwrap_or_else(|e| panic!("{e}"))
    }

    /// Real-time single-particle Green's functions per GF vertex at
    /// `tstp >= 0` (blueprint `get_spgf`): the NCA/OCA kernels under
    /// `Solver::Ppsc`, the real-time kernels of `xca` under `Solver::Xca`
    /// ([`Self::get_spgf_xca`]) and the rings under `Solver::Tci`.
    /// The self-energy of a step as a `Result`: on `Solver::Xca` the
    /// failures of [`Self::update_sigma`] (the `nt >= kt` precondition and
    /// the grid report of the real-time orders >= 3) and on `Solver::Tci`
    /// the errors of its chains and integrals come back as an error
    /// instead of a panic; the other solvers take [`Self::update_sigma`].
    pub fn try_update_sigma(&mut self, tstp: i64, pp_ints: &[Hybridization]) -> Result<(), String> {
        if self.solver == Solver::Xca {
            if tstp == MATSUBARA {
                return Err(
                    "Solver::Xca: the Matsubara self-energy is the self-consistent solution of `pp_step`; `update_sigma` has no Matsubara step for it".to_string(),
                );
            }
            if let Some(error) = self.real_time_grid_error() {
                return Err(error);
            }
            return self.set_sigma_tstp_xca(tstp, pp_ints);
        }
        if self.solver == Solver::Tci {
            return crate::tci::impurity::try_update_sigma(self, tstp, pp_ints);
        }
        self.update_sigma(tstp, pp_ints);
        Ok(())
    }

    /// The real-time Green's function of a step as a `Result`: on
    /// `Solver::Xca` the failures of [`Self::get_spgf`] (the `nt >= kt`
    /// precondition and the grid report of the real-time orders >= 3) and
    /// on `Solver::Tci` the errors of its rings come back as an error
    /// instead of a panic; the other solvers take [`Self::get_spgf`].
    pub fn try_get_spgf(
        &self,
        verts: &[GfVertex],
        tstp: i64,
        pp_ints: &[Hybridization],
    ) -> Result<Vec<GreenTimeStep>, String> {
        if self.solver == Solver::Xca {
            if tstp < 0 {
                return Err(format!(
                    "Solver::Xca: the Green's function step {tstp} is not on the real-time axis"
                ));
            }
            if let Some(error) = self.real_time_grid_error() {
                return Err(error);
            }
            let contour = Contour::new(
                self.nt as i64,
                self.ntau as i64,
                1,
                1,
                self.nt as f64 * self.h,
                self.beta,
            );
            return self.get_spgf_xca(&contour, verts, tstp, pp_ints);
        }
        if self.solver == Solver::Tci {
            return crate::tci::impurity::try_green_time_step(self, verts, tstp, pp_ints);
        }
        Ok(self.get_spgf(verts, tstp, pp_ints))
    }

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
        if self.solver == Solver::Tci {
            return crate::tci::impurity::green_time_step(self, verts, tstp, pp_ints);
        }
        if matches!(self.solver, Solver::Xca) {
            self.check_real_time_grid();
            return self
                .get_spgf_xca(&contour, verts, tstp, pp_ints)
                .unwrap_or_else(|e| panic!("{e}"));
        }
        let mut out = nca::gf_tstp(&contour, tstp, &self.hs, &self.pp_g, verts);
        // OCA vertex diagrams at the order 2 (the largest order of
        // `Solver::Ppsc`; the orders >= 3 run through `Solver::Xca`
        // and the chain evaluator).
        if self.order >= 2 {
            let channels = oca::channels_with_bath(pp_ints, self.boson.as_ref());
            let diagrams = oca::build_gf_diagrams_oca_channels(&self.hs, verts, &channels);
            let integ = Integrator::new(self.kt as i64);
            let pp_g = &self.pp_g;
            let beta = self.beta;
            let h = self.h;
            let kt = self.kt as i64;
            let skip = diagnostic_switch(SKIP_OCA_GF);
            for d in &diagrams {
                if !skip {
                    oca::add_gf_tstp_oca(tstp, d, pp_g, beta, h, kt, &integ, &mut out[d.vertex]);
                }
            }
        }
        out
    }

    /// Full two-time single-particle Green's function on the real-time
    /// grid: evaluates the per-time row kernels and fills every retarded
    /// row and lesser column. The closure is the one of
    /// [`Self::get_spgf`] for the solver (NCA and OCA under
    /// `Solver::Ppsc`, the XCA kernels under `Solver::Xca`). Cost is
    /// O(nt) row evaluations (with the chain evaluator of the orders
    /// >= 3 once per row); use [`Self::get_spgf`] for a single time.
    pub fn get_spgf_full(
        &self,
        verts: &[GfVertex],
        pp_ints: &[Hybridization],
        t_end: i64,
    ) -> Vec<GreenTimeStep> {
        self.try_get_spgf_full(verts, pp_ints, t_end)
            .unwrap_or_else(|e| panic!("{e}"))
    }

    /// [`Self::get_spgf_full`] as a `Result`: the per-step errors of
    /// [`Self::try_get_spgf`] and the range check come back as
    /// [`SolverError`].
    pub fn try_get_spgf_full(
        &self,
        verts: &[GfVertex],
        pp_ints: &[Hybridization],
        t_end: i64,
    ) -> Result<Vec<GreenTimeStep>, SolverError> {
        if t_end < 0 || t_end > self.nt as i64 {
            return Err(SolverError::Unsupported(format!(
                "get_spgf_full: t_end out of range ({t_end}, nt = {})",
                self.nt
            )));
        }
        let mut full = self
            .try_get_spgf(verts, t_end, pp_ints)
            .map_err(Self::string_error)?;
        for n in 0..=t_end {
            let row = self
                .try_get_spgf(verts, n, pp_ints)
                .map_err(Self::string_error)?;
            for (f, r) in full.iter_mut().zip(&row) {
                for j in 0..=n {
                    f.ret.raw_block_at_mut(n, j)[0] = r.ret.raw_block_at(n, j)[0];
                    f.less.raw_block_at_mut(j, n)[0] = r.less.raw_block_at(j, n)[0];
                }
            }
        }
        Ok(full)
    }

    /// Wraps the string errors of the legacy `try_*` entries without
    /// stripping the family prefix they already carry.
    fn string_error(error: String) -> SolverError {
        SolverError::Unsupported(error)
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
        assert!(n >= k && n < self.nt as i64, "extrapolate_timestep: range");
        let p = extrapolation_weights(&Integrator::new(k));
        for s in 0..self.hs.ns() {
            extrapolate_ppgf_row(n, k, &p, &mut self.pp_g[s]);
        }
    }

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

    /// One pseudo-particle sweep over the window (blueprint
    /// `pp_step`): for a start-window step `0 <= tstp <= kt` the
    /// window `0..=kt` is solved in one shot, otherwise the single
    /// step `tstp`. Returns the `dens, pp_mu = ...` line on the
    /// Matsubara axis, `None` otherwise.
    ///
    /// This remains the legacy panic-wrapping entry; use
    /// [`Self::try_pp_step`] for the family errors.
    pub fn pp_step(&mut self, tstp: i64, pp_ints: &[Hybridization]) -> Option<String> {
        self.try_pp_step(tstp, pp_ints)
            .unwrap_or_else(|e| panic!("{e}"))
    }

    /// [`Self::pp_step`] as a `Result`: `Solver::Tci` returns its typed
    /// errors and `Solver::Xca` returns its engine/grid errors; the
    /// legacy entry wraps this method with a panic.
    pub fn try_pp_step(
        &mut self,
        tstp: i64,
        pp_ints: &[Hybridization],
    ) -> Result<Option<String>, SolverError> {
        let _timed = crate::progress::Timed::new("solver", format!("pp_step(tstp={tstp})"));
        if tstp == MATSUBARA && matches!(self.solver, Solver::Ppsc | Solver::Tci) {
            self.last_matsubara = Some(pp_ints.iter().map(MatsubaraChannel::capture).collect());
        }
        if tstp == MATSUBARA && self.solver == Solver::Xca {
            return self.try_xca_matsubara(pp_ints).map(Some);
        }
        let solver_kind = self.solver;
        let family_error = move |message: String| match solver_kind {
            Solver::Ppsc => SolverError::Ppsc(message),
            Solver::Xca => SolverError::Xca(message),
            Solver::Tci => SolverError::Tci(crate::tci::TciError::BadInput(message)),
            Solver::Ipt => SolverError::Unsupported(message),
        };
        if tstp != MATSUBARA {
            if let Some(error) = self.real_time_grid_error() {
                return Err(family_error(error));
            }
        }
        let (n1, n2) = if tstp <= self.kt as i64 && tstp >= 0 {
            (0, self.kt as i64)
        } else {
            (tstp, tstp)
        };
        for n in n1..=n2 {
            match self.solver {
                Solver::Xca => self.try_update_sigma(n, pp_ints).map_err(SolverError::Xca)?,
                Solver::Tci => crate::tci::impurity::try_update_sigma_typed(self, n, pp_ints)
                    .map_err(SolverError::Tci)?,
                Solver::Ppsc | Solver::Ipt => self.update_sigma(n, pp_ints),
            }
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
        Ok(line)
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

/// The diagnostic switches that disable a real-time OCA kernel of
/// `Solver::Ppsc` ([`diagnostic_switch`]): the self-energy kernel and
/// the vertex-correction kernel of the Green's function.
const SKIP_OCA_SIGMA: &str = "NQIST_SKIP_OCA_SIGMA";
const SKIP_OCA_GF: &str = "NQIST_SKIP_OCA_GF";

/// Whether a diagnostic switch that is present in the environment
/// (`set`) is in force in this build (`debug`: a debug build): in a
/// debug build only, so that a variable left in a shell profile cannot
/// silently change the results of a release run.
fn diagnostic_switch_in_force(set: bool, debug: bool) -> bool {
    debug && set
}

/// Whether the diagnostic switch `name` ([`SKIP_OCA_SIGMA`],
/// [`SKIP_OCA_GF`]) is in force ([`diagnostic_switch_in_force`]). A
/// switch that is present is reported once, as in force or as ignored.
fn diagnostic_switch(name: &'static str) -> bool {
    let set = std::env::var_os(name).is_some();
    if set {
        static WARNED: std::sync::Once = std::sync::Once::new();
        WARNED.call_once(|| {
            if diagnostic_switch_in_force(true, cfg!(debug_assertions)) {
                eprintln!(
                    "warning: {name} is set: the real-time OCA kernel it names is disabled (diagnostic switch, debug builds only)"
                );
            } else {
                eprintln!(
                    "warning: {name} is set but ignored: the diagnostic switches act in debug builds only"
                );
            }
        });
    }
    diagnostic_switch_in_force(set, cfg!(debug_assertions))
}

// ------------------------------------------------------------------
// tests
// ------------------------------------------------------------------

#[cfg(test)]
#[path = "../tests/units/solver/tests.rs"]
mod tests;
