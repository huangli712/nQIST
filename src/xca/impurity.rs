// Project : nQIST
// File    : src/xca/impurity.rs
// Purpose : the XCA side of `ImpuritySolver` (`Solver::Xca`): its
//           settings, the equilibrium engine, the real-time steps of
//           every order, the Green's functions and correlators.

//! The XCA side of [`ImpuritySolver`](crate::solver::ImpuritySolver):
//! [`XcaSettings`] and the `impl` block of `Solver::Xca`: the
//! equilibrium engine behind the Matsubara step, the real-time
//! self-energy and Green's function entries (the two-time kernels at
//! the orders 1 and 2, the chain evaluator from the order 3 on), the
//! correlators in equilibrium and in real time, and the grid precheck
//! of the chain evaluator. The state machine that dispatches to them
//! (`pp_step`, `update_sigma`, `get_spgf`) stays in `crate::solver`.

use crate::hamilton::LocalHamiltonian;
use crate::hilbert::HilbertSpace;
use crate::io::dens_pp_mu_line;
use crate::ppsc::nca::{GfVertex, Hybridization};
use crate::solver::{ImpuritySolver, Solver};
use crate::xca;
use crate::xca::solver::Normalization;
use crate::xca::twotime::TwoTimeLine;
use kadanoffbaym::complex::Complex;
use kadanoffbaym::types::{Contour, ContourGreen, GreenTimeStep, MATSUBARA, Sign};
use kadanoffbaym::weights::Integrator;

/// The margin that [`XcaSettings::auto_w_max`] and
/// [`ImpuritySolver::xca_grid_for`] give the largest level difference `R`
/// of a model: `w_max >= 1.2 R` keeps `R <= 0.83 w_max`, inside the range
/// where the pseudo-particle self-consistency converges from the order 2
/// on ([`crate::xca::bridge::Engine::level_hint`]: it stalls from
/// `R = w_max` on; the `1.05` of that warning leaves `R = 0.95 w_max`).
pub(crate) const XCA_CUTOFF_MARGIN: f64 = 1.2;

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
    /// [`crate::xca::bridge::Engine::level_hint`];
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
pub(crate) type ChainFunctions = (
    std::collections::BTreeSet<usize>,
    std::collections::BTreeSet<(usize, bool)>,
);

impl ImpuritySolver {
    /// Build the engine behind `Solver::Xca` (and drop it for the other
    /// solvers): the model on the DLR basis of cutoff `xca_w_max` and
    /// accuracy `xca_eps`, with the normalization scheme
    /// `xca_normalization`; under [`XcaSettings::auto_w_max`] the cutoff is
    /// raised to cover the largest level difference of the model first
    /// ([`Self::raise_xca_w_max`]). The imaginary-time grid must resolve the
    /// basis at the Matsubara step, `ntau >= beta xca_w_max`.
    pub(crate) fn build_xca_engine(&mut self) {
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
    pub(crate) fn xca_engine(&self, w_max: f64) -> crate::xca::bridge::Engine {
        let mut engine = crate::xca::bridge::Engine::new(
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
    pub(crate) fn raise_xca_w_max(&mut self, rate: f64) -> bool {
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
        let engine = crate::xca::bridge::Engine::new(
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
    pub(crate) fn rt_two_time_lines<'a>(
        &self,
        sk: &[crate::skeleton::Line<'a>],
        n: usize,
    ) -> Vec<(&'a kadanoffbaym::types::ContourGreen, TwoTimeLine<'a>)> {
        let flavor = |v: &crate::skeleton::Vertex| match v {
            crate::skeleton::Vertex::Flavor(f) => Some(*f),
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
    pub(crate) fn xca_matsubara(&mut self, pp_ints: &[Hybridization]) -> String {
        let (iterations, diff, dens, pp_mu) = {
            let engine = self.xca.as_mut().expect("Solver::Xca without its engine");
            engine.tol = self.xca_tol;
            engine.maxiter = self.xca_maxiter;
            engine.hyb_tol = self.xca_compress.then_some(self.xca_hyb_tol);
            // the bosonic bath (Holstein) on the basis of the engine: the
            // lines enter the diagrams of every order; explicit multi-pole
            // lines replace the single-Einstein fit of `d0`/`d0_cc`
            let boson = if let Some(lines) = self.xca_boson_lines.as_ref() {
                self.boson
                    .as_ref()
                    .ok_or_else(|| {
                        "explicit XCA boson lines need the vertex blocks of set_boson_bath"
                            .to_string()
                    })
                    .and_then(|bath| {
                        crate::xca::bridge::boson_lines_on_basis(
                            &engine.itops,
                            lines,
                            &bath.blocks,
                            &engine.model,
                        )
                    })
                    .map(Some)
            } else {
                self.boson
                    .as_ref()
                    .map(|bath| {
                        crate::xca::bridge::boson_on_basis(&engine.itops, bath, &engine.model)
                    })
                    .transpose()
            }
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
        if self.order >= 3 && !self.chain_grid_warned && self.xca_boson_lines.is_none() {
            let functions = self.sigma_chain_functions(pp_ints);
            if let Some(report) = self.chain_grid_report(pp_ints, &functions) {
                self.chain_grid_warned = true;
                eprintln!("xca: warning: the real-time steps will stop: {report}");
            }
        }
        dens_pp_mu_line(dens, pp_mu)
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
    pub(crate) fn set_sigma_tstp_xca(
        &mut self,
        tstp: i64,
        pp_ints: &[Hybridization],
    ) -> Result<(), String> {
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
        let sk = crate::skeleton::lines(pp_ints, self.boson.as_ref());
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
        for d in &crate::skeleton::sigma1(&self.hs, &sk) {
            xca::eval1::add_sigma_tstp_xca1_twotime_line(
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
            for d in &crate::skeleton::sigma2(&self.hs, &sk) {
                xca::eval2::add_sigma_tstp_xca2_twotime_line(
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
            let mut cache = xca::arc::WeightCache::new(self.h, self.beta / self.ntau as f64);
            let mut sks = Vec::new();
            for m in 3..=self.order {
                for d in &crate::skeleton::sigma_m(&self.hs, &sk, m) {
                    sks.push(xca::chain::SigmaSkeleton::from_sigma_m(d, &self.pp_g));
                }
            }
            // the grid of the solver must resolve the Matsubara components
            // the chains read: said before anything is fitted
            let functions = self.chain_functions(pp_ints, sks.iter().map(|sk| &sk.chain));
            if let Some(report) = self.chain_grid_report(pp_ints, &functions) {
                return Err(report);
            }
            xca::chain::add_sigma_tstp_chain(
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
        Ok(())
    }

    /// Real-time steps need `nt >= kt`: the start window solves the
    /// steps `0..=kt` on the contour, and the real-time kernels of
    /// `Solver::Xca` read the bath on the window `0..=max(tstp, kt)`,
    /// so a contour with fewer time points than the integration order
    /// lacks the rows they need (an equilibrium-only run may use any
    /// `nt`; the native kernels of `Solver::Ppsc` read the rows up to
    /// `tstp` only).
    pub(crate) fn real_time_grid_error(&self) -> Option<String> {
        ((self.nt as i64) < self.kt as i64).then(|| {
            format!(
                "real-time steps need nt >= kt (the start window covers 0..=kt): nt = {}, kt = {}",
                self.nt, self.kt
            )
        })
    }

    pub(crate) fn check_real_time_grid(&self) {
        if let Some(error) = self.real_time_grid_error() {
            panic!("{error}");
        }
    }

    /// The propagators and the bath lines the self-energy skeletons of
    /// the orders >= 3 read (those of [`Self::set_sigma_tstp_xca`]), for
    /// [`Self::chain_grid_report`]: the sectors of the propagators and
    /// the channels of the lines, read along the chain.
    pub(crate) fn sigma_chain_functions(&self, pp_ints: &[Hybridization]) -> ChainFunctions {
        let sk = crate::skeleton::lines(pp_ints, self.boson.as_ref());
        let mut out: ChainFunctions = Default::default();
        for m in 3..=self.order {
            for d in &crate::skeleton::sigma_m(&self.hs, &sk, m) {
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
    pub(crate) fn chain_channel(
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
    pub(crate) fn chain_functions<'a>(
        &self,
        pp_ints: &[Hybridization],
        chains: impl Iterator<Item = &'a xca::arc::Chain<'a>>,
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
    /// Matsubara component ([`xca::chain::matsubara_resolved`]) of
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
    pub(crate) fn chain_grid_report(
        &self,
        pp_ints: &[Hybridization],
        functions: &ChainFunctions,
    ) -> Option<String> {
        let (props, deltas) = functions;
        let (beta, eps, ntau) = (self.beta, self.rt_twotime_tol, self.ntau);
        let engine = self.xca.as_ref();
        let n = self.hs.norb * 2;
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
        // the engine ([`crate::xca::bridge::hybridization_on_basis`]).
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
                let engine = engine.expect("Solver::Xca without its engine");
                let taus: Vec<f64> = (0..=points)
                    .map(|m| beta * m as f64 / points as f64)
                    .collect();
                let g = crate::xca::bridge::evaluate(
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
                    let engine = engine.expect("Solver::Xca without its engine");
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
                if !xca::chain::matsubara_resolved(&c, points, beta, eps) {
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
        if engine.is_none() {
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
            let family = match self.solver {
                Solver::Ppsc => "Solver::Ppsc",
                Solver::Tci => "Solver::Tci",
                _ => "Solver::Xca",
            };
            return Some(format!(
                "{family}: the real-time orders >= 3 need an imaginary-time grid that resolves the Matsubara components: {ntau} points cannot represent {coarse} of them within a hundredfold the tolerance {eps:.1e} ({}); raise `ntau` or loosen `rt_twotime_tol`",
                what.join(" and ")
            ));
        }
        let engine = engine.expect("Solver::Xca without its engine");
        // the hybridization on the grid of the solver, on the basis of the engine
        let coefs: Vec<Vec<Complex>> = if channels.is_empty() {
            Vec::new()
        } else {
            let delta = crate::xca::bridge::hybridization_on_grid(pp_ints, n, ntau)
                .unwrap_or_else(|e| panic!("Solver::Xca: {e}"));
            crate::xca::bridge::hybridization_on_basis(&engine.itops, &delta)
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
                    crate::xca::boson::BosonLine::fit_einstein(&taus, &reals, self.xca_w_max)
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

    /// The one-time correlators `<T A_i(tau_m) B_j(0)>` of the solution
    /// of the last Matsubara step on the imaginary-time grid, `m = 0..=ntau`:
    /// one row per `tau_m`, one column per pair `(i, j)` of the operators
    /// ([`crate::xca::bridge::Operator`]). `Solver::Xca` reads its engine;
    /// `Solver::Ppsc` and `Solver::Tci` fit their pseudo-particle
    /// propagator and hybridization of the last Matsubara step to the DLR
    /// basis and evaluate the same skeleton topologies with the XCA
    /// evaluator (orders 1..=3; the bosonic bath of the correlator path is
    /// the single Einstein mode of [`crate::xca::bridge::boson_on_basis`]).
    pub fn get_correlator(
        &self,
        ops_tau: &[&crate::xca::bridge::Operator],
        ops_0: &[&crate::xca::bridge::Operator],
    ) -> Result<Vec<Vec<Complex>>, String> {
        match self.solver {
            Solver::Xca => self
                .xca
                .as_ref()
                .ok_or_else(|| "one-time correlators need Solver::Xca".to_string())?
                .correlator_on_grid(ops_tau, ops_0),
            Solver::Ppsc | Solver::Tci => self.correlator_from_matsubara(ops_tau, ops_0),
            Solver::Ipt => {
                Err("one-time correlators are not available for Solver::Ipt".to_string())
            }
        }
    }

    /// The one-time correlators of `Solver::Ppsc` and `Solver::Tci` from
    /// the pseudo-particle propagator and the hybridization of the last
    /// Matsubara step, fitted to the DLR basis and evaluated by the XCA
    /// evaluator's skeleton topologies of the orders `1..=order`.
    fn correlator_from_matsubara(
        &self,
        ops_tau: &[&crate::xca::bridge::Operator],
        ops_0: &[&crate::xca::bridge::Operator],
    ) -> Result<Vec<Vec<Complex>>, String> {
        let channels = self.last_matsubara.as_ref().ok_or_else(|| {
            "one-time correlators of Solver::Ppsc and Solver::Tci need a Matsubara step".to_string()
        })?;
        let n = 2 * self.hs.norb;
        let deltas: Vec<ContourGreen> = channels.iter().map(|c| c.contour(self.beta)).collect();
        let pp_ints: Vec<Hybridization> = channels
            .iter()
            .zip(&deltas)
            .map(|(c, d)| Hybridization {
                delta: d,
                op_cre_fl: c.op_cre_fl,
                op_ann_fl: c.op_ann_fl,
                fermion: c.fermion,
                backward: c.backward,
            })
            .collect();
        let model = crate::xca::bridge::Model::new(&self.hs, &self.ham, MATSUBARA)?;
        let itops =
            crate::xca::imtime::ImTimeOps::new(self.beta, self.beta * self.xca_w_max, self.xca_eps);
        let delta_grid = crate::xca::bridge::hybridization_on_grid(&pp_ints, n, self.ntau)?;
        let (poles, coeffs) = crate::xca::bridge::hybridization_on_basis(&itops, &delta_grid)?;
        let mut ev = crate::xca::solver::Solver::new(
            &itops,
            &model.fock,
            &model.h_loc,
            &poles,
            &coeffs,
            self.order,
        )?;
        if let Some(bath) = &self.boson {
            let dlr_bath = crate::xca::bridge::boson_on_basis(&itops, bath, &model)?;
            ev.set_boson_bath(Some(dlr_bath))?;
        }
        let taus: Vec<f64> = (0..=self.ntau)
            .map(|m| self.beta * m as f64 / self.ntau as f64)
            .collect();
        let mut ppgf = crate::xca::sectors::Ppgf::zeros(&model.fock, itops.r);
        for b in 0..model.fock.n_blocks() {
            let sector = model.sector_of_block[b];
            let d = model.fock.blocks[b].len();
            let k = d * d;
            let mut vals = vec![Complex::ZERO; (self.ntau + 1) * k];
            for m in 0..=self.ntau {
                vals[m * k..(m + 1) * k].copy_from_slice(&self.pp_g[sector].mat.block(m)[..k]);
            }
            let coefs = itops.fit_coefs_columns(&taus, &vals, k).map_err(|e| {
                format!("the DLR fit of the pseudo-particle propagator of sector {sector}: {e}")
            })?;
            for (t, &tau) in itops.tau.iter().enumerate() {
                itops.coefs2eval_columns_into(
                    &coefs,
                    k,
                    tau,
                    &mut ppgf.blocks[b][t * k..(t + 1) * k],
                );
            }
        }
        let sc = crate::xca::solver::SelfConsistent {
            ppgf,
            sigma: crate::xca::sectors::Ppgf::zeros(&model.fock, itops.r),
            eta: 0.0,
            z: 1.0,
            diff: 0.0,
            iterations: 0,
            history: Vec::new(),
        };
        let ops_tau: Vec<_> = ops_tau.iter().map(|o| o.block_op(&model)).collect();
        let ops_0: Vec<_> = ops_0.iter().map(|o| o.block_op(&model)).collect();
        let refs_tau: Vec<_> = ops_tau.iter().collect();
        let refs_0: Vec<_> = ops_0.iter().collect();
        let raw = ev.one_time_correlator(&sc, &refs_tau, &refs_0)?;
        let k = ops_tau.len() * ops_0.len();
        let mut coefs = vec![Complex::ZERO; itops.r * k];
        itops.vals2coefs_columns_into(&raw, k, &mut coefs);
        let mut out = Vec::with_capacity(self.ntau + 1);
        for m in 0..=self.ntau {
            let tau = self.beta * m as f64 / self.ntau as f64;
            let mut row = vec![Complex::ZERO; k];
            itops.coefs2eval_columns_into(&coefs, k, tau, &mut row);
            for z in row.iter_mut() {
                *z = -*z;
            }
            out.push(row);
        }
        Ok(out)
    }

    /// The default set of one-time correlators of the model
    /// ([`crate::xca::bridge::default_correlators`]): `(name, one row per
    /// tau_m)` of `<T A(tau_m) B(0)>`.
    pub fn get_default_correlators(&self) -> Result<Vec<(String, Vec<Complex>)>, String> {
        let set = crate::xca::bridge::default_correlators(&self.hs)?;
        use crate::xca::bridge::Operator;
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
    /// (`Solver::Xca`, `Solver::Ppsc`, `Solver::Tci`): one step per pair,
    /// the loops of the orders 1 to `order` through the chain evaluator of
    /// `xca::chain` on the propagators and the bath of the last step, like
    /// the crossing orders of [`Self::get_spgf`]. The operators of a pair
    /// must share one fermion parity. The components are those of a Green's
    /// function with `A` and `B` in the roles of the annihilation and the
    /// creation operator (`s = -1` for a fermionic pair, `+1` for a bosonic
    /// one), stored the way the steps of [`Self::get_spgf`] are:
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
        ops_tau: &[&crate::xca::bridge::Operator],
        ops_0: &[&crate::xca::bridge::Operator],
        tstp: i64,
        pp_ints: &[Hybridization],
    ) -> Result<Vec<GreenTimeStep>, String> {
        if matches!(self.solver, Solver::Ipt) {
            return Err(
                "two-time correlators in real time are not available for Solver::Ipt".to_string(),
            );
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
        if let Some(error) = self.real_time_grid_error() {
            return Err(error);
        }
        self.get_correlator_xca(&contour, ops_tau, ops_0, tstp, pp_ints)
    }

    /// The default set of two-time correlators of the model
    /// ([`crate::xca::bridge::default_correlators`]) at the real-time
    /// step `tstp` ([`Self::get_correlator_tstp`]): `(name, step)` per
    /// pair.
    pub fn get_default_correlators_tstp(
        &self,
        tstp: i64,
        pp_ints: &[Hybridization],
    ) -> Result<Vec<(String, GreenTimeStep)>, String> {
        use crate::xca::bridge::Operator;
        let set = crate::xca::bridge::default_correlators(&self.hs)?;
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

    /// Real-time single-particle Green's functions per GF vertex of
    /// `Solver::Xca` at `tstp >= 0`: the bare chains and the vertex
    /// corrections of `crate::skeleton::green2`, each read through a
    /// two-time separable line of its bath component on `0..=max(tstp, kt)`
    /// (fermion and boson lines alike), the lines kept across the
    /// steps ([`LineCache`]), shared with the self-energy of the step;
    /// for `order >= 3` the loops of the crossing orders through the
    /// chain evaluator of `xca::chain` on the same propagators
    /// (blocks on the states of the sectors), fermion and boson lines
    /// alike.
    pub(crate) fn get_spgf_xca(
        &self,
        contour: &Contour,
        verts: &[GfVertex],
        tstp: i64,
        pp_ints: &[Hybridization],
    ) -> Result<Vec<GreenTimeStep>, String> {
        let sk = crate::skeleton::lines(pp_ints, self.boson.as_ref());
        let n = tstp.max(self.kt as i64) as usize;
        let lines = self.rt_two_time_lines(&sk, n);
        let integ = Integrator::new(self.kt as i64);
        let mut out = xca::green::green_tstp(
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
            let mut cache = xca::arc::WeightCache::new(self.h, self.beta / self.ntau as f64);
            let mut loops = Vec::new();
            for k in 3..=self.order {
                let skeletons = crate::skeleton::green_k(&self.hs, verts, &sk, k)
                    .map_err(|e| format!("Solver::Xca: {e}"))?;
                for g in &skeletons {
                    loops.push(xca::chain::GreenLoop::from_green_k(g, &self.pp_g));
                }
            }
            // the grid of the solver must resolve the Matsubara components
            // the loops read: said before anything is fitted
            let functions = self.chain_functions(pp_ints, loops.iter().map(|l| &l.chain));
            if let Some(report) = self.chain_grid_report(pp_ints, &functions) {
                return Err(report);
            }
            xca::chain::add_green_tstp_chain(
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
        Ok(out)
    }

    /// The correlator loops of the orders 1 to `order` through the chain
    /// evaluator ([`Self::get_correlator_tstp`]): the skeletons of
    /// `xca::skeleton::correlator_k` of the pairs on the lines of the
    /// step, wrapped as the loops of the Green's functions are in
    /// [`Self::get_spgf_xca`], one step per pair.
    pub(crate) fn get_correlator_xca(
        &self,
        contour: &Contour,
        ops_tau: &[&crate::xca::bridge::Operator],
        ops_0: &[&crate::xca::bridge::Operator],
        tstp: i64,
        pp_ints: &[Hybridization],
    ) -> Result<Vec<GreenTimeStep>, String> {
        let verts: Vec<xca::skeleton::CorrelatorVertex> = ops_tau
            .iter()
            .zip(ops_0)
            .map(|(op_tau, op_0)| xca::skeleton::correlator_vertex(&self.hs, op_0, op_tau))
            .collect::<Result<_, String>>()?;
        let sk = crate::skeleton::lines(pp_ints, self.boson.as_ref());
        let mut out: Vec<GreenTimeStep> = (0..verts.len())
            .map(|_| GreenTimeStep::new(contour, tstp, Sign::Fermi, Complex::ZERO))
            .collect();
        let mut cache = xca::arc::WeightCache::new(self.h, self.beta / self.ntau as f64);
        let mut loops = Vec::new();
        for k in 1..=self.order {
            loops.extend(
                xca::skeleton::correlator_k(&self.hs, &verts, &sk, k)
                    .iter()
                    .map(|g| xca::chain::GreenLoop::from_green_k(g, &self.pp_g)),
            );
        }
        // the grid of the solver must resolve the Matsubara components
        // the loops read: said before anything is fitted
        let functions = self.chain_functions(pp_ints, loops.iter().map(|l| &l.chain));
        if let Some(report) = self.chain_grid_report(pp_ints, &functions) {
            return Err(report);
        }
        let integ = Integrator::new(self.kt as i64);
        xca::chain::add_green_tstp_chain(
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

    /// The Matsubara frequencies `nu_n = (2 n + 1) pi / beta` of the
    /// fermions, `n = 0..count` (ascending).
    pub fn matsubara_frequencies(beta: f64, count: usize) -> Vec<f64> {
        (0..count)
            .map(|n| (2 * n + 1) as f64 * std::f64::consts::PI / beta)
            .collect()
    }

    /// The single-particle Green's function of the last Matsubara
    /// solution in pole form: for `Solver::Xca`
    /// ([`crate::xca::bridge::Engine::green_poles`]); for `Solver::Ppsc`
    /// and `Solver::Tci` the `n x n` Matsubara Green's function of the
    /// last Matsubara step on the imaginary-time grid fitted to the DLR
    /// basis (`xca_w_max`, `xca_eps`). `G(i nu) = sum_k c_k / (i nu - om_k)`
    /// with one `n x n` residue matrix per pole (rows annihilated,
    /// columns created flavours, the mode `spin * norb + orb`).
    ///
    /// The poles are DLR frequencies, not physical poles: the form serves
    /// on the Matsubara axis ([`Self::get_gf_iw`]), not as a spectral
    /// function near the real axis (see
    /// [`crate::xca::bridge::Engine::green_poles`]).
    pub fn get_gf_poles(&self) -> Result<xca::compress::SumOfPoles, String> {
        match self.solver {
            Solver::Xca => self
                .xca
                .as_ref()
                .ok_or_else(|| {
                    "the pole form of the Green's function needs Solver::Xca".to_string()
                })?
                .green_poles(),
            Solver::Ppsc | Solver::Tci => self.assembled_gf_poles(),
            Solver::Ipt => Err(
                "the pole form of the Green's function is not available for Solver::Ipt"
                    .to_string(),
            ),
        }
    }

    /// The Green's function `G^M(tau_m)` of `Solver::Ppsc` and
    /// `Solver::Tci` on the whole imaginary-time grid, fitted to the DLR
    /// basis as a sum of poles, from the Matsubara hybridization of the
    /// last Matsubara step.
    fn assembled_gf_poles(&self) -> Result<xca::compress::SumOfPoles, String> {
        let channels = self.last_matsubara.as_ref().ok_or_else(|| {
            "the frequency-axis entries of Solver::Ppsc and Solver::Tci need a Matsubara step"
                .to_string()
        })?;
        let n = 2 * self.hs.norb;
        let mut verts = Vec::with_capacity(n * n);
        for a in 0..n {
            for b in 0..n {
                verts.push(GfVertex {
                    op_ann_fl: a,
                    op_cre_fl: n + b,
                });
            }
        }
        let deltas: Vec<ContourGreen> = channels.iter().map(|c| c.contour(self.beta)).collect();
        let pp_ints: Vec<Hybridization> = channels
            .iter()
            .zip(&deltas)
            .map(|(c, d)| Hybridization {
                delta: d,
                op_cre_fl: c.op_cre_fl,
                op_ann_fl: c.op_ann_fl,
                fermion: c.fermion,
                backward: c.backward,
            })
            .collect();
        let samples = self.get_spgf_mat(&verts, &pp_ints);
        let itops =
            crate::xca::imtime::ImTimeOps::new(self.beta, self.beta * self.xca_w_max, self.xca_eps);
        let taus: Vec<f64> = (0..=self.ntau)
            .map(|m| self.beta * m as f64 / self.ntau as f64)
            .collect();
        let mut residues = vec![vec![Complex::ZERO; n * n]; itops.r];
        for a in 0..n {
            for b in 0..n {
                let vals = &samples[a * n + b];
                if vals.iter().all(|z| *z == Complex::ZERO) {
                    continue;
                }
                let coefs = itops
                    .fit_coefs(&taus, vals)
                    .map_err(|e| format!("the DLR fit of G(tau) ({a}, {b}): {e}"))?;
                for (l, &c) in coefs.iter().enumerate() {
                    residues[l][a * n + b] = c;
                }
            }
        }
        let poles = itops.rf.iter().map(|&w| w / self.beta).collect();
        Ok(xca::compress::SumOfPoles::new(poles, residues, n))
    }

    /// The hybridization poles of `Solver::Ppsc` and `Solver::Tci` for the
    /// Dyson equation of [`Self::get_sigma_iw`], from the Matsubara
    /// hybridization channels of the last Matsubara step.
    fn assembled_hybridization_poles(&self) -> Result<xca::compress::SumOfPoles, String> {
        let channels = self.last_matsubara.as_ref().ok_or_else(|| {
            "the frequency-axis entries of Solver::Ppsc and Solver::Tci need a Matsubara step"
                .to_string()
        })?;
        let n = 2 * self.hs.norb;
        let deltas: Vec<ContourGreen> = channels.iter().map(|c| c.contour(self.beta)).collect();
        let pp_ints: Vec<Hybridization> = channels
            .iter()
            .zip(&deltas)
            .map(|(c, d)| Hybridization {
                delta: d,
                op_cre_fl: c.op_cre_fl,
                op_ann_fl: c.op_ann_fl,
                fermion: c.fermion,
                backward: c.backward,
            })
            .collect();
        let delta_grid = crate::xca::bridge::hybridization_on_grid(&pp_ints, n, self.ntau)?;
        let itops =
            crate::xca::imtime::ImTimeOps::new(self.beta, self.beta * self.xca_w_max, self.xca_eps);
        let (poles, residues) = crate::xca::bridge::hybridization_on_basis(&itops, &delta_grid)?;
        Ok(xca::compress::SumOfPoles::new(poles, residues, n))
    }

    /// The one-particle block of the local Hamiltonian for the Dyson
    /// equation of [`Self::get_sigma_iw`], in the flavour order of
    /// [`crate::xca::bridge::Engine::one_body_levels`].
    fn physical_one_body_levels(&self) -> Vec<Complex> {
        let n = 2 * self.hs.norb;
        let dim = self.hs.nh();
        let h = crate::ed::hamiltonian_at(&self.ham, &self.hs, &[], &[], MATSUBARA)
            .raw()
            .to_vec();
        let mut out = vec![Complex::ZERO; n * n];
        for a in 0..n {
            for b in 0..n {
                out[a * n + b] = h[(1usize << a) * dim + (1usize << b)];
            }
        }
        out
    }

    /// `G(i nu)` on the Matsubara frequencies `nu` (the real parts; the
    /// points are `i nu`), one `n x n` matrix (row-major) per frequency
    /// in the layout of [`Self::get_gf_poles`]: the Lehmann form of the
    /// solution (for Ppsc and TCI the DLR fit of the Matsubara Green's
    /// function of the last Matsubara step), exact to the accuracy of its
    /// DLR representation.
    pub fn get_gf_iw(&self, nu: &[f64]) -> Result<Vec<Vec<Complex>>, String> {
        let g = self.get_gf_poles()?;
        Ok(nu.iter().map(|&x| g.value(Complex::new(0.0, x))).collect())
    }

    /// The self-energy on the Matsubara frequencies `nu` (the layout of
    /// [`Self::get_gf_iw`]), by the Dyson equation of the solution,
    /// `Sigma(i nu) = i nu - h - Delta(i nu) - G(i nu)^{-1}`: `h` is the
    /// one-particle block of the local Hamiltonian
    /// ([`crate::xca::bridge::Engine::one_body_levels`]; the Hartree
    /// shifts of the nQIST models are part of it), `Delta` the
    /// hybridization of the solution
    /// ([`crate::xca::bridge::Engine::hybridization_poles`]; for Ppsc and
    /// TCI the DLR fit of the Matsubara hybridization of the last step).
    /// So `i nu - h - Delta - Sigma` inverts to `G`; in the atomic limit
    /// `Sigma` tends to `U <n_{-sigma}>` at high frequency for the
    /// single band.
    pub fn get_sigma_iw(&self, nu: &[f64]) -> Result<Vec<Vec<Complex>>, String> {
        let (g, delta, h) = match self.solver {
            Solver::Xca => {
                let engine = self.xca.as_ref().ok_or_else(|| {
                    "the self-energy on the frequency axis needs Solver::Xca".to_string()
                })?;
                (
                    engine.green_poles()?,
                    engine.hybridization_poles(),
                    engine.one_body_levels(),
                )
            }
            Solver::Ppsc | Solver::Tci => (
                self.get_gf_poles()?,
                self.assembled_hybridization_poles()?,
                self.physical_one_body_levels(),
            ),
            Solver::Ipt => {
                return Err(
                    "the self-energy on the frequency axis is not available for Solver::Ipt"
                        .to_string(),
                );
            }
        };
        let n = g.n;
        let mut out = Vec::with_capacity(nu.len());
        for &x in nu {
            let z = Complex::new(0.0, x);
            let g_inv = crate::linalg::invert(&g.value(z), n)?;
            let d = delta.value(z);
            let mut s = vec![Complex::ZERO; n * n];
            for a in 0..n {
                for b in 0..n {
                    let i = a * n + b;
                    s[i] = (if a == b { z } else { Complex::ZERO }) - h[i] - d[i] - g_inv[i];
                }
            }
            out.push(s);
        }
        Ok(out)
    }
}

#[cfg(test)]
#[path = "../../tests/units/xca/impurity_tests.rs"]
mod tests;
