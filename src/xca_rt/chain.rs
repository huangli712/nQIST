// Project : nQIST (real-time XCA)
// File    : src/xca_rt/chain.rs
// Purpose : the chain evaluator of the general-order real-time XCA
//           (blocks): the production counterpart of the reference
//           recursion (`recursion.rs`, tests, scalar blocks).
//
//           Every kernel between two vertices of a skeleton - a
//           propagator between consecutive ones, a bath line between
//           the ends of a chord - is expanded in separable factors on
//           every ordered pair of blocks of the arc,
//             X(x, y) = sum_q a[q][x] b[q][y],
//           by the truncated singular value decomposition of `twotime`
//           (`fit_kernel`, reached at the optimal rank): a kernel of
//           `p` exact exponentials is recovered at rank `p`. The
//           integrand of a cut is then a product of single-vertex
//           factors and its ordered integral a chain of
//           one-dimensional integrals from the base outward: the
//           partial integrals over `v_1..=v_k` are a function of the
//           position of `v_k`, of the index of the propagator toward
//           `v_{k+1}` (its two factors pair up, the index is summed at
//           the next step) and of the indices of the bath lines open
//           across `v_k` (open from their start to their end: the cost
//           grows with the rank of the lines to the nesting depth of
//           the chords, not with the rank of the propagators).
//
//           Quadrature. Every step integrates by
//           `quad::poly_integral_scalar` from the start of the block
//           of the vertex being integrated: up to the next vertex when
//           it shares the block, over the whole block otherwise. On
//           the real axis this is the rule the reference nests; its
//           first rows read the `k` nodes past the interval, so the
//           partial integrals of a level are complete over the block
//           before the next level starts. On the Matsubara axis the
//           same rows are used: they read the kernel at the negative
//           distances of the pairs that violate the order of the
//           chain, where the pole form of the Matsubara component is
//           continued analytically (the reference reads the function
//           itself and must stay inside the triangle there). That
//           continuation is sound only when the grid resolves the
//           component ([`imaginary`]): an ill-conditioned fit puts
//           spurious large poles into it and the start-up rows turn
//           into garbage, so [`add_sigma_tstp_chain`] refuses such a
//           grid. The start-ups of the two evaluators differ in the
//           Matsubara rows below `k` only.
//
//           On the Matsubara axis a block reads no point outside its
//           interval: one shorter than `k` is integrated on the fine
//           sub-grid of the reference recursion, the kernel factor and
//           the level interpolated from `k + 1` coarse nodes inside the
//           axis (the start-up rows would read the kernel at negative
//           distances, where an ill-conditioned fit puts spurious large
//           poles: the grid must resolve the components,
//           [`imaginary`], their pole forms being interpolated factor
//           by factor).
//
//           Blocks. Every sector of the model may hold several states: a
//           propagator is then a matrix on them, fitted as one kernel
//           over the pairs (point, state), and the operator of a vertex
//           is the block that joins the states in front of the vertex
//           to those behind it. The chain value is the ordered product
//           of the operators and the propagators: a self-energy is the
//           block of the output sector (its row the state at the top,
//           its column the state at the base), a loop the trace over
//           the sector it closes in. With one state per sector (a
//           single-band model) the products run in the order of the
//           scalar evaluator.
//
//           The cut values are assembled into the component exactly
//           as those of the reference (`arc::assemble`).

use kadanoffbaym::complex::Complex;
use kadanoffbaym::types::{ContourGreen, GreenTimeStep, PseudoGreen};
use kadanoffbaym::weights::Integrator;
use std::cell::RefCell;
use std::collections::HashMap;
use std::rc::Rc;
use std::sync::Arc as Shared;
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};

use super::super::xca_dlr::compress::{self, SumOfPoles};
use super::super::xca_dlr::grid;
use super::super::xca_dlr::imtime::ImTimeOps;
#[cfg(test)]
use super::arc::CutValue;
use super::arc::{
    Arc, Chain, Pt, Seg, WeightCache, Weights, arc_of, assignments, cut_factor, cut_of, cut_phase,
    green_full, read_loop_pt_el, read_pt_el, same_stretch,
};
use super::twotime::{LowRank, fit_kernel, fit_kernel_strided};
use super::{gtr_c_el, gtr_el, les_c_el, les_el, tv_c_el, tv_el, vt_c_el, vt_el};

/// Bracket steps adapol may try when the pole form of a Matsubara
/// component is compressed.
const UPWIND_STEPS: usize = 4;

/// The separable forms of one two-point function on every ordered
/// pair of the blocks of the fitted arc.
type Table = Vec<Vec<Option<LowRank>>>;

/// What the fit of a block pair depends on ([`table`]): the two-point
/// function (the address of its storage, and how it is read: `kind` 0
/// a propagator, 1 a bath line along the chain, 2 one running back
/// across the cut of a loop), whether the loops or the self-energy read
/// it (`loops`), the two blocks by segment and by their first and last
/// point, the region of the pair that is fitted, and -- the one thing
/// beyond the points that the read of two real blocks takes from the
/// indices of the blocks -- whether the blocks from the first to the
/// second all lie on the real axis ([`same_stretch`]). Two pairs with
/// one key are one fit.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
struct PairKey {
    f: usize,
    kind: u8,
    loops: bool,
    seg: (Seg, Seg),
    ext: ((i64, i64), (i64, i64)),
    same_stretch: bool,
    lower: bool,
    upper: bool,
    square: bool,
    /// an imaginary pair read at the distance complement to `beta`
    reflect: bool,
}

/// The block pairs fitted in one step, by [`PairKey`]: the separable
/// form and whether the grid resolves it (see [`imaginary`]). The
/// tables fitted in one step share one, so that the pairs of two arcs
/// that are the same pair of blocks -- those the three components of
/// the loops share, the windows of the entries of one step -- are
/// fitted once. A clone is the same map. The map is behind a mutex:
/// the kernels are handed to the worker threads by reference (see
/// [`add_skeletons`]).
#[derive(Clone)]
pub(crate) struct Fits(Shared<Mutex<HashMap<PairKey, (Shared<LowRank>, bool)>>>);

impl Fits {
    fn new() -> Fits {
        Fits(Shared::new(Mutex::new(HashMap::new())))
    }

    /// The fitted pairs, exclusively. The lock of a thread that panicked
    /// while it held it is taken over: every entry in the map is complete.
    fn lock(&self) -> std::sync::MutexGuard<'_, HashMap<PairKey, (Shared<LowRank>, bool)>> {
        self.0.lock().unwrap_or_else(|e| e.into_inner())
    }
}

/// The separable forms of the two-point functions of one step on the
/// full blocks of a fitted arc: one table per propagator and per bath
/// line, fitted once (to the relative tolerance `tol_rel` of the
/// largest magnitude on each block pair, at most `max_rank` terms) and
/// shared by the skeletons that read it. The kernels of an entry whose
/// blocks are shorter are the restrictions of these. The self-energy
/// arcs are restrictions of `L: nt..=0`, `I: 0..=ntau`, `R: 0..=nt`
/// and are read by [`read_pt`]; the arcs of the loops of one component
/// (`loops`) are restrictions of [`green_full`], whose real or
/// imaginary branch appears twice, and are read by [`read_loop_pt`].
pub(crate) struct Tables {
    /// The blocks the kernels are fitted on.
    pub(crate) arc: Arc,
    /// Whether the fitted arc is that of the loops of a component.
    loops: bool,
    /// The block the first stretch of a loop ends in, on the fitted arc
    /// of the loops (`None` for the self-energy arcs): the pair of two
    /// real blocks across the cut of a loop takes the region it is
    /// fitted on from it (see [`table`]).
    pin: Option<usize>,
    beta: f64,
    tol_rel: f64,
    max_rank: usize,
    props: HashMap<usize, Shared<Table>>,
    lines: HashMap<usize, Shared<Table>>,
    /// The kernels of the bath lines that run back across the cut of a
    /// loop (`start > end`), by function.
    backs: HashMap<usize, Shared<Table>>,
    /// The block pairs fitted so far, shared with the tables fitted in
    /// the same step (see [`Fits`]).
    fits: Fits,
    /// The Matsubara kernels fitted so far that the grid does not
    /// resolve (see [`imaginary`]): their continuation to the negative
    /// distances of the start-up rows is unreliable.
    pub(crate) coarse: usize,
}

impl Tables {
    /// The tables of the real-time step `nt` on the Matsubara grid
    /// `ntau` of the inverse temperature `beta`, for the self-energy
    /// arcs.
    pub(crate) fn new(nt: i64, ntau: i64, beta: f64, tol_rel: f64, max_rank: usize) -> Tables {
        Tables::on(Arc::les(nt, nt, ntau), false, None, beta, tol_rel, max_rank)
    }

    /// [`Tables::new`] for the loops of the component `which` (`"gtr"`,
    /// `"les"` or `"lmix"`), fitted on [`green_full`]. For the tests:
    /// the loops through the production entry share the fitted block
    /// pairs ([`Tables::new_loops_in`]).
    #[cfg(test)]
    pub(crate) fn new_loops(
        which: &str,
        nt: i64,
        ntau: i64,
        beta: f64,
        tol_rel: f64,
        max_rank: usize,
    ) -> Tables {
        let (arc, pb) = green_full(which, nt, ntau);
        Tables::on(arc, true, Some(pb), beta, tol_rel, max_rank)
    }

    /// [`Tables::new_loops`] on the fitted block pairs `fits`, shared
    /// with the tables of the other components of the loops (see
    /// [`Fits`]).
    pub(crate) fn new_loops_in(
        which: &str,
        nt: i64,
        ntau: i64,
        beta: f64,
        tol_rel: f64,
        max_rank: usize,
        fits: &Fits,
    ) -> Tables {
        let (arc, pb) = green_full(which, nt, ntau);
        let mut tables = Tables::on(arc, true, Some(pb), beta, tol_rel, max_rank);
        tables.fits = fits.clone();
        tables
    }

    /// The tables fitted on the arc `arc`.
    fn on(
        arc: Arc,
        loops: bool,
        pin: Option<usize>,
        beta: f64,
        tol_rel: f64,
        max_rank: usize,
    ) -> Tables {
        Tables {
            arc,
            loops,
            pin,
            beta,
            tol_rel,
            max_rank,
            props: HashMap::new(),
            lines: HashMap::new(),
            backs: HashMap::new(),
            fits: Fits::new(),
            coarse: 0,
        }
    }

    /// The kernels of the skeleton: a table is fitted on the call
    /// when it is missing.
    pub(crate) fn kernels(&mut self, sk: &Chain) -> Kernels {
        let Self {
            arc,
            loops,
            pin,
            beta,
            tol_rel,
            max_rank,
            props,
            lines,
            backs,
            fits,
            coarse,
        } = self;
        let props = sk
            .gs
            .iter()
            .map(|g| {
                props
                    .entry(*g as *const PseudoGreen as usize)
                    .or_insert_with(|| {
                        let read = prop_read(g, *loops, arc);
                        Shared::new(table(
                            arc,
                            false,
                            *pin,
                            false,
                            0.0,
                            &read,
                            g.mat.raw(),
                            g.size1,
                            *beta,
                            *tol_rel,
                            *max_rank,
                            coarse,
                            None,
                            &mut fits.lock(),
                            *g as *const PseudoGreen as usize,
                            0,
                            *loops,
                        ))
                    })
                    .clone()
            })
            .collect();
        let lines = sk
            .lines
            .iter()
            .map(|(_, _, d)| {
                lines
                    .entry(*d as *const ContourGreen as usize)
                    .or_insert_with(|| {
                        let read = line_read(d, *loops, arc);
                        Shared::new(table(
                            arc,
                            false,
                            *pin,
                            false,
                            0.0,
                            &read,
                            d.mat.raw(),
                            1,
                            *beta,
                            *tol_rel,
                            *max_rank,
                            coarse,
                            None,
                            &mut fits.lock(),
                            *d as *const ContourGreen as usize,
                            1,
                            *loops,
                        ))
                    })
                    .clone()
            })
            .collect();
        let backs = sk
            .lines
            .iter()
            .map(|&(s, e, d)| {
                // a line running back across the cut of a loop: its
                // creation end is the chain-earlier vertex, the
                // reference reads the pair with its start first
                (s > e).then(|| {
                    backs
                        .entry(d as *const ContourGreen as usize)
                        .or_insert_with(|| {
                            let read = back_read(d, arc);
                            Shared::new(table(
                                arc,
                                true,
                                *pin,
                                false,
                                d.sign.as_i64() as f64,
                                &read,
                                d.mat.raw(),
                                1,
                                *beta,
                                *tol_rel,
                                *max_rank,
                                coarse,
                                None,
                                &mut fits.lock(),
                                d as *const ContourGreen as usize,
                                2,
                                *loops,
                            ))
                        })
                        .clone()
                })
            })
            .collect();
        Kernels {
            arc: arc.clone(),
            props,
            lines,
            backs,
            fits: fits.clone(),
            beta: *beta,
            tol_rel: *tol_rel,
            max_rank: *max_rank,
            #[cfg(test)]
            coarse: *coarse,
        }
    }
}

/// The propagators and the bath lines of a skeleton as separable
/// kernels on every ordered pair of the blocks of the arc they were
/// fitted on: `props[k][a][b]` is propagator `k` between a point of
/// block `a` (chain-earlier) and one of block `b` (chain-later),
/// `lines[l][a][b]` bath line `l` running along the chain and
/// `backs[l][a][b]` one running back across the cut of a loop (its
/// creation end is the chain-earlier vertex then); `None` for a pair
/// the chain does not order (`a > b`).
#[derive(Clone)]
pub(crate) struct Kernels {
    arc: Arc,
    props: Vec<Shared<Table>>,
    lines: Vec<Shared<Table>>,
    /// The kernels of the bath lines that run back, `None` for a line
    /// running along the chain.
    backs: Vec<Option<Shared<Table>>>,
    /// The block pairs fitted in the step, for the tables of the
    /// windows (see [`with_square`] and [`Fits`]).
    fits: Fits,
    /// The fitting settings of the tables (see [`Tables`]), for the
    /// tables of a window fitted on an entry (see [`cuts`]).
    beta: f64,
    tol_rel: f64,
    max_rank: usize,
    /// The Matsubara kernels the grid does not resolve, counted while
    /// they were fitted (see [`Tables::coarse`]): the tests assert on
    /// it, the production entry checks [`Tables::coarse`] instead.
    #[cfg(test)]
    pub(crate) coarse: usize,
}

impl Kernels {
    /// The kernels of the skeleton on the blocks of `arc` (the
    /// Matsubara block `0..=ntau` of the inverse temperature `beta`):
    /// the self-energy arcs.
    #[cfg(test)]
    pub(crate) fn fit(sk: &Chain, arc: &Arc, beta: f64, tol_rel: f64, max_rank: usize) -> Kernels {
        Tables::on(arc.clone(), false, None, beta, tol_rel, max_rank).kernels(sk)
    }

    /// The separable form of propagator `k` between a chain-earlier
    /// point of block `a` and a chain-later point of block `b`.
    pub(crate) fn prop(&self, k: usize, a: usize, b: usize) -> &LowRank {
        self.props[k][a][b].as_ref().unwrap()
    }

    /// The separable form of bath line `l` running along the chain,
    /// between a chain-earlier point of block `a` and a chain-later
    /// one of block `b`.
    pub(crate) fn line(&self, l: usize, a: usize, b: usize) -> &LowRank {
        self.lines[l][a][b].as_ref().unwrap()
    }

    /// [`Kernels::line`] for a bath line running back across the cut
    /// of a loop.
    pub(crate) fn back(&self, l: usize, a: usize, b: usize) -> &LowRank {
        self.backs[l].as_ref().unwrap()[a][b].as_ref().unwrap()
    }

    /// `self` with the pair of the block `kb` of its own arc with
    /// itself refitted on the whole square of the block `b` of `arc` (a
    /// restriction of it): the window of a short block, whose origin
    /// the chain reads from both sides (see [`entry_cuts`] and
    /// [`green_entry_cuts`]). The factors of the refitted kernels sit
    /// at the offsets of the points of the window inside the block
    /// `kb`, so the entry arc indexes them like any restriction; every
    /// other pair stays that of `self`. `loops` selects the reader of
    /// the loops as in [`Tables::kernels`]. A window on the imaginary
    /// axis takes no refit: the regular pair of an imaginary block with
    /// itself is the difference kernel, defined for every pair of its
    /// points.
    fn with_square(&self, sk: &Chain, arc: &Arc, b: usize, kb: usize, loops: bool) -> Kernels {
        let mut out = self.clone();
        if arc.pts[arc.seg_start[b]].seg == Seg::I {
            return out;
        }
        // the window on its points, moved to its place in the block `kb`
        let shift = (arc.pts[arc.seg_start[b]].x - self.arc.pts[self.arc.seg_start[kb]].x)
            .unsigned_abs() as usize;
        let len = self.arc.n_points(kb);
        let place = |d: usize, fitted: &LowRank| -> LowRank {
            let moved = |v: &[Complex]| -> Vec<Complex> {
                let mut padded = vec![Complex::ZERO; len * d];
                padded[shift * d..(shift + v.len() / d) * d].copy_from_slice(v);
                padded
            };
            LowRank {
                a: fitted.a.iter().map(|v| moved(v)).collect(),
                b: fitted.b.iter().map(|v| moved(v)).collect(),
                max_abs: fitted.max_abs,
            }
        };
        // one kernel on the single pair `(b, b)`, fitted on its whole
        // square (`d` the states of a point of the function)
        let one = |d: usize,
                   f: usize,
                   kind: u8,
                   read: &dyn Fn(usize, Pt, usize, Pt, usize, usize) -> Complex,
                   mat: &[Complex],
                   sign: f64,
                   back: bool|
         -> LowRank {
            let table = table(
                arc,
                back,
                None,
                true,
                sign,
                read,
                mat,
                d,
                self.beta,
                self.tol_rel,
                self.max_rank,
                &mut 0,
                Some((b, b)),
                &mut self.fits.lock(),
                f,
                kind,
                loops,
            );
            place(d, table[b][b].as_ref().expect("the fitted pair"))
        };
        for (g, t) in sk.gs.iter().zip(&mut out.props) {
            let read = prop_read(g, loops, arc);
            *t = retable(
                t,
                kb,
                one(
                    g.size1,
                    *g as *const PseudoGreen as usize,
                    0,
                    &read,
                    g.mat.raw(),
                    0.0,
                    false,
                ),
            );
        }
        for ((_, _, d), t) in sk.lines.iter().zip(&mut out.lines) {
            let read = line_read(d, loops, arc);
            *t = retable(
                t,
                kb,
                one(
                    1,
                    *d as *const ContourGreen as usize,
                    1,
                    &read,
                    d.mat.raw(),
                    0.0,
                    false,
                ),
            );
        }
        for ((s, e, d), t) in sk.lines.iter().zip(&mut out.backs) {
            if s > e {
                let read = back_read(d, arc);
                let fitted = one(
                    1,
                    *d as *const ContourGreen as usize,
                    2,
                    &read,
                    d.mat.raw(),
                    d.sign.as_i64() as f64,
                    true,
                );
                let t = t.as_mut().expect("the tables of a line running back");
                *t = retable(t, kb, fitted);
            }
        }
        out
    }
}

/// The table with the pair of the block `b` with itself replaced by
/// `fitted`.
fn retable(t: &Shared<Table>, b: usize, fitted: LowRank) -> Shared<Table> {
    let mut out = (**t).clone();
    out[b][b] = Some(fitted);
    Shared::new(out)
}

/// The contour-ordered read of the propagator `g` between a point of
/// the block `ba` and one of the block `bb` of the fitted arc `arc`:
/// the element `(mu, nu)` of its block, through [`read_loop_pt_el`]
/// for the arcs of the loops, [`read_pt_el`] for the self-energy arcs.
fn prop_read<'a>(
    g: &'a PseudoGreen,
    loops: bool,
    arc: &'a Arc,
) -> impl Fn(usize, Pt, usize, Pt, usize, usize) -> Complex + 'a {
    move |ba, a, bb, b, mu, nu| {
        if loops {
            read_loop_pt_el(
                g,
                g.mat.raw(),
                g.size1,
                g.ntau as i64,
                g.sign.as_i64() as f64,
                arc,
                ba,
                a,
                bb,
                b,
                gtr_el,
                vt_el,
                les_el,
                tv_el,
                mu,
                nu,
            )
        } else {
            read_pt_el(
                g,
                g.mat.raw(),
                g.size1,
                a,
                b,
                gtr_el,
                vt_el,
                les_el,
                tv_el,
                mu,
                nu,
            )
        }
    }
}

/// [`prop_read`] for the bath line `d` (a number: the element `(0, 0)`).
fn line_read<'a>(
    d: &'a ContourGreen,
    loops: bool,
    arc: &'a Arc,
) -> impl Fn(usize, Pt, usize, Pt, usize, usize) -> Complex + 'a {
    move |ba, a, bb, b, mu, nu| {
        if loops {
            read_loop_pt_el(
                d,
                d.mat.raw(),
                1,
                d.ntau as i64,
                d.sign.as_i64() as f64,
                arc,
                ba,
                a,
                bb,
                b,
                gtr_c_el,
                vt_c_el,
                les_c_el,
                tv_c_el,
                mu,
                nu,
            )
        } else {
            read_pt_el(
                d,
                d.mat.raw(),
                1,
                a,
                b,
                gtr_c_el,
                vt_c_el,
                les_c_el,
                tv_c_el,
                mu,
                nu,
            )
        }
    }
}

/// [`line_read`] for a bath line running back across the cut of a
/// loop: its creation end is the chain-earlier vertex, the pair is
/// read with its start first.
fn back_read<'a>(
    d: &'a ContourGreen,
    arc: &'a Arc,
) -> impl Fn(usize, Pt, usize, Pt, usize, usize) -> Complex + 'a {
    move |ba, a, bb, b, mu, nu| {
        read_loop_pt_el(
            d,
            d.mat.raw(),
            1,
            d.ntau as i64,
            d.sign.as_i64() as f64,
            arc,
            bb,
            b,
            ba,
            a,
            gtr_c_el,
            vt_c_el,
            les_c_el,
            tv_c_el,
            mu,
            nu,
        )
    }
}

thread_local! {
    /// The DLR grids of the Matsubara kernels by `(beta, lambda, eps)`.
    static GRIDS: RefCell<HashMap<(u64, u64, u64), Rc<ImTimeOps>>> =
        RefCell::new(HashMap::new());
}

/// The DLR grid of the cutoff `lambda` at `beta` and `eps`
/// ([`ImTimeOps::new`]), kept per thread: the selection of the
/// frequencies is the expensive step of the fit of a Matsubara kernel
/// ([`imaginary_poles`]), and every fit asks for the same cutoffs (the
/// halvings of its starting one), so the grids are built once. The map
/// is cleared when it holds `64` grids (a run asks for a handful).
fn grid(beta: f64, lambda: f64, eps: f64) -> Rc<ImTimeOps> {
    GRIDS.with(|grids| {
        let mut grids = grids.borrow_mut();
        if grids.len() >= 64 {
            grids.clear();
        }
        grids
            .entry((beta.to_bits(), lambda.to_bits(), eps.to_bits()))
            .or_insert_with(|| Rc::new(ImTimeOps::new(beta, lambda, eps)))
            .clone()
    })
}

/// The fit of the Matsubara component `mat` on the points `taus` by
/// the largest basis of a cutoff at most `lambda` that the points
/// oversample at least twofold (the cutoff halved until they do): the
/// basis with its least-squares coefficients and the cutoff it was
/// taken at ([`imaginary`]).
fn largest_oversampled_fit(
    taus: &[f64],
    mat: &[Complex],
    beta: f64,
    lambda: f64,
    eps: f64,
) -> (Rc<ImTimeOps>, Vec<Complex>, f64) {
    let mut lambda = lambda.min(500.0);
    loop {
        let trial = grid(beta, lambda, eps);
        if 2 * trial.r <= taus.len() || trial.r == 1 {
            if let Ok(c) = trial.fit_coefs(taus, mat) {
                return (trial, c, lambda);
            }
        }
        lambda /= 2.0;
    }
}

/// The largest deviation of the fit of `mat` by the basis `itops` with
/// the coefficients `coefs` on the points `taus`, relative to the
/// largest magnitude `scale` of `mat`.
fn fit_misfit(
    itops: &ImTimeOps,
    coefs: &[Complex],
    taus: &[f64],
    mat: &[Complex],
    scale: f64,
) -> f64 {
    let worst = taus
        .iter()
        .zip(mat)
        .map(|(&tau, &v)| (itops.coefs2eval(coefs, tau) - v).abs())
        .fold(0.0f64, f64::max);
    if scale > 0.0 { worst / scale } else { 0.0 }
}

/// Whether the imaginary-time grid of `ntau` points resolves the
/// Matsubara component `mat` (a function of the distance, `ntau + 1`
/// values) at the inverse temperature `beta`: the rule of [`imaginary`],
/// the fit of the largest basis of a cutoff at most `ntau` that the grid
/// oversamples at least twofold staying within `100 eps` of the
/// component on the grid points. For the checks of the grid the solver
/// makes before it evaluates a chain: the kernels of a table are fitted
/// through the same two fits.
pub(crate) fn matsubara_resolved(mat: &[Complex], ntau: usize, beta: f64, eps: f64) -> bool {
    let taus: Vec<f64> = (0..=ntau).map(|m| beta * m as f64 / ntau as f64).collect();
    let scale = mat.iter().map(|z| z.abs()).fold(0.0f64, f64::max);
    let (itops, coefs, _) = largest_oversampled_fit(&taus, mat, beta, ntau as f64, eps);
    fit_misfit(&itops, &coefs, &taus, mat, scale) <= 100.0 * eps
}

/// The DLR pole form [`imaginary`] takes for the Matsubara component
/// `mat` on `0..=ntau` (a function of the distance, `ntau + 1` values)
/// at the inverse temperature `beta`: the poles with their
/// coefficients (the full form of the smallest sufficient basis, or
/// its adapol compression when that stays within the tolerance), the
/// largest deviation of the factors of the form on the triangle
/// relative to the largest magnitude of the component, and whether the
/// grid resolves the component. The rules are those of [`imaginary`].
fn imaginary_poles(
    mat: &[Complex],
    ntau: usize,
    beta: f64,
    lambda: f64,
    eps: f64,
) -> (Vec<(f64, Complex)>, f64, bool) {
    let taus: Vec<f64> = (0..=ntau).map(|m| beta * m as f64 / ntau as f64).collect();
    let scale = mat.iter().map(|z| z.abs()).fold(0.0f64, f64::max);
    // the largest deviation of a fit from the component on the grid
    // points, relative to the largest magnitude of the component
    let misfit = |itops: &ImTimeOps, coefs: &[Complex]| -> f64 {
        fit_misfit(itops, coefs, &taus, mat, scale)
    };
    // the largest cutoff whose basis the grid oversamples twofold
    let (mut itops, mut coefs, mut lambda) = largest_oversampled_fit(&taus, mat, beta, lambda, eps);
    // the component is resolved when that fit reaches the tolerance
    let resolved = misfit(&itops, &coefs) <= 100.0 * eps;
    if resolved {
        // the smallest cutoff that still reaches the tolerance: fewer
        // terms
        loop {
            let trial = grid(beta, lambda / 2.0, eps);
            let Ok(c) = trial.fit_coefs(&taus, mat) else {
                break;
            };
            if trial.r >= itops.r || misfit(&trial, &c) > eps {
                break;
            }
            lambda /= 2.0;
            itops = trial;
            coefs = c;
        }
    }
    let full: Vec<(f64, Complex)> = itops
        .rf
        .iter()
        .map(|&w| w / beta)
        .zip(coefs.iter().copied())
        .collect();
    let z = compress::sample_points(&grid::dlr_if(itops.lambda, &itops.rf), beta);
    let sop = SumOfPoles::new(
        full.iter().map(|p| p.0).collect(),
        full.iter().map(|p| vec![p.1]).collect(),
        1,
    );
    // adapol at the tighter tolerance first: an exact pole form is
    // compressed without loss, a general one as far as the bracket
    // phase reaches
    let compressed = [10.0 * eps, 1000.0 * eps]
        .into_iter()
        .find_map(|tol| {
            compress::compress(&sop, &z, beta, tol, UPWIND_STEPS)
                .ok()
                .map(|c| {
                    c.sop
                        .poles
                        .iter()
                        .copied()
                        .zip(c.sop.residues.iter().map(|r| r[0]))
                        .collect::<Vec<_>>()
                })
        })
        // a pole far outside the cutoff is a feature thinner than the
        // grid: its factors `exp(omega beta / 2)` would overflow
        .filter(|f| f.len() < full.len() && f.iter().all(|&(w, _)| w.abs() * beta <= 600.0));
    // A spurious far pole with a residue at the tolerance level
    // contributes nothing to the kernel, but its balanced factors are
    // enormous (`exp(omega beta / 2)`), and the start-up rows, which
    // interpolate the factors at the points of the fine sub-grid, spoil
    // their pairing: such a pole is dropped (its contribution stays
    // below the level at which the compressed form is accepted below).
    let compressed = compressed
        .map(|form| {
            form.into_iter()
                .filter(|&(_, c)| c.abs() > 100.0 * eps * scale)
                .collect::<Vec<_>>()
        })
        .filter(|form| !form.is_empty());
    // the largest deviation of the factors of a form on the triangle,
    // relative to the largest magnitude of the component
    let residual = |a: &[Vec<Complex>], b: &[Vec<Complex>]| -> f64 {
        let mut worst = 0.0f64;
        for j in 0..=ntau {
            for i in 0..j {
                let v = a
                    .iter()
                    .zip(b)
                    .fold(Complex::ZERO, |s, (x, y)| s + x[i] * y[j]);
                worst = worst.max((v - Complex::I * mat[j - i]).abs());
            }
        }
        if scale > 0.0 { worst / scale } else { 0.0 }
    };
    // K(d, w) = -exp(-omega d) / (1 + exp(-omega beta)) splits into the
    // factor `i c exp(omega tau)` of the chain-earlier point and
    // `exp(-omega tau)` of the chain-later one, both balanced around the
    // middle of the axis ([`pole_factors`]); the compressed form is
    // taken when it stays within `100 (eps + the residual of the full
    // form)` on the triangle
    let (a, b) = pole_factors(&full, ntau, beta);
    let mut res = residual(&a, &b);
    let mut form = full;
    if let Some(compressed) = compressed {
        let (ca, cb) = pole_factors(&compressed, ntau, beta);
        let cres = residual(&ca, &cb);
        if cres <= 100.0 * (res + eps) {
            res = cres;
            form = compressed;
        }
    }
    (form, res, resolved)
}

/// The factors of a pole form on the points `0..=ntau` of the step
/// `dtau = beta / ntau` of the Matsubara axis: `a[q][m] = i c_q
/// exp(omega_q (tau_m - beta / 2))` at the chain-earlier point and
/// `b[q][m] = exp(-omega_q (tau_m - beta / 2))` at the chain-later
/// one, with `c_q = -coef_q / (1 + exp(-omega_q beta))`.
fn pole_factors(
    form: &[(f64, Complex)],
    ntau: usize,
    beta: f64,
) -> (Vec<Vec<Complex>>, Vec<Vec<Complex>>) {
    let dtau = beta / ntau as f64;
    let half = beta / 2.0;
    let mut a: Vec<Vec<Complex>> = Vec::new();
    let mut b: Vec<Vec<Complex>> = Vec::new();
    for &(omega, coef) in form {
        let c = -coef / Complex::new(1.0 + (-omega * beta).exp(), 0.0);
        a.push(
            (0..=ntau)
                .map(|m| {
                    Complex::I * c * Complex::new((omega * (dtau * m as f64 - half)).exp(), 0.0)
                })
                .collect(),
        );
        b.push(
            (0..=ntau)
                .map(|m| Complex::new((-omega * (dtau * m as f64 - half)).exp(), 0.0))
                .collect(),
        );
    }
    (a, b)
}

/// The kernel on the Matsubara axis as a separable form: the DLR
/// pole form of the Matsubara component, `mat(tau) = sum_q c_q
/// K(tau, w_q)` in the least-squares sense on the grid points, gives
/// `i mat(tau_b - tau_a) = sum_q a[q][b] b[q][a]` (the chain-earlier
/// point `b`, the chain-later one `a`), defined on every pair of grid
/// points (a sum of exponentials is exact on any pair; any other
/// component is represented to the accuracy of the basis, of accuracy
/// `eps`). The basis is the smallest whose fit
/// reaches `eps` on the grid points among the bases the grid
/// oversamples twofold at least (starting from the cutoff `lambda`):
/// a twofold-oversampled least-squares fit is determined by the points
/// and between them, so its analytic continuation is sound, while a
/// fit with about as many basis functions as grid points is determined
/// by the points only and its continuation can be garbage. The pole
/// form is compressed by adapol when the compressed form stays within
/// `100 (eps + the residual of the full form)` on the triangle; the
/// residual is the largest deviation on the triangle, relative to the
/// largest magnitude of `mat`. Returns the kernel and whether the grid
/// resolves the component: the fit of the largest twofold-oversampled
/// basis stays within `100 eps` on the grid points. That fit is itself
/// accurate only to a few times `eps` there (the rounding of a basis
/// whose singular values reach down to `eps`), while a component the
/// grid does not resolve misses by orders of magnitude (`1e-6` and
/// above, measured).
fn imaginary(mat: &[Complex], ntau: usize, beta: f64, lambda: f64, eps: f64) -> (LowRank, bool) {
    let (form, res, resolved) = imaginary_poles(mat, ntau, beta, lambda, eps);
    let (a, b) = pole_factors(&form, ntau, beta);
    (LowRank::from_factors(a, b, res), resolved)
}

/// [`imaginary`] for a Matsubara component in blocks, `d x d` per
/// distance (`ntau + 1` distances, row-major): every element takes its
/// own pole form ([`imaginary_poles`]) and the poles are united, every
/// pole carrying its coefficient matrix `M` as the separable term
/// `i exp(-omega (tau_b - tau_a)) M[mu, nu]`: one term when `M` has a
/// single entry (a diagonal component), the decomposition of `M`
/// otherwise (at most `max_rank` terms). The kernel is resolved when
/// the grid resolves every element. A block of one state is
/// [`imaginary`].
fn imaginary_matrix(
    mat: &[Complex],
    d: usize,
    ntau: usize,
    beta: f64,
    lambda: f64,
    eps: f64,
    max_rank: usize,
) -> (LowRank, bool) {
    if d == 1 {
        return imaginary(mat, ntau, beta, lambda, eps);
    }
    // the pole form of every element, by `mu * d + nu`
    let mut forms: Vec<Vec<(f64, Complex)>> = Vec::with_capacity(d * d);
    let mut resolved = true;
    let mut element = vec![Complex::ZERO; ntau + 1];
    for e in 0..d * d {
        for (i, m) in element.iter_mut().enumerate() {
            *m = mat[i * d * d + e];
        }
        let (form, _, ok) = imaginary_poles(&element, ntau, beta, lambda, eps);
        resolved &= ok;
        forms.push(form);
    }
    // the poles in the order of their first appearance, each with its
    // coefficient matrix
    let mut poles: Vec<(f64, Vec<Complex>)> = Vec::new();
    for (e, form) in forms.iter().enumerate() {
        for &(omega, coef) in form {
            match poles.iter().position(|(w, _)| *w == omega) {
                Some(k) => poles[k].1[e] = coef,
                None => {
                    let mut m = vec![Complex::ZERO; d * d];
                    m[e] = coef;
                    poles.push((omega, m));
                }
            }
        }
    }
    let dtau = beta / ntau as f64;
    let half = beta / 2.0;
    let mut a: Vec<Vec<Complex>> = Vec::new();
    let mut b: Vec<Vec<Complex>> = Vec::new();
    for (omega, m) in &poles {
        // the coefficient of `K(d, w)` at the pole ([`pole_factors`]),
        // by `mu * d + nu`
        let mut c = vec![Complex::ZERO; d * d];
        for e in 0..d * d {
            c[e] = -m[e] / Complex::new(1.0 + (-omega * beta).exp(), 0.0);
        }
        // the term factors `u[nu]` of the chain-earlier point and
        // `v[mu]` of the chain-later one, `M[mu, nu] = sum u[nu] v[mu]`
        let terms: Vec<(Vec<Complex>, Vec<Complex>)> =
            match (0..d * d).find(|&e| c[e] != Complex::ZERO) {
                None => Vec::new(),
                Some(e) if (e + 1..d * d).all(|f| c[f] == Complex::ZERO) => {
                    let (mut u, mut v) = (vec![Complex::ZERO; d], vec![Complex::ZERO; d]);
                    u[e % d] = Complex::I * c[e];
                    v[e / d] = Complex::ONE;
                    vec![(u, v)]
                }
                Some(_) => {
                    let scale = c.iter().map(|z| z.abs()).fold(0.0f64, f64::max);
                    let low = fit_kernel(&c, d, d, false, 1.0e-15 * scale, max_rank);
                    low.a
                        .iter()
                        .zip(&low.b)
                        .map(|(l, r)| {
                            let u: Vec<Complex> = r.iter().map(|z| Complex::I * *z).collect();
                            let v: Vec<Complex> = l.clone();
                            (u, v)
                        })
                        .collect()
                }
            };
        for (u, v) in terms {
            let (u, v) = (&u, &v);
            a.push(
                (0..=ntau)
                    .flat_map(|m| {
                        let e = Complex::new((omega * (dtau * m as f64 - half)).exp(), 0.0);
                        (0..d).map(move |nu| u[nu] * e)
                    })
                    .collect(),
            );
            b.push(
                (0..=ntau)
                    .flat_map(|m| {
                        let e = Complex::new((-omega * (dtau * m as f64 - half)).exp(), 0.0);
                        (0..d).map(move |mu| v[mu] * e)
                    })
                    .collect(),
            );
        }
    }
    // the largest deviation of the kernel on the triangle, relative to
    // the largest magnitude of the component
    let scale = mat.iter().map(|z| z.abs()).fold(0.0f64, f64::max);
    let mut worst = 0.0f64;
    for j in 0..=ntau {
        for i in 0..j {
            for mu in 0..d {
                for nu in 0..d {
                    let v = a
                        .iter()
                        .zip(&b)
                        .fold(Complex::ZERO, |s, (x, y)| s + x[i * d + nu] * y[j * d + mu]);
                    worst = worst.max((v - Complex::I * mat[(j - i) * d * d + mu * d + nu]).abs());
                }
            }
        }
    }
    let res = if scale > 0.0 { worst / scale } else { 0.0 };
    (LowRank::from_factors(a, b, res), resolved)
}

/// The separable forms of one two-point function (`mat` its
/// Matsubara component on `0..=ntau`, of the statistics `sign`, `beta`
/// the inverse temperature) on every ordered pair of the blocks of
/// `arc`, by the index of the block: a kernel that vanishes on a pair
/// is the empty form. `read` is the contour-ordered function between a
/// point of block `a` (chain-earlier, the first pair of arguments) and
/// one of block `b` (chain-later). Only the region of a pair the cuts
/// can read is fitted: a square is a triangle (the fitter takes it with
/// its row the chain-later point: the data are transposed and the two
/// factors swap); so is a pair of two real blocks across the cut of a
/// loop (the reader would switch from the lesser to the greater
/// component across the diagonal of the full square): the chain-earlier
/// block is the one the first stretch closes (`pin`), and its points
/// are the later ones in time when the other block is reached after
/// the wrap (a triangle with the row the chain-earlier point), the
/// earlier ones when the other block opens right behind the pin; two
/// imaginary blocks take
/// the difference kernel [`imaginary`] of the Matsubara component --
/// for a bath line running back across the cut of a loop (`back`) to
/// another imaginary block, of its reflection `sign mat[ntau - d]`
/// (the block behind the wrap comes first) --, counted into `coarse`
/// when the grid does not resolve it. With `square`, a same-block pair
/// is fitted on its whole square: the window of a short block, whose
/// origin the chain reads from both sides. `only` keeps a single
/// block pair. `fits` keeps the forms fitted in the step by
/// [`PairKey`] (`f`, `kind` and `loops` naming what is read): a pair
/// fitted already is taken from it.
///
/// The data are in blocks of `d` states on a side (a propagator of
/// sectors of several states; `d = 1` for a bath line): the rows of a
/// pair are the pairs (point, state) of the chain-earlier block, the
/// columns those of the chain-later one; the region of a pair is
/// decided per pair of points and fitted through
/// `fit_kernel_strided` (`twotime`), whose completion of a triangle
/// transposes the states with the times.
#[allow(clippy::too_many_arguments)]
fn table(
    arc: &Arc,
    back: bool,
    pin: Option<usize>,
    square: bool,
    sign: f64,
    read: &dyn Fn(usize, Pt, usize, Pt, usize, usize) -> Complex,
    mat: &[Complex],
    d: usize,
    beta: f64,
    tol_rel: f64,
    max_rank: usize,
    coarse: &mut usize,
    only: Option<(usize, usize)>,
    fits: &mut HashMap<PairKey, (Shared<LowRank>, bool)>,
    f: usize,
    kind: u8,
    loops: bool,
) -> Table {
    let nseg = arc.n_blocks();
    let mut out = vec![vec![None; nseg]; nseg];
    for a in 0..nseg {
        let (sa, ea) = (arc.seg_start[a], arc.seg_end[a]);
        for b in a..nseg {
            if only.is_some_and(|pair| pair != (a, b)) {
                continue;
            }
            let (sb, eb) = (arc.seg_start[b], arc.seg_end[b]);
            let (rows, cols) = (ea + 1 - sa, eb + 1 - sb);
            let both_i = arc.pts[sa].seg == Seg::I && arc.pts[sb].seg == Seg::I;
            let both_r = arc.pts[sa].seg == Seg::R && arc.pts[sb].seg == Seg::R;
            // the region of the pair the cuts read: a square is a
            // triangle, so are two imaginary blocks (forward on the
            // Matsubara axis). Of two real blocks across the cut of a
            // loop, the chain-earlier one is the block the first stretch
            // closes (the pin's): its points are the later ones in time
            // when the other block is reached after the wrap, the
            // earlier ones when the other block opens right behind the
            // pin
            let opens_behind_pin = pin.map(|p| p + 1) == Some(b);
            let lower = a != b && both_r && Some(a) == pin && !opens_behind_pin;
            let upper = (a == b && !square) || (a != b && (both_i || (both_r && opens_behind_pin)));
            // the pair as the step has fitted it, if it has
            let key = PairKey {
                f,
                kind,
                loops,
                seg: (arc.pts[sa].seg, arc.pts[sb].seg),
                ext: (
                    (arc.pts[sa].x, arc.pts[ea].x),
                    (arc.pts[sb].x, arc.pts[eb].x),
                ),
                // the read of a line running back takes the blocks in
                // the other order
                same_stretch: if back {
                    same_stretch(arc, b, a)
                } else {
                    same_stretch(arc, a, b)
                },
                lower,
                upper,
                square,
                reflect: both_i && back && a != b,
            };
            if let Some((hit, resolved)) = fits.get(&key) {
                // fitted in this step already; the count of the
                // Matsubara kernels the grid does not resolve is that
                // of the fits made
                if !*resolved {
                    *coarse += 1;
                }
                out[a][b] = Some((**hit).clone());
                continue;
            }
            // the data over the pairs (point, state) of the two blocks,
            // the rows those of the chain-earlier block
            let mut data = vec![Complex::ZERO; rows * d * cols * d];
            let mut scale = 0.0f64;
            for i in 0..rows {
                for j in 0..cols {
                    if (upper && j < i) || (lower && j > i) {
                        continue;
                    }
                    for mu in 0..d {
                        for nu in 0..d {
                            let v = read(a, arc.pts[sa + i], b, arc.pts[sb + j], mu, nu);
                            data[(i * d + mu) * (cols * d) + (j * d + nu)] = v;
                            scale = scale.max(v.abs());
                        }
                    }
                }
            }
            let (fit, resolved) = if both_i {
                let span = eb - sb;
                let (fit, resolved) = if back && a != b {
                    // the block behind the wrap comes first: the pair is
                    // read at the distance complement to `beta`
                    let n = mat.len() / (d * d);
                    let reflected: Vec<Complex> = (0..=span)
                        .flat_map(|i| {
                            (0..d * d).map(move |e| {
                                Complex::new(sign, 0.0) * mat[(n - 1 - i) * d * d + e]
                            })
                        })
                        .collect();
                    imaginary_matrix(&reflected, d, span, beta, span as f64, tol_rel, max_rank)
                } else {
                    imaginary_matrix(mat, d, span, beta, span as f64, tol_rel, max_rank)
                };
                (fit, resolved)
            } else if lower {
                // the fitter reads the lower triangle: the row is the
                // chain-earlier point of the pair here
                (
                    fit_kernel_strided(
                        &data,
                        rows * d,
                        cols * d,
                        true,
                        tol_rel * scale,
                        max_rank,
                        d,
                        d,
                    ),
                    true,
                )
            } else if upper {
                // the fitter reads the lower triangle of a square
                // pair: the chain-later point is the row there, so the
                // data are transposed (the pairs (point, state) of the
                // chain-later block become the rows) and the two factors
                // swap
                let mut tr = vec![Complex::ZERO; rows * d * cols * d];
                for r in 0..rows * d {
                    for c in 0..cols * d {
                        tr[c * (rows * d) + r] = data[r * (cols * d) + c];
                    }
                }
                let mut k = fit_kernel_strided(
                    &tr,
                    cols * d,
                    rows * d,
                    true,
                    tol_rel * scale,
                    max_rank,
                    d,
                    d,
                );
                std::mem::swap(&mut k.a, &mut k.b);
                (k, true)
            } else {
                (
                    fit_kernel_strided(
                        &data,
                        rows * d,
                        cols * d,
                        false,
                        tol_rel * scale,
                        max_rank,
                        d,
                        d,
                    ),
                    true,
                )
            };
            if !resolved {
                *coarse += 1;
            }
            let form = if scale == 0.0 { LowRank::empty() } else { fit };
            fits.insert(key, (Shared::new(form.clone()), resolved));
            out[a][b] = Some(form);
        }
    }
    out
}

/// One level of the chain: the partial integrals over `v_1..=v_k`
/// (grid units) on the block of `v_k`, for every tuple `t` of indices
/// of the bath lines open across `v_k`, every index `q` of the
/// propagator toward `v_{k+1}`, every state `s` of that propagator
/// (`ds` of them) and every state `alpha` of the output sector (`da`
/// of them):
/// `data[((t * rp + q) * np + x) * max(ds, 1) * da + s * da + alpha]`.
/// The level of the base and the one a pinned vertex leaves carry no
/// propagator index (`ds = 0`: there is no slot `s`).
struct Level {
    /// The open bath lines, in the order of the skeleton.
    ids: Vec<usize>,
    /// The rank of the kernel of each open line.
    radix: Vec<usize>,
    ntup: usize,
    rp: usize,
    np: usize,
    ds: usize,
    da: usize,
    data: Vec<Complex>,
}

impl Level {
    /// The number of states per slot `(t, q, x)`.
    #[inline]
    fn width(&self) -> usize {
        self.ds.max(1) * self.da
    }

    /// The offset of the entry `(t, q, x, s, alpha)`.
    #[inline]
    fn at(&self, t: usize, q: usize, x: usize, s: usize, alpha: usize) -> usize {
        ((t * self.rp + q) * self.np + x) * self.width() + s * self.da + alpha
    }
}

/// The values of the mixed-radix number `id`, the first slot least
/// significant.
fn decode(mut id: usize, radix: &[usize]) -> Vec<usize> {
    let mut out = vec![0usize; radix.len()];
    for (r, slot) in radix.iter().zip(&mut out) {
        *slot = id % r;
        id /= r;
    }
    out
}

/// The mixed-radix number of the values, the first slot least
/// significant.
fn encode(vals: &[usize], radix: &[usize]) -> usize {
    let mut id = 0;
    let mut factor = 1;
    for (v, r) in vals.iter().zip(radix) {
        id += v * factor;
        factor *= r;
    }
    id
}

/// The Lagrange basis function `i` of the `k + 1` integer nodes
/// `first..=first + k` at `tau`.
fn lagrange(tau: f64, first: usize, i: usize, k: usize) -> f64 {
    let mut out = 1.0;
    for other in 0..=k {
        if other != i {
            out *= (tau - (first + other) as f64) / (i as f64 - other as f64);
        }
    }
    out
}

/// The integrals `J[q][t][x]` over the block of the previous level up
/// to the point `x` of block `blk` (over the whole previous block when
/// it differs), a vector over the states `alpha` of the output sector,
/// `J = sum_y W(x, y) sum_s a[q][y, s] S[t][y][s, alpha]` with `S[t]`
/// the previous level summed over its propagator index: the left
/// factor `a[q]` of the next propagator closes the index the previous
/// level keeps open. The offsets `xo` map a point of an entry block to
/// its point of the fitted block (times the number of states of a
/// point). The integrals run from the start of the previous block, or
/// from its origin when it has one (`origin` is the index of the
/// origin then).
///
/// A real block takes the weights of [`Weights`]: its start-up stencils
/// read on past the entry (the block was lengthened, or is a window
/// whose integrals are differences). An imaginary block (`imag`) reads
/// no point outside its interval (the continuation of a Matsubara
/// kernel to a negative distance amplifies its poles of high
/// frequency): an interval shorter than `k` is integrated on the fine
/// sub-grid of the reference recursion, `k + 1` points between its
/// ends with the kernel factor and the level interpolated from the `k
/// + 1` coarse nodes around each of them, and the Gregory row of `k`
/// intervals. The block then carries `k + 1` points for the levels.
///
/// With one state per sector (`ds = da = 1`) the products run in the
/// order `w a s`, `(g a) b`: that of the scalar evaluator.
fn integrate(
    w: &Weights,
    prev: &Level,
    xo_prev: &[usize],
    blk_prev: usize,
    blk: usize,
    xo: &[usize],
    kk: &LowRank,
    origin: Option<usize>,
    imag: bool,
) -> (Vec<Complex>, usize) {
    let np_prev = prev.np;
    let nt = prev.ntup;
    // the states of the index the previous level keeps open (those of
    // the propagator toward the vertex being integrated) and the states
    // of the output sector
    let (ds, da) = (prev.ds, prev.da);
    assert!(
        ds > 0,
        "the level to integrate carries an open propagator index"
    );
    let width = ds * da;
    // S[t][y][s][alpha]
    let mut s = vec![Complex::ZERO; nt * np_prev * width];
    for t in 0..nt {
        for y in 0..np_prev {
            for e in 0..width {
                let mut acc = Complex::ZERO;
                for q in 0..prev.rp {
                    acc += prev.data[prev.at(t, q, y, e / da, e % da)];
                }
                s[(t * np_prev + y) * width + e] = acc;
            }
        }
    }
    let rows = &w.w[blk_prev];
    let bands = &w.bands[blk_prev];
    // the points of the previous block whose left factors the rows
    // integrated here read: those of the whole block when the level runs
    // over the previous block itself, otherwise those of its last row;
    // and those of the row of the origin when the integrals are
    // differences
    let (mut y0, mut y1) = (np_prev, 0usize);
    let mut need = |x: usize| {
        y0 = y0.min(bands[x].0);
        y1 = y1.max(bands[x].1);
    };
    if blk == blk_prev {
        for x in 0..xo.len() {
            need(x);
        }
    } else {
        need(np_prev - 1);
    }
    if let Some(o) = origin {
        need(o);
    }
    // no row reads a point (all their weights are zero): nothing to take
    let ny = y1.saturating_sub(y0);
    // Z[q][t][y - y0][alpha] = sum_s a[q][y, s] S[t][y][s, alpha],
    // taken once for every propagator index, tuple and point
    let mut z = vec![Complex::ZERO; kk.rank() * nt * ny * da];
    for q in 0..kk.rank() {
        for t in 0..nt {
            for y in y0..y1 {
                for alpha in 0..da {
                    let mut acc = Complex::ZERO;
                    for si in 0..ds {
                        acc += kk.a[q][xo_prev[y] * ds + si]
                            * s[(t * np_prev + y) * width + si * da + alpha];
                    }
                    z[((q * nt + t) * ny + (y - y0)) * da + alpha] = acc;
                }
            }
        }
    }
    // the integral from the start of the previous block up to the point
    // `x` of it, on the coarse nodes: the band of the points of nonzero
    // weight of the row
    let up_to = |row: &[f64], band: (usize, usize), q: usize, t: usize, out: &mut [Complex]| {
        out.fill(Complex::ZERO);
        for y in band.0..band.1 {
            let wgt = row[y];
            if wgt != 0.0 {
                for alpha in 0..da {
                    out[alpha] +=
                        Complex::new(wgt, 0.0) * z[((q * nt + t) * ny + (y - y0)) * da + alpha];
                }
            }
        }
    };
    let o = origin.unwrap_or(0);
    let k = w.k;
    // the fine sub-grid between two points of the previous block less
    // than `k` apart
    let fine = |lo: usize, hi: usize, q: usize, t: usize, out: &mut [Complex]| {
        let step = (hi as f64 - lo as f64) / k as f64;
        out.fill(Complex::ZERO);
        let (mut a, mut b) = (vec![Complex::ZERO; ds], vec![Complex::ZERO; width]);
        for (l, &g) in w.greg_k.iter().enumerate() {
            let tau = lo as f64 + l as f64 * step;
            let first = ((tau.floor() as i64 - k as i64 / 2).max(0) as usize).min(np_prev - 1 - k);
            a.fill(Complex::ZERO);
            b.fill(Complex::ZERO);
            for i in 0..=k {
                let li = Complex::new(lagrange(tau, first, i, k), 0.0);
                for si in 0..ds {
                    a[si] += li * kk.a[q][xo_prev[first + i] * ds + si];
                }
                for e in 0..width {
                    b[e] += li * s[(t * np_prev + first + i) * width + e];
                }
            }
            let g = Complex::new(g * step, 0.0);
            for e in 0..width {
                out[e % da] += (g * a[e / da]) * b[e];
            }
        }
    };
    // the integral up to the point `x` of the previous block
    let to = |x: usize, q: usize, t: usize, out: &mut [Complex]| {
        let d = x as i64 - o as i64;
        if imag && np_prev > k && d.abs() < k as i64 {
            if d == 0 {
                out.fill(Complex::ZERO);
            } else if d > 0 {
                fine(o, x, q, t, out);
            } else {
                fine(x, o, q, t, out);
                for z in out.iter_mut() {
                    *z = -*z;
                }
            }
        } else {
            up_to(&rows[x], bands[x], q, t, out);
            if let Some(o) = origin {
                let mut sub = vec![Complex::ZERO; da];
                up_to(&rows[o], bands[o], q, t, &mut sub);
                for alpha in 0..da {
                    out[alpha] -= sub[alpha];
                }
            }
        }
    };
    let np = xo.len();
    let mut j = vec![Complex::ZERO; kk.rank() * nt * np * da];
    let mut acc = vec![Complex::ZERO; da];
    if blk == blk_prev {
        for q in 0..kk.rank() {
            for t in 0..nt {
                let jrow = (q * nt + t) * np * da;
                for x in 0..np {
                    to(x, q, t, &mut acc);
                    j[jrow + x * da..jrow + (x + 1) * da].copy_from_slice(&acc);
                }
            }
        }
    } else {
        for q in 0..kk.rank() {
            for t in 0..nt {
                to(np_prev - 1, q, t, &mut acc);
                let jrow = (q * nt + t) * np * da;
                for x in 0..np {
                    j[jrow + x * da..jrow + (x + 1) * da].copy_from_slice(&acc);
                }
            }
        }
    }
    (j, np)
}

/// Context of one cut: the blocks of the vertices along the entry
/// arc, the kernel blocks and the offsets into the fitted blocks.
struct Cut<'a> {
    sk: &'a Chain<'a>,
    ks: &'a Kernels,
    w: &'a Weights<'a>,
    /// Entry-arc block of every vertex `v_0..=v_N`.
    blocks: Vec<usize>,
    /// Kernel block (of the fitted arc) of every entry-arc block.
    kb: Vec<usize>,
    /// Offsets into the fitted block of the points of every entry-arc
    /// block.
    xo: Vec<Vec<usize>>,
    /// The pinned vertex `v_p` of a loop and the last block of its
    /// first stretch: the vertex is fixed at the end of that block and
    /// read as the first point of the next one toward the second
    /// stretch. `None` for a self-energy skeleton.
    pin: Option<(usize, usize)>,
    /// The index of the output point in the last block of the arc: its
    /// last point, or a point inside the block when that was lengthened
    /// past the entry.
    xtop: usize,
    /// The windows of the arc: per block, the index of the fixed point
    /// of the chain inside it when the block is one (the base of a
    /// short retarded block, the base behind it in the start window,
    /// the pinned vertex of a loop): the ordered integrals of the
    /// chain then run from this point, not from the start of the
    /// window. `None` for a block that is no window.
    origins: Vec<Option<usize>>,
    /// The index of the pinned vertex `v_p` of a loop in the block of
    /// its first stretch: its last point, or a point inside the block
    /// when that was lengthened past the pin.
    xpin: usize,
    /// The segment of every entry-arc block.
    segs: Vec<Seg>,
}

impl<'a> Cut<'a> {
    /// The kernel of bath line `li` on the blocks of its ends: the
    /// forward table when the line runs along the chain, the backward
    /// one when it runs back across the cut of a loop (the chain-earlier
    /// end is its creation end then).
    fn line(&self, li: usize) -> &'a LowRank {
        let (s, e, _) = self.sk.lines[li];
        let (a, b) = (
            self.kb[self.blocks[s.min(e)]],
            self.kb[self.blocks[s.max(e)]],
        );
        if s < e {
            self.ks.line(li, a, b)
        } else {
            self.ks.back(li, a, b)
        }
    }

    /// The kernel of propagator `k` on the blocks of `v_k` and
    /// `v_{k+1}` (the pinned vertex counts as the first point of the
    /// block behind it).
    fn prop(&self, k: usize) -> &'a LowRank {
        let a = match self.pin.filter(|&(p, _)| p == k) {
            Some((_, pb)) => self.kb[pb + 1],
            None => self.kb[self.blocks[k]],
        };
        self.ks.prop(k, a, self.kb[self.blocks[k + 1]])
    }

    /// The bath lines open across `v_k`.
    fn open(&self, k: usize) -> Vec<usize> {
        self.sk
            .lines
            .iter()
            .enumerate()
            .filter(|&(_, &(s, e, _))| s.min(e) <= k && k < s.max(e))
            .map(|(li, _)| li)
            .collect()
    }

    /// The level of the internal vertex `v_k` (`k >= 1`) from the
    /// level of `v_{k-1}`: the left factors of the lines starting at
    /// `v_k` are taken up, the indices of the lines ending at `v_k`
    /// are summed with their right factors, the propagator `k - 1` is
    /// integrated over the block of `v_{k-1}`. The operator of `v_k`
    /// joins the states in front of the vertex (the index the
    /// propagator `k - 1` closes with its right factor) to those behind
    /// it (the index the level keeps open toward `v_{k+1}`).
    fn step(&self, prev: &Level, k: usize) -> Level {
        let blk = self.blocks[k];
        let kk = self.prop(k - 1);
        let da = prev.da;
        let (j, np) = if k == 1 || self.pin.is_some_and(|(p, _)| p + 1 == k) {
            // the base, or the pinned vertex of a loop, is no integration
            // vertex: the first internal vertex behind it takes the
            // factors of the fixed vertex as they are, on every point of
            // its block, each index of the propagator out of it with its
            // own left factor (the right one pairs up with it below)
            let np = self.xo[blk].len();
            let mut j = vec![Complex::ZERO; kk.rank() * prev.ntup * np * da];
            for q in 0..kk.rank() {
                for t in 0..prev.ntup {
                    let from = (t * prev.rp + q) * da;
                    let jrow = (q * prev.ntup + t) * np * da;
                    for x in 0..np {
                        j[jrow + x * da..jrow + (x + 1) * da]
                            .copy_from_slice(&prev.data[from..from + da]);
                    }
                }
            }
            (j, np)
        } else {
            integrate(
                self.w,
                prev,
                &self.xo[self.blocks[k - 1]],
                self.blocks[k - 1],
                blk,
                &self.xo[blk],
                kk,
                self.origin_at(self.blocks[k - 1]),
                self.segs[self.blocks[k - 1]] == Seg::I,
            )
        };
        let ids = self.open(k);
        let radix: Vec<usize> = ids.iter().map(|&li| self.line(li).rank()).collect();
        let ntup = radix.iter().product();
        let rp = kk.rank();
        // the states of the sector behind `v_k` (those of the index the
        // level keeps open) and of the sector in front of it (those of
        // the index the propagator `k - 1` closes)
        let (ds, d_in) = (self.sk.dim(k), self.sk.dim(k - 1));
        let op = &self.sk.ops[k];
        debug_assert_eq!((op.nrows(), op.ncols()), (ds, d_in));
        let mut data = vec![Complex::ZERO; ntup * rp * np * ds * da];
        // the lines open across `v_{k-1}` that end at `v_k`, and those
        // that stay open: (slot in the previous level, slot here); a
        // line running back ends before it starts along the chain
        let closing: Vec<usize> = (0..prev.ids.len())
            .filter(|&ps| {
                let (s, e, _) = self.sk.lines[prev.ids[ps]];
                s.max(e) == k
            })
            .collect();
        let still: Vec<(usize, usize)> = (0..prev.ids.len())
            .filter(|&ps| {
                let (s, e, _) = self.sk.lines[prev.ids[ps]];
                s.max(e) != k
            })
            .map(|ps| (ps, ids.iter().position(|&li| li == prev.ids[ps]).unwrap()))
            .collect();
        // the slots of the lines that start at `v_k`
        let opening: Vec<usize> = (0..ids.len())
            .filter(|&ns| {
                let (s, e, _) = self.sk.lines[ids[ns]];
                s.min(e) == k
            })
            .collect();
        let closing_radix: Vec<usize> = closing.iter().map(|&ps| prev.radix[ps]).collect();
        let nclose: usize = closing_radix.iter().product();
        let xo = &self.xo[blk];
        // start[x][s][mu]: the operator of `v_k` with the left factors
        // of the lines starting at `v_k`
        let mut start = vec![Complex::ZERO; np * ds * d_in];
        let mut fac = vec![Complex::ONE; np];
        let mut w = vec![Complex::ZERO; ds];
        let mut pv = vec![0usize; prev.ids.len()];
        for t in 0..ntup {
            let vals = decode(t, &radix);
            start.copy_from_slice(&op.raw().repeat(np));
            for &ns in &opening {
                let kl = self.line(ids[ns]);
                for x in 0..np {
                    let l = kl.a[vals[ns]][xo[x]];
                    for e in 0..ds * d_in {
                        start[x * ds * d_in + e] *= l;
                    }
                }
            }
            for c in 0..nclose {
                let cv = decode(c, &closing_radix);
                for (i, &ps) in closing.iter().enumerate() {
                    pv[ps] = cv[i];
                }
                for &(ps, ns) in &still {
                    pv[ps] = vals[ns];
                }
                let tp = encode(&pv, &prev.radix);
                // the right factors of the lines ending at `v_k`
                fac.fill(Complex::ONE);
                for (i, &ps) in closing.iter().enumerate() {
                    let kl = self.line(prev.ids[ps]);
                    for x in 0..np {
                        fac[x] *= kl.b[cv[i]][xo[x]];
                    }
                }
                for q in 0..rp {
                    let jrow = (q * prev.ntup + tp) * np * da;
                    for x in 0..np {
                        // w[s] = sum_mu start[x][s][mu] b[q][x, mu]
                        for s in 0..ds {
                            let mut acc = Complex::ZERO;
                            for mu in 0..d_in {
                                acc += start[(x * ds + s) * d_in + mu] * kk.b[q][xo[x] * d_in + mu];
                            }
                            w[s] = acc;
                        }
                        for s in 0..ds {
                            let f = w[s] * fac[x];
                            let base = ((t * rp + q) * np + x) * ds * da + s * da;
                            for alpha in 0..da {
                                data[base + alpha] += f * j[jrow + x * da + alpha];
                            }
                        }
                    }
                }
            }
        }
        Level {
            ids,
            radix,
            ntup,
            rp,
            np,
            ds,
            da,
            data,
        }
    }

    /// The index of the fixed point of the chain when the block `b` is
    /// one of the windows of the arc.
    fn origin_at(&self, b: usize) -> Option<usize> {
        self.origins[b]
    }

    /// The ordered integral of the cut: the last propagator is
    /// integrated up to the top, which closes the remaining bath
    /// lines, and the closing operator follows. The block of the
    /// output sector: its row the state at the top, its column the
    /// state at the base.
    fn finish(&self, prev: &Level, k: usize) -> Vec<Complex> {
        let (j, np) = self.to_top(prev, k);
        self.close(prev, k, &j, np, self.xtop)
    }

    /// The last propagator of [`Self::finish`], integrated from the
    /// block of `v_k` up to every point of the block of the top: the
    /// level data `J` over the points of the top and their number
    /// `np`. Nothing in it depends on the output point.
    fn to_top(&self, prev: &Level, k: usize) -> (Vec<Complex>, usize) {
        let blk = self.blocks[self.sk.gs.len()];
        integrate(
            self.w,
            prev,
            &self.xo[self.blocks[k]],
            self.blocks[k],
            blk,
            &self.xo[blk],
            self.prop(k),
            self.origin_at(self.blocks[k]),
            self.segs[self.blocks[k]] == Seg::I,
        )
    }

    /// The closing of [`Self::finish`] at the point `xtop` of the block
    /// of the top, on the integral `J` of [`Self::to_top`].
    fn close(&self, prev: &Level, k: usize, j: &[Complex], np: usize, xtop: usize) -> Vec<Complex> {
        let blk = self.blocks[self.sk.gs.len()];
        let kk = self.prop(k);
        let xoff = self.xo[blk][xtop];
        // the states of the last propagator and of the output sector
        let (db, da) = (self.sk.dim(k), prev.da);
        debug_assert_eq!(prev.ds, db);
        let mut out = vec![Complex::ZERO; db * da];
        for q in 0..kk.rank() {
            for t in 0..prev.ntup {
                let vals = decode(t, &prev.radix);
                let mut fac = Complex::ONE;
                for (ps, &li) in prev.ids.iter().enumerate() {
                    fac *= self.line(li).b[vals[ps]][xoff];
                }
                let jtop = (q * prev.ntup + t) * np * da + xtop * da;
                for mu in 0..db {
                    let bf = kk.b[q][xoff * db + mu] * fac;
                    for alpha in 0..da {
                        out[mu * da + alpha] += bf * j[jtop + alpha];
                    }
                }
            }
        }
        // the closing operator: the block of the output sector
        let op = &self.sk.ops[self.sk.gs.len()];
        let dn = op.nrows();
        debug_assert_eq!((op.ncols(), dn), (db, self.sk.out_dim()));
        let mut block = vec![Complex::ZERO; dn * da];
        for nu in 0..dn {
            for mu in 0..db {
                let o = op.get(nu, mu);
                for alpha in 0..da {
                    block[nu * da + alpha] += o * out[mu * da + alpha];
                }
            }
        }
        block
    }

    /// [`Self::finish`] at every point of the block of the top taken
    /// as the output point (its index in the block): the levels of the
    /// chain do not depend on the output point, only the closing does
    /// ([`Self::close`]), so they are taken once. The order 1 has no
    /// level: its cut is [`Self::direct`] at each point.
    fn column(&self) -> Vec<Vec<Complex>> {
        let (n, nint) = (self.sk.gs.len(), self.sk.gs.len() - 1);
        if n == 1 {
            return (0..self.xo[self.blocks[1]].len())
                .map(|x| self.direct(x))
                .collect();
        }
        let mut cur = self.base();
        for k in 1..=nint {
            cur = self.step(&cur, k);
        }
        let (j, np) = self.to_top(&cur, nint);
        (0..np).map(|x| self.close(&cur, nint, &j, np, x)).collect()
    }

    /// The cut of the order 1 at the output point `xtop` of the block
    /// of the top: the propagator between the base and the top, the
    /// bath lines as numbers, the operator of the base and the closing
    /// one around the block. The block of the output sector: its row
    /// the state at the top, its column the state at the base; a
    /// number for sectors of one state.
    fn direct(&self, xtop: usize) -> Vec<Complex> {
        let sk = self.sk;
        let (obase, otop) = (self.xo[0][0], self.xo[self.blocks[1]][xtop]);
        let k0 = self.prop(0);
        if sk.is_scalar() {
            let mut v = sk.ops[0].get(0, 0) * sk.ops[1].get(0, 0);
            let mut g = Complex::ZERO;
            for q in 0..k0.rank() {
                g += k0.a[q][obase] * k0.b[q][otop];
            }
            v *= g;
            for li in 0..sk.lines.len() {
                let kl = self.line(li);
                let mut acc = Complex::ZERO;
                for l in 0..kl.rank() {
                    acc += kl.a[l][obase] * kl.b[l][otop];
                }
                v *= acc;
            }
            return vec![v];
        }
        // the propagator between the base and the top as a block (its
        // row the state at the top), the lines as numbers
        let (d0, da) = (sk.dim(0), sk.out_dim());
        let mut g = vec![Complex::ZERO; d0 * d0];
        for q in 0..k0.rank() {
            for mu in 0..d0 {
                for nu in 0..d0 {
                    g[mu * d0 + nu] += k0.b[q][otop * d0 + mu] * k0.a[q][obase * d0 + nu];
                }
            }
        }
        let mut s = Complex::ONE;
        for li in 0..sk.lines.len() {
            let kl = self.line(li);
            let mut acc = Complex::ZERO;
            for l in 0..kl.rank() {
                acc += kl.a[l][obase] * kl.b[l][otop];
            }
            s *= acc;
        }
        // the operator of the base and the closing one around the block
        let mut block = vec![Complex::ZERO; da * da];
        for nu_t in 0..da {
            for alpha in 0..da {
                let mut acc = Complex::ZERO;
                for mu in 0..d0 {
                    for nu in 0..d0 {
                        acc += sk.ops[1].get(nu_t, mu) * g[mu * d0 + nu] * sk.ops[0].get(nu, alpha);
                    }
                }
                block[nu_t * da + alpha] = acc * s;
            }
        }
        block
    }

    /// Level 0: the base with its operator, the left factor of its
    /// propagator and those of the bath lines starting there.
    fn base(&self) -> Level {
        let sk = self.sk;
        let ids0 = self.open(0);
        let radix0: Vec<usize> = ids0.iter().map(|&li| self.line(li).rank()).collect();
        let k0 = self.prop(0);
        let ntup0: usize = radix0.iter().product();
        let obase = self.xo[0][self.origin_at(0).unwrap_or(0)];
        // the states of the first propagator and of the output sector
        let (d0, da) = (sk.dim(0), sk.out_dim());
        debug_assert_eq!((sk.ops[0].nrows(), sk.ops[0].ncols()), (d0, da));
        let mut data0 = vec![Complex::ZERO; ntup0 * k0.rank() * da];
        let mut v = vec![Complex::ZERO; da];
        for t in 0..ntup0 {
            let vals = decode(t, &radix0);
            for q in 0..k0.rank() {
                for alpha in 0..da {
                    let mut acc = Complex::ZERO;
                    for nu in 0..d0 {
                        acc += k0.a[q][obase * d0 + nu] * sk.ops[0].get(nu, alpha);
                    }
                    v[alpha] = acc;
                }
                for (slot, &li) in ids0.iter().enumerate() {
                    let l = self.line(li).a[vals[slot]][obase];
                    for alpha in 0..da {
                        v[alpha] *= l;
                    }
                }
                data0[(t * k0.rank() + q) * da..(t * k0.rank() + q + 1) * da].copy_from_slice(&v);
            }
        }
        Level {
            ids: ids0,
            radix: radix0,
            ntup: ntup0,
            rp: k0.rank(),
            np: 1,
            ds: 0,
            da,
            data: data0,
        }
    }

    /// The level of the pinned vertex `v_p` of a loop, the point
    /// `xpin` of the block `pb`: reached from the level of `v_{p-1}`,
    /// integrated up to the pin (over its whole block when it lies in
    /// an earlier one), or straight from the base when the first
    /// stretch has no internal vertex (`p == 1`). The bath lines open
    /// across the pin keep their indices (none ends there: the lines
    /// of a loop join internal vertices). The level sits on one point,
    /// carries no propagator index and keeps the index of the
    /// propagator toward the pin open: it closes at the pin with its
    /// right factor ([`Cut::depart`]).
    fn land(&self, prev: &Level, p: usize) -> Level {
        let pb = self.pin.expect("a loop").1;
        // the pin: the point `xpin` of the entry block `pb`
        let xpin = self.xpin;
        let kk = self.prop(p - 1);
        debug_assert!(
            prev.ids.iter().all(|&li| {
                let (s, e, _) = self.sk.lines[li];
                s.max(e) != p
            }),
            "a bath line ends at the pinned vertex"
        );
        if p == 1 {
            return Level {
                ids: prev.ids.clone(),
                radix: prev.radix.clone(),
                ntup: prev.ntup,
                rp: prev.rp,
                np: 1,
                ds: 0,
                da: prev.da,
                data: prev.data.clone(),
            };
        }
        // J[q][t]: the level of `v_{p-1}` integrated up to the pin
        let da = prev.da;
        let np = self.xo[pb].len();
        let (j, _) = integrate(
            self.w,
            prev,
            &self.xo[self.blocks[p - 1]],
            self.blocks[p - 1],
            pb,
            &self.xo[pb],
            kk,
            self.origin_at(self.blocks[p - 1]),
            self.segs[self.blocks[p - 1]] == Seg::I,
        );
        let rp = kk.rank();
        let mut data = vec![Complex::ZERO; prev.ntup * rp * da];
        for q in 0..rp {
            for t in 0..prev.ntup {
                let from = (q * prev.ntup + t) * np * da + xpin * da;
                let to = (t * rp + q) * da;
                data[to..to + da].copy_from_slice(&j[from..from + da]);
            }
        }
        Level {
            ids: prev.ids.clone(),
            radix: prev.radix.clone(),
            ntup: prev.ntup,
            rp,
            np: 1,
            ds: 0,
            da,
            data,
        }
    }

    /// The level the pinned vertex `v_p` of a loop is reached with
    /// ([`Self::land`]) on every point of its block: the integral of
    /// [`Self::land`] before the pin is read, not closed on the pin. For
    /// the entries of a column ([`green_entry_column`]), which read it at
    /// their pin ([`PinColumn::at`]).
    fn land_column(&self, prev: &Level, p: usize) -> PinColumn {
        let pb = self.pin.expect("a loop").1;
        if p == 1 {
            // the base is no integration vertex: the level of the pin is
            // the base level wherever the pin lies
            return PinColumn::Point(Level {
                ids: prev.ids.clone(),
                radix: prev.radix.clone(),
                ntup: prev.ntup,
                rp: prev.rp,
                np: 1,
                ds: 0,
                da: prev.da,
                data: prev.data.clone(),
            });
        }
        let kk = self.prop(p - 1);
        let np = self.xo[pb].len();
        let (data, _) = integrate(
            self.w,
            prev,
            &self.xo[self.blocks[p - 1]],
            self.blocks[p - 1],
            pb,
            &self.xo[pb],
            kk,
            self.origin_at(self.blocks[p - 1]),
            self.segs[self.blocks[p - 1]] == Seg::I,
        );
        PinColumn::Integral {
            ids: prev.ids.clone(),
            radix: prev.radix.clone(),
            ntup: prev.ntup,
            rp: kk.rank(),
            da: prev.da,
            np,
            data,
        }
    }

    /// The level the pinned vertex `v_p` of a loop leaves toward its
    /// second stretch: the propagator toward the pin closes there with
    /// its right factor through the operator of the pin (read at the
    /// pin, the point `xpin` of the block `pb`), and the propagator out
    /// of it opens with its left factor at the pin read as the first
    /// point of the block `pb + 1` (its origin when it is a window). A
    /// base level for the second stretch.
    ///
    /// With one state in the sectors at the pin the products run in the
    /// order of the scalar evaluator: the propagator toward the pin
    /// closes (its index summed), then follow the operator of the pin
    /// and the left factor of the propagator out of it.
    fn depart(&self, prev: &Level, p: usize) -> Level {
        let pb = self.pin.expect("a loop").1;
        let opin = self.xo[pb][self.xpin];
        let opout = self.xo[pb + 1][self.origin_at(pb + 1).unwrap_or(0)];
        let kin = self.prop(p - 1);
        let kout = self.prop(p);
        let da = prev.da;
        // the states of the sector in front of the pin (those of the
        // propagator toward it) and of the sector behind it
        let (d_in, d_out) = (self.sk.dim(p - 1), self.sk.dim(p));
        let op = &self.sk.ops[p];
        debug_assert_eq!((op.nrows(), op.ncols()), (d_out, d_in));
        debug_assert_eq!(prev.ds, 0);
        let rp = kout.rank();
        let mut data = vec![Complex::ZERO; prev.ntup * rp * da];
        if d_in == 1 && d_out == 1 && da == 1 {
            for t in 0..prev.ntup {
                let mut acc = Complex::ZERO;
                for q in 0..prev.rp {
                    acc += kin.b[q][opin] * prev.data[t * prev.rp + q];
                }
                let l = op.get(0, 0);
                for q in 0..rp {
                    data[t * rp + q] = l * kout.a[q][opout] * acc;
                }
            }
        } else {
            // c_in[q][nu] = sum_mu op[nu, mu] b_in[q][mu]: the operator
            // of the pin applied to the right factor of the propagator
            // toward it
            let mut c_in = vec![Complex::ZERO; prev.rp * d_out];
            for q in 0..prev.rp {
                for nu in 0..d_out {
                    let mut acc = Complex::ZERO;
                    for mu in 0..d_in {
                        acc += op.get(nu, mu) * kin.b[q][opin * d_in + mu];
                    }
                    c_in[q * d_out + nu] = acc;
                }
            }
            for t in 0..prev.ntup {
                for q2 in 0..rp {
                    for alpha in 0..da {
                        let mut acc = Complex::ZERO;
                        for q in 0..prev.rp {
                            let mut m = Complex::ZERO;
                            for nu in 0..d_out {
                                m += kout.a[q2][opout * d_out + nu] * c_in[q * d_out + nu];
                            }
                            acc += m * prev.data[(t * prev.rp + q) * da + alpha];
                        }
                        data[(t * rp + q2) * da + alpha] = acc;
                    }
                }
            }
        }
        Level {
            ids: prev.ids.clone(),
            radix: prev.radix.clone(),
            ntup: prev.ntup,
            rp,
            np: 1,
            ds: 0,
            da,
            data,
        }
    }

    /// The ordered integral of a loop whose second stretch has no
    /// internal vertex (`p == n - 1`): the pin is followed by the top
    /// at once and the propagator out of the pin closes there with its
    /// right factor. No bath line is open by then. The closing vertex
    /// carries the identity on the sector the loop started from: the
    /// trace.
    fn arrive(&self, prev: &Level, p: usize) -> Complex {
        assert!(prev.ids.is_empty(), "a bath line is open behind the pin");
        let n = self.sk.gs.len();
        let blk = self.blocks[n];
        let otop = self.xo[blk][self.xtop];
        let kk = self.prop(p);
        // the states of the last propagator and of the closing sector
        let (db, da) = (self.sk.dim(p), prev.da);
        debug_assert_eq!(prev.ds, 0);
        let mut out = vec![Complex::ZERO; db * da];
        for q in 0..kk.rank() {
            for t in 0..prev.ntup {
                for mu in 0..db {
                    let b = kk.b[q][otop * db + mu];
                    for alpha in 0..da {
                        out[mu * da + alpha] += b * prev.data[(t * prev.rp + q) * da + alpha];
                    }
                }
            }
        }
        let op = &self.sk.ops[n];
        debug_assert_eq!((op.nrows(), op.ncols()), (da, db));
        let mut value = Complex::ZERO;
        for alpha in 0..da {
            for mu in 0..db {
                value += op.get(alpha, mu) * out[mu * da + alpha];
            }
        }
        value
    }
}

/// The ordered integral (grid units, no phase, no measure) of one
/// block assignment of the internal vertices: the block of the output
/// sector, its row the state at the top, its column the state at the
/// base.
fn chain_cut(cut: &Cut) -> Vec<Complex> {
    let sk = cut.sk;
    let n = sk.gs.len();
    let nint = n - 1;
    let mut cur = cut.base();
    for k in 1..=nint {
        cur = cut.step(&cur, k);
    }
    cut.finish(&cur, nint)
}

/// The level the pinned vertex of a loop is reached with, on every point
/// of its block ([`Cut::land_column`]): what the entries of a column
/// ([`green_entry_column`]) read the level of the pin from, the stretch
/// before the pin being the same for all of them.
enum PinColumn {
    /// The base level, when the pin is the first vertex behind the base:
    /// the same at every point of the block.
    Point(Level),
    /// The integral up to every point of the block of the pin, the `j` of
    /// `integrate`: `data[((q * ntup + t) * np + x) * da + alpha]`.
    Integral {
        ids: Vec<usize>,
        radix: Vec<usize>,
        ntup: usize,
        rp: usize,
        da: usize,
        np: usize,
        data: Vec<Complex>,
    },
}

impl PinColumn {
    /// The level of the pin at its point `xpin`: what [`Cut::land`] gives
    /// for a pin there.
    fn at(&self, xpin: usize) -> Level {
        match self {
            PinColumn::Point(level) => Level {
                ids: level.ids.clone(),
                radix: level.radix.clone(),
                ntup: level.ntup,
                rp: level.rp,
                np: 1,
                ds: 0,
                da: level.da,
                data: level.data.clone(),
            },
            PinColumn::Integral {
                ids,
                radix,
                ntup,
                rp,
                da,
                np,
                data,
            } => {
                let mut out = vec![Complex::ZERO; ntup * rp * da];
                for q in 0..*rp {
                    for t in 0..*ntup {
                        let from = (q * ntup + t) * np * da + xpin * da;
                        let to = (t * rp + q) * da;
                        out[to..to + da].copy_from_slice(&data[from..from + da]);
                    }
                }
                Level {
                    ids: ids.clone(),
                    radix: radix.clone(),
                    ntup: *ntup,
                    rp: *rp,
                    np: 1,
                    ds: 0,
                    da: *da,
                    data: out,
                }
            }
        }
    }
}

/// [`chain_cut`] for a Green's function loop: the first stretch of
/// the chain runs from the base to the pinned vertex `v_p`, the second
/// one from the pin to the top. The loop closes in the sector it
/// started from: the trace of its block.
fn loop_cut(cut: &Cut) -> Complex {
    let cur = loop_to_pin(cut);
    loop_from_pin(cut, &cur)
}

/// [`loop_cut`] up to the pinned vertex `v_p`: the level the pin is
/// reached with ([`Cut::land`]).
fn loop_to_pin(cut: &Cut) -> Level {
    let p = cut.pin.expect("a loop").0;
    let mut cur = cut.base();
    for k in 1..p {
        cur = cut.step(&cur, k);
    }
    cut.land(&cur, p)
}

/// [`loop_to_pin`] with the level of the pin on every point of its
/// block ([`Cut::land_column`]).
fn loop_to_pin_column(cut: &Cut) -> PinColumn {
    let p = cut.pin.expect("a loop").0;
    let mut cur = cut.base();
    for k in 1..p {
        cur = cut.step(&cur, k);
    }
    cut.land_column(&cur, p)
}

/// [`loop_cut`] from the level the pinned vertex `v_p` is reached with
/// ([`loop_to_pin`], or a point of a [`PinColumn`]): the second stretch
/// and the closing.
fn loop_from_pin(cut: &Cut, cur: &Level) -> Complex {
    let sk = cut.sk;
    let n = sk.gs.len();
    let p = cut.pin.expect("a loop").0;
    let mut cur = cut.depart(cur, p);
    if p == n - 1 {
        return cut.arrive(&cur, p);
    }
    for k in p + 1..n {
        cur = cut.step(&cur, k);
    }
    let block = cut.finish(&cur, n - 1);
    let d = sk.out_dim();
    (0..d).fold(Complex::ZERO, |s, alpha| s + block[alpha * d + alpha])
}

/// The cuts of one entry of a Green's function loop with what `eval`
/// takes on each: the context of [`Cut`] on every placement of the
/// integrated vertices, the ones before the pinned vertex `v_p` in the
/// blocks up to `pb` and the ones behind it in the later ones, in the
/// order of the reference recursion. `sk` is the loop, `arc` its entry
/// arc and `w` its weights, `xtop` the index of the output point in the
/// last block, `xpin` the index of the pin in the block `pb` and
/// `origins` the windows of the blocks ([`Cut::origins`]); `only` keeps
/// the cuts of one label.
#[allow(clippy::too_many_arguments)]
fn loop_evals<T>(
    sk: &Chain,
    p: usize,
    ks: &Kernels,
    arc: &Arc,
    pb: usize,
    w: &Weights,
    only: Option<&[usize]>,
    xtop: usize,
    xpin: usize,
    origins: Vec<Option<usize>>,
    eval: impl Fn(&Cut, &[usize]) -> T,
) -> Vec<(Vec<usize>, T)> {
    let n = sk.gs.len();
    let nseg = arc.n_blocks();
    let kb: Vec<usize> = arc.sub_arc_blocks(&ks.arc);
    let windows = with_squares(ks, sk, arc, &kb, &origins, true);
    let ks = windows.as_ref();
    let xo: Vec<Vec<usize>> = (0..nseg)
        .map(|b| {
            (arc.seg_start[b]..=arc.seg_end[b])
                .map(|f| arc.offset_in(b, f, &ks.arc, kb[b]))
                .collect()
        })
        .collect();
    let segs: Vec<Seg> = (0..nseg).map(|b| arc.pts[arc.seg_start[b]].seg).collect();
    let mut out = Vec::new();
    // the integrated vertices before the pin lie in the blocks up to
    // `pb`, the ones behind it in the later ones
    for idx_a in assignments(p - 1, pb + 1) {
        for idx_b in assignments(n - 1 - p, nseg - 1 - pb) {
            let mut cut = vec![0usize; nseg];
            for &b in &idx_a {
                cut[b] += 1;
            }
            for &b in &idx_b {
                cut[pb + 1 + b] += 1;
            }
            if only.is_some_and(|c| c != cut) {
                continue;
            }
            let mut blocks = vec![0usize; n + 1];
            blocks[n] = nseg - 1;
            // the pin: the last point of the block `pb` to the first
            // stretch, the first one of `pb + 1` to the second
            blocks[p] = pb;
            blocks[1..p].copy_from_slice(&idx_a);
            for (k, &b) in (p + 1..n).zip(&idx_b) {
                blocks[k] = pb + 1 + b;
            }
            let ctx = Cut {
                sk,
                ks,
                w,
                blocks,
                kb: kb.clone(),
                xo: xo.clone(),
                pin: Some((p, pb)),
                xtop,
                xpin,
                origins: origins.clone(),
                segs: segs.clone(),
            };
            let value = eval(&ctx, &cut);
            out.push((cut, value));
        }
    }
    out
}

/// One entry of a Green's function loop, cut by cut: the block counts
/// of every block and the ordered integral (grid units, no phase, no
/// measure), the cuts in the order of the reference recursion (the
/// arguments are those of [`loop_evals`]). `pins` gives, cut by cut in
/// that order, the level of the pin of every cut on every point of its
/// block ([`loop_columns`]): a cut with one starts at the pin of the
/// entry ([`loop_from_pin`]) instead of running its first stretch.
#[allow(clippy::too_many_arguments)]
fn loop_cuts(
    sk: &Chain,
    p: usize,
    ks: &Kernels,
    arc: &Arc,
    pb: usize,
    w: &Weights,
    only: Option<&[usize]>,
    xtop: usize,
    xpin: usize,
    origins: Vec<Option<usize>>,
    pins: Option<&[(Vec<usize>, PinColumn)]>,
) -> Vec<(Vec<usize>, Complex)> {
    loop_evals(
        sk,
        p,
        ks,
        arc,
        pb,
        w,
        only,
        xtop,
        xpin,
        origins,
        |ctx, cut| {
            let column = pins.and_then(|cols| cols.iter().find(|(c, _)| c.as_slice() == cut));
            match column {
                Some((_, c)) => loop_from_pin(ctx, &c.at(xpin)),
                None => loop_cut(ctx),
            }
        },
    )
}

/// [`loop_cuts`] up to the pin of every cut ([`loop_to_pin_column`]),
/// cut by cut in the order of [`loop_cuts`]: the column of the entries
/// of a loop ([`green_entry_column`]).
#[allow(clippy::too_many_arguments)]
fn loop_columns(
    sk: &Chain,
    p: usize,
    ks: &Kernels,
    arc: &Arc,
    pb: usize,
    w: &Weights,
    xtop: usize,
    xpin: usize,
    origins: Vec<Option<usize>>,
) -> Vec<(Vec<usize>, PinColumn)> {
    loop_evals(
        sk,
        p,
        ks,
        arc,
        pb,
        w,
        None,
        xtop,
        xpin,
        origins,
        |ctx, _| loop_to_pin_column(ctx),
    )
}

/// `ks` with the pair of every window of `arc` with itself refitted on
/// its whole square ([`Kernels::with_square`]): the fixed point of the
/// chain that a window holds is read from both sides. `origins` is the
/// window of every block of `arc` ([`Cut::origins`]) and `kb` the
/// fitted block every entry-arc block restricts; `self` when the arc
/// has no window on the real axis.
fn with_squares<'a>(
    ks: &'a Kernels,
    sk: &Chain,
    arc: &Arc,
    kb: &[usize],
    origins: &[Option<usize>],
    loops: bool,
) -> std::borrow::Cow<'a, Kernels> {
    origins
        .iter()
        .enumerate()
        .filter_map(|(b, &o)| o.map(|_| b))
        .fold(std::borrow::Cow::Borrowed(ks), |windows, b| {
            let next = windows.as_ref().with_square(sk, arc, b, kb[b], loops);
            std::borrow::Cow::Owned(next)
        })
}

/// One cut of a self-energy skeleton with its value: the block counts
/// `(nl, ni, nr)` of the internal vertices and the block of the
/// ordered integral (grid units, no phase, no measure), its row the
/// state at the top, its column the state at the base.
pub(crate) struct BlockCut {
    pub(crate) cut: [usize; 3],
    pub(crate) value: Vec<Complex>,
}

/// The cuts of the arc of one output entry of the skeleton, with what
/// `eval` takes on each: the contexts of [`Cut`] on every block
/// assignment of the internal vertices (`only` keeps a single one).
/// `xtop` is the index of the output point in the last block of `arc`
/// and `origins` the windows of the arc ([`Cut::origins`], see
/// [`entry_blocks`]).
fn cut_evals<T>(
    sk: &Chain,
    ks: &Kernels,
    arc: &Arc,
    w: &Weights,
    only: Option<[usize; 3]>,
    xtop: usize,
    origins: Vec<Option<usize>>,
    eval: impl Fn(&Cut) -> T,
) -> Vec<([usize; 3], T)> {
    let n = sk.gs.len();
    let nseg = arc.n_blocks();
    let mut out = Vec::new();
    // the fitted block every entry-arc block restricts, and the offsets
    // of the points of every block into it
    let kb: Vec<usize> = arc.sub_arc_blocks(&ks.arc);
    let windows = with_squares(ks, sk, arc, &kb, &origins, false);
    let ks = windows.as_ref();
    let xo: Vec<Vec<usize>> = (0..nseg)
        .map(|b| {
            (arc.seg_start[b]..=arc.seg_end[b])
                .map(|f| arc.offset_in(b, f, &ks.arc, kb[b]))
                .collect()
        })
        .collect();
    let segs: Vec<Seg> = (0..arc.n_blocks())
        .map(|b| arc.pts[arc.seg_start[b]].seg)
        .collect();
    if n == 1 {
        if only.is_some_and(|c| c != [0; 3]) {
            return out;
        }
        // order 1: no internal vertex
        let cut = Cut {
            sk,
            ks,
            w,
            blocks: vec![0, nseg - 1],
            kb,
            xo,
            pin: None,
            xtop,
            xpin: 0,
            origins,
            segs,
        };
        out.push(([0; 3], eval(&cut)));
        return out;
    }
    for idx in assignments(n - 1, nseg) {
        let cut_id = cut_of(&idx);
        if only.is_some_and(|c| c != cut_id) {
            continue;
        }
        let mut blocks = vec![0usize; n + 1];
        blocks[n] = nseg - 1;
        blocks[1..n].copy_from_slice(&idx);
        let cut = Cut {
            sk,
            ks,
            w,
            blocks,
            kb: kb.clone(),
            xo: xo.clone(),
            pin: None,
            xtop,
            xpin: 0,
            origins: origins.clone(),
            segs: segs.clone(),
        };
        out.push((cut_id, eval(&cut)));
    }
    out
}

/// The direct arc of one output entry of the skeleton, cut by cut:
/// the ordered integral of every cut ([`chain_cut`]; the order 1 is
/// taken directly at the output point).
fn cuts(
    sk: &Chain,
    ks: &Kernels,
    arc: &Arc,
    w: &Weights,
    only: Option<[usize; 3]>,
    xtop: usize,
    origins: Vec<Option<usize>>,
) -> Vec<BlockCut> {
    let order1 = sk.gs.len() == 1;
    cut_evals(sk, ks, arc, w, only, xtop, origins, |c| {
        if order1 { c.direct(xtop) } else { chain_cut(c) }
    })
    .into_iter()
    .map(|(cut, value)| BlockCut { cut, value })
    .collect()
}

/// [`cuts`] for a column of output points: the value of every cut at
/// each point of the last block of `arc` ([`Cut::column`]), the cuts
/// in the same order.
fn cuts_column(
    sk: &Chain,
    ks: &Kernels,
    arc: &Arc,
    w: &Weights,
    origins: Vec<Option<usize>>,
) -> Vec<([usize; 3], Vec<Vec<Complex>>)> {
    cut_evals(sk, ks, arc, w, None, 0, origins, |c| c.column())
}

/// One output entry of a self-energy skeleton, cut by cut: `which` is
/// `"ret"`, `"les"` or `"lmix"`, with the arguments of the accessors
/// (`n` and `j` for ret, `j` and `n` for les, `n` and `m` for lmix)
/// and the statistics sign `xi` of the output sector; `cache` holds
/// the integration weights of the time steps of the solver. The value
/// of a cut is its block in the output sector ([`BlockCut`]).
#[allow(clippy::too_many_arguments)]
pub(crate) fn entry_blocks(
    sk: &Chain,
    ks: &Kernels,
    which: &str,
    n: i64,
    j: i64,
    ntau: i64,
    xi: f64,
    cache: &mut WeightCache,
    integ: &Integrator,
) -> Vec<BlockCut> {
    let (h, dtau) = cache.steps();
    // The start-up stencils of a block read `k + 1` points from its
    // start. A block of fewer points cannot carry them. The steps
    // `tstp < k` lie in the start window: the propagators and the bath
    // are known on `0..=k` there, as the two-time kernels take them,
    // and the real-axis blocks of the entry arc lie on that window: the
    // retarded entry and the lesser block behind the base are windows
    // with the base as their origin (the retarded top is read inside
    // its window), the other blocks are lengthened to the end of the
    // window and the entry is read inside them. Beyond the start
    // window: a
    // last block shorter than `k + 1` points is lengthened to `k + 1`
    // points where the axis goes on past the entry (the lesser and the
    // mixed component) and the entry is read inside it, as the
    // two-time kernels do; a short retarded block is read as the
    // difference of two integrals from a point `k` steps below the top
    // (a window around the block). The order 1 has no internal vertex
    // and keeps its plain arc.
    let nk = integ.k as i64;
    let (arc, xtop, origin) = if sk.gs.len() == 1 {
        let arc = arc_of(which, n, j, ntau);
        let xtop = arc.n_points(arc.n_blocks() - 1) - 1;
        (arc, xtop, None)
    } else if n < nk {
        let origin = Some((0usize, (nk - n) as usize));
        match which {
            "ret" => (
                Arc::build(vec![(Seg::R, 0, nk)]),
                n as usize,
                Some((0usize, j as usize)),
            ),
            "les" => (
                Arc::build(vec![(Seg::L, nk, 0), (Seg::I, 0, ntau), (Seg::R, 0, nk)]),
                j as usize,
                origin,
            ),
            _ => (
                Arc::build(vec![
                    (Seg::L, nk, 0),
                    (Seg::I, 0, if j < nk { nk.min(ntau) } else { j }),
                ]),
                j as usize,
                origin,
            ),
        }
    } else if which == "les" && j < nk {
        (Arc::les(n, nk, ntau), j as usize, None)
    } else if which == "lmix" && j < nk {
        (Arc::lmix(n, nk.min(ntau)), j as usize, None)
    } else if which == "ret" && n - j < nk {
        // the window ends at the top: the base sits `k - lag` points into it
        (
            Arc::ret(n, n - nk),
            nk as usize,
            Some((0usize, (nk - (n - j)) as usize)),
        )
    } else {
        let arc = arc_of(which, n, j, ntau);
        let xtop = arc.n_points(arc.n_blocks() - 1) - 1;
        (arc, xtop, None)
    };
    let w = cache.weights(&arc, integ);
    let mut origins = vec![None; arc.n_blocks()];
    if let Some((b, o)) = origin {
        origins[b] = Some(o);
    }
    cuts(sk, ks, &arc, &w, None, xtop, origins)
        .into_iter()
        .map(|c| {
            // assembled as the reference recursion assembles a scalar
            // cut ([`assemble`]): the left-mixing component takes the
            // adjoint of the block, conjugated
            let f = cut_factor(sk, c.cut, h, dtau);
            let d = sk.out_dim();
            let value = if which == "lmix" {
                (0..d * d)
                    .map(|e| {
                        let (r, col) = (e / d, e % d);
                        -Complex::new(xi, 0.0) * (f * c.value[col * d + r]).conj()
                    })
                    .collect()
            } else {
                c.value.iter().map(|v| f * *v).collect()
            };
            BlockCut { cut: c.cut, value }
        })
        .collect()
}

/// One cut of a column of output entries of a self-energy skeleton:
/// the block counts of the internal vertices and the block of the
/// ordered integral (grid units, no phase, no measure) at every output
/// point of the column.
pub(crate) struct BlockColumn {
    #[cfg(test)]
    pub(crate) cut: [usize; 3],
    pub(crate) values: Vec<Vec<Complex>>,
}

/// The first entry `j` of the column of the left-mixing component
/// (the entries are `j = ntau - mm`): the entries whose imaginary
/// block `0..=j` is so short that the interpolation window of the
/// start-up rows of [`integrate`] is clamped at its end stay out (the
/// clamp `j - k` binds up to `j < k + (k - 1 - k / 2)`, in the start
/// window as well): their arc is not that of the column.
pub(crate) fn column_start(k: usize, ntau: usize) -> usize {
    (k + (k - 1 - k / 2)).min(ntau + 1)
}

/// [`entry_blocks`] for a column of entries of a self-energy skeleton
/// at the step `n`: the lesser component (`which = "les"`, the entries
/// `j = 0..=n`) or the left-mixing one (`"lmix"`, `j = 0..=ntau`; the
/// entries before [`column_start`] take their own arc in
/// [`add_skeletons`]). The arcs of
/// the entries of a column differ in the extent of their last block
/// only, and the ordered integrals of a cut up to a point of that
/// block do not depend on its extent: every cut is evaluated once, on
/// the arc of the longest entry ([`Cut::column`]), and closed at each
/// output point. The rules of [`entry_blocks`] for the steps of the
/// start window are kept (the window of the base; the order 1 keeps
/// its plain arc). The value of a cut is its block in the output
/// sector at every output point ([`BlockColumn`]).
#[allow(clippy::too_many_arguments)]
pub(crate) fn entry_column(
    sk: &Chain,
    ks: &Kernels,
    which: &str,
    n: i64,
    ntau: i64,
    xi: f64,
    cache: &mut WeightCache,
    integ: &Integrator,
) -> Vec<BlockColumn> {
    let (h, dtau) = cache.steps();
    let nk = integ.k as usize;
    let order1 = sk.gs.len() == 1;
    // a step of the start window (beyond the order 1): the base behind
    // it sits in the window `0..=k`
    let window = n < nk as i64 && !order1;
    let (arc, mut origins) = match (which, window) {
        ("les", true) => (
            Arc::build(vec![
                (Seg::L, nk as i64, 0),
                (Seg::I, 0, ntau),
                (Seg::R, 0, nk as i64),
            ]),
            vec![None; 3],
        ),
        ("les", false) => (Arc::les(n, n, ntau), vec![None; 3]),
        ("lmix", true) => (
            Arc::build(vec![(Seg::L, nk as i64, 0), (Seg::I, 0, ntau)]),
            vec![None; 2],
        ),
        ("lmix", false) => (Arc::lmix(n, ntau), vec![None; 2]),
        _ => unreachable!("unknown component"),
    };
    if window {
        origins[0] = Some((nk as i64 - n) as usize);
    }
    let w = cache.weights(&arc, integ);
    let d = sk.out_dim();
    cuts_column(sk, ks, &arc, &w, origins)
        .into_iter()
        .map(|(cut, values)| {
            // assembled as the reference recursion assembles a scalar
            // cut ([`assemble`]): the left-mixing component takes the
            // adjoint of the block, conjugated
            let f = cut_factor(sk, cut, h, dtau);
            let values = if which == "lmix" {
                values
                    .into_iter()
                    .map(|v| {
                        (0..d * d)
                            .map(|e| {
                                let (r, col) = (e / d, e % d);
                                -Complex::new(xi, 0.0) * (f * v[col * d + r]).conj()
                            })
                            .collect()
                    })
                    .collect()
            } else {
                values
                    .into_iter()
                    .map(|v| v.iter().map(|x| f * *x).collect())
                    .collect()
            };
            BlockColumn {
                #[cfg(test)]
                cut,
                values,
            }
        })
        .collect()
}

/// [`entry_blocks`] for a skeleton in scalar blocks (every sector one
/// state): the number of each cut.
#[cfg(test)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn entry_cuts(
    sk: &Chain,
    ks: &Kernels,
    which: &str,
    n: i64,
    j: i64,
    ntau: i64,
    xi: f64,
    cache: &mut WeightCache,
    integ: &Integrator,
) -> Vec<CutValue> {
    assert!(
        sk.is_scalar(),
        "the entry of a skeleton in blocks is a block: `entry_blocks`"
    );
    entry_blocks(sk, ks, which, n, j, ntau, xi, cache, integ)
        .into_iter()
        .map(|c| CutValue {
            cut: c.cut,
            value: c.value[0],
        })
        .collect()
}

/// The entry arc of a Green's function loop: `which` is `"gtr"`,
/// `"les"` or `"lmix"` with the arguments of [`green_arc`] (`n` and
/// `j`, the latter the Matsubara point for lmix), `nk` the order of the
/// integrator: the arc, the block its first stretch ends in, the index
/// of the output point in the last block, the index of the pinned
/// vertex in the block of the first stretch and the windows of the
/// blocks.
fn green_entry_arc(
    sk: &Chain,
    which: &str,
    n: i64,
    j: i64,
    ntau: i64,
    nk: i64,
) -> (Arc, usize, usize, usize, Vec<Option<usize>>) {
    // A block of fewer than `k + 1` points cannot carry the start-up
    // stencils of its first rows ([`entry_cuts`]). The entry arc of a
    // loop (`green_arc`) then gets. On the real axis: a last block
    // lengthened past the top where the axis goes on (`gtr`: `R(0..=j)`)
    // and the top read inside it; the block of the pin lengthened past
    // the pin (`les`: `R(0..=j)`); a short block that ends where the
    // data end read as a window on `k + 1` points ending there, with
    // the fixed point of the chain as its origin (the base of `gtr` in
    // `R(j..=n)`, the pin behind the cut of `les` in `R(j..=n)`). On
    // the imaginary axis: `k + 1` points for the levels, a tail past
    // the pin (`lmix`: `I(0..=m)`) or a window before `beta` (`lmix`:
    // `I(m..=beta)`, its origin the pin), the start-up rows being
    // integrated on the fine sub-grid ([`integrate`]). The steps
    // `tstp < k` lie in the start window, where the propagators and the
    // bath are known on `0..=k`: a loop with an integrated vertex then
    // takes its real-axis blocks on that window, as the self-energy
    // does ([`entry_cuts`]): the block behind the base a window with
    // the base as its origin (`les`, `lmix`: `L(k..=0)`), the first
    // stretch of `gtr` a window with the base as its origin and the pin
    // inside it (`R(0..=k)`), the block behind the pin of `gtr` a
    // window with the pin as its origin (`L(k..=0)`), the last block of
    // `les` a window with the pin as its origin and the top inside it
    // (`R(0..=k)`), the other blocks lengthened to the end of the
    // window and read inside them. A loop without an integrated vertex
    // keeps its plain arc.
    let lag = n - j;
    // a loop with integrated vertices at a step of the start window
    let start = n < nk && sk.gs.len() > 2;
    let mut origins = [None, None, None, None];
    let (arc, pb, xtop, xpin) = match which {
        "gtr" => {
            if start {
                origins[1] = Some((nk - n) as usize);
            }
            let (b0, xpin) = if n >= nk && lag < nk {
                origins[0] = Some((nk - lag) as usize);
                (n - nk, nk as usize)
            } else if start {
                origins[0] = Some(j as usize);
                (0, n as usize)
            } else {
                (j, (n - j) as usize)
            };
            let (b3, xtop) = if j < nk {
                (if start { nk } else { nk.min(n) }, j as usize)
            } else {
                (j, j as usize)
            };
            // the first stretch of a step of the start window: the
            // window `0..=k` of the kernels, the base its origin and
            // the pin inside it
            let arc = Arc::build(vec![
                (Seg::R, b0, if start { nk } else { n }),
                (Seg::L, if start { nk } else { n }, 0),
                (Seg::I, 0, ntau),
                (Seg::R, 0, b3),
            ]);
            (arc, 0usize, xtop, xpin)
        }
        "les" => {
            // the block of the pin is lengthened past the pin
            let (b2, xpin) = if j < nk {
                (if start { nk } else { nk.min(n) }, j as usize)
            } else {
                (j, j as usize)
            };
            let (last, xtop) = if n >= nk && lag < nk {
                origins[3] = Some((nk - lag) as usize);
                ((n - nk, n), nk as usize)
            } else if start {
                origins[0] = Some((nk - n) as usize);
                origins[3] = Some(j as usize);
                ((0, nk), n as usize)
            } else {
                ((j, n), (n - j) as usize)
            };
            let arc = Arc::build(vec![
                (Seg::L, if start { nk } else { n }, 0),
                (Seg::I, 0, ntau),
                (Seg::R, 0, b2),
                (Seg::R, last.0, last.1),
            ]);
            (arc, 2usize, xtop, xpin)
        }
        _ => {
            let (b1, xpin) = if j < nk {
                (nk.min(ntau), j as usize)
            } else {
                (j, j as usize)
            };
            let b2 = if ntau >= nk && ntau - j < nk {
                origins[2] = Some((j - (ntau - nk)) as usize);
                ntau - nk
            } else {
                j
            };
            if start {
                origins[0] = Some((nk - n) as usize);
            }
            let arc = Arc::build(vec![
                (Seg::L, if start { nk } else { n }, 0),
                (Seg::I, 0, b1),
                (Seg::I, b2, ntau),
                (Seg::R, 0, if start { nk } else { n }),
            ]);
            (arc, 1usize, n as usize, xpin)
        }
    };
    (arc, pb, xtop, xpin, origins.to_vec())
}

/// The assembled value of a cut of a Green's function loop: the phase of
/// the loop, the measures of the blocks of the cut and its contour
/// phase ([`cut_phase`]), as the reference recursion assembles it.
fn assemble_loop(sk: &Chain, arc: &Arc, cut: &[usize], raw: Complex, h: f64, dtau: f64) -> Complex {
    let (mut nl, mut ni, mut nr) = (0usize, 0, 0);
    for (b, &c) in cut.iter().enumerate() {
        match arc.pts[arc.seg_start[b]].seg {
            Seg::L => nl += c,
            Seg::I => ni += c,
            Seg::R => nr += c,
        }
    }
    let mut meas = Complex::ONE;
    for _ in 0..nl + nr {
        meas *= Complex::new(h, 0.0);
    }
    for _ in 0..ni {
        meas *= Complex::new(dtau, 0.0);
    }
    sk.phase * meas * cut_phase(nl, ni) * raw
}

/// One output entry of a Green's function loop, cut by cut with its
/// assembled value: `p` the pinned vertex of the loop `sk`, `ks` the
/// kernels of one component of it, the other arguments those of
/// [`green_entry_arc`]; `cache` holds the integration weights of the
/// time steps of the solver. The first stretch of every cut runs on the
/// arc of the entry.
pub(crate) fn green_entry_cuts(
    sk: &Chain,
    p: usize,
    ks: &Kernels,
    which: &str,
    n: i64,
    j: i64,
    ntau: i64,
    cache: &mut WeightCache,
    integ: &Integrator,
) -> Vec<(Vec<usize>, Complex)> {
    let (h, dtau) = cache.steps();
    let (arc, pb, xtop, xpin, origins) = green_entry_arc(sk, which, n, j, ntau, integ.k as i64);
    let w = cache.weights(&arc, integ);
    loop_cuts(sk, p, ks, &arc, pb, &w, None, xtop, xpin, origins, None)
        .into_iter()
        .map(|(cut, raw)| {
            let value = assemble_loop(sk, &arc, &cut, raw, h, dtau);
            (cut, value)
        })
        .collect()
}

/// [`green_entry_cuts`] for every entry of a column of a Green's function
/// loop at the step `n`: the lesser component (`which = "les"`, the
/// entries `j = 0..=n`) or the left-mixing one (`"lmix"`, `j = 0..=ntau`),
/// the cuts of every entry in the order of [`green_entry_cuts`] with the
/// same assembled values. The stretch of a cut before the pinned vertex
/// of the loop does not depend on the output entry: the block of the pin
/// grows from its start, the ordered integrals up to a point of it do
/// not depend on its extent, and the kernels come from the fitted arc.
/// So every cut reaches its pin once, on the arc of the longest entry
/// ([`loop_columns`], [`Cut::land_column`]), and each entry reads the
/// level of the pin at its own pin ([`PinColumn::at`]); the second
/// stretch is that of the entry ([`loop_from_pin`]). The steps of the
/// start window keep their entry by entry evaluation: `None` there. So
/// do the left-mixing entries before [`column_start`], whose start-up
/// rows on the imaginary axis read an interpolation window that the
/// shorter block of the entry would clamp.
pub(crate) fn green_entry_column(
    sk: &Chain,
    p: usize,
    ks: &Kernels,
    which: &str,
    n: i64,
    ntau: i64,
    cache: &mut WeightCache,
    integ: &Integrator,
) -> Option<Vec<Vec<(Vec<usize>, Complex)>>> {
    let nk = integ.k as i64;
    if n < nk {
        return None;
    }
    let pin = match which {
        "les" => 2usize,
        "lmix" => 1usize,
        _ => return None,
    };
    let (h, dtau) = cache.steps();
    // the arc of the longest entry: every cut reaches its pin on it once
    let long = if pin == 2 { n } else { ntau };
    let (col, pb, xtop, xpin, origins) = green_entry_arc(sk, which, n, long, ntau, nk);
    let wc = cache.weights(&col, integ);
    let columns = loop_columns(sk, p, ks, &col, pb, &wc, xtop, xpin, origins);
    let first = if pin == 1 {
        column_start(nk as usize, ntau as usize) as i64
    } else {
        0
    };
    Some(
        (0..=long)
            .map(|j| {
                if j < first {
                    return green_entry_cuts(sk, p, ks, which, n, j, ntau, cache, integ);
                }
                let (arc, pb, xtop, xpin, origins) = green_entry_arc(sk, which, n, j, ntau, nk);
                let w = cache.weights(&arc, integ);
                loop_cuts(
                    sk,
                    p,
                    ks,
                    &arc,
                    pb,
                    &w,
                    None,
                    xtop,
                    xpin,
                    origins,
                    Some(&columns),
                )
                .into_iter()
                .map(|(cut, raw)| {
                    let value = assemble_loop(sk, &arc, &cut, raw, h, dtau);
                    (cut, value)
                })
                .collect()
            })
            .collect(),
    )
}

/// A self-energy skeleton of any order with the sector it contributes
/// to. Every sector of the model may hold several states: the
/// self-energy is then a block on the states of its sector, its row
/// the state at the first argument of the entry, its column the state
/// at the second one.
pub(crate) struct SigmaSkeleton<'a> {
    /// Self-energy sector the skeleton contributes to.
    pub out: usize,
    /// Statistics sign of that sector.
    pub xi: f64,
    /// The chain.
    pub chain: Chain<'a>,
}

impl<'a> SigmaSkeleton<'a> {
    /// The chain of a self-energy skeleton of the general order
    /// (`skeleton::SigmaM`, its propagators taken from `pp_g`).
    pub(crate) fn from_sigma_m(
        d: &super::skeleton::SigmaM<'a>,
        pp_g: &'a [PseudoGreen],
    ) -> SigmaSkeleton<'a> {
        // the operators join their sectors: the columns of the one at
        // `v_k` are the rows of the one at `v_{k-1}`, its rows the
        // states of the propagator `k`; the chain returns to the
        // output sector
        assert!(
            d.ops.windows(2).all(|w| w[1].ncols() == w[0].nrows())
                && d.ops[d.ops.len() - 1].nrows() == d.ops[0].ncols()
                && d.gs
                    .iter()
                    .enumerate()
                    .all(|(k, &s)| pp_g[s].size1 == d.ops[k].nrows()),
            "the operators of the skeleton do not join the sectors of its propagators"
        );
        SigmaSkeleton {
            out: d.out,
            xi: d.sig,
            chain: Chain {
                order: d.order,
                gs: d.gs.iter().map(|&s| &pp_g[s]).collect(),
                lines: d.lines.clone(),
                ops: d.ops.clone(),
                phase: d.prefactor,
            },
        }
    }
}

/// The default number of worker threads of the chain evaluator: a
/// minority of the cores, so that a test binary running its tests in
/// parallel leaves the machine to other work (the evaluations of a
/// process run on at most so many threads at the same time,
/// [`take_threads`]).
const DEFAULT_THREADS: usize = 6;

/// How many threads evaluate chains at the same time in this process,
/// at most: the value of `NQIST_THREADS` (`0` or `1`: the calling
/// thread alone, no thread is started), by default the smaller of
/// [`DEFAULT_THREADS`] and the available parallelism. Read once.
fn thread_budget() -> usize {
    static BUDGET: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *BUDGET.get_or_init(|| {
        let default =
            DEFAULT_THREADS.min(std::thread::available_parallelism().map_or(1, |n| n.get()));
        std::env::var("NQIST_THREADS")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
            .map_or(default, |n| n.max(1))
    })
}

/// The worker threads of the process that are not evaluating at the
/// moment, and the evaluations waiting for one.
struct IdleThreads {
    n: Mutex<usize>,
    free: std::sync::Condvar,
}

fn idle_threads() -> &'static IdleThreads {
    static IDLE: std::sync::OnceLock<IdleThreads> = std::sync::OnceLock::new();
    IDLE.get_or_init(|| IdleThreads {
        n: Mutex::new(thread_budget()),
        free: std::sync::Condvar::new(),
    })
}

/// Worker threads taken from the budget of the process, given back
/// when dropped.
struct Threads(usize);

impl Drop for Threads {
    fn drop(&mut self) {
        let idle = idle_threads();
        *idle.n.lock().unwrap_or_else(|e| e.into_inner()) += self.0;
        idle.free.notify_all();
    }
}

/// Up to `want` worker threads of the process ([`thread_budget`]), and
/// at least one when `want` is: the calling thread is one of them and
/// waits until the other evaluations of the process leave one.
fn take_threads(want: usize) -> Threads {
    let idle = idle_threads();
    let mut n = idle.n.lock().unwrap_or_else(|e| e.into_inner());
    while *n == 0 {
        n = idle.free.wait(n).unwrap_or_else(|e| e.into_inner());
    }
    let taken = want.min(*n);
    *n -= taken;
    Threads(taken)
}

/// The progress over the items of a step evaluated on the worker
/// threads: a line every 32 items and at the last one.
fn step_done(progress: &crate::progress::Progress, done: &AtomicUsize, total: usize, detail: &str) {
    let d = done.fetch_add(1, Ordering::Relaxed) + 1;
    if crate::progress::enabled() && (d % 32 == 0 || d == total) {
        progress.step(d, detail);
    }
}

/// `one(i, slot, cache)` for every item `i` of `slots`, its
/// contribution stored through `slot`, on `threads` worker threads (the
/// calling thread among them; one: no thread is started): the items in
/// contiguous ranges, one per thread. The calling thread works on the
/// first range with the weights `cache` of the caller, every other
/// thread with integration weights of its own (they are a function of
/// the kind and the length of a block, so they are the same). Whatever
/// a thread computes, the calling thread gets back: the panic of a
/// worker is raised again here.
fn on_threads<T: Send>(
    slots: &mut [T],
    threads: usize,
    cache: &mut WeightCache,
    one: impl Fn(usize, &mut T, &mut WeightCache) + Sync,
) {
    if slots.is_empty() {
        return;
    }
    let threads = threads.max(1).min(slots.len());
    let chunk = slots.len().div_ceil(threads);
    let (h, dtau) = cache.steps();
    let mut ranges = slots.chunks_mut(chunk);
    let mut first = 0usize;
    if let Some(head) = ranges.next() {
        for (i, slot) in head.iter_mut().enumerate() {
            one(first + i, slot, cache);
        }
        first += head.len();
    }
    let rest: Vec<(usize, &mut [T])> = ranges
        .map(|range| {
            let here = first;
            first += range.len();
            (here, range)
        })
        .collect();
    // the workers share the item computation by reference
    let one = &one;
    std::thread::scope(|scope| {
        let workers: Vec<_> = rest
            .into_iter()
            .map(|(here, range)| {
                scope.spawn(move || {
                    let mut cache = WeightCache::new(h, dtau);
                    for (i, slot) in (here..).zip(range.iter_mut()) {
                        one(i, slot, &mut cache);
                    }
                })
            })
            .collect();
        for worker in workers {
            worker
                .join()
                .unwrap_or_else(|e| std::panic::resume_unwind(e));
        }
    });
}

/// The self-energy of the skeletons at the real-time step `tstp`,
/// added to `pp_sigma` (fresh rows are the caller's business: the
/// entries accumulate): the greater, lesser and left-mixing component
/// of every entry of the step, as blocks on the states of the sector
/// of the skeleton. `kt` is the Gregory order of the solver and `cache`
/// the integration weights of its time steps; the kernels are fitted
/// once per two-point function and step, to the relative tolerance
/// `tol_rel`, at most `max_rank` terms. With `NQIST_PROGRESS` set
/// ([`crate::progress`]), a line once the kernels are fitted and one
/// every 32 skeletons. The skeletons are evaluated on the worker
/// threads of the process ([`take_threads`]): the calling thread adds
/// their contributions to the entries one skeleton after the other, in
/// the order of the skeletons, so the sum is that of a single thread.
///
/// Panics when the imaginary-time grid does not resolve a Matsubara
/// component at `tol_rel` ([`Tables::coarse`]): the start-up rows of
/// the Matsubara axis interpolate the factors of its separable form,
/// which an ill-determined fit spoils.
pub(crate) fn add_sigma_tstp_chain(
    tstp: i64,
    sks: &[SigmaSkeleton],
    beta: f64,
    kt: i64,
    integ: &Integrator,
    cache: &mut WeightCache,
    tol_rel: f64,
    max_rank: usize,
    pp_sigma: &mut [PseudoGreen],
) {
    let Some(first) = pp_sigma.first() else {
        return;
    };
    let ntau = first.ntau as i64;
    let start = std::time::Instant::now();
    let mut tables = Tables::new(tstp.max(kt), ntau, beta, tol_rel, max_rank);
    // every kernel is fitted before the first entry is evaluated
    for sk in sks {
        let _ = tables.kernels(&sk.chain);
    }
    if !sks.is_empty() {
        crate::progress::line(
            "chain",
            &format!(
                "self-energy at step {tstp}: the kernels of {} skeletons are fitted, {:.1} s",
                sks.len(),
                start.elapsed().as_secs_f32()
            ),
        );
    }
    assert!(
        tables.coarse == 0,
        "Solver::Xca: the real-time orders >= 3 need an imaginary-time grid that resolves the Matsubara components: {ntau} points cannot represent {} of them within a hundredfold the tolerance {tol_rel:.1e} by a well-determined fit (their pole forms are interpolated factor by factor on the fine sub-grid of the short imaginary intervals, which an ill-determined fit with poles of huge factors would spoil); raise `ntau` or loosen `rt_twotime_tol`",
        tables.coarse
    );
    add_skeletons(tstp, sks, &mut tables, integ, cache, pp_sigma);
}

/// [`add_sigma_tstp_chain`] for the skeletons `sks` alone, through the
/// kernels of `tables` (it fits the two-point functions it has not
/// fitted yet): several calls with the same `tables` add up to the one
/// call with all the skeletons. The caller checks [`Tables::coarse`]
/// itself: nothing is refused here. The lesser and the left-mixing
/// entries are taken as columns ([`entry_column`]).
///
/// The skeletons are evaluated on the worker threads of the process
/// ([`take_threads`]) and their contributions are added to the entries
/// one skeleton after the other, in the order of `sks`: the sum is that
/// of a single thread, to the number.
pub(crate) fn add_skeletons(
    tstp: i64,
    sks: &[SigmaSkeleton],
    tables: &mut Tables,
    integ: &Integrator,
    cache: &mut WeightCache,
    pp_sigma: &mut [PseudoGreen],
) {
    let threads = take_threads(thread_budget());
    add_skeletons_on(tstp, sks, tables, integ, cache, pp_sigma, threads.0);
}

/// [`add_skeletons`] on `threads` worker threads, the calling thread
/// among them (one: no thread is started).
pub(crate) fn add_skeletons_on(
    tstp: i64,
    sks: &[SigmaSkeleton],
    tables: &mut Tables,
    integ: &Integrator,
    cache: &mut WeightCache,
    pp_sigma: &mut [PseudoGreen],
    threads: usize,
) {
    let Some(first) = pp_sigma.first() else {
        return;
    };
    let ntau = first.ntau as i64;
    // the kernels of every skeleton, fitted in the order of the skeletons
    let kernels: Vec<Kernels> = sks.iter().map(|sk| tables.kernels(&sk.chain)).collect();
    // the contribution of every skeleton
    let mut steps: Vec<Option<SkeletonStep>> = (0..sks.len()).map(|_| None).collect();
    let progress = crate::progress::Progress::new("chain", sks.len());
    let done = AtomicUsize::new(0);
    on_threads(&mut steps, threads, cache, |i, step, cache| {
        let sk = &sks[i];
        *step = Some(skeleton_step(tstp, ntau, sk, &kernels[i], cache, integ));
        if crate::progress::enabled() {
            step_done(
                &progress,
                &done,
                sks.len(),
                &format!("order {} self-energy, step {tstp}", sk.chain.order),
            );
        }
    });
    // the entries take the contributions skeleton by skeleton
    for (sk, step) in sks.iter().zip(&steps) {
        let step = step
            .as_ref()
            .expect("the contribution of every skeleton is evaluated");
        let out = &mut pp_sigma[sk.out];
        // the states of the output sector
        let d = step.d;
        assert_eq!(
            out.size1 * out.size2,
            d * d,
            "the self-energy of the skeleton is not a block on the states of its output sector"
        );
        for j in 0..=tstp {
            let blk = out.ret.raw_block_at_mut(tstp, j);
            for e in 0..d * d {
                blk[e] += step.ret[j as usize * d * d + e];
            }
        }
        for j in 0..=tstp {
            let blk = out.less.raw_block_at_mut(j, tstp);
            for e in 0..d * d {
                blk[e] += step.les[j as usize * d * d + e];
            }
        }
        for mm in 0..=ntau {
            let blk = out.lmix.raw_block_at_mut(tstp, mm);
            for e in 0..d * d {
                blk[e] += step.lmix[mm as usize * d * d + e];
            }
        }
    }
}

/// What one skeleton adds to the entries of a step: its greater, lesser
/// and left-mixing component as the blocks `d x d` on the states of the
/// output sector, that of the entry `j` at `j * d * d`.
struct SkeletonStep {
    d: usize,
    ret: Vec<Complex>,
    les: Vec<Complex>,
    lmix: Vec<Complex>,
}

/// The contribution of the skeleton `sk` through the kernels `ks` to
/// the entries of the step `tstp` ([`add_skeletons_on`]).
fn skeleton_step(
    tstp: i64,
    ntau: i64,
    sk: &SigmaSkeleton,
    ks: &Kernels,
    cache: &mut WeightCache,
    integ: &Integrator,
) -> SkeletonStep {
    // the states of the output sector
    let d = sk.chain.out_dim();
    let mut acc = vec![Complex::ZERO; d * d];
    let mut step = SkeletonStep {
        d,
        ret: Vec::with_capacity((tstp + 1) as usize * d * d),
        les: Vec::with_capacity((tstp + 1) as usize * d * d),
        lmix: Vec::with_capacity((ntau + 1) as usize * d * d),
    };
    for j in 0..=tstp {
        // the greater component at `(tstp, j)`
        acc.fill(Complex::ZERO);
        for c in entry_blocks(&sk.chain, ks, "ret", tstp, j, ntau, sk.xi, cache, integ) {
            for e in 0..d * d {
                acc[e] += c.value[e];
            }
        }
        step.ret.extend_from_slice(&acc);
    }
    // the lesser component at `(j, tstp)`: a column, the cuts of
    // the entries `j = 0..=tstp` evaluated once
    let column = entry_column(&sk.chain, ks, "les", tstp, ntau, sk.xi, cache, integ);
    for j in 0..=tstp {
        acc.fill(Complex::ZERO);
        for c in &column {
            for e in 0..d * d {
                acc[e] += c.values[j as usize][e];
            }
        }
        step.les.extend_from_slice(&acc);
    }
    // the left-mixing component at `(tstp, mm)`, the entries
    // `j = ntau - mm`: those before `first` one by one, the others
    // a column
    let first = column_start(integ.k as usize, ntau as usize);
    let column = entry_column(&sk.chain, ks, "lmix", tstp, ntau, sk.xi, cache, integ);
    for mm in 0..=ntau {
        let j = ntau - mm;
        acc.fill(Complex::ZERO);
        if (j as usize) < first {
            for c in entry_blocks(&sk.chain, ks, "lmix", tstp, j, ntau, sk.xi, cache, integ) {
                for e in 0..d * d {
                    acc[e] += c.value[e];
                }
            }
        } else {
            for c in &column {
                for e in 0..d * d {
                    acc[e] += c.values[j as usize][e];
                }
            }
        }
        step.lmix.extend_from_slice(&acc);
    }
    step
}

/// A Green's function loop of any order with the Green's function
/// vertex it contributes to. The value of a loop is the trace over the
/// sector it closes in, a number whatever the number of states of the
/// sectors (the Green's function is scalar per vertex).
pub(crate) struct GreenLoop<'a> {
    /// The Green's function vertex the loop contributes to.
    pub vertex: usize,
    /// The vertex annihilation of the loop, the pinned vertex of its
    /// chain.
    pub pin: usize,
    /// The chain.
    pub chain: Chain<'a>,
}

impl<'a> GreenLoop<'a> {
    /// The loop of a Green's function skeleton of the general order
    /// (`skeleton::GreenK`, its propagators taken from `pp_g`).
    pub(crate) fn from_green_k(
        g: &super::skeleton::GreenK<'a>,
        pp_g: &'a [PseudoGreen],
    ) -> GreenLoop<'a> {
        GreenLoop {
            vertex: g.vertex,
            pin: g.p,
            chain: g.chain(pp_g),
        }
    }
}

/// The Green's functions of the loops at the real-time step
/// `tstp`, added to the time steps `out` (one per Green's function
/// vertex; fresh rows are the caller's business: the entries
/// accumulate): the greater, the lesser and the left-mixing component
/// of every entry of the step, stored the way the kernels of `green.rs`
/// store them (`ret = gtr + conj(les)`, the lesser component at
/// `(j, tstp)` and the left-mixing one conjugated at `ntau - m`). The
/// kernels of the three components are fitted once per two-point
/// function and step, to the relative tolerance `tol_rel` and at most
/// `max_rank` terms, as in [`add_sigma_tstp_chain`] (a block pair that
/// two of the three components share is fitted once, see [`Fits`]).
/// With `NQIST_PROGRESS` set, a line once the kernels are fitted and
/// one every 32 loops. The loops are evaluated on the worker threads
/// of the process ([`take_threads`]) and their contributions are added
/// to the entries one loop after the other, in the order of `loops`:
/// the sum is that of a single thread, to the number.
///
/// Panics when the imaginary-time grid does not resolve a Matsubara
/// component at `tol_rel` ([`Tables::coarse`]), as
/// [`add_sigma_tstp_chain`] does.
#[allow(clippy::too_many_arguments)]
pub(crate) fn add_green_tstp_chain(
    tstp: i64,
    loops: &[GreenLoop],
    beta: f64,
    kt: i64,
    integ: &Integrator,
    cache: &mut WeightCache,
    tol_rel: f64,
    max_rank: usize,
    out: &mut [GreenTimeStep],
) {
    let threads = take_threads(thread_budget());
    add_green_tstp_chain_on(
        tstp, loops, beta, kt, integ, cache, tol_rel, max_rank, out, threads.0,
    );
}

/// [`add_green_tstp_chain`] on `threads` worker threads, the calling
/// thread among them (one: no thread is started).
#[allow(clippy::too_many_arguments)]
pub(crate) fn add_green_tstp_chain_on(
    tstp: i64,
    loops: &[GreenLoop],
    beta: f64,
    kt: i64,
    integ: &Integrator,
    cache: &mut WeightCache,
    tol_rel: f64,
    max_rank: usize,
    out: &mut [GreenTimeStep],
    threads: usize,
) {
    let Some(first) = out.first() else {
        return;
    };
    let ntau = first.ntau as i64;
    let nt = tstp.max(kt);
    let start = std::time::Instant::now();
    // the three components fit a block pair their arcs share once
    let fits = Fits::new();
    let (mut greater, mut lesser, mut mixed) = (
        Tables::new_loops_in("gtr", nt, ntau, beta, tol_rel, max_rank, &fits),
        Tables::new_loops_in("les", nt, ntau, beta, tol_rel, max_rank, &fits),
        Tables::new_loops_in("lmix", nt, ntau, beta, tol_rel, max_rank, &fits),
    );
    // every kernel is fitted before the first entry is evaluated
    for l in loops {
        let _ = greater.kernels(&l.chain);
        let _ = lesser.kernels(&l.chain);
        let _ = mixed.kernels(&l.chain);
    }
    if !loops.is_empty() {
        crate::progress::line(
            "chain",
            &format!(
                "loops at step {tstp}: the kernels of {} skeletons are fitted, {:.1} s",
                loops.len(),
                start.elapsed().as_secs_f32()
            ),
        );
    }
    let coarse = greater.coarse + lesser.coarse + mixed.coarse;
    assert!(
        coarse == 0,
        "Solver::Xca: the real-time orders >= 3 need an imaginary-time grid that resolves the Matsubara components: {ntau} points cannot represent {coarse} of them within a hundredfold the tolerance {tol_rel:.1e} by a well-determined fit (their pole forms are interpolated factor by factor on the fine sub-grid of the short imaginary intervals, which an ill-determined fit with poles of huge factors would spoil); raise `ntau` or loosen `rt_twotime_tol`"
    );
    // the kernels of every loop, of the three components, taken in the
    // order of the loops
    let kernels: Vec<(Kernels, Kernels, Kernels)> = loops
        .iter()
        .map(|l| {
            (
                greater.kernels(&l.chain),
                lesser.kernels(&l.chain),
                mixed.kernels(&l.chain),
            )
        })
        .collect();
    // the contribution of every loop
    let mut steps: Vec<Option<LoopStep>> = (0..loops.len()).map(|_| None).collect();
    let progress = crate::progress::Progress::new("chain", loops.len());
    let done = AtomicUsize::new(0);
    on_threads(&mut steps, threads, cache, |i, step, cache| {
        let l = &loops[i];
        *step = Some(loop_step(tstp, ntau, l, &kernels[i], cache, integ));
        if crate::progress::enabled() {
            // the order of the chain of a loop is that of its diagram
            // minus one
            step_done(
                &progress,
                &done,
                loops.len(),
                &format!("order {} loops, step {tstp}", l.chain.order + 1),
            );
        }
    });
    // the entries take the contributions loop by loop
    for (l, step) in loops.iter().zip(&steps) {
        let step = step
            .as_ref()
            .expect("the contribution of every loop is evaluated");
        let g = &mut out[l.vertex];
        for j in 0..=tstp {
            g.ret.raw_block_at_mut(tstp, j)[0] += step.ret[j as usize];
            g.less.raw_block_at_mut(j, tstp)[0] += step.les[j as usize];
        }
        for m in 0..=ntau {
            g.lmix.raw_block_at_mut(0, ntau - m)[0] += step.lmix[m as usize];
        }
    }
}

/// What one loop adds to the time step of its vertex, stored the way
/// the kernels of `green.rs` store a Green's function: the greater and
/// the lesser component at `(tstp, j)` (`ret = gtr + conj(les)`) and
/// the left-mixing one conjugated at `ntau - m`.
struct LoopStep {
    ret: Vec<Complex>,
    les: Vec<Complex>,
    lmix: Vec<Complex>,
}

/// The contribution of the loop `l` through the kernels of its three
/// components (`gtr`, `les`, `lmix`) to the entries of the step `tstp`
/// ([`add_green_tstp_chain_on`]).
fn loop_step(
    tstp: i64,
    ntau: i64,
    l: &GreenLoop,
    ks: &(Kernels, Kernels, Kernels),
    cache: &mut WeightCache,
    integ: &Integrator,
) -> LoopStep {
    // the lesser and the left-mixing entries through the columns of the
    // loop ([`green_entry_column`]) wherever there is one
    let mut columns = |ks: &Kernels, which: &str| -> Option<Vec<Vec<(Vec<usize>, Complex)>>> {
        green_entry_column(&l.chain, l.pin, ks, which, tstp, ntau, cache, integ)
    };
    let (les, mixed) = (columns(&ks.1, "les"), columns(&ks.2, "lmix"));
    let mut entry = |ks: &Kernels, which: &str, j: i64| -> Complex {
        green_entry_cuts(&l.chain, l.pin, ks, which, tstp, j, ntau, cache, integ)
            .into_iter()
            .map(|(_, v)| v)
            .sum()
    };
    // the cuts of an entry of a column, summed in their order
    let of = |column: &Option<Vec<Vec<(Vec<usize>, Complex)>>>, j: i64| -> Complex {
        match column {
            Some(c) => c[j as usize].iter().map(|(_, v)| *v).sum(),
            None => Complex::ZERO,
        }
    };
    let mut step = LoopStep {
        ret: Vec::with_capacity((tstp + 1) as usize),
        les: Vec::with_capacity((tstp + 1) as usize),
        lmix: Vec::with_capacity((ntau + 1) as usize),
    };
    for j in 0..=tstp {
        let hi = entry(&ks.0, "gtr", j);
        let lo = if les.is_some() {
            of(&les, j)
        } else {
            entry(&ks.1, "les", j)
        };
        step.ret.push(hi + lo.conj());
        step.les.push(lo);
    }
    for m in 0..=ntau {
        let mix = if mixed.is_some() {
            of(&mixed, m)
        } else {
            entry(&ks.2, "lmix", m)
        };
        step.lmix.push(mix.conj());
    }
    step
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::xca_rt::tests::{BETA2, NT2, NTAU2, setup_2b};

    /// The kernels of the propagators in blocks of several states (the
    /// two-band fixture) reproduce the reads on every pair of points
    /// of every pair of blocks of the self-energy arc: a block with
    /// itself on both sides of its diagonal (the continuation of the
    /// read), the pair of two imaginary blocks (the difference kernel,
    /// on the triangle the fitter covers), to the fit tolerance relative
    /// to the largest entry of the pair.
    #[test]
    fn matrix_kernels_reproduce_the_reads() {
        let fx = setup_2b();
        let lines = super::super::skeleton::lines(&fx.pp_ints(), None);
        let full = Arc::les(NT2 as i64, NT2 as i64, NTAU2 as i64);
        let start = std::time::Instant::now();
        let mut worst = 0.0f64;
        let mut pairs = 0usize;
        for m in [2usize, 3] {
            let sks = super::super::skeleton::sigma_m(&fx.hs, &lines, m);
            for d in sks.iter().take(4) {
                let sc = SigmaSkeleton::from_sigma_m(d, &fx.pp_g);
                let ks = Kernels::fit(&sc.chain, &full, BETA2, 1.0e-12, 64);
                assert_eq!(
                    ks.coarse, 0,
                    "order {m}: the grid resolves the Matsubara components"
                );
                for (k, g) in sc.chain.gs.iter().enumerate() {
                    let d = g.size1;
                    let read = prop_read(g, false, &ks.arc);
                    // the chain-earlier block comes first in the arc
                    for ba in 0..ks.arc.n_blocks() {
                        for bb in ba..ks.arc.n_blocks() {
                            let tab = ks.prop(k, ba, bb);
                            let mut data = Vec::new();
                            let mut scale = 0.0f64;
                            for fa in ks.arc.seg_start[ba]..=ks.arc.seg_end[ba] {
                                for fb in ks.arc.seg_start[bb]..=ks.arc.seg_end[bb] {
                                    // two imaginary points: the fitted triangle
                                    if ks.arc.pts[fa].seg == Seg::I && fb < fa {
                                        continue;
                                    }
                                    for mu in 0..d {
                                        for nu in 0..d {
                                            let want = read(
                                                ba,
                                                ks.arc.pts[fa],
                                                bb,
                                                ks.arc.pts[fb],
                                                mu,
                                                nu,
                                            );
                                            scale = scale.max(want.abs());
                                            data.push((fa, fb, mu, nu, want));
                                        }
                                    }
                                }
                            }
                            for (fa, fb, mu, nu, want) in data {
                                let (oa, ob) = (
                                    ks.arc.offset_in(ba, fa, &ks.arc, ba),
                                    ks.arc.offset_in(bb, fb, &ks.arc, bb),
                                );
                                let v =
                                    tab.a.iter().zip(&tab.b).fold(Complex::ZERO, |s, (x, y)| {
                                        s + x[oa * d + mu] * y[ob * d + nu]
                                    });
                                worst = worst.max((v - want).abs() / scale.max(1.0e-300));
                            }
                            pairs += 1;
                        }
                    }
                }
            }
            eprintln!(
                "[progress] order {m}: {pairs} block pairs, worst {worst:.3e}, {:.1} s",
                start.elapsed().as_secs_f32()
            );
        }
        eprintln!(
            "matrix kernels vs the reads: worst relative deviation {worst:.3e} on {pairs} block pairs"
        );
        assert!(
            worst < 1.0e-10,
            "the matrix kernels deviate from the reads by {worst:.3e}"
        );
    }
}
