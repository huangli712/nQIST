// Project : nQIST (real-time XCA)
// File    : src/xca_rt/chain.rs
// Purpose : the chain evaluator of the general-order real-time XCA
//           (scalar blocks): the production counterpart of the
//           reference recursion (`recursion.rs`, tests).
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
//           The cut values are assembled into the component exactly
//           as those of the reference (`arc::assemble`).

use kadanoffbaym::complex::Complex;
use kadanoffbaym::types::{ContourGreen, GreenTimeStep, PseudoGreen};
use kadanoffbaym::weights::Integrator;
use std::collections::HashMap;
use std::rc::Rc;

use super::super::xca_dlr::compress::{self, SumOfPoles};
use super::super::xca_dlr::grid;
use super::super::xca_dlr::imtime::ImTimeOps;
use super::arc::{
    Arc, Chain, CutValue, Pt, Seg, WeightCache, Weights, arc_of, assemble, assignments, cut_of,
    cut_phase, green_full, read_loop_pt, read_pt,
};
use super::twotime::{LowRank, fit_kernel};
use super::{gtr, gtr_c, les_c, les_pp, tv_c, tv_pp, vt_c, vt_pp};

/// Bracket steps adapol may try when the pole form of a Matsubara
/// component is compressed.
const UPWIND_STEPS: usize = 4;

/// The separable forms of one two-point function on every ordered
/// pair of the blocks of the fitted arc.
type Table = Vec<Vec<Option<LowRank>>>;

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
    props: HashMap<usize, Rc<Table>>,
    lines: HashMap<usize, Rc<Table>>,
    /// The kernels of the bath lines that run back across the cut of a
    /// loop (`start > end`), by function.
    backs: HashMap<usize, Rc<Table>>,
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
    /// `"les"` or `"lmix"`), fitted on [`green_full`].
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
                        Rc::new(table(
                            arc,
                            false,
                            *pin,
                            false,
                            0.0,
                            &read,
                            g.mat.raw(),
                            *beta,
                            *tol_rel,
                            *max_rank,
                            coarse,
                            None,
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
                        Rc::new(table(
                            arc,
                            false,
                            *pin,
                            false,
                            0.0,
                            &read,
                            d.mat.raw(),
                            *beta,
                            *tol_rel,
                            *max_rank,
                            coarse,
                            None,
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
                            Rc::new(table(
                                arc,
                                true,
                                *pin,
                                false,
                                d.sign.as_i64() as f64,
                                &read,
                                d.mat.raw(),
                                *beta,
                                *tol_rel,
                                *max_rank,
                                coarse,
                                None,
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
    props: Vec<Rc<Table>>,
    lines: Vec<Rc<Table>>,
    /// The kernels of the bath lines that run back, `None` for a line
    /// running along the chain.
    backs: Vec<Option<Rc<Table>>>,
    /// The Matsubara kernels the grid does not resolve, counted while
    /// they were fitted (see [`Tables::coarse`]): the tests assert on
    /// it, the production entry checks [`Tables::coarse`] instead.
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
        let place = |fitted: &LowRank| -> LowRank {
            let moved = |v: &[Complex]| -> Vec<Complex> {
                let mut padded = vec![Complex::ZERO; len];
                padded[shift..shift + v.len()].copy_from_slice(v);
                padded
            };
            LowRank {
                a: fitted.a.iter().map(|v| moved(v)).collect(),
                b: fitted.b.iter().map(|v| moved(v)).collect(),
                max_abs: fitted.max_abs,
            }
        };
        // one kernel on the single pair `(b, b)`, fitted on its whole square
        let one = |read: &dyn Fn(usize, Pt, usize, Pt) -> Complex,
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
                self.beta,
                self.tol_rel,
                self.max_rank,
                &mut 0,
                Some((b, b)),
            );
            place(table[b][b].as_ref().expect("the fitted pair"))
        };
        for (g, t) in sk.gs.iter().zip(&mut out.props) {
            let read = prop_read(g, loops, arc);
            *t = retable(t, kb, one(&read, g.mat.raw(), 0.0, false));
        }
        for ((_, _, d), t) in sk.lines.iter().zip(&mut out.lines) {
            let read = line_read(d, loops, arc);
            *t = retable(t, kb, one(&read, d.mat.raw(), 0.0, false));
        }
        for ((s, e, d), t) in sk.lines.iter().zip(&mut out.backs) {
            if s > e {
                let read = back_read(d, arc);
                let fitted = one(&read, d.mat.raw(), d.sign.as_i64() as f64, true);
                let t = t.as_mut().expect("the tables of a line running back");
                *t = retable(t, kb, fitted);
            }
        }
        out
    }
}

/// The table with the pair of the block `b` with itself replaced by
/// `fitted`.
fn retable(t: &Rc<Table>, b: usize, fitted: LowRank) -> Rc<Table> {
    let mut out = (**t).clone();
    out[b][b] = Some(fitted);
    Rc::new(out)
}

/// The contour-ordered read of the propagator `g` between a point of
/// the block `ba` and one of the block `bb` of the fitted arc `arc`:
/// through [`read_loop_pt`] for the arcs of the loops, [`read_pt`] for
/// the self-energy arcs.
fn prop_read<'a>(
    g: &'a PseudoGreen,
    loops: bool,
    arc: &'a Arc,
) -> impl Fn(usize, Pt, usize, Pt) -> Complex + 'a {
    move |ba, a, bb, b| {
        if loops {
            read_loop_pt(
                g,
                g.mat.raw(),
                g.ntau as i64,
                g.sign.as_i64() as f64,
                arc,
                ba,
                a,
                bb,
                b,
                gtr,
                vt_pp,
                les_pp,
                tv_pp,
            )
        } else {
            read_pt(g, g.mat.raw(), a, b, gtr, vt_pp, les_pp, tv_pp)
        }
    }
}

/// [`prop_read`] for the bath line `d`.
fn line_read<'a>(
    d: &'a ContourGreen,
    loops: bool,
    arc: &'a Arc,
) -> impl Fn(usize, Pt, usize, Pt) -> Complex + 'a {
    move |ba, a, bb, b| {
        if loops {
            read_loop_pt(
                d,
                d.mat.raw(),
                d.ntau as i64,
                d.sign.as_i64() as f64,
                arc,
                ba,
                a,
                bb,
                b,
                gtr_c,
                vt_c,
                les_c,
                tv_c,
            )
        } else {
            read_pt(d, d.mat.raw(), a, b, gtr_c, vt_c, les_c, tv_c)
        }
    }
}

/// [`line_read`] for a bath line running back across the cut of a
/// loop: its creation end is the chain-earlier vertex, the pair is
/// read with its start first.
fn back_read<'a>(
    d: &'a ContourGreen,
    arc: &'a Arc,
) -> impl Fn(usize, Pt, usize, Pt) -> Complex + 'a {
    move |ba, a, bb, b| {
        read_loop_pt(
            d,
            d.mat.raw(),
            d.ntau as i64,
            d.sign.as_i64() as f64,
            arc,
            bb,
            b,
            ba,
            a,
            gtr_c,
            vt_c,
            les_c,
            tv_c,
        )
    }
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
/// basis reaches `eps`.
fn imaginary(mat: &[Complex], ntau: usize, beta: f64, lambda: f64, eps: f64) -> (LowRank, bool) {
    let taus: Vec<f64> = (0..=ntau).map(|m| beta * m as f64 / ntau as f64).collect();
    let scale = mat.iter().map(|z| z.abs()).fold(0.0f64, f64::max);
    // the largest deviation of a fit from the component on the grid
    // points, relative to the largest magnitude of the component
    let misfit = |itops: &ImTimeOps, coefs: &[Complex]| -> f64 {
        let worst = taus
            .iter()
            .zip(mat)
            .map(|(&tau, &v)| (itops.coefs2eval(coefs, tau) - v).abs())
            .fold(0.0f64, f64::max);
        if scale > 0.0 { worst / scale } else { 0.0 }
    };
    // the largest cutoff whose basis the grid oversamples twofold
    let mut lambda = lambda.min(500.0);
    let (mut itops, mut coefs) = loop {
        let trial = ImTimeOps::new(beta, lambda, eps);
        if 2 * trial.r <= taus.len() || trial.r == 1 {
            if let Ok(c) = trial.fit_coefs(&taus, mat) {
                break (trial, c);
            }
        }
        lambda /= 2.0;
    };
    // the component is resolved when that fit reaches the tolerance
    let resolved = misfit(&itops, &coefs) <= eps;
    if resolved {
        // the smallest cutoff that still reaches the tolerance: fewer
        // terms
        loop {
            let trial = ImTimeOps::new(beta, lambda / 2.0, eps);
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
    let dtau = beta / ntau as f64;
    let half = beta / 2.0;
    // K(d, w) = -exp(-omega d) / (1 + exp(-omega beta)) splits into the
    // factor `i c exp(omega tau)` of the chain-earlier point and
    // `exp(-omega tau)` of the chain-later one, both balanced around the
    // middle of the axis
    let factors = |form: &[(f64, Complex)]| -> (Vec<Vec<Complex>>, Vec<Vec<Complex>>) {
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
    };
    let residual = |a: &[Vec<Complex>], b: &[Vec<Complex>]| -> f64 {
        let mut worst = 0.0f64;
        for j in 0..=ntau {
            for i in 0..=j {
                let v = a
                    .iter()
                    .zip(b)
                    .fold(Complex::ZERO, |s, (x, y)| s + x[i] * y[j]);
                worst = worst.max((v - Complex::I * mat[j - i]).abs());
            }
        }
        if scale > 0.0 { worst / scale } else { 0.0 }
    };
    let (mut a, mut b) = factors(&full);
    let mut res = residual(&a, &b);
    if let Some(form) = compressed {
        let (ca, cb) = factors(&form);
        let cres = residual(&ca, &cb);
        if cres <= 100.0 * (res + eps) {
            (a, b) = (ca, cb);
            res = cres;
        }
    }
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
/// block pair.
#[allow(clippy::too_many_arguments)]
fn table(
    arc: &Arc,
    back: bool,
    pin: Option<usize>,
    square: bool,
    sign: f64,
    read: &dyn Fn(usize, Pt, usize, Pt) -> Complex,
    mat: &[Complex],
    beta: f64,
    tol_rel: f64,
    max_rank: usize,
    coarse: &mut usize,
    only: Option<(usize, usize)>,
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
            let mut data = vec![Complex::ZERO; rows * cols];
            let mut scale = 0.0f64;
            for i in 0..rows {
                for j in 0..cols {
                    if (upper && j < i) || (lower && j > i) {
                        continue;
                    }
                    let v = read(a, arc.pts[sa + i], b, arc.pts[sb + j]);
                    data[i * cols + j] = v;
                    scale = scale.max(v.abs());
                }
            }
            let fit = if both_i {
                let span = eb - sb;
                let (fit, resolved) = if back && a != b {
                    // the block behind the wrap comes first: the pair is
                    // read at the distance complement to `beta`
                    let reflected: Vec<Complex> = (0..=span)
                        .map(|d| Complex::new(sign, 0.0) * mat[mat.len() - 1 - d])
                        .collect();
                    imaginary(&reflected, span, beta, span as f64, tol_rel)
                } else {
                    imaginary(mat, span, beta, span as f64, tol_rel)
                };
                if !resolved {
                    *coarse += 1;
                }
                fit
            } else if lower {
                // the fitter reads the lower triangle: the row is the
                // chain-earlier point of the pair here
                fit_kernel(&data, rows, cols, true, tol_rel * scale, max_rank)
            } else if upper {
                // the fitter reads the lower triangle of a square
                // pair: the chain-later point is the row there, so
                // the data are transposed and the two factors swap
                let mut tr = vec![Complex::ZERO; rows * cols];
                for i in 0..rows {
                    for j in i..cols {
                        tr[j * rows + i] = data[i * cols + j];
                    }
                }
                let mut k = fit_kernel(&tr, rows, cols, true, tol_rel * scale, max_rank);
                std::mem::swap(&mut k.a, &mut k.b);
                k
            } else {
                fit_kernel(&data, rows, cols, false, tol_rel * scale, max_rank)
            };
            out[a][b] = Some(if scale == 0.0 { LowRank::empty() } else { fit });
        }
    }
    out
}

/// One level of the chain: the partial integrals over `v_1..=v_k`
/// (grid units) on the block of `v_k`, for every tuple `t` of indices
/// of the bath lines open across `v_k` and every index `q` of the
/// propagator toward `v_{k+1}`: `data[(t * rp + q) * np + p]`.
struct Level {
    /// The open bath lines, in the order of the skeleton.
    ids: Vec<usize>,
    /// The rank of the kernel of each open line.
    radix: Vec<usize>,
    ntup: usize,
    rp: usize,
    np: usize,
    data: Vec<Complex>,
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
/// it differs), with the left factor `a[q]` of the next propagator:
/// `S[t][y] = sum_q' prev[t][q'][y]` and `J = sum_y W(x, y) a[q][y]
/// S[t][y]`. The offsets `xo` map a point of an entry block to its
/// point of the fitted block. The integrals run from the start of the
/// previous block, or from its origin when it has one (`origin` is the
/// index of the origin then).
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
    let mut s = vec![Complex::ZERO; nt * np_prev];
    for t in 0..nt {
        for y in 0..np_prev {
            let mut acc = Complex::ZERO;
            for q in 0..prev.rp {
                acc += prev.data[(t * prev.rp + q) * np_prev + y];
            }
            s[t * np_prev + y] = acc;
        }
    }
    let rows = &w.w[blk_prev];
    // the integral from the start of the previous block up to the point
    // `x` of it, on the coarse nodes
    let up_to = |row: &[f64], q: usize, t: usize| -> Complex {
        let mut acc = Complex::ZERO;
        for y in 0..np_prev {
            let wgt = row[y];
            if wgt != 0.0 {
                acc += Complex::new(wgt, 0.0) * (kk.a[q][xo_prev[y]] * s[t * np_prev + y]);
            }
        }
        acc
    };
    let o = origin.unwrap_or(0);
    let k = w.k;
    // the fine sub-grid between two points of the previous block less
    // than `k` apart
    let fine = |lo: usize, hi: usize, q: usize, t: usize| -> Complex {
        let step = (hi as f64 - lo as f64) / k as f64;
        let mut acc = Complex::ZERO;
        for (l, &g) in w.greg_k.iter().enumerate() {
            let tau = lo as f64 + l as f64 * step;
            let first = ((tau.floor() as i64 - k as i64 / 2).max(0) as usize).min(np_prev - 1 - k);
            let (mut a, mut b) = (Complex::ZERO, Complex::ZERO);
            for i in 0..=k {
                let li = Complex::new(lagrange(tau, first, i, k), 0.0);
                a += li * kk.a[q][xo_prev[first + i]];
                b += li * s[t * np_prev + first + i];
            }
            acc += Complex::new(g * step, 0.0) * a * b;
        }
        acc
    };
    // the integral up to the point `x` of the previous block
    let to = |x: usize, q: usize, t: usize| -> Complex {
        let d = x as i64 - o as i64;
        if imag && np_prev > k && d.abs() < k as i64 {
            if d == 0 {
                Complex::ZERO
            } else if d > 0 {
                fine(o, x, q, t)
            } else {
                -fine(x, o, q, t)
            }
        } else {
            up_to(&rows[x], q, t) - origin.map_or(Complex::ZERO, |o| up_to(&rows[o], q, t))
        }
    };
    let np = xo.len();
    let mut j = vec![Complex::ZERO; kk.rank() * nt * np];
    if blk == blk_prev {
        for q in 0..kk.rank() {
            for t in 0..nt {
                let jrow = (q * nt + t) * np;
                for x in 0..np {
                    j[jrow + x] = to(x, q, t);
                }
            }
        }
    } else {
        for q in 0..kk.rank() {
            for t in 0..nt {
                let jrow = (q * nt + t) * np;
                j[jrow..jrow + np].fill(to(np_prev - 1, q, t));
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
    /// integrated over the block of `v_{k-1}`.
    fn step(&self, prev: &Level, k: usize) -> Level {
        let blk = self.blocks[k];
        let kk = self.prop(k - 1);
        let (j, np) = if k == 1 || self.pin.is_some_and(|(p, _)| p + 1 == k) {
            // the base, or the pinned vertex of a loop, is no integration
            // vertex: the first internal vertex behind it takes the
            // factors of the fixed vertex as they are, each index of the
            // propagator out of it with its own left factor (the right
            // one pairs up with it below)
            let np = self.xo[blk].len();
            let j: Vec<Complex> = (0..kk.rank())
                .flat_map(|q| {
                    (0..prev.ntup)
                        .flat_map(move |t| std::iter::repeat_n(prev.data[t * prev.rp + q], np))
                })
                .collect();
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
        let mut data = vec![Complex::ZERO; ntup * rp * np];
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
        for t in 0..ntup {
            let vals = decode(t, &radix);
            // the operator and the left factors of the lines starting
            // at `v_k`
            let mut start = vec![self.sk.ops[k]; np];
            for &ns in &opening {
                let kl = self.line(ids[ns]);
                for x in 0..np {
                    start[x] *= kl.a[vals[ns]][xo[x]];
                }
            }
            for q in 0..rp {
                let row = (t * rp + q) * np;
                for c in 0..nclose {
                    let cv = decode(c, &closing_radix);
                    let mut pv = vec![0usize; prev.ids.len()];
                    for (i, &ps) in closing.iter().enumerate() {
                        pv[ps] = cv[i];
                    }
                    for &(ps, ns) in &still {
                        pv[ps] = vals[ns];
                    }
                    let tp = encode(&pv, &prev.radix);
                    // the right factors of the lines ending at `v_k`
                    let mut fac = vec![Complex::ONE; np];
                    for (i, &ps) in closing.iter().enumerate() {
                        let kl = self.line(prev.ids[ps]);
                        for x in 0..np {
                            fac[x] *= kl.b[cv[i]][xo[x]];
                        }
                    }
                    let jrow = (q * prev.ntup + tp) * np;
                    for x in 0..np {
                        data[row + x] += start[x] * kk.b[q][xo[x]] * fac[x] * j[jrow + x];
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
    /// lines.
    fn finish(&self, prev: &Level, k: usize, xtop: usize) -> Complex {
        let blk = self.blocks[self.sk.gs.len()];
        let kk = self.prop(k);
        let (j, np) = integrate(
            self.w,
            prev,
            &self.xo[self.blocks[k]],
            self.blocks[k],
            blk,
            &self.xo[blk],
            kk,
            self.origin_at(self.blocks[k]),
            self.segs[self.blocks[k]] == Seg::I,
        );
        let xoff = self.xo[blk][xtop];
        let mut out = Complex::ZERO;
        for q in 0..kk.rank() {
            let b = kk.b[q][xoff];
            for t in 0..prev.ntup {
                let vals = decode(t, &prev.radix);
                let mut fac = Complex::ONE;
                for (ps, &li) in prev.ids.iter().enumerate() {
                    fac *= self.line(li).b[vals[ps]][xoff];
                }
                out += b * fac * j[(q * prev.ntup + t) * np + xtop];
            }
        }
        out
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
        let mut data0 = vec![Complex::ZERO; ntup0 * k0.rank()];
        for t in 0..ntup0 {
            let vals = decode(t, &radix0);
            for q in 0..k0.rank() {
                let mut v = sk.ops[0] * k0.a[q][obase];
                for (slot, &li) in ids0.iter().enumerate() {
                    v *= self.line(li).a[vals[slot]][obase];
                }
                data0[t * k0.rank() + q] = v;
            }
        }
        Level {
            ids: ids0,
            radix: radix0,
            ntup: ntup0,
            rp: k0.rank(),
            np: 1,
            data: data0,
        }
    }

    /// The level of the pinned vertex `v_p` of a loop, the point
    /// `xpin` of the block `pb`: reached from the level of `v_{p-1}`,
    /// integrated up to the pin (over its whole block when it lies in
    /// an earlier one), or straight from the base when the first
    /// stretch has no internal vertex (`p == 1`). The propagator
    /// toward the pin closes there with its right factor; the bath
    /// lines open across the pin keep their indices (none ends there:
    /// the lines of a loop join internal vertices). The level sits on
    /// one point and carries no propagator index.
    fn land(&self, prev: &Level, p: usize) -> Level {
        let pb = self.pin.expect("a loop").1;
        // the pin: the point `xpin` of the entry block `pb`
        let xpin = self.xpin;
        let opin = self.xo[pb][xpin];
        let kk = self.prop(p - 1);
        debug_assert!(
            prev.ids.iter().all(|&li| {
                let (s, e, _) = self.sk.lines[li];
                s.max(e) != p
            }),
            "a bath line ends at the pinned vertex"
        );
        // J[q][t]: the level of `v_{p-1}` integrated up to the pin
        let jj: Vec<Complex> = if p == 1 {
            (0..kk.rank())
                .flat_map(|q| (0..prev.ntup).map(move |t| prev.data[t * prev.rp + q]))
                .collect()
        } else {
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
            (0..kk.rank())
                .flat_map(|q| {
                    let j = &j;
                    (0..prev.ntup).map(move |t| j[(q * prev.ntup + t) * np + xpin])
                })
                .collect()
        };
        let mut data = vec![Complex::ZERO; prev.ntup];
        for t in 0..prev.ntup {
            let mut acc = Complex::ZERO;
            for q in 0..kk.rank() {
                acc += kk.b[q][opin] * jj[q * prev.ntup + t];
            }
            data[t] = acc;
        }
        Level {
            ids: prev.ids.clone(),
            radix: prev.radix.clone(),
            ntup: prev.ntup,
            rp: 1,
            np: 1,
            data,
        }
    }

    /// The level the pinned vertex `v_p` of a loop leaves toward its
    /// second stretch: the pin read as the first point of the block
    /// `pb + 1`, with its operator and the left factor of the
    /// propagator out of it. A base level for the second stretch.
    fn depart(&self, prev: &Level, p: usize) -> Level {
        let pb = self.pin.expect("a loop").1;
        let opin = self.xo[pb + 1][self.origin_at(pb + 1).unwrap_or(0)];
        let kk = self.prop(p);
        let rp = kk.rank();
        let mut data = vec![Complex::ZERO; prev.ntup * rp];
        for t in 0..prev.ntup {
            for q in 0..rp {
                data[t * rp + q] = self.sk.ops[p] * kk.a[q][opin] * prev.data[t];
            }
        }
        Level {
            ids: prev.ids.clone(),
            radix: prev.radix.clone(),
            ntup: prev.ntup,
            rp,
            np: 1,
            data,
        }
    }

    /// The ordered integral of a loop whose second stretch has no
    /// internal vertex (`p == n - 1`): the pin is followed by the top
    /// at once and the propagator out of the pin closes there with its
    /// right factor. No bath line is open by then.
    fn arrive(&self, prev: &Level, p: usize) -> Complex {
        assert!(prev.ids.is_empty(), "a bath line is open behind the pin");
        let n = self.sk.gs.len();
        let blk = self.blocks[n];
        let otop = self.xo[blk][self.xtop];
        let kk = self.prop(p);
        let mut out = Complex::ZERO;
        for q in 0..kk.rank() {
            for t in 0..prev.ntup {
                out += kk.b[q][otop] * prev.data[t * prev.rp + q];
            }
        }
        out
    }
}

/// The ordered integral (grid units, no phase, no measure) of one
/// block assignment of the internal vertices.
fn chain_cut(cut: &Cut, idx: &[usize]) -> Complex {
    let sk = cut.sk;
    let n = sk.gs.len();
    let nint = n - 1;
    debug_assert_eq!(idx.len(), nint);
    let mut cur = cut.base();
    for k in 1..=nint {
        cur = cut.step(&cur, k);
    }
    sk.ops[n] * cut.finish(&cur, nint, cut.xtop)
}

/// [`chain_cut`] for a Green's function loop: the first stretch of
/// the chain runs from the base to the pinned vertex `v_p`, the second
/// one from the pin to the top.
fn loop_cut(cut: &Cut) -> Complex {
    let sk = cut.sk;
    let n = sk.gs.len();
    let p = cut.pin.expect("a loop").0;
    let mut cur = cut.base();
    for k in 1..p {
        cur = cut.step(&cur, k);
    }
    cur = cut.land(&cur, p);
    cur = cut.depart(&cur, p);
    if p == n - 1 {
        return sk.ops[n] * cut.arrive(&cur, p);
    }
    for k in p + 1..n {
        cur = cut.step(&cur, k);
    }
    sk.ops[n] * cut.finish(&cur, n - 1, cut.xtop)
}

/// One entry of a Green's function loop, cut by cut: the block counts
/// of every block and the ordered integral (grid units, no phase, no
/// measure), the cuts in the order of the reference recursion. `sk`
/// is the loop with its pinned vertex `v_p`, `arc` its entry arc and
/// `pb` the block the first stretch ends in ([`green_arc`]); `only`
/// keeps the cuts of one label.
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
) -> Vec<(Vec<usize>, Complex)> {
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
                segs: (0..arc.n_blocks())
                    .map(|b| arc.pts[arc.seg_start[b]].seg)
                    .collect(),
            };
            out.push((cut, loop_cut(&ctx)));
        }
    }
    out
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

/// The direct arc of one output entry of the skeleton, cut by cut
/// (`only` keeps a single block assignment of the internal vertices).
/// `xtop` is the index of the output point in the last block of `arc`
/// and `origins` the windows of the arc ([`Cut::origins`], see
/// [`entry_cuts`]).
fn cuts(
    sk: &Chain,
    ks: &Kernels,
    arc: &Arc,
    w: &Weights,
    only: Option<[usize; 3]>,
    xtop: usize,
    origins: Vec<Option<usize>>,
) -> Vec<CutValue> {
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
            origins: origins.clone(),
            segs: (0..arc.n_blocks())
                .map(|b| arc.pts[arc.seg_start[b]].seg)
                .collect(),
        };
        let obase = cut.xo[0][0];
        let otop = cut.xo[nseg - 1][xtop];
        let k0 = cut.prop(0);
        let mut v = sk.ops[0] * sk.ops[1];
        let mut g = Complex::ZERO;
        for q in 0..k0.rank() {
            g += k0.a[q][obase] * k0.b[q][otop];
        }
        v *= g;
        for li in 0..sk.lines.len() {
            let kl = cut.line(li);
            let mut acc = Complex::ZERO;
            for l in 0..kl.rank() {
                acc += kl.a[l][obase] * kl.b[l][otop];
            }
            v *= acc;
        }
        out.push(CutValue {
            cut: [0; 3],
            value: v,
        });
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
            segs: (0..arc.n_blocks())
                .map(|b| arc.pts[arc.seg_start[b]].seg)
                .collect(),
        };
        out.push(CutValue {
            cut: cut_id,
            value: chain_cut(&cut, &idx),
        });
    }
    out
}

/// One output entry of a scalar skeleton, cut by cut: `which` is
/// `"ret"`, `"les"` or `"lmix"`, with the arguments of the accessors
/// (`n` and `j` for ret, `j` and `n` for les, `n` and `m` for lmix)
/// and the statistics sign `xi` of the output sector; `cache` holds
/// the integration weights of the time steps of the solver.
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
        .map(|c| CutValue {
            value: assemble(sk, which, c.cut, xi, h, dtau, c.value),
            cut: c.cut,
        })
        .collect()
}

/// One output entry of a Green's function loop, cut by cut with its
/// assembled value: `which` is `"gtr"`, `"les"` or `"lmix"` with the
/// arguments of [`green_arc`] (`n` and `j`, the latter the Matsubara
/// point for lmix), `p` the pinned vertex of the loop `sk`; `cache`
/// holds the integration weights of the time steps of the solver. The
/// cuts are assembled as the reference recursion does: the phase of
/// the skeleton, the measures of the blocks of the cut and its
/// contour phase ([`cut_phase`]).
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
    let nk = integ.k as i64;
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
    let w = cache.weights(&arc, integ);
    loop_cuts(sk, p, ks, &arc, pb, &w, None, xtop, xpin, origins.to_vec())
        .into_iter()
        .map(|(cut, raw)| {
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
            let value = sk.phase * meas * cut_phase(nl, ni) * raw;
            (cut, value)
        })
        .collect()
}

/// A scalar self-energy skeleton of any order with the sector it
/// contributes to: every operator is a number (the sectors of the
/// model have one state each, a single-band model).
pub(crate) struct ScalarSigma<'a> {
    /// Self-energy sector the skeleton contributes to.
    pub out: usize,
    /// Statistics sign of that sector.
    pub xi: f64,
    /// The chain.
    pub chain: Chain<'a>,
}

impl<'a> ScalarSigma<'a> {
    /// The scalar form of a self-energy skeleton of the general order
    /// (`skeleton::SigmaM`, its propagators taken from `pp_g`); errors
    /// when an operator of the skeleton is not a number.
    pub(crate) fn from_sigma_m(
        d: &super::skeleton::SigmaM<'a>,
        pp_g: &'a [PseudoGreen],
    ) -> Result<ScalarSigma<'a>, String> {
        let mut ops = Vec::with_capacity(d.ops.len());
        for (k, o) in d.ops.iter().enumerate() {
            if o.nrows() != 1 || o.ncols() != 1 {
                return Err(format!(
                    "the operator at v_{k} is a {} x {} block: the real-time chain evaluator takes scalar blocks (single-band models)",
                    o.nrows(),
                    o.ncols()
                ));
            }
            ops.push(o.get(0, 0));
        }
        Ok(ScalarSigma {
            out: d.out,
            xi: d.sig,
            chain: Chain {
                order: d.order,
                gs: d.gs.iter().map(|&s| &pp_g[s]).collect(),
                lines: d.lines.clone(),
                ops,
                phase: d.prefactor,
            },
        })
    }
}

/// The self-energy of the scalar skeletons at the real-time step
/// `tstp`, added to `pp_sigma` (fresh rows are the caller's business:
/// the entries accumulate): the greater, lesser and left-mixing
/// component of every entry of the step. `kt` is the Gregory order of
/// the solver and `cache` the integration weights of its time steps;
/// the kernels are fitted once per two-point function and step, to the
/// relative tolerance `tol_rel`, at most `max_rank` terms.
///
/// Panics when the imaginary-time grid does not resolve a Matsubara
/// component at `tol_rel` ([`Tables::coarse`]): the start-up rows of
/// the Matsubara axis continue its separable form to negative
/// distances, which is unreliable then.
pub(crate) fn add_sigma_tstp_chain(
    tstp: i64,
    sks: &[ScalarSigma],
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
    let mut tables = Tables::new(tstp.max(kt), ntau, beta, tol_rel, max_rank);
    // every kernel is fitted before the first entry is evaluated
    for sk in sks {
        let _ = tables.kernels(&sk.chain);
    }
    assert!(
        tables.coarse == 0,
        "Solver::Xca: the real-time orders >= 3 need an imaginary-time grid that resolves the Matsubara components: {ntau} points cannot represent {} of them to the tolerance {tol_rel:.1e} by a well-determined fit (their pole forms are interpolated factor by factor on the fine sub-grid of the short imaginary intervals, which an ill-determined fit with poles of huge factors would spoil); raise `ntau` or loosen `rt_twotime_tol`",
        tables.coarse
    );
    add_skeletons(tstp, sks, &mut tables, integ, cache, pp_sigma);
}

/// [`add_sigma_tstp_chain`] for the skeletons `sks` alone, through the
/// kernels of `tables` (it fits the two-point functions it has not
/// fitted yet): several calls with the same `tables` add up to the one
/// call with all the skeletons. The caller checks [`Tables::coarse`]
/// itself: nothing is refused here.
pub(crate) fn add_skeletons(
    tstp: i64,
    sks: &[ScalarSigma],
    tables: &mut Tables,
    integ: &Integrator,
    cache: &mut WeightCache,
    pp_sigma: &mut [PseudoGreen],
) {
    let Some(first) = pp_sigma.first() else {
        return;
    };
    let ntau = first.ntau as i64;
    for sk in sks {
        let ks = tables.kernels(&sk.chain);
        let out = &mut pp_sigma[sk.out];
        for j in 0..=tstp {
            let greater: Complex =
                entry_cuts(&sk.chain, &ks, "ret", tstp, j, ntau, sk.xi, cache, integ)
                    .into_iter()
                    .map(|c| c.value)
                    .sum();
            out.ret.raw_block_at_mut(tstp, j)[0] += greater;
            let lesser: Complex =
                entry_cuts(&sk.chain, &ks, "les", tstp, j, ntau, sk.xi, cache, integ)
                    .into_iter()
                    .map(|c| c.value)
                    .sum();
            out.less.raw_block_at_mut(j, tstp)[0] += lesser;
        }
        for mm in 0..=ntau {
            let mixed: Complex = entry_cuts(
                &sk.chain,
                &ks,
                "lmix",
                tstp,
                ntau - mm,
                ntau,
                sk.xi,
                cache,
                integ,
            )
            .into_iter()
            .map(|c| c.value)
            .sum();
            out.lmix.raw_block_at_mut(tstp, mm)[0] += mixed;
        }
    }
}

/// A Green's function loop of any order in scalar blocks with the
/// Green's function vertex it contributes to: every operator is a
/// number (the sectors of the model have one state each, a
/// single-band model).
pub(crate) struct ScalarLoop<'a> {
    /// The Green's function vertex the loop contributes to.
    pub vertex: usize,
    /// The vertex annihilation of the loop, the pinned vertex of its
    /// chain.
    pub pin: usize,
    /// The chain.
    pub chain: Chain<'a>,
}

impl<'a> ScalarLoop<'a> {
    /// The scalar form of a Green's function skeleton of the general
    /// order (`skeleton::GreenK`, its propagators taken from `pp_g`);
    /// errors when an operator of the skeleton is not a number.
    pub(crate) fn from_green_k(
        g: &super::skeleton::GreenK<'a>,
        pp_g: &'a [PseudoGreen],
    ) -> Result<ScalarLoop<'a>, String> {
        Ok(ScalarLoop {
            vertex: g.vertex,
            pin: g.p,
            chain: g.chain(pp_g)?,
        })
    }
}

/// The Green's functions of the scalar loops at the real-time step
/// `tstp`, added to the time steps `out` (one per Green's function
/// vertex; fresh rows are the caller's business: the entries
/// accumulate): the greater, the lesser and the left-mixing component
/// of every entry of the step, stored the way the kernels of `green.rs`
/// store them (`ret = gtr + conj(les)`, the lesser component at
/// `(j, tstp)` and the left-mixing one conjugated at `ntau - m`). The
/// kernels of the three components are fitted once per two-point
/// function and step, to the relative tolerance `tol_rel` and at most
/// `max_rank` terms, as in [`add_sigma_tstp_chain`].
///
/// Panics when the imaginary-time grid does not resolve a Matsubara
/// component at `tol_rel` ([`Tables::coarse`]), as
/// [`add_sigma_tstp_chain`] does.
#[allow(clippy::too_many_arguments)]
pub(crate) fn add_green_tstp_chain(
    tstp: i64,
    loops: &[ScalarLoop],
    beta: f64,
    kt: i64,
    integ: &Integrator,
    cache: &mut WeightCache,
    tol_rel: f64,
    max_rank: usize,
    out: &mut [GreenTimeStep],
) {
    let Some(first) = out.first() else {
        return;
    };
    let ntau = first.ntau as i64;
    let nt = tstp.max(kt);
    let (mut greater, mut lesser, mut mixed) = (
        Tables::new_loops("gtr", nt, ntau, beta, tol_rel, max_rank),
        Tables::new_loops("les", nt, ntau, beta, tol_rel, max_rank),
        Tables::new_loops("lmix", nt, ntau, beta, tol_rel, max_rank),
    );
    // every kernel is fitted before the first entry is evaluated
    for l in loops {
        let _ = greater.kernels(&l.chain);
        let _ = lesser.kernels(&l.chain);
        let _ = mixed.kernels(&l.chain);
    }
    let coarse = greater.coarse + lesser.coarse + mixed.coarse;
    assert!(
        coarse == 0,
        "Solver::Xca: the real-time orders >= 3 need an imaginary-time grid that resolves the Matsubara components: {ntau} points cannot represent {coarse} of them to the tolerance {tol_rel:.1e} by a well-determined fit (their pole forms are interpolated factor by factor on the fine sub-grid of the short imaginary intervals, which an ill-determined fit with poles of huge factors would spoil); raise `ntau` or loosen `rt_twotime_tol`"
    );
    for l in loops {
        let g = &mut out[l.vertex];
        let mut entry = |tables: &mut Tables, which: &str, j: i64| -> Complex {
            let ks = tables.kernels(&l.chain);
            green_entry_cuts(&l.chain, l.pin, &ks, which, tstp, j, ntau, cache, integ)
                .into_iter()
                .map(|(_, v)| v)
                .sum()
        };
        for j in 0..=tstp {
            let hi = entry(&mut greater, "gtr", j);
            let lo = entry(&mut lesser, "les", j);
            g.ret.raw_block_at_mut(tstp, j)[0] += hi + lo.conj();
            g.less.raw_block_at_mut(j, tstp)[0] += lo;
        }
        for m in 0..=ntau {
            let mix = entry(&mut mixed, "lmix", m);
            g.lmix.raw_block_at_mut(0, ntau - m)[0] += mix.conj();
        }
    }
}
