// Project : nQIST
// File    : tests/tci_dimer/fixture.rs
// Purpose : the single-band dimer bench of the TCI solver: the cases,
//           the grid, the bath in closed form and as the solvers of
//           nQIST take it, the frozen states of those solvers and the
//           exact-diagonalization references.

//! The impurity is the single-band one of `tests/singleband_dimer`: the
//! levels `eps_up = 0.15` and `eps_do = -0.10` at `mu = 0` and
//! `beta = 5`, the bath level `0.5` coupled to the up spin with `0.40`
//! and the level `-0.3` coupled to the down spin with `0.35`. A quench
//! takes effect from the first real time step, in the Hamiltonian and
//! in the couplings of the bath alike; the time `0` still carries the
//! initial values. The case `free` has no interaction and couples the
//! impurity weakly to the bath levels `1.2` and `-1.2`: the series in
//! the hybridization converges there, which makes its runs of the
//! higher orders of XCA the references of the loops. The state NCA
//! reaches is not exact without interaction: NCA is exact up to the
//! first order in the hybridization only.
//!
//! [`freeze`] runs one of the solvers of nQIST and keeps its state,
//! without the hybridization channels it was fed: those are the closed
//! form of [`bath`] (the bench checks it), so the TCI solver starts
//! from the same bath.
//!
//! The discretization of the solvers themselves, measured in the
//! atomic limit through NCA: the Matsubara component deviates from the
//! exact one by `8.6e-7` at `ntau = 64`, `46` times less per doubling of
//! `ntau`; the real-time rows by `1.5e-7` at `h = 0.05`, `58` times less
//! per halving of the step. Neither depends on the other grid.

use kadanoffbaym::base::MatsubaraMethod;
use kadanoffbaym::complex::Complex;
use kadanoffbaym::dyson::{dyson_mat, dyson_start, dyson_timestep};
use kadanoffbaym::types::{Contour, ContourGreen, PseudoGreen, Sign, TimeFunction};
use nqist::dmft::{set_bwd_from_fwd_mat, set_bwd_from_fwd_tstp};
use nqist::ed::{BathCoupling, EdEvolution, EdReference, hamiltonian_at};
use nqist::hamilton::LocalHamiltonian;
use nqist::hamilton::LocalHamiltonian::SingleBand;
use nqist::hilbert::{HilbertSpace, SectorClass, build};
use nqist::ppsc::nca::{GfVertex, Hybridization};
use nqist::solver::{ImpuritySolver, Solver};
use nqist::tci::bath::{Bath, Level};
use nqist::tci::contour::Path;

/// The inverse temperature of the bench.
pub const BETA: f64 = 5.0;

/// The impurity levels of the bench, up and down, at `mu = 0`.
pub const EPS: [f64; 2] = [0.15, -0.10];

/// The largest change of the Matsubara Green's functions between two
/// iterations that ends the equilibrium loop.
const CONVERGED: f64 = 1e-10;

/// The iteration limit of the equilibrium loop.
const MAX_ITERATIONS: usize = 200;

/// One case of the bench.
#[derive(Clone, Debug, PartialEq)]
pub struct Case {
    pub name: &'static str,
    /// The interaction before and after the quench.
    pub u: [f64; 2],
    /// The bath levels per spin, up and down.
    pub levels: [Vec<Level>; 2],
}

fn level(eps: f64, v_initial: f64, v_final: f64) -> Level {
    Level {
        eps,
        v_initial,
        v_final,
    }
}

/// The cases of the bench: the atomic limit; the dimer at `U = 3`
/// without a quench; a quench `U = 3 -> 4` with the bath couplings
/// raised by a quarter; two bath levels per spin; and the dimer without
/// interaction, coupled weakly to far bath levels, where the series in
/// the hybridization converges (its terms shrink by a factor of about
/// `0.1` from one order to the next).
pub fn cases() -> Vec<Case> {
    vec![
        Case {
            name: "atomic",
            u: [3.0, 3.0],
            levels: [Vec::new(), Vec::new()],
        },
        Case {
            name: "steady",
            u: [3.0, 3.0],
            levels: [vec![level(0.5, 0.40, 0.40)], vec![level(-0.3, 0.35, 0.35)]],
        },
        Case {
            name: "switch",
            u: [3.0, 4.0],
            levels: [
                vec![level(0.5, 0.40, 0.50)],
                vec![level(-0.3, 0.35, 0.4375)],
            ],
        },
        Case {
            name: "two bath",
            u: [3.0, 3.0],
            levels: [
                vec![level(0.5, 0.40, 0.40), level(1.1, 0.20, 0.20)],
                vec![level(-0.3, 0.35, 0.35), level(-0.9, 0.15, 0.15)],
            ],
        },
        Case {
            name: "free",
            u: [0.0, 0.0],
            levels: [vec![level(1.2, 0.30, 0.30)], vec![level(-1.2, 0.28, 0.28)]],
        },
    ]
}

/// The case of [`cases`] of the name `name`, `None` if there is none.
pub fn case(name: &str) -> Option<Case> {
    cases().into_iter().find(|c| c.name == name)
}

/// The contour grid of a run.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Grid {
    /// The number of real time steps.
    pub nt: usize,
    /// The number of imaginary time steps.
    pub ntau: usize,
    /// The real time step.
    pub h: f64,
    /// The start-up window of the quadrature.
    pub kt: usize,
}

impl Grid {
    /// The grid of the default layer: the solvers of nQIST run on it
    /// in seconds.
    pub fn small() -> Self {
        Self {
            nt: 16,
            ntau: 64,
            h: 0.05,
            kt: 5,
        }
    }

    /// The contour as one path of grid points.
    pub fn path(&self) -> Path {
        Path::new(self.nt, self.ntau)
    }

    /// The contour of KadanoffBaym.
    fn contour(&self) -> Contour {
        Contour::new(
            self.nt as i64,
            self.ntau as i64,
            1,
            1,
            self.h * self.nt as f64,
            BETA,
        )
    }

    /// The real time steps whose rows of the Green's functions a frozen
    /// state keeps: the first regular step, the middle and the last
    /// one, ascending.
    pub fn steps(&self) -> Vec<usize> {
        let mut steps = vec![(self.kt + 1).min(self.nt), self.nt / 2, self.nt];
        steps.sort_unstable();
        steps.dedup();
        steps
    }
}

/// The Hamiltonian series of `case` for a run of `nt` steps: the
/// equilibrium value at the index `0` of each series and the quenched
/// one from the index `1` on, as the solvers read them.
pub fn hamiltonian(case: &Case, nt: usize) -> LocalHamiltonian {
    let mut u = vec![case.u[1]; nt + 2];
    u[0] = case.u[0];
    SingleBand {
        mu: 0.0,
        u,
        eps_up: vec![EPS[0]; nt + 2],
        eps_do: vec![EPS[1]; nt + 2],
    }
}

/// The bath of `case` per spin in closed form on `grid`.
pub fn bath(case: &Case, grid: &Grid) -> [Bath; 2] {
    [
        Bath::new(case.levels[0].clone(), BETA, grid.h, grid.ntau),
        Bath::new(case.levels[1].clone(), BETA, grid.h, grid.ntau),
    ]
}

/// The free level `eps` on the contour of `grid` through its Dyson
/// equation, the way the dimer benches build their bath.
fn solved_level(grid: &Grid, contour: &Contour, eps: f64) -> ContourGreen {
    let mut g = ContourGreen::new(contour, Sign::Fermi, Complex::ZERO);
    let sig = ContourGreen::new(contour, Sign::Fermi, Complex::ZERO);
    let mut hf = TimeFunction::zeros(grid.nt, 1, 1);
    for tstp in -1..=(grid.nt as i64) {
        hf.block_mut(tstp)[0] = Complex::new(eps, 0.0);
    }
    dyson_mat(
        &mut g,
        &sig,
        0.0,
        &hf,
        BETA,
        grid.kt as i64,
        MatsubaraMethod::Fixpoint,
        true,
        None,
        1e-12,
    );
    dyson_start(&mut g, 0.0, &hf, &sig, BETA, grid.h, grid.kt as i64);
    for tstp in (grid.kt as i64 + 1)..=(grid.nt as i64) {
        dyson_timestep(tstp, &mut g, 0.0, &hf, &sig, BETA, grid.h, grid.kt as i64);
    }
    g
}

/// The coupling of `level` at the real time of index `t`.
fn coupling(level: &Level, t: usize) -> f64 {
    if t == 0 {
        level.v_initial
    } else {
        level.v_final
    }
}

/// The forward hybridization channel of the levels of one spin: the
/// Dyson-solved level of each of them, scaled by the product of its
/// couplings at the two times.
fn forward(grid: &Grid, contour: &Contour, levels: &[Level]) -> ContourGreen {
    let (nt, ntau) = (grid.nt as i64, grid.ntau as i64);
    let mut fwd = ContourGreen::new(contour, Sign::Fermi, Complex::ZERO);
    for level in levels {
        let g = solved_level(grid, contour, level.eps);
        for n in 0..=nt {
            for j in 0..=n {
                let w = Complex::new(
                    coupling(level, n as usize) * coupling(level, j as usize),
                    0.0,
                );
                let value =
                    fwd.ret.block(fwd.ret.idx(n, j))[0] + g.ret.block(g.ret.idx(n, j))[0] * w;
                fwd.ret.block_mut(fwd.ret.idx(n, j))[0] = value;
                let value =
                    fwd.less.block(fwd.less.idx(j, n))[0] + g.less.block(g.less.idx(j, n))[0] * w;
                fwd.less.block_mut(fwd.less.idx(j, n))[0] = value;
            }
            for m in 0..=ntau {
                let w = Complex::new(level.v_initial * coupling(level, n as usize), 0.0);
                let value = fwd.lmix.raw_block_at(n, m)[0] + g.lmix.raw_block_at(n, m)[0] * w;
                fwd.lmix.raw_block_at_mut(n, m)[0] = value;
            }
        }
        for m in 0..=ntau {
            let w = Complex::new(level.v_initial * level.v_initial, 0.0);
            let value = fwd.mat.block(m as usize)[0] + g.mat.block(m as usize)[0] * w;
            fwd.mat.block_mut(m as usize)[0] = value;
        }
    }
    fwd
}

/// The bath of `case` as the solvers of nQIST take it: the forward and
/// the backward hybridization channel of each spin, the latter built
/// from the former.
pub fn channels(grid: &Grid, case: &Case) -> Vec<(ContourGreen, ContourGreen)> {
    let contour = grid.contour();
    (0..2)
        .map(|spin| {
            let fwd = forward(grid, &contour, &case.levels[spin]);
            let mut cc = ContourGreen::new(&contour, Sign::Fermi, Complex::ZERO);
            set_bwd_from_fwd_mat(&mut cc, &fwd);
            for t in 0..=(grid.nt as i64) {
                set_bwd_from_fwd_tstp(t, &mut cc, &fwd);
            }
            (fwd, cc)
        })
        .collect()
}

/// The Green's function vertices, up and down.
pub fn vertices(hs: &HilbertSpace) -> [GfVertex; 2] {
    [
        GfVertex {
            op_ann_fl: hs.flavor(0, 0, false),
            op_cre_fl: hs.flavor(0, 0, true),
        },
        GfVertex {
            op_ann_fl: hs.flavor(0, 1, false),
            op_cre_fl: hs.flavor(0, 1, true),
        },
    ]
}

/// The hybridization channels of the bath pairs of [`channels`].
pub fn hybridizations<'a>(
    pairs: &'a [(ContourGreen, ContourGreen)],
    hs: &HilbertSpace,
) -> Vec<Hybridization<'a>> {
    let mut ints = Vec::new();
    for (spin, pair) in pairs.iter().enumerate() {
        ints.push(Hybridization {
            delta: &pair.0,
            op_cre_fl: hs.flavor(0, spin, true),
            op_ann_fl: hs.flavor(0, spin, false),
            fermion: true,
            backward: false,
        });
        ints.push(Hybridization {
            delta: &pair.1,
            op_cre_fl: hs.flavor(0, spin, false),
            op_ann_fl: hs.flavor(0, spin, true),
            fermion: true,
            backward: true,
        });
    }
    ints
}

/// The observables of one time step.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Observables {
    pub n_up: f64,
    pub n_dn: f64,
    pub docc: f64,
    pub e_int: f64,
}

/// The retarded and the lesser component of a Green's function on the
/// rows of the stored steps.
#[derive(Clone, Debug, PartialEq)]
pub struct TwoTime {
    steps: Vec<usize>,
    /// For each stored step, the offset of its row in `ret` and `less`.
    offsets: Vec<usize>,
    /// `G^R(n, j)` for each stored `n` and `j = 0..=n`.
    ret: Vec<Complex>,
    /// The lesser entry `G^<(j, n)` in the same order: the earlier
    /// time first, as KadanoffBaym stores the component.
    less: Vec<Complex>,
    /// `G^|(n, m)` for each stored `n` and `m = 0..=ntau`, the
    /// left-mixing component as KadanoffBaym stores it. The rows are
    /// empty unless they were built with [`Self::new_mixed`].
    left: Vec<Complex>,
    /// The number of the points of the imaginary axis that a row of
    /// `left` covers.
    ntau: usize,
}

impl TwoTime {
    /// The empty rows of the steps `steps`.
    pub fn new(steps: &[usize]) -> Self {
        let mut offsets = Vec::with_capacity(steps.len());
        let mut len = 0;
        for &n in steps {
            offsets.push(len);
            len += n + 1;
        }
        Self {
            steps: steps.to_vec(),
            offsets,
            ret: vec![Complex::ZERO; len],
            less: vec![Complex::ZERO; len],
            left: Vec::new(),
            ntau: 0,
        }
    }

    /// The empty rows of the steps `steps`, the left-mixing component
    /// of each row over the points `0..=ntau` of the imaginary axis.
    pub fn new_mixed(steps: &[usize], ntau: usize) -> Self {
        let mut rows = Self::new(steps);
        rows.left = vec![Complex::ZERO; steps.len() * (ntau + 1)];
        rows.ntau = ntau;
        rows
    }

    /// The number of stored rows.
    pub fn rows(&self) -> usize {
        self.steps.len()
    }

    /// The step of the stored row `k`.
    pub fn step(&self, k: usize) -> usize {
        self.steps[k]
    }

    /// The row `G^R(n, j)`, `j = 0..=n`, of the stored step `n`.
    pub fn ret(&self, k: usize) -> &[Complex] {
        &self.ret[self.offsets[k]..self.offsets[k] + self.steps[k] + 1]
    }

    /// The lesser entries `G^<(j, n)`, `j = 0..=n`, of the stored step
    /// `n`: the earlier time first, as KadanoffBaym stores the component.
    pub fn less(&self, k: usize) -> &[Complex] {
        &self.less[self.offsets[k]..self.offsets[k] + self.steps[k] + 1]
    }

    /// Stores the entries `G^R(n, j)` and `G^<(j, n)` of the stored step
    /// `k` at `j`.
    pub fn store(&mut self, k: usize, j: usize, ret: Complex, less: Complex) {
        let at = self.offsets[k] + j;
        self.ret[at] = ret;
        self.less[at] = less;
    }

    /// The left-mixing row `G^|(n, m)`, `m = 0..=ntau`, of the stored
    /// step `n`.
    pub fn left(&self, k: usize) -> &[Complex] {
        let width = self.ntau + 1;
        &self.left[k * width..(k + 1) * width]
    }

    /// Stores the entry `G^|(n, m)` of the stored step `k` at `m`.
    pub fn store_left(&mut self, k: usize, m: usize, value: Complex) {
        self.left[k * (self.ntau + 1) + m] = value;
    }
}

/// The state of a solver of nQIST at the end of a run.
#[derive(Clone)]
pub struct Frozen {
    pub case: Case,
    pub grid: Grid,
    pub solver: Solver,
    pub order: usize,
    /// The number of Matsubara steps of the equilibrium loop.
    pub iterations: usize,
    pub hs: HilbertSpace,
    pub ham: LocalHamiltonian,
    pub pp_mu: f64,
    /// The pseudo-particle propagators per sector.
    pub pp_g: Vec<PseudoGreen>,
    /// The pseudo-particle self-energies per sector, computed from the
    /// final propagators on every row.
    pub pp_sigma: Vec<PseudoGreen>,
    /// The bath per spin in closed form.
    pub bath: [Bath; 2],
    /// `G^M(tau_m)` per spin and Matsubara point at the end of the
    /// equilibrium loop.
    pub matsubara: Vec<Vec<f64>>,
    /// The observables per time step.
    pub observables: Vec<Observables>,
    /// The Green's functions per spin on the rows of `steps`.
    pub green: [TwoTime; 2],
}

/// The solver `solver` at the order `order` on `case` and `grid` after
/// its equilibrium loop.
struct Relaxed {
    run: ImpuritySolver,
    hs: HilbertSpace,
    /// `G^M(tau_m)` per spin and Matsubara point at the end of the loop.
    matsubara: Vec<Vec<f64>>,
    /// The number of Matsubara steps of the loop.
    iterations: usize,
}

/// Run the equilibrium loop of the solver `solver` at the order `order`
/// on `case` and `grid`: the Matsubara steps up to the one that changes
/// no Green's function more than [`CONVERGED`].
fn relax(case: &Case, grid: &Grid, solver: Solver, order: usize) -> Relaxed {
    let hs = build(1, SectorClass::SpinResolved);
    let ham = hamiltonian(case, grid.nt);
    let mut run = ImpuritySolver::with_solver(
        grid.nt,
        grid.ntau,
        BETA,
        grid.h,
        grid.kt,
        solver,
        order,
        hs.clone(),
        ham,
    );
    run.solve_atomic();
    let pairs = channels(grid, case);
    let verts = vertices(&hs);
    let ints = hybridizations(&pairs, &hs);
    let mut last: Vec<Vec<f64>> = Vec::new();
    let mut matsubara: Vec<Vec<f64>> = Vec::new();
    let mut iterations = 0usize;
    for iter in 1..=MAX_ITERATIONS {
        run.pp_step(-1, &ints);
        let g = run.get_spgf_mat(&verts, &ints);
        matsubara = g
            .iter()
            .map(|row| row.iter().map(|z| z.re).collect())
            .collect();
        iterations = iter;
        let settled = !last.is_empty()
            && last
                .iter()
                .flatten()
                .zip(matsubara.iter().flatten())
                .all(|(a, b)| (a - b).abs() < CONVERGED);
        if settled {
            break;
        }
        last = matsubara.clone();
    }
    Relaxed {
        run,
        hs,
        matsubara,
        iterations,
    }
}

/// Run the equilibrium loop of the solver `solver` at the order `order`
/// on `case` and `grid` and keep the state ([`Frozen`]): the Matsubara
/// steps of the loop and, for `Solver::Ppsc` and `Solver::Tci`, the
/// Matsubara self-energy computed once more from the solved propagators.
/// No real-time step is taken: the observables and the rows of the
/// Green's functions are empty, and [`deviations`] reports the Matsubara
/// component alone.
pub fn equilibrium(case: &Case, grid: &Grid, solver: Solver, order: usize) -> Frozen {
    let Relaxed {
        mut run,
        hs,
        matsubara,
        iterations,
    } = relax(case, grid, solver, order);
    let pairs = channels(grid, case);
    let ints = hybridizations(&pairs, &hs);
    if matches!(solver, Solver::Ppsc | Solver::Tci) {
        run.update_sigma(-1, &ints);
    }
    Frozen {
        case: case.clone(),
        grid: *grid,
        solver,
        order,
        iterations,
        hs,
        ham: hamiltonian(case, grid.nt),
        pp_mu: run.pp_mu,
        pp_g: run.pp_g.clone(),
        pp_sigma: run.pp_sigma.clone(),
        bath: bath(case, grid),
        matsubara,
        observables: Vec::new(),
        green: [TwoTime::new(&[]), TwoTime::new(&[])],
    }
}

/// Run the solver `solver` at the order `order` on `case` and `grid`
/// and keep its state ([`Frozen`]): the Matsubara steps of the
/// equilibrium loop, then the real-time steps, the observables and the
/// rows of the Green's functions of the steps `steps`, as the dimer
/// benches do; at the end the self-energy of every row is computed once
/// more from the solved propagators.
pub fn freeze(case: &Case, grid: &Grid, solver: Solver, order: usize, steps: &[usize]) -> Frozen {
    let Relaxed {
        mut run,
        hs,
        matsubara,
        iterations,
    } = relax(case, grid, solver, order);
    let pairs = channels(grid, case);
    let verts = vertices(&hs);
    let ints = hybridizations(&pairs, &hs);
    run.set_t0();
    for tstp in 0..=(grid.kt as i64) {
        run.pp_step(tstp, &ints);
    }
    for tstp in (grid.kt as i64 + 1)..=(grid.nt as i64) {
        run.extrapolate_timestep(tstp - 1);
        run.pp_step(tstp, &ints);
    }
    // The self-energy of the solved propagators on every row: the run
    // computes the row of a step from the extrapolated propagator of
    // that step. The Matsubara self-energy of `Solver::Xca` is the
    // solution of its engine, written back together with the
    // propagators.
    if matches!(solver, Solver::Ppsc | Solver::Tci) {
        run.update_sigma(-1, &ints);
    }
    for tstp in 0..=(grid.nt as i64) {
        run.update_sigma(tstp, &ints);
    }
    let mut observables = Vec::new();
    for tstp in 0..=(grid.nt as i64) {
        run.update_density_matrix(tstp);
        let obs = nqist::observable::update_exp_vals(&run, tstp);
        observables.push(Observables {
            n_up: obs.n_up,
            n_dn: obs.n_dn,
            docc: obs.docc,
            e_int: obs.e_int,
        });
    }
    let mut green = [
        TwoTime::new_mixed(steps, grid.ntau),
        TwoTime::new_mixed(steps, grid.ntau),
    ];
    for (k, &n) in steps.iter().enumerate() {
        let gf = run.get_spgf(&verts, n as i64, &ints);
        for mode in 0..2 {
            for j in 0..=n {
                green[mode].store(
                    k,
                    j,
                    gf[mode].ret.raw_block_at(n as i64, j as i64)[0],
                    gf[mode].less.raw_block_at(j as i64, n as i64)[0],
                );
            }
            for m in 0..=grid.ntau {
                green[mode].store_left(k, m, gf[mode].lmix.raw_block_at(0, m as i64)[0]);
            }
        }
    }
    Frozen {
        case: case.clone(),
        grid: *grid,
        solver,
        order,
        iterations,
        hs,
        ham: hamiltonian(case, grid.nt),
        pp_mu: run.pp_mu,
        pp_g: run.pp_g.clone(),
        pp_sigma: run.pp_sigma.clone(),
        bath: bath(case, grid),
        matsubara,
        observables,
        green,
    }
}

/// The bath levels of `case` for the exact diagonalization, before
/// (`after` unset) or after the quench.
fn ed_bath(case: &Case, after: bool) -> Vec<BathCoupling> {
    (0..2)
        .flat_map(|spin| {
            case.levels[spin].iter().map(move |l| BathCoupling {
                imp_mode: spin,
                eps: l.eps,
                v: if after { l.v_final } else { l.v_initial },
            })
        })
        .collect()
}

/// The exact-diagonalization references of a case: the equilibrium
/// Lehmann reference of the state before the quench and the unitary
/// evolution of the quench.
pub struct Reference {
    pub equilibrium: EdReference,
    pub evolution: EdEvolution,
}

/// The references of `case` on `grid`.
pub fn reference(case: &Case, grid: &Grid) -> Reference {
    let hs = build(1, SectorClass::SpinResolved);
    let ham = hamiltonian(case, grid.nt);
    let (before, after) = (ed_bath(case, false), ed_bath(case, true));
    let equilibrium = EdReference::build(&ham, &hs, &before, &[], BETA);
    let h0 = hamiltonian_at(&ham, &hs, &before, &[], -1);
    let h1 = hamiltonian_at(&ham, &hs, &after, &[], 0);
    let evolution = EdEvolution::build_quench(&h0, &h1, grid.nt, grid.h, BETA, &[0, 1]);
    Reference {
        equilibrium,
        evolution,
    }
}

fn size(z: Complex) -> f64 {
    z.re.hypot(z.im)
}

/// The worst deviations of a frozen state from the exact references.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Deviations {
    /// The largest `|G^M - G^M_ed|` over both spins and the interior
    /// Matsubara points (the endpoints carry the equal-time
    /// convention).
    pub matsubara: f64,
    /// The largest `|G - G_ed|` over the retarded and the lesser entry
    /// of the stored rows of both spins.
    pub realtime: f64,
    /// The largest drift of an observable since the time `0`.
    pub drift: f64,
}

/// The deviations of `frozen` from `reference`.
pub fn deviations(frozen: &Frozen, reference: &Reference) -> Deviations {
    let dtau = BETA / frozen.grid.ntau as f64;
    let mut matsubara = 0.0f64;
    for spin in 0..2 {
        for m in 1..frozen.grid.ntau {
            let tau = dtau * m as f64;
            let gap =
                (frozen.matsubara[spin][m] - reference.equilibrium.greens_tau(spin, tau)).abs();
            matsubara = matsubara.max(gap);
        }
    }
    let mut realtime = 0.0f64;
    for spin in 0..2 {
        for k in 0..frozen.green[spin].rows() {
            let n = frozen.green[spin].step(k);
            for j in 0..=n {
                let ret = frozen.green[spin].ret(k)[j];
                let less = frozen.green[spin].less(k)[j];
                realtime = realtime.max(size(ret - reference.evolution.greens_ret(spin, n, j)));
                realtime = realtime.max(size(less - reference.evolution.greens_les(spin, j, n)));
            }
        }
    }
    let drift = match frozen.observables.split_first() {
        Some((first, rest)) => rest.iter().fold(0.0f64, |worst, o| {
            worst
                .max((o.n_up - first.n_up).abs())
                .max((o.n_dn - first.n_dn).abs())
                .max((o.docc - first.docc).abs())
                .max((o.e_int - first.e_int).abs())
        }),
        None => 0.0,
    };
    Deviations {
        matsubara,
        realtime,
        drift,
    }
}
