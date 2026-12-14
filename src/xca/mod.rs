// Project : nQIST
// File    : src/xca/mod.rs
// Purpose : the arbitrary crossing approximation (XCA) of nQIST
//           (`Solver::Xca`): the equilibrium solver on the discrete
//           Lehmann representation (DLR) imaginary-time grid, the
//           real-time kernels of every order, and the bridge between
//           them and `ImpuritySolver`.

//! The arbitrary crossing approximation (XCA) of nQIST, the series of
//! `Solver::Xca`, in three parts.
//!
//! **The equilibrium solver on the DLR imaginary-time grid**, an
//! independent reimplementation of the algorithm of TRIQS/xca's
//! `BlockSparseSolver` (commit `35b0c59`): same equations, sign and
//! layout conventions, benchmarked against reference data generated
//! with it in `data/triqs_xca`. It calls no code of the native NCA/OCA
//! kernels ([`crate::ppsc`], [`crate::solver`]) and is imaginary-time only.
//!
//! * [`grid`] selects the DLR frequencies and imaginary-time nodes.
//! * [`imtime`] is the imaginary-time basis: node values, coefficients,
//!   evaluation and time-ordered convolution.
//! * the connected chord diagrams and their signs are enumerated by the
//!   shared [`crate::topology`], the skeleton chains by [`crate::skeleton`].
//! * [`sectors`] holds the Fock-space block structure, the block-sparse
//!   operators (the fundamental ones and composed ones) and the atomic
//!   propagator of a Hermitian `H_loc`.
//! * [`hyb`] is the hybridization in pole form.
//! * [`backbone`] describes one sum-of-exponentials-decomposed diagram.
//! * [`compress`] compresses a hybridization to a few poles, by the
//!   algorithm adapol runs for TRIQS/xca's `fit_hybridization`.
//! * [`evaluator`] evaluates the skeleton diagrams, order by order and
//!   topology by topology: the self-energy, the single-particle Green's
//!   function and one-time correlators of arbitrary operators.
//! * the LU solve of the Dyson equation is [`crate::linalg::lu_solve`]; the
//!   reference-family quadrature the real-time kernels share with the
//!   native kernels is [`crate::quad`].
//! * [`solver`] iterates the self-consistent pseudo-particle propagator,
//!   with the six normalization schemes of TRIQS/xca.
//! * [`spectral`] is the linear algebra of the compression: a one-sided
//!   Jacobi SVD, complex eigenvalues, the poles of a barycentric rational.
//! * [`boson`] is a bosonic line in pole form (a Holstein bath) with its
//!   kernel tables and sector-diagonal vertex.
//! * [`dmft`] runs Bethe-lattice DMFT with the solver.
//! * `analytic` (tests only) evaluates the bare diagrams in closed form.
//!
//! **The real-time kernels**, written independently of the NCA/OCA
//! kernels (the orders 1 and 2) and of every order through the chain
//! evaluator. The pseudo-particle ret slot stores the GREATER
//! component; `sgtr = ret - less*` reconstructs the greater of a
//! ContourGreen. The component accessors at the end of this file are
//! those of the real-time kernels.
//!
//! * `quad`      - the quadrature helpers (conv2b / Gregory / poly
//!                 sub-interval / Matsubara lowside),
//! * `skeleton`  - the XCA side of the skeletons: the arc chain of a
//!                 Green's function loop and the two-time correlator pairs
//!                 (the enumeration is the shared [`crate::skeleton`]),
//! * `twotime`   - the two-time separable line of a channel,
//! * `eval1`     - the order-1 (= NCA) self-energy kernel,
//! * `eval2`     - the order-2 (= OCA) self-energy kernel, scalar blocks,
//! * `eval2m`    - the order-2 self-energy kernel, matrix blocks,
//! * `green`     - the real-time single-particle Green's function,
//!                 orders 1 and 2,
//! * `arc`       - the contour arc of one output entry of a scalar
//!                 skeleton: its blocks, reads, cuts and weights,
//! * `chain`     - the chain evaluator of the orders >= 3 (blocks),
//! * `recursion` (tests only) - the reference recursion of the chain
//!                 evaluator (scalar blocks).
//!
//! **The bridge to [`crate::solver::ImpuritySolver`]**:
//! * [`impurity`] - the XCA side of `ImpuritySolver`: [`XcaSettings`],
//!   the equilibrium engine and the real-time entries of every order,
//!   the correlators.
//! * [`bridge`] - the model in the flavour classes of nQIST, the
//!   operators on the sectors, and the equilibrium engine behind
//!   [`Solver::Xca`](crate::solver::Solver::Xca).

#[cfg(test)]
#[path = "../../tests/units/xca/analytic.rs"]
mod analytic;
pub(crate) mod arc;
pub mod backbone;
pub mod boson;
pub mod bridge;
pub(crate) mod chain;
pub mod compress;
pub mod dmft;
pub(crate) mod eval1;
pub(crate) mod eval2;
pub(crate) mod eval2m;
pub mod evaluator;
pub(crate) mod green;
pub mod grid;
pub mod hyb;
pub mod impurity;
pub mod imtime;
pub(crate) mod quad;
#[cfg(test)]
#[path = "../../tests/units/xca/recursion.rs"]
pub(crate) mod recursion;
pub mod sectors;
pub(crate) mod skeleton;
pub mod solver;
pub mod spectral;
#[cfg(test)]
#[path = "../../tests/units/xca/testdata.rs"]
pub(crate) mod testdata;
#[cfg(test)]
#[path = "../../tests/units/xca/tests.rs"]
mod tests;

pub use impurity::XcaSettings;
pub(crate) mod twotime;

use kadanoffbaym::complex::Complex;
use kadanoffbaym::linalg::DenseMat;
use kadanoffbaym::types::{ContourGreen, PseudoGreen};

/// Greater component accessor identical to the reference `psc`
pub(crate) fn gtr(pp: &PseudoGreen, n: i64, j: i64) -> Complex {
    if j <= n {
        pp.ret.raw_block_at(n, j)[0]
    } else {
        -pp.ret.raw_block_at(j, n)[0].conj()
    }
}

/// Greater of a ContourGreen (`sgtr` semantics with the hermitian
/// fallback out of triangle).
pub(crate) fn gtr_c(g: &ContourGreen, n: i64, j: i64) -> Complex {
    if j < n {
        g.ret.raw_block_at(n, j)[0] - g.less.raw_block_at(j, n)[0].conj()
    } else if j == n {
        g.ret.raw_block_at(n, n)[0] + g.less.raw_block_at(n, n)[0]
    } else {
        -g.ret.raw_block_at(j, n)[0].conj() + g.less.raw_block_at(n, j)[0]
    }
}

/// Lesser of a ContourGreen (`sles` semantics).
pub(crate) fn les_c(g: &ContourGreen, j: i64, n: i64) -> Complex {
    if j <= n {
        g.less.raw_block_at(j, n)[0]
    } else {
        -g.less.raw_block_at(n, j)[0].conj()
    }
}

/// Lesser of a PseudoGreen (`pls` semantics).
pub(crate) fn les_pp(pp: &PseudoGreen, j: i64, n: i64) -> Complex {
    if j <= n {
        pp.less.raw_block_at(j, n)[0]
    } else {
        -pp.less.raw_block_at(n, j)[0].conj()
    }
}

/// tv component of a PseudoGreen (`ptv`).
pub(crate) fn tv_pp(pp: &PseudoGreen, n: i64, m: i64) -> Complex {
    pp.lmix.raw_block_at(n, m)[0]
}

/// vt component of a PseudoGreen (`pvt`).
pub(crate) fn vt_pp(pp: &PseudoGreen, tau: i64, t: i64) -> Complex {
    -Complex::new(pp.sign.as_i64() as f64, 0.0)
        * pp.lmix.raw_block_at(t, pp.ntau as i64 - tau)[0].conj()
}

/// [`gtr`] in blocks: the element `(mu, nu)` of the block, the
/// adjoint out of the triangle (the matrix `psc`).
pub(crate) fn gtr_el(pp: &PseudoGreen, n: i64, j: i64, mu: usize, nu: usize) -> Complex {
    let d = pp.size2;
    if j <= n {
        pp.ret.raw_block_at(n, j)[mu * d + nu]
    } else {
        -pp.ret.raw_block_at(j, n)[nu * d + mu].conj()
    }
}

/// [`les_pp`] in blocks: the element `(mu, nu)` of the block, the
/// adjoint out of the triangle (the matrix `pls`).
pub(crate) fn les_el(pp: &PseudoGreen, j: i64, n: i64, mu: usize, nu: usize) -> Complex {
    let d = pp.size2;
    if j <= n {
        pp.less.raw_block_at(j, n)[mu * d + nu]
    } else {
        -pp.less.raw_block_at(n, j)[nu * d + mu].conj()
    }
}

/// [`tv_pp`] in blocks: the element `(mu, nu)` of the block.
pub(crate) fn tv_el(pp: &PseudoGreen, n: i64, m: i64, mu: usize, nu: usize) -> Complex {
    pp.lmix.raw_block_at(n, m)[mu * pp.size2 + nu]
}

/// [`vt_pp`] in blocks: the element `(mu, nu)`, the adjoint of the
/// reflected block (the matrix `pvt`).
pub(crate) fn vt_el(pp: &PseudoGreen, tau: i64, t: i64, mu: usize, nu: usize) -> Complex {
    -Complex::new(pp.sign.as_i64() as f64, 0.0)
        * pp.lmix.raw_block_at(t, pp.ntau as i64 - tau)[nu * pp.size2 + mu].conj()
}

/// The scalar components of a bath line ([`gtr_c`], [`vt_c`], [`les_c`],
/// [`tv_c`]) as element reads: a bath line is a number, its block
/// holds the element `(0, 0)`.
pub(crate) fn gtr_c_el(g: &ContourGreen, n: i64, j: i64, mu: usize, nu: usize) -> Complex {
    debug_assert!(mu == 0 && nu == 0, "a bath line is a number");
    gtr_c(g, n, j)
}

/// [`gtr_c_el`] for [`vt_c`].
pub(crate) fn vt_c_el(g: &ContourGreen, tau: i64, t: i64, mu: usize, nu: usize) -> Complex {
    debug_assert!(mu == 0 && nu == 0, "a bath line is a number");
    vt_c(g, tau, t)
}

/// [`gtr_c_el`] for [`les_c`].
pub(crate) fn les_c_el(g: &ContourGreen, j: i64, n: i64, mu: usize, nu: usize) -> Complex {
    debug_assert!(mu == 0 && nu == 0, "a bath line is a number");
    les_c(g, j, n)
}

/// [`gtr_c_el`] for [`tv_c`].
pub(crate) fn tv_c_el(g: &ContourGreen, n: i64, m: i64, mu: usize, nu: usize) -> Complex {
    debug_assert!(mu == 0 && nu == 0, "a bath line is a number");
    tv_c(g, n, m)
}

/// Block read of the greater component `(n, j)`, `j <= n` (the ret
/// slot stores the greater one), for the matrix kernels.
pub(crate) fn gtr_blk(pp: &PseudoGreen, n: i64, j: i64) -> DenseMat {
    crate::ppsc::nca::pp_greater(pp, n, j)
}

/// Block read of the lesser component `(j, n)`, `j <= n` (stored).
pub(crate) fn les_blk(pp: &PseudoGreen, j: i64, n: i64) -> DenseMat {
    crate::ppsc::nca::pp_les(pp, j, n)
}

/// Block read of the mixed component `(n, m)`.
pub(crate) fn tv_blk(pp: &PseudoGreen, n: i64, m: i64) -> DenseMat {
    crate::ppsc::nca::pp_tv(pp, n, m)
}

/// tv component of a ContourGreen (`stv`, raw lmix read).
pub(crate) fn tv_c(g: &ContourGreen, n: i64, m: i64) -> Complex {
    g.lmix.raw_block_at(n, m)[0]
}

/// vt component of a ContourGreen (`svt`); the direct read the tests
/// compare the line against.
pub(crate) fn vt_c(g: &ContourGreen, tau: i64, t: i64) -> Complex {
    -Complex::new(g.sign.as_i64() as f64, 0.0)
        * g.lmix.raw_block_at(t, g.ntau as i64 - tau)[0].conj()
}
