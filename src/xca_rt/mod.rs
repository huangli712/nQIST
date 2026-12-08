// Project : nQIST (real-time XCA)
// File    : src/xca_rt/mod.rs
// Purpose : real-time XCA of nQIST (`Solver::Xca`): the real-time
//           self-energy and Green's function kernels on the two-time
//           separable lines of the hybridization channels, written
//           independently of the NCA / OCA kernels.
//
//           Layered as:
//             quad.rs      - the quadrature helpers (conv2b / Gregory /
//                            poly sub-interval / Matsubara lowside),
//             skeleton.rs  - the channel lines and the order-1 / order-2
//                            self-energy and Green's function skeletons
//                            of xca_rt,
//             twotime.rs   - the two-time separable line of a channel,
//             eval1.rs     - the order-1 (= NCA) self-energy kernel,
//             eval2.rs     - the order-2 (= OCA) self-energy kernel,
//                            scalar blocks,
//             eval2m.rs    - the order-2 self-energy kernel, matrix
//                            blocks,
//             green.rs     - the real-time single-particle Green's
//                            function, orders 1 and 2.
//
//           The pseudo-particle ret slot stores the GREATER
//           component; `sgtr = ret - less*` reconstructs the
//           greater of a ContourGreen.

pub(crate) mod arc;
pub(crate) mod chain;
pub(crate) mod eval1;
pub(crate) mod eval2;
pub(crate) mod eval2m;
pub(crate) mod green;
pub(crate) mod quad;
#[cfg(test)]
pub(crate) mod recursion;
pub(crate) mod skeleton;
#[cfg(test)]
mod tests;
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

/// Block read of the greater component `(n, j)`, `j <= n` (the ret
/// slot stores the greater one), for the matrix kernels.
pub(crate) fn gtr_blk(pp: &PseudoGreen, n: i64, j: i64) -> DenseMat {
    DenseMat::from_slice(pp.size1, pp.size2, pp.ret.raw_block_at(n, j))
}

/// Block read of the lesser component `(j, n)`, `j <= n` (stored).
pub(crate) fn les_blk(pp: &PseudoGreen, j: i64, n: i64) -> DenseMat {
    DenseMat::from_slice(pp.size1, pp.size2, pp.less.raw_block_at(j, n))
}

/// Block read of the mixed component `(n, m)`.
pub(crate) fn tv_blk(pp: &PseudoGreen, n: i64, m: i64) -> DenseMat {
    DenseMat::from_slice(pp.size1, pp.size2, pp.lmix.raw_block_at(n, m))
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
