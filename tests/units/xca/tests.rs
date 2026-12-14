// Project : nQIST (real-time XCA)
// File    : tests/units/xca/tests.rs
// Purpose : gates of the real-time XCA on the two-time separable
//           lines (the real-time route of `Solver::Xca`):
//             1. the order-1 and order-2 self-energy kernels against
//                the native NCA / OCA kernels: on the translation
//                invariant fixture bath, on a bath that is not
//                translation invariant, and with a phonon bath;
//             2. the order-1 and order-2 Green's function kernels
//                against the native ones;
//             3. the lines inside the solver: the self-energy rows on
//                a quenched bath, and the self-consistent Bethe quench
//                trajectory against the native one.
//
//           Input: steady (equilibrium) analytic propagators and a
//           two-site bath; every component filled consistently with
//           the accessors (greater = ret - less*, tv/vt through
//           lmix).

use crate::hilbert::{SectorClass, build};
use crate::ppsc::nca::Hybridization;
use kadanoffbaym::complex::Complex;
use kadanoffbaym::types::{Contour, ContourGreen, PseudoGreen, Sign};
use kadanoffbaym::weights::Integrator;

const BETA: f64 = 5.0;
const NTAU: usize = 64;
const KT: i64 = 5;
/// two-site bath: (v^2, eps)
const BATH: [(f64, f64); 2] = [(0.25, 0.5), (0.16, -0.8)];

struct Fixture {
    hs: crate::hilbert::HilbertSpace,
    pp_g: Vec<PseudoGreen>,
    d1: ContourGreen,
    contour: Contour,
    h: f64,
    nt: usize,
}

/// Whether both parts of a complex number are finite (a NaN would be
/// ignored by `f64::max`).
fn finite(z: Complex) -> bool {
    z.re.is_finite() && z.im.is_finite()
}

/// Steady analytic input: atomic pseudo-particle propagators and the
/// two-site bath with ret(greater)/less/tv/mat components all filled.
fn setup_at(h_step: f64, nt: usize) -> Fixture {
    setup_at_tau(h_step, nt, NTAU)
}

/// [`setup_at`] with an explicit Matsubara grid size.
fn setup_at_tau(h_step: f64, nt: usize, ntau: usize) -> Fixture {
    let hs = build(1, SectorClass::SpinResolved);
    let energies = [0.0, -1.5, -1.5, 0.0];
    let mut z = 0.0;
    for &e in &energies {
        z += (-BETA * e).exp();
    }
    let pp_mu = -z.ln() / BETA;
    let contour = Contour::new(nt as i64, ntau as i64, 1, 1, h_step * nt as f64, BETA);
    let dtau = BETA / ntau as f64;
    let f_b = |eps: f64| 1.0 / (1.0 + (BETA * eps).exp());
    let mut pp_g = Vec::new();
    for s in 0..4 {
        let mut g = PseudoGreen::new(&contour, hs.sectors[s].sig, Complex::ZERO);
        let n_s = (-BETA * (energies[s] - pp_mu)).exp();
        let de = energies[s] - pp_mu;
        for n in 0..=nt as i64 {
            for jj in 0..=n {
                let dt = h_step * (n - jj) as f64;
                let e = (-Complex::I * de * dt).exp();
                g.ret.block_mut(g.ret.idx(n, jj))[0] = Complex::new(0.0, -1.0) * (1.0 + n_s) * e;
                g.less.block_mut(g.less.idx(jj, n))[0] = Complex::new(0.0, 1.0) * n_s * e;
            }
            for m in 0..=(ntau as i64) {
                let tau = dtau * m as f64;
                let e = (-Complex::I * de * h_step * n as f64).exp();
                g.lmix.raw_block_at_mut(n, m)[0] =
                    Complex::new(0.0, 1.0) * (1.0 + n_s) * e * Complex::new((-de * tau).exp(), 0.0);
            }
        }
        // the Matsubara component through `lmix(0, m) = i xi mat[ntau - m]`
        for m in 0..=(ntau as i64) {
            let tau = dtau * m as f64;
            g.mat.raw_mut()[m as usize] = Complex::new(
                hs.sectors[s].sig.as_i64() as f64 * (1.0 + n_s) * (-de * (BETA - tau)).exp(),
                0.0,
            );
        }
        pp_g.push(g);
    }
    let mut d1 = ContourGreen::new(&contour, Sign::Fermi, Complex::ZERO);
    for n in 0..=nt as i64 {
        for jj in 0..=n {
            let dt = h_step * (n - jj) as f64;
            let mut gtr = Complex::ZERO;
            let mut les = Complex::ZERO;
            for &(v2, eps) in &BATH {
                let e = (-Complex::I * eps * dt).exp();
                gtr += Complex::new(0.0, -1.0) * v2 * (1.0 - f_b(eps)) * e;
                les += Complex::new(0.0, 1.0) * v2 * f_b(eps) * e;
            }
            d1.ret.block_mut(d1.ret.idx(n, jj))[0] = gtr;
            d1.less.block_mut(d1.less.idx(jj, n))[0] = les;
        }
        for m in 0..=(ntau as i64) {
            let tau = dtau * m as f64;
            let mut tv = Complex::ZERO;
            for &(v2, eps) in &BATH {
                let e = (-Complex::I * eps * h_step * n as f64).exp();
                tv += Complex::new(0.0, 1.0)
                    * v2
                    * (1.0 - f_b(eps))
                    * e
                    * Complex::new((-eps * tau).exp(), 0.0);
            }
            d1.lmix.raw_block_at_mut(n, m)[0] = tv;
        }
    }
    // the Matsubara component through `tv(tau, 0) = i sign mat[ntau - m]`
    for m in 0..=(ntau as i64) {
        let tau = dtau * m as f64;
        let mut val = 0.0;
        for &(v2, eps) in &BATH {
            val -= v2 * (1.0 - f_b(eps)) * (-eps * (BETA - tau)).exp();
        }
        d1.mat.raw_mut()[m as usize] = Complex::new(val, 0.0);
    }
    Fixture {
        hs,
        pp_g,
        d1,
        contour,
        h: h_step,
        nt,
    }
}

impl Fixture {
    fn pp_ints(&self) -> [Hybridization<'_>; 4] {
        let cua = self.hs.flavor(0, 0, false);
        let cuc = self.hs.flavor(0, 0, true);
        let cda = self.hs.flavor(0, 1, false);
        let cdc = self.hs.flavor(0, 1, true);
        [
            Hybridization {
                delta: &self.d1,
                op_cre_fl: cuc,
                op_ann_fl: cua,
                fermion: true,
                backward: false,
            },
            Hybridization {
                delta: &self.d1,
                op_cre_fl: cua,
                op_ann_fl: cuc,
                fermion: true,
                backward: true,
            },
            Hybridization {
                delta: &self.d1,
                op_cre_fl: cdc,
                op_ann_fl: cda,
                fermion: true,
                backward: false,
            },
            Hybridization {
                delta: &self.d1,
                op_cre_fl: cda,
                op_ann_fl: cdc,
                fermion: true,
                backward: true,
            },
        ]
    }

    fn sigma_buffers(&self) -> Vec<PseudoGreen> {
        (0..self.hs.ns())
            .map(|s| PseudoGreen::new(&self.contour, self.hs.sectors[s].sig, Complex::ZERO))
            .collect()
    }
}

// ------------------------------------------------------------------
// multi-band (norb = 2) rt fixtures + anchors
// ------------------------------------------------------------------

/// Two-band rt fixture: 9 matrix sectors (Fock-basis data rotated
/// by a fixed per-sector orthogonal basis V - GENUINELY matrix
/// blocks, not diagonal) + 8 scalar channels (4 distinct (v2, eps)
/// baths and their backward mirrors). Fill conventions mirror
/// setup_at exactly (ret (n,j) n>=j; less (j,n) j<=n; lmix (n,m));
/// propagator weights are Boltzmann with the partition-function
/// pp_mu over ALL sectors. Both the stock and the separated
/// evaluators read the SAME data, so the anchors isolate the
/// assembly layer.
pub(crate) struct Setup2b {
    pub hs: crate::hilbert::HilbertSpace,
    pub pp_g: Vec<PseudoGreen>,
    pub deltas: Vec<ContourGreen>,
    pub deltas_cc: Vec<ContourGreen>,
    pub h: f64,
    pub beta: f64,
    pub nt: usize,
    pub ntau: usize,
}

pub(crate) const NT2: usize = 24;
pub(crate) const NTAU2: usize = 48;
pub(crate) const BETA2: f64 = 5.0;
pub(crate) const H2: f64 = 0.1;
pub(crate) const KT2: i64 = 5;

pub(crate) fn setup_2b() -> Setup2b {
    setup_2b_vs(1.0)
}

/// `setup_2b` with the bath couplings scaled (`v2 -> v2 * v2scale`);
/// the fixed-state V-scaling gate compares evaluations at two
/// scales (the fit layer is linear in the data, so the poles are
/// identical and the coefficients scale exactly).
pub(crate) fn setup_2b_vs(v2scale: f64) -> Setup2b {
    use crate::hamilton::LocalHamiltonian::TwoBand;
    use kadanoffbaym::linalg::eigh;
    let hs = build(2, SectorClass::SpinResolved);
    let ns = hs.ns();
    let dtau = BETA2 / NTAU2 as f64;
    let contour = Contour::new(NT2 as i64, NTAU2 as i64, 1, 1, H2 * NT2 as f64, BETA2);
    let ham = TwoBand {
        mu: 0.0,
        u: vec![2.0; NT2 + 2],
        j: vec![0.4; NT2 + 2],
        delta: vec![0.8; NT2 + 2],
        bz: vec![0.0; NT2 + 2],
    };
    // eigen-decomposition per sector + the partition pp_mu over ALL
    // atomic eigenvalues (the atomic-limit convention, hamilton.rs)
    let mut all_evals: Vec<Vec<f64>> = Vec::new();
    let mut rots: Vec<kadanoffbaym::linalg::DenseMat> = Vec::new();
    for sec in 0..ns {
        let h0 = ham.sector_block(&hs, sec, -1);
        let dim = hs.sectors[sec].dim;
        let (evals, _) = eigh(&h0);
        // a DIFFERENT deterministic symmetric generator -> a fixed
        // orthogonal rotation V (full matrix data, not diagonal)
        let mut genm = kadanoffbaym::linalg::DenseMat::zeros(dim);
        for i in 0..dim {
            for j in 0..dim {
                // symmetric generator (eigh asserts Hermitianness):
                // symmetrized pair product + symmetric ij coupling
                let s = 0.3 * (((i + 2) * (j + 3) + (j + 2) * (i + 3)) as f64) * 0.5
                    + 0.11 * (i as f64) * (j as f64);
                genm.set(
                    i,
                    j,
                    Complex::new(s + if i == j { (i + 1) as f64 } else { 0.0 }, 0.0),
                );
            }
        }
        let (_, v) = eigh(&genm);
        all_evals.push(evals);
        rots.push(v);
    }
    let mut z = 0.0f64;
    for ev in &all_evals {
        for &e in ev {
            z += (-BETA2 * e).exp();
        }
    }
    let pp_mu = -z.ln() / BETA2;
    // V diag(x_a) V^dag scattered into a dim x dim block
    let vdiag =
        |v: &kadanoffbaym::linalg::DenseMat, dim: usize, xa: &[Complex], out: &mut [Complex]| {
            for r in 0..dim {
                for c in 0..dim {
                    let mut acc = Complex::ZERO;
                    for (a, &x) in xa.iter().enumerate() {
                        acc += v.get(r, a) * x * v.get(c, a).conj();
                    }
                    out[r * dim + c] = acc;
                }
            }
        };
    let mut pp_g = Vec::new();
    for sec in 0..ns {
        let dim = hs.sectors[sec].dim;
        let evals = &all_evals[sec];
        let v = &rots[sec];
        let n_a: Vec<f64> = evals
            .iter()
            .map(|&e| (-BETA2 * (e - pp_mu)).exp())
            .collect();
        let csec = Contour::new(
            NT2 as i64,
            NTAU2 as i64,
            dim as i64,
            dim as i64,
            H2 * NT2 as f64,
            BETA2,
        );
        let mut g = PseudoGreen::new(&csec, hs.sectors[sec].sig, Complex::ZERO);
        let mut xa = vec![Complex::ZERO; dim];
        for m in 0..=(NTAU2 as i64) {
            for (a, x) in xa.iter_mut().enumerate() {
                *x = Complex::new(-(dtau * m as f64 * evals[a]).exp(), 0.0);
            }
            vdiag(v, dim, &xa, g.mat.block_mut(m as usize));
        }
        for nn in 0..=(NT2 as i64) {
            for jj in 0..=nn {
                let dt = H2 * (nn - jj) as f64;
                for (a, x) in xa.iter_mut().enumerate() {
                    *x = Complex::new(0.0, -1.0)
                        * (1.0 + n_a[a])
                        * (-Complex::I * evals[a] * dt).exp();
                }
                vdiag(v, dim, &xa, g.ret.block_mut(g.ret.idx(nn, jj)));
                for (a, x) in xa.iter_mut().enumerate() {
                    *x = Complex::new(0.0, 1.0) * n_a[a] * (-Complex::I * evals[a] * dt).exp();
                }
                vdiag(v, dim, &xa, g.less.block_mut(g.less.idx(jj, nn)));
            }
            for m in 0..=(NTAU2 as i64) {
                let tau = dtau * m as f64;
                for (a, x) in xa.iter_mut().enumerate() {
                    *x = Complex::new(0.0, 1.0)
                        * (1.0 + n_a[a])
                        * (-Complex::I * evals[a] * H2 * nn as f64).exp()
                        * Complex::new((-evals[a] * tau).exp(), 0.0);
                }
                vdiag(v, dim, &xa, g.lmix.raw_block_at_mut(nn, m));
            }
        }
        pp_g.push(g);
    }
    // 4 distinct scalar baths + backward mirrors (fill pattern
    // mirrors setup_at; the backward channels carry the conjugate
    // data with the mirrored Matsubara component)
    let bath2: [(f64, f64); 4] = [
        (0.25 * v2scale, 0.5),
        (0.16 * v2scale, -0.8),
        (0.2 * v2scale, 1.1),
        (0.09 * v2scale, -0.4),
    ];
    let f_b = |eps: f64| 1.0 / (1.0 + (BETA2 * eps).exp());
    let mut deltas = Vec::new();
    let mut deltas_cc = Vec::new();
    for &(v2, eps) in bath2.iter() {
        let mut d1 = ContourGreen::new(&contour, Sign::Fermi, Complex::ZERO);
        let mut d1c = ContourGreen::new(&contour, Sign::Fermi, Complex::ZERO);
        for nn in 0..=(NT2 as i64) {
            for jj in 0..=nn {
                let dt = H2 * (nn - jj) as f64;
                let e = (-Complex::I * eps * dt).exp();
                let gq = Complex::new(0.0, -1.0) * v2 * (1.0 - f_b(eps)) * e;
                let lq = Complex::new(0.0, 1.0) * v2 * f_b(eps) * e;
                d1.ret.block_mut(d1.ret.idx(nn, jj))[0] += gq;
                d1.less.block_mut(d1.less.idx(jj, nn))[0] += lq;
                d1c.ret.block_mut(d1c.ret.idx(nn, jj))[0] += lq;
                d1c.less.block_mut(d1c.less.idx(jj, nn))[0] += gq;
            }
            for m in 0..=(NTAU2 as i64) {
                let tau = dtau * m as f64;
                let e = (-Complex::I * eps * H2 * nn as f64).exp();
                let tv = Complex::new(0.0, 1.0)
                    * v2
                    * (1.0 - f_b(eps))
                    * e
                    * Complex::new((-eps * tau).exp(), 0.0);
                d1.lmix.raw_block_at_mut(nn, m)[0] += tv;
                d1c.lmix.raw_block_at_mut(nn, m)[0] += tv.conj();
                let mt = -v2 * (-eps * (BETA2 - tau)).exp() / (1.0 + (-BETA2 * eps).exp());
                let mtc = Complex::new(mt, 0.0);
                d1.mat.block_mut(m as usize)[0] += mtc;
                d1c.mat.block_mut(m as usize)[0] -= mtc;
            }
        }
        deltas.push(d1);
        deltas_cc.push(d1c);
    }
    Setup2b {
        hs,
        pp_g,
        deltas,
        deltas_cc,
        h: H2,
        beta: BETA2,
        nt: NT2,
        ntau: NTAU2,
    }
}

impl Setup2b {
    /// Channels in the dmft::get_pp_ints_multi layout: per (orb, spin)
    /// a forward (d1) + backward (d1c) pair; bath index = 2*orb+spin.
    pub fn pp_ints(&self) -> Vec<Hybridization<'_>> {
        let mut out = Vec::new();
        for orb in 0..2usize {
            for spin in 0..2usize {
                let ix = 2 * orb + spin;
                let c = self.hs.flavor(orb, spin, false);
                let a = self.hs.flavor(orb, spin, true);
                out.push(Hybridization {
                    delta: &self.deltas[ix],
                    op_cre_fl: a,
                    op_ann_fl: c,
                    fermion: true,
                    backward: false,
                });
                out.push(Hybridization {
                    delta: &self.deltas_cc[ix],
                    op_cre_fl: c,
                    op_ann_fl: a,
                    fermion: true,
                    backward: true,
                });
            }
        }
        out
    }

    pub fn sigma_buffers(&self) -> Vec<PseudoGreen> {
        (0..self.hs.ns())
            .map(|sec| {
                let dim = self.hs.sectors[sec].dim as i64;
                let csec = Contour::new(
                    self.nt as i64,
                    self.ntau as i64,
                    dim,
                    dim,
                    self.h * self.nt as f64,
                    self.beta,
                );
                PseudoGreen::new(&csec, self.hs.sectors[sec].sig, Complex::ZERO)
            })
            .collect()
    }
}

// ------------------------------------------------------------------
// two-time separable lines through the order-1 / order-2 kernels:
// the general-bath route (`twotime::TwoTimeLine::new_svd`) must
// reproduce the stock NCA/OCA kernels on the raw data, for the
// translation-invariant fixture baths and for a bath that is not.
// ------------------------------------------------------------------

/// `src` with every real-time component multiplied by a smooth factor
/// depending on BOTH times (order-one deviations from time
/// translation invariance, not itself separable). The factors are
/// symmetric in the two times, so the Hermitian mirror of the triangle
/// stays the smooth continuation of the data, as for a physical bath.
fn modulated_bath(src: &ContourGreen, nt: usize, ntau: usize, h: f64, beta: f64) -> ContourGreen {
    let mut d = src.clone();
    let dtau = beta / ntau as f64;
    for n in 0..=nt as i64 {
        for j in 0..=n {
            let (tn, tj) = (h * n as f64, h * j as f64);
            let f = 1.0 + 0.3 * (0.2 * tn * tj + 0.4).cos();
            let idx = d.ret.idx(n, j);
            let v = d.ret.raw_block_at(n, j)[0];
            d.ret.block_mut(idx)[0] = v * f;
            let idx = d.less.idx(j, n);
            let v = d.less.raw_block_at(j, n)[0];
            d.less.block_mut(idx)[0] = v * f;
        }
        for m in 0..=ntau as i64 {
            let tau = dtau * m as f64;
            let g = 1.0 + 0.2 * (0.17 * h * n as f64).sin() * (-0.05 * tau).exp();
            let v = d.lmix.raw_block_at(n, m)[0];
            d.lmix.raw_block_at_mut(n, m)[0] = v * g;
        }
    }
    d
}

/// The single-band four channels of `dmft::get_pp_ints` on the bath `d`.
fn ints_on<'a>(d: &'a ContourGreen, hs: &crate::hilbert::HilbertSpace) -> [Hybridization<'a>; 4] {
    let cua = hs.flavor(0, 0, false);
    let cuc = hs.flavor(0, 0, true);
    let cda = hs.flavor(0, 1, false);
    let cdc = hs.flavor(0, 1, true);
    [
        Hybridization {
            delta: d,
            op_cre_fl: cuc,
            op_ann_fl: cua,
            fermion: true,
            backward: false,
        },
        Hybridization {
            delta: d,
            op_cre_fl: cua,
            op_ann_fl: cuc,
            fermion: true,
            backward: true,
        },
        Hybridization {
            delta: d,
            op_cre_fl: cdc,
            op_ann_fl: cda,
            fermion: true,
            backward: false,
        },
        Hybridization {
            delta: d,
            op_cre_fl: cda,
            op_ann_fl: cdc,
            fermion: true,
            backward: true,
        },
    ]
}

/// Worst relative deviation of the ret / less / lmix entries of row
/// `n` between two self-energy buffers, over every sector and block
/// entry.
fn worst_deviation(sig_ref: &[PseudoGreen], sig_x: &[PseudoGreen], n: i64, ntau: i64) -> f64 {
    let mut worst = 0.0f64;
    for s in 0..sig_ref.len() {
        for j in 0..=n {
            for (a, b) in sig_ref[s]
                .ret
                .raw_block_at(n, j)
                .iter()
                .zip(sig_x[s].ret.raw_block_at(n, j))
            {
                worst = worst.max((*a - *b).abs() / a.abs().max(1e-9));
            }
            for (a, b) in sig_ref[s]
                .less
                .raw_block_at(j, n)
                .iter()
                .zip(sig_x[s].less.raw_block_at(j, n))
            {
                worst = worst.max((*a - *b).abs() / a.abs().max(1e-9));
            }
        }
        for m in 0..=ntau {
            for (a, b) in sig_ref[s]
                .lmix
                .raw_block_at(n, m)
                .iter()
                .zip(sig_x[s].lmix.raw_block_at(n, m))
            {
                worst = worst.max((*a - *b).abs() / a.abs().max(1e-9));
            }
        }
    }
    worst
}

/// A Holstein bath on the grid of a fixture: the free oscillator at
/// `omega0 = 1` scaled by the coupling `g = 0.3` and by 1/2 (the
/// vertex is fed twice, once per channel), with its backward partner.
fn phonon_bath(
    nt: usize,
    ntau: usize,
    beta: f64,
    h: f64,
    hs: &crate::hilbert::HilbertSpace,
) -> crate::ppsc::nca::BosonBath {
    let mut d0 = crate::boson::green_from_eps_phonon(nt, ntau, beta, h, 1.0);
    crate::boson::scale_phonon(&mut d0, &vec![0.3; nt + 2]);
    crate::boson::scale_boson_propagator(&mut d0, 0.5);
    let mut d0_cc = crate::boson::green_from_eps_phonon(nt, ntau, beta, h, 1.0);
    crate::boson::set_bwd_from_fwd_boson_mat(&mut d0_cc, &d0);
    for t in 0..=nt as i64 {
        crate::boson::set_bwd_from_fwd_boson_tstp(t, &mut d0_cc, &d0);
    }
    crate::ppsc::nca::BosonBath {
        d0,
        d0_cc,
        blocks: crate::boson::docc_blocks(hs),
    }
}

/// [`phonon_bath`] with its vertex blocks replaced by the ones of the
/// phonon vertex `vertex`.
fn phonon_bath_on(
    nt: usize,
    ntau: usize,
    beta: f64,
    h: f64,
    hs: &crate::hilbert::HilbertSpace,
    vertex: PhononVertex,
) -> crate::ppsc::nca::BosonBath {
    let mut bath = phonon_bath(nt, ntau, beta, h, hs);
    if let PhononVertex::Density = vertex {
        bath.blocks = density_blocks(hs);
    }
    bath
}

/// The boson channels through the two-time lines: the order-1 kernel
/// against the native NCA kernel plus its boson addition (scalar path).
#[test]
fn twotime_m1_matches_nca_holstein() {
    use super::eval1::add_sigma_tstp_xca1_twotime;
    let fx = setup_at(0.1, 48);
    let pp_ints = fx.pp_ints();
    let bath = phonon_bath(fx.nt, NTAU, BETA, fx.h, &fx.hs);
    let n = 40i64;
    let mut sig_ref = fx.sigma_buffers();
    let mut sig_x = fx.sigma_buffers();
    crate::ppsc::nca::accumulate_sigma_tstp(
        n,
        &crate::ppsc::nca::build_sigma_diagrams(&fx.hs, &pp_ints),
        &fx.pp_g,
        &mut sig_ref,
    );
    crate::ppsc::nca::add_boson_sigma_tstp(n, &bath, &fx.pp_g, &mut sig_ref);
    let lines = crate::skeleton::lines(&pp_ints, Some(&bath));
    for d in &crate::skeleton::sigma1(&fx.hs, &lines) {
        add_sigma_tstp_xca1_twotime(n, d, &fx.pp_g, 1e-12, 48, &mut sig_x);
    }
    let worst = worst_deviation(&sig_ref, &sig_x, n, NTAU as i64);
    eprintln!("m=1 two-time line vs NCA + Holstein: worst rel dev {worst:.3e}");
    assert!(
        worst < 1.0e-9,
        "m=1 two-time line vs NCA + Holstein deviation {worst}"
    );
}

/// The boson channels through the two-time lines: the order-2 kernel
/// against the native OCA kernel with the boson channels (scalar path).
#[test]
fn twotime_m2_matches_oca_holstein() {
    use super::eval2::add_sigma_tstp_xca2_twotime;
    let fx = setup_at(0.1, 48);
    let pp_ints = fx.pp_ints();
    let bath = phonon_bath(fx.nt, NTAU, BETA, fx.h, &fx.hs);
    let n = 40i64;
    let integ = Integrator::new(KT);
    let channels = crate::ppsc::oca::channels_with_bath(&pp_ints, Some(&bath));
    let diagrams = crate::ppsc::oca::build_sigma_diagrams_oca_channels(&fx.hs, &channels);
    let lines = crate::skeleton::lines(&pp_ints, Some(&bath));
    let skel = crate::skeleton::sigma2(&fx.hs, &lines);
    let mut sig_ref = fx.sigma_buffers();
    let mut sig_x = fx.sigma_buffers();
    for (d, s) in diagrams.iter().zip(&skel) {
        crate::ppsc::oca::add_sigma_tstp_oca(n, d, &fx.pp_g, BETA, fx.h, KT, &integ, &mut sig_ref);
        add_sigma_tstp_xca2_twotime(
            n, s, &fx.pp_g, BETA, fx.h, KT, &integ, 1e-12, 48, &mut sig_x,
        );
    }
    let worst = worst_deviation(&sig_ref, &sig_x, n, NTAU as i64);
    eprintln!("m=2 two-time line vs OCA + Holstein: worst rel dev {worst:.3e}");
    assert!(
        worst < 1.0e-8,
        "m=2 two-time line vs OCA + Holstein deviation {worst}"
    );
}

/// The boson channels through the two-time lines on the two-band
/// fixture: the MATRIX path of the order-1 kernel against the native
/// NCA kernel plus its boson addition.
#[test]
fn twotime_m1_matches_nca_holstein_twoband() {
    use super::eval1::add_sigma_tstp_xca1_twotime;
    let fx = setup_2b();
    let pp_ints = fx.pp_ints();
    let bath = phonon_bath(fx.nt, fx.ntau as usize, BETA2, fx.h, &fx.hs);
    let n = 20i64;
    let mut sig_ref = fx.sigma_buffers();
    let mut sig_x = fx.sigma_buffers();
    crate::ppsc::nca::accumulate_sigma_tstp(
        n,
        &crate::ppsc::nca::build_sigma_diagrams(&fx.hs, &pp_ints),
        &fx.pp_g,
        &mut sig_ref,
    );
    crate::ppsc::nca::add_boson_sigma_tstp(n, &bath, &fx.pp_g, &mut sig_ref);
    let lines = crate::skeleton::lines(&pp_ints, Some(&bath));
    for d in &crate::skeleton::sigma1(&fx.hs, &lines) {
        add_sigma_tstp_xca1_twotime(n, d, &fx.pp_g, 1e-12, NT2, &mut sig_x);
    }
    let worst = worst_deviation(&sig_ref, &sig_x, n, fx.ntau as i64);
    eprintln!("m=1 two-time line vs NCA + Holstein (two-band): worst rel dev {worst:.3e}");
    assert!(
        worst < 1.0e-9,
        "m=1 two-time line vs NCA + Holstein deviation {worst}"
    );
}

/// The boson channels through the two-time lines on the two-band
/// fixture: the MATRIX path of the order-2 kernel against the native
/// OCA kernel with the boson channels.
#[test]
fn twotime_m2_matches_oca_holstein_twoband() {
    use super::eval2::add_sigma_tstp_xca2_twotime;
    let fx = setup_2b();
    let pp_ints = fx.pp_ints();
    let bath = phonon_bath(fx.nt, fx.ntau as usize, BETA2, fx.h, &fx.hs);
    let n = 20i64;
    let integ = Integrator::new(KT2);
    let channels = crate::ppsc::oca::channels_with_bath(&pp_ints, Some(&bath));
    let diagrams = crate::ppsc::oca::build_sigma_diagrams_oca_channels(&fx.hs, &channels);
    let lines = crate::skeleton::lines(&pp_ints, Some(&bath));
    let skel = crate::skeleton::sigma2(&fx.hs, &lines);
    let mut sig_ref = fx.sigma_buffers();
    let mut sig_x = fx.sigma_buffers();
    for (d, s) in diagrams.iter().zip(&skel) {
        crate::ppsc::oca::add_sigma_tstp_oca(
            n,
            d,
            &fx.pp_g,
            BETA2,
            fx.h,
            KT2,
            &integ,
            &mut sig_ref,
        );
        add_sigma_tstp_xca2_twotime(
            n, s, &fx.pp_g, BETA2, fx.h, KT2, &integ, 1e-12, NT2, &mut sig_x,
        );
    }
    let worst = worst_deviation(&sig_ref, &sig_x, n, fx.ntau as i64);
    eprintln!("m=2 two-time line vs OCA + Holstein (two-band): worst rel dev {worst:.3e}");
    assert!(
        worst < 1.0e-8,
        "m=2 two-time line vs OCA + Holstein deviation {worst}"
    );
}

/// Worst deviation of the ret / less / lmix entries of the Green's
/// function step `b` against `a`, relative to the largest entry of `a`.
fn worst_green_deviation(
    a: &kadanoffbaym::types::GreenTimeStep,
    b: &kadanoffbaym::types::GreenTimeStep,
    n: i64,
) -> f64 {
    let (mut scale, mut worst) = (0.0f64, 0.0f64);
    let mut see = |x: Complex, y: Complex| {
        scale = scale.max(x.abs());
        worst = worst.max((x - y).abs());
    };
    for j in 0..=n {
        for (x, y) in a
            .ret
            .raw_block_at(n, j)
            .iter()
            .zip(b.ret.raw_block_at(n, j))
        {
            see(*x, *y);
        }
        for (x, y) in a
            .less
            .raw_block_at(j, n)
            .iter()
            .zip(b.less.raw_block_at(j, n))
        {
            see(*x, *y);
        }
    }
    for m in 0..=(a.ntau as i64) {
        for (x, y) in a
            .lmix
            .raw_block_at(0, m)
            .iter()
            .zip(b.lmix.raw_block_at(0, m))
        {
            see(*x, *y);
        }
    }
    worst / scale
}

/// The up-spin vertices of the orbitals `0..norb`.
fn verts_up(hs: &crate::hilbert::HilbertSpace, norb: usize) -> Vec<crate::ppsc::nca::GfVertex> {
    (0..norb)
        .map(|orb| crate::ppsc::nca::GfVertex {
            op_ann_fl: hs.flavor(orb, 0, false),
            op_cre_fl: hs.flavor(orb, 0, true),
        })
        .collect()
}

/// An empty fermionic Green's function step.
fn empty_green_step(
    c: &kadanoffbaym::types::Contour,
    n: i64,
) -> kadanoffbaym::types::GreenTimeStep {
    kadanoffbaym::types::GreenTimeStep::new(c, n, kadanoffbaym::types::Sign::Fermi, Complex::ZERO)
}

/// Worst deviation of the order-2 vertex correction accumulated through
/// every skeleton on the two-time line against the native OCA kernel.
#[allow(clippy::too_many_arguments)]
fn green_m2_deviation(
    c: &kadanoffbaym::types::Contour,
    n: i64,
    hs: &crate::hilbert::HilbertSpace,
    pp_g: &[PseudoGreen],
    verts: &[crate::ppsc::nca::GfVertex],
    pp_ints: &[Hybridization],
    bath: Option<&crate::ppsc::nca::BosonBath>,
    beta: f64,
    h: f64,
    kt: i64,
    max_rank: usize,
) -> f64 {
    let integ = Integrator::new(kt);
    let channels = crate::ppsc::oca::channels_with_bath(pp_ints, bath);
    let diagrams = crate::ppsc::oca::build_gf_diagrams_oca_channels(hs, verts, &channels);
    let lines = crate::skeleton::lines(pp_ints, bath);
    let skel = crate::skeleton::green2(hs, verts, &lines);
    assert_eq!(diagrams.len(), skel.len(), "skeleton count");
    let (mut want, mut got) = (empty_green_step(c, n), empty_green_step(c, n));
    for (d, s) in diagrams.iter().zip(&skel) {
        crate::ppsc::oca::add_gf_tstp_oca(n, d, pp_g, beta, h, kt, &integ, &mut want);
        super::green::add_green_tstp_2_twotime(
            n, s, pp_g, beta, h, kt, &integ, 1.0e-12, max_rank, &mut got,
        );
    }
    worst_green_deviation(&want, &got, n)
}

#[test]
fn green_m1_matches_nca() {
    let fx = setup_at(0.1, 48);
    let verts = verts_up(&fx.hs, 1);
    let n = 40i64;
    let want = crate::ppsc::nca::gf_tstp(&fx.contour, n, &fx.hs, &fx.pp_g, &verts);
    let got = super::green::bare_green_tstp(&fx.contour, n, &fx.hs, &fx.pp_g, &verts);
    let worst = worst_green_deviation(&want[0], &got[0], n);
    eprintln!("order-1 Green's function vs NCA: worst rel dev {worst:.3e}");
    assert!(
        worst < 1.0e-12,
        "order-1 Green's function deviates from NCA by {worst}"
    );
}

#[test]
fn green_m1_matches_nca_twoband() {
    let fx = setup_2b();
    let verts = verts_up(&fx.hs, 2);
    let n = 20i64;
    let contour = Contour::new(NT2 as i64, NTAU2 as i64, 1, 1, H2 * NT2 as f64, BETA2);
    let want = crate::ppsc::nca::gf_tstp(&contour, n, &fx.hs, &fx.pp_g, &verts);
    let got = super::green::bare_green_tstp(&contour, n, &fx.hs, &fx.pp_g, &verts);
    let worst = (0..verts.len())
        .map(|v| worst_green_deviation(&want[v], &got[v], n))
        .fold(0.0f64, f64::max);
    eprintln!("order-1 Green's function vs NCA (two-band): worst rel dev {worst:.3e}");
    assert!(
        worst < 1.0e-12,
        "order-1 two-band Green's function deviates from NCA by {worst}"
    );
}

#[test]
fn green_m2_matches_oca() {
    let fx = setup_at(0.1, 48);
    let pp_ints = fx.pp_ints();
    let verts = verts_up(&fx.hs, 1);
    let worst = green_m2_deviation(
        &fx.contour,
        40,
        &fx.hs,
        &fx.pp_g,
        &verts,
        &pp_ints,
        None,
        BETA,
        fx.h,
        KT,
        48,
    );
    eprintln!("order-2 Green's function correction vs OCA: worst rel dev {worst:.3e}");
    assert!(
        worst < 1.0e-9,
        "order-2 Green's function correction deviates from OCA by {worst}"
    );
}

#[test]
fn green_m2_matches_oca_on_a_non_translation_invariant_bath() {
    let fx = setup_at(0.1, 48);
    let d = modulated_bath(&fx.d1, fx.nt, NTAU, fx.h, BETA);
    let pp_ints = ints_on(&d, &fx.hs);
    let verts = verts_up(&fx.hs, 1);
    let worst = green_m2_deviation(
        &fx.contour,
        40,
        &fx.hs,
        &fx.pp_g,
        &verts,
        &pp_ints,
        None,
        BETA,
        fx.h,
        KT,
        48,
    );
    eprintln!(
        "order-2 Green's function correction vs OCA (modulated bath): worst rel dev {worst:.3e}"
    );
    assert!(
        worst < 1.0e-9,
        "order-2 Green's function correction on a modulated bath deviates from OCA by {worst}"
    );
}

#[test]
fn green_m2_matches_oca_twoband() {
    let fx = setup_2b();
    let pp_ints = fx.pp_ints();
    let verts = verts_up(&fx.hs, 2);
    let contour = Contour::new(NT2 as i64, NTAU2 as i64, 1, 1, H2 * NT2 as f64, BETA2);
    let worst = green_m2_deviation(
        &contour, 20, &fx.hs, &fx.pp_g, &verts, &pp_ints, None, BETA2, fx.h, KT2, NT2,
    );
    eprintln!("order-2 Green's function correction vs OCA (two-band): worst rel dev {worst:.3e}");
    assert!(
        worst < 1.0e-9,
        "order-2 two-band Green's function correction deviates from OCA by {worst}"
    );
}

#[test]
fn green_m2_matches_oca_holstein() {
    let fx = setup_at(0.1, 48);
    let pp_ints = fx.pp_ints();
    let bath = phonon_bath(fx.nt, NTAU, BETA, fx.h, &fx.hs);
    let verts = verts_up(&fx.hs, 1);
    let worst = green_m2_deviation(
        &fx.contour,
        40,
        &fx.hs,
        &fx.pp_g,
        &verts,
        &pp_ints,
        Some(&bath),
        BETA,
        fx.h,
        KT,
        48,
    );
    eprintln!("order-2 Green's function correction vs OCA (Holstein): worst rel dev {worst:.3e}");
    assert!(
        worst < 1.0e-9,
        "order-2 Green's function correction with a phonon bath deviates from OCA by {worst}"
    );
}

#[test]
fn twotime_m1_matches_nca_realtime() {
    use super::eval1::add_sigma_tstp_xca1_twotime;
    let fx = setup_at(0.1, 48);
    let pp_ints = fx.pp_ints();
    let n = 40i64;
    let diagrams = crate::ppsc::nca::build_sigma_diagrams(&fx.hs, &pp_ints);
    let skel = crate::skeleton::sigma1(&fx.hs, &crate::skeleton::lines(&pp_ints, None));
    let mut sig_ref = fx.sigma_buffers();
    let mut sig_x = fx.sigma_buffers();
    crate::ppsc::nca::accumulate_sigma_tstp(n, &diagrams, &fx.pp_g, &mut sig_ref);
    for d in &skel {
        add_sigma_tstp_xca1_twotime(n, d, &fx.pp_g, 1e-12, 48, &mut sig_x);
    }
    let worst = worst_deviation(&sig_ref, &sig_x, n, NTAU as i64);
    eprintln!("m=1 two-time line vs NCA: worst rel dev {worst:.3e}");
    assert!(worst < 1.0e-9, "m=1 two-time line vs NCA deviation {worst}");
}

#[test]
fn twotime_m1_matches_nca_on_a_non_translation_invariant_bath() {
    use super::eval1::add_sigma_tstp_xca1_twotime;
    let fx = setup_at(0.1, 48);
    let n = 40i64;
    let d = modulated_bath(&fx.d1, fx.nt, NTAU, fx.h, BETA);
    let pp_ints = ints_on(&d, &fx.hs);
    let diagrams = crate::ppsc::nca::build_sigma_diagrams(&fx.hs, &pp_ints);
    let skel = crate::skeleton::sigma1(&fx.hs, &crate::skeleton::lines(&pp_ints, None));
    let mut sig_ref = fx.sigma_buffers();
    let mut sig_x = fx.sigma_buffers();
    crate::ppsc::nca::accumulate_sigma_tstp(n, &diagrams, &fx.pp_g, &mut sig_ref);
    let mut ranks = (0usize, 0usize, 0usize);
    let mut residuals = [0.0f64; 3];
    for c in &pp_ints {
        let line = super::twotime::TwoTimeLine::new_svd(c.delta, n as usize, 1e-12, 48);
        let r = line.ranks();
        ranks = (ranks.0.max(r.0), ranks.1.max(r.1), ranks.2.max(r.2));
        let res = line.relative_residuals();
        for (a, b) in residuals.iter_mut().zip(res) {
            *a = a.max(b);
        }
    }
    for d in &skel {
        add_sigma_tstp_xca1_twotime(n, d, &fx.pp_g, 1e-12, 48, &mut sig_x);
    }
    let worst = worst_deviation(&sig_ref, &sig_x, n, NTAU as i64);
    eprintln!(
        "m=1 two-time line vs NCA on a modulated bath: ranks {ranks:?}, residuals {residuals:?}, worst rel dev {worst:.3e}"
    );
    assert!(worst < 1.0e-9, "m=1 two-time line vs NCA deviation {worst}");
}

#[test]
fn twotime_m2_matches_oca_realtime() {
    use super::eval2::add_sigma_tstp_xca2_twotime;
    let fx = setup_at(0.1, 48);
    let pp_ints = fx.pp_ints();
    let n = 40i64;
    let integ = Integrator::new(KT);
    let diagrams = crate::ppsc::oca::build_sigma_diagrams_oca(&fx.hs, &pp_ints);
    let skel = crate::skeleton::sigma2(&fx.hs, &crate::skeleton::lines(&pp_ints, None));
    let mut sig_ref = fx.sigma_buffers();
    let mut sig_x = fx.sigma_buffers();
    for (d, s) in diagrams.iter().zip(&skel) {
        crate::ppsc::oca::add_sigma_tstp_oca(n, d, &fx.pp_g, BETA, fx.h, KT, &integ, &mut sig_ref);
        add_sigma_tstp_xca2_twotime(
            n, s, &fx.pp_g, BETA, fx.h, KT, &integ, 1e-12, 48, &mut sig_x,
        );
    }
    let worst = worst_deviation(&sig_ref, &sig_x, n, NTAU as i64);
    eprintln!("m=2 two-time line vs OCA: worst rel dev {worst:.3e}");
    assert!(worst < 1.0e-8, "m=2 two-time line vs OCA deviation {worst}");
}

#[test]
fn twotime_m2_matches_oca_on_a_non_translation_invariant_bath() {
    use super::eval2::add_sigma_tstp_xca2_twotime;
    let fx = setup_at(0.1, 48);
    let n = 40i64;
    let d = modulated_bath(&fx.d1, fx.nt, NTAU, fx.h, BETA);
    let pp_ints = ints_on(&d, &fx.hs);
    let integ = Integrator::new(KT);
    let diagrams = crate::ppsc::oca::build_sigma_diagrams_oca(&fx.hs, &pp_ints);
    let skel = crate::skeleton::sigma2(&fx.hs, &crate::skeleton::lines(&pp_ints, None));
    let mut sig_ref = fx.sigma_buffers();
    let mut sig_x = fx.sigma_buffers();
    for (d, s) in diagrams.iter().zip(&skel) {
        crate::ppsc::oca::add_sigma_tstp_oca(n, d, &fx.pp_g, BETA, fx.h, KT, &integ, &mut sig_ref);
        add_sigma_tstp_xca2_twotime(
            n, s, &fx.pp_g, BETA, fx.h, KT, &integ, 1e-12, 48, &mut sig_x,
        );
    }
    let worst = worst_deviation(&sig_ref, &sig_x, n, NTAU as i64);
    eprintln!("m=2 two-time line vs OCA on a modulated bath: worst rel dev {worst:.3e}");
    assert!(worst < 1.0e-8, "m=2 two-time line vs OCA deviation {worst}");
}

#[test]
fn twotime_m1_matches_nca_realtime_twoband() {
    // the MATRIX path of the order-1 kernel through the two-time
    // lines of the two-band fixture
    use super::eval1::add_sigma_tstp_xca1_twotime;
    let fx = setup_2b();
    let pp_ints = fx.pp_ints();
    let n = 20i64;
    let diagrams = crate::ppsc::nca::build_sigma_diagrams(&fx.hs, &pp_ints);
    let skel = crate::skeleton::sigma1(&fx.hs, &crate::skeleton::lines(&pp_ints, None));
    let mut sig_ref = fx.sigma_buffers();
    let mut sig_x = fx.sigma_buffers();
    crate::ppsc::nca::accumulate_sigma_tstp(n, &diagrams, &fx.pp_g, &mut sig_ref);
    for d in &skel {
        add_sigma_tstp_xca1_twotime(n, d, &fx.pp_g, 1e-12, NT2, &mut sig_x);
    }
    let worst = worst_deviation(&sig_ref, &sig_x, n, fx.ntau as i64);
    eprintln!("m=1 two-time line vs NCA (two-band): worst rel dev {worst:.3e}");
    assert!(worst < 1.0e-9, "m=1 two-time line vs NCA deviation {worst}");
}

#[test]
fn twotime_m2_matches_oca_realtime_twoband() {
    // the MATRIX path of the order-2 kernel (eval2m) through the
    // two-time lines of the two-band fixture
    use super::eval2::add_sigma_tstp_xca2_twotime;
    let fx = setup_2b();
    let pp_ints = fx.pp_ints();
    let n = 20i64;
    let integ = Integrator::new(KT2);
    let channels = crate::ppsc::oca::channels_with_bath(&pp_ints, None);
    let diagrams = crate::ppsc::oca::build_sigma_diagrams_oca_channels(&fx.hs, &channels);
    let skel = crate::skeleton::sigma2(&fx.hs, &crate::skeleton::lines(&pp_ints, None));
    let mut sig_ref = fx.sigma_buffers();
    let mut sig_x = fx.sigma_buffers();
    for (d, s) in diagrams.iter().zip(&skel) {
        crate::ppsc::oca::add_sigma_tstp_oca(
            n,
            d,
            &fx.pp_g,
            BETA2,
            fx.h,
            KT2,
            &integ,
            &mut sig_ref,
        );
        add_sigma_tstp_xca2_twotime(
            n, s, &fx.pp_g, BETA2, fx.h, KT2, &integ, 1e-12, NT2, &mut sig_x,
        );
    }
    let worst = worst_deviation(&sig_ref, &sig_x, n, fx.ntau as i64);
    eprintln!("m=2 two-time line vs OCA (two-band): worst rel dev {worst:.3e}");
    assert!(worst < 1.0e-8, "m=2 two-time line vs OCA deviation {worst}");
}

// ------------------------------------------------------------------
// the two-time separable lines inside the solver (the real-time
// route of `Solver::Xca`, orders 1 and 2): the real-time self-energy
// reads the bath as it is
// stored, so the route has to reproduce the native NCA/OCA kernels on
// a bath that is not translation invariant and to carry a
// self-consistent non-equilibrium DMFT (the Bethe quench) to the same
// trajectory.
// ------------------------------------------------------------------

/// Two-site bath with a coupling quench: `Delta(t, t') = amp(t) amp(t')
/// x the free correlator`, `V -> V/sqrt(2)` at `t > 0`, so the bath is
/// not translation invariant. Returns `(d1, d1c)` with the backward
/// partner filled like the fixtures above.
fn twotime_quenched_bath(
    nt: usize,
    ntau: usize,
    beta: f64,
    h: f64,
) -> (ContourGreen, ContourGreen) {
    let contour = Contour::new(nt as i64, ntau as i64, 1, 1, h * nt as f64, beta);
    let dtau = beta / ntau as f64;
    let f_b = |eps: f64| 1.0 / (1.0 + (beta * eps).exp());
    let amp = |t: i64| if t == 0 { 1.0 } else { 0.5f64.sqrt() };
    let mut d1 = ContourGreen::new(&contour, Sign::Fermi, Complex::ZERO);
    let mut d1c = ContourGreen::new(&contour, Sign::Fermi, Complex::ZERO);
    for n in 0..=nt as i64 {
        for j in 0..=n {
            let dt = h * (n - j) as f64;
            let a = amp(n) * amp(j);
            let (mut g, mut l) = (Complex::ZERO, Complex::ZERO);
            for &(v2, eps) in &BATH {
                let e = (-Complex::I * eps * dt).exp();
                g += Complex::new(0.0, -1.0) * v2 * a * (1.0 - f_b(eps)) * e;
                l += Complex::new(0.0, 1.0) * v2 * a * f_b(eps) * e;
            }
            d1.ret.block_mut(d1.ret.idx(n, j))[0] = g;
            d1.less.block_mut(d1.less.idx(j, n))[0] = l;
            d1c.ret.block_mut(d1c.ret.idx(n, j))[0] = l;
            d1c.less.block_mut(d1c.less.idx(j, n))[0] = g;
        }
        for m in 0..=(ntau as i64) {
            let tau = dtau * m as f64;
            let a = amp(n);
            let mut tv = Complex::ZERO;
            for &(v2, eps) in &BATH {
                let e = (-Complex::I * eps * h * n as f64).exp();
                tv += Complex::new(0.0, 1.0)
                    * v2
                    * a
                    * (1.0 - f_b(eps))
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
        for &(v2, eps) in &BATH {
            val += Complex::new(
                -v2 * ((-(beta - t) * eps).exp() / (1.0 + (-beta * eps).exp())),
                0.0,
            );
        }
        d1.mat.block_mut(i)[0] = val;
    }
    // backward Matsubara: Delta_cc(tau) = -Delta(beta - tau)
    for i in 0..=ntau {
        let fwd = d1.mat.block((ntau - i) as usize)[0];
        d1c.mat.block_mut(i)[0] = -fwd;
    }
    (d1, d1c)
}

/// Single-band solver at `order`: `Solver::Ppsc` (the native kernels)
/// or `Solver::Xca`, whose real-time self-energy goes through the
/// two-time lines at the tolerance 1e-12.
fn twotime_solver(
    nt: usize,
    ntau: usize,
    beta: f64,
    h: f64,
    order: usize,
    twotime: bool,
) -> crate::solver::ImpuritySolver {
    use crate::hamilton::LocalHamiltonian::SingleBand;
    let make = || {
        (
            build(1, SectorClass::SpinResolved),
            SingleBand {
                mu: 0.0,
                u: vec![0.0; nt + 2],
                eps_up: vec![-1.0; nt + 2],
                eps_do: vec![0.0; nt + 2],
            },
        )
    };
    if twotime {
        let (hs, ham) = make();
        let mut s = crate::solver::ImpuritySolver::with_solver(
            nt,
            ntau,
            beta,
            h,
            5,
            crate::solver::Solver::Xca,
            order,
            hs,
            ham,
        );
        s.rt_twotime_tol = 1.0e-12;
        s
    } else {
        let (hs, ham) = make();
        crate::solver::ImpuritySolver::new(nt, ntau, beta, h, 5, order, hs, ham)
    }
}

/// The four hybridization channels of the single-band fixtures over
/// `(d1, d1c)`.
fn twotime_pp_ints<'a>(
    hs: &crate::hilbert::HilbertSpace,
    d1: &'a ContourGreen,
    d1c: &'a ContourGreen,
) -> [Hybridization<'a>; 4] {
    let cua = hs.flavor(0, 0, false);
    let cuc = hs.flavor(0, 0, true);
    let cda = hs.flavor(0, 1, false);
    let cdc = hs.flavor(0, 1, true);
    [
        Hybridization {
            delta: d1,
            op_cre_fl: cuc,
            op_ann_fl: cua,
            fermion: true,
            backward: false,
        },
        Hybridization {
            delta: d1c,
            op_cre_fl: cua,
            op_ann_fl: cuc,
            fermion: true,
            backward: true,
        },
        Hybridization {
            delta: d1,
            op_cre_fl: cdc,
            op_ann_fl: cda,
            fermion: true,
            backward: false,
        },
        Hybridization {
            delta: d1c,
            op_cre_fl: cda,
            op_ann_fl: cdc,
            fermion: true,
            backward: true,
        },
    ]
}

/// The equilibrium state of `src` (propagator, self-energy, density
/// matrix and pseudo-particle chemical potential) on `dst`.
fn copy_equilibrium_state(
    dst: &mut crate::solver::ImpuritySolver,
    src: &crate::solver::ImpuritySolver,
) {
    dst.pp_g = src.pp_g.clone();
    dst.pp_sigma = src.pp_sigma.clone();
    dst.rho = src.rho.clone();
    dst.pp_mu = src.pp_mu;
}

/// One pass of the single-band Bethe driver (`run_equilibrium` ->
/// `run_start_window` -> `run_realtime`, the path of
/// `examples/hubbard_bethe.rs`) at `order`, through the native kernels
/// (`Solver::Ppsc`) or through the two-time lines of `Solver::Xca` in
/// real time (tolerance 1e-12), from the same native equilibrium
/// state: the equilibrium of `Solver::Xca` is the DLR engine, a
/// different discretization of the same equations. Returns the local
/// Green's function,
/// the bath, the double occupancy per step and the seconds of the
/// real-time stage.
fn twotime_run_bethe(
    case: &str,
    order: usize,
    twotime: bool,
) -> (ContourGreen, ContourGreen, Vec<f64>, f64) {
    twotime_run_bethe_observed(case, order, twotime, 1.0e-12, |_, _| {})
}

/// [`twotime_run_bethe`] with the tolerance `tol` of the two-time lines
/// and `on_step` called after every real-time step, with the step and
/// the solver (a diagnostic of the lines).
fn twotime_run_bethe_observed(
    case: &str,
    order: usize,
    twotime: bool,
    tol: f64,
    mut on_step: impl FnMut(i64, &crate::solver::ImpuritySolver),
) -> (ContourGreen, ContourGreen, Vec<f64>, f64) {
    use crate::dmft::{run_equilibrium, run_realtime, run_start_window};
    use crate::hamilton::LocalHamiltonian::SingleBand;
    use crate::io::CaseConfig;
    let cfg = CaseConfig::from_str(case).unwrap();
    let mut u = vec![cfg.u[0]; cfg.nt + 2];
    u[0] = cfg.u0;
    let eps_up = vec![cfg.eps[0]; cfg.nt + 2];
    let eps_do = eps_up.clone();
    let make = || {
        (
            build(1, SectorClass::SpinResolved),
            SingleBand {
                mu: cfg.mu,
                u: u.clone(),
                eps_up: eps_up.clone(),
                eps_do: eps_do.clone(),
            },
        )
    };
    let (hs, ham) = make();
    let mut solver = crate::solver::ImpuritySolver::new(
        cfg.nt, cfg.ntau, cfg.beta, cfg.h, cfg.kt, order, hs, ham,
    );
    let (_log, mut gloc, mut delta, mut delta_cc) =
        run_equilibrium(&mut solver, cfg.linear_mixing, cfg.errmax, cfg.itermax);
    if twotime {
        let (hs, ham) = make();
        let mut xca = crate::solver::ImpuritySolver::with_solver(
            cfg.nt,
            cfg.ntau,
            cfg.beta,
            cfg.h,
            cfg.kt,
            crate::solver::Solver::Xca,
            order,
            hs,
            ham,
        );
        xca.rt_twotime_tol = tol;
        copy_equilibrium_state(&mut xca, &solver);
        solver = xca;
    }
    let _start = run_start_window(
        &mut solver,
        &mut gloc,
        &mut delta,
        &mut delta_cc,
        cfg.errmax,
        cfg.itermax,
    );
    let mut docc = Vec::new();
    let t0 = std::time::Instant::now();
    run_realtime(
        &mut solver,
        &mut gloc,
        &mut delta,
        &mut delta_cc,
        cfg.iter_rtime,
        (cfg.kt + 1) as i64,
        cfg.nt as i64,
        |tstp, s, _, _| {
            docc.push(crate::observable::update_exp_vals(s, tstp).docc);
            on_step(tstp, s);
        },
    );
    (gloc, delta, docc, t0.elapsed().as_secs_f64())
}

/// Largest `|a - b|` over ret / less / lmix / mat relative to the
/// largest `|a|` (1 x 1 blocks).
fn twotime_green_dev(a: &ContourGreen, b: &ContourGreen) -> f64 {
    fn acc(scale: &mut f64, worst: &mut f64, x: Complex, y: Complex) {
        *scale = scale.max(x.abs());
        *worst = worst.max((x - y).abs());
    }
    let (nt, ntau) = (a.nt as i64, a.ntau as i64);
    let (mut scale, mut worst) = (0.0f64, 0.0f64);
    for n in 0..=nt {
        for j in 0..=n {
            acc(
                &mut scale,
                &mut worst,
                a.ret.raw_block_at(n, j)[0],
                b.ret.raw_block_at(n, j)[0],
            );
            acc(
                &mut scale,
                &mut worst,
                a.less.raw_block_at(j, n)[0],
                b.less.raw_block_at(j, n)[0],
            );
        }
        for m in 0..=ntau {
            acc(
                &mut scale,
                &mut worst,
                a.lmix.raw_block_at(n, m)[0],
                b.lmix.raw_block_at(n, m)[0],
            );
        }
    }
    for m in 0..=ntau {
        acc(
            &mut scale,
            &mut worst,
            a.mat.block(m as usize)[0],
            b.mat.block(m as usize)[0],
        );
    }
    worst / scale
}

#[test]
fn solver_twotime_matches_native_on_a_quenched_bath() {
    // the solver's real-time self-energy through the two-time lines
    // (`Solver::Xca`) against the native NCA / OCA kernels
    // (`Solver::Ppsc`), orders 1 and 2, on a bath that is not
    // translation invariant: the same sigma rows on the same states,
    // up to the factorization tolerance
    let (nt, ntau, beta, h) = (40usize, 64usize, 5.0f64, 0.05f64);
    let (d1, d1c) = twotime_quenched_bath(nt, ntau, beta, h);
    for order in [1usize, 2] {
        let mut sa = twotime_solver(nt, ntau, beta, h, order, false);
        let mut sb = twotime_solver(nt, ntau, beta, h, order, true);
        sa.solve_atomic();
        let pp_ints = twotime_pp_ints(&sa.hs, &d1, &d1c);
        for _ in 0..5 {
            sa.pp_step(-1, &pp_ints);
        }
        // the same Matsubara state on both solvers: the Matsubara step
        // of `Solver::Xca` is the DLR engine, a different discretization
        // of the same equations, so only the real-time kernels are
        // compared here
        copy_equilibrium_state(&mut sb, &sa);
        sa.set_t0();
        sb.set_t0();
        let mut scale = 0.0f64;
        let mut worst = 0.0f64;
        for tstp in 0..=8i64 {
            sa.pp_step(tstp, &pp_ints);
            sb.pp_step(tstp, &pp_ints);
            for s in 0..4usize {
                for j in 0..=tstp {
                    for (x, y) in [
                        (
                            sa.pp_sigma[s].ret.raw_block_at(tstp, j)[0],
                            sb.pp_sigma[s].ret.raw_block_at(tstp, j)[0],
                        ),
                        (
                            sa.pp_sigma[s].less.raw_block_at(j, tstp)[0],
                            sb.pp_sigma[s].less.raw_block_at(j, tstp)[0],
                        ),
                    ] {
                        scale = scale.max(x.abs());
                        worst = worst.max((x - y).abs());
                    }
                }
                for m in 0..=ntau as i64 {
                    let x = sa.pp_sigma[s].lmix.raw_block_at(tstp, m)[0];
                    let y = sb.pp_sigma[s].lmix.raw_block_at(tstp, m)[0];
                    scale = scale.max(x.abs());
                    worst = worst.max((x - y).abs());
                }
            }
        }
        eprintln!(
            "order {order}: two-time vs the native kernels on a quenched bath: sigma {worst:.3e} of {scale:.3e}"
        );
        assert!(
            worst < 1.0e-13 * scale,
            "order {order}: two-time vs the native kernels: sigma {worst:.3e} of {scale:.3e}"
        );
    }
}

/// `data/ppsc/quench_u35` on a small grid (the interaction quench
/// U 3.0 -> 3.5, `t_max = 1.2`).
const TWOTIME_QUENCH_CASE: &str = "nt = 24
ntau = 64
beta = 5.0
h = 0.05
itermax = 200
errmax = 1e-8
iter_rtime = 4
kt = 5
order = 1
nomp = 1
store_pp = false
linear_mixing = 0.5
read_eq_sym = false
read_rt_sym = false
read_state_from_file = false
mu = 0.0
U0 = 3.0
U = 3.5
eps = 0.0
";

#[test]
fn rt_bethe_quench_dmft_twotime_matches_native() {
    // self-consistent non-equilibrium DMFT: the Bethe bath of the
    // U 3.0 -> 3.5 quench is not translation invariant, and the
    // two-time trajectory has to be the native NCA / OCA one (from the
    // same equilibrium state)
    for order in [1usize, 2] {
        let (ga, _da, docc_a, secs_a) = twotime_run_bethe(TWOTIME_QUENCH_CASE, order, false);
        let (gb, _db, docc_b, secs_b) = twotime_run_bethe(TWOTIME_QUENCH_CASE, order, true);
        let dev_g = twotime_green_dev(&ga, &gb);
        let dev_d = docc_a
            .iter()
            .zip(&docc_b)
            .map(|(x, y)| (x - y).abs())
            .fold(0.0f64, f64::max);
        eprintln!(
            "order {order}: Bethe quench U 3.0 -> 3.5, two-time vs native: G {dev_g:.3e}, docc {dev_d:.3e} (docc {:.6} -> {:.6}); real-time stage {secs_b:.1} s vs {secs_a:.1} s",
            docc_b[0],
            docc_b[docc_b.len() - 1]
        );
        assert!(dev_g < 1.0e-10, "order {order}: G {dev_g:.3e}");
        assert!(dev_d < 1.0e-9, "order {order}: docc {dev_d:.3e}");
    }
}

#[test]
fn rt_bethe_unquenched_dmft_twotime_is_stationary() {
    // no quench (U stays 3.0): the two-time route keeps the state
    // stationary and equal to the native trajectory
    let case = TWOTIME_QUENCH_CASE.replace("U = 3.5", "U = 3.0");
    for order in [1usize, 2] {
        let (ga, _da, docc_a, _secs_a) = twotime_run_bethe(&case, order, false);
        let (gb, _db, docc_b, _secs_b) = twotime_run_bethe(&case, order, true);
        let dev_g = twotime_green_dev(&ga, &gb);
        let dev_d = docc_a
            .iter()
            .zip(&docc_b)
            .map(|(x, y)| (x - y).abs())
            .fold(0.0f64, f64::max);
        let drift_a = docc_a
            .iter()
            .map(|d| (d - docc_a[0]).abs())
            .fold(0.0f64, f64::max);
        let drift_b = docc_b
            .iter()
            .map(|d| (d - docc_b[0]).abs())
            .fold(0.0f64, f64::max);
        eprintln!(
            "order {order}: no quench, two-time vs native: G {dev_g:.3e}, docc {dev_d:.3e}; docc drift {drift_b:.3e} vs native {drift_a:.3e} (docc {:.6})",
            docc_b[0]
        );
        assert!(dev_g < 1.0e-10, "order {order}: G {dev_g:.3e}");
        assert!(dev_d < 1.0e-9, "order {order}: docc {dev_d:.3e}");
        // the drift is the time discretization of the driver (h = 0.05),
        // the same on both routes: the two-time route adds nothing
        assert!(
            drift_b <= drift_a + 1.0e-9,
            "order {order}: docc drift {drift_b:.3e} vs native {drift_a:.3e}"
        );
        assert!(drift_b < 1.0e-4, "order {order}: docc drift {drift_b:.3e}");
    }
}

#[test]
#[ignore = "release: the full data/ppsc/quench_u35 case through both routes"]
fn rt_bethe_quench_u35_twotime_vs_native() {
    let case = include_str!("../../../data/ppsc/quench_u35/case.toml");
    let (ga, da, docc_a, secs_a) = twotime_run_bethe(case, 1, false);
    let (gb, db, docc_b, secs_b) = twotime_run_bethe(case, 1, true);
    let dev_g = twotime_green_dev(&ga, &gb);
    let dev_d = twotime_green_dev(&da, &db);
    let dev_occ = docc_a
        .iter()
        .zip(&docc_b)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0f64, f64::max);
    eprintln!(
        "quench_u35: two-time vs native: G {dev_g:.3e}, bath {dev_d:.3e}, docc {dev_occ:.3e} (docc {:.6} -> {:.6} vs {:.6} -> {:.6}); real-time stage {secs_b:.0} s vs {secs_a:.0} s",
        docc_b[0],
        docc_b[docc_b.len() - 1],
        docc_a[0],
        docc_a[docc_a.len() - 1]
    );
    assert!(dev_g < 1.0e-7, "G {dev_g:.3e}");
    assert!(dev_d < 1.0e-7, "bath {dev_d:.3e}");
    assert!(dev_occ < 1.0e-9, "docc {dev_occ:.3e}");
}

#[test]
#[ignore = "diagnostic: the counters of the lines per real-time step, on a reduced quench_u35 case"]
fn rt_bethe_quench_line_cache_profile() {
    let case = include_str!("../../../data/ppsc/quench_u35/case.toml");
    let reduced = case
        .replace("nt = 300", "nt = 100")
        .replace("ntau = 250", "ntau = 84");
    for tol in [1.0e-9, 1.0e-12] {
        let start = std::time::Instant::now();
        let (mut last, mut last_secs) = ([0usize; 6], 0.0);
        // the counters after every step and the seconds the step took
        let on_step = |tstp: i64, s: &crate::solver::ImpuritySolver| {
            let now = s.rt_line_stats();
            let secs = start.elapsed().as_secs_f64();
            eprintln!(
                "tol {tol:.0e} step {tstp}: from scratch {} (periodic {}), reused {}, extended {}, failed {}, mirrored {}; +{:.2} s",
                now[0] - last[0],
                now[4] - last[4],
                now[1] - last[1],
                now[2] - last[2],
                now[3] - last[3],
                now[5] - last[5],
                secs - last_secs
            );
            last = now;
            last_secs = secs;
        };
        let (_g, _d, _docc, secs) = twotime_run_bethe_observed(&reduced, 1, true, tol, on_step);
        eprintln!(
            "tol {tol:.0e}: real-time stage {secs:.1} s, counters {:?}",
            last
        );
    }
}

// ------------------------------------------------------------------
// reference recursion: order-2 calibration of the general-order chain
// ------------------------------------------------------------------

/// The raw hybridization reads in the shape of the order-2 families
/// (the reference surface of `recursion`).
struct RawLine<'a> {
    d: &'a ContourGreen,
    /// the fixed time of the vt profile of the conjugated mixed
    /// component (the family evaluates it once per tau at `t = n`)
    n: i64,
}

impl super::eval2::LineRead for RawLine<'_> {
    fn gtr(&self, a: i64, b: i64, _nsamp: usize) -> Complex {
        super::gtr_c(self.d, a, b)
    }
    fn vt(&self, m: i64, t: i64, _nsamp: usize) -> Complex {
        super::vt_c(self.d, m, t)
    }
    fn les(&self, j: i64, t: i64, _nsamp: usize) -> Complex {
        super::les_c(self.d, j, t)
    }
    fn vt_nterms(&self) -> usize {
        1
    }
    fn vt_profile(&self, _q: usize, mmax: usize, _nsamp: usize) -> Vec<Complex> {
        (0..=mmax as i64)
            .map(|m| super::vt_c(self.d, m, self.n))
            .collect()
    }
    fn vt_factor(&self, _q: usize, _t: i64) -> Complex {
        Complex::ONE
    }
}

/// The ten order-2 families against the general-order reference
/// recursion, skeleton by skeleton and cut by cut.
///
/// Eight families nest like the recursion (from the base outwards,
/// with the same start-up rules on the Matsubara axis) and must agree
/// to round-off away from the start-up rows of the real axis. The
/// other two nest in the order of their own loops and agree only up
/// to the start-up error of the rule: for them the gate is one of
/// convergence - away from the start-up rows the deviation must stay
/// below `FINE` on the fine grid and fall by at least `DROP` when
/// both steps are halved (a wrong read or phase would not converge).
/// Inside the start-up rows of the real axis nothing is asserted.
#[test]
fn recursion_m2_reproduces_the_order2_families() {
    use super::eval2::{
        FAM_LES1, FAM_LES2, FAM_LES3, FAM_LES4, FAM_LES5, FAM_LES6, FAM_RET1, FAM_VT1, FAM_VT2,
        FAM_VT3, add_sigma_tstp_xca2_lines,
    };
    use super::recursion::{CutValue, RefSkeleton, entry_cuts};
    const EXACT: f64 = 1.0e-12;
    const FINE: f64 = 1.0e-6;
    const DROP: f64 = 16.0;

    fn pick(cuts: &[CutValue], cut: [usize; 3]) -> Complex {
        cuts.iter()
            .filter(|c| c.cut == cut)
            .fold(Complex::ZERO, |a, c| a + c.value)
    }

    // (family bit, component, block counts of its cut, whether the
    // reference family nests like the recursion; the ret arc has one
    // block, so both vertices count in its first slot)
    let fams: [(u32, &str, [usize; 3], bool); 10] = [
        (FAM_RET1, "ret", [2, 0, 0], true),
        (FAM_VT1, "lmix", [2, 0, 0], false),
        (FAM_LES1, "les", [2, 0, 0], false),
        (FAM_VT2, "lmix", [1, 1, 0], true),
        (FAM_LES2, "les", [1, 1, 0], true),
        (FAM_VT3, "lmix", [0, 2, 0], true),
        (FAM_LES3, "les", [1, 0, 1], true),
        (FAM_LES4, "les", [0, 2, 0], true),
        (FAM_LES5, "les", [0, 0, 2], true),
        (FAM_LES6, "les", [0, 1, 1], true),
    ];
    // per family: the largest relative far deviation on the coarse
    // and on the fine grid
    let mut dev = [[0.0f64; 2]; 10];
    for (res, &(nt, ntau)) in [(12usize, 32usize), (24, 64)].iter().enumerate() {
        let h = 0.6 / nt as f64;
        let fx = setup_at_tau(h, nt, ntau);
        let integ = Integrator::new(KT);
        let ntau = ntau as i64;
        let dtau = BETA / ntau as f64;
        let lines = crate::skeleton::lines(&fx.pp_ints(), None);
        let sks = crate::skeleton::sigma2(&fx.hs, &lines);
        assert!(!sks.is_empty());
        for d in &sks {
            let r = RefSkeleton {
                order: 2,
                gs: vec![&fx.pp_g[d.sc], &fx.pp_g[d.sb], &fx.pp_g[d.sa]],
                lines: vec![(0, 2, d.lam2), (1, 3, d.lam1)],
                ops: vec![d.op4.clone(), d.op3.clone(), d.op2.clone(), d.op1.clone()],
                phase: d.prefactor,
            };
            for n in 0..=nt as i64 {
                // the reference cuts of the entry, once per component
                let mut cr = Vec::new();
                let mut cl = Vec::new();
                for j in 0..=n {
                    cr.push(entry_cuts(&r, "ret", n, j, ntau, h, dtau, d.sig, &integ));
                    cl.push(entry_cuts(&r, "les", n, j, ntau, h, dtau, d.sig, &integ));
                }
                let mut cm = Vec::new();
                for mm in 0..=ntau {
                    cm.push(entry_cuts(
                        &r,
                        "lmix",
                        n,
                        ntau - mm,
                        ntau,
                        h,
                        dtau,
                        d.sig,
                        &integ,
                    ));
                }
                for (fi, &(fam, which, cut, _)) in fams.iter().enumerate() {
                    // the reference family alone, in its own buffers
                    let mut buf = fx.sigma_buffers();
                    add_sigma_tstp_xca2_lines(
                        n,
                        d,
                        &fx.pp_g,
                        BETA,
                        h,
                        KT,
                        &integ,
                        &RawLine { d: d.lam1, n },
                        &RawLine { d: d.lam2, n },
                        &mut buf,
                        fam,
                    );
                    // the largest far deviation and magnitude of this
                    // skeleton and family
                    let (mut e, mut scale) = (0.0f64, 0.0f64);
                    let mut note = |a: Complex, b: Complex, far: bool| {
                        // a NaN would be ignored by `max`
                        assert!(finite(a) && finite(b), "{which} {cut:?}: {a} vs {b}");
                        scale = scale.max(a.abs());
                        if far {
                            e = e.max((a - b).abs());
                        }
                    };
                    match which {
                        "ret" => {
                            for (jj, cv) in cr.iter().enumerate() {
                                let j = jj as i64;
                                note(
                                    buf[d.out].ret.raw_block_at(n, j)[0],
                                    pick(cv, cut),
                                    n - j >= KT,
                                );
                            }
                        }
                        "les" => {
                            for (jj, cv) in cl.iter().enumerate() {
                                let j = jj as i64;
                                note(
                                    buf[d.out].less.raw_block_at(j, n)[0],
                                    pick(cv, cut),
                                    n >= KT && j >= KT,
                                );
                            }
                        }
                        _ => {
                            for (mm, cv) in cm.iter().enumerate() {
                                note(
                                    buf[d.out].lmix.raw_block_at(n, mm as i64)[0],
                                    pick(cv, cut),
                                    ntau - mm as i64 >= KT && n >= KT,
                                );
                            }
                        }
                    }
                    if scale > 1.0e-300 {
                        dev[fi][res] = dev[fi][res].max(e / scale);
                    }
                }
            }
        }
    }
    for (fi, &(fam, which, _, same)) in fams.iter().enumerate() {
        let (coarse, fine) = (dev[fi][0], dev[fi][1]);
        eprintln!(
            "recursion m=2 {which} fam {fam:#x}: far coarse {coarse:.3e}, fine {fine:.3e}, drop {:.1}",
            coarse / fine.max(1.0e-300)
        );
        if same {
            assert!(fine < EXACT, "{which}: fine {fine:.3e}");
        } else {
            assert!(fine < FINE, "{which}: fine {fine:.3e}");
            assert!(
                coarse >= DROP * fine,
                "{which}: coarse {coarse:.3e}, fine {fine:.3e}"
            );
        }
    }
}

/// The chain evaluator reproduces the reference recursion at order 2
/// on the steady fixture, family by family. Three classes of cuts:
/// without a Matsubara vertex the two nest the real-axis quadrature
/// from the start of the block and the real-time kernels of the
/// fixture are exact sums of exponentials, so they agree to round-off
/// (`EXACT`); with one Matsubara vertex the kernel of the axis is the
/// DLR pole form of the Matsubara component, compressed by adapol,
/// and the deviation is the residual of that form (`DLR`); with two
/// vertices in a row on the Matsubara axis the start-ups differ (the
/// reference stays inside the triangle, the chain integrates the
/// separable factors with the plain rows): the deviation must lie
/// below `FINE` on the fine grid and, when the coarse grid is run
/// too, fall by at least `DROP` when both steps are halved. Inside
/// the start-up rows of the real axis, and of the Matsubara block of
/// the lmix slot, nothing is asserted.
fn chain_m2_check(all: bool) {
    use super::arc::WeightCache;
    use super::chain::{Kernels, entry_cuts as chain_entry_cuts};
    use super::recursion::{CutValue, RefSkeleton, entry_cuts as ref_entry_cuts};
    const EXACT: f64 = 1.0e-12;
    const DLR: f64 = 1.0e-9;
    const FINE: f64 = 1.0e-6;
    const DROP: f64 = 16.0;

    fn pick(cuts: &[CutValue], cut: [usize; 3]) -> Complex {
        cuts.iter()
            .filter(|c| c.cut == cut)
            .fold(Complex::ZERO, |a, c| a + c.value)
    }

    // (component, block counts of its cut, class of the cut: 0 no
    // Matsubara vertex, 1 one, 2 two in a row)
    let fams: [(&str, [usize; 3], u8); 10] = [
        ("ret", [2, 0, 0], 0),
        ("lmix", [2, 0, 0], 0),
        ("les", [2, 0, 0], 0),
        ("lmix", [1, 1, 0], 1),
        ("les", [1, 1, 0], 1),
        ("lmix", [0, 2, 0], 2),
        ("les", [1, 0, 1], 0),
        ("les", [0, 2, 0], 2),
        ("les", [0, 0, 2], 0),
        ("les", [0, 1, 1], 1),
    ];
    // per family: the largest relative far deviation on the coarse
    // and on the fine grid
    let mut dev = [[0.0f64; 2]; 10];
    // the single grid of the quick check is the fine one
    let grids: [(usize, usize); 2] = if all {
        [(12, 32), (24, 64)]
    } else {
        [(24, 64), (24, 64)]
    };
    for (res, &(nt, ntau)) in grids.iter().enumerate().take(if all { 2 } else { 1 }) {
        let h = 0.6 / nt as f64;
        let fx = setup_at_tau(h, nt, ntau);
        let integ = Integrator::new(KT);
        let ntau = ntau as i64;
        let dtau = BETA / ntau as f64;
        let lines = crate::skeleton::lines(&fx.pp_ints(), None);
        let sks = crate::skeleton::sigma2(&fx.hs, &lines);
        // the kernels are fitted once per resolution on the full blocks
        let full = super::arc::Arc::les(nt as i64, nt as i64, ntau);
        for d in sks.iter().take(if all { usize::MAX } else { 1 }) {
            let r = RefSkeleton {
                order: 2,
                gs: vec![&fx.pp_g[d.sc], &fx.pp_g[d.sb], &fx.pp_g[d.sa]],
                lines: vec![(0, 2, d.lam2), (1, 3, d.lam1)],
                ops: vec![d.op4.clone(), d.op3.clone(), d.op2.clone(), d.op1.clone()],
                phase: d.prefactor,
            };
            let ks = Kernels::fit(&r, &full, BETA, EXACT, 64);
            let mut cache = WeightCache::new(h, dtau);
            for n in 0..=nt as i64 {
                // the cuts of the entry, once per component: the
                // reference and the chain
                let mut cr = Vec::new();
                let mut kr = Vec::new();
                let mut cl = Vec::new();
                let mut kl = Vec::new();
                for j in 0..=n {
                    cr.push(ref_entry_cuts(
                        &r, "ret", n, j, ntau, h, dtau, d.sig, &integ,
                    ));
                    kr.push(chain_entry_cuts(
                        &r, &ks, "ret", n, j, ntau, d.sig, &mut cache, &integ,
                    ));
                    cl.push(ref_entry_cuts(
                        &r, "les", n, j, ntau, h, dtau, d.sig, &integ,
                    ));
                    kl.push(chain_entry_cuts(
                        &r, &ks, "les", n, j, ntau, d.sig, &mut cache, &integ,
                    ));
                }
                let mut cm = Vec::new();
                let mut km = Vec::new();
                for mm in 0..=ntau {
                    cm.push(ref_entry_cuts(
                        &r,
                        "lmix",
                        n,
                        ntau - mm,
                        ntau,
                        h,
                        dtau,
                        d.sig,
                        &integ,
                    ));
                    km.push(chain_entry_cuts(
                        &r,
                        &ks,
                        "lmix",
                        n,
                        ntau - mm,
                        ntau,
                        d.sig,
                        &mut cache,
                        &integ,
                    ));
                }
                for (fi, &(which, cut, _)) in fams.iter().enumerate() {
                    // the largest far deviation and magnitude of this
                    // skeleton and family
                    let (mut e, mut scale) = (0.0f64, 0.0f64);
                    let mut note = |a: Complex, b: Complex, far: bool| {
                        // a NaN would be ignored by `max`
                        assert!(finite(a) && finite(b), "{which} {cut:?}: {a} vs {b}");
                        scale = scale.max(a.abs());
                        if far {
                            e = e.max((a - b).abs());
                        }
                    };
                    match which {
                        "ret" => {
                            for (jj, (cv, kv)) in cr.iter().zip(&kr).enumerate() {
                                let j = jj as i64;
                                note(pick(cv, cut), pick(kv, cut), n - j >= KT);
                            }
                        }
                        "les" => {
                            for (jj, (cv, kv)) in cl.iter().zip(&kl).enumerate() {
                                let j = jj as i64;
                                note(pick(cv, cut), pick(kv, cut), n >= KT && j >= KT);
                            }
                        }
                        _ => {
                            for (mm, (cv, kv)) in cm.iter().zip(&km).enumerate() {
                                note(
                                    pick(cv, cut),
                                    pick(kv, cut),
                                    ntau - mm as i64 >= KT && n >= KT,
                                );
                            }
                        }
                    }
                    if scale > 1.0e-300 {
                        dev[fi][res] = dev[fi][res].max(e / scale);
                    }
                }
            }
        }
    }
    for (fi, &(which, cut, class)) in fams.iter().enumerate() {
        let (coarse, fine) = if all {
            (dev[fi][0], dev[fi][1])
        } else {
            (0.0, dev[fi][0])
        };
        eprintln!(
            "chain m=2 {which} {cut:?}: far coarse {coarse:.3e}, fine {fine:.3e}, drop {:.1}",
            coarse / fine.max(1.0e-300)
        );
        if class < 2 {
            assert!(
                fine < if class == 0 { EXACT } else { DLR },
                "{which} {cut:?}: fine {fine:.3e}"
            );
        } else {
            assert!(fine < FINE, "{which} {cut:?}: fine {fine:.3e}");
            if all {
                assert!(
                    coarse >= DROP * fine,
                    "{which} {cut:?}: coarse {coarse:.3e}, fine {fine:.3e}"
                );
            }
        }
    }
}

/// The first order-2 skeleton on the fine grid.
#[test]
fn chain_m2_reproduces_the_reference() {
    chain_m2_check(false);
}

/// Every order-2 skeleton on both grids (release, about 5 seconds).
#[test]
#[ignore = "release, about 5 seconds: every order-2 skeleton, both grids"]
fn chain_m2_reproduces_the_reference_all_skeletons() {
    chain_m2_check(true);
}

// ------------------------------------------------------------------
// the general-order reference against the equilibrium evaluator
// ------------------------------------------------------------------

/// Inverse temperature, DLR cutoff and accuracy of the atomic
/// cross-check case.
const ATOM_BETA: f64 = 5.0;
const ATOM_W_MAX: f64 = 12.0;
const ATOM_EPS: f64 = 1.0e-12;
/// (frequency, coupling) of the bath poles of spin up and of spin
/// down: two different baths, so that no symmetry relates the sectors.
const ATOM_POLES_UP: [(f64, f64); 2] = [(-1.3, 0.08), (0.7, 0.05)];
const ATOM_POLES_DN: [(f64, f64); 2] = [(-0.4, 0.06), (1.9, 0.04)];

/// The single-band atom of the cross-check, away from half filling
/// and with a Zeeman splitting.
fn atom_model() -> (
    crate::hilbert::HilbertSpace,
    crate::hamilton::LocalHamiltonian,
) {
    let s = |z: f64| vec![z; 6];
    let ham = crate::hamilton::LocalHamiltonian::SingleBand {
        mu: 1.1,
        u: s(3.0),
        eps_up: s(0.2),
        eps_do: s(-0.3),
    };
    (build(1, SectorClass::SpinResolved), ham)
}

/// The poles and the coefficient matrices of the bath for `xca::evaluator`
/// (flavour 0 = up, 1 = down).
fn atom_pole_form() -> (Vec<f64>, Vec<Vec<Complex>>) {
    let mut poles = Vec::new();
    let mut coeffs = Vec::new();
    for (flavor, bath) in [(0usize, &ATOM_POLES_UP), (1, &ATOM_POLES_DN)] {
        for &(w, v) in bath.iter() {
            let mut c = vec![Complex::ZERO; 4];
            c[flavor * 2 + flavor] = Complex::new(v, 0.0);
            poles.push(w);
            coeffs.push(c);
        }
    }
    (poles, coeffs)
}

/// The bath `sum_l v_l K(tau, w_l)` of a list of poles (`K` the
/// kernel of `xca::grid`).
fn atom_bath(poles: &[(f64, f64)], tau: f64) -> f64 {
    use crate::xca::grid::kernel;
    poles
        .iter()
        .map(|&(w, v)| v * kernel(tau / ATOM_BETA, ATOM_BETA * w))
        .sum()
}

/// The atomic case on the nQIST grid `ntau`: the physical atomic
/// pseudo-particle propagators (Matsubara component and the `t = 0`
/// row of lmix, `lmix(0, m) = i xi mat[ntau - m]`) and the forward and
/// backward bath lines of both spins, `Delta_cc(tau) = -Delta(beta - tau)`.
struct Atom {
    hs: crate::hilbert::HilbertSpace,
    pp_g: Vec<PseudoGreen>,
    d_up: ContourGreen,
    d_up_cc: ContourGreen,
    d_dn: ContourGreen,
    d_dn_cc: ContourGreen,
}

impl Atom {
    fn new(ntau: usize) -> Atom {
        use crate::xca::bridge::{Model, evaluate};
        use crate::xca::imtime::ImTimeOps;
        use crate::xca::sectors::atomic_ppgf;
        use kadanoffbaym::types::MATSUBARA;
        let (hs, ham) = atom_model();
        let contour = Contour::new(1, ntau as i64, 1, 1, 0.1, ATOM_BETA);
        let itops = ImTimeOps::new(ATOM_BETA, ATOM_BETA * ATOM_W_MAX, ATOM_EPS);
        let model = Model::new(&hs, &ham, MATSUBARA).unwrap();
        let (g0, _) = atomic_ppgf(&model.fock, &model.h_loc, &itops);
        let taus: Vec<f64> = (0..=ntau)
            .map(|m| ATOM_BETA * m as f64 / ntau as f64)
            .collect();
        let g_on = evaluate(&itops, &model.fock, &g0, &taus);
        let mut pp_g = Vec::new();
        for s in 0..hs.ns() {
            assert_eq!(hs.sectors[s].dim, 1);
            let b = model.block_of_sector[s];
            let xi = hs.sectors[s].sig.as_i64() as f64;
            let mut g = PseudoGreen::new(&contour, hs.sectors[s].sig, Complex::ZERO);
            for m in 0..=ntau {
                g.mat.raw_mut()[m] = g_on[b][m];
            }
            for m in 0..=ntau {
                g.lmix.raw_block_at_mut(0, m as i64)[0] =
                    Complex::new(0.0, xi) * g.mat.raw()[ntau - m];
            }
            pp_g.push(g);
        }
        let bath = |poles: &[(f64, f64)], backward: bool| {
            let mut d = ContourGreen::new(&contour, Sign::Fermi, Complex::ZERO);
            for m in 0..=ntau {
                let tau = ATOM_BETA * m as f64 / ntau as f64;
                let val = if backward {
                    -atom_bath(poles, ATOM_BETA - tau)
                } else {
                    atom_bath(poles, tau)
                };
                d.mat.raw_mut()[m] = Complex::new(val, 0.0);
            }
            for m in 0..=ntau {
                d.lmix.raw_block_at_mut(0, m as i64)[0] = -Complex::I * d.mat.raw()[ntau - m];
            }
            d
        };
        let (d_up, d_up_cc) = (bath(&ATOM_POLES_UP, false), bath(&ATOM_POLES_UP, true));
        let (d_dn, d_dn_cc) = (bath(&ATOM_POLES_DN, false), bath(&ATOM_POLES_DN, true));
        Atom {
            hs,
            pp_g,
            d_up,
            d_up_cc,
            d_dn,
            d_dn_cc,
        }
    }

    fn pp_ints(&self) -> [Hybridization<'_>; 4] {
        let cua = self.hs.flavor(0, 0, false);
        let cuc = self.hs.flavor(0, 0, true);
        let cda = self.hs.flavor(0, 1, false);
        let cdc = self.hs.flavor(0, 1, true);
        [
            Hybridization {
                delta: &self.d_up,
                op_cre_fl: cuc,
                op_ann_fl: cua,
                fermion: true,
                backward: false,
            },
            Hybridization {
                delta: &self.d_up_cc,
                op_cre_fl: cua,
                op_ann_fl: cuc,
                fermion: true,
                backward: true,
            },
            Hybridization {
                delta: &self.d_dn,
                op_cre_fl: cdc,
                op_ann_fl: cda,
                fermion: true,
                backward: false,
            },
            Hybridization {
                delta: &self.d_dn_cc,
                op_cre_fl: cda,
                op_ann_fl: cdc,
                fermion: true,
                backward: true,
            },
        ]
    }
}

/// `Sigma^M(tau)` of the order `order` from `xca::evaluator` at the times
/// `taus`, per nQIST sector (scalar blocks); with the phonon bath of
/// the atomic case ([`atom_phonon_bath`] on the grid and with the
/// vertex of `phonon`, when given) attached to the evaluator: every
/// bosonic line a flavour of its own.
fn atom_dlr_sigma_on(
    order: usize,
    taus: &[f64],
    phonon: Option<(usize, PhononVertex)>,
) -> Vec<Vec<Complex>> {
    use crate::xca::bridge::{Model, evaluate};
    use crate::xca::evaluator::Evaluator;
    use crate::xca::imtime::ImTimeOps;
    use crate::xca::sectors::atomic_ppgf;
    use kadanoffbaym::types::MATSUBARA;
    let (hs, ham) = atom_model();
    let itops = ImTimeOps::new(ATOM_BETA, ATOM_BETA * ATOM_W_MAX, ATOM_EPS);
    let model = Model::new(&hs, &ham, MATSUBARA).unwrap();
    let (g0, _) = atomic_ppgf(&model.fock, &model.h_loc, &itops);
    let (poles, coeffs) = atom_pole_form();
    let mut ev = Evaluator::new(&itops, &model.fock, &poles, &coeffs).unwrap();
    if let Some((ntau, vertex)) = phonon {
        let bath = atom_phonon_bath(ntau, &hs, vertex);
        ev.set_boson_bath(crate::xca::bridge::boson_on_basis(&itops, &bath, &model).unwrap())
            .unwrap();
    }
    let sigma = ev.self_energy_order(&g0, order).unwrap();
    let on = evaluate(&itops, &model.fock, &sigma, taus);
    (0..hs.ns())
        .map(|s| {
            (0..taus.len())
                .map(|q| on[model.block_of_sector[s]][q])
                .collect()
        })
        .collect()
}

/// The vertex of the phonon of the atomic case: the doublon operator
/// (the Holstein coupling of the dimer gates, nonzero in the doubly
/// occupied sector alone) or the total density `n_up + n_dn` (nonzero
/// in every occupied sector: the Green's function loops with bosonic
/// lines exist from the order 2 on).
#[derive(Clone, Copy, Debug)]
enum PhononVertex {
    Doublon,
    Density,
}

impl PhononVertex {
    /// Its diagonal blocks on the sectors of `hs`.
    fn blocks(
        self,
        hs: &crate::hilbert::HilbertSpace,
    ) -> Vec<(usize, kadanoffbaym::linalg::DenseMat)> {
        match self {
            Self::Doublon => crate::boson::docc_blocks(hs),
            Self::Density => density_blocks(hs),
        }
    }
}

/// Diagonal blocks of `n_up + n_dn` on the sectors of `hs`: the blocks
/// of `n_sigma` of both spins, composed from the c-operators as
/// `crate::boson` composes those of the doublon, summed where both are
/// nonzero (every sector of the single-band space has one state).
fn density_blocks(
    hs: &crate::hilbert::HilbertSpace,
) -> Vec<(usize, kadanoffbaym::linalg::DenseMat)> {
    let mut out: Vec<(usize, Complex)> = Vec::new();
    for spin in 0..2 {
        let ann = hs.flavor(0, spin, false);
        let cre = hs.flavor(0, spin, true);
        for ss in 0..hs.ns() {
            if let Some((sa, m_ann)) = hs.ops[ann].block(ss) {
                if let Some((back, m_cre)) = hs.ops[cre].block(*sa) {
                    if *back == ss {
                        let blk = m_cre.mat_mul(m_ann);
                        assert_eq!((blk.nrows(), blk.ncols()), (1, 1), "one state per sector");
                        let v = blk.get(0, 0);
                        if v != Complex::ZERO {
                            match out.iter_mut().find(|(s, _)| *s == ss) {
                                Some((_, b)) => *b += v,
                                None => out.push((ss, v)),
                            }
                        }
                    }
                }
            }
        }
    }
    out.into_iter()
        .map(|(ss, v)| (ss, kadanoffbaym::linalg::DenseMat::from_slice(1, 1, &[v])))
        .collect()
}

/// The phonon bath of the atomic case on the grid of `ntau`
/// imaginary-time points ([`phonon_bath`]: the free oscillator of
/// `omega0 = 1` at the coupling `g = 0.3`, each of its two channels
/// carrying half of it), its vertex `vertex` on `hs`.
fn atom_phonon_bath(
    ntau: usize,
    hs: &crate::hilbert::HilbertSpace,
    vertex: PhononVertex,
) -> crate::ppsc::nca::BosonBath {
    let mut bath = phonon_bath(1, ntau, ATOM_BETA, 0.1, hs);
    bath.blocks = vertex.blocks(hs);
    bath
}

/// The tail of a progress message naming the phonon bath `phonon`
/// (nothing without a bath).
fn phonon_suffix(phonon: Option<(usize, PhononVertex)>) -> &'static str {
    match phonon {
        None => "",
        Some((_, PhononVertex::Doublon)) => " with the phonon on the doublon",
        Some((_, PhononVertex::Density)) => " with the phonon on the density",
    }
}

/// The relative deviation of the general-order reference from
/// `xca::evaluator` on the Matsubara axis, per time: with every internal
/// vertex on C3 the right-mixing component of the self-energy at
/// `t = 0` is `Sigma^rangle(tau, 0) = i Sigma^M(tau)`, and the
/// reference must return `i xi Sigma^M(tau)` of the atomic case
/// ([`Atom`]), summed over the skeletons of the output sector. The
/// times are `tau = beta / 4, beta / 2, 3 beta / 4, beta`.
fn atom_deviation(order: usize, ntau: usize) -> Vec<f64> {
    atom_deviation_on(order, ntau, None)
}

/// [`atom_deviation`] with the phonon bath of the atomic case
/// ([`atom_phonon_bath`]) when `phonon`: its two bosonic lines among
/// the lines of the skeletons on both sides.
fn atom_deviation_on(order: usize, ntau: usize, phonon: Option<(usize, PhononVertex)>) -> Vec<f64> {
    use super::recursion::{RefSkeleton, entry_cut};
    use crate::skeleton::{lines as skel_lines, sigma_m};
    let integ = Integrator::new(KT);
    let nint = 2 * order - 2;
    let atom = Atom::new(ntau);
    let pp_ints = atom.pp_ints();
    let bath = phonon.map(|(_, vertex)| atom_phonon_bath(ntau, &atom.hs, vertex));
    let lines = skel_lines(&pp_ints, bath.as_ref());
    let sks = sigma_m(&atom.hs, &lines, order);
    let taus_idx: Vec<usize> = (1..=4).map(|q| ntau * q / 4).collect();
    let taus: Vec<f64> = taus_idx
        .iter()
        .map(|&j| ATOM_BETA * j as f64 / ntau as f64)
        .collect();
    let dlr = atom_dlr_sigma_on(order, &taus, phonon);
    let mut rec = vec![vec![Complex::ZERO; taus_idx.len()]; atom.hs.ns()];
    for sk in &sks {
        let r = RefSkeleton {
            order,
            gs: sk.gs.iter().map(|&s| &atom.pp_g[s]).collect(),
            lines: sk.lines.clone(),
            ops: sk.ops.clone(),
            phase: sk.prefactor,
        };
        for (q, &j) in taus_idx.iter().enumerate() {
            rec[sk.out][q] += entry_cut(
                &r,
                "lmix",
                0,
                j as i64,
                ntau as i64,
                0.1,
                ATOM_BETA / ntau as f64,
                sk.sig,
                &integ,
                [0, nint, 0],
            );
        }
    }
    let mut worst = vec![0.0f64; taus_idx.len()];
    for s in 0..atom.hs.ns() {
        let xi = atom.hs.sectors[s].sig.as_i64() as f64;
        for q in 0..taus_idx.len() {
            let want = Complex::new(0.0, xi) * dlr[s][q];
            let rel = (rec[s][q] - want).abs() / want.abs().max(1.0e-300);
            worst[q] = worst[q].max(rel);
        }
    }
    let shown: Vec<String> = worst.iter().map(|r| format!("{r:.3e}")).collect();
    eprintln!(
        "atom order {order} ntau {ntau}{}: {} skeletons, worst relative deviation per time {shown:?}",
        phonon_suffix(phonon),
        sks.len()
    );
    worst
}

/// The general-order reference against the equilibrium evaluator
/// `xca::evaluator` (validated against TRIQS/xca) on the Matsubara axis.
/// Order 1 has no integral and fixes the relation between the two
/// prefactor conventions, `Sigma^rangle(tau, 0) = i Sigma^M(tau)`.
/// Orders 2 and 3 must follow the same relation up to the quadrature
/// error of the grid: the deviation stays below `FINE` on the fine
/// grid and falls by at least `DROP` when the step is halved. A wrong
/// topology sign or a missing topology would not converge.
#[test]
fn recursion_matches_xca_dlr_on_the_matsubara_axis() {
    for ntau in [16usize, 32] {
        let d = atom_deviation(1, ntau);
        let shown: Vec<String> = d.iter().map(|r| format!("{r:.3e}")).collect();
        assert!(
            d.iter().all(|&r| r < 1.0e-10),
            "order 1, ntau {ntau}: {shown:?}"
        );
    }
    const DROP: f64 = 4.0;
    for (order, fine) in [(2usize, 2.0e-3f64), (3, 6.0e-3)] {
        let coarse = atom_deviation(order, 16);
        let fine_dev = atom_deviation(order, 32);
        for q in 0..coarse.len() {
            let (c, f) = (coarse[q], fine_dev[q]);
            assert!(f < fine, "order {order}, time index {q}: fine {f:.3e}");
            assert!(
                c >= DROP * f,
                "order {order}, time index {q}: coarse {c:.3e}, fine {f:.3e}"
            );
        }
    }
}

/// [`recursion_matches_xca_dlr_on_the_matsubara_axis`] at order 4,
/// a heavy gate (the sixfold nested reference): the times `beta / 2`,
/// `3 beta / 4` and `beta` stay clear of the start-up rows.
#[test]
#[ignore = "heavy gate (release): the sixfold nested reference on two grids"]
fn recursion_matches_xca_dlr_at_order_4() {
    const FINE: f64 = 5.0e-3;
    const DROP: f64 = 4.0;
    let coarse = atom_deviation(4, 16);
    let fine = atom_deviation(4, 32);
    for q in 1..coarse.len() {
        let (c, f) = (coarse[q], fine[q]);
        assert!(f < FINE, "order 4, time index {q}: fine {f:.3e}");
        assert!(
            c >= DROP * f,
            "order 4, time index {q}: coarse {c:.3e}, fine {f:.3e}"
        );
    }
}

/// [`recursion_matches_xca_dlr_on_the_matsubara_axis`] with the phonon
/// bath ([`atom_phonon_bath`]) on the doublon and on the total density:
/// the bosonic lines through the enumeration, the statistics signs and
/// the contour-ordered reads of the reference, against the equilibrium
/// evaluator with the same bath (validated against the phonon ED at the
/// orders 1 to 4).
#[test]
fn recursion_holstein_matches_xca_dlr_on_the_matsubara_axis() {
    for vertex in [PhononVertex::Doublon, PhononVertex::Density] {
        for ntau in [16usize, 32] {
            let d = atom_deviation_on(1, ntau, Some((ntau, vertex)));
            let shown: Vec<String> = d.iter().map(|r| format!("{r:.3e}")).collect();
            assert!(
                d.iter().all(|&r| r < 1.0e-10),
                "order 1, {vertex:?}, ntau {ntau}: {shown:?}"
            );
        }
        const FINE: f64 = 2.0e-3;
        const DROP: f64 = 8.0;
        for order in [2usize, 3] {
            let coarse = atom_deviation_on(order, 16, Some((16, vertex)));
            let fine = atom_deviation_on(order, 32, Some((32, vertex)));
            for q in 0..coarse.len() {
                let (c, f) = (coarse[q], fine[q]);
                eprintln!(
                    "recursion against xca::evaluator, {vertex:?}, order {order}, time index {q}: coarse {c:.3e}, fine {f:.3e}"
                );
                assert!(
                    f < FINE,
                    "order {order}, {vertex:?}, time index {q}: fine {f:.3e}"
                );
                assert!(
                    c >= DROP * f,
                    "order {order}, {vertex:?}, time index {q}: coarse {c:.3e}, fine {f:.3e}"
                );
            }
        }
    }
}

// ------------------------------------------------------------------
// the chain evaluator of the orders >= 3 against the reference
// ------------------------------------------------------------------

/// The skeletons a gate compares. [`Pick::All`]: every skeleton.
/// [`Pick::Topologies`]: the first skeleton of every topology, its
/// cheapest assignment (4 skeletons at order 3, 27 at order 4): the
/// sector chains, the statistics signs and the bath assignments are
/// covered exhaustively by the order-3 gate; the topologies are what
/// a higher order adds. [`Pick::Ends`]: the first and the last of
/// those, two topologies.
#[derive(Clone, Copy)]
enum Pick {
    All,
    Topologies,
    Ends,
}

fn gate_skeletons(all: &[crate::skeleton::SigmaM], pick: Pick) -> Vec<usize> {
    let mut first = std::collections::BTreeMap::new();
    if let Pick::All = pick {
        return (0..all.len()).collect();
    }
    for (i, d) in all.iter().enumerate() {
        let key = d.lines.iter().map(|l| (l.0, l.1)).collect::<Vec<_>>();
        first.entry(key).or_insert(i);
    }
    let mut picks: Vec<usize> = first.into_values().collect();
    if let Pick::Ends = pick {
        let last = picks.pop();
        picks.truncate(1);
        picks.extend(last);
    }
    picks
}

/// The chain evaluator of the self-energy of order `order` (the
/// production entry `chain::add_sigma_tstp_chain`: the skeletons
/// [`gate_skeletons`] picks, all three components) against the
/// reference recursion on the steady fixture, on each grid of
/// `grids`. Returns, per grid, per component (`ret`, `les`, `lmix`),
/// the largest relative deviation of the entries away from the
/// start-up rows. The greater component has no Matsubara vertex; the
/// lesser and the left-mixing component take the Matsubara start-up
/// rows, where the two evaluators differ.
fn chain_sigma_m_dev(order: usize, grids: &[(usize, usize)], pick: Pick) -> Vec<[f64; 3]> {
    use super::arc::WeightCache;
    use super::chain::{SigmaSkeleton, Tables, add_skeletons};
    use super::recursion::entry_cuts;
    use crate::skeleton::{lines as skel_lines, sigma_m};
    const EXACT: f64 = 1.0e-12;
    // the chain evaluator reports its progress every so many skeletons
    const CHUNK: usize = 16;
    let mut dev = Vec::new();
    for &(nt, ntau) in grids {
        let t0 = std::time::Instant::now();
        let h = 0.6 / nt as f64;
        let fx = setup_at_tau(h, nt, ntau);
        let integ = Integrator::new(KT);
        let ntau = ntau as i64;
        let n = nt as i64;
        let dtau = BETA / ntau as f64;
        let lines = skel_lines(&fx.pp_ints(), None);
        let all = sigma_m(&fx.hs, &lines, order);
        let sks: Vec<_> = gate_skeletons(&all, pick)
            .iter()
            .map(|&i| &all[i])
            .collect();
        let scalars: Vec<SigmaSkeleton> = sks
            .iter()
            .map(|d| SigmaSkeleton::from_sigma_m(d, &fx.pp_g))
            .collect();
        let mut buf = fx.sigma_buffers();
        let mut cache = WeightCache::new(h, dtau);
        let mut tables = Tables::new(n.max(KT as i64), ntau, BETA, EXACT, 64);
        eprintln!(
            "[progress] chain m={order} grid {nt}/{ntau}: {}/{} skeletons, chain evaluator starting",
            sks.len(),
            all.len()
        );
        for (i, chunk) in scalars.chunks(CHUNK).enumerate() {
            let t1 = std::time::Instant::now();
            add_skeletons(n, chunk, &mut tables, &integ, &mut cache, &mut buf);
            eprintln!(
                "[progress] chain m={order} grid {nt}/{ntau}: chain skeletons {}..{} of {} in {:.2} s ({} s since the grid started)",
                i * CHUNK,
                (i * CHUNK + chunk.len()).min(sks.len()),
                sks.len(),
                t1.elapsed().as_secs_f64(),
                t0.elapsed().as_secs_f64()
            );
        }
        assert_eq!(
            tables.coarse, 0,
            "grid {nt}/{ntau}: {} Matsubara kernel(s) under-resolved: the chain evaluator needs an imaginary-time grid that resolves them",
            tables.coarse
        );
        eprintln!(
            "[progress] chain m={order} grid {nt}/{ntau}: chain evaluator done in {:.3} s, starting the reference recursion",
            t0.elapsed().as_secs_f64()
        );
        // the reference accumulates per output sector, as the
        // production entry does
        let mut rbuf = fx.sigma_buffers();
        for (di, (d, sc)) in sks.iter().zip(&scalars).enumerate() {
            let r = &sc.chain;
            for j in 0..=n {
                let want: Complex = entry_cuts(r, "ret", n, j, ntau, h, dtau, d.sig, &integ)
                    .into_iter()
                    .map(|c| c.value)
                    .sum();
                rbuf[d.out].ret.raw_block_at_mut(n, j)[0] += want;
                let want: Complex = entry_cuts(r, "les", n, j, ntau, h, dtau, d.sig, &integ)
                    .into_iter()
                    .map(|c| c.value)
                    .sum();
                rbuf[d.out].less.raw_block_at_mut(j, n)[0] += want;
            }
            for mm in 0..=ntau {
                let want: Complex =
                    entry_cuts(r, "lmix", n, ntau - mm, ntau, h, dtau, d.sig, &integ)
                        .into_iter()
                        .map(|c| c.value)
                        .sum();
                rbuf[d.out].lmix.raw_block_at_mut(n, mm)[0] += want;
            }
            eprintln!(
                "[progress] chain m={order} grid {nt}: reference skeleton {}/{} done in {:.3} s",
                di + 1,
                sks.len(),
                t0.elapsed().as_secs_f64()
            );
        }
        let (mut e, mut scale) = ([0.0f64; 3], [0.0f64; 3]);
        let mut note = |c: usize, a: Complex, b: Complex, far: bool| {
            assert!(
                finite(a) && finite(b),
                "order {order}, component {c}: {a:?} vs {b:?}"
            );
            scale[c] = scale[c].max(b.abs());
            if far {
                e[c] = e[c].max((a - b).abs());
            }
        };
        for s in 0..fx.hs.ns() {
            for j in 0..=n {
                note(
                    0,
                    buf[s].ret.raw_block_at(n, j)[0],
                    rbuf[s].ret.raw_block_at(n, j)[0],
                    n - j >= KT,
                );
                note(
                    1,
                    buf[s].less.raw_block_at(j, n)[0],
                    rbuf[s].less.raw_block_at(j, n)[0],
                    n >= KT && j >= KT,
                );
            }
            for mm in 0..=ntau {
                note(
                    2,
                    buf[s].lmix.raw_block_at(n, mm)[0],
                    rbuf[s].lmix.raw_block_at(n, mm)[0],
                    ntau - mm >= KT && n >= KT,
                );
            }
        }
        drop(note);
        dev.push(std::array::from_fn(|c| {
            if scale[c] > 1.0e-300 {
                e[c] / scale[c]
            } else {
                0.0
            }
        }));
    }
    for (c, which) in ["ret", "les", "lmix"].iter().enumerate() {
        let per_grid: Vec<String> = dev.iter().map(|d| format!("{:.3e}", d[c])).collect();
        eprintln!(
            "chain m={order} {which}: far deviation per grid {}",
            per_grid.join(", ")
        );
    }
    dev
}

/// The full gate of one order: a coarse and a fine grid with the same
/// skeletons. The greater component must agree to round-off on both
/// grids; the lesser and the left-mixing component must lie below
/// 1e-6 on the fine grid and fall by at least 16 from the coarse grid
/// to the fine one.
fn assert_chain_gate(what: &str, dev: &[[f64; 3]]) {
    for (c, comp) in ["ret", "les", "lmix"].iter().enumerate() {
        let (coarse, fine) = (dev[0][c], dev[1][c]);
        if c == 0 {
            assert!(
                coarse < 1.0e-12 && fine < 1.0e-12,
                "{what} {comp}: coarse {coarse:.3e}, fine {fine:.3e}"
            );
        } else {
            assert!(fine < 1.0e-6, "{what} {comp}: fine {fine:.3e}");
            assert!(
                coarse >= 16.0 * fine,
                "{what} {comp}: coarse {coarse:.3e}, fine {fine:.3e}"
            );
        }
    }
}

/// The order-3 gate of the default layer: one skeleton per topology
/// (4 of 32) on the smallest imaginary grid that resolves the
/// Matsubara components of the fixture (32 points); the greater
/// component to round-off, the other two at the coarse-grid level.
#[test]
fn chain_sigma3_quick_matches_the_reference() {
    let dev = chain_sigma_m_dev(3, &[(8, 32)], Pick::Topologies);
    assert!(dev[0][0] < 1.0e-12, "order 3 ret: {:.3e}", dev[0][0]);
    for c in 1..3 {
        assert!(
            dev[0][c] < 1.0e-6,
            "order 3 component {c}: {:.3e}",
            dev[0][c]
        );
    }
}

/// The full order-3 gate: every skeleton (32 distinct sector chains,
/// topologies and assignments), two grids that refine the time step
/// and the imaginary-time step by 2, both resolving the Matsubara
/// components. Heavy: the reference recursion is slow; run it in
/// release through `scripts/xca_heavy_gates.sh`.
#[test]
#[ignore = "heavy gate (release): 32 skeletons on two grids"]
fn chain_sigma3_matches_the_reference() {
    let dev = chain_sigma_m_dev(3, &[(8, 32), (16, 64)], Pick::All);
    assert_chain_gate("order 3", &dev);
}

/// The order-4 gate in two parts. Correctness: every topology of
/// order 4 (27 of 288, see [`gate_skeletons`]) on the coarse grid,
/// against the reference recursion. Convergence: two of them on a
/// grid that halves the imaginary-time step only, where the deviation
/// of the two evaluators lives (their real-time contributions are
/// the same Gregory integrals: refining the time step alone leaves
/// the deviation unchanged). Heavy: the reference recursion is slow;
/// run it in release through `scripts/xca_heavy_gates.sh`.
#[test]
#[ignore = "heavy gate (release): 27 topologies on the coarse grid, 2 of them on a finer imaginary grid"]
fn chain_sigma4_matches_the_reference() {
    let dev = chain_sigma_m_dev(4, &[(6, 32)], Pick::Topologies);
    assert!(dev[0][0] < 1.0e-12, "order 4 ret: {:.3e}", dev[0][0]);
    for c in 1..3 {
        assert!(
            dev[0][c] < 1.0e-6,
            "order 4 component {c}: {:.3e}",
            dev[0][c]
        );
    }
    let dev = chain_sigma_m_dev(4, &[(6, 32), (6, 64)], Pick::Ends);
    assert_chain_gate("order 4", &dev);
}

// ------------------------------------------------------------------
// an arbiter independent of the reference recursion
// ------------------------------------------------------------------

/// A complex number for the diagnostic prints.
fn cx(z: Complex) -> String {
    format!("({:.12e}, {:.12e})", z.re, z.im)
}

/// The greater entry `(n, j)` of the skeleton by the midpoint rule on
/// a sub-grid of `sub` cells per time step, with the analytic kernels
/// of the fixture: an ordered integral independent of the quadratures
/// of the two evaluators. The chain runs from `j` (the base) forward
/// in time to `n`; a propagator and a bath line read their greater
/// component, the one of a bath line being `ret - less^*`.
fn brute_gtr(
    sk: &super::arc::Chain,
    fx: &Fixture,
    n: i64,
    j: i64,
    h: f64,
    dtau: f64,
    xi: f64,
    sub: usize,
) -> Complex {
    use super::arc::{Chain, assemble};
    let nint = sk.gs.len() - 1;
    let energies = [0.0, -1.5, -1.5, 0.0];
    let z: f64 = energies.iter().map(|&e| (-BETA * e).exp()).sum();
    let pp_mu = -z.ln() / BETA;
    let sect = |k: usize| -> usize {
        fx.pp_g
            .iter()
            .position(|g| std::ptr::eq(g, sk.gs[k]))
            .expect("a propagator of the fixture")
    };
    // the greater component from the later time `x` to the earlier `y`
    let gval = |k: usize, x: f64, y: f64| -> Complex {
        let s = sect(k);
        let de = energies[s] - pp_mu;
        Complex::new(0.0, -1.0)
            * (1.0 + (-de * BETA).exp())
            * Complex::new(0.0, -de * (x - y)).exp()
    };
    let dval = |x: f64, y: f64| -> Complex {
        BATH.iter()
            .map(|&(v2, eps)| {
                let fb = 1.0 / (1.0 + (BETA * eps).exp());
                Complex::new(0.0, -1.0) * v2 * (1.0 - fb) * Complex::new(0.0, -eps * (x - y)).exp()
                    + Complex::new(0.0, 1.0) * v2 * fb * Complex::new(0.0, eps * (x - y)).exp()
            })
            .sum()
    };
    let cells = if nint == 0 { 0 } else { sub * (n - j) as usize };
    let delta = h / sub as f64;
    let t: Vec<f64> = (0..cells)
        .map(|c| h * j as f64 + (c as f64 + 0.5) * delta)
        .collect();
    let mut ops = Complex::ONE;
    for o in &sk.ops {
        ops *= o.get(0, 0);
    }
    let mut times = vec![0.0f64; nint + 2];
    times[0] = h * j as f64;
    times[nint + 1] = h * n as f64;
    let mut acc = Complex::ZERO;
    fn rec(
        depth: usize,
        cmin: usize,
        prod: Complex,
        times: &mut [f64],
        sk: &Chain,
        t: &[f64],
        gval: &dyn Fn(usize, f64, f64) -> Complex,
        dval: &dyn Fn(f64, f64) -> Complex,
        acc: &mut Complex,
    ) {
        let nint = times.len() - 2;
        if depth == 0 {
            let top = times[nint + 1];
            let mut f = gval(nint, top, times[nint]);
            for &(s, e, _) in &sk.lines {
                if e == nint + 1 {
                    f *= dval(top, times[s]);
                }
            }
            *acc += prod * f;
            return;
        }
        let kk = nint - depth + 1;
        for c in cmin..t.len() {
            times[kk] = t[c];
            let mut f = gval(kk - 1, times[kk], times[kk - 1]);
            for &(s, e, _) in &sk.lines {
                if e == kk {
                    f *= dval(times[kk], times[s]);
                }
            }
            rec(depth - 1, c, prod * f, times, sk, t, gval, dval, acc);
        }
    }
    rec(
        nint,
        0,
        Complex::ONE,
        &mut times,
        sk,
        &t,
        &gval,
        &dval,
        &mut acc,
    );
    let value = ops * acc * Complex::new((1.0 / sub as f64).powi(nint as i32), 0.0);
    assemble(sk, "ret", [nint, 0, 0], xi, h, dtau, value)
}

/// An arbiter independent of both evaluators: the greater entry of
/// the first skeletons of orders 1 to 3 by the midpoint rule on
/// sub-grids. Order 1 has no integral and must agree to round-off; at
/// the orders 2 and 3 the rule converges to the value of the chain
/// evaluator as the cell shrinks (its error is linear in the cell).
/// Heavy in debug only for the sub-grid loop; release through
/// `scripts/heavy_gates_par.sh`.
#[test]
#[ignore = "heavy gate (release): the midpoint rule on sub-grids"]
fn chain_matches_a_midpoint_rule() {
    use super::arc::{Arc, WeightCache};
    use super::chain::{Kernels, SigmaSkeleton, entry_cuts as chain_entry_cuts};
    use super::recursion::entry_cuts;
    use crate::skeleton::{lines as skel_lines, sigma_m};
    let (nt, ntau) = (16usize, 32usize);
    let h = 0.6 / nt as f64;
    let fx = setup_at_tau(h, nt, ntau);
    let integ = Integrator::new(KT);
    let dtau = BETA / ntau as f64;
    let ntau = ntau as i64;
    let lines = skel_lines(&fx.pp_ints(), None);
    let arc = Arc::les(nt as i64, nt as i64, ntau);
    let (n, j) = (nt as i64, 11i64);
    for order in [1usize, 2, 3] {
        let sks = sigma_m(&fx.hs, &lines, order);
        eprintln!(
            "[progress] midpoint rule: order {order}, {} skeletons",
            sks.len()
        );
        for (di, d) in sks.iter().enumerate().take(4) {
            let sc = SigmaSkeleton::from_sigma_m(d, &fx.pp_g);
            let ks = Kernels::fit(&sc.chain, &arc, BETA, 1.0e-12, 64);
            assert_eq!(
                ks.coarse, 0,
                "order {order} skeleton {di}: the grid must resolve the Matsubara components"
            );
            let mut cache = WeightCache::new(h, dtau);
            let a: Complex =
                chain_entry_cuts(&sc.chain, &ks, "ret", n, j, ntau, d.sig, &mut cache, &integ)
                    .into_iter()
                    .map(|c| c.value)
                    .sum();
            let b: Complex = entry_cuts(&sc.chain, "ret", n, j, ntau, h, dtau, d.sig, &integ)
                .into_iter()
                .map(|c| c.value)
                .sum();
            assert!(
                (a - b).abs() <= 1.0e-12 * a.abs(),
                "order {order} skeleton {di}: chain {}, reference {}",
                cx(a),
                cx(b)
            );
            let b16 = brute_gtr(&sc.chain, &fx, n, j, h, dtau, d.sig, 16);
            let b32 = brute_gtr(&sc.chain, &fx, n, j, h, dtau, d.sig, 32);
            eprintln!(
                "  order {order} skeleton {di}: lines {:?}: chain {}, midpoint rule 16 cells {}, 32 cells {}",
                d.lines.iter().map(|&(s, e, _)| (s, e)).collect::<Vec<_>>(),
                cx(a),
                cx(b16),
                cx(b32)
            );
            let (d16, d32) = ((b16 - a).abs(), (b32 - a).abs());
            if order == 1 {
                assert!(
                    d32 <= 1.0e-12 * a.abs(),
                    "order 1 skeleton {di}: midpoint rule {}, chain {}",
                    cx(b32),
                    cx(a)
                );
            } else {
                assert!(
                    d32 <= 0.6 * d16 && d32 <= 0.05 * a.abs(),
                    "order {order} skeleton {di}: deviations {d16:.3e} and {d32:.3e} from a value of magnitude {:.3e}",
                    a.abs()
                );
            }
        }
    }
}

/// The Matsubara kernels of the chain evaluator are flagged when the
/// imaginary-time grid does not resolve their basis (then the fit is
/// determined by the points but not between them, and the start-up
/// rows of the left-mixing component are unreliable): the 16-point
/// grid at the tolerance 1e-12, where the basis has about as many
/// functions as there are points, against the 128-point grid.
#[test]
fn imaginary_kernels_flag_an_under_resolved_grid() {
    use super::chain::{SigmaSkeleton, Tables};
    use crate::skeleton::{lines as skel_lines, sigma_m};
    let mut coarse = Vec::new();
    for &(nt, ntau) in &[(24usize, 16usize), (24, 128)] {
        let h = 0.6 / nt as f64;
        let fx = setup_at_tau(h, nt, ntau);
        let lines = skel_lines(&fx.pp_ints(), None);
        let sc = SigmaSkeleton::from_sigma_m(&sigma_m(&fx.hs, &lines, 3)[0], &fx.pp_g);
        let mut tables = Tables::new(nt as i64, ntau as i64, BETA, 1.0e-12, 64);
        let _ks = tables.kernels(&sc.chain);
        coarse.push(tables.coarse);
    }
    assert!(coarse[0] > 0, "the 16-point grid is not flagged");
    assert_eq!(
        coarse[1], 0,
        "the 128-point grid does not resolve the basis"
    );
}

// ---------------------------------------------------------------------------
// The Green's function loop of the reference recursion
// ---------------------------------------------------------------------------

/// A hybridization line read point by point from its stored
/// components, in the conventions of the kernels: the data of
/// `TwoTimeLine` without the fit.
struct PointLine<'a> {
    g: &'a ContourGreen,
    /// The number of real-time points the factors of `vt` cover.
    width: usize,
}

impl super::twotime::RtLine for PointLine<'_> {
    fn gtr(&self, n: i64, j: i64) -> Complex {
        super::gtr_c(self.g, n, j)
    }

    fn tv(&self, n: i64, m: i64) -> Complex {
        super::tv_c(self.g, n, m)
    }

    fn vt(&self, tau: i64, t: i64) -> Complex {
        super::vt_c(self.g, tau, t)
    }

    fn les(&self, j: i64, n: i64) -> Complex {
        super::les_c(self.g, j, n)
    }

    fn vt_nterms(&self) -> usize {
        self.g.ntau + 1
    }

    /// `vt(m, t) = sum_q profile[q][m] factor[q][t]`: the unit profiles.
    fn vt_term(&self, q: usize) -> (Vec<Complex>, Vec<Complex>) {
        let mut profile = vec![Complex::ZERO; self.g.ntau + 1];
        profile[q] = Complex::ONE;
        let factor = (0..self.width as i64)
            .map(|t| self.vt(q as i64, t))
            .collect();
        (profile, factor)
    }
}

/// Whether two operator blocks carry the same entries.
fn same_block(a: &kadanoffbaym::linalg::DenseMat, b: &kadanoffbaym::linalg::DenseMat) -> bool {
    a.nrows() == b.nrows()
        && a.ncols() == b.ncols()
        && (0..a.nrows()).all(|i| (0..a.ncols()).all(|j| a.get(i, j) == b.get(i, j)))
}

/// Whether the skeleton of `green_k` at the order 2 is the chain of
/// the `green2` skeleton `d`: the same sectors, line and operators.
fn same_green_chain(r: &crate::skeleton::GreenK, d: &crate::skeleton::Green2) -> bool {
    r.vertex == d.vertex
        && r.gs == [d.sa, d.sb, d.sc, d.sd]
        && r.lines.len() == 1
        && std::ptr::eq(r.lines[0].2, d.lam)
        && same_block(&r.ops[0], &d.op1)
        && same_block(&r.ops[1], &d.op3)
        && same_block(&r.ops[2], &d.op2)
        && same_block(&r.ops[3], &d.op4)
}

/// `green_k` at the orders 1 and 2 is `green1` and `green2`: the
/// same chains, skeleton by skeleton, with the prefactors of the
/// kernels. The order-2 chain reads `v_0` = vertex creation, `v_1` =
/// creation end of the line (the first arc), `v_2` = vertex
/// annihilation (pinned), `v_3` = annihilation end (the second arc);
/// the line runs back across the cut, from `v_3` to `v_1`.
#[test]
fn green_k_reproduces_green1_and_green2() {
    let fx = setup_at_tau(0.1, 6, 16);
    let verts = verts_up(&fx.hs, 1);
    let pp_ints = fx.pp_ints();
    let lines = crate::skeleton::lines(&pp_ints, None);
    let one = crate::skeleton::green1(&fx.hs, &verts);
    let two = crate::skeleton::green2(&fx.hs, &verts, &lines);
    let k1 = crate::skeleton::green_k(&fx.hs, &verts, &[], 1).unwrap();
    let k2 = crate::skeleton::green_k(&fx.hs, &verts, &lines, 2).unwrap();
    assert!(one.len() > 0 && two.len() > 0);
    assert_eq!((k1.len(), k2.len()), (one.len(), two.len()));
    for d in &one {
        let r = k1
            .iter()
            .find(|r| r.vertex == d.vertex && r.gs == [d.sa, d.sb])
            .expect("the order-1 chain");
        assert_eq!((r.order, r.p, r.lines.len()), (1, 1, 0));
        assert!(
            same_block(&r.ops[0], &d.op2) && same_block(&r.ops[1], &d.op1),
            "the operators at v_0 (creation) and v_1 (annihilation)"
        );
        assert_eq!(r.prefactor, d.prefactor, "order-1 prefactor");
    }
    for d in &two {
        let r = k2
            .iter()
            .find(|r| same_green_chain(r, d))
            .expect("the order-2 chain");
        assert_eq!((r.order, r.p, (r.lines[0].0, r.lines[0].1)), (2, 2, (3, 1)));
        assert_eq!(
            r.prefactor,
            Complex::new(d.prefactor * d.rt_flip, 0.0),
            "order-2 prefactor"
        );
    }
}

/// `green_k` at the order 2 is `green2` with a bosonic line as well,
/// skeleton by skeleton: the prefactor of the kernel,
/// `prefactor * rt_flip`, is the prefactor `i^2 stat xi_sd` of the
/// loop. The phonon sits on the constant vertex here, nonzero in the
/// empty sector too, so that a bosonic loop of the order 2 closes in
/// the even sector as well as in the odd ones (on the density or on
/// the doublon it closes in the odd sectors alone, where the two rules
/// of a bosonic line coincide). With the rule that the native OCA
/// enumeration had for a bosonic line until 2026-12-13 (`prefactor = +1`,
/// `rt_flip = 1`) the loops closing in an even sector came out with
/// the other sign; the exact evolution decided the rule
/// (`tests/holstein_dimer::two_band_atom_realtime_xca2_density_phonon_vs_ed`).
#[test]
fn green_k_reproduces_green2_with_a_bosonic_line() {
    let fx = setup_at_tau(0.1, 6, 16);
    let verts = verts_up(&fx.hs, 1);
    let pp_ints = fx.pp_ints();
    let mut bath = atom_phonon_bath(16, &fx.hs, PhononVertex::Density);
    // the constant vertex: one state per sector of the single-band case
    bath.blocks = (0..fx.hs.ns())
        .map(|s| {
            (
                s,
                kadanoffbaym::linalg::DenseMat::from_slice(1, 1, &[Complex::ONE]),
            )
        })
        .collect();
    let lines = crate::skeleton::lines(&pp_ints, Some(&bath));
    let two = crate::skeleton::green2(&fx.hs, &verts, &lines);
    let k2 = crate::skeleton::green_k(&fx.hs, &verts, &lines, 2).unwrap();
    assert_eq!(two.len(), k2.len(), "the same skeletons");
    let mut bosonic = 0usize;
    let mut even = 0usize;
    for d in &two {
        let r = k2
            .iter()
            .find(|r| same_green_chain(r, d))
            .expect("the order-2 chain");
        assert_eq!(
            r.prefactor,
            Complex::new(d.prefactor * d.rt_flip, 0.0),
            "order-2 prefactor"
        );
        let line = lines
            .iter()
            .find(|l| std::ptr::eq(l.delta, d.lam))
            .expect("the line of the skeleton");
        if !line.fermion {
            bosonic += 1;
            if fx.hs.sectors[d.sd].sig.as_i64() > 0 {
                even += 1;
            }
        }
    }
    assert!(
        bosonic > 0 && even > 0,
        "bosonic loops {bosonic}, of them closing in an even sector {even}"
    );
}

/// The Green's function step of the reference recursion: the loop of
/// every skeleton of `green_k` of the orders `1..=k`, accumulated per
/// vertex on fresh steps at `tstp = n` on the Matsubara grid `ntau`.
/// The kernels store `lmix(n, ntau - m) = conj(lmix(n, m))` and
/// `ret = gtr + conj(les)`; the same is done here.
fn loop_green_step(
    fx: &Fixture,
    k: usize,
    n: i64,
    ntau: i64,
) -> Vec<kadanoffbaym::types::GreenTimeStep> {
    let verts = verts_up(&fx.hs, 1);
    let pp_ints = fx.pp_ints();
    let lines = crate::skeleton::lines(&pp_ints, None);
    let (h, dtau) = (fx.h, BETA / ntau as f64);
    let integ = Integrator::new(KT);
    let mut out: Vec<_> = (0..verts.len())
        .map(|_| empty_green_step(&fx.contour, n))
        .collect();
    for order in 1..=k {
        for sk in &crate::skeleton::green_k(&fx.hs, &verts, &lines, order).unwrap() {
            let r = sk.chain(&fx.pp_g);
            let step = &mut out[sk.vertex];
            let entry = |which: &str, j: i64| {
                super::recursion::green_entry(&r, sk.p, which, n, j, ntau, h, dtau, &integ)
            };
            for j in 0..=n {
                let les = entry("les", j);
                step.ret.raw_block_at_mut(n, j)[0] += entry("gtr", j) + les.conj();
                step.less.raw_block_at_mut(j, n)[0] += les;
            }
            for m in 0..=ntau {
                step.lmix.raw_block_at_mut(0, ntau - m)[0] += entry("lmix", m).conj();
            }
        }
    }
    out
}

/// The Green's function step of the kernels of `green.rs` to the
/// order `k` (1 or 2): the bare chains and, at the order 2, the
/// vertex corrections through point reads of their lines.
fn kernel_green_step(fx: &Fixture, k: usize, n: i64) -> Vec<kadanoffbaym::types::GreenTimeStep> {
    let verts = verts_up(&fx.hs, 1);
    let mut out = super::green::bare_green_tstp(&fx.contour, n, &fx.hs, &fx.pp_g, &verts);
    if k >= 2 {
        let pp_ints = fx.pp_ints();
        let lines = crate::skeleton::lines(&pp_ints, None);
        let integ = Integrator::new(KT);
        for d in &crate::skeleton::green2(&fx.hs, &verts, &lines) {
            let line = PointLine {
                g: d.lam,
                width: (n.max(KT) + 1) as usize,
            };
            super::green::add_green_tstp_2(
                n,
                d,
                &line,
                &fx.pp_g,
                BETA,
                fx.h,
                KT,
                &integ,
                &mut out[d.vertex],
            );
        }
    }
    out
}

/// The worst deviations of `got` against `want` away from the
/// start-up rows, per component: `ret(n, j)` and `less(j, n)` for
/// `KT <= j <= n - KT`, `lmix(n, ntau - m)` for `KT <= m <= ntau - KT`.
fn green_loop_deviation(
    got: &[kadanoffbaym::types::GreenTimeStep],
    want: &[kadanoffbaym::types::GreenTimeStep],
    n: i64,
    ntau: i64,
) -> [(f64, f64); 3] {
    let mut dev = [(0.0f64, 0.0f64); 3];
    let mut note = |c: usize, a: Complex, b: Complex| {
        assert!(finite(a) && finite(b), "component {c}: {a} vs {b}");
        dev[c].0 = dev[c].0.max((a - b).abs());
        dev[c].1 = dev[c].1.max(b.abs());
    };
    for (g, w) in got.iter().zip(want) {
        for j in KT..=(n - KT) {
            note(0, g.ret.raw_block_at(n, j)[0], w.ret.raw_block_at(n, j)[0]);
            note(
                1,
                g.less.raw_block_at(j, n)[0],
                w.less.raw_block_at(j, n)[0],
            );
        }
        for m in KT..=(ntau - KT) {
            note(
                2,
                g.lmix.raw_block_at(0, ntau - m)[0],
                w.lmix.raw_block_at(0, ntau - m)[0],
            );
        }
    }
    drop(note);
    dev
}

/// The solution of the linear system `a x = b` with partial pivoting.
fn solve_complex(mut a: Vec<Vec<Complex>>, mut b: Vec<Complex>) -> Vec<Complex> {
    let n = b.len();
    for col in 0..n {
        let piv = (col..n)
            .max_by(|&i, &j| a[i][col].abs().total_cmp(&a[j][col].abs()))
            .unwrap();
        a.swap(col, piv);
        b.swap(col, piv);
        let (piv, piv_b) = (a[col].clone(), b[col]);
        for r in col + 1..n {
            let f = a[r][col] / piv[col];
            for c in col..n {
                a[r][c] -= f * piv[c];
            }
            b[r] -= f * piv_b;
        }
    }
    let mut x = vec![Complex::ZERO; n];
    for r in (0..n).rev() {
        let mut s = b[r];
        for c in r + 1..n {
            s -= a[r][c] * x[c];
        }
        x[r] = s / a[r][r];
    }
    x
}

/// The constants the kernel implies for the Matsubara cuts of the
/// order-2 loop, per skeleton: a least-squares fit of the kernel value
/// of `lmix` against the raw cuts of the reference (a diagnostic for
/// a failing gate). The blocks of the lmix arc are `L`, `I (0..m)`,
/// `I (m..ntau)` and `R`, and the cuts are read in the order
/// `[1, 0, 0, 1]`, `[0, 1, 0, 1]`, `[1, 0, 1, 0]`, `[0, 1, 1, 0]`.
fn fitted_matsubara_cut_constants(
    fx: &Fixture,
    n: i64,
    ntau: i64,
) -> Vec<(Vec<usize>, Vec<Complex>)> {
    let verts = verts_up(&fx.hs, 1);
    let pp_ints = fx.pp_ints();
    let lines = crate::skeleton::lines(&pp_ints, None);
    let two = crate::skeleton::green2(&fx.hs, &verts, &lines);
    let k2 = crate::skeleton::green_k(&fx.hs, &verts, &lines, 2).unwrap();
    let (h, dtau) = (fx.h, BETA / ntau as f64);
    let integ = Integrator::new(KT);
    let cuts: [[usize; 4]; 4] = [[1, 0, 0, 1], [0, 1, 0, 1], [1, 0, 1, 0], [0, 1, 1, 0]];
    let mut out = Vec::new();
    for d in &two {
        let r = k2
            .iter()
            .find(|r| same_green_chain(r, d))
            .expect("the order-2 chain");
        let ch = r.chain(&fx.pp_g);
        let line = PointLine {
            g: d.lam,
            width: (n.max(KT) + 1) as usize,
        };
        let mut step = empty_green_step(&fx.contour, n);
        super::green::add_green_tstp_2(n, d, &line, &fx.pp_g, BETA, fx.h, KT, &integ, &mut step);
        // the normal equations of `value(m) = sum_cut row[cut](m) c[cut]`
        let (mut a, mut b) = (vec![vec![Complex::ZERO; 4]; 4], vec![Complex::ZERO; 4]);
        for m in KT..=(ntau - KT) {
            let value = step.lmix.raw_block_at(0, ntau - m)[0].conj();
            let mut row = vec![Complex::ZERO; 4];
            for (cut, raw) in super::recursion::green_cuts(&ch, r.p, "lmix", n, m, ntau, &integ) {
                let slot = cuts
                    .iter()
                    .position(|c| c.as_slice() == cut.as_slice())
                    .expect("a Matsubara cut");
                let (nl, ni, nr) = (cut[0], cut[1] + cut[2], cut[3]);
                let mut v = r.prefactor * raw;
                for _ in 0..nl + nr {
                    v *= Complex::new(h, 0.0);
                }
                for _ in 0..ni {
                    v *= Complex::new(dtau, 0.0);
                }
                row[slot] = v;
            }
            for i in 0..4 {
                for j in 0..4 {
                    a[i][j] += row[i].conj() * row[j];
                }
                b[i] += row[i].conj() * value;
            }
        }
        out.push((r.gs.clone(), solve_complex(a, b)));
    }
    out
}

/// The Green's function loop of the reference recursion against the
/// kernels of `green.rs` at the orders 1 and 2, away from the
/// start-up rows. The order 1 has no integral. At the order 2 every
/// cut is the same quadrature as in the kernel up to the Matsubara
/// start-up rows (left out): the deviations are rounding.
#[test]
fn green_loop_matches_the_order1_and_order2_kernels() {
    const TOL: f64 = 1.0e-11;
    let (nt, ntau) = (16usize, 32usize);
    let fx = setup_at_tau(0.1, nt, ntau);
    let n = nt as i64;
    for k in 1..=2 {
        let got = loop_green_step(&fx, k, n, ntau as i64);
        let want = kernel_green_step(&fx, k, n);
        let dev = green_loop_deviation(&got, &want, n, ntau as i64);
        let shown: Vec<String> = dev
            .iter()
            .map(|d| format!("{:.3e} / {:.3e}", d.0, d.1))
            .collect();
        eprintln!(
            "green loop order {k}: worst deviation / scale per component (ret, les, lmix) {shown:?}"
        );
        if k == 2 && dev[2].0 >= TOL * dev[2].1.max(1.0e-300) {
            for (gs, c) in fitted_matsubara_cut_constants(&fx, n, ntau as i64) {
                eprintln!(
                    "order 2, sectors {gs:?}: constants of the Matsubara cuts [1,0,0,1], [0,1,0,1], [1,0,1,0], [0,1,1,0] fitted to the kernel (expected -1, -i, i, -1): {c:?}"
                );
            }
        }
        for c in 0..3 {
            assert!(
                dev[c].0 < TOL * dev[c].1.max(1.0e-300),
                "order {k}, component {c}: {:.3e} against the scale {:.3e}",
                dev[c].0,
                dev[c].1
            );
        }
    }
}

// ---------------------------------------------------------------------------
// The Green's function loop of the reference recursion on the Matsubara
// axis
// ---------------------------------------------------------------------------

/// `G^M(tau)` of the order `order` from `xca::evaluator` at the times
/// `taus`: the correlator of the up-spin annihilation and creation
/// operators on the nodes of the grid, turned into coefficients and
/// evaluated; with the phonon bath of the atomic case
/// ([`atom_phonon_bath`] on the grid and with the vertex of `phonon`,
/// when given) attached to the evaluator.
fn atom_dlr_green_on(
    order: usize,
    taus: &[f64],
    phonon: Option<(usize, PhononVertex)>,
) -> Vec<Complex> {
    use crate::xca::bridge::Model;
    use crate::xca::evaluator::Evaluator;
    use crate::xca::imtime::ImTimeOps;
    use crate::xca::sectors::atomic_ppgf;
    use kadanoffbaym::types::MATSUBARA;
    let (hs, ham) = atom_model();
    let itops = ImTimeOps::new(ATOM_BETA, ATOM_BETA * ATOM_W_MAX, ATOM_EPS);
    let model = Model::new(&hs, &ham, MATSUBARA).unwrap();
    let (g0, _) = atomic_ppgf(&model.fock, &model.h_loc, &itops);
    let (poles, coeffs) = atom_pole_form();
    let mut ev = Evaluator::new(&itops, &model.fock, &poles, &coeffs).unwrap();
    if let Some((ntau, vertex)) = phonon {
        let bath = atom_phonon_bath(ntau, &hs, vertex);
        ev.set_boson_bath(crate::xca::bridge::boson_on_basis(&itops, &bath, &model).unwrap())
            .unwrap();
    }
    let corr = ev.green_function_order(&g0, order).unwrap();
    let n = model.fock.c.len();
    assert_eq!(corr.len(), itops.r * n * n);
    let col: Vec<Complex> = (0..itops.r).map(|t| corr[t * n * n]).collect();
    let mut coefs = vec![Complex::ZERO; itops.r];
    itops.vals2coefs_columns_into(&col, 1, &mut coefs);
    taus.iter()
        .map(|&tau| {
            let mut out = [Complex::ZERO];
            itops.coefs2eval_columns_into(&coefs, 1, tau, &mut out);
            out[0]
        })
        .collect()
}

/// The Green's function loop of the reference recursion (the skeletons
/// of the order `order`, summed) and the correlator of `xca::evaluator` of the
/// same order, per time, with every internal vertex on C3: the
/// right-mixing component of the loop at `t = 0`. The times are
/// `tau = beta / 4, beta / 2, 3 beta / 4, beta`. A progress line is
/// printed every 16 skeletons.
fn atom_green_pair(order: usize, ntau: usize) -> (Vec<Complex>, Vec<Complex>) {
    atom_green_pair_on(order, ntau, None)
}

/// [`atom_green_pair`] with the phonon bath of the atomic case
/// ([`atom_phonon_bath`]) when `phonon`: the bosonic lines among the
/// lines of the loops on both sides.
fn atom_green_pair_on(
    order: usize,
    ntau: usize,
    phonon: Option<(usize, PhononVertex)>,
) -> (Vec<Complex>, Vec<Complex>) {
    use super::recursion::green_entry;
    use crate::skeleton::{green_k, lines as skel_lines};
    let integ = Integrator::new(KT);
    let atom = Atom::new(ntau);
    let pp_ints = atom.pp_ints();
    let bath = phonon.map(|(_, vertex)| atom_phonon_bath(ntau, &atom.hs, vertex));
    let lines = skel_lines(&pp_ints, bath.as_ref());
    let verts = verts_up(&atom.hs, 1);
    let sks = green_k(&atom.hs, &verts, &lines, order).unwrap();
    let taus_idx: Vec<usize> = (1..=4).map(|q| ntau * q / 4).collect();
    let taus: Vec<f64> = taus_idx
        .iter()
        .map(|&j| ATOM_BETA * j as f64 / ntau as f64)
        .collect();
    let dlr = atom_dlr_green_on(order, &taus, phonon);
    let mut rec = vec![Complex::ZERO; taus_idx.len()];
    let start = std::time::Instant::now();
    for (i, sk) in sks.iter().enumerate() {
        let r = sk.chain(&atom.pp_g);
        for (q, &j) in taus_idx.iter().enumerate() {
            rec[q] += green_entry(
                &r,
                sk.p,
                "lmix",
                0,
                j as i64,
                ntau as i64,
                0.1,
                ATOM_BETA / ntau as f64,
                &integ,
            );
        }
        if (i + 1) % 16 == 0 || i + 1 == sks.len() {
            eprintln!(
                "[progress] green loop order {order} ntau {ntau}{}: {}/{} skeletons after {:.1} s",
                phonon_suffix(phonon),
                i + 1,
                sks.len(),
                start.elapsed().as_secs_f64()
            );
        }
    }
    (rec, dlr)
}

/// The relation between the prefactor conventions of the reference and
/// of `xca::evaluator`, fixed by the order 1, which has no integral: the
/// right-mixing component of the loop at `t = 0` against the Matsubara
/// correlator.
fn atom_green_relation() -> Complex {
    let (rec, dlr) = atom_green_pair(1, 16);
    rec[0] / dlr[0]
}

/// The relative deviation of the Green's function loop of the reference
/// recursion from the correlator of `xca::evaluator` of the order `order`,
/// per time `tau = beta / 4, beta / 2, 3 beta / 4`. At `tau = beta` the
/// crossing term vanishes (the second stretch of the ring shrinks to a
/// point): the reference returns exactly zero and the interpolation of
/// `xca::evaluator` zero up to rounding, no ratio forms there.
fn atom_green_deviation(order: usize, ntau: usize, relation: Complex) -> Vec<f64> {
    atom_green_deviation_on(order, ntau, relation, None)
}

/// [`atom_green_deviation`] with the phonon bath ([`atom_phonon_bath`])
/// when `phonon`.
fn atom_green_deviation_on(
    order: usize,
    ntau: usize,
    relation: Complex,
    phonon: Option<(usize, PhononVertex)>,
) -> Vec<f64> {
    let (rec, dlr) = atom_green_pair_on(order, ntau, phonon);
    rec.iter()
        .copied()
        .zip(dlr.iter().copied())
        .take(3)
        .map(|(r, d)| (r - relation * d).abs() / (relation * d).abs())
        .collect()
}

/// The Green's function loop of the reference recursion against the
/// correlator of the equilibrium evaluator `xca::evaluator` (validated against
/// TRIQS/xca) on the Matsubara axis, with every internal vertex on C3.
/// Order 1 has no integral and fixes the relation between the two
/// prefactor conventions, `G^rangle(0, tau) = i G^M(tau)`: the same
/// phase at every time. Orders 2 and 3 must follow the same relation up
/// to the quadrature error of the grid: the deviation stays below
/// `FINE` on the fine grid and falls by at least `DROP` when the step
/// is halved. A wrong topology sign, a wrong crossing sign or a missing
/// topology would not converge.
#[test]
fn green_loop_matches_xca_dlr_on_the_matsubara_axis() {
    let relation = atom_green_relation();
    assert!(
        (relation.abs() - 1.0).abs() < 1.0e-10,
        "the relation {relation} is not a phase"
    );
    for ntau in [16usize, 32] {
        let (rec, dlr) = atom_green_pair(1, ntau);
        for q in 0..rec.len() {
            let ratio = rec[q] / dlr[q];
            assert!(
                (ratio - relation).abs() < 1.0e-10,
                "order 1, ntau {ntau}, time index {q}: ratio {ratio}, relation {relation}"
            );
        }
    }
    const DROP: f64 = 4.0;
    for (order, fine) in [(2usize, 1.0e-3f64), (3, 6.0e-3)] {
        let coarse = atom_green_deviation(order, 16, relation);
        let fine_dev = atom_green_deviation(order, 32, relation);
        for q in 0..coarse.len() {
            let (c, f) = (coarse[q], fine_dev[q]);
            assert!(f < fine, "order {order}, time index {q}: fine {f:.3e}");
            assert!(
                c >= DROP * f,
                "order {order}, time index {q}: coarse {c:.3e}, fine {f:.3e}"
            );
        }
    }
}

/// [`green_loop_matches_xca_dlr_on_the_matsubara_axis`] at order 4: the
/// 27 connected chord diagrams of the order (72 skeletons). Heavy: run
/// it in release through `scripts/xca_heavy_gates.sh`.
#[test]
#[ignore = "heavy gate (release): the 27 order-4 topologies, two grids"]
fn green_loop_matches_xca_dlr_at_order_4() {
    const FINE: f64 = 3.0e-3;
    const DROP: f64 = 4.0;
    let relation = atom_green_relation();
    let coarse = atom_green_deviation(4, 16, relation);
    let fine = atom_green_deviation(4, 32, relation);
    for q in 0..coarse.len() {
        let (c, f) = (coarse[q], fine[q]);
        assert!(f < FINE, "order 4, time index {q}: fine {f:.3e}");
        assert!(
            c >= DROP * f,
            "order 4, time index {q}: coarse {c:.3e}, fine {f:.3e}"
        );
    }
}

/// [`green_loop_matches_xca_dlr_on_the_matsubara_axis`] with the
/// phonon bath ([`atom_phonon_bath`]) on the doublon and on the total
/// density: the bosonic lines of the Green's function loops through the
/// enumeration, the statistics signs and the contour-ordered reads of
/// the reference, a bosonic line across the cut of a loop included,
/// against the equilibrium evaluator with the same bath. The order 1
/// has no line, so the phase between the two prefactor conventions is
/// the fermionic one ([`atom_green_relation`]).
///
/// Measured on the fine grid `32`: at most `2.2e-4` (doublon, order
/// 3), after a drop of at least `24` from the grid `16`. What the gate
/// sees of the enumeration is its sign rule: with a further factor per
/// bosonic line in the prefactor of `green_k` every loop with one
/// bosonic line closing in an even sector came out negated, and the
/// density at the order 3 stayed at `5.7e-2` on both grids.
#[test]
fn green_loop_holstein_matches_xca_dlr_on_the_matsubara_axis() {
    let relation = atom_green_relation();
    const FINE: f64 = 1.0e-3;
    const DROP: f64 = 8.0;
    for vertex in [PhononVertex::Doublon, PhononVertex::Density] {
        for order in [2usize, 3] {
            let coarse = atom_green_deviation_on(order, 16, relation, Some((16, vertex)));
            let fine = atom_green_deviation_on(order, 32, relation, Some((32, vertex)));
            for q in 0..coarse.len() {
                let (c, f) = (coarse[q], fine[q]);
                eprintln!(
                    "green loop against xca::evaluator, {vertex:?}, order {order}, time index {q}: coarse {c:.3e}, fine {f:.3e}"
                );
                assert!(
                    f < FINE,
                    "order {order}, {vertex:?}, time index {q}: fine {f:.3e}"
                );
                assert!(
                    c >= DROP * f,
                    "order {order}, {vertex:?}, time index {q}: coarse {c:.3e}, fine {f:.3e}"
                );
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Propagators of rank 2
// ---------------------------------------------------------------------------

/// [`setup_at_tau`] with two-pole pseudo-particle propagators: every
/// kernel of a propagator has rank 2 there (the stock fixture fills a
/// single exponential per sector).
fn setup_two_pole(h: f64, nt: usize, ntau: usize) -> Fixture {
    let Fixture {
        hs,
        d1,
        contour,
        h,
        nt,
        pp_g: _,
    } = setup_at_tau(h, nt, ntau);
    let dtau = BETA / ntau as f64;
    let mut pp_g = Vec::new();
    for s in 0..hs.ns() {
        let mut g = PseudoGreen::new(&contour, hs.sectors[s].sig, Complex::ZERO);
        for &(de, w) in &[(0.3, 0.6), (1.1, 0.4)] {
            let n_s = (-BETA * de).exp();
            for n in 0..=nt as i64 {
                for jj in 0..=n {
                    let e = (-Complex::I * de * h * (n - jj) as f64).exp();
                    g.ret.block_mut(g.ret.idx(n, jj))[0] +=
                        Complex::new(0.0, -1.0) * w * (1.0 + n_s) * e;
                    g.less.block_mut(g.less.idx(jj, n))[0] += Complex::new(0.0, 1.0) * w * n_s * e;
                }
                for m in 0..=(ntau as i64) {
                    let e = (-Complex::I * de * h * n as f64).exp();
                    g.lmix.raw_block_at_mut(n, m)[0] += Complex::new(0.0, 1.0)
                        * w
                        * (1.0 + n_s)
                        * e
                        * Complex::new((-de * dtau * m as f64).exp(), 0.0);
                }
            }
            for m in 0..=(ntau as i64) {
                g.mat.raw_mut()[m as usize] += Complex::new(
                    hs.sectors[s].sig.as_i64() as f64
                        * w
                        * (1.0 + n_s)
                        * (-de * (BETA - dtau * m as f64)).exp(),
                    0.0,
                );
            }
        }
        pp_g.push(g);
    }
    Fixture {
        hs,
        pp_g,
        d1,
        contour,
        h,
        nt,
    }
}

/// The chain evaluator against the reference recursion on the
/// two-pole fixture, the skeletons of the order `order`, on the grid
/// `nt`/`ntau`: per component (`ret`, `les`, `lmix`) the largest
/// deviation over the entries away from the start-up rows, relative
/// to the largest entry of the component.
fn two_pole_deviation(order: usize, nt: usize, ntau: usize) -> [f64; 3] {
    use super::arc::{Arc, WeightCache};
    use super::chain::{Kernels, SigmaSkeleton, entry_cuts as chain_entry};
    use super::recursion::entry_cuts as ref_entry;
    use crate::skeleton::{lines as skel_lines, sigma_m};
    let h = 0.6 / nt as f64;
    let dtau = BETA / ntau as f64;
    let fx = setup_two_pole(h, nt, ntau);
    let integ = Integrator::new(KT);
    let (n, ntau) = (nt as i64, ntau as i64);
    let lines = skel_lines(&fx.pp_ints(), None);
    let all = sigma_m(&fx.hs, &lines, order);
    let mut cache = WeightCache::new(h, dtau);
    let arc = Arc::les(n.max(KT), n.max(KT), ntau);
    let (mut worst, mut scale) = ([0.0f64; 3], [0.0f64; 3]);
    for d in &all {
        let sc = SigmaSkeleton::from_sigma_m(d, &fx.pp_g);
        let sk = &sc.chain;
        let ks = Kernels::fit(sk, &arc, BETA, 1.0e-12, 64);
        assert_eq!(
            ks.coarse, 0,
            "grid {nt}/{ntau} does not resolve the Matsubara components"
        );
        for (c, which) in ["ret", "les", "lmix"].iter().enumerate() {
            // the entries away from the start-up rows, as in
            // `chain_sigma_m_dev` (`j` the slot `mm` of lmix)
            let (lo, hi) = match *which {
                "ret" => (0, n - KT),
                "les" => (KT, n),
                _ => (0, ntau - KT),
            };
            for j in lo..=hi {
                let arg = if *which == "lmix" { ntau - j } else { j };
                let got: Complex =
                    chain_entry(sk, &ks, which, n, arg, ntau, d.sig, &mut cache, &integ)
                        .into_iter()
                        .map(|v| v.value)
                        .sum();
                let want: Complex = ref_entry(sk, which, n, arg, ntau, h, dtau, d.sig, &integ)
                    .into_iter()
                    .map(|v| v.value)
                    .sum();
                scale[c] = scale[c].max(want.abs());
                worst[c] = worst[c].max((got - want).abs());
            }
        }
    }
    std::array::from_fn(|c| {
        if scale[c] > 1.0e-300 {
            worst[c] / scale[c]
        } else {
            0.0
        }
    })
}

/// The chain evaluator against the reference recursion on two-pole
/// propagators (order 2, every skeleton of the single-band model): a
/// kernel of rank 2 pairs its two factors by their index, which single
/// exponentials cannot tell (`sum_q a[q][0] b[q][x]` and
/// `(sum_q a[q][0]) (sum_q b[q][x])` coincide at rank 1). The stock
/// fixture is of rank 1, so its gates miss an index summed too early:
/// this one caught the base propagator of the first step, wrong by ten
/// per cent there. The deviation is round-off on the real
/// axis and `2e-13` on the Matsubara one (their start-up rows
/// differ); the gate allows `1e-11`.
#[test]
fn chain_pairs_the_factors_of_a_propagator_of_rank_2() {
    let dev = two_pole_deviation(2, 16, 64);
    for (c, which) in ["ret", "les", "lmix"].iter().enumerate() {
        assert!(dev[c] < 1.0e-11, "{which}: {:.3e}", dev[c]);
    }
}

// ---------------------------------------------------------------------------
// The chain evaluator of the Green's function loops
// ---------------------------------------------------------------------------

/// The chain evaluator of the Green's function loops against the
/// reference recursion: per component (`gtr`, `les`, `lmix`) the
/// largest deviation over the entries away from the start-up rows and
/// from the short blocks the chain completes (the reference keeps the
/// truncated stencils there) of the grid `nt`/`ntau` and the loops of
/// the order `order`, relative
/// to the largest entry of the component. `two_pole` takes the fixture
/// with propagators of rank 2 ([`setup_two_pole`]).
fn chain_loop_deviation(order: usize, nt: usize, ntau: usize, two_pole: bool) -> [f64; 3] {
    chain_loop_deviation_on(order, nt, ntau, two_pole, None)
}

/// [`chain_loop_deviation`] with the phonon bath of the fixture on the
/// vertex `phonon` ([`phonon_bath_on`]) when given: the bosonic lines
/// then are among the lines of the loops.
fn chain_loop_deviation_on(
    order: usize,
    nt: usize,
    ntau: usize,
    two_pole: bool,
    phonon: Option<PhononVertex>,
) -> [f64; 3] {
    use crate::skeleton::{green_k, lines as skel_lines};
    let h = 0.6 / nt as f64;
    let fx = if two_pole {
        setup_two_pole(h, nt, ntau)
    } else {
        setup_at_tau(h, nt, ntau)
    };
    let bath = phonon.map(|vertex| phonon_bath_on(fx.nt, ntau, BETA, h, &fx.hs, vertex));
    let lines = skel_lines(&fx.pp_ints(), bath.as_ref());
    let verts = verts_up(&fx.hs, 1);
    chain_skeletons_deviation(
        &fx,
        &green_k(&fx.hs, &verts, &lines, order).unwrap(),
        order,
        nt,
        ntau,
    )
}

/// The worst deviation of the chain evaluator from the reference
/// recursion over the loops `loops` of the fixture `fx`, per component
/// `gtr`, `les`, `lmix`, relative to the largest entry of the
/// component: on the real-time step `nt` of the grid `nt`/`ntau`, at
/// every entry away from the start-up rows and from the short blocks
/// the chain completes ([`green_entry_cuts`]), at least `KT` points
/// from both ends of the arc.
fn chain_skeletons_deviation(
    fx: &Fixture,
    loops: &[crate::skeleton::GreenK],
    order: usize,
    nt: usize,
    ntau: usize,
) -> [f64; 3] {
    use super::arc::WeightCache;
    use super::chain::{Tables, green_entry_cuts};
    use super::recursion::green_entry;
    let (h, dtau) = (fx.h, BETA / ntau as f64);
    let integ = Integrator::new(KT);
    let (n, ntau) = (nt as i64, ntau as i64);
    let (mut worst, mut scale) = ([0.0f64; 3], [0.0f64; 3]);
    for (i, g) in loops.iter().enumerate() {
        let sk = g.chain(&fx.pp_g);
        for (c, which) in ["gtr", "les", "lmix"].iter().enumerate() {
            let mut tables = Tables::new_loops(which, n.max(KT), ntau, BETA, 1.0e-12, 64);
            let ks = tables.kernels(&sk);
            assert_eq!(tables.coarse, 0, "{which} on {nt}/{ntau}");
            let mut cache = WeightCache::new(h, dtau);
            // the entries away from the start-up rows and from the short
            // blocks the chain completes (`green_entry_cuts`): at least
            // `KT` points from both ends of the arc
            let (lo, hi) = match *which {
                "gtr" | "les" => (KT, n - KT),
                _ => (KT, ntau - KT),
            };
            for j in lo..=hi {
                let got: Complex =
                    green_entry_cuts(&sk, g.p, &ks, which, n, j, ntau, &mut cache, &integ)
                        .into_iter()
                        .map(|(_, v)| v)
                        .sum();
                let want = green_entry(&sk, g.p, which, n, j, ntau, h, dtau, &integ);
                scale[c] = scale[c].max(want.abs());
                worst[c] = worst[c].max((got - want).abs());
            }
        }
        eprintln!(
            "[progress] chain loop order {order} on {nt}/{ntau}: {} of {} loops done (pin {}, {} lines)",
            i + 1,
            loops.len(),
            g.p,
            sk.lines.len()
        );
    }
    std::array::from_fn(|c| {
        if scale[c] > 1.0e-300 {
            worst[c] / scale[c]
        } else {
            0.0
        }
    })
}

/// The chain evaluator of the Green's function loops reproduces the
/// reference recursion at the orders 1 to 3: on every entry away from
/// the start-up rows and from the short blocks of the grid `12`/`32`
/// (`12` points leave `3` entries of `gtr` and `les` between the two
/// ends), with the stock fixture and the one with propagators of rank 2
/// (measured: `1e-13` at most at the orders 1 and 2, `1e-8` at most at
/// the order 3).
#[test]
fn chain_loops_match_the_reference() {
    for two_pole in [false, true] {
        for order in [1usize, 2] {
            let dev = chain_loop_deviation(order, 12, 32, two_pole);
            for (c, which) in ["gtr", "les", "lmix"].iter().enumerate() {
                assert!(
                    dev[c] < 1.0e-11,
                    "two-pole {two_pole}, order {order}, {which} on 12/32: {}",
                    dev[c]
                );
            }
        }
        let dev = chain_loop_deviation(3, 12, 32, two_pole);
        for (c, which) in ["gtr", "les", "lmix"].iter().enumerate() {
            assert!(
                dev[c] < 1.0e-7,
                "two-pole {two_pole}, order 3, {which} on 12/32: {}",
                dev[c]
            );
        }
    }
}

/// The chain evaluator of the Green's function loops reproduces the
/// reference recursion with the phonon lines, on the doublon and on
/// the density, at the orders 2 and 3: the same entries and the grid
/// `12`/`32` as [`chain_loops_match_the_reference`] (measured: at
/// most `3.6e-13` at the order 2; at the order 3 at most `1.2e-9` with
/// the phonon on the doublon and `1.1e-6` on `lmix` with it on the
/// density, a discretization difference of the imaginary axis, see
/// [`chain_loops_with_phonons_converge_to_the_reference`]).
#[test]
fn chain_loops_with_phonons_match_the_reference() {
    for vertex in [PhononVertex::Doublon, PhononVertex::Density] {
        let dev = chain_loop_deviation_on(2, 12, 32, false, Some(vertex));
        eprintln!(
            "chain loop order 2 {} vs the reference recursion: worst deviation / scale per component (gtr, les, lmix) {:?}",
            phonon_suffix(Some((0, vertex))),
            dev
        );
        for (c, which) in ["gtr", "les", "lmix"].iter().enumerate() {
            assert!(
                dev[c] < 1.0e-11,
                "{which} on 12/32 with the phonon on the {}: {}",
                phonon_suffix(Some((0, vertex))),
                dev[c]
            );
        }
        let dev = chain_loop_deviation_on(3, 12, 32, false, Some(vertex));
        eprintln!(
            "chain loop order 3 {} vs the reference recursion: worst deviation / scale per component (gtr, les, lmix) {:?}",
            phonon_suffix(Some((0, vertex))),
            dev
        );
        for (c, which) in ["gtr", "les", "lmix"].iter().enumerate() {
            assert!(
                dev[c] < 1.0e-5,
                "{which} on 12/32 with the phonon on the {}: {}",
                phonon_suffix(Some((0, vertex))),
                dev[c]
            );
        }
    }
}

/// The deviations at the order 3 with the phonon on the density are
/// discretization ones of the imaginary axis: on `12`/`32`, `12`/`64`
/// and `12`/`128` the one of `lmix` is `1.1e-6`, `5.0e-9`, `2.2e-11`,
/// while refining the real axis alone leaves it unchanged (`24`/`32`
/// and `24`/`64` measured as well). On `12`/`64` they stay below
/// `FINE`, after a drop of at least `DROP` from `12`/`32`.
#[test]
#[ignore = "the reference recursion of the order 3 with the phonon on the density on two grids: about 45 s in a release build"]
fn chain_loops_with_phonons_converge_to_the_reference() {
    const FINE: f64 = 1.0e-7;
    const DROP: f64 = 20.0;
    let coarse = chain_loop_deviation_on(3, 12, 32, false, Some(PhononVertex::Density));
    let fine = chain_loop_deviation_on(3, 12, 64, false, Some(PhononVertex::Density));
    eprintln!(
        "chain loop order 3 with the phonon on the density vs the reference recursion: coarse {:?}, fine {:?}",
        coarse, fine
    );
    for (c, which) in ["gtr", "les", "lmix"].iter().enumerate() {
        assert!(
            fine[c] < FINE,
            "order 3 with the phonon on the density, {which} on 12/64: {}",
            fine[c]
        );
        assert!(
            fine[c] * DROP <= coarse[c],
            "order 3 with the phonon on the density, {which}: {} on 12/64 against {} on 12/32",
            fine[c],
            coarse[c]
        );
    }
}

/// The deviations at the order 3 are discretization ones: on the fine
/// grid `24`/`64` they stay below `FINE`, after a drop of at least
/// `DROP` from the coarse grid `12`/`32`. The reference recursion of
/// the order 3 takes minutes in a debug build.
#[test]
#[ignore = "the reference recursion of the order 3 on two grids: about a minute in a release build"]
fn chain_loops_converge_to_the_reference() {
    const FINE: f64 = 2.0e-10;
    const DROP: f64 = 20.0;
    for two_pole in [false, true] {
        let coarse = chain_loop_deviation(3, 12, 32, two_pole);
        let fine = chain_loop_deviation(3, 24, 64, two_pole);
        for (c, which) in ["gtr", "les", "lmix"].iter().enumerate() {
            assert!(
                fine[c] < FINE,
                "two-pole {two_pole}, order 3, {which} on 24/64: {}",
                fine[c]
            );
            assert!(
                fine[c] * DROP <= coarse[c],
                "two-pole {two_pole}, order 3, {which}: {} on 24/64 against {} on 12/32",
                fine[c],
                coarse[c]
            );
        }
    }
}

/// The static analytic single level `eps` on the contour of the grid
/// `(nt, ntau, kt, beta, h)`: a free level solved on the contour by
/// the KB Dyson equation (the construction of the single-band dimer
/// bench).
fn free_level(eps: f64, grid: (usize, usize, usize, f64, f64)) -> ContourGreen {
    let (nt, ntau, kt, beta, h) = grid;
    let contour = Contour::new(nt as i64, ntau as i64, 1, 1, nt as f64 * h, beta);
    let mut g = ContourGreen::new(&contour, Sign::Fermi, Complex::ZERO);
    let sig = ContourGreen::new(&contour, Sign::Fermi, Complex::ZERO);
    let mut hf = kadanoffbaym::types::TimeFunction::zeros(nt, 1, 1);
    for tstp in -1..=(nt as i64) {
        hf.block_mut(tstp)[0] = Complex::new(eps, 0.0);
    }
    kadanoffbaym::dyson::dyson_mat(
        &mut g,
        &sig,
        0.0,
        &hf,
        beta,
        kt as i64,
        kadanoffbaym::base::MatsubaraMethod::Fixpoint,
        true,
        None,
        1e-12,
    );
    kadanoffbaym::dyson::dyson_start(&mut g, 0.0, &hf, &sig, beta, h, kt as i64);
    for tstp in (kt as i64 + 1)..=(nt as i64) {
        kadanoffbaym::dyson::dyson_timestep(tstp, &mut g, 0.0, &hf, &sig, beta, h, kt as i64);
    }
    g
}

/// A single-particle Green's function scaled by `w`, component by
/// component.
fn scaled_level(g: &ContourGreen, w: f64, grid: (usize, usize, usize, f64, f64)) -> ContourGreen {
    let (nt, ntau, _, beta, h) = grid;
    let contour = Contour::new(nt as i64, ntau as i64, 1, 1, nt as f64 * h, beta);
    let wc = Complex::new(w, 0.0);
    let mut out = ContourGreen::new(&contour, Sign::Fermi, Complex::ZERO);
    for n in 0..=(nt as i64) {
        for jj in 0..=n {
            out.ret.block_mut(out.ret.idx(n, jj))[0] = g.ret.block(g.ret.idx(n, jj))[0] * wc;
            out.less.block_mut(out.less.idx(jj, n))[0] = g.less.block(g.less.idx(jj, n))[0] * wc;
        }
        for m in 0..=(ntau as i64) {
            out.lmix.raw_block_at_mut(n, m)[0] = g.lmix.raw_block_at(n, m)[0] * wc;
        }
    }
    for m in 0..=(ntau as i64) {
        out.mat.block_mut(m as usize)[0] = g.mat.block(m as usize)[0] * wc;
    }
    out
}

/// The hybridization `w g` of a single-particle Green's function `g`
/// and its conjugate channel (the standard construction).
fn hybridization_pair(
    g: &ContourGreen,
    w: f64,
    grid: (usize, usize, usize, f64, f64),
) -> (ContourGreen, ContourGreen) {
    let (nt, ntau, _, beta, h) = grid;
    let fwd = scaled_level(g, w, grid);
    let contour = Contour::new(nt as i64, ntau as i64, 1, 1, nt as f64 * h, beta);
    let mut cc = ContourGreen::new(&contour, Sign::Fermi, Complex::ZERO);
    crate::dmft::set_bwd_from_fwd_mat(&mut cc, &fwd);
    for t in 0..=(nt as i64) {
        crate::dmft::set_bwd_from_fwd_tstp(t, &mut cc, &fwd);
    }
    (fwd, cc)
}

/// The solvers of [`with_stationary_state`] on the hybridizations
/// `pp_ints` (`make` builds one of a solver and an order): `Solver::Xca`
/// at the orders 1, 2 and 3 and the native OCA kernel of `Solver::Ppsc`
/// at the order 2 on the same state -- the control the two-time kernels
/// match --, each with its atomic propagators on the real-time rows,
/// propagated without a bath to the end of the grid; `f` gets them, the
/// hybridizations and the grid.
fn stationary_solvers<R>(
    make: impl Fn(crate::solver::Solver, usize) -> crate::solver::ImpuritySolver,
    pp_ints: &[Hybridization],
    grid: (usize, usize, usize, f64, f64),
    f: impl FnOnce(
        &mut [crate::solver::ImpuritySolver; 4],
        &[Hybridization],
        (usize, usize, usize, f64, f64),
    ) -> R,
) -> R {
    let (nt, _, kt, _, _) = grid;
    let xca = crate::solver::Solver::Xca;
    let (mut s1, mut s2, mut s3) = (make(xca, 1), make(xca, 2), make(xca, 3));
    // the native OCA kernel of `Solver::Ppsc` at the order 2 on the same
    // state: the control (the two-time kernels match it)
    let mut p2 = make(crate::solver::Solver::Ppsc, 2);
    for sol in [&mut s1, &mut s2, &mut s3, &mut p2] {
        sol.solve_atomic();
        // the real-time rows of the atomic propagators: the solver's own
        // propagation without a bath (as in the atomic leg of the bench)
        sol.set_t0();
        for tstp in 0..=nt as i64 {
            if tstp > kt as i64 {
                sol.extrapolate_timestep(tstp - 1);
            }
            sol.pp_step(tstp, &[]);
        }
    }
    f(&mut [s1, s2, s3, p2], pp_ints, grid)
}

/// A stationary state for the self-energy of the real-time route: the
/// atomic propagators (the solver's own propagation without a bath) and
/// the static single-level bath of the single-band dimer bench (a free
/// level solved on the contour by the KB Dyson equation, scaled by
/// `V^2`, its conjugate channel by the standard construction). A bath
/// filled in by hand does not do: it drifts itself. `f` gets the
/// solvers ([`stationary_solvers`]), their hybridizations and the grid
/// `grid`, `(nt, ntau, kt, beta, h)` (32 imaginary points are the least
/// that resolves the Matsubara components for the order 3).
fn with_stationary_state<R>(
    grid: (usize, usize, usize, f64, f64),
    f: impl FnOnce(
        &mut [crate::solver::ImpuritySolver; 4],
        &[Hybridization],
        (usize, usize, usize, f64, f64),
    ) -> R,
) -> R {
    use crate::hamilton::LocalHamiltonian::SingleBand;
    use crate::solver::ImpuritySolver;
    let (nt, ntau, kt, beta, h) = grid;
    fn ints_of<'a>(
        p: &'a [(ContourGreen, ContourGreen)],
        hs: &crate::hilbert::HilbertSpace,
    ) -> Vec<Hybridization<'a>> {
        let mut v = Vec::new();
        for spin in 0..2 {
            v.push(Hybridization {
                delta: &p[spin].0,
                op_cre_fl: hs.flavor(0, spin, true),
                op_ann_fl: hs.flavor(0, spin, false),
                fermion: true,
                backward: false,
            });
            v.push(Hybridization {
                delta: &p[spin].1,
                op_cre_fl: hs.flavor(0, spin, false),
                op_ann_fl: hs.flavor(0, spin, true),
                fermion: true,
                backward: true,
            });
        }
        v
    }

    let (eps_b, v_b) = ([0.5f64, -0.3], [0.40f64, 0.35]);
    let ham = SingleBand {
        mu: 0.0,
        u: vec![0.0; nt + 2],
        eps_up: vec![-1.0; nt + 2],
        eps_do: vec![0.0; nt + 2],
    };
    let make = |solver: crate::solver::Solver, order: usize| {
        ImpuritySolver::with_solver(
            nt,
            ntau,
            beta,
            h,
            kt,
            solver,
            order,
            build(1, SectorClass::SpinResolved),
            ham.clone(),
        )
    };
    let hs = build(1, SectorClass::SpinResolved);

    // the static analytic single-level bath on the full contour (the
    // construction of the single-band dimer bench)
    let pairs: Vec<(ContourGreen, ContourGreen)> = (0..2usize)
        .map(|spin| hybridization_pair(&free_level(eps_b[spin], grid), v_b[spin] * v_b[spin], grid))
        .collect();
    let pp_ints = ints_of(&pairs, &hs);
    stationary_solvers(make, &pp_ints, grid, f)
}

/// The two-band model of [`with_stationary_state_2b`]: the Kanamori
/// interaction `U = 2`, `J = 0.4` and the crystal field `delta = 0.8`
/// of the two-band fixture.
fn twoband_hamiltonian(nt: usize) -> crate::hamilton::LocalHamiltonian {
    use crate::hamilton::LocalHamiltonian::TwoBand;
    TwoBand {
        mu: 0.0,
        u: vec![2.0; nt + 2],
        j: vec![0.4; nt + 2],
        delta: vec![0.8; nt + 2],
        bz: vec![0.0; nt + 2],
    }
}

/// The bath of [`with_stationary_state_2b`]: the energy and the
/// coupling of the level of every flavour, in the layout
/// `2 * orb + spin`.
const TWOBAND_BATH: ([f64; 4], [f64; 4]) = ([0.5, -0.3, 0.9, -0.7], [0.40, 0.35, 0.25, 0.30]);

/// [`with_stationary_state`] for the two-band model
/// ([`twoband_hamiltonian`], the bath [`TWOBAND_BATH`]): one bath level
/// per flavour, the channels in the layout `2 * orb + spin` of the
/// two-band fixture.
fn with_stationary_state_2b<R>(
    grid: (usize, usize, usize, f64, f64),
    f: impl FnOnce(
        &mut [crate::solver::ImpuritySolver; 4],
        &[Hybridization],
        (usize, usize, usize, f64, f64),
    ) -> R,
) -> R {
    use crate::solver::ImpuritySolver;
    let (nt, ntau, kt, beta, h) = grid;
    let (eps_b, v_b) = TWOBAND_BATH;
    let make = |solver: crate::solver::Solver, order: usize| {
        ImpuritySolver::with_solver(
            nt,
            ntau,
            beta,
            h,
            kt,
            solver,
            order,
            build(2, SectorClass::SpinResolved),
            twoband_hamiltonian(nt),
        )
    };
    let hs = build(2, SectorClass::SpinResolved);
    let pairs: Vec<(ContourGreen, ContourGreen)> = (0..4usize)
        .map(|flavor| {
            hybridization_pair(
                &free_level(eps_b[flavor], grid),
                v_b[flavor] * v_b[flavor],
                grid,
            )
        })
        .collect();
    let mut pp_ints = Vec::new();
    for orb in 0..2usize {
        for spin in 0..2usize {
            let (c, a) = (hs.flavor(orb, spin, false), hs.flavor(orb, spin, true));
            let (fwd, cc) = &pairs[2 * orb + spin];
            pp_ints.push(Hybridization {
                delta: fwd,
                op_cre_fl: a,
                op_ann_fl: c,
                fermion: true,
                backward: false,
            });
            pp_ints.push(Hybridization {
                delta: cc,
                op_cre_fl: c,
                op_ann_fl: a,
                fermion: true,
                backward: true,
            });
        }
    }
    stationary_solvers(make, &pp_ints, grid, f)
}

/// [`with_stationary_state`] or [`with_stationary_state_2b`].
fn on_stationary_state<R>(
    twoband: bool,
    grid: (usize, usize, usize, f64, f64),
    f: impl FnOnce(
        &mut [crate::solver::ImpuritySolver; 4],
        &[Hybridization],
        (usize, usize, usize, f64, f64),
    ) -> R,
) -> R {
    if twoband {
        with_stationary_state_2b(grid, f)
    } else {
        with_stationary_state(grid, f)
    }
}

/// The largest change of the retarded and the lesser self-energy at
/// the fixed lags `0..=lags` since the step `first`, over the sectors.
fn moved_since_first(
    sol: &crate::solver::ImpuritySolver,
    first: i64,
    nt: usize,
    lags: i64,
) -> (Vec<f64>, Vec<f64>) {
    let mut ret = vec![0.0f64; lags as usize + 1];
    let mut les = vec![0.0f64; lags as usize + 1];
    for sig in &sol.pp_sigma {
        for d in 0..=lags {
            for n in first + 1..=nt as i64 {
                let (a, b) = (
                    sig.ret.raw_block_at(n, n - d)[0],
                    sig.ret.raw_block_at(first, first - d)[0],
                );
                ret[d as usize] = ret[d as usize].max((a - b).abs());
                let (a, b) = (
                    sig.less.raw_block_at(n - d, n)[0],
                    sig.less.raw_block_at(first - d, first)[0],
                );
                les[d as usize] = les[d as usize].max((a - b).abs());
            }
        }
    }
    (ret, les)
}

/// The largest entry of a vector.
fn worst(v: &[f64]) -> f64 {
    v.iter().copied().fold(0.0f64, f64::max)
}

/// The entries of a vector in exponent notation.
fn shown(v: &[f64]) -> Vec<String> {
    v.iter().map(|x| format!("{x:.2e}")).collect()
}

/// The self-energy of the order 2 through the chain evaluator against
/// the two-time kernels on every entry of the largest step: the
/// retarded and the lesser row by lag and the mixed row by Matsubara
/// index, the start-up rows and the short blocks the chain completes
/// included (the kernels match the native OCA kernel). Measured,
/// relative to the largest entry of the order-2 part: `5.3e-11` on the
/// retarded row (rounding), `1.1e-7` on the lesser row (the fit
/// tolerance of the kernels) and `1.5e-5` on the first Matsubara rows
/// (the fine sub-grid of the chain against the boundary convolution of
/// the kernels, `k = 3` here).
#[test]
fn chain_sigma_order2_matches_the_kernels_on_every_entry() {
    use kadanoffbaym::types::PseudoGreen;
    with_stationary_state(
        (16, 32, 3, 5.0, 0.05),
        |sols, ints, (nt, ntau, kt, beta, h)| {
            let [s1, s2, ..] = sols;
            let contour = kadanoffbaym::types::Contour::new(
                nt as i64,
                ntau as i64,
                1,
                1,
                nt as f64 * h,
                beta,
            );
            for sol in [&mut *s1, &mut *s2] {
                for tstp in 0..=nt as i64 {
                    sol.update_sigma(tstp, ints);
                }
            }
            let lines = crate::skeleton::lines(ints, None);
            let sks: Vec<super::chain::SigmaSkeleton<'_>> =
                crate::skeleton::sigma_m(&s2.hs, &lines, 2)
                    .iter()
                    .map(|d| super::chain::SigmaSkeleton::from_sigma_m(d, &s2.pp_g))
                    .collect();
            let integ = Integrator::new(kt as i64);
            let mut cache = super::arc::WeightCache::new(h, beta / ntau as f64);
            let ns = s2.hs.ns();
            let mut buf: Vec<PseudoGreen> = (0..ns)
                .map(|s| PseudoGreen::new(&contour, s2.hs.sectors[s].sig, Complex::ZERO))
                .collect();
            super::chain::add_sigma_tstp_chain(
                nt as i64,
                &sks,
                beta,
                kt as i64,
                &integ,
                &mut cache,
                s2.rt_twotime_tol,
                s2.rt_twotime_max_rank,
                &mut buf,
            );
            let n = nt as i64;
            let (mut dret, mut dles) = (vec![0.0f64; nt + 1], vec![0.0f64; nt + 1]);
            let mut dmix = vec![0.0f64; ntau + 1];
            let (mut sret, mut sles, mut smix) = (0.0f64, 0.0f64, 0.0f64);
            for s in 0..ns {
                let (c, k, o) = (&buf[s], &s2.pp_sigma[s], &s1.pp_sigma[s]);
                for j in 0..=n {
                    let lag = (n - j) as usize;
                    let (a, b) = (
                        c.ret.raw_block_at(n, j)[0],
                        k.ret.raw_block_at(n, j)[0] - o.ret.raw_block_at(n, j)[0],
                    );
                    dret[lag] = dret[lag].max((a - b).abs());
                    sret = sret.max(b.abs());
                    let (a, b) = (
                        c.less.raw_block_at(j, n)[0],
                        k.less.raw_block_at(j, n)[0] - o.less.raw_block_at(j, n)[0],
                    );
                    dles[lag] = dles[lag].max((a - b).abs());
                    sles = sles.max(b.abs());
                }
                for m in 0..=ntau as i64 {
                    let (a, b) = (
                        c.lmix.raw_block_at(n, m)[0],
                        k.lmix.raw_block_at(n, m)[0] - o.lmix.raw_block_at(n, m)[0],
                    );
                    dmix[m as usize] = dmix[m as usize].max((a - b).abs());
                    smix = smix.max(b.abs());
                }
            }
            eprintln!(
                "[order 2: the chain evaluator against the two-time kernels, every entry of step {n}; largest entries ret {sret:.3e}, less {sles:.3e}, lmix {smix:.3e}; worst deviations ret {:.3e}, less {:.3e}, lmix {:.3e}]",
                worst(&dret),
                worst(&dles),
                worst(&dmix)
            );
            assert!(worst(&dret) < 5.0e-10 * sret, "ret: {:.3e}", worst(&dret));
            assert!(worst(&dles) < 1.0e-6 * sles, "less: {:.3e}", worst(&dles));
            assert!(worst(&dmix) < 1.0e-4 * smix, "lmix: {:.3e}", worst(&dmix));
        },
    );
}

/// The self-energy the chain evaluator adds beyond the two-time
/// kernels at the order 3, `delta = Sigma(3) - Sigma(2)`, at the lags
/// `0..=lags` of the step `n`: the largest absolute value over the
/// sectors.
fn added_at(
    s3: &crate::solver::ImpuritySolver,
    s2: &crate::solver::ImpuritySolver,
    n: i64,
    lags: i64,
) -> (Vec<f64>, Vec<f64>) {
    let mut ret = vec![0.0f64; lags as usize + 1];
    let mut les = vec![0.0f64; lags as usize + 1];
    for (a, b) in s3.pp_sigma.iter().zip(&s2.pp_sigma) {
        for d in 0..=lags {
            ret[d as usize] = ret[d as usize]
                .max((a.ret.raw_block_at(n, n - d)[0] - b.ret.raw_block_at(n, n - d)[0]).abs());
            les[d as usize] = les[d as usize]
                .max((a.less.raw_block_at(n - d, n)[0] - b.less.raw_block_at(n - d, n)[0]).abs());
        }
    }
    (ret, les)
}

/// The largest change of that added part since the step `first`, at
/// the fixed lags `0..=lags`, over the sectors.
fn added_moved_since_first(
    s3: &crate::solver::ImpuritySolver,
    s2: &crate::solver::ImpuritySolver,
    first: i64,
    nt: usize,
    lags: i64,
) -> (Vec<f64>, Vec<f64>) {
    let mut ret = vec![0.0f64; lags as usize + 1];
    let mut les = vec![0.0f64; lags as usize + 1];
    for (a, b) in s3.pp_sigma.iter().zip(&s2.pp_sigma) {
        for d in 0..=lags {
            for n in first + 1..=nt as i64 {
                let (x, y) = (
                    a.ret.raw_block_at(n, n - d)[0] - b.ret.raw_block_at(n, n - d)[0],
                    a.ret.raw_block_at(first, first - d)[0]
                        - b.ret.raw_block_at(first, first - d)[0],
                );
                ret[d as usize] = ret[d as usize].max((x - y).abs());
                let (x, y) = (
                    a.less.raw_block_at(n - d, n)[0] - b.less.raw_block_at(n - d, n)[0],
                    a.less.raw_block_at(first - d, first)[0]
                        - b.less.raw_block_at(first - d, first)[0],
                );
                les[d as usize] = les[d as usize].max((x - y).abs());
            }
        }
    }
    (ret, les)
}

/// The self-energy of a stationary state does not depend on the step,
/// on a fine grid (`k = 5`) and at every step from the first one.
/// Through the chain evaluator at the order 3: (1) the self-energy it
/// adds beyond the two-time kernels at the order 2, at the equal-time
/// point from the first step and at the fixed lags `1..=6` from the
/// first step that has them, moves by at most `1e-6` of itself (the
/// steps `tstp < k` lie in the start window and take the window of the
/// kernels, [`chain::entry_cuts`]; before they did, the added part
/// jumped by up to `4e-4` of itself at the steps `1..=k - 1`); (2) since
/// the first step that has every lag, the entries at a fixed lag move
/// no more than twice the kernels at the order 2 do (the drift of the
/// real-time rows themselves: the kernels move as the native OCA kernel
/// does, the control). Measured (release): the added part moves `7e-8`
/// of itself, the order 3 moves `1.14` times the kernels on the lesser
/// row, the retarded row stays at rounding.
#[test]
#[ignore = "the chain evaluator of the order 3 over the fine grid: about twenty seconds in a release build, minutes in a debug build"]
fn chain_sigma_order3_keeps_a_stationary_state() {
    const LAGS: i64 = 6;
    with_stationary_state((24, 64, 5, 5.0, 0.025), |sols, ints, (nt, _, kt, _, _)| {
        let first = (kt as i64 + 1).max(LAGS);
        let start = std::time::Instant::now();
        let mut drifts = Vec::new();
        let [s1, s2, s3, p2] = sols;
        for (name, sol) in [
            ("order 1", &mut *s1),
            ("order 2, the kernels", &mut *s2),
            ("order 3, the chain", &mut *s3),
            ("native OCA, order 2", &mut *p2),
        ] {
            for tstp in 0..=nt as i64 {
                sol.update_sigma(tstp, ints);
                if tstp % 4 == 0 || tstp == nt as i64 {
                    eprintln!(
                        "[stationary state, {name}] step {tstp} of {nt}, elapsed {:.1?}",
                        start.elapsed()
                    );
                }
            }
            let (ret, les) = moved_since_first(sol, first, nt, LAGS);
            eprintln!(
                "[stationary state, {name}] self-energy at a fixed lag: moved since step {first}, elapsed {:.1?}\n    ret lags 0..={LAGS}: {:?}\n    less lags 0..={LAGS}: {:?}",
                start.elapsed(),
                shown(&ret),
                shown(&les)
            );
            drifts.push((ret, les));
        }
        let [(r1, l1), (r2, l2), (r3, l3), (rn, ln)] = &drifts[..] else {
            unreachable!("four routes")
        };
        for d in 0..=LAGS as usize {
            // the state is stationary and the kernels are the native ones
            assert!(
                r1[d] < 1.0e-8 && l1[d] < 1.0e-8,
                "order 1, lag {d}: {} {}",
                r1[d],
                l1[d]
            );
            assert!(
                (r2[d] - rn[d]).abs() <= 1.0e-6 * r2[d] + 1.0e-12
                    && (l2[d] - ln[d]).abs() <= 1.0e-6 * l2[d] + 1.0e-12,
                "the kernels against the native OCA kernel, lag {d}: {} against {}, {} against {}",
                r2[d],
                rn[d],
                l2[d],
                ln[d]
            );
            // the chain of the order 3 is as stationary as the kernels
            assert!(r3[d] < 1.0e-8, "order 3, ret, lag {d}: {}", r3[d]);
            assert!(
                l3[d] <= 2.0 * l2[d].max(1.0e-12),
                "order 3, less, lag {d}: {} against {}",
                l3[d],
                l2[d]
            );
        }
        // the part the chain adds beyond the kernels stays put from
        // the first step on
        let (a0r, a0l) = added_at(&*s3, &*s2, 0, 0);
        let (m0r, m0l) = added_moved_since_first(&*s3, &*s2, 0, nt, 0);
        let (ar, al) = added_at(&*s3, &*s2, first, LAGS);
        let (mr, ml) = added_moved_since_first(&*s3, &*s2, first, nt, LAGS);
        eprintln!(
            "[stationary state] the order 3 beyond the kernels: the equal-time entries ret {:.3e}, less {:.3e} move since step 0 by {:.3e}, {:.3e}; at the lags 0..={LAGS} (since step {first}) ret {:?} less {:?} move by ret {:?} less {:?}",
            a0r[0],
            a0l[0],
            m0r[0],
            m0l[0],
            shown(&ar),
            shown(&al),
            shown(&mr),
            shown(&ml)
        );
        assert!(
            m0r[0] <= 1.0e-6 * a0r[0] && m0l[0] <= 1.0e-6 * a0l[0],
            "the added part at the equal-time point moves: ret {:.3e} of {:.3e}, less {:.3e} of {:.3e}",
            m0r[0],
            a0r[0],
            m0l[0],
            a0l[0]
        );
        for d in 1..=LAGS as usize {
            assert!(
                mr[d] <= 1.0e-6 * ar[d] && ml[d] <= 1.0e-6 * al[d],
                "the added part, lag {d}: ret {:.3e} of {:.3e}, less {:.3e} of {:.3e}",
                mr[d],
                ar[d],
                ml[d],
                al[d]
            );
        }
    });
}

/// The Green's function loops of the orders 1 and 2 through the chain
/// evaluator (the production entry) against the kernels of `green.rs`
/// on every entry of the step: the retarded and the lesser row by lag
/// and the mixed row by Matsubara index, the start-up rows and the
/// short blocks the chain completes included (the kernels match the
/// native OCA kernel). Measured, relative to the largest entry:
/// rounding on the real axis and `3.9e-10` on the first Matsubara
/// rows, where the fine sub-grid of the chain stands against the
/// boundary convolution of the kernels.
#[test]
fn chain_green_order2_matches_the_kernels_on_every_entry() {
    let (nt, ntau) = (16usize, 32usize);
    let fx = setup_at_tau(0.1, nt, ntau);
    let (h, dtau) = (fx.h, BETA / ntau as f64);
    let integ = Integrator::new(KT);
    let n = nt as i64;
    let verts = verts_up(&fx.hs, 1);
    let lines = crate::skeleton::lines(&fx.pp_ints(), None);
    let want = kernel_green_step(&fx, 2, n);
    let skeletons: Vec<_> = (1..=2)
        .flat_map(|order| crate::skeleton::green_k(&fx.hs, &verts, &lines, order).unwrap())
        .collect();
    let loops: Vec<super::chain::GreenLoop> = skeletons
        .iter()
        .map(|g| super::chain::GreenLoop::from_green_k(g, &fx.pp_g))
        .collect();
    let mut got: Vec<kadanoffbaym::types::GreenTimeStep> = (0..verts.len())
        .map(|_| empty_green_step(&fx.contour, n))
        .collect();
    let mut cache = super::arc::WeightCache::new(h, dtau);
    super::chain::add_green_tstp_chain(
        n, &loops, BETA, KT, &integ, &mut cache, 1.0e-12, 64, &mut got,
    );
    let mut dret = vec![0.0f64; nt + 1];
    let mut dles = vec![0.0f64; nt + 1];
    let mut dmix = vec![0.0f64; ntau + 1];
    let (mut sret, mut sles, mut smix) = (0.0f64, 0.0f64, 0.0f64);
    for (g, w) in got.iter().zip(&want) {
        for j in 0..=n {
            let lag = (n - j) as usize;
            let (a, b) = (g.ret.raw_block_at(n, j)[0], w.ret.raw_block_at(n, j)[0]);
            dret[lag] = dret[lag].max((a - b).abs());
            sret = sret.max(b.abs());
            let (a, b) = (g.less.raw_block_at(j, n)[0], w.less.raw_block_at(j, n)[0]);
            dles[lag] = dles[lag].max((a - b).abs());
            sles = sles.max(b.abs());
        }
        for m in 0..=ntau as i64 {
            let (a, b) = (
                g.lmix.raw_block_at(0, ntau as i64 - m)[0],
                w.lmix.raw_block_at(0, ntau as i64 - m)[0],
            );
            dmix[m as usize] = dmix[m as usize].max((a - b).abs());
            smix = smix.max(b.abs());
        }
    }
    eprintln!(
        "[order 2: the chain loops against the green kernels, every entry; largest entries ret {sret:.3e}, less {sles:.3e}, lmix {smix:.3e}; worst deviations ret {:.2e}, less {:.2e}, lmix {:.2e}]",
        worst(&dret),
        worst(&dles),
        worst(&dmix)
    );
    assert!(worst(&dret) < 1.0e-11 * sret, "ret: {:.3e}", worst(&dret));
    assert!(worst(&dles) < 1.0e-11 * sles, "less: {:.3e}", worst(&dles));
    assert!(worst(&dmix) < 1.0e-8 * smix, "lmix: {:.3e}", worst(&dmix));
}

/// The self-energy of the order 2 through the chain evaluator against
/// the two-time kernels on every entry of every step of a stationary
/// state of the single-band or the two-band model (`twoband`) on the grid
/// `(nt, ntau, kt, beta, h)`, the steps `tstp < k`
/// included: they lie in the start window, where the real-axis blocks
/// have fewer points than the start-up stencils need, and the chain
/// takes the window of the kernels ([`chain::entry_cuts`]). The
/// deviations are relative to the largest entry of the order-2 part
/// over all the steps and must stay below `tol` (retarded, lesser,
/// mixed).
fn check_sigma_order2_at_every_step(
    twoband: bool,
    grid: (usize, usize, usize, f64, f64),
    tol: [f64; 3],
) {
    use kadanoffbaym::types::PseudoGreen;
    on_stationary_state(twoband, grid, |sols, ints, (nt, ntau, kt, beta, h)| {
        let [s1, s2, ..] = sols;
        let integ = Integrator::new(kt as i64);
        let mut cache = super::arc::WeightCache::new(h, beta / ntau as f64);
        let ns = s2.hs.ns();
        let start = std::time::Instant::now();
        // the worst deviation and the largest entry of the order-2
        // part of every row, over the steps
        let (mut worst, mut large) = ([0.0f64; 3], [0.0f64; 3]);
        for tstp in 0..=nt as i64 {
            for sol in [&mut *s1, &mut *s2] {
                sol.update_sigma(tstp, ints);
            }
            let lines = crate::skeleton::lines(ints, None);
            let sks: Vec<super::chain::SigmaSkeleton<'_>> =
                crate::skeleton::sigma_m(&s2.hs, &lines, 2)
                    .iter()
                    .map(|d| super::chain::SigmaSkeleton::from_sigma_m(d, &s2.pp_g))
                    .collect();
            // a block on the states of the sector of every skeleton
            let mut buf: Vec<PseudoGreen> = (0..ns)
                .map(|s| {
                    let dim = s2.hs.sectors[s].dim as i64;
                    let contour =
                        Contour::new(nt as i64, ntau as i64, dim, dim, nt as f64 * h, beta);
                    PseudoGreen::new(&contour, s2.hs.sectors[s].sig, Complex::ZERO)
                })
                .collect();
            if twoband {
                // skeleton by skeleton in batches (the progress) through
                // the tables of the two-point functions
                let mut tables = super::chain::Tables::new(
                    tstp.max(kt as i64),
                    ntau as i64,
                    beta,
                    s2.rt_twotime_tol,
                    s2.rt_twotime_max_rank,
                );
                let mut done = 0usize;
                for batch in sks.chunks(64) {
                    super::chain::add_skeletons(
                        tstp,
                        batch,
                        &mut tables,
                        &integ,
                        &mut cache,
                        &mut buf,
                    );
                    done += batch.len();
                    eprintln!(
                        "[progress] two-band order 2, step {tstp}: {done}/{} skeletons, {:.1} s",
                        sks.len(),
                        start.elapsed().as_secs_f32()
                    );
                }
                assert_eq!(
                    tables.coarse, 0,
                    "the grid resolves the Matsubara components"
                );
            } else {
                super::chain::add_sigma_tstp_chain(
                    tstp,
                    &sks,
                    beta,
                    kt as i64,
                    &integ,
                    &mut cache,
                    s2.rt_twotime_tol,
                    s2.rt_twotime_max_rank,
                    &mut buf,
                );
            }
            let (mut dev, mut scale) = ([0.0f64; 3], [0.0f64; 3]);
            for s in 0..ns {
                let (c, k, o) = (&buf[s], &s2.pp_sigma[s], &s1.pp_sigma[s]);
                // entry by entry of the blocks on the states of the sector
                for j in 0..=tstp {
                    for ((x, y), z) in c
                        .ret
                        .raw_block_at(tstp, j)
                        .iter()
                        .zip(k.ret.raw_block_at(tstp, j))
                        .zip(o.ret.raw_block_at(tstp, j))
                    {
                        let b = *y - *z;
                        dev[0] = dev[0].max((*x - b).abs());
                        scale[0] = scale[0].max(b.abs());
                    }
                    for ((x, y), z) in c
                        .less
                        .raw_block_at(j, tstp)
                        .iter()
                        .zip(k.less.raw_block_at(j, tstp))
                        .zip(o.less.raw_block_at(j, tstp))
                    {
                        let b = *y - *z;
                        dev[1] = dev[1].max((*x - b).abs());
                        scale[1] = scale[1].max(b.abs());
                    }
                }
                for m in 0..=ntau as i64 {
                    for ((x, y), z) in c
                        .lmix
                        .raw_block_at(tstp, m)
                        .iter()
                        .zip(k.lmix.raw_block_at(tstp, m))
                        .zip(o.lmix.raw_block_at(tstp, m))
                    {
                        let b = *y - *z;
                        dev[2] = dev[2].max((*x - b).abs());
                        scale[2] = scale[2].max(b.abs());
                    }
                }
            }
            for i in 0..3 {
                worst[i] = worst[i].max(dev[i]);
                large[i] = large[i].max(scale[i]);
            }
            eprintln!(
                "[order 2, step {tstp} of {nt}] the chain against the kernels: ret {:.3e} of {:.3e}, less {:.3e} of {:.3e}, lmix {:.3e} of {:.3e}, elapsed {:.1?}",
                dev[0],
                scale[0],
                dev[1],
                scale[1],
                dev[2],
                scale[2],
                start.elapsed()
            );
        }
        eprintln!(
            "[order 2, every step, grid {grid:?}] worst deviations ret {:.3e} of {:.3e}, less {:.3e} of {:.3e}, lmix {:.3e} of {:.3e}",
            worst[0], large[0], worst[1], large[1], worst[2], large[2]
        );
        assert!(
            worst[0] < tol[0] * large[0],
            "ret: {:.3e} of {:.3e}",
            worst[0],
            large[0]
        );
        assert!(
            worst[1] < tol[1] * large[1],
            "less: {:.3e} of {:.3e}",
            worst[1],
            large[1]
        );
        assert!(
            worst[2] < tol[2] * large[2],
            "lmix: {:.3e} of {:.3e}",
            worst[2],
            large[2]
        );
    });
}

/// [`check_sigma_order2_at_every_step`] on a compact grid (`k = 3`: the
/// steps 1 and 2 lie in the start window). Measured (release): `1.6e-10`
/// on the retarded row (rounding), `9.1e-8` on the lesser row and
/// `6.2e-7` on the mixed row (the coarse `k = 3` sub-grid of the chain
/// against the boundary convolution of the kernels).
#[test]
fn chain_sigma_order2_matches_the_kernels_at_every_step() {
    check_sigma_order2_at_every_step(false, (8, 64, 3, 5.0, 0.05), [1.0e-8, 1.0e-6, 1.0e-5]);
}

/// [`check_sigma_order2_at_every_step`] on a fine grid (`k = 5`: the
/// steps 1..=4 lie in the start window), the resolution of the gates of
/// the stationary state. Measured (release): `2.6e-11` on the retarded
/// row (rounding), `3.0e-11` on the lesser row (the fit tolerance of
/// the kernels) and `5.9e-9` on the first Matsubara rows (the fine
/// sub-grid of the chain against the boundary convolution of the
/// kernels).
#[test]
#[ignore = "the chain evaluator over the fine grid: about a minute in a debug build, seconds in a release build"]
fn chain_sigma_order2_matches_the_kernels_at_every_step_fine_grid() {
    check_sigma_order2_at_every_step(false, (24, 64, 5, 5.0, 0.025), [3.0e-10, 3.0e-10, 1.0e-7]);
}

/// The Green's function loops of the orders 1 and 2 through the chain
/// evaluator against the kernels of `green.rs` on every entry of every
/// step of a stationary state of the single-band or the two-band model
/// (`twoband`) on the grid `(nt, ntau, kt, beta, h)`, the steps `tstp < k`
/// included: they lie in the start window, where the loops take the
/// windows of the kernels ([`chain::green_entry_cuts`]).
/// The deviations are relative to the largest entry of the order-2 part
/// over all the steps and must stay below `tol` (retarded, lesser,
/// mixed).
fn check_green_order2_at_every_step(
    twoband: bool,
    grid: (usize, usize, usize, f64, f64),
    tol: [f64; 3],
) {
    use kadanoffbaym::types::{Contour, GreenTimeStep};
    on_stationary_state(twoband, grid, |sols, ints, (nt, ntau, kt, beta, h)| {
        let [s1, s2, ..] = sols;
        let verts = verts_up(&s2.hs, if twoband { 2 } else { 1 });
        let lines = crate::skeleton::lines(ints, None);
        let skeletons: Vec<_> = (1..=2)
            .flat_map(|order| crate::skeleton::green_k(&s2.hs, &verts, &lines, order).unwrap())
            .collect();
        let loops: Vec<super::chain::GreenLoop> = skeletons
            .iter()
            .map(|g| super::chain::GreenLoop::from_green_k(g, &s2.pp_g))
            .collect();
        let contour = Contour::new(nt as i64, ntau as i64, 1, 1, nt as f64 * h, beta);
        let integ = Integrator::new(kt as i64);
        let mut cache = super::arc::WeightCache::new(h, beta / ntau as f64);
        let start = std::time::Instant::now();
        let (mut worst, mut large) = ([0.0f64; 3], [0.0f64; 3]);
        for tstp in 0..=nt as i64 {
            let bare = s1.get_spgf(&verts, tstp, ints);
            let want = s2.get_spgf(&verts, tstp, ints);
            let mut got: Vec<GreenTimeStep> = (0..verts.len())
                .map(|_| empty_green_step(&contour, tstp))
                .collect();
            super::chain::add_green_tstp_chain(
                tstp,
                &loops,
                beta,
                kt as i64,
                &integ,
                &mut cache,
                s2.rt_twotime_tol,
                s2.rt_twotime_max_rank,
                &mut got,
            );
            let (mut dev, mut scale) = ([0.0f64; 3], [0.0f64; 3]);
            for (g, (w, b)) in got.iter().zip(want.iter().zip(&bare)) {
                // entry by entry of the blocks (one per Green's function
                // vertex)
                for j in 0..=tstp {
                    for ((x, y), z) in g
                        .ret
                        .raw_block_at(tstp, j)
                        .iter()
                        .zip(w.ret.raw_block_at(tstp, j))
                        .zip(b.ret.raw_block_at(tstp, j))
                    {
                        dev[0] = dev[0].max((*x - *y).abs());
                        scale[0] = scale[0].max((*y - *z).abs());
                    }
                    for ((x, y), z) in g
                        .less
                        .raw_block_at(j, tstp)
                        .iter()
                        .zip(w.less.raw_block_at(j, tstp))
                        .zip(b.less.raw_block_at(j, tstp))
                    {
                        dev[1] = dev[1].max((*x - *y).abs());
                        scale[1] = scale[1].max((*y - *z).abs());
                    }
                }
                for m in 0..=ntau as i64 {
                    for ((x, y), z) in g
                        .lmix
                        .raw_block_at(0, ntau as i64 - m)
                        .iter()
                        .zip(w.lmix.raw_block_at(0, ntau as i64 - m))
                        .zip(b.lmix.raw_block_at(0, ntau as i64 - m))
                    {
                        dev[2] = dev[2].max((*x - *y).abs());
                        scale[2] = scale[2].max((*y - *z).abs());
                    }
                }
            }
            for i in 0..3 {
                worst[i] = worst[i].max(dev[i]);
                large[i] = large[i].max(scale[i]);
            }
            eprintln!(
                "[order 2 loops, step {tstp} of {nt}] the chain against the green kernels: ret {:.3e} of {:.3e}, less {:.3e} of {:.3e}, lmix {:.3e} of {:.3e}, elapsed {:.1?}",
                dev[0],
                scale[0],
                dev[1],
                scale[1],
                dev[2],
                scale[2],
                start.elapsed()
            );
        }
        eprintln!(
            "[order 2 loops, every step, grid {grid:?}] worst deviations ret {:.3e} of {:.3e}, less {:.3e} of {:.3e}, lmix {:.3e} of {:.3e}",
            worst[0], large[0], worst[1], large[1], worst[2], large[2]
        );
        for (name, d, s) in [("ret", 0, 0), ("less", 1, 1), ("lmix", 2, 2)] {
            assert!(
                worst[d] < tol[d] * large[s],
                "{name}: {:.3e} of {:.3e}",
                worst[d],
                large[s]
            );
        }
    });
}

/// [`check_green_order2_at_every_step`] on a compact grid (`k = 3`: the
/// steps 1 and 2 lie in the start window). Measured (release): `6.3e-11`
/// on the retarded row, `1.6e-11` on the lesser row and `1.9e-7` on the
/// mixed row (the coarse `k = 3` sub-grid of the chain against the
/// boundary convolution of the kernels).
#[test]
fn chain_green_order2_matches_the_kernels_at_every_step() {
    check_green_order2_at_every_step(false, (8, 64, 3, 5.0, 0.05), [1.0e-9, 1.0e-9, 2.0e-6]);
}

/// [`check_green_order2_at_every_step`] on a fine grid (`k = 5`: the
/// steps 1..=4 lie in the start window). Measured (release): `1.5e-9`
/// on every row (the fine sub-grid of the chain against the boundary
/// convolution of the kernels).
#[test]
#[ignore = "the chain evaluator over the fine grid: minutes in a debug build, seconds in a release build"]
fn chain_green_order2_matches_the_kernels_at_every_step_fine_grid() {
    check_green_order2_at_every_step(false, (24, 64, 5, 5.0, 0.025), [1.0e-8; 3]);
}

/// [`check_sigma_order2_at_every_step`] on the two-band model (nine
/// matrix sectors, `224` skeletons at the order 2) on a fine grid
/// (`k = 5`, the time step `0.025`). The deviations of the chain
/// against the kernels are the start-up rows (of the imaginary axis in
/// `dtau E`, of the lesser rows of the first steps in `h E`), larger
/// than on one state by the spread of the sector energies: they fall
/// with both steps (the lesser and mixed rows `2.0e-6` and `7.2e-5` on
/// the grid `8 x 48` of the time step `0.05`). A heavy gate (the
/// matrix chain evaluator on every entry of every step). Measured
/// (release): `1.0e-10`, `5.0e-10`, `5.6e-8`; eight minutes.
#[test]
#[ignore = "heavy gate (release): the matrix chain evaluator of the 224 skeletons of the order 2 on every entry of every step"]
fn chain_twoband_sigma_order2_matches_the_kernels_at_every_step() {
    check_sigma_order2_at_every_step(true, (16, 96, 5, 5.0, 0.025), [1.0e-8, 1.0e-7, 1.0e-5]);
}

/// [`check_green_order2_at_every_step`] on the two-band model (nine
/// matrix sectors, both Green's function vertices of the up spin) on a
/// fine grid (`k = 5`, the time step `0.025`; the mixed rows are
/// `3.2e-5` on the grid `8 x 48` of the time step `0.05`): a heavy
/// gate (the matrix chain evaluator on every entry of every step).
/// Measured (release): `5.5e-9`, `4.8e-9`, `2.9e-8`; three minutes.
#[test]
#[ignore = "heavy gate (release): the matrix chain evaluator of the Green's function loops on every entry of every step"]
fn chain_twoband_green_order2_matches_the_kernels_at_every_step() {
    check_green_order2_at_every_step(true, (16, 96, 5, 5.0, 0.025), [5.0e-7, 5.0e-7, 3.0e-6]);
}

// ------------------------------------------------------------------
// The chain evaluator on sectors of several states: the element reads
// against the block reads of the native kernels and against the scalar
// reads on one state (the gates of the evaluator itself on the
// two-band model are the "every step" gates above).
// ------------------------------------------------------------------

/// The element reads of the propagators of the two-band fixture
/// against the block reads the native kernels share (`crate::quad`): every
/// pair of points
/// (inside and outside the triangle), every element.
#[test]
fn element_reads_match_the_native_block_reads() {
    let fx = setup_2b();
    let (nt, ntau) = (fx.nt as i64, fx.ntau as i64);
    let mut worst = 0.0f64;
    let mut see = |x: Complex, y: Complex| worst = worst.max((x - y).abs());
    for g in &fx.pp_g {
        let d = g.size1;
        let mut blk = vec![Complex::ZERO; d * d];
        for n in 0..=nt {
            for j in 0..=nt {
                crate::quad::psc_blk_into(g, n, j, d, &mut blk);
                for mu in 0..d {
                    for nu in 0..d {
                        see(super::gtr_el(g, n, j, mu, nu), blk[mu * d + nu]);
                    }
                }
                crate::quad::pls_blk_into(g, j, n, d, &mut blk);
                for mu in 0..d {
                    for nu in 0..d {
                        see(super::les_el(g, j, n, mu, nu), blk[mu * d + nu]);
                    }
                }
            }
            for m in 0..=ntau {
                crate::quad::ptv_dir_blk(g, n, m, d, &mut blk);
                for mu in 0..d {
                    for nu in 0..d {
                        see(super::tv_el(g, n, m, mu, nu), blk[mu * d + nu]);
                    }
                }
                crate::quad::ptv_blk_into(g, m, n, d, &mut blk);
                for mu in 0..d {
                    for nu in 0..d {
                        see(super::vt_el(g, m, n, mu, nu), blk[mu * d + nu]);
                    }
                }
            }
        }
    }
    eprintln!("element reads vs the native block reads (two-band): worst {worst:.3e}");
    assert!(
        worst == 0.0,
        "the element reads deviate from the native block reads by {worst:.3e}"
    );
}

/// The element reads on sectors of one state against the scalar reads
/// (the single-band fixture): the propagators and the bath line, every
/// pair of points.
#[test]
fn element_reads_match_the_scalar_reads_on_one_state() {
    let fx = setup_at_tau(0.1, 16, 32);
    let (nt, ntau) = (fx.nt as i64, fx.d1.ntau as i64);
    for g in &fx.pp_g {
        for n in 0..=nt {
            for j in 0..=nt {
                assert_eq!(
                    super::gtr_el(g, n, j, 0, 0),
                    super::gtr(g, n, j),
                    "gtr ({n}, {j})"
                );
                assert_eq!(
                    super::les_el(g, j, n, 0, 0),
                    super::les_pp(g, j, n),
                    "les ({j}, {n})"
                );
            }
            for m in 0..=ntau {
                assert_eq!(
                    super::tv_el(g, n, m, 0, 0),
                    super::tv_pp(g, n, m),
                    "tv ({n}, {m})"
                );
                assert_eq!(
                    super::vt_el(g, m, n, 0, 0),
                    super::vt_pp(g, m, n),
                    "vt ({m}, {n})"
                );
            }
        }
    }
    for n in 0..=nt {
        for j in 0..=nt {
            assert_eq!(
                super::gtr_c_el(&fx.d1, n, j, 0, 0),
                super::gtr_c(&fx.d1, n, j),
                "bath gtr ({n}, {j})"
            );
            assert_eq!(
                super::les_c_el(&fx.d1, j, n, 0, 0),
                super::les_c(&fx.d1, j, n),
                "bath les ({j}, {n})"
            );
        }
        for m in 0..=ntau {
            assert_eq!(
                super::tv_c_el(&fx.d1, n, m, 0, 0),
                super::tv_c(&fx.d1, n, m),
                "bath tv ({n}, {m})"
            );
            assert_eq!(
                super::vt_c_el(&fx.d1, m, n, 0, 0),
                super::vt_c(&fx.d1, m, n),
                "bath vt ({m}, {n})"
            );
        }
    }
}

/// [`crate::xca::bridge::evaluate`] of a Matsubara function at the
/// complex arguments `tau + i t`: every DLR pole `exp(-w tau)` of the
/// function on the Matsubara axis (the basis function
/// `-exp(-w tau) / (1 + exp(-beta w))`) is `exp(-w (tau + i t))`. A
/// stationary state depends on the contour difference only, and its
/// left-mixing component at the real time `t` is `i xi` times its
/// Matsubara component continued that way. `t = 0` is
/// [`crate::xca::bridge::evaluate`] itself.
fn evaluate_in_time(
    itops: &crate::xca::imtime::ImTimeOps,
    fock: &crate::xca::sectors::FockSpace,
    g: &crate::xca::sectors::Ppgf,
    taus: &[f64],
    t: f64,
) -> Vec<Vec<Complex>> {
    let mut out = crate::xca::bridge::evaluate(itops, fock, g, taus);
    if t == 0.0 {
        return out;
    }
    for (b, states) in fock.blocks.iter().enumerate() {
        let k = states.len() * states.len();
        let mut coefs = vec![Complex::ZERO; g.r * k];
        itops.vals2coefs_columns_into(&g.blocks[b], k, &mut coefs);
        for (l, &w) in itops.rf.iter().enumerate() {
            let a = w / itops.beta * t;
            let phase = Complex::new(a.cos(), -a.sin());
            for c in &mut coefs[l * k..(l + 1) * k] {
                *c *= phase;
            }
        }
        for (m, &tau) in taus.iter().enumerate() {
            itops.coefs2eval_columns_into(&coefs, k, tau, &mut out[b][m * k..(m + 1) * k]);
        }
    }
    out
}

/// The chain evaluator of the order `order` of the self-energy on the
/// Matsubara axis of the two-band model against the equilibrium
/// evaluator `xca::evaluator` (validated against TRIQS/xca), the analogue of
/// [`atom_deviation`] for sectors of several states: with every
/// internal vertex on the Matsubara axis the left-mixing component of
/// the step 0 is `Sigma^lceil(0, tau) = i xi Sigma^M(tau)` per sector,
/// a block on the states of the sector. The chain evaluator runs on
/// the propagators of the stationary two-band state
/// ([`with_stationary_state_2b`]), their row 0 set from the Matsubara
/// components again: the entries of the step 0 read the row 0 and the
/// Matsubara components only, and the start routine of the Dyson
/// equation computes the rows `0..=k` by its quadrature along the
/// Matsubara axis (the deviation of the row 0 from `i xi` times the
/// Matsubara components is printed). `xca::evaluator` runs on the atomic
/// propagators of the model (the Matsubara components of the state) and
/// the bath of the state as a pole form. Returns the worst deviation
/// per time, relative to the largest entry of `xca::evaluator` at that time
/// over the sectors; the times are `tau = beta / 4, beta / 2,
/// 3 beta / 4`.
fn twoband_matsubara_deviation(order: usize, ntau: usize) -> Vec<f64> {
    let mut per_step = twoband_matsubara_deviation_on(order, ntau, 3, 0.05, &[0], false);
    per_step.remove(0)
}

/// [`twoband_matsubara_deviation`] on the time steps `steps` of a grid
/// of `nt` real-time points and the step `h`, the step 0 alone on the
/// grid of `k` points: per step, the worst deviation per time. The
/// state is stationary (the atomic propagators), so the entries of the
/// step `n` are `i xi` times the self-energy of `xca::evaluator` at the
/// complex arguments `tau + i t`, `t = n h` the real time of the base
/// point ([`evaluate_in_time`]). With `set_rows` the left-mixing rows
/// `1..=nt` of the state are set to `i xi` times its Matsubara
/// components at `beta - tau + i t` first, as
/// [`crate::solver::ImpuritySolver::set_t0`] sets the row 0: the rows
/// of the Dyson equations carry the error of the start routine (their
/// worst deviation is printed per step), and the comparison measures
/// the chain evaluator alone. The real-time rows of the state and the
/// bath lines stay those of the Dyson equations.
fn twoband_matsubara_deviation_on(
    order: usize,
    ntau: usize,
    nt: usize,
    h: f64,
    steps: &[i64],
    set_rows: bool,
) -> Vec<Vec<f64>> {
    use super::chain::{SigmaSkeleton, Tables, entry_blocks};
    use crate::xca::bridge::{Model, evaluate};
    use crate::xca::evaluator::Evaluator;
    use crate::xca::imtime::ImTimeOps;
    use crate::xca::sectors::atomic_ppgf;
    // the cutoff covers the poles of the order 3
    const W_MAX: f64 = 24.0;
    const EPS: f64 = 1.0e-12;
    let kt = 3;
    with_stationary_state_2b(
        (nt, ntau, kt, 5.0, h),
        |sols, ints, (nt, ntau, kt, beta, h)| {
            let [_, _, s3, ..] = sols;
            let ns = s3.hs.ns();
            // the left-mixing row 0 of the propagators of the state against
            // `i xi` times their Matsubara components (the relation of a
            // stationary state): the start routine of the Dyson equation
            // computes the rows 0..=k again, by its quadrature along the
            // Matsubara axis
            let mut gap = 0.0f64;
            for s in 0..ns {
                let d = s3.hs.sectors[s].dim;
                let xi = Complex::new(0.0, s3.hs.sectors[s].sig.as_i64() as f64);
                for m in 0..=ntau {
                    let mat = s3.pp_g[s].mat.block(ntau - m);
                    for mu in 0..d {
                        for nu in 0..d {
                            let v = super::tv_el(&s3.pp_g[s], 0, m as i64, mu, nu);
                            gap = gap.max((v - xi * mat[mu * d + nu]).abs());
                        }
                    }
                }
            }
            eprintln!(
                "two-band Matsubara axis, order {order}, ntau {ntau}: the left-mixing row 0 of the state against i xi times the Matsubara component: worst {gap:.3e}"
            );
            // the entries of the step 0 read the row 0 and the Matsubara
            // components only: the row 0 from the Matsubara component (as
            // `set_t0` sets it) lets the comparison measure the chain
            // evaluator alone
            s3.set_t0();
            let hs = &s3.hs;
            let kt = kt as i64;
            let model = Model::new(hs, &twoband_hamiltonian(nt), -1).unwrap();
            let itops = ImTimeOps::new(beta, beta * W_MAX, EPS);
            let (g0, _) = atomic_ppgf(&model.fock, &model.h_loc, &itops);
            // the atomic propagators of `xca::evaluator` on the grid points against
            // the Matsubara components of the state (the same functions when
            // the blocks are on the same states in the same order)
            let taus: Vec<f64> = (0..=ntau).map(|m| beta * m as f64 / ntau as f64).collect();
            let grid_on = evaluate(&itops, &model.fock, &g0, &taus);
            let mut gap = 0.0f64;
            let mut scale = 0.0f64;
            for s in 0..ns {
                let d = hs.sectors[s].dim;
                let on = &grid_on[model.block_of_sector[s]];
                for m in 0..=ntau {
                    for e in 0..d * d {
                        let v = s3.pp_g[s].mat.block(m)[e];
                        gap = gap.max((v - on[m * d * d + e]).abs());
                        scale = scale.max(v.abs());
                    }
                }
            }
            eprintln!(
                "two-band Matsubara axis, order {order}, ntau {ntau}: the Matsubara components of the state against the atomic propagators of xca::evaluator: worst {gap:.3e} of {scale:.3e}"
            );
            assert!(
                gap < 1.0e-10,
                "the Matsubara components of the state are not the atomic propagators of xca::evaluator on the same states in the same order: {gap:.3e}"
            );
            // the bath of the state as a pole form, one pole per flavour
            let n = model.fock.n;
            let (eps_b, v_b) = TWOBAND_BATH;
            let (mut poles, mut coeffs) = (Vec::new(), Vec::new());
            for orb in 0..2usize {
                for spin in 0..2usize {
                    // the flavour of the Fock space of `xca::evaluator` is the
                    // operator of the Hilbert space
                    let a = hs.flavor(orb, spin, false);
                    poles.push(eps_b[2 * orb + spin]);
                    let mut c = vec![Complex::ZERO; n * n];
                    let v = v_b[2 * orb + spin];
                    c[a * n + a] = Complex::new(v * v, 0.0);
                    coeffs.push(c);
                }
            }
            let mut ev = Evaluator::new(&itops, &model.fock, &poles, &coeffs).unwrap();
            let sigma = ev.self_energy_order(&g0, order).unwrap();
            let taus_idx: Vec<usize> = (1..=3).map(|q| ntau * q / 4).collect();
            let taus_q: Vec<f64> = taus_idx
                .iter()
                .map(|&j| beta * j as f64 / ntau as f64)
                .collect();
            // the reference per step: the self-energy of `xca::evaluator` at
            // `tau + i t`, `i xi` times which is the left-mixing entry
            // of the column `j` of the step `n` (`t = n h`)
            let dlr: Vec<Vec<Vec<Complex>>> = steps
                .iter()
                .map(|&n| evaluate_in_time(&itops, &model.fock, &sigma, &taus_q, n as f64 * h))
                .collect();
            // the left-mixing rows `tv(n, m)` of the state that the chain
            // evaluator reads: `i xi` times the Matsubara components of
            // the state at `beta - m beta / ntau + i t` (the column `m`
            // is the imaginary time `m beta / ntau` from the origin)
            let taus_rev: Vec<f64> = (0..=ntau)
                .map(|m| beta * (ntau - m) as f64 / ntau as f64)
                .collect();
            for n in 1..=nt as i64 {
                let rows = evaluate_in_time(&itops, &model.fock, &g0, &taus_rev, n as f64 * h);
                let mut gap = 0.0f64;
                for s in 0..ns {
                    let d = hs.sectors[s].dim;
                    let ixi = Complex::new(0.0, hs.sectors[s].sig.as_i64() as f64);
                    let on = &rows[model.block_of_sector[s]];
                    for m in 0..=ntau {
                        for e in 0..d * d {
                            let (mu, nu) = (e / d, e % d);
                            let want = ixi * on[m * d * d + e];
                            let v = super::tv_el(&s3.pp_g[s], n, m as i64, mu, nu);
                            gap = gap.max((v - want).abs());
                            if set_rows {
                                s3.pp_g[s].lmix.raw_block_at_mut(n, m as i64)[e] = want;
                            }
                        }
                    }
                }
                if set_rows || steps.contains(&n) {
                    eprintln!(
                        "two-band Matsubara axis, order {order} ntau {ntau}, step {n}: the left-mixing row of the state from the Dyson equations against i xi times its Matsubara component at `beta - tau + i t`: worst {gap:.3e}"
                    );
                }
            }
            // the chain evaluator on the left-mixing row of the step 0
            let lines = crate::skeleton::lines(ints, None);
            let sks: Vec<SigmaSkeleton<'_>> = crate::skeleton::sigma_m(hs, &lines, order)
                .iter()
                .map(|d| SigmaSkeleton::from_sigma_m(d, &s3.pp_g))
                .collect();
            eprintln!(
                "[progress] two-band Matsubara axis, order {order}, ntau {ntau}: {} skeletons",
                sks.len()
            );
            let integ = Integrator::new(kt);
            let mut cache = super::arc::WeightCache::new(h, beta / ntau as f64);
            let mut tables = Tables::new(
                nt as i64,
                ntau as i64,
                beta,
                s3.rt_twotime_tol,
                s3.rt_twotime_max_rank,
            );
            // per sector, step and time: the block of the chain evaluator
            let mut rec: Vec<Vec<Vec<Vec<Complex>>>> = (0..ns)
                .map(|s| {
                    (0..steps.len())
                        .map(|_| {
                            (0..taus_idx.len())
                                .map(|_| vec![Complex::ZERO; hs.sectors[s].dim.pow(2)])
                                .collect()
                        })
                        .collect()
                })
                .collect();
            let start = std::time::Instant::now();
            for (i, sk) in sks.iter().enumerate() {
                let ks = tables.kernels(&sk.chain);
                for (p, &tstp) in steps.iter().enumerate() {
                    for (q, &j) in taus_idx.iter().enumerate() {
                        for c in entry_blocks(
                            &sk.chain,
                            &ks,
                            "lmix",
                            tstp,
                            j as i64,
                            ntau as i64,
                            sk.xi,
                            &mut cache,
                            &integ,
                        ) {
                            for (r, v) in c.value.iter().enumerate() {
                                rec[sk.out][p][q][r] += *v;
                            }
                        }
                    }
                }
                if i % 256 == 255 {
                    eprintln!(
                        "[progress] two-band Matsubara axis, order {order}, ntau {ntau}: {}/{}, {:.1} s",
                        i + 1,
                        sks.len(),
                        start.elapsed().as_secs_f32()
                    );
                }
            }
            assert_eq!(
                tables.coarse, 0,
                "the grid resolves the Matsubara components"
            );
            steps
                .iter()
                .enumerate()
                .map(|(p, &tstp)| {
                    let mut worst = vec![0.0f64; taus_idx.len()];
                    for s in 0..ns {
                        let d2 = hs.sectors[s].dim.pow(2);
                        let on = &dlr[p][model.block_of_sector[s]];
                        let xi = hs.sectors[s].sig.as_i64() as f64;
                        for q in 0..taus_idx.len() {
                            let large = (0..d2)
                                .map(|e| on[q * d2 + e].abs())
                                .fold(0.0f64, f64::max);
                            for e in 0..d2 {
                                let want = Complex::new(0.0, xi) * on[q * d2 + e];
                                worst[q] = worst[q]
                                    .max((rec[s][p][q][e] - want).abs() / large.max(1.0e-300));
                            }
                        }
                    }
                    let shown: Vec<String> = worst.iter().map(|r| format!("{r:.3e}")).collect();
                    if tstp == 0 {
                        eprintln!(
                            "two-band Matsubara axis, order {order} ntau {ntau}: {} skeletons, worst relative deviation per time {shown:?}, {:.1} s",
                            sks.len(),
                            start.elapsed().as_secs_f32()
                        );
                    } else {
                        eprintln!(
                            "two-band Matsubara axis, order {order} ntau {ntau}, step {tstp}: worst relative deviation per time {shown:?}, {:.1} s",
                            start.elapsed().as_secs_f32()
                        );
                    }
                    worst
                })
                .collect()
        },
    )
}

/// The matrix chain evaluator against the equilibrium evaluator
/// `xca::evaluator` (validated against TRIQS/xca) on the Matsubara axis of
/// the two-band model: [`recursion_matches_xca_dlr_on_the_matsubara_axis`]
/// for sectors of several states ([`twoband_matsubara_deviation`]).
/// Order 1 has no integral: every block is the `i xi` times the
/// Matsubara self-energy of `xca::evaluator`, element by element (the sectors
/// on the same states in the same order, the flavours of the bath the
/// operators of the Hilbert space). Orders 2 and 3 follow up to the
/// error of the imaginary-time grid: below `FINE` on the fine grid, at
/// least `DROP` lower than on the coarse grid. Measured (release):
/// order 1 `6.0e-12`; order 2 `1.2e-5` then `4.2e-7`; order 3 `1.6e-4`
/// then `6.0e-6` (26 to 30 per halving); half a minute.
#[test]
#[ignore = "heavy gate (release): the 4224 skeletons of the order 3 on two imaginary-time grids"]
fn chain_twoband_matches_xca_dlr_on_the_matsubara_axis() {
    const DROP: f64 = 16.0;
    for (order, fine) in [(1usize, 1.0e-10f64), (2, 1.0e-5), (3, 1.0e-4)] {
        let coarse = twoband_matsubara_deviation(order, 48);
        let fine_dev = twoband_matsubara_deviation(order, 96);
        for q in 0..coarse.len() {
            assert!(fine_dev[q] < fine, "order {order}, time {q}: {fine_dev:?}");
            if order > 1 {
                assert!(
                    fine_dev[q] * DROP <= coarse[q],
                    "order {order}, time {q}: {coarse:?} against {fine_dev:?}"
                );
            }
        }
    }
}

/// The columns of the lesser and the left-mixing entries of the chain
/// evaluator ([`super::chain::entry_column`], the production path of
/// [`super::chain::add_skeletons`]) are the entries one by one
/// ([`super::chain::entry_blocks`]): the same cuts, every block equal
/// to the number. The levels of a cut do not depend on the output
/// point; the left-mixing entries before [`super::chain::column_start`]
/// take another arc and are left out. On the stationary state of the
/// model (`twoband`: sectors of several states), the orders 1 to 3,
/// one skeleton in `strides[order - 1]` of every order, every step,
/// the start steps included, and every entry.
fn check_columns_of_entries(
    twoband: bool,
    grid: (usize, usize, usize, f64, f64),
    strides: [usize; 3],
) {
    let start = std::time::Instant::now();
    on_stationary_state(twoband, grid, |sols, ints, (nt, ntau, kt, beta, h)| {
        let [_, _, s3, ..] = sols;
        let integ = Integrator::new(kt as i64);
        let mut cache = super::arc::WeightCache::new(h, beta / ntau as f64);
        let lines = crate::skeleton::lines(ints, None);
        let name = if twoband { "two-band" } else { "single-band" };
        // the entries compared block by block, and the left-mixing
        // entries before the columns
        let (mut compared, mut left_out) = (0usize, 0usize);
        for order in 1..=3usize {
            let diagrams = crate::skeleton::sigma_m(&s3.hs, &lines, order);
            for (i, d) in diagrams
                .iter()
                .enumerate()
                .filter(|(i, _)| i % strides[order - 1] == 0)
            {
                let sk = super::chain::SigmaSkeleton::from_sigma_m(d, &s3.pp_g);
                let mut tables = super::chain::Tables::new(
                    nt as i64,
                    ntau as i64,
                    beta,
                    s3.rt_twotime_tol,
                    s3.rt_twotime_max_rank,
                );
                let ks = tables.kernels(&sk.chain);
                for tstp in 0..=nt as i64 {
                    for which in ["les", "lmix"] {
                        let (lo, hi) = if which == "les" {
                            (0usize, tstp as usize)
                        } else {
                            (super::chain::column_start(kt, ntau), ntau)
                        };
                        let column = super::chain::entry_column(
                            &sk.chain,
                            &ks,
                            which,
                            tstp,
                            ntau as i64,
                            sk.xi,
                            &mut cache,
                            &integ,
                        );
                        for j in lo..=hi {
                            let entries = super::chain::entry_blocks(
                                &sk.chain,
                                &ks,
                                which,
                                tstp,
                                j as i64,
                                ntau as i64,
                                sk.xi,
                                &mut cache,
                                &integ,
                            );
                            assert_eq!(
                                column.len(),
                                entries.len(),
                                "{which}, order {order}, step {tstp}, entry {j}: the cuts differ in number"
                            );
                            for (c, e) in column.iter().zip(&entries) {
                                assert_eq!(
                                    c.cut, e.cut,
                                    "{which}, order {order}, step {tstp}, entry {j}: a cut differs"
                                );
                                assert_eq!(
                                    c.values[j], e.value,
                                    "{which}, order {order}, step {tstp}, entry {j}, cut {:?}: the column and the entry differ",
                                    c.cut
                                );
                            }
                            compared += 1;
                        }
                        if which == "lmix" {
                            left_out += lo;
                        }
                    }
                }
                eprintln!(
                    "[progress] columns of entries, {name}: order {order}, skeleton {i} of {}: {compared} entries compared, {left_out} left out, {:.1} s",
                    diagrams.len(),
                    start.elapsed().as_secs_f32()
                );
            }
        }
        eprintln!(
            "columns of entries, {name}: {compared} entries compared block by block, {left_out} left-mixing entries before the columns, {:.1} s",
            start.elapsed().as_secs_f32()
        );
    });
}

/// [`check_columns_of_entries`] on the stationary state of one state
/// per sector: every skeleton of the orders 1 and 2, one in four of
/// the order 3 (the cuts are the same for every skeleton of an order).
/// Measured: two seconds in release, fifteen in debug.
#[test]
fn columns_of_entries_are_the_entries() {
    check_columns_of_entries(false, (8, 32, 3, 5.0, 0.05), [1, 1, 4]);
}

/// [`check_columns_of_entries`] on every skeleton of the stationary
/// state of one state per sector, then on one in a stride of the large
/// sets of the two-band model (sectors of several states). Measured
/// (release): sixteen seconds.
#[test]
#[ignore = "heavy gate (release): every skeleton of the single-band model and a stride of the two-band one, entry by entry"]
fn columns_of_entries_are_the_entries_all_skeletons() {
    check_columns_of_entries(false, (8, 32, 3, 5.0, 0.05), [1, 1, 1]);
    check_columns_of_entries(true, (4, 48, 3, 5.0, 0.05), [16, 8, 64]);
}

/// The orders >= 3 of `Solver::Xca` through the solver on the two-band
/// model: the self-energy of the order-3 solver beyond that of the
/// order-2 one (`update_sigma`) is the chain evaluator of the order-3
/// skeletons on the same propagators ([`chain::add_skeletons`]) -- the
/// wiring of `set_sigma_tstp_xca` with the operators as blocks on the
/// states of the sectors (the single-band wiring is gated by
/// `solver::tests::realtime_sigma_order3_is_the_chain_evaluator`).
/// Every entry of the last step of the grid is compared, entry by
/// entry of the blocks; the deviation is judged against the larger of
/// the orders-1 and 2 part (cancelled in the difference) and the
/// order-3 part itself. A heavy gate: the matrix chain evaluator of
/// the 4224 skeletons of the order 3 twice (through the solver and
/// alone) on the grid `4 x 48`, the smallest whose Matsubara
/// components are resolved. Measured (release): the deviation
/// `1.1e-15`; about a minute.
#[test]
#[ignore = "heavy gate (release): the matrix chain evaluator of the order-3 self-energy twice over 4224 skeletons"]
fn twoband_realtime_sigma_order3_is_the_chain_evaluator() {
    use kadanoffbaym::types::PseudoGreen;
    on_stationary_state(
        true,
        (4, 48, 3, 5.0, 0.05),
        |sols, ints, (nt, ntau, kt, beta, h)| {
            let [_, s2, s3, ..] = sols;
            let tstp = nt as i64;
            let start = std::time::Instant::now();
            for (order, sol) in [(2, &mut *s2), (3, &mut *s3)] {
                sol.update_sigma(tstp, ints);
                eprintln!(
                    "[progress] two-band order 3 through the solver: update_sigma at the order {order}, {:.1} s",
                    start.elapsed().as_secs_f32()
                );
            }

            // the order-3 part alone: the chain evaluator on the same
            // propagators, into fresh buffers
            let lines = crate::skeleton::lines(ints, None);
            let sks: Vec<super::chain::SigmaSkeleton<'_>> =
                crate::skeleton::sigma_m(&s3.hs, &lines, 3)
                    .iter()
                    .map(|d| super::chain::SigmaSkeleton::from_sigma_m(d, &s3.pp_g))
                    .collect();
            let ns = s3.hs.ns();
            let mut buf: Vec<PseudoGreen> = (0..ns)
                .map(|s| {
                    let dim = s3.hs.sectors[s].dim as i64;
                    let contour =
                        Contour::new(nt as i64, ntau as i64, dim, dim, nt as f64 * h, beta);
                    PseudoGreen::new(&contour, s3.hs.sectors[s].sig, Complex::ZERO)
                })
                .collect();
            let integ = Integrator::new(kt as i64);
            let mut cache = super::arc::WeightCache::new(h, beta / ntau as f64);
            let mut tables = super::chain::Tables::new(
                tstp.max(kt as i64),
                ntau as i64,
                beta,
                s3.rt_twotime_tol,
                s3.rt_twotime_max_rank,
            );
            // skeleton by skeleton in batches (the progress) through one
            // set of tables
            let mut done = 0usize;
            for batch in sks.chunks(64) {
                super::chain::add_skeletons(tstp, batch, &mut tables, &integ, &mut cache, &mut buf);
                done += batch.len();
                eprintln!(
                    "[progress] two-band order 3, the chain evaluator alone: {done}/{} skeletons, {:.1} s",
                    sks.len(),
                    start.elapsed().as_secs_f32()
                );
            }
            assert_eq!(
                tables.coarse, 0,
                "the grid resolves the Matsubara components"
            );

            // entry by entry of the blocks on the states of the sector
            let (mut worst, mut scale, mut scale12) = (0.0f64, 0.0f64, 0.0f64);
            let mut note = |through: Complex, alone: Complex, low: Complex| {
                assert!(
                    through.re.is_finite()
                        && through.im.is_finite()
                        && alone.re.is_finite()
                        && alone.im.is_finite(),
                    "{through:?} vs {alone:?}"
                );
                scale = scale.max(alone.abs());
                scale12 = scale12.max(low.abs());
                worst = worst.max((through - alone).abs());
            };
            for s in 0..ns {
                let (c, k, o) = (&buf[s], &s3.pp_sigma[s], &s2.pp_sigma[s]);
                for j in 0..=tstp {
                    for ((x, y), z) in c
                        .ret
                        .raw_block_at(tstp, j)
                        .iter()
                        .zip(k.ret.raw_block_at(tstp, j))
                        .zip(o.ret.raw_block_at(tstp, j))
                    {
                        note(*y - *z, *x, *z);
                    }
                    for ((x, y), z) in c
                        .less
                        .raw_block_at(j, tstp)
                        .iter()
                        .zip(k.less.raw_block_at(j, tstp))
                        .zip(o.less.raw_block_at(j, tstp))
                    {
                        note(*y - *z, *x, *z);
                    }
                }
                for m in 0..=ntau as i64 {
                    for ((x, y), z) in c
                        .lmix
                        .raw_block_at(tstp, m)
                        .iter()
                        .zip(k.lmix.raw_block_at(tstp, m))
                        .zip(o.lmix.raw_block_at(tstp, m))
                    {
                        note(*y - *z, *x, *z);
                    }
                }
            }
            eprintln!(
                "[two-band order 3 self-energy, grid 4 x 48] the order-3 part: magnitude {scale:.3e}, the orders 1 and 2: {scale12:.3e}, deviation {:.3e}",
                worst / scale.max(scale12)
            );
            assert!(
                scale > 1.0e-14,
                "the order-3 part of the self-energy is zero"
            );
            assert!(
                worst <= 1.0e-12 * scale.max(scale12),
                "relative deviation {:.3e}",
                worst / scale.max(scale12)
            );
        },
    );
}

/// The orders >= 3 of `Solver::Xca` through the solver on the two-band
/// model: the Green's functions of the order-3 solver beyond those of
/// the order-2 one (`get_spgf`) are the chain evaluator of the order-3
/// loops on the same propagators ([`chain::add_green_tstp_chain`]) --
/// the wiring of `get_spgf_xca` with the operators as blocks on the
/// states of the sectors (the single-band wiring is gated by
/// `solver::tests::realtime_green_order3_is_the_chain_evaluator`).
/// Both Green's function vertices of the up spin, every entry of the
/// last step of the grid; the deviation is judged as in
/// [`twoband_realtime_sigma_order3_is_the_chain_evaluator`]. A heavy
/// gate: the matrix chain evaluator of the 1056 loops of the order 3
/// (those of both Green's function vertices of the up spin) twice on
/// the grid `4 x 48`. Measured (release): the deviation `8.7e-16`;
/// about three quarters of a minute.
#[test]
#[ignore = "heavy gate (release): the matrix chain evaluator of the order-3 loops twice over 1056 loops"]
fn twoband_realtime_green_order3_is_the_chain_evaluator() {
    use kadanoffbaym::types::GreenTimeStep;
    on_stationary_state(
        true,
        (4, 48, 3, 5.0, 0.05),
        |sols, ints, (nt, ntau, kt, beta, h)| {
            let [_, s2, s3, ..] = sols;
            let tstp = nt as i64;
            let start = std::time::Instant::now();
            let verts = verts_up(&s3.hs, 2);
            let g2 = s2.get_spgf(&verts, tstp, ints);
            eprintln!(
                "[progress] two-band order 3 through the solver: get_spgf at the order 2, {:.1} s",
                start.elapsed().as_secs_f32()
            );
            let g3 = s3.get_spgf(&verts, tstp, ints);
            eprintln!(
                "[progress] two-band order 3 through the solver: get_spgf at the order 3, {:.1} s",
                start.elapsed().as_secs_f32()
            );

            // the order-3 part alone: the chain evaluator on the same
            // propagators, into fresh time steps
            let lines = crate::skeleton::lines(ints, None);
            let loops: Vec<super::chain::GreenLoop> =
                crate::skeleton::green_k(&s3.hs, &verts, &lines, 3)
                    .expect("fermionic lines only")
                    .iter()
                    .map(|g| super::chain::GreenLoop::from_green_k(g, &s3.pp_g))
                    .collect();
            eprintln!(
                "[progress] two-band order 3: {} loops through the chain evaluator alone",
                loops.len()
            );
            let contour = Contour::new(nt as i64, ntau as i64, 1, 1, nt as f64 * h, beta);
            let mut buf: Vec<GreenTimeStep> = (0..verts.len())
                .map(|_| empty_green_step(&contour, tstp))
                .collect();
            let integ = Integrator::new(kt as i64);
            let mut cache = super::arc::WeightCache::new(h, beta / ntau as f64);
            super::chain::add_green_tstp_chain(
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
            eprintln!(
                "[progress] two-band order 3: the chain evaluator alone done, {:.1} s",
                start.elapsed().as_secs_f32()
            );

            // entry by entry of the blocks (one per Green's function vertex)
            let (mut worst, mut scale, mut scale12) = (0.0f64, 0.0f64, 0.0f64);
            let mut note = |through: Complex, alone: Complex, low: Complex| {
                assert!(
                    through.re.is_finite()
                        && through.im.is_finite()
                        && alone.re.is_finite()
                        && alone.im.is_finite(),
                    "{through:?} vs {alone:?}"
                );
                scale = scale.max(alone.abs());
                scale12 = scale12.max(low.abs());
                worst = worst.max((through - alone).abs());
            };
            for ((a3, a2), b) in g3.iter().zip(&g2).zip(&buf) {
                for j in 0..=tstp {
                    for ((x, y), z) in a3
                        .ret
                        .raw_block_at(tstp, j)
                        .iter()
                        .zip(b.ret.raw_block_at(tstp, j))
                        .zip(a2.ret.raw_block_at(tstp, j))
                    {
                        note(*x - *z, *y, *z);
                    }
                    for ((x, y), z) in a3
                        .less
                        .raw_block_at(j, tstp)
                        .iter()
                        .zip(b.less.raw_block_at(j, tstp))
                        .zip(a2.less.raw_block_at(j, tstp))
                    {
                        note(*x - *z, *y, *z);
                    }
                }
                for m in 0..=ntau as i64 {
                    for ((x, y), z) in a3
                        .lmix
                        .raw_block_at(0, m)
                        .iter()
                        .zip(b.lmix.raw_block_at(0, m))
                        .zip(a2.lmix.raw_block_at(0, m))
                    {
                        note(*x - *z, *y, *z);
                    }
                }
            }
            eprintln!(
                "[two-band order 3 loops, grid 4 x 48] the order-3 part: magnitude {scale:.3e}, the orders 1 and 2: {scale12:.3e}, deviation {:.3e}",
                worst / scale.max(scale12)
            );
            assert!(
                scale > 1.0e-14,
                "the order-3 part of the Green's function is zero"
            );
            assert!(
                worst <= 1.0e-12 * scale.max(scale12),
                "relative deviation {:.3e}",
                worst / scale.max(scale12)
            );
        },
    );
}

/// The worker threads of the chain evaluator do not change the
/// self-energy: the skeletons of the orders 1 to 3 of the stationary
/// state of the model (`twoband`: sectors of several states; one
/// skeleton in `strides[order - 1]` of every order) at the step `tstp`,
/// added by [`super::chain::add_skeletons_on`] on one worker thread and
/// on four, are equal block by block, every entry of the three
/// components: the threads compute the contributions, the calling
/// thread adds them one skeleton after the other
/// ([`super::chain::add_skeletons`]).
fn check_threads_leave_the_self_energy_unchanged(
    twoband: bool,
    grid: (usize, usize, usize, f64, f64),
    strides: [usize; 3],
    tstp: i64,
) {
    use kadanoffbaym::types::{Contour, PseudoGreen};
    on_stationary_state(twoband, grid, |sols, ints, (nt, ntau, kt, beta, h)| {
        let [_, _, s3, ..] = sols;
        let integ = Integrator::new(kt as i64);
        let lines = crate::skeleton::lines(ints, None);
        let mut sks = Vec::new();
        for order in 1..=3usize {
            for (_, d) in crate::skeleton::sigma_m(&s3.hs, &lines, order)
                .iter()
                .enumerate()
                .filter(|(i, _)| i % strides[order - 1] == 0)
            {
                sks.push(super::chain::SigmaSkeleton::from_sigma_m(d, &s3.pp_g));
            }
        }
        let ns = s3.hs.ns();
        // a block on the states of the sector of every skeleton
        let buffers = || -> Vec<PseudoGreen> {
            (0..ns)
                .map(|s| {
                    let dim = s3.hs.sectors[s].dim as i64;
                    let contour =
                        Contour::new(nt as i64, ntau as i64, dim, dim, nt as f64 * h, beta);
                    PseudoGreen::new(&contour, s3.hs.sectors[s].sig, Complex::ZERO)
                })
                .collect()
        };
        let name = if twoband { "two-band" } else { "single-band" };
        let start = std::time::Instant::now();
        let mut results = Vec::new();
        for threads in [1usize, 4] {
            let mut tables = super::chain::Tables::new(
                tstp.max(kt as i64),
                ntau as i64,
                beta,
                s3.rt_twotime_tol,
                s3.rt_twotime_max_rank,
            );
            let mut cache = super::arc::WeightCache::new(h, beta / ntau as f64);
            let mut buf = buffers();
            super::chain::add_skeletons_on(
                tstp,
                &sks,
                &mut tables,
                &integ,
                &mut cache,
                &mut buf,
                threads,
            );
            assert_eq!(
                tables.coarse, 0,
                "the grid resolves the Matsubara components"
            );
            results.push(buf);
            eprintln!(
                "[progress] self-energy on {threads} worker thread(s), {name}, step {tstp}: {} skeletons, {:.1} s",
                sks.len(),
                start.elapsed().as_secs_f32()
            );
        }
        // the two results, entry by entry of the three components
        let mut compared = 0usize;
        for (one, four) in results[0].iter().zip(&results[1]) {
            for j in 0..=tstp {
                for (x, y) in one
                    .ret
                    .raw_block_at(tstp, j)
                    .iter()
                    .zip(four.ret.raw_block_at(tstp, j))
                {
                    assert!(
                        x == y,
                        "the greater component at ({tstp}, {j}): {x} on one thread, {y} on four"
                    );
                    compared += 1;
                }
                for (x, y) in one
                    .less
                    .raw_block_at(j, tstp)
                    .iter()
                    .zip(four.less.raw_block_at(j, tstp))
                {
                    assert!(
                        x == y,
                        "the lesser component at ({j}, {tstp}): {x} on one thread, {y} on four"
                    );
                    compared += 1;
                }
            }
            for m in 0..=ntau as i64 {
                for (x, y) in one
                    .lmix
                    .raw_block_at(tstp, m)
                    .iter()
                    .zip(four.lmix.raw_block_at(tstp, m))
                {
                    assert!(
                        x == y,
                        "the left-mixing component at ({tstp}, {m}): {x} on one thread, {y} on four"
                    );
                    compared += 1;
                }
            }
        }
        eprintln!(
            "self-energy on worker threads, {name}, step {tstp}: {} skeletons, {compared} entries equal one by one, {:.1} s",
            sks.len(),
            start.elapsed().as_secs_f32()
        );
    });
}

/// [`check_threads_leave_the_self_energy_unchanged`] for the Green's
/// function loops: the loops of the orders 1 to 3 at the step `tstp`,
/// added by [`super::chain::add_green_tstp_chain_on`] on one worker
/// thread and on four, are equal entry by entry of the three components.
fn check_threads_leave_the_loops_unchanged(
    twoband: bool,
    grid: (usize, usize, usize, f64, f64),
    strides: [usize; 3],
    tstp: i64,
) {
    use kadanoffbaym::types::{Contour, GreenTimeStep};
    on_stationary_state(twoband, grid, |sols, ints, (nt, ntau, kt, beta, h)| {
        let [_, _, s3, ..] = sols;
        let verts = verts_up(&s3.hs, if twoband { 2 } else { 1 });
        let lines = crate::skeleton::lines(ints, None);
        let skeletons: Vec<_> = (1..=3)
            .flat_map(|order| crate::skeleton::green_k(&s3.hs, &verts, &lines, order).unwrap())
            .collect();
        let mut loops = Vec::new();
        // the skeletons counted per order for the strides
        let mut seen = [0usize; 3];
        for g in &skeletons {
            let i = seen[g.order - 1];
            seen[g.order - 1] += 1;
            if i % strides[g.order - 1] == 0 {
                loops.push(super::chain::GreenLoop::from_green_k(g, &s3.pp_g));
            }
        }
        let contour = Contour::new(nt as i64, ntau as i64, 1, 1, nt as f64 * h, beta);
        let integ = Integrator::new(kt as i64);
        let name = if twoband { "two-band" } else { "single-band" };
        let start = std::time::Instant::now();
        let mut results = Vec::new();
        for threads in [1usize, 4] {
            let mut cache = super::arc::WeightCache::new(h, beta / ntau as f64);
            let mut got: Vec<GreenTimeStep> = (0..verts.len())
                .map(|_| empty_green_step(&contour, tstp))
                .collect();
            super::chain::add_green_tstp_chain_on(
                tstp,
                &loops,
                beta,
                kt as i64,
                &integ,
                &mut cache,
                s3.rt_twotime_tol,
                s3.rt_twotime_max_rank,
                &mut got,
                threads,
            );
            results.push(got);
            eprintln!(
                "[progress] loops on {threads} worker thread(s), {name}, step {tstp}: {} loops, {:.1} s",
                loops.len(),
                start.elapsed().as_secs_f32()
            );
        }
        // the two results, entry by entry of the three components
        let mut compared = 0usize;
        for (one, four) in results[0].iter().zip(&results[1]) {
            for j in 0..=tstp {
                for (x, y) in one
                    .ret
                    .raw_block_at(tstp, j)
                    .iter()
                    .zip(four.ret.raw_block_at(tstp, j))
                {
                    assert!(
                        x == y,
                        "the greater component at ({tstp}, {j}): {x} on one thread, {y} on four"
                    );
                    compared += 1;
                }
                for (x, y) in one
                    .less
                    .raw_block_at(j, tstp)
                    .iter()
                    .zip(four.less.raw_block_at(j, tstp))
                {
                    assert!(
                        x == y,
                        "the lesser component at ({j}, {tstp}): {x} on one thread, {y} on four"
                    );
                    compared += 1;
                }
            }
            for m in 0..=ntau as i64 {
                let row = ntau as i64 - m;
                for (x, y) in one
                    .lmix
                    .raw_block_at(0, row)
                    .iter()
                    .zip(four.lmix.raw_block_at(0, row))
                {
                    assert!(
                        x == y,
                        "the left-mixing component at ({tstp}, {m}): {x} on one thread, {y} on four"
                    );
                    compared += 1;
                }
            }
        }
        eprintln!(
            "loops on worker threads, {name}, step {tstp}: {} loops, {compared} entries equal one by one, {:.1} s",
            loops.len(),
            start.elapsed().as_secs_f32()
        );
    });
}

/// [`check_threads_leave_the_self_energy_unchanged`] on the stationary
/// state of one state per sector: every skeleton of the orders 1 to 3,
/// a step in the start window and the last one.
#[test]
fn threads_leave_the_self_energy_unchanged() {
    let grid = (8, 32, 3, 5.0, 0.05);
    check_threads_leave_the_self_energy_unchanged(false, grid, [1, 1, 1], 2);
    check_threads_leave_the_self_energy_unchanged(false, grid, [1, 1, 1], 8);
}

/// [`check_threads_leave_the_self_energy_unchanged`] on the stationary
/// state of the two-band model (sectors of several states): a stride of
/// the large sets of skeletons.
#[test]
fn threads_leave_the_self_energy_unchanged_twoband() {
    check_threads_leave_the_self_energy_unchanged(true, (4, 48, 3, 5.0, 0.05), [2, 16, 256], 4);
}

/// [`check_threads_leave_the_loops_unchanged`] on the stationary state
/// of one state per sector: every loop of the orders 1 to 3, a step in
/// the start window and the last one.
#[test]
fn threads_leave_the_loops_unchanged() {
    let grid = (8, 32, 3, 5.0, 0.05);
    check_threads_leave_the_loops_unchanged(false, grid, [1, 1, 1], 2);
    check_threads_leave_the_loops_unchanged(false, grid, [1, 1, 1], 8);
}

/// [`check_threads_leave_the_loops_unchanged`] on the stationary state
/// of the two-band model: a stride of the large sets of loops.
#[test]
fn threads_leave_the_loops_unchanged_twoband() {
    check_threads_leave_the_loops_unchanged(true, (4, 48, 3, 5.0, 0.05), [1, 8, 96], 4);
}

/// [`super::chain::green_entry_column`] against
/// [`super::chain::green_entry_cuts`] on the loops of the orders 1 to 3
/// of the stationary state: beyond the start window every cut of every
/// entry of the lesser and the left-mixing component carries the same
/// value both ways, the cuts being in the same order; in the start
/// window there is no column. `strides` keeps one loop of so many per
/// order.
fn check_loop_columns_are_the_entries(
    twoband: bool,
    grid: (usize, usize, usize, f64, f64),
    strides: [usize; 3],
) {
    use super::chain::{Tables, green_entry_column, green_entry_cuts};
    on_stationary_state(twoband, grid, |sols, ints, (nt, ntau, kt, beta, h)| {
        let [_, _, s3, ..] = sols;
        let verts = verts_up(&s3.hs, if twoband { 2 } else { 1 });
        let lines = crate::skeleton::lines(ints, None);
        let skeletons: Vec<_> = (1..=3)
            .flat_map(|order| crate::skeleton::green_k(&s3.hs, &verts, &lines, order).unwrap())
            .collect();
        let mut loops = Vec::new();
        // the skeletons counted per order for the strides
        let mut seen = [0usize; 3];
        for g in &skeletons {
            let i = seen[g.order - 1];
            seen[g.order - 1] += 1;
            if i % strides[g.order - 1] == 0 {
                loops.push(super::chain::GreenLoop::from_green_k(g, &s3.pp_g));
            }
        }
        let (nt, ntau, kt) = (nt as i64, ntau as i64, kt as i64);
        let integ = Integrator::new(kt);
        let name = if twoband { "two-band" } else { "single-band" };
        let start = std::time::Instant::now();
        let mut compared = 0usize;
        // a step of the start window and the last one
        for tstp in [kt - 1, nt] {
            let mut cache = super::arc::WeightCache::new(h, beta / ntau as f64);
            for which in ["les", "lmix"] {
                let mut tables = Tables::new_loops(
                    which,
                    nt,
                    ntau,
                    beta,
                    s3.rt_twotime_tol,
                    s3.rt_twotime_max_rank,
                );
                for l in &loops {
                    let ks = tables.kernels(&l.chain);
                    let column = green_entry_column(
                        &l.chain, l.pin, &ks, which, tstp, ntau, &mut cache, &integ,
                    );
                    let Some(column) = column else {
                        assert!(tstp < kt, "no column beyond the start window");
                        continue;
                    };
                    let last = if which == "les" { tstp } else { ntau };
                    assert_eq!(
                        column.len(),
                        (last + 1) as usize,
                        "{which}: one row of cuts per entry"
                    );
                    for (j, cuts) in column.iter().enumerate() {
                        let entries = green_entry_cuts(
                            &l.chain, l.pin, &ks, which, tstp, j as i64, ntau, &mut cache, &integ,
                        );
                        let order = l.chain.order + 1;
                        assert_eq!(
                            cuts.len(),
                            entries.len(),
                            "{which}, a loop of the order {order}, the step {tstp}, the entry {j}: as many cuts both ways"
                        );
                        for ((cut, x), (that, y)) in cuts.iter().zip(&entries) {
                            assert_eq!(
                                cut, that,
                                "{which}, a loop of the order {order}, the step {tstp}, the entry {j}: the cuts in the same order"
                            );
                            assert!(
                                x == y,
                                "{which}, a loop of the order {order}, the step {tstp}, the entry {j}, the cut {cut:?}: {x} by column, {y} entry by entry"
                            );
                            compared += 1;
                        }
                    }
                }
            }
            eprintln!(
                "[progress] the columns of the loops, {name}, step {tstp}: {} loops, {compared} cuts compared, {:.1} s",
                loops.len(),
                start.elapsed().as_secs_f32()
            );
        }
    });
}

/// [`check_loop_columns_are_the_entries`] on the stationary state of one
/// state per sector: every loop of the orders 1 to 3.
#[test]
fn loop_columns_are_the_entries() {
    check_loop_columns_are_the_entries(false, (8, 32, 3, 5.0, 0.05), [1, 1, 1]);
}

/// [`check_loop_columns_are_the_entries`] on the stationary state of the
/// two-band model: a stride of the large sets of loops.
/// [`chain_twoband_matches_xca_dlr_on_the_matsubara_axis`] on the later
/// time steps: the left-mixing entries of the steps 1 and 3 (the start
/// window), 4 and 8 (`t = 0.4`) of a grid of 96 imaginary-time points,
/// the left-mixing rows of the state set from its Matsubara components
/// ([`twoband_matsubara_deviation_on`]). Order 1 has no integral: its
/// deviation is that of the bath lines of the fixture (free levels
/// solved by the Dyson equations), every step below `1.0e-5`. Orders 2
/// and 3 follow up to the error of the real axis: below `FINE[0]` on
/// the start steps, `FINE[1]` on the step 4 and `FINE[2]` on the step
/// 8, and the step 8 is at least `DROP_H` lower on the grid of the
/// half step (its step 16 at the same time). Measured (release): order
/// 1 at most `1.6e-6` on every step; order 2 `1.1e-5`, `5.1e-6`,
/// `3.8e-6` (step 3), `4.1e-5`, `2.1e-5`, `1.6e-5` (step 4), `1.0e-4`,
/// `5.3e-5`, `4.0e-5` (step 8), then `7.6e-6`, `4.2e-6`, `3.3e-6` on
/// the half step (12 to 13 lower); order 3 `2.0e-5`, `9.7e-6`,
/// `8.0e-6`, `7.6e-5`, `3.8e-5`, `3.2e-5`, `1.6e-4`, `8.5e-5`,
/// `7.6e-5`, then `1.4e-5`, `8.4e-6`, `6.5e-6` (10 to 12 lower); three
/// minutes, two of them in the step 16 of the half step.
#[test]
#[ignore = "heavy gate (release): the 4224 skeletons of the order 3 on four steps and on the step 16 of the grid of the half step, about three minutes"]
fn chain_twoband_matches_xca_dlr_on_the_matsubara_axis_at_later_steps() {
    // per order: the start steps, the step 4, the step 8
    const FINE: [[f64; 3]; 3] = [
        [1.0e-5, 1.0e-5, 1.0e-5],
        [1.0e-4, 4.0e-4, 1.0e-3],
        [2.0e-4, 8.0e-4, 1.6e-3],
    ];
    const DROP_H: f64 = 4.0;
    let steps: [i64; 4] = [1, 3, 4, 8];
    for order in 1..=3usize {
        let coarse = twoband_matsubara_deviation_on(order, 96, 8, 0.05, &steps, true);
        for (p, &n) in steps.iter().enumerate() {
            // the start steps lie in the window of the `k + 1 = 4` points
            let category = if n <= 3 { 0 } else { n as usize / 4 };
            let bound = FINE[order - 1][category];
            for q in 0..3 {
                assert!(
                    coarse[p][q] < bound,
                    "order {order}, step {n}, time {q}: {} above {bound}",
                    coarse[p][q]
                );
            }
        }
        if order > 1 {
            let fine = twoband_matsubara_deviation_on(order, 96, 16, 0.025, &[16], true);
            for q in 0..3 {
                assert!(
                    fine[0][q] * DROP_H <= coarse[3][q],
                    "order {order}, time {q}: the step 8 {} against the step 16 of the grid of the half step {} at t = 0.4",
                    coarse[3][q],
                    fine[0][q]
                );
            }
        }
    }
}

#[test]
fn loop_columns_are_the_entries_twoband() {
    check_loop_columns_are_the_entries(true, (4, 48, 3, 5.0, 0.05), [1, 8, 96]);
}

// ---------------------------------------------------------------------------
// The correlator loops of the reference recursion on the Matsubara axis
// ---------------------------------------------------------------------------

/// `-<T A(tau) B(0)>` of the order `order` from `xca::evaluator` at the times
/// `taus` for the operator pair `(op_0, op_tau)`: `op_0` at the time
/// `0`, `op_tau` at the time `tau`. The entry `(t, 0, 0)` of
/// `Evaluator::correlator_order`, the convention of the Green's
/// function whatever the parity of the operators; with the phonon bath
/// of the atomic case ([`atom_phonon_bath`] on the grid and with the
/// vertex of `phonon`, when given) attached to the evaluator.
fn atom_dlr_correlator_on(
    order: usize,
    taus: &[f64],
    phonon: Option<(usize, PhononVertex)>,
    op_0: &crate::xca::bridge::Operator,
    op_tau: &crate::xca::bridge::Operator,
) -> Vec<Complex> {
    use crate::xca::bridge::Model;
    use crate::xca::evaluator::Evaluator;
    use crate::xca::imtime::ImTimeOps;
    use crate::xca::sectors::atomic_ppgf;
    use kadanoffbaym::types::MATSUBARA;
    let (hs, ham) = atom_model();
    let itops = ImTimeOps::new(ATOM_BETA, ATOM_BETA * ATOM_W_MAX, ATOM_EPS);
    let model = Model::new(&hs, &ham, MATSUBARA).unwrap();
    let (g0, _) = atomic_ppgf(&model.fock, &model.h_loc, &itops);
    let (poles, coeffs) = atom_pole_form();
    let mut ev = Evaluator::new(&itops, &model.fock, &poles, &coeffs).unwrap();
    if let Some((ntau, vertex)) = phonon {
        let bath = atom_phonon_bath(ntau, &hs, vertex);
        ev.set_boson_bath(crate::xca::bridge::boson_on_basis(&itops, &bath, &model).unwrap())
            .unwrap();
    }
    let (b0, btau) = (op_0.block_op(&model), op_tau.block_op(&model));
    let corr = ev.correlator_order(&g0, order, &[&btau], &[&b0]).unwrap();
    assert_eq!(corr.len(), itops.r);
    let mut coefs = vec![Complex::ZERO; itops.r];
    itops.vals2coefs_columns_into(&corr, 1, &mut coefs);
    taus.iter()
        .map(|&tau| {
            let mut out = [Complex::ZERO];
            itops.coefs2eval_columns_into(&coefs, 1, tau, &mut out);
            out[0]
        })
        .collect()
}

/// The correlator loops of the reference recursion (the order `order`,
/// summed) and the correlator of `xca::evaluator` of the same order for the
/// operator pair `(op_0, op_tau)`, per time `tau = beta / 4, beta / 2,
/// 3 beta / 4, beta`, with the number of loops: the right-mixing
/// component of the loops at `t = 0`, every internal vertex on C3.
fn atom_correlator_pair_on(
    order: usize,
    ntau: usize,
    phonon: Option<(usize, PhononVertex)>,
    op_0: &crate::xca::bridge::Operator,
    op_tau: &crate::xca::bridge::Operator,
) -> (Vec<Complex>, Vec<Complex>, usize) {
    use super::recursion::green_entry;
    use super::skeleton::{correlator_k, correlator_vertex};
    use crate::skeleton::lines as skel_lines;
    let integ = Integrator::new(KT);
    let atom = Atom::new(ntau);
    let pp_ints = atom.pp_ints();
    let bath = phonon.map(|(_, vertex)| atom_phonon_bath(ntau, &atom.hs, vertex));
    let lines = skel_lines(&pp_ints, bath.as_ref());
    let verts = [correlator_vertex(&atom.hs, op_0, op_tau).unwrap()];
    let sks = correlator_k(&atom.hs, &verts, &lines, order);
    let taus_idx: Vec<usize> = (1..=4).map(|q| ntau * q / 4).collect();
    let taus: Vec<f64> = taus_idx
        .iter()
        .map(|&j| ATOM_BETA * j as f64 / ntau as f64)
        .collect();
    let dlr = atom_dlr_correlator_on(order, &taus, phonon, op_0, op_tau);
    let mut rec = vec![Complex::ZERO; taus_idx.len()];
    for sk in &sks {
        let r = sk.chain(&atom.pp_g);
        for (q, &j) in taus_idx.iter().enumerate() {
            rec[q] += green_entry(
                &r,
                sk.p,
                "lmix",
                0,
                j as i64,
                ntau as i64,
                0.1,
                ATOM_BETA / ntau as f64,
                &integ,
            );
        }
    }
    (rec, dlr, sks.len())
}

/// The checks of the gates
/// [`even_pair_loops_match_xca_dlr_on_the_matsubara_axis`] and
/// [`even_pair_loops_with_phonons_converge_to_the_reference`]
/// for one phonon setting: the order 1 on both grids of `grids`, then
/// the orders of `orders` between them. The order 1 has no integral
/// and must give `relation`, the relation between the two prefactor
/// conventions, at every time and for every pair. The other orders
/// must follow it up to the quadrature error of the grid: at every
/// time the deviation stays below `fine[order - 2]` on the fine grid,
/// and the deviation falls by at least `drop` when the step is halved,
/// time by time or on its largest value over the times (the choice of
/// `time_by_time`). A pair without loops at an order vanishes on both
/// sides.
fn check_even_pair_loops(
    vertex: Option<PhononVertex>,
    orders: &[usize],
    grids: (usize, usize),
    relation: Complex,
    fine: [f64; 2],
    drop: f64,
    time_by_time: bool,
) {
    use crate::xca::bridge::Operator;
    let (hs, _) = atom_model();
    let (n, sz) = (
        Operator::density(&hs).unwrap(),
        Operator::spin_z(&hs).unwrap(),
    );
    let (sm, sp) = (
        Operator::spin_flip(&hs, true).unwrap(),
        Operator::spin_flip(&hs, false).unwrap(),
    );
    let pairs = [("n n", &n, &n), ("Sz Sz", &sz, &sz), ("S- S+", &sm, &sp)];
    let deviation = |at: &(Vec<Complex>, Vec<Complex>, usize), q: usize| {
        let want = relation * at.1[q];
        (at.0[q] - want).abs() / want.abs().max(1.0e-300)
    };
    for (name, op_0, op_tau) in pairs.iter() {
        let on = |order: usize, ntau: usize| {
            atom_correlator_pair_on(order, ntau, vertex.map(|v| (ntau, v)), op_0, op_tau)
        };
        let scale = on(1, grids.0).1.iter().fold(0.0f64, |s, d| s.max(d.abs()));
        for ntau in [grids.0, grids.1] {
            let (rec, dlr, count) = on(1, ntau);
            assert!(count > 0, "order 1, {name}, {vertex:?}: loops");
            for q in 0..3 {
                let ratio = rec[q] / dlr[q];
                assert!(
                    (ratio - relation).abs() < 1.0e-10,
                    "order 1, {name}, {vertex:?}, ntau {ntau}, time index {q}: ratio {ratio}, relation {relation}"
                );
            }
        }
        for &order in orders {
            let (coarse, fine_at) = (on(order, grids.0), on(order, grids.1));
            if coarse.2 == 0 {
                assert_eq!(
                    fine_at.2, 0,
                    "{name}, {vertex:?}, order {order}: loops on the fine grid"
                );
                for q in 0..3 {
                    assert!(
                        coarse.1[q].abs() <= 1.0e-12 * scale
                            && fine_at.1[q].abs() <= 1.0e-12 * scale,
                        "{name}, {vertex:?}, order {order}, time index {q}: no loop, the correlators {} and {}",
                        coarse.1[q],
                        fine_at.1[q]
                    );
                }
                eprintln!(
                    "correlator loops against xca::evaluator, {name}, {vertex:?}, order {order}: no loop, vanishes on both sides"
                );
                continue;
            }
            let mut largest = [(0.0f64, 0.0f64); 3];
            for q in 0..3 {
                let (c, f) = (deviation(&coarse, q), deviation(&fine_at, q));
                eprintln!(
                    "correlator loops against xca::evaluator, {name}, {vertex:?}, order {order}, time index {q}: coarse {c:.3e}, fine {f:.3e}"
                );
                assert!(
                    f < fine[order - 2],
                    "{name}, {vertex:?}, order {order}, time index {q}: fine {f:.3e}"
                );
                if time_by_time {
                    assert!(
                        c >= drop * f,
                        "{name}, {vertex:?}, order {order}, time index {q}: coarse {c:.3e}, fine {f:.3e}"
                    );
                }
                largest[q] = (c, f);
            }
            let (lc, lf) = (
                largest.iter().map(|d| d.0).fold(0.0, f64::max),
                largest.iter().map(|d| d.1).fold(0.0, f64::max),
            );
            if !time_by_time {
                assert!(
                    lc >= drop * lf,
                    "{name}, {vertex:?}, order {order}: largest deviation coarse {lc:.3e}, fine {lf:.3e}"
                );
            }
        }
    }
}

/// The correlator loops of the even operator pairs (a density, a spin,
/// a spin flip) of the reference recursion against the correlator of
/// the equilibrium evaluator `xca::evaluator` (validated against the ED with
/// hybridization lines) on the Matsubara axis: without phonons at the
/// orders 1 to 3, with the phonon bath on the doublon and on the total
/// density at the orders 1 and 2. The odd pairs are the loops of
/// `green_k` skeleton by skeleton, the ones of
/// [`green_loop_matches_xca_dlr_on_the_matsubara_axis`]. The order 3
/// with phonons is
/// [`even_pair_loops_with_phonons_converge_to_the_reference`].
///
/// What the gate sees of the prefactor is its parity rule: an even
/// pair takes the prefactor of the Green's function loop of its lines
/// times an overall `-1` and `-1` per fermionic line crossing the
/// chord `v_0 -- v_p`; a phonon line crossing it does not count. With
/// the overall `-1` alone the density stood at `2.0` at the order 2
/// (every loop of that order has one crossing line) and at `0.48` at
/// the order 3. Measured on the fine grid `32`: at most `7.1e-5` (the
/// spin, the order 3), after a drop of at least `4.3`, taken on the
/// largest deviation over the times and not time by time for the sake
/// of that cell alone: its deviation on the grid `16` is irregular,
/// `1.9e-4`, `1.1e-4` and `3.0e-4` at the three times against
/// `6.6e-5` to `7.1e-5` on the grid `32`. Refined further it falls by
/// `41` to `44` to the grid `64` and by `75` to the grid `128`, like
/// the density of the order 3 (`1.0e-3`, `3.6e-5`, `6.1e-7`, `7.1e-9`
/// on the grids `16` to `128`).
#[test]
fn even_pair_loops_match_xca_dlr_on_the_matsubara_axis() {
    const FINE: [f64; 2] = [1.0e-4, 1.0e-3];
    let relation = -atom_green_relation();
    check_even_pair_loops(None, &[2, 3], (16, 32), relation, FINE, 2.0, false);
    check_even_pair_loops(
        Some(PhononVertex::Doublon),
        &[2],
        (16, 32),
        relation,
        FINE,
        2.0,
        false,
    );
    check_even_pair_loops(
        Some(PhononVertex::Density),
        &[2],
        (16, 32),
        relation,
        FINE,
        2.0,
        false,
    );
}

/// The order 3 of the even pairs with the phonon bath, on the doublon
/// (`46` loops for the density against `22` without phonons, the other
/// pairs unchanged) and on the total density (the largest set of loops
/// with phonon lines of these pairs: `134` for the density, `52` for
/// the spin, `22` for the spin flip), between the grids `32` and `64`,
/// time by time: the same relation as the default gate, the deviation
/// below `FINE` on the grid `64` after a fall of at least `DROP`.
/// Measured on the grid `64`: at most `1.6e-6` (the spin, the loops
/// without phonons), after a fall of at least `41`; with the vertex on
/// the total density at most `9.8e-8` after `73`.
#[test]
#[ignore = "the reference recursion of the even pairs of the order 3 with phonons on two grids: about 14 s in a release build"]
fn even_pair_loops_with_phonons_converge_to_the_reference() {
    const FINE: f64 = 1.0e-5;
    const DROP: f64 = 20.0;
    let relation = -atom_green_relation();
    check_even_pair_loops(
        Some(PhononVertex::Doublon),
        &[3],
        (32, 64),
        relation,
        [FINE, FINE],
        DROP,
        true,
    );
    check_even_pair_loops(
        Some(PhononVertex::Density),
        &[3],
        (32, 64),
        relation,
        [FINE, FINE],
        DROP,
        true,
    );
}

// ---------------------------------------------------------------------------
// The correlator loops in the chain evaluator
// ---------------------------------------------------------------------------

/// The even operator pairs of the gates of the correlator loops on the
/// single-band spin-resolved model (the model of the fixture of
/// [`setup_at_tau`]): the density, the spin and the spin flip.
fn even_pairs() -> [(
    &'static str,
    crate::xca::bridge::Operator,
    crate::xca::bridge::Operator,
); 3] {
    use crate::xca::bridge::Operator;
    let hs = build(1, SectorClass::SpinResolved);
    let (n, sz) = (
        Operator::density(&hs).unwrap(),
        Operator::spin_z(&hs).unwrap(),
    );
    [
        ("n n", n.clone(), n),
        ("Sz Sz", sz.clone(), sz),
        (
            "S- S+",
            Operator::spin_flip(&hs, true).unwrap(),
            Operator::spin_flip(&hs, false).unwrap(),
        ),
    ]
}

/// [`chain_loop_deviation_on`] for the loops of the correlator of the
/// operator pair `(op_0, op_tau)`: the chain evaluator against the
/// reference recursion on the stock fixture, the loops of
/// `skeleton::correlator_k` in place of the ones of `green_k`.
fn chain_correlator_deviation_on(
    order: usize,
    nt: usize,
    ntau: usize,
    phonon: Option<PhononVertex>,
    op_0: &crate::xca::bridge::Operator,
    op_tau: &crate::xca::bridge::Operator,
) -> [f64; 3] {
    use super::skeleton::{correlator_k, correlator_vertex};
    use crate::skeleton::lines as skel_lines;
    let h = 0.6 / nt as f64;
    let fx = setup_at_tau(h, nt, ntau);
    let bath = phonon.map(|vertex| phonon_bath_on(fx.nt, ntau, BETA, h, &fx.hs, vertex));
    let lines = skel_lines(&fx.pp_ints(), bath.as_ref());
    let verts = [correlator_vertex(&fx.hs, op_0, op_tau).unwrap()];
    let loops = correlator_k(&fx.hs, &verts, &lines, order);
    chain_skeletons_deviation(&fx, &loops, order, nt, ntau)
}

/// The chain evaluator of the correlator loops of the even pairs (a
/// density, a spin, a spin flip) reproduces the reference recursion:
/// at the orders 1 and 2 without phonons and with the phonon bath on
/// the doublon and on the density, at the order 3 without phonons; the
/// same entries and the grid `12`/`32` as
/// [`chain_loops_match_the_reference`] and
/// [`chain_loops_with_phonons_match_the_reference`]. Measured: at most
/// `2.5e-15` at the orders 1 and 2 and `9.4e-10` at the order 3 (`lmix`);
/// the spin and the spin flip have no loop at the order 2 without
/// phonons and with the phonon on the doublon, and vanish on both
/// sides. The order 3 with phonons is
/// [`chain_correlator_loops_with_phonons_converge_to_the_reference`].
#[test]
fn chain_correlator_loops_match_the_reference() {
    let cases = [
        (None, 1usize, 1.0e-11),
        (None, 2, 1.0e-11),
        (None, 3, 1.0e-7),
        (Some(PhononVertex::Doublon), 1, 1.0e-11),
        (Some(PhononVertex::Doublon), 2, 1.0e-11),
        (Some(PhononVertex::Density), 1, 1.0e-11),
        (Some(PhononVertex::Density), 2, 1.0e-11),
    ];
    for (phonon, order, tol) in cases {
        for (name, op_0, op_tau) in even_pairs().iter() {
            let dev = chain_correlator_deviation_on(order, 12, 32, phonon, op_0, op_tau);
            eprintln!(
                "chain correlator loops, {name}{suffix}, order {order} vs the reference recursion: worst deviation / scale per component (gtr, les, lmix) {dev:?}",
                suffix = phonon_suffix(phonon.map(|v| (0, v)))
            );
            for (c, which) in ["gtr", "les", "lmix"].iter().enumerate() {
                assert!(
                    dev[c].is_finite() && dev[c] < tol,
                    "{which} on 12/32{suffix}, {name}, order {order}: {}",
                    dev[c],
                    suffix = phonon_suffix(phonon.map(|v| (0, v)))
                );
            }
        }
    }
}

/// The deviations at the order 3 with the phonon lines are
/// discretization ones of the imaginary axis, as the ones of the
/// Green's function loops are
/// ([`chain_loops_with_phonons_converge_to_the_reference`]): on
/// `12`/`32` at most `6.6e-7` (`lmix`, the phonon on the density), on
/// `12`/`64` at most `3.2e-9`, below `FINE` after a drop of at least
/// `206` (`DROP`).
#[test]
#[ignore = "the reference recursion of the correlator loops of the order 3 with phonons on two grids: about 3 min in a release build"]
fn chain_correlator_loops_with_phonons_converge_to_the_reference() {
    const FINE: f64 = 1.0e-7;
    const DROP: f64 = 20.0;
    for vertex in [PhononVertex::Doublon, PhononVertex::Density] {
        for (name, op_0, op_tau) in even_pairs().iter() {
            let coarse = chain_correlator_deviation_on(3, 12, 32, Some(vertex), op_0, op_tau);
            let fine = chain_correlator_deviation_on(3, 12, 64, Some(vertex), op_0, op_tau);
            eprintln!(
                "chain correlator loops, {name}{suffix}, order 3 vs the reference recursion: coarse {coarse:?}, fine {fine:?}",
                suffix = phonon_suffix(Some((0, vertex)))
            );
            for (c, which) in ["gtr", "les", "lmix"].iter().enumerate() {
                assert!(
                    coarse[c] < 1.0e-5,
                    "{which} on 12/32{suffix}, {name}, order 3: {}",
                    coarse[c],
                    suffix = phonon_suffix(Some((0, vertex)))
                );
                assert!(
                    fine[c] < FINE,
                    "{which} on 12/64{suffix}, {name}, order 3: {}",
                    fine[c],
                    suffix = phonon_suffix(Some((0, vertex)))
                );
                assert!(
                    fine[c] * DROP <= coarse[c],
                    "{which}{suffix}, {name}, order 3: {} on 12/64 against {} on 12/32",
                    fine[c],
                    coarse[c],
                    suffix = phonon_suffix(Some((0, vertex)))
                );
            }
        }
    }
}

/// The steps the chain evaluator adds for the correlator loops of
/// several pairs at once (`chain::add_green_tstp_chain_on` on the
/// loops of `skeleton::correlator_k`, wrapped as the loops of the
/// Green's function are): the step of every pair carries the sum of
/// the entries of its own loops alone, the three components stored as
/// the steps of a Green's function are (`ret = gtr + conj(les)`, the
/// lesser component at `(j, tstp)`, the left-mixing one conjugated at
/// `ntau - m`). The orders 1 and 2 of the three even pairs on the grid
/// `12`/`32`, the entries away from the start-up rows and from the
/// short blocks.
#[test]
fn chain_correlator_steps_accumulate_per_pair() {
    use super::arc::WeightCache;
    use super::chain::{GreenLoop, add_green_tstp_chain_on};
    use super::recursion::green_entry;
    use super::skeleton::{correlator_k, correlator_vertex};
    use crate::skeleton::lines as skel_lines;
    let (nt, ntau) = (12usize, 32usize);
    let (h, dtau) = (0.6 / nt as f64, BETA / ntau as f64);
    let fx = setup_at_tau(h, nt, ntau);
    let (n, ntau) = (nt as i64, ntau as i64);
    let pairs = even_pairs();
    let verts: Vec<_> = pairs
        .iter()
        .map(|(_, op_0, op_tau)| correlator_vertex(&fx.hs, op_0, op_tau).unwrap())
        .collect();
    let lines = skel_lines(&fx.pp_ints(), None);
    let mut sks = Vec::new();
    for order in [1usize, 2] {
        sks.extend(correlator_k(&fx.hs, &verts, &lines, order));
    }
    let chains: Vec<_> = sks
        .iter()
        .map(|g| (g.vertex, g.p, g.chain(&fx.pp_g)))
        .collect();
    let loops: Vec<GreenLoop> = sks
        .iter()
        .map(|g| GreenLoop::from_green_k(g, &fx.pp_g))
        .collect();
    let integ = Integrator::new(KT);
    let mut cache = WeightCache::new(h, dtau);
    let mut out: Vec<_> = (0..pairs.len())
        .map(|_| empty_green_step(&fx.contour, n))
        .collect();
    add_green_tstp_chain_on(
        n, &loops, BETA, KT, &integ, &mut cache, 1.0e-12, 64, &mut out, 1,
    );
    let sum = |v: usize, which: &str, q: i64| -> Complex {
        chains
            .iter()
            .filter(|(vertex, _, _)| *vertex == v)
            .map(|(_, p, sk)| green_entry(sk, *p, which, n, q, ntau, h, dtau, &integ))
            .sum()
    };
    let (mut worst, mut scale) = (0.0f64, 0.0f64);
    let mut check = |got: Complex, want: Complex| {
        assert!(
            finite(got) && finite(want),
            "chain correlator steps: a non-finite entry"
        );
        scale = scale.max(want.abs());
        worst = worst.max((got - want).abs());
    };
    for (v, g) in out.iter().enumerate() {
        for j in KT..=n - KT {
            let les = sum(v, "les", j);
            check(g.ret.raw_block_at(n, j)[0], sum(v, "gtr", j) + les.conj());
            check(g.less.raw_block_at(j, n)[0], les);
        }
        for m in KT..=ntau - KT {
            check(
                g.lmix.raw_block_at(0, ntau - m)[0],
                sum(v, "lmix", m).conj(),
            );
        }
    }
    eprintln!(
        "chain correlator steps of {} pairs, the orders 1 and 2 on 12/32: worst deviation {worst:.3e} against a scale of {scale:.3e}",
        pairs.len()
    );
    assert!(
        worst <= 1.0e-11 * scale,
        "the correlator steps of the pairs: worst deviation {worst:.3e} against a scale of {scale:.3e}"
    );
}
