// Project : nQIST (real-time XCA)
// File    : src/xca_rt/tests.rs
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
use crate::nca::Hybridization;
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
) -> crate::nca::BosonBath {
    let mut d0 = crate::boson::green_from_eps_phonon(nt, ntau, beta, h, 1.0);
    crate::boson::scale_phonon(&mut d0, &vec![0.3; nt + 2]);
    crate::boson::scale_boson_propagator(&mut d0, 0.5);
    let mut d0_cc = crate::boson::green_from_eps_phonon(nt, ntau, beta, h, 1.0);
    crate::boson::set_bwd_from_fwd_boson_mat(&mut d0_cc, &d0);
    for t in 0..=nt as i64 {
        crate::boson::set_bwd_from_fwd_boson_tstp(t, &mut d0_cc, &d0);
    }
    crate::nca::BosonBath {
        d0,
        d0_cc,
        blocks: crate::boson::docc_blocks(hs),
    }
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
    crate::nca::accumulate_sigma_tstp(
        n,
        &crate::nca::build_sigma_diagrams(&fx.hs, &pp_ints),
        &fx.pp_g,
        &mut sig_ref,
    );
    crate::nca::add_boson_sigma_tstp(n, &bath, &fx.pp_g, &mut sig_ref);
    let lines = super::skeleton::lines(&pp_ints, Some(&bath));
    for d in &super::skeleton::sigma1(&fx.hs, &lines) {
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
    let channels = crate::oca::channels_with_bath(&pp_ints, Some(&bath));
    let diagrams = crate::oca::build_sigma_diagrams_oca_channels(&fx.hs, &channels);
    let lines = super::skeleton::lines(&pp_ints, Some(&bath));
    let skel = super::skeleton::sigma2(&fx.hs, &lines);
    let mut sig_ref = fx.sigma_buffers();
    let mut sig_x = fx.sigma_buffers();
    for (d, s) in diagrams.iter().zip(&skel) {
        crate::oca::add_sigma_tstp_oca(n, d, &fx.pp_g, BETA, fx.h, KT, &integ, &mut sig_ref);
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
    crate::nca::accumulate_sigma_tstp(
        n,
        &crate::nca::build_sigma_diagrams(&fx.hs, &pp_ints),
        &fx.pp_g,
        &mut sig_ref,
    );
    crate::nca::add_boson_sigma_tstp(n, &bath, &fx.pp_g, &mut sig_ref);
    let lines = super::skeleton::lines(&pp_ints, Some(&bath));
    for d in &super::skeleton::sigma1(&fx.hs, &lines) {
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
    let channels = crate::oca::channels_with_bath(&pp_ints, Some(&bath));
    let diagrams = crate::oca::build_sigma_diagrams_oca_channels(&fx.hs, &channels);
    let lines = super::skeleton::lines(&pp_ints, Some(&bath));
    let skel = super::skeleton::sigma2(&fx.hs, &lines);
    let mut sig_ref = fx.sigma_buffers();
    let mut sig_x = fx.sigma_buffers();
    for (d, s) in diagrams.iter().zip(&skel) {
        crate::oca::add_sigma_tstp_oca(n, d, &fx.pp_g, BETA2, fx.h, KT2, &integ, &mut sig_ref);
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
fn verts_up(hs: &crate::hilbert::HilbertSpace, norb: usize) -> Vec<crate::nca::GfVertex> {
    (0..norb)
        .map(|orb| crate::nca::GfVertex {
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
    verts: &[crate::nca::GfVertex],
    pp_ints: &[Hybridization],
    bath: Option<&crate::nca::BosonBath>,
    beta: f64,
    h: f64,
    kt: i64,
    max_rank: usize,
) -> f64 {
    let integ = Integrator::new(kt);
    let channels = crate::oca::channels_with_bath(pp_ints, bath);
    let diagrams = crate::oca::build_gf_diagrams_oca_channels(hs, verts, &channels);
    let lines = super::skeleton::lines(pp_ints, bath);
    let skel = super::skeleton::green2(hs, verts, &lines);
    assert_eq!(diagrams.len(), skel.len(), "skeleton count");
    let (mut want, mut got) = (empty_green_step(c, n), empty_green_step(c, n));
    for (d, s) in diagrams.iter().zip(&skel) {
        crate::oca::add_gf_tstp_oca(n, d, pp_g, beta, h, kt, &integ, &mut want);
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
    let want = crate::nca::gf_tstp(&fx.contour, n, &fx.hs, &fx.pp_g, &verts);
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
    let want = crate::nca::gf_tstp(&contour, n, &fx.hs, &fx.pp_g, &verts);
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
    let diagrams = crate::nca::build_sigma_diagrams(&fx.hs, &pp_ints);
    let skel = super::skeleton::sigma1(&fx.hs, &super::skeleton::lines(&pp_ints, None));
    let mut sig_ref = fx.sigma_buffers();
    let mut sig_x = fx.sigma_buffers();
    crate::nca::accumulate_sigma_tstp(n, &diagrams, &fx.pp_g, &mut sig_ref);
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
    let diagrams = crate::nca::build_sigma_diagrams(&fx.hs, &pp_ints);
    let skel = super::skeleton::sigma1(&fx.hs, &super::skeleton::lines(&pp_ints, None));
    let mut sig_ref = fx.sigma_buffers();
    let mut sig_x = fx.sigma_buffers();
    crate::nca::accumulate_sigma_tstp(n, &diagrams, &fx.pp_g, &mut sig_ref);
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
    let diagrams = crate::oca::build_sigma_diagrams_oca(&fx.hs, &pp_ints);
    let skel = super::skeleton::sigma2(&fx.hs, &super::skeleton::lines(&pp_ints, None));
    let mut sig_ref = fx.sigma_buffers();
    let mut sig_x = fx.sigma_buffers();
    for (d, s) in diagrams.iter().zip(&skel) {
        crate::oca::add_sigma_tstp_oca(n, d, &fx.pp_g, BETA, fx.h, KT, &integ, &mut sig_ref);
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
    let diagrams = crate::oca::build_sigma_diagrams_oca(&fx.hs, &pp_ints);
    let skel = super::skeleton::sigma2(&fx.hs, &super::skeleton::lines(&pp_ints, None));
    let mut sig_ref = fx.sigma_buffers();
    let mut sig_x = fx.sigma_buffers();
    for (d, s) in diagrams.iter().zip(&skel) {
        crate::oca::add_sigma_tstp_oca(n, d, &fx.pp_g, BETA, fx.h, KT, &integ, &mut sig_ref);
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
    let diagrams = crate::nca::build_sigma_diagrams(&fx.hs, &pp_ints);
    let skel = super::skeleton::sigma1(&fx.hs, &super::skeleton::lines(&pp_ints, None));
    let mut sig_ref = fx.sigma_buffers();
    let mut sig_x = fx.sigma_buffers();
    crate::nca::accumulate_sigma_tstp(n, &diagrams, &fx.pp_g, &mut sig_ref);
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
    let channels = crate::oca::channels_with_bath(&pp_ints, None);
    let diagrams = crate::oca::build_sigma_diagrams_oca_channels(&fx.hs, &channels);
    let skel = super::skeleton::sigma2(&fx.hs, &super::skeleton::lines(&pp_ints, None));
    let mut sig_ref = fx.sigma_buffers();
    let mut sig_x = fx.sigma_buffers();
    for (d, s) in diagrams.iter().zip(&skel) {
        crate::oca::add_sigma_tstp_oca(n, d, &fx.pp_g, BETA2, fx.h, KT2, &integ, &mut sig_ref);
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
    let case = include_str!("../../data/ppsc/quench_u35/case.toml");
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
    let case = include_str!("../../data/ppsc/quench_u35/case.toml");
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
/// Every vertex is integrated with the same nested sub-interval rule
/// on both sides, but the recursion always nests from the base
/// outwards while each reference family nests in the order of its own
/// loops: `ret` has the recursion's nesting and agrees to round-off,
/// the other families only up to the start-up error of the rule. The
/// gate is therefore one of convergence: away from the start-up rows
/// the deviation of every family must stay below `FINE` on the fine
/// grid and, unless it is already at round-off there, fall by at
/// least `DROP` when both steps are halved (a wrong read or phase
/// would not converge). Inside the start-up rows
/// the families use their own warm-up stencils and nothing is
/// asserted.
#[test]
fn recursion_m2_reproduces_the_order2_families() {
    use super::eval2::{
        add_sigma_tstp_xca2_lines, FAM_LES1, FAM_LES2, FAM_LES3, FAM_LES4, FAM_LES5, FAM_LES6,
        FAM_RET1, FAM_VT1, FAM_VT2, FAM_VT3,
    };
    use super::recursion::{entry_cuts, CutValue, RefSkeleton};
    const FAR_RET: f64 = 1.0e-12;
    const FINE: f64 = 1.0e-6;
    const DROP: f64 = 16.0;
    // a family already at round-off on the fine grid (its two
    // integrals run over complete intervals, where the nesting does
    // not matter) has no drop to show
    const ROUND: f64 = 1.0e-13;

    fn pick(cuts: &[CutValue], cut: [usize; 3]) -> Complex {
        cuts.iter()
            .filter(|c| c.cut == cut)
            .fold(Complex::ZERO, |a, c| a + c.value)
    }

    // (family bit, component, block counts of its cut; the ret arc has
    // one block, so both vertices count in its first slot)
    let fams: [(u32, &str, [usize; 3]); 10] = [
        (FAM_RET1, "ret", [2, 0, 0]),
        (FAM_VT1, "lmix", [2, 0, 0]),
        (FAM_LES1, "les", [2, 0, 0]),
        (FAM_VT2, "lmix", [1, 1, 0]),
        (FAM_LES2, "les", [1, 1, 0]),
        (FAM_VT3, "lmix", [0, 2, 0]),
        (FAM_LES3, "les", [1, 0, 1]),
        (FAM_LES4, "les", [0, 2, 0]),
        (FAM_LES5, "les", [0, 0, 2]),
        (FAM_LES6, "les", [0, 1, 1]),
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
        let lines = super::skeleton::lines(&fx.pp_ints(), None);
        let sks = super::skeleton::sigma2(&fx.hs, &lines);
        assert!(!sks.is_empty());
        for d in &sks {
            let r = RefSkeleton {
                gs: vec![&fx.pp_g[d.sc], &fx.pp_g[d.sb], &fx.pp_g[d.sa]],
                lines: vec![(0, 2, d.lam2), (1, 3, d.lam1)],
                ops: vec![
                    d.op4.get(0, 0),
                    d.op3.get(0, 0),
                    d.op2.get(0, 0),
                    d.op1.get(0, 0),
                ],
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
                for (fi, &(fam, which, cut)) in fams.iter().enumerate() {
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
    for (fi, &(fam, which, _)) in fams.iter().enumerate() {
        let (coarse, fine) = (dev[fi][0], dev[fi][1]);
        eprintln!(
            "recursion m=2 {which} fam {fam:#x}: far coarse {coarse:.3e}, fine {fine:.3e}, drop {:.1}",
            coarse / fine.max(1.0e-300)
        );
        if fam == FAM_RET1 {
            assert!(fine < FAR_RET, "{which}: fine {fine:.3e}");
        } else {
            assert!(fine < FINE, "{which}: fine {fine:.3e}");
            assert!(
                fine < ROUND || coarse >= DROP * fine,
                "{which}: coarse {coarse:.3e}, fine {fine:.3e}"
            );
        }
    }
}

/// Temporary probe of the fully imaginary lmix family against the
/// recursion, entry by entry.
#[test]
fn dbg_vt3_scan() {
    use super::eval2::{add_sigma_tstp_xca2_lines, FAM_VT3};
    use super::recursion::{entry_cuts, RefSkeleton};
    let (nt, ntau) = (24usize, 64usize);
    let h = 0.6 / nt as f64;
    let fx = setup_at_tau(h, nt, ntau);
    let integ = Integrator::new(KT);
    let ntau = ntau as i64;
    let dtau = BETA / ntau as f64;
    let lines = super::skeleton::lines(&fx.pp_ints(), None);
    let sks = super::skeleton::sigma2(&fx.hs, &lines);
    let d = &sks[0];
    let r = RefSkeleton {
        gs: vec![&fx.pp_g[d.sc], &fx.pp_g[d.sb], &fx.pp_g[d.sa]],
        lines: vec![(0, 2, d.lam2), (1, 3, d.lam1)],
        ops: vec![
            d.op4.get(0, 0),
            d.op3.get(0, 0),
            d.op2.get(0, 0),
            d.op1.get(0, 0),
        ],
        phase: d.prefactor,
    };
    let n = nt as i64;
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
        FAM_VT3,
    );
    for mm in 0..=ntau {
        let m = ntau - mm;
        let a = buf[d.out].lmix.raw_block_at(n, mm)[0];
        let cuts = entry_cuts(&r, "lmix", n, m, ntau, h, dtau, d.sig, &integ);
        let b: Complex = cuts
            .iter()
            .filter(|c| c.cut == [0, 2, 0])
            .map(|c| c.value)
            .sum();
        eprintln!(
            "vt3 n {n} m {m}: eval2 {a}, recursion {b}, rel {}",
            (a - b).abs() / a.abs().max(1.0e-300)
        );
    }
}
