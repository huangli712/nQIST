#!/usr/bin/env python
"""Generate reference data for the nQIST DLR-XCA port from TRIQS/xca (v0.1.0, commit 35b0c59, TRIQS 4.0.2, cppdlr 1.3.0).

Usage (in a Python environment where TRIQS 4.0.x, triqs_xca and pyed can be imported; the data in data/triqs_xca
came from TRIQS 4.0.2, cppdlr 1.3.0 and TRIQS/xca 35b0c59 built from source):
    python -u gen_refs.py dlr                                             # DLR primitives (conventions + test functions)
    python -u gen_refs.py dimer  BETA MAXORDER [BARE_MAX] [OUT]           # paper V.1 spinless dimer (ED reference)
    python -u gen_refs.py eg_disc BETA MAXORDER [BARE_MAX] [OUT]          # paper V.2 two-band e_g, discrete bath (ED reference)
    python -u gen_refs.py eg_metal BETA MAXORDER [BARE_MAX] [OUT] [TOL]    # paper V.2 two-band e_g, metallic bath (no ED; TOL = ppgf tolerance, default 1e-4)
    python -u gen_refs.py dmft1 BETA MAXORDER [DMFT_TOL] [OUT]           # single-band Hubbard U = 6, Bethe lattice, DMFT loop (no ED)
    python -u gen_refs.py dmft2 BETA MAXORDER [DMFT_TOL] [OUT]           # two-band Kanamori U = 3, J_H = 0.4, Bethe lattice, DMFT loop (no ED)
    python -u gen_refs.py compress [OUT] [SRC]                          # hybridization compression benchmarks (adapol)
    python -u gen_refs.py hubbard BETA MAXORDER [OUT]                    # Hubbard atom (U = 4, half filling) with two bath levels +-1 (ED reference), 'classic' solutions
    python -u gen_refs.py triangle BETA MAXORDER [BARE_MAX] [OUT]        # three-orbital ring with flux and complex hybridization (ED reference): the complex-H_loc case
    python -u gen_refs.py corr hubbard BETA MAXORDER [OUT]              # one-time correlators <T S_z S_z>, <T S_z S_+>, ... of the Hubbard atom: bare per topology, self-consistent, ED
    python -u gen_refs.py norm WHICH BETA MAXORDER [OUT]                 # the other normalization schemes of a dimer|hubbard case -> norm/<scheme>/m<M>
For every case: self-consistent solutions for orders 1..MAXORDER (each started from the atomic ppgf), bare (fixed G0) evaluation
up to BARE_MAX, values on the DLR nodes and on a dense equidistant grid, per-topology raw evaluator output, case.json.

Output: text arrays (first axis = time node index, remaining axes flattened row-major, '%.17e').
A complex-valued array is written as <name>.txt (real part) plus <name>.im.txt (imaginary part, only if not negligible).

MODELS (the Hamiltonians are the definitions; all from arXiv:2503.19727):
  dimer (V.1, eq. 33):  H_dimer = -v(c0^+ c1 + h.c.) + U n0 n1,  H_bath = -t_b sum_k (b^+_{0k} b_{1k} + h.c.),
                       H_coupling = -t sum_{l,k} (c^+_l b_{lk} + h.c.);  t = 1, t_b = 1.5t, v = 1.5t, U = 4t.
                       Delta(i nu) = V^+ (i nu - H_b)^-1 V = 2 t^2 (i nu I + t_b sigma_x)^-1  (off-diagonal element POSITIVE in tau).
                       NOTE the paper displays 2 t^2 (i nu I - H0)^-1 with H0 = +t_b sigma_x: that is the sigma_z conjugate of the
                       Hamiltonian's hybridization and is a different physical model (with the displayed sign TRIQS/xca does not
                       converge to the ED of the paper's Hamiltonian; with the consistent sign it converges by ~5x per order).
  e_g (V.2, eq. 34):    Kanamori H_loc (U, U' = U - 2 J_H, spin-flip + pair-hopping J_H), mu = (3U - 5 J_H)/2 - 1.5,
                       rho_{kl}(w) = (delta_kl + s (1 - delta_kl)) t^2 J(w), spin-degenerate, Delta(i nu) = int dw rho(w)/(i nu - w).
       eg_disc:         J(w) = delta(w + 2.3t) + delta(w - 2.3t), U = 2.0, J_H = 0.2, s = 0.5, Lambda = 10 beta, eps = 1e-10, tol = 1e-6
       eg_metal:        J(w) = 2/(pi D^2) sqrt(D^2 - w^2), D = 2t, s = 1, Lambda = 10 beta, eps = 1e-6, tol = 1e-4 (default; argument TOL)
"""

import contextlib
import io
import json
import sys
import time
from pathlib import Path

import numpy as np
from pyed.TriqsExactDiagonalization import TriqsExactDiagonalization
from triqs.operators import c, c_dag, n
from triqs.operators.util import h_int_kanamori

from triqs_xca.block_sparse_solver import BlockSparseSolver
from triqs_xca.diag import all_connected_pairings
from triqs_xca.pycppdlr import ImTimeOps, build_dlr_rf

TRIQS_XCA_COMMIT = "35b0c59"
N_DENSE = 2000  # dense output grid: N_DENSE + 1 equidistant points in [0, beta]
IMAG_TOL = 1e-13
SX = np.array([[0.0, 1.0], [1.0, 0.0]])


# ----------------------------------------------------------------------------- I/O helpers

def write_arr(path, a):
    """Write an array as text: one row per first-axis index, remaining axes flattened row-major. Returns 'real'/'complex'."""
    a = np.asarray(a)
    path = Path(path)
    if np.iscomplexobj(a):
        re, im = a.real, a.imag
        scale = max(float(np.abs(re).max()), 1e-300)
        np.savetxt(path, re.reshape(len(re), -1), fmt="%.17e")
        if float(np.abs(im).max()) > IMAG_TOL * scale:
            np.savetxt(path.with_name(path.stem + ".im" + path.suffix), im.reshape(len(im), -1), fmt="%.17e")
            return "complex"
        return "real"
    np.savetxt(path, a.reshape(len(a), -1), fmt="%.17e")
    return "real"


def write_json(path, d):
    def conv(x):
        if isinstance(x, (np.floating, np.integer, np.bool_)):
            return x.item()
        if isinstance(x, (complex, np.complexfloating)):
            return {"re": float(np.real(x)), "im": float(np.imag(x))}
        if isinstance(x, np.ndarray):
            return x.tolist()
        raise TypeError(type(x).__name__)
    Path(path).write_text(json.dumps(d, indent=1, default=conv) + "\n")


def write_summary(out, summary):
    """`key value` lines, the layout of the summary.txt files of the committed references."""
    out.mkdir(parents=True, exist_ok=True)
    (out / "summary.txt").write_text("".join(f"{k} {v!r}\n" for k, v in summary.items()))


def fock_assemble(ad, gf, N):
    """Full-Fock-space data (r, N, N) of a ppgf-space BlockGf (G0/G/Sigma, indexed by AtomDiag subspace). TRIQS/xca keeps these in
    the Fock basis restricted to each subspace; block b is placed at that subspace's Fock states (no unitary involved)."""
    idx = list(gf.indices)
    out = np.zeros((gf[idx[0]].data.shape[0], N, N), dtype=complex)
    for b in idx:
        fs = np.array(ad.fock_states[int(b)])
        out[:, fs[:, None], fs[None, :]] = gf[b].data
    return out


def maxabs(a):
    a = np.asarray(a)
    return float(np.abs(a).max()) if a.size else 0.0


def exact_greens_function(ed, fops, n_up_op, n_dn_op, beta, tau, pairs, chunk=48):
    """Exact G_ab(tau) = -<T c_a(tau) c_b^+> = -(1/Z) sum_{ij} e^{-beta E_i} e^{tau (E_i - E_j)} <i|c_a|j><j|c_b^+|i>, 0 <= tau <= beta,
    evaluated block-wise in the conserved (N_up, N_down) sectors.
    `ed`: pyed TriqsExactDiagonalization of the FULL Hamiltonian (its operator matrices fix the Fock-space conventions);
    `fops`: impurity annihilation operators (a, b index into fops); `n_up_op`, `n_dn_op`: total number operators of ALL modes
    (they are diagonal in pyed's occupation-number basis, which is how the sectors are identified).
    Returns an array of shape (len(tau), len(pairs))."""
    rep = ed.rep
    H = np.asarray(ed.ed.H.todense())
    nup = np.rint(np.real(np.diag(np.asarray(rep.sparse_matrix(n_up_op).todense())))).astype(int)
    ndn = np.rint(np.real(np.diag(np.asarray(rep.sparse_matrix(n_dn_op).todense())))).astype(int)
    c_mats = [np.asarray(rep.sparse_matrix(op).todense()) for op in fops]
    keys = sorted(set(zip(nup.tolist(), ndn.tolist())))
    basis = {k: np.where((nup == k[0]) & (ndn == k[1]))[0] for k in keys}
    evals, evecs = {}, {}
    for k in keys:
        idx = basis[k]
        evals[k], evecs[k] = np.linalg.eigh(H[np.ix_(idx, idx)])
    e0 = min(w.min() for w in evals.values())
    Z = sum(np.exp(-beta * (evals[k] - e0)).sum() for k in keys)
    # complex for a complex-valued H (the imaginary part is zero for the real cases)
    out = np.zeros((len(tau), len(pairs)), dtype=complex)
    for pi, (a, b) in enumerate(pairs):
        acc = np.zeros(len(tau), dtype=complex)
        for kj in keys:
            # c_a maps sector (nu, nd) onto (nu - 1, nd) or (nu, nd - 1); i is the sector after annihilation
            for dk in ((-1, 0), (0, -1)):
                ki = (kj[0] + dk[0], kj[1] + dk[1])
                if ki not in basis:
                    continue
                rows, cols = basis[ki], basis[kj]
                Ai = evecs[ki].conj().T @ c_mats[a][np.ix_(rows, cols)] @ evecs[kj]      # <i| c_a | j>
                Bi = evecs[ki].conj().T @ c_mats[b][np.ix_(rows, cols)] @ evecs[kj]      # <i| c_b | j>
                if not Ai.any() or not Bi.any():
                    continue
                W = Ai * np.conj(Bi) * np.exp(-beta * (evals[ki] - e0))[:, None]         # <i|c_a|j><j|c_b^+|i> e^{-beta E_i}
                dE = (evals[ki] - e0)[:, None] - (evals[kj] - e0)[None, :]
                for j0 in range(0, W.shape[1], chunk):
                    sl = slice(j0, j0 + chunk)
                    acc -= np.exp(np.outer(tau, dE[:, sl].ravel())) @ W[:, sl].ravel()
        out[:, pi] = acc / Z
    return out


# ----------------------------------------------------------------------------- DLR primitives

class Dlr:
    """cppdlr ImTimeOps wrapper (conventions verified 2026-11-28, recorded in the case.json of `gen_refs.py dlr`)."""

    def __init__(self, beta, lamb, eps):
        self.beta, self.lamb, self.eps = beta, lamb, eps
        self.rf = build_dlr_rf(lamb, eps, False)
        self.ito = ImTimeOps(lamb, self.rf, symmetrize=False)
        self.x_raw = np.array([float(x) for x in self.ito.get_itnodes()])
        self.x = np.where(self.x_raw < 0, self.x_raw + 1.0, self.x_raw)      # tau = x * beta, ascending
        self.tau = self.x * beta
        self.w_scaled = np.array([float(w) for w in self.ito.get_rfnodes()])
        self.poles = self.w_scaled / beta                                       # physical frequencies
        self.r = len(self.tau)
        self.cf2it = np.array(self.ito.get_cf2it())
        self.ipmat = np.array(self.ito.get_ipmat())
        self.it2cf_lu = np.array(self.ito.get_it2cf_lu())
        self.it2cf_piv = np.array(self.ito.get_it2cf_piv())

    def K(self, tau, w):
        """Lehmann / DLR kernel K(tau, w) = -exp(-w tau)/(1 + exp(-beta w))."""
        tau = np.atleast_1d(np.asarray(tau, float))
        w = np.asarray(w, float)
        return -np.exp(-np.outer(tau, w)) / (1 + np.exp(-self.beta * w))[None, :]

    def vals2coefs(self, vals):
        return self.ito.vals2coefs(np.asarray(vals, dtype=complex))

    def coefs2eval(self, cf, tau):
        return np.array([self.ito.coefs2eval(cf, float(t) / self.beta) for t in np.atleast_1d(tau)])

    def convolve(self, fc, gc):
        """Time-ordered convolution int_0^tau f(tau - t') g(t') dt': coefficients in, VALUES on the nodes out."""
        return self.ito.convolve(self.beta, fc, gc, True)

    def reflect(self, vals):
        return np.array(self.ito.reflect(np.asarray(vals, dtype=complex)))


def gen_dlr(out):
    for beta, lamb, eps in [(2.0, 40.0, 1e-10), (16.0, 320.0, 1e-10), (8.0, 80.0, 1e-6), (10.0, 60.0, 1e-10)]:
        d = Dlr(beta, lamb, eps)
        base = out / "dlr" / f"beta{beta:g}_lamb{lamb:g}_eps{eps:g}"
        base.mkdir(parents=True, exist_ok=True)
        r = d.r
        write_arr(base / "itnodes_raw.txt", d.x_raw)
        write_arr(base / "itnodes.txt", d.x)
        write_arr(base / "rfnodes.txt", d.w_scaled)
        write_arr(base / "tau.txt", d.tau)
        write_arr(base / "poles.txt", d.poles)
        write_arr(base / "cf2it.txt", d.cf2it)
        write_arr(base / "ipmat.txt", d.ipmat)
        write_arr(base / "it2cf_lu.txt", d.it2cf_lu)
        write_arr(base / "it2cf_piv.txt", d.it2cf_piv)
        rng = np.random.default_rng(20261128)
        k0 = r // 3                                         # f1: single pole at a node frequency
        ks = [r // 5, r // 2, 4 * r // 5]                    # f2: three poles with fixed random weights
        wts = rng.normal(size=3)
        f1 = d.K(d.tau, d.poles[[k0]])[:, 0]
        f2 = d.K(d.tau, d.poles[ks]) @ wts
        c1 = d.vals2coefs(f1.reshape(r, 1, 1))
        c2 = d.vals2coefs(f2.reshape(r, 1, 1))
        tau_dense = np.linspace(0.0, beta, N_DENSE + 1)
        f2_dense = d.coefs2eval(c2, tau_dense)[:, 0, 0]
        f2_refl = d.reflect(f2.reshape(r, 1, 1))[:, 0, 0]
        conv = d.convolve(c1, c2)[:, 0, 0]
        write_arr(base / "f1_nodes.txt", f1)
        write_arr(base / "f2_nodes.txt", f2)
        write_arr(base / "f1_coefs.txt", c1[:, 0, 0])
        write_arr(base / "f2_coefs.txt", c2[:, 0, 0])
        write_arr(base / "tau_dense.txt", tau_dense)
        write_arr(base / "f2_dense.txt", f2_dense)
        write_arr(base / "f2_reflect_nodes.txt", f2_refl)
        write_arr(base / "conv_f1_f2_nodes.txt", conv)
        # ---- independent checks against direct formulas / quadrature
        e_f1 = maxabs(d.coefs2eval(c1, d.tau)[:, 0, 0] - f1) / maxabs(f1)
        e_f2 = maxabs(d.coefs2eval(c2, d.tau)[:, 0, 0] - f2) / maxabs(f2)
        e_c2v = maxabs(np.array(d.ito.coefs2vals(c2))[:, 0, 0] - f2) / maxabs(f2)       # coefs2vals == cf2it @ coefs
        e_lu = maxabs(np.array(d.ito.coefs2vals(d.vals2coefs(f2.reshape(r, 1, 1))))[:, 0, 0] - f2) / maxabs(f2)
        e_dense = maxabs(f2_dense - d.K(tau_dense, d.poles[ks]) @ wts) / maxabs(f2_dense)
        e_refl = maxabs(f2_refl - d.K(beta - d.tau, d.poles[ks]) @ wts) / maxabs(f2)
        # analytic time-ordered convolution of kernel functions:
        #   (Ka * Kb)(tau) = [K~(tau,a) - K~(tau,b)] / (a - b) / ((1+e^{-beta a})(1+e^{-beta b})),  K~(tau,w) = -exp(-w tau)
        #   degenerate a = b: tau * exp(-a tau) / (1 + e^{-beta a})^2
        a = d.poles[k0]
        Kt = lambda w: -np.exp(-w * d.tau)
        conv_exact = np.zeros(r)
        for b_, wt in zip(d.poles[ks], wts):
            fa, fb = 1 + np.exp(-beta * a), 1 + np.exp(-beta * b_)
            conv_exact += wt * ((d.tau * np.exp(-a * d.tau) / fa**2) if a == b_ else ((Kt(a) - Kt(b_)) / (a - b_) / (fa * fb)))
        e_conv = maxabs(conv - conv_exact) / maxabs(conv_exact)
        write_arr(base / "conv_f1_f2_nodes_exact.txt", conv_exact)
        ip = lambda cA, cB: float(beta * np.real(np.conj(cA) @ d.ipmat @ cB))     # ipmat acts on COEFFICIENT vectors
        f1_dense, f2_exact_dense = d.K(tau_dense, d.poles[[k0]])[:, 0], d.K(tau_dense, d.poles[ks]) @ wts
        ip_trap = lambda a_, b_: float(np.trapezoid(a_ * b_, tau_dense))
        ip_res = {"<f1|f1>": ip(c1[:, 0, 0], c1[:, 0, 0]), "<f1|f2>": ip(c1[:, 0, 0], c2[:, 0, 0]), "<f2|f2>": ip(c2[:, 0, 0], c2[:, 0, 0])}
        ip_trap_res = {"<f1|f1>": ip_trap(f1_dense, f1_dense), "<f1|f2>": ip_trap(f1_dense, f2_exact_dense), "<f2|f2>": ip_trap(f2_exact_dense, f2_exact_dense)}
        e_ip = max(abs(ip_res[k] - ip_trap_res[k]) / abs(ip_trap_res[k]) for k in ip_res)
        info = {
            "generator": "gen_refs.py dlr", "triqs_xca_commit": TRIQS_XCA_COMMIT, "cppdlr": "1.3.0 (conda-forge, with TRIQS 4.0.2)",
            "beta": beta, "lambda": lamb, "eps": eps, "r": r,
            "conventions": {
                "itnodes_raw": "reduced times x in [-1/2, 1/2] as returned by ImTimeOps.get_itnodes()",
                "tau": "tau = (x_raw mod 1) * beta (negative x_raw is mapped to x_raw + 1); the node order is tau ascending",
                "poles": "physical DLR frequencies w_k = rfnodes_k / beta (rfnodes are the frequencies scaled by beta)",
                "basis": "f(tau) = sum_k g_k phi_k(tau/beta), phi_k(x) = -exp(-rfnodes_k x)/(1 + exp(-rfnodes_k)), x = tau/beta in [0,1]",
                "cf2it": "(r x r) matrix, cf2it[i, k] = phi_k(tau_i); cond ~ 4e10, so compare function values, never coefficients",
                "it2cf_lu / it2cf_piv": "LU factors (cppdlr/nda getrf convention) of cf2it, used by vals2coefs",
                "f1_coefs/f2_coefs": "coefficients obtained from the node values with ImTimeOps.vals2coefs (they solve cf2it g = f)",
                "ipmat": "int_0^beta f(tau) g(tau) dtau = beta * Re(sum_ij conj(g_hat_i) ipmat[i, j] f_hat_j) with the DLR COEFFICIENT "
                         "vectors f_hat, g_hat (NOT the node values)",
                "reflect": "f(beta - tau) with no fermionic sign",
                "conv_f1_f2_nodes": "VALUES on the nodes of the time-ordered convolution h(tau) = int_0^tau f1(tau - t') f2(t') dt', "
                                    "as returned by ImTimeOps.convolve(beta, c1, c2, time_order=True) (input: coefficients)",
                "conv_f1_f2_nodes_exact": "the same convolution from the closed form for kernel functions (independent check)",
            },
            "test_functions": {
                "f1": f"single pole: f1(tau) = K(tau, poles[{k0}]), K(tau, w) = -exp(-w tau)/(1 + exp(-beta w))",
                "f2": {"poles": [float(d.poles[k]) for k in ks], "weights": [float(x) for x in wts]},
            },
            "checks": {
                "nodes_roundtrip_rel": {"f1": e_f1, "f2": e_f2, "f2_via_coefs2vals": e_c2v, "f2_via_vals2coefs_then_coefs2vals": e_lu},
                "dense_evaluation_vs_formula_rel": e_dense,
                "reflect_vs_formula_rel": e_refl, "convolve_vs_analytic_rel": e_conv,
                "inner_products_ipmat_on_coefs": ip_res, "inner_products_trapezoid_informational": ip_trap_res,
                "inner_products_ipmat_vs_trapezoid_rel": e_ip,
                "cond_cf2it": float(np.linalg.cond(d.cf2it)),
            },
        }
        write_json(base / "case.json", info)
        print(f"[dlr] beta={beta:g} lamb={lamb:g} eps={eps:g}: r={r}, roundtrip {e_f1:.1e}/{e_f2:.1e}, dense {e_dense:.1e}, "
              f"reflect {e_refl:.1e}, conv(analytic) {e_conv:.1e}, ip {e_ip:.1e}", flush=True)


# ----------------------------------------------------------------------------- generic XCA case driver

def per_order(S, base, label, G, up_to, topologies, sign_checks, timings, beta, N):
    """Cumulative/incremental Sigma[G] and G[G] for orders 1..up_to; raw per-topology evaluator output; sign-identity checks."""
    res = {}
    prev_s = prev_g = None
    raw_all = []
    for m in range(1, up_to + 1):
        t1 = time.time()
        s_cum = fock_assemble(S.atom_diag, S.eval_pseudo_particle_self_energy(G, m), N)
        timings[f"{label}_order{m}_sigma_cumulative"] = time.time() - t1
        t1 = time.time()
        g_cum = np.array(S.eval_single_particle_greens_function(G, max_order=m).data)
        timings[f"{label}_order{m}_g_cumulative"] = time.time() - t1
        inc_s = s_cum if prev_s is None else s_cum - prev_s
        inc_g = g_cum if prev_g is None else g_cum - prev_g
        prev_s, prev_g = s_cum, g_cum
        tot_s, tot_g = np.zeros_like(s_cum), np.zeros_like(g_cum)
        for ti, (sgn, topo) in enumerate(all_connected_pairings(m)):
            raw_s = fock_assemble(S.atom_diag, S.d.compute_self_energy(G, np.array(topo, dtype=np.int32)), N)
            raw_g = np.array(S.d.compute_single_ptcle_gf(G, np.array(topo, dtype=np.int32)))
            tot_s += -sgn * raw_s
            tot_g += (-1) ** m * sgn * raw_g
            raw_all.append((m, ti, raw_s, raw_g))
            topologies.append({"where": label, "order": m, "index": ti, "sign": int(sgn), "pairing": [list(map(int, p)) for p in topo],
                               "sigma_prefactor": -int(sgn), "g_prefactor": ((-1) ** m) * int(sgn)})
        # NOTE: at large beta the order-m increment of G can be ~1e-9, so the difference of the two cumulative library
        # results carries relative round-off of ~1e-7; this is not a discrepancy of the sign identity.
        sign_checks[f"{label}_order{m}"] = {"sigma_rel": maxabs(inc_s - tot_s) / maxabs(tot_s), "g_rel": maxabs(inc_g - tot_g) / maxabs(tot_g),
                                            "max_abs_sigma_increment": maxabs(inc_s), "max_abs_g_increment": maxabs(inc_g)}
        res[m] = {"sig_cum": s_cum, "sig_inc": inc_s, "g_cum": g_cum, "g_inc": inc_g}
        print(f"[{base.parent.name}/{base.name}] {label} order {m} done: sigma cum {timings[f'{label}_order{m}_sigma_cumulative']:.1f}s, "
              f"g cum {timings[f'{label}_order{m}_g_cumulative']:.1f}s, |inc sigma| {maxabs(inc_s):.2e}, |inc g| {maxabs(inc_g):.2e}, "
              f"sign checks {sign_checks[f'{label}_order{m}']['sigma_rel']:.1e}/{sign_checks[f'{label}_order{m}']['g_rel']:.1e}", flush=True)
    (base / label).mkdir(parents=True, exist_ok=True)
    for m, ti, raw_s, raw_g in raw_all:
        write_arr(base / label / f"sigma_m{m}_topo{ti}_raw.txt", raw_s)
        write_arr(base / label / f"g_m{m}_topo{ti}_raw.txt", raw_g)
    for m, arrs in res.items():
        for k, a in arrs.items():
            write_arr(base / label / f"{k}_m{m}.txt", a)
    return res


def gen_case(out, name, *, H_loc, fops, gf_struct, block, flavor_labels, beta, lamb, eps, tol, max_order, bare_max,
             set_delta, model_text, parameters, ed=None, observables=None, conserved_operators=(), density_ops=None):
    """Run one XCA reference case. set_delta(S, d) assigns the hybridization to the solver S (node values on S.Delta_tau[block]
    and, for exact pole representations, S.fit_hybridization) and returns an info dict. ed(tau_dense) -> (g_ed, info) or None.
    density_ops: one number operator per flavor (exported as per-flavor densities)."""
    base = out / name.split("/")[0] / name.split("/")[1]
    base.mkdir(parents=True, exist_ok=True)
    tau_dense = np.linspace(0.0, beta, N_DENSE + 1)
    t_start = time.time()
    timings = {}
    g_ed, ed_info = (None, None)
    if ed is not None:
        g_ed, ed_info = ed(tau_dense)
        (base / "ed").mkdir(exist_ok=True)
        write_arr(base / "ed" / "G_tau_dense.txt", g_ed)
        timings["ed"] = time.time() - t_start

    S = BlockSparseSolver(H_loc=H_loc, beta=beta, w_max=lamb / beta, eps=eps, gf_struct=gf_struct, conserved_operators=list(conserved_operators), verbose=False)
    d = Dlr(beta, lamb, eps)
    mesh = np.array([float(x) for x in S.mesh_tau])
    assert len(mesh) == d.r and maxabs(mesh - d.tau) < 1e-13 * beta, "solver mesh differs from the wrapped ImTimeOps nodes"
    delta_info = set_delta(S, d)
    if "poles" in delta_info:
        S.init_diagram_evaluator()
    else:
        # compressed representation (TRIQS/xca default path): fit once, export what the evaluator uses, init the evaluator
        S.fit_hybridization(tol=0.1 * tol, compression=True, verbose=False)
        S.init_diagram_evaluator()
        write_arr(base / "hyb_poles.txt", np.array(S.hyb.poles))
        write_arr(base / "hyb_coefs.txt", np.array(S.hyb.coefficients))
        delta_info.update({"fitted_n_poles": int(len(S.hyb.poles)), "fit_error": (None if S.hyb.fit_error is None else float(S.hyb.fit_error)),
                           "fit_tol": (None if S.hyb.tol is None else float(S.hyb.tol)), "compression": bool(S.hyb.compression)})
    ed_loc = TriqsExactDiagonalization(H_loc, fops, beta)
    H_mat = np.array(ed_loc.rep.sparse_matrix(H_loc).todense())
    c_mats = [np.array(ed_loc.rep.sparse_matrix(op).todense()) for op in fops]
    n_fl = len(fops)
    N = 2 ** n_fl
    ad = S.atom_diag
    G0 = fock_assemble(ad, S.G0, N)
    # G0 must be -exp(-(H - E0 - eta0) tau) in the exported Fock basis (checks that H_loc, the fundamental operators and
    # the ppgf-space arrays all use one and the same Fock basis)
    w_H, V_H = np.linalg.eigh(H_mat)
    k_chk = len(mesh) // 2
    g0_lehmann = -(V_H * np.exp(-(w_H - w_H.min() - S.eta0) * mesh[k_chk])[None, :]) @ V_H.conj().T
    e_g0 = maxabs(G0[k_chk] - g0_lehmann)
    assert e_g0 < 1e-12 * maxabs(G0), ("G0 is not -exp(-(H - E0 - eta0) tau) in the exported Fock basis", e_g0)
    write_arr(base / "H_loc.txt", H_mat)
    for a in range(n_fl):
        write_arr(base / f"fundamental_{a}.txt", c_mats[a])
    write_arr(base / "eta0.txt", np.array([S.eta0]))
    write_arr(base / "delta_nodes.txt", S.Delta_tau[block].data)
    write_arr(base / "G0_nodes.txt", G0)
    write_arr(base / "tau.txt", d.tau)
    write_arr(base / "tau_dense.txt", tau_dense)
    (base / "atom_diag").mkdir(exist_ok=True)
    for s in range(ad.n_subspaces):
        write_arr(base / "atom_diag" / f"fock_states_{s}.txt", np.array(ad.fock_states[s], dtype=float))
        write_arr(base / "atom_diag" / f"energies_{s}.txt", np.array(ad.energies[s], dtype=float))     # relative to the ground state
        write_arr(base / "atom_diag" / f"U_{s}.txt", np.array(ad.get_unitary_matrix(s)))
    c_conn = [[int(ad.c_connection(o, s)) for s in range(ad.n_subspaces)] for o in range(n_fl)]
    cdag_conn = [[int(ad.cdag_connection(o, s)) for s in range(ad.n_subspaces)] for o in range(n_fl)]
    write_arr(base / "atom_diag" / "c_connection.txt", np.array(c_conn, dtype=float))
    write_arr(base / "atom_diag" / "cdag_connection.txt", np.array(cdag_conn, dtype=float))
    if "poles" in delta_info:
        write_arr(base / "hyb_poles.txt", delta_info["poles"])
        write_arr(base / "hyb_coefs.txt", delta_info["coefs"])
    (base / "bare").mkdir(exist_ok=True)
    info = {
        "generator": "gen_refs.py", "triqs_xca_commit": TRIQS_XCA_COMMIT, "cppdlr": "1.3.0 (conda-forge, with TRIQS 4.0.2)",
        "model": model_text, "parameters": parameters, "flavors": flavor_labels, "gf_block": block,
        "basis_of_exported_matrices": "pyed SparseMatrixRepresentation with fundamental operators listed in 'flavors' order "
                                      "(fundamental_{a}.txt are the annihilation operators)",
        "beta": beta, "lambda": lamb, "eps": eps, "r": d.r, "N_fock": 2 ** n_fl, "ppsc_tol": tol, "normalization": "classic", "mix": 1.0,
        "evaluator": "DenseDiagramEvaluator" if not conserved_operators else f"DiagramEvaluator with conserved operators {conserved_operators}",
        "max_order_selfconsistent": max_order, "max_order_bare": bare_max, "n_dense": N_DENSE,
        "hybridization": {k: v for k, v in delta_info.items() if k not in ("poles", "coefs")},
        "hybridization_n_poles_exported": int(len(delta_info.get("poles", []))) if "poles" in delta_info else "see hybridization.fitted_n_poles",
        "sign_convention": "Sigma_m = sum_topologies (-1) * sign * raw ; G_m = sum_topologies (-1)^m * sign * raw ; raw = evaluator output "
                           "for one topology summed over backbones; 'sign' is the pairing sign of all_connected_pairings",
        "ppgf_space_basis": "Fock basis of the fundamental operators (TRIQS atom_diag and pyed conventions coincide, checked by the G0 "
                            "Lehmann test): ppgf-space arrays (G0_nodes, sig_*, sigma_*_raw, G_nodes, sigma_nodes) are (r, N_fock, N_fock), "
                            "block diagonal in the subspaces; single-particle arrays (delta_nodes, g_*, G_tau_*) are (r, n_flavor, n_flavor)",
        "atom_diag": {"gs_energy": float(ad.gs_energy), "n_subspaces": int(ad.n_subspaces),
                      "subspace_dims": [int(x) for x in ad.get_subspace_dims()], "fock_states": [[int(i) for i in fs] for fs in ad.fock_states],
                      "energies_relative_to_ground_state": [[float(x) for x in E] for E in ad.energies], "c_connection": c_conn,
                      "cdag_connection": cdag_conn, "eta0": float(S.eta0), "g0_lehmann_check_abs": e_g0,
                      "atomic_ppgf": "G0_block_s(tau) = -U_s exp(-tau (E_s - eta0)) U_s^+, E_s relative to the ground state; eta0 = -log(Z0)/beta, "
                                     "Z0 = sum_s sum_i exp(-beta E_s[i]); H_fock(s) = U_s diag(E_s + gs_energy) U_s^+"},
        "ed": ed_info, "timings_s": timings,
    }
    topologies, sign_checks = [], {}

    def dump(stage):
        info["stage_completed"] = stage
        info["timings_s"] = timings
        info["sign_checks"] = sign_checks
        info["topologies"] = topologies
        info["elapsed_s_at_last_dump"] = time.time() - t_start
        write_json(base / "case.json", info)

    dump("inputs_and_ed")

    bare = per_order(S, base, "bare", S.G0, bare_max, topologies, sign_checks, timings, beta, N)
    for m, arrs in bare.items():
        for k in ("g_cum", "g_inc"):
            write_arr(base / "bare" / f"{k}_m{m}_dense.txt", d.coefs2eval(d.vals2coefs(arrs[k]), tau_dense))
    dump("bare")

    results = {}
    info["selfconsistent"] = results
    observables = observables or {}
    for m in range(1, max_order + 1):
        S.eta = 0.0
        S.G = S.G0.copy()
        t1 = time.time()
        S.solve(max_order=m, tol=tol, maxiter=200, mix=1.0, verbose=False)
        dt = time.time() - t1
        label = f"sc/m{m}"
        (base / label).mkdir(parents=True, exist_ok=True)
        G, Sig, gtau = fock_assemble(ad, S.G, N), fock_assemble(ad, S.Sigma, N), S.G_tau[block].data
        write_arr(base / label / "eta.txt", np.array([S.eta]))
        write_arr(base / label / "G_nodes.txt", G)
        write_arr(base / label / "sigma_nodes.txt", Sig)
        write_arr(base / label / "G_tau_nodes.txt", gtau)
        write_arr(base / label / "G_tau_dense.txt", d.coefs2eval(d.vals2coefs(gtau), tau_dense))
        rho = S.many_body_density_matrix(S.G)
        res = {"eta": float(S.eta), "diff_G": float(S.diff_G), "n_ppsc_iter": int(S.n_ppsc_iter),
               "tr_rho": float(sum(np.trace(mat).real for _, mat in rho)),
               "partition_function_from_ppgf": float(S.partition_function_from_ppgf(S.G)),
               "observables": {k: float(np.real(S.expectation_value(o))) for k, o in observables.items()},
               "flavor_densities": [float(np.real(S.expectation_value(o))) for o in (density_ops or [])]}
        on_G = per_order(S, base, label, S.G, m, topologies, sign_checks, timings, beta, N)
        g_dense = d.coefs2eval(d.vals2coefs(gtau), tau_dense)
        res["max_abs_sigma_increment_on_converged_G"] = [maxabs(on_G[k]["sig_inc"]) for k in range(1, m + 1)]
        res["max_abs_g_increment_on_converged_G"] = [maxabs(on_G[k]["g_inc"]) for k in range(1, m + 1)]
        if g_ed is not None:
            err = np.abs(g_dense - g_ed)
            nf = len(flavor_labels)
            res["max_abs_err_G_vs_ed"] = float(err.max())
            res["l2_err_G_vs_ed"] = float(np.sqrt((err ** 2).sum() * beta / (N_DENSE + 1)))
            res["max_abs_err_per_flavor_pair_vs_ed"] = {f"{a}{b}": float(err[:, a, b].max()) for a in range(nf) for b in range(nf) if maxabs(g_ed[:, a, b]) > 1e-12}
        res["time_s"] = dt
        results[f"m{m}"] = res
        timings[f"{label}_solve_total"] = dt
        dump(f"selfconsistent_up_to_m{m}")
        print(f"[{base.parent.name}/{base.name}] self-consistent order {m}: eta={S.eta:+.8f}, {S.n_ppsc_iter} it, "
              + (f"max|G-G_ED|={res['max_abs_err_G_vs_ed']:.3e}, " if g_ed is not None else "")
              + f"{dt:.1f}s", flush=True)
    info["total_time_s"] = time.time() - t_start
    dump("all")
    print(f"[{base.parent.name}/{base.name}] done in {info['total_time_s']:.1f}s -> {base}", flush=True)


# ----------------------------------------------------------------------------- paper V.1: spinless dimer

def dimer_hamiltonian():
    t, v, U, t_b = 1.0, 1.5, 4.0, 1.5
    H_loc = -v * (c_dag("d", 0) * c("d", 1) + c_dag("d", 1) * c("d", 0)) + U * n("d", 0) * n("d", 1)
    H_bath = -t_b * (c_dag("b", 0) * c("b", 1) + c_dag("b", 1) * c("b", 0))
    H_coup = -np.sqrt(2.0) * t * sum(c_dag("d", l) * c("b", l) + c_dag("b", l) * c("d", l) for l in (0, 1))
    return H_loc, H_loc + H_bath + H_coup, [c("d", 0), c("d", 1), c("b", 0), c("b", 1)], (t, v, U, t_b)


def dimer_delta_poles():
    """Delta(tau) = sum_p c_p K(tau, w_p) with poles at +-t_b, consistent with the paper's Hamiltonian (off-diagonal positive)."""
    _, _, _, (t, _, _, t_b) = dimer_hamiltonian()
    poles, coefs = [], []
    for s in (+1.0, -1.0):
        poles.append(s * t_b)
        coefs.append(t**2 * (np.eye(2) - s * SX))
    return np.array(poles), np.array(coefs, dtype=complex)


def gen_dimer(out, beta, max_order, bare_max):
    H_loc, H_full, fops_all, (t, v, U, t_b) = dimer_hamiltonian()
    lamb, eps, tol = 20.0 * beta, 1e-10, 1e-9
    poles, coefs = dimer_delta_poles()

    def set_delta(S, d):
        S.fit_hybridization = lambda tol=None, compression=False, verbose=False: S.set_hybridization_poles_and_coefficients(poles, coefs)
        S.set_hybridization_poles_and_coefficients(poles, coefs)
        S.Delta_tau["d"].data[:] = np.einsum("ik,kab->iab", d.K(d.tau, poles), coefs.real)
        # cross-check against TRIQS's own Fourier transform of the Matsubara hybridization
        from triqs.gfs import make_gf_dlr_imfreq, make_gf_dlr_imtime
        Dw = make_gf_dlr_imfreq(S.Delta_tau["d"])
        Dw.data[:] = np.array([2 * t**2 * np.linalg.inv(z * np.eye(2) + t_b * SX) for z in (complex(x) for x in Dw.mesh)])
        e = maxabs(S.Delta_tau["d"].data - make_gf_dlr_imtime(Dw).data.real)
        assert e < 1e-8, e
        return {"representation": "exact poles (eigenvalues of the bath Hamiltonian)", "poles": poles, "coefs": coefs,
                "nodes_vs_triqs_fourier": e}

    def ed(tau_dense):
        ed = TriqsExactDiagonalization(H_full, fops_all, beta)
        pairs = [(a, b) for a in range(2) for b in range(2)]
        # only the total particle number is conserved (the bath hopping mixes the two channels): n_dn_op is the zero operator
        g = exact_greens_function(ed, fops_all[:2], sum(n(*i) for i in (("d", 0), ("d", 1), ("b", 0), ("b", 1))), 0 * n("d", 0), beta, tau_dense, pairs)
        g = g.reshape(len(tau_dense), 2, 2)
        # cross-check against pyed's own Lehmann evaluation on a subset of points
        ops_c = [ed.rep.sparse_matrix(c("d", a)) for a in range(2)]
        ops_cd = [ed.rep.sparse_matrix(c_dag("d", b)) for b in range(2)]
        for a, b in pairs:
            ref = ed.ed.get_tau_greens_function_component(tau_dense[::250], ops_c[a], ops_cd[b]).real
            assert maxabs(ref - g[::250, a, b]) < 1e-12, (a, b, maxabs(ref - g[::250, a, b]))
        obs = {k: float(np.real(ed.get_expectation_value(o))) for k, o in (("n0", n("d", 0)), ("n1", n("d", 1)), ("n0n1", n("d", 0) * n("d", 1)))}
        return g, {"E0_full": float(ed.get_ground_state_energy()), "Z_full": float(ed.get_partition_function()),
                   "F_full": float(ed.get_free_energy()), "observables_full": obs,
                   "bath_realization": "2 bath sites with hopping -t_b; impurity state l couples to bath site l with -sqrt(2) t"}

    gen_case(out, f"dimer/beta{beta:g}", H_loc=H_loc, fops=fops_all[:2], gf_struct=[["d", 2]], block="d", flavor_labels=["d0", "d1"],
             beta=beta, lamb=lamb, eps=eps, tol=tol, max_order=max_order, bare_max=bare_max, set_delta=set_delta,
             model_text="paper V.1 spinless dimer (see the module docstring of gen_refs.py; the Hamiltonian is the definition)",
             parameters={"t": t, "t_b": t_b, "v": v, "U": U, "mu": 0.0}, ed=ed, density_ops=[n("d", 0), n("d", 1)],
             observables={"n0": n("d", 0), "n1": n("d", 1), "n0n1": n("d", 0) * n("d", 1)})


# ----------------------------------------------------------------------------- Hubbard atom with two bath levels (low-temperature normalization)

def explicit_greens_function(rep, H_full, fops_all, beta, tau, pairs):
    """Dense Lehmann evaluation `-Tr[e^{-(beta - tau) H} c_a e^{-tau H} c_b^dag] / Z` on the full Fock space (at most a
    few thousand states): an independent check of the block-wise exact_greens_function."""
    H = np.array(rep.sparse_matrix(H_full).todense())
    c = [np.array(rep.sparse_matrix(o).todense()) for o in fops_all]
    w, v = np.linalg.eigh(H)
    w = w - w[0]
    z = np.exp(-beta * w).sum()
    out = np.zeros((len(tau), len(pairs)), dtype=complex)
    for k, t in enumerate(tau):
        # e^{-t H} = V e^{-t w} V^+ with the unitary V of the Hermitian eigenproblem
        ev = (v * np.exp(-t * w)) @ v.conj().T
        er = (v * np.exp(-(beta - t) * w)) @ v.conj().T
        for q, (a, b) in enumerate(pairs):
            out[k, q] = -np.trace(er @ c[a] @ ev @ c[b].T) / z
    return out


def hubbard_models(U=4.0, eb=1.0, V=1.0):
    """One-band Hubbard atom at half filling, mu = U/2 (Kramers-degenerate ground state), coupled for each spin s to the
    two bath levels (s, +-eb) with the amplitude V, so that Delta_ss'(i nu) = delta_ss' V^2 sum_b (i nu - eps_b)^-1;
    flavors (d0, d1) = (up, down)."""
    fops = [c("d", 0), c("d", 1)]
    nops = [n("d", 0), n("d", 1)]
    H_loc = U * nops[0] * nops[1] - 0.5 * U * (nops[0] + nops[1])
    bfops = [c("b", s, b) for s in (0, 1) for b in (0, 1)]
    H_bath = eb * sum(n("b", s, 0) - n("b", s, 1) for s in (0, 1))
    H_coup = V * sum(c_dag("d", s) * c("b", s, b) + c_dag("b", s, b) * c("d", s) for s in (0, 1) for b in (0, 1))
    return H_loc, H_loc + H_bath + H_coup, fops + bfops, (U, eb, V)


def hubbard_delta_poles(U=4.0, eb=1.0, V=1.0):
    """Delta(i nu) = V^2 sum_b (i nu - eps_b)^-1 with eps_b = +-eb, spin diagonal: the exact poles of the bath of hubbard_models."""
    return np.array([eb, -eb]), np.array([V**2 * np.eye(2)] * 2, dtype=complex)


def gen_hubbard(out, beta, max_order):
    H_loc, H_full, fops_all, (U, eb, V) = hubbard_models()
    lamb, eps, tol = 20.0 * beta, 1e-10, 1e-9
    poles, coefs = hubbard_delta_poles()

    def set_delta(S, d):
        S.fit_hybridization = lambda tol=None, compression=False, verbose=False: S.set_hybridization_poles_and_coefficients(poles, coefs)
        S.set_hybridization_poles_and_coefficients(poles, coefs)
        S.Delta_tau["d"].data[:] = np.einsum("ik,kab->iab", d.K(d.tau, poles), coefs.real)
        # cross-check against TRIQS's own Fourier transform of the Matsubara hybridization
        from triqs.gfs import make_gf_dlr_imfreq, make_gf_dlr_imtime
        Dw = make_gf_dlr_imfreq(S.Delta_tau["d"])
        Dw.data[:] = np.array([V**2 * sum(1.0 / (z - e) for e in (eb, -eb)) * np.eye(2) for z in (complex(x) for x in Dw.mesh)])
        err = maxabs(S.Delta_tau["d"].data - make_gf_dlr_imtime(Dw).data.real)
        assert err < 1e-8, err
        return {"representation": "exact poles (the two bath levels)", "poles": poles, "coefs": coefs, "nodes_vs_triqs_fourier": err}

    def ed(tau_dense):
        ed = TriqsExactDiagonalization(H_full, fops_all, beta)
        pairs = [(a, b) for a in range(2) for b in range(2)]
        # N_up and N_down are conserved (each bath level carries a spin)
        n_up = n("d", 0) + n("b", 0, 0) + n("b", 0, 1)
        n_dn = n("d", 1) + n("b", 1, 0) + n("b", 1, 1)
        g = exact_greens_function(ed, fops_all[:2], n_up, n_dn, beta, tau_dense, pairs)
        g = g.reshape(len(tau_dense), 2, 2)
        # cross-check against the dense Lehmann evaluation on the full Fock space, on a subset of points
        ref = explicit_greens_function(ed.rep, H_full, fops_all, beta, tau_dense[::250], pairs)
        for q, (a, b) in enumerate(pairs):
            assert maxabs(ref[:, q] - g[::250, a, b]) < 1e-12, (a, b, maxabs(ref[:, q] - g[::250, a, b]))
        obs = {k: float(np.real(ed.get_expectation_value(o))) for k, o in (("n0", n("d", 0)), ("n1", n("d", 1)), ("n0n1", n("d", 0) * n("d", 1)))}
        return g, {"E0_full": float(ed.get_ground_state_energy()), "Z_full": float(ed.get_partition_function()),
                   "F_full": float(ed.get_free_energy()), "observables_full": obs,
                   "bath_realization": "for each spin two bath levels at +-eb, coupled to the impurity of that spin with the amplitude V"}

    base = out / "hubbard" / f"beta{beta:g}"
    gen_case(out, f"hubbard/beta{beta:g}", H_loc=H_loc, fops=fops_all[:2], gf_struct=[["d", 2]], block="d", flavor_labels=["up", "down"],
             beta=beta, lamb=lamb, eps=eps, tol=tol, max_order=max_order, bare_max=0, set_delta=set_delta,
             model_text="one-band Hubbard atom U n0 n1 - U/2 (n0 + n1) coupled to two bath levels at +-eb (hubbard_models is the definition)",
             parameters={"U": U, "mu": 0.5 * U, "eb": eb, "V": V}, ed=ed, density_ops=[n("d", 0), n("d", 1)],
             observables={"n0": n("d", 0), "n1": n("d", 1), "n0n1": n("d", 0) * n("d", 1)})
    export_case_summaries(base)


# ----------------------------------------------------------------------------- one-time correlators (spin)

def gen_corr(out, which, beta, max_order):
    """One-time correlators of TRIQS/xca (`eval_one_time_correlator`) for the Hubbard atom with the operators
    `[S_z, S_+]` at tau and `[S_z, S_-]` at 0 (`S_z = (n_up - n_down) / 2`, `S_+ = c^dag_up c_down`, `S_- = S_+^dag`), columns
    (S_z, S_z), (S_z, S_-), (S_+, S_z), (S_+, S_-): the raw value of every topology on the atomic
    propagator (corr/bare), the increments of the self-consistent solution of every order (corr/sc), and the exact
    time-ordered correlator <T O_i(tau) O_j(0)> of the full Hamiltonian on the dense grid (corr/ed)."""
    if which != "hubbard":
        raise ValueError("the correlator references exist for the Hubbard atom only")
    _, H_full, fops_all, _ = hubbard_models()
    lamb, eps, tol = 20.0 * beta, 1e-10, 1e-9
    base = out / "hubbard" / f"beta{beta:g}"
    sz = 0.5 * (n("d", 0) - n("d", 1))
    ops_tau = [sz, c_dag("d", 0) * c("d", 1)]
    ops_0 = [sz, c_dag("d", 1) * c("d", 0)]
    for sub in ("bare", "sc", "ed"):
        (base / "corr" / sub).mkdir(parents=True, exist_ok=True)
    S = solver_for(which, beta)
    d = Dlr(beta, lamb, eps)
    # bare: on the atomic propagator
    S.eta = 0.0
    S.G = S.G0.copy()
    S.init_diagram_evaluator()
    for m in range(1, max_order + 1):
        for k, (sgn, topo) in enumerate(all_connected_pairings(m)):
            topo = np.array(topo, dtype=np.int32)
            n_max = S.d.get_num_single_ptcle_gf_backbones(topo)
            arr = S.d.compute_one_time_correlator(S.G0, ops_tau, ops_0, S.atom_diag, topo, np.arange(n_max, dtype=np.int32))
            write_arr(base / "corr" / "bare" / f"corr_m{m}_topo{k}_raw.txt", arr)
    # self-consistent: the increments of every order on the converged propagator
    previous = None
    for m in range(1, max_order + 1):
        S = solver_for(which, beta)
        S.eta = 0.0
        S.G = S.G0.copy()
        S.solve(max_order=m, tol=tol, maxiter=200, mix=1.0, verbose=False)
        cum = np.array(S.eval_one_time_correlator(S.G, m, ops_tau, ops_0).data)
        write_arr(base / "corr" / "sc" / f"corr_cum_m{m}.txt", cum)
        write_arr(base / "corr" / "sc" / f"corr_inc_m{m}.txt", cum if previous is None else cum - previous)
        print(f"[hubbard/beta{beta:g}] correlator order {m}: self-consistent increments done, eta = {S.eta:+.10e}", flush=True)
        previous = cum
    # exact: <T O_i(tau) O_j(0)> = Z^-1 sum_ab e^{-beta E_a} e^{tau (E_a - E_b)} O_i[a, b] O_j[b, a]
    ed = TriqsExactDiagonalization(H_full, fops_all, beta)
    w, v = np.linalg.eigh(np.asarray(ed.ed.H.todense()))
    w = w - w.min()
    z = np.exp(-beta * w).sum()
    mats = [v.conj().T @ np.array(ed.rep.sparse_matrix(o).todense()) @ v for o in ops_tau + ops_0]
    n_ops = len(ops_tau)
    tau_dense = np.linspace(0.0, beta, 2001)
    corr = np.zeros((len(tau_dense), n_ops, n_ops), dtype=complex)
    for a in range(len(w)):
        for b in range(len(w)):
            e = np.exp(-beta * w[a] + tau_dense * (w[a] - w[b])) / z
            for i in range(n_ops):
                for j in range(n_ops):
                    corr[:, i, j] += mats[i][a, b] * mats[n_ops + j][b, a] * e
    write_arr(base / "corr" / "ed" / "corr_tau_dense.txt", corr)
    print(f"[hubbard/beta{beta:g}] correlator references done -> {base / 'corr'}", flush=True)


# ----------------------------------------------------------------------------- three-orbital ring with flux (a complex H_loc)

def triangle_models(U=2.0, v=1.0, flux=0.2, eb=1.0, V=1.0, theta=(0.4, 0.7)):
    """Three spinless impurity orbitals on a ring with the hopping amplitudes v, v, v e^{2 pi i flux} (the flux, in units of
    2 pi, breaks time reversal) and nearest-neighbour repulsion U; orbital a couples to the bath level k = 0, 1 with the
    amplitude V / sqrt(3) e^{2 pi i theta_k a}, so that Delta_ab(i nu) = sum_k V_ak V_bk^* / (i nu - eps_k) is complex
    Hermitian and couples all orbitals; flavors (d0, d1, d2). The two levels couple to linearly independent orbital
    combinations (distinct theta_k): with one common combination the impurity would be a single channel coupled to the bath,
    for which the order-2 self-energy vanishes identically."""
    d = [c("d", a) for a in range(3)]
    nd = [n("d", a) for a in range(3)]
    H_loc = U * (nd[0] * nd[1] + nd[1] * nd[2] + nd[2] * nd[0])
    for i, j, t in [(0, 1, 1.0), (1, 2, 1.0), (2, 0, np.exp(2j * np.pi * flux))]:
        H_loc += -v * (t * c_dag("d", i) * c("d", j) + np.conj(t) * c_dag("d", j) * c("d", i))
    vab = np.array([[V / np.sqrt(3.0) * np.exp(2j * np.pi * theta[k] * a) for k in range(2)] for a in range(3)])
    bfops = [c("b", k) for k in range(2)]
    H_full = H_loc + eb * (n("b", 0) - n("b", 1)) + sum(vab[a, k] * c_dag("d", a) * c("b", k) + np.conj(vab[a, k]) * c_dag("b", k) * c("d", a)
                                                     for a in range(3) for k in range(2))
    return H_loc, H_full, d + bfops, (U, v, flux, eb, vab, theta)


def triangle_delta_poles(U=2.0, v=1.0, flux=0.2, eb=1.0, V=1.0, theta=(0.4, 0.7)):
    """The exact poles of the bath of triangle_models: Delta(i nu) = sum_k V_{.k} V_{.k}^+ / (i nu - eps_k)."""
    *_, (U_, v_, flux_, eb_, vab, _theta) = triangle_models(U, v, flux, eb, V, theta)
    return np.array([eb_, -eb_]), np.array([np.outer(vab[:, k], vab[:, k].conj()) for k in range(2)])


def gen_triangle(out, beta, max_order, bare_max=None):
    H_loc, H_full, fops_all, (U, v, flux, eb, vab, theta) = triangle_models()
    poles, coefs = triangle_delta_poles()
    lamb, eps, tol = 20.0 * beta, 1e-10, 1e-9
    nf = 3

    def set_delta(S, d):
        S.fit_hybridization = lambda tol=None, compression=False, verbose=False: S.set_hybridization_poles_and_coefficients(poles, coefs)
        S.set_hybridization_poles_and_coefficients(poles, coefs)
        S.Delta_tau["d"].data[:] = np.einsum("ik,kab->iab", d.K(d.tau, poles), coefs)
        # cross-check against TRIQS's own Fourier transform of the Matsubara hybridization built from the couplings
        from triqs.gfs import make_gf_dlr_imfreq, make_gf_dlr_imtime
        level = (eb, -eb)
        Dw = make_gf_dlr_imfreq(S.Delta_tau["d"])
        Dw.data[:] = np.array([[[sum(vab[a, k] * np.conj(vab[b, k]) / (z - level[k]) for k in range(2)) for b in range(nf)] for a in range(nf)]
                               for z in (complex(x) for x in Dw.mesh)])
        err = maxabs(S.Delta_tau["d"].data - make_gf_dlr_imtime(Dw).data)
        assert err < 1e-8, err
        return {"representation": "exact poles (the two bath levels)", "poles": poles, "coefs": coefs, "nodes_vs_triqs_fourier": err}

    def ed(tau_dense):
        ed = TriqsExactDiagonalization(H_full, fops_all, beta)
        pairs = [(a, b) for a in range(nf) for b in range(nf)]
        # only the total particle number is conserved (the bath levels are shared by the orbitals)
        n_tot = sum(n("d", a) for a in range(nf)) + n("b", 0) + n("b", 1)
        g = exact_greens_function(ed, fops_all[:nf], n_tot, 0 * n("d", 0), beta, tau_dense, pairs)
        g = g.reshape(len(tau_dense), nf, nf)
        ref = explicit_greens_function(ed.rep, H_full, fops_all, beta, tau_dense[::250], pairs)
        for q, (a, b) in enumerate(pairs):
            assert maxabs(ref[:, q] - g[::250, a, b]) < 1e-12, (a, b, maxabs(ref[:, q] - g[::250, a, b]))
        obs = {k: float(np.real(ed.get_expectation_value(o))) for k, o in (("n0", n("d", 0)), ("n1", n("d", 1)), ("n2", n("d", 2)),
                                                                           ("n0n1", n("d", 0) * n("d", 1)), ("n1n2", n("d", 1) * n("d", 2)))}
        return g, {"E0_full": float(ed.get_ground_state_energy()), "Z_full": float(ed.get_partition_function()), "F_full": float(ed.get_free_energy()),
                   "observables_full": obs, "bath_realization": "two shared bath levels at +-eb, amplitudes V / sqrt(3) e^{2 pi i theta_k a}"}

    base = out / "triangle" / f"beta{beta:g}"
    gen_case(out, f"triangle/beta{beta:g}", H_loc=H_loc, fops=fops_all[:nf], gf_struct=[["d", nf]], block="d", flavor_labels=["0", "1", "2"],
             beta=beta, lamb=lamb, eps=eps, tol=tol, max_order=max_order, bare_max=max_order if bare_max is None else bare_max, set_delta=set_delta,
             model_text="three spinless orbitals on a ring, hopping v, v, v e^{2 pi i flux}, nearest-neighbour repulsion U; two shared bath levels (triangle_models is the definition)",
             parameters={"U": U, "v": v, "flux": flux, "eb": eb, "V": 1.0, "theta": list(theta)}, ed=ed, density_ops=[n("d", a) for a in range(nf)],
             observables={"n0": n("d", 0), "n1": n("d", 1), "n2": n("d", 2), "n0n1": n("d", 0) * n("d", 1), "n1n2": n("d", 1) * n("d", 2)})
    export_case_summaries(base)


# ----------------------------------------------------------------------------- paper V.2: two-band e_g

def eg_idx(spin, orbital):
    """Flavor index of (spin, orbital): flavors are ordered (up,0), (down,0), (up,1), (down,1), i.e. index = 2*orbital + spin."""
    return 2 * orbital + (1 if spin == "down" else 0)


def eg_models(U=2.0, J_H=0.2, dmu=-1.5):
    """Returns (H_loc, fops, parameters, H_int) for the two-band e_g model (paper eq. (34) interaction). Operators are c('eg', i)
    with i = eg_idx(spin, orbital). dmu shifts mu away from the half-filled value (3U - 5J_H)/2."""
    Up = U - 2 * J_H
    mu = (3 * U - 5 * J_H) / 2 + dmu
    sp = ("up", "down")
    I = eg_idx
    # paper eq. (34) written out with TRIQS operators
    H_int = U * sum(n("eg", I("up", k)) * n("eg", I("down", k)) for k in (0, 1))
    H_int += sum((Up - J_H * (s == p)) * n("eg", I(s, 0)) * n("eg", I(p, 1)) for s in sp for p in sp)
    H_int += J_H * sum(c_dag("eg", I("up", k)) * c_dag("eg", I("down", k)) * c("eg", I("down", l)) * c("eg", I("up", l))
                       + c_dag("eg", I("up", k)) * c_dag("eg", I("down", l)) * c("eg", I("down", k)) * c("eg", I("up", l))
                       for k in (0, 1) for l in (0, 1) if k != l)
    # cross-check against TRIQS's generator: U (parallel spins) has off-diagonal U' - J_H and zero diagonal,
    # Uprime (anti-parallel spins) has diagonal U and off-diagonal U'
    mos = {(s, o): ("eg", I(s, o)) for s in sp for o in (0, 1)}
    H_triqs = h_int_kanamori(list(sp), 2, U=np.array([[0.0, Up - J_H], [Up - J_H, 0.0]]), Uprime=np.array([[U, Up], [Up, U]]), J_hund=J_H,
                             off_diag=True, map_operator_structure=mos)
    assert (H_int - H_triqs).is_zero(), "paper eq. (34) and triqs h_int_kanamori differ"
    N_op = sum(n("eg", i) for i in range(4))
    H_loc = H_int - mu * N_op
    fops = [c("eg", i) for i in range(4)]
    return H_loc, fops, {"U": U, "J_H": J_H, "U_prime": Up, "delta_mu": dmu, "mu": mu, "t": 1.0}, H_int


def orbital_matrix(s):
    """M[kappa, lambda] = delta_kl + s (1 - delta_kl)."""
    return np.array([[1.0, s], [s, 1.0]])


def flavor_matrix(M_orb):
    """Embed a 2x2 orbital matrix into the flavor order (up,0), (down,0), (up,1), (down,1)."""
    F = np.zeros((4, 4))
    for k in range(2):
        for l in range(2):
            for i, s in enumerate(("up", "down")):
                F[2 * k + i, 2 * l + i] = M_orb[k, l]
    return F


def gen_eg_disc(out, beta, max_order, bare_max):
    H_loc, fops, prm, H_int = eg_models()
    t, s = prm["t"], 0.5
    ek = np.array([-2.3 * t, 2.3 * t])
    lamb, eps, tol = 10.0 * beta, 1e-10, 1e-6
    poles = ek
    coefs = np.array([t**2 * flavor_matrix(orbital_matrix(s)) for _ in ek], dtype=complex)
    N_op = sum(n("eg", i) for i in range(4))

    def set_delta(S, d):
        S.fit_hybridization = lambda tol=None, compression=False, verbose=False: S.set_hybridization_poles_and_coefficients(poles, coefs)
        S.set_hybridization_poles_and_coefficients(poles, coefs)
        S.Delta_tau["eg"].data[:] = np.einsum("ik,kab->iab", d.K(d.tau, poles), coefs.real)
        from triqs.gfs import make_gf_dlr_imfreq, make_gf_dlr_imtime
        Dw = make_gf_dlr_imfreq(S.Delta_tau["eg"])
        # Matsubara check: Delta(i nu) = F * t^2 sum_k 1/(i nu - eps_k)
        nu = np.array([complex(x) for x in Dw.mesh])
        Dw.data[:] = np.array([flavor_matrix(orbital_matrix(s)) * t**2 * sum(1.0 / (z - e) for e in ek) for z in nu])
        e = maxabs(S.Delta_tau["eg"].data - make_gf_dlr_imtime(Dw).data.real)
        assert e < 1e-8, e
        return {"representation": "exact poles at the bath levels eps_k", "poles": poles, "coefs": coefs, "nodes_vs_triqs_fourier": e}

    def ed(tau_dense):
        # ED realization: for EACH bath energy eps_k (k = 0, 1) and spin, TWO bath sites b_{k,a} (a = 0, 1) with couplings
        # H_coupling = -sum_{k,a,l,s} V_{a,l} (c^+_{l,s} b_{k,a,s} + h.c.),  V = t M^{1/2} (M = orbital_matrix(s), rank 2),
        # so that Delta_{ll'}(i nu) = sum_k (V^+ V)_{ll'} / (i nu - eps_k) = t^2 M_{ll'} sum_k 1/(i nu - eps_k).
        ev, evec = np.linalg.eigh(orbital_matrix(s))
        V = t * (evec * np.sqrt(ev)) @ evec.T                                   # symmetric square root times t
        assert maxabs(V.T @ V - t**2 * orbital_matrix(s)) < 1e-14
        H_bath = sum(e * n("b", k, a, sp_) for k, e in enumerate(ek) for a in range(2) for sp_ in ("up", "down"))
        H_coup = -sum(V[a, l] * (c_dag("eg", eg_idx(sp_, l)) * c("b", k, a, sp_) + c_dag("b", k, a, sp_) * c("eg", eg_idx(sp_, l)))
                      for k in range(2) for a in range(2) for l in range(2) for sp_ in ("up", "down"))
        fops_all = fops + [c("b", k, a, sp_) for k in range(2) for a in range(2) for sp_ in ("up", "down")]
        ed = TriqsExactDiagonalization(H_loc + H_bath + H_coup, fops_all, beta)
        n_up_op = n("eg", 0) + n("eg", 2) + sum(n("b", k, a, "up") for k in range(2) for a in range(2))
        n_dn_op = n("eg", 1) + n("eg", 3) + sum(n("b", k, a, "down") for k in range(2) for a in range(2))
        # S_z is conserved: the mixed-spin components vanish identically; evaluate the 8 spin-conserving pairs
        pairs = [(a, b) for a in range(4) for b in range(4) if a % 2 == b % 2]
        g = np.zeros((len(tau_dense), 4, 4))
        g[:, [p[0] for p in pairs], [p[1] for p in pairs]] = exact_greens_function(ed, fops, n_up_op, n_dn_op, beta, tau_dense, pairs)
        obs = {"n_total": float(np.real(ed.get_expectation_value(N_op))),
               "docc_0": float(np.real(ed.get_expectation_value(n("eg", 0) * n("eg", 1)))), "docc_1": float(np.real(ed.get_expectation_value(n("eg", 2) * n("eg", 3)))),
               "E_int_kanamori": float(np.real(ed.get_expectation_value(H_int)))}
        assert abs(obs["docc_0"] - obs["docc_1"]) < 1e-10, ("orbital symmetry broken in the ED realization", obs)
        return g, {"E0_full": float(ed.get_ground_state_energy()), "Z_full": float(ed.get_partition_function()),
                   "F_full": float(ed.get_free_energy()), "H_loc_eigenvalues": np.linalg.eigvalsh(np.array(TriqsExactDiagonalization(H_loc, fops, beta).rep.sparse_matrix(H_loc).todense()).real),
                   "observables_full": obs, "bath_realization": "per bath energy eps_k and spin: two bath sites, coupling matrix V = t M^{1/2} (rows: bath site, columns: impurity orbital)"}

    gen_case(out, f"eg_disc/beta{beta:g}", H_loc=H_loc, fops=fops, gf_struct=[["eg", 4]], block="eg",
             flavor_labels=["up0", "down0", "up1", "down1"], beta=beta, lamb=lamb, eps=eps, tol=tol, max_order=max_order, bare_max=bare_max,
             set_delta=set_delta, model_text="paper V.2 two-band e_g model, discrete bath (see the module docstring of gen_refs.py)",
             parameters=dict(prm, s=s, eps_k=ek.tolist()), ed=ed,
             observables={"n_total": N_op, "n_up0": n("eg", 0), "n_up1": n("eg", 2), "docc_0": n("eg", 0) * n("eg", 1),
                          "docc_1": n("eg", 2) * n("eg", 3), "n0_n1": (n("eg", 0) + n("eg", 1)) * (n("eg", 2) + n("eg", 3))},
             density_ops=[n("eg", i) for i in range(4)])


def gen_eg_metal(out, beta, max_order, bare_max, tol=1e-4):
    from triqs.gfs import Gf, SemiCircular
    H_loc, fops, prm, _ = eg_models()
    t, s, D = prm["t"], 1.0, 2.0
    lamb, eps = 10.0 * beta, 1e-6

    def set_delta(S, d):
        gsc = Gf(mesh=S.mesh_tau, target_shape=[])
        gsc << SemiCircular(D)                                   # J(w) = 2/(pi D^2) sqrt(D^2 - w^2), normalized to 1
        F = flavor_matrix(orbital_matrix(s)) * t**2
        S.Delta_tau["eg"].data[:] = np.einsum("ab,i->iab", F, gsc.data.real)
        return {"representation": "adapol compression of the semicircular bath (TRIQS/xca default path, hyb_tol = 0.1 * ppsc tol); "
                                  "the poles/coefficients actually used are exported as hyb_poles.txt / hyb_coefs.txt",
                "J": "semicircle, half-bandwidth D = 2t, normalized", "s": s}

    N_op = sum(n("eg", i) for i in range(4))
    gen_case(out, f"eg_metal/beta{beta:g}", H_loc=H_loc, fops=fops, gf_struct=[["eg", 4]], block="eg",
             flavor_labels=["up0", "down0", "up1", "down1"], beta=beta, lamb=lamb, eps=eps, tol=tol, max_order=max_order, bare_max=bare_max,
             set_delta=set_delta, model_text="paper V.2 two-band e_g model, metallic (semicircular) bath (see the module docstring of gen_refs.py)",
             parameters=dict(prm, s=s, D=D), ed=None,
             observables={"n_total": N_op, "n_up0": n("eg", 0), "n_up1": n("eg", 2), "docc_0": n("eg", 0) * n("eg", 1),
                          "docc_1": n("eg", 2) * n("eg", 3), "n0_n1": (n("eg", 0) + n("eg", 1)) * (n("eg", 2) + n("eg", 3))},
             density_ops=[n("eg", i) for i in range(4)])


# ----------------------------------------------------------------------------- Bethe-lattice DMFT

def gen_dmft(out, which, beta, max_order, dmft_tol=1e-7, maxiter=100, mix=0.5, upwind_steps=12, hyb_tol=None):
    """Bethe-lattice DMFT at half filling with TRIQS/xca, orders 1..max_order, each order converged separately from the free bath.
    Self-consistency Delta(i nu) = t^2 G(i nu) (t = 1, half bandwidth D = 2t); linear mixing of Delta(i nu) between DMFT iterations.
    which = 'single': one-band Hubbard, U = 6, mu = U/2;  'two': two-band Kanamori U = 3, J_H = 0.4, mu = (3U - 5J_H)/2.
    upwind_steps: adapol bracket-phase budget passed to TRIQS/xca's own fit_hybridization (upstream default 4 fails on the two-band
    Bethe bath at hyb_tol = 1e-9 and makes it fall back to the full DLR basis, r = 30 poles; with 12 the fit needs 11 poles)."""
    from triqs.gfs import make_gf_dlr_imfreq, make_gf_dlr_imtime
    t = 1.0
    if which == "single":
        U = 6.0
        fops = [c("d", 0), c("d", 1)]
        nops = [n("d", 0), n("d", 1)]
        H_loc = U * nops[0] * nops[1] - 0.5 * U * (nops[0] + nops[1])
        gf_struct, block, labels = [["d", 2]], "d", ["up", "down"]
        conserved = [nops[0] + nops[1]]
        observables = {"n_total": nops[0] + nops[1], "docc": nops[0] * nops[1], "E_int": U * nops[0] * nops[1]}
        prm = {"U": U, "mu": 0.5 * U, "t": t, "D": 2 * t}
        model_text = "one-band Hubbard impurity coupled to a Bethe lattice (half bandwidth D = 2t), half filling, mu = U/2"
    else:
        H_loc, fops, prm, H_int = eg_models(U=3.0, J_H=0.4, dmu=0.0)
        nops = [n("eg", i) for i in range(4)]
        gf_struct, block, labels = [["eg", 4]], "eg", ["up0", "down0", "up1", "down1"]
        conserved = [sum(nops), nops[0] + nops[2] - nops[1] - nops[3]]
        observables = {"n_total": sum(nops), "docc_0": nops[0] * nops[1], "docc_1": nops[2] * nops[3], "E_int": H_int}
        prm = dict(prm, t=t, D=2 * t)
        model_text = "two-band Kanamori impurity (paper eq. (34) interaction) coupled to a Bethe lattice (D = 2t), half filling"
    lamb, eps, tol = 20.0 * beta, 1e-10, 1e-8
    base = out / f"dmft_{which}" / f"beta{beta:g}"
    base.mkdir(parents=True, exist_ok=True)
    tau_dense = np.linspace(0.0, beta, N_DENSE + 1)
    nf, N = len(fops), 2 ** len(fops)
    S = BlockSparseSolver(H_loc=H_loc, beta=beta, w_max=lamb / beta, eps=eps, gf_struct=gf_struct, conserved_operators=list(conserved), verbose=False)
    d = Dlr(beta, lamb, eps)
    ad = S.atom_diag
    mesh = np.array([float(x) for x in S.mesh_tau])
    assert len(mesh) == d.r and maxabs(mesh - d.tau) < 1e-13 * beta, "solver mesh differs from the wrapped ImTimeOps nodes"
    if upwind_steps is not None:
        import functools
        import adapol.triqs as aq
        orig_tdc, orig_fit = aq.TriqsDLRCompression, S.fit_hybridization

        def fit_hybridization_with_steps(tol=None, compression=False, verbose=True):
            # TRIQS/xca's own fit_hybridization imports adapol.triqs.TriqsDLRCompression at call time: give it a larger bracket budget
            aq.TriqsDLRCompression = functools.partial(orig_tdc, max_upwind_steps=upwind_steps)
            try:
                return orig_fit(tol=tol, compression=compression, verbose=verbose)
            finally:
                aq.TriqsDLRCompression = orig_tdc

        S.fit_hybridization = fit_hybridization_with_steps
    Dw = make_gf_dlr_imfreq(S.Delta_tau[block])
    nu = np.array([complex(x) for x in Dw.mesh])
    D = 2.0 * t
    sq = np.sqrt(nu * nu - D * D)
    sq = np.where((sq.real * nu.real + sq.imag * nu.imag) < 0, -sq, sq)                      # branch with G ~ 1/(i nu)
    D_free = np.einsum("i,ab->iab", t**2 * 2.0 / D**2 * (nu - sq), np.eye(nf))             # free Bethe lattice, half filling

    # ---- inputs
    ed_loc = TriqsExactDiagonalization(H_loc, fops, beta)
    H_mat = np.array(ed_loc.rep.sparse_matrix(H_loc).todense())
    G0 = fock_assemble(ad, S.G0, N)
    w_H, V_H = np.linalg.eigh(H_mat)
    k_chk = len(mesh) // 2
    g0_lehmann = -(V_H * np.exp(-(w_H - w_H.min() - S.eta0) * mesh[k_chk])[None, :]) @ V_H.conj().T
    e_g0 = maxabs(G0[k_chk] - g0_lehmann)
    assert e_g0 < 1e-12 * maxabs(G0), ("G0 is not -exp(-(H - E0 - eta0) tau) in the exported Fock basis", e_g0)
    write_arr(base / "H_loc.txt", H_mat)
    for a in range(nf):
        write_arr(base / f"fundamental_{a}.txt", np.array(ed_loc.rep.sparse_matrix(fops[a]).todense()))
    write_arr(base / "eta0.txt", np.array([S.eta0]))
    write_arr(base / "G0_nodes.txt", G0)
    write_arr(base / "tau.txt", d.tau)
    write_arr(base / "tau_dense.txt", tau_dense)
    write_arr(base / "nu.txt", nu)
    (base / "atom_diag").mkdir(exist_ok=True)
    for s in range(ad.n_subspaces):
        write_arr(base / "atom_diag" / f"fock_states_{s}.txt", np.array(ad.fock_states[s], dtype=float))
        write_arr(base / "atom_diag" / f"energies_{s}.txt", np.array(ad.energies[s], dtype=float))
        write_arr(base / "atom_diag" / f"U_{s}.txt", np.array(ad.get_unitary_matrix(s)))
    c_conn = [[int(ad.c_connection(o, s)) for s in range(ad.n_subspaces)] for o in range(nf)]
    cdag_conn = [[int(ad.cdag_connection(o, s)) for s in range(ad.n_subspaces)] for o in range(nf)]
    write_arr(base / "atom_diag" / "c_connection.txt", np.array(c_conn, dtype=float))
    write_arr(base / "atom_diag" / "cdag_connection.txt", np.array(cdag_conn, dtype=float))
    t_start, timings, topologies, sign_checks, results = time.time(), {}, [], {}, {}
    info = {
        "generator": "gen_refs.py dmft", "triqs_xca_commit": TRIQS_XCA_COMMIT, "cppdlr": "1.3.0 (conda-forge, with TRIQS 4.0.2)",
        "model": model_text, "parameters": prm, "flavors": labels, "gf_block": block,
        "dmft": {"lattice": "Bethe", "t": t, "D": 2 * t, "self_consistency": "Delta(i nu) = t^2 G(i nu)", "dmft_tol": dmft_tol,
                 "mix": mix, "maxiter": maxiter, "start": "free Bethe bath at half filling, separately for every order",
                 "hyb_tol": (hyb_tol if hyb_tol is not None else 0.1 * tol),
                 "hyb_tol_source": ("explicit argument" if hyb_tol is not None else "TRIQS/xca default 0.1 * ppsc tol"),
                 "hybridization_fit": "TRIQS/xca fit_hybridization (adapol TriqsDLRCompression, hyb_tol = 0.1 * ppsc tol) with "
                                      f"max_upwind_steps = {upwind_steps} (upstream default 4)",
                 "last_step": "one more impurity solve with the unmixed self-consistent bath (selfconsistency_residual)"},
        "basis_of_exported_matrices": "pyed SparseMatrixRepresentation with fundamental operators listed in 'flavors' order "
                                      "(fundamental_{a}.txt are the annihilation operators)",
        "beta": beta, "lambda": lamb, "eps": eps, "r": d.r, "N_fock": N, "ppsc_tol": tol, "normalization": "classic", "mix_ppsc": 1.0,
        "evaluator": "DenseDiagramEvaluator" if not conserved else f"DiagramEvaluator with conserved operators {conserved}",
        "max_order_selfconsistent": max_order, "max_order_bare": 0, "n_dense": N_DENSE,
        "sign_convention": "Sigma_m = sum_topologies (-1) * sign * raw ; G_m = sum_topologies (-1)^m * sign * raw ; raw = evaluator output "
                           "for one topology summed over backbones; 'sign' is the pairing sign of all_connected_pairings",
        "ppgf_space_basis": "Fock basis of the fundamental operators (TRIQS atom_diag and pyed conventions coincide, checked by the G0 "
                            "Lehmann test): ppgf-space arrays (G0_nodes, sig_*, sigma_*_raw, G_nodes, sigma_nodes) are (r, N_fock, N_fock), "
                            "block diagonal in the subspaces; single-particle arrays (delta_*, g_*, G_tau_*, G_iw_*) are (r, n_flavor, n_flavor)",
        "atom_diag": {"gs_energy": float(ad.gs_energy), "n_subspaces": int(ad.n_subspaces),
                      "subspace_dims": [int(x) for x in ad.get_subspace_dims()], "fock_states": [[int(i) for i in fs] for fs in ad.fock_states],
                      "energies_relative_to_ground_state": [[float(x) for x in E] for E in ad.energies], "c_connection": c_conn,
                      "cdag_connection": cdag_conn, "eta0": float(S.eta0), "g0_lehmann_check_abs": e_g0,
                      "atomic_ppgf": "G0_block_s(tau) = -U_s exp(-tau (E_s - eta0)) U_s^+, E_s relative to the ground state; eta0 = -log(Z0)/beta, "
                                     "Z0 = sum_s sum_i exp(-beta E_s[i]); H_fock(s) = U_s diag(E_s + gs_energy) U_s^+"},
        "timings_s": timings,
    }

    def dump(stage):
        info["stage_completed"] = stage
        info["timings_s"] = timings
        info["sign_checks"] = sign_checks
        info["topologies"] = topologies
        info["selfconsistent"] = results
        info["elapsed_s_at_last_dump"] = time.time() - t_start
        write_json(base / "case.json", info)

    def solve_once(D_iw, m):
        Dw.data[:] = D_iw
        S.Delta_tau[block].data[:] = make_gf_dlr_imtime(Dw).data.real
        S.eta, S.G = 0.0, S.G0.copy()
        S.solve(max_order=m, tol=tol, maxiter=200, mix=1.0, hyb_tol=hyb_tol, verbose=False)
        G_iw = make_gf_dlr_imfreq(S.G_tau[block]).data
        return S.G_tau[block].data.copy(), G_iw, t**2 * G_iw

    dump("inputs")
    for m in range(1, max_order + 1):
        D_iw, hist, t_order = D_free.copy(), [], time.time()
        for it in range(1, maxiter + 1):
            t1 = time.time()
            G_tau, G_iw, D_new = solve_once(D_iw, m)
            err = maxabs(D_new - D_iw) / maxabs(D_new)
            hist.append({"iteration": it, "err_delta": err, "n_ppsc_iter": int(S.n_ppsc_iter), "diff_G": float(S.diff_G), "eta": float(S.eta),
                         "n_hyb_poles": int(len(S.hyb.poles)), "time_s": time.time() - t1})
            print(f"[{base.parent.name}/{base.name}] order {m}, dmft iter {it}: err {err:.2e}, {S.n_ppsc_iter} ppgf it, eta {S.eta:+.6f}, "
                  f"{len(S.hyb.poles)} poles, {hist[-1]['time_s']:.1f}s", flush=True)
            if err < dmft_tol:
                break
            D_iw = (1.0 - mix) * D_iw + mix * D_new
        D_iw = D_new
        G_tau, G_iw, D_new = solve_once(D_iw, m)
        residual = maxabs(D_new - D_iw) / maxabs(D_new)
        label = f"sc/m{m}"
        (base / label).mkdir(parents=True, exist_ok=True)
        G, Sig, Gt = fock_assemble(ad, S.G, N), fock_assemble(ad, S.Sigma, N), S.G_tau[block].data
        write_arr(base / label / "eta.txt", np.array([S.eta]))
        write_arr(base / label / "G_nodes.txt", G)
        write_arr(base / label / "sigma_nodes.txt", Sig)
        write_arr(base / label / "G_tau_nodes.txt", Gt)
        write_arr(base / label / "G_tau_dense.txt", d.coefs2eval(d.vals2coefs(Gt), tau_dense).real)
        write_arr(base / label / "G_iw_nodes.txt", G_iw)
        write_arr(base / label / "delta_nodes.txt", S.Delta_tau[block].data)
        write_arr(base / label / "delta_iw_nodes.txt", D_iw)
        write_arr(base / label / "hyb_poles.txt", np.array(S.hyb.poles))
        write_arr(base / label / "hyb_coefs.txt", np.array(S.hyb.coefficients))
        write_arr(base / "delta_nodes.txt", S.Delta_tau[block].data)
        rho = S.many_body_density_matrix(S.G)
        res = {"eta": float(S.eta), "diff_G": float(S.diff_G), "n_ppsc_iter": int(S.n_ppsc_iter),
               "tr_rho": float(sum(np.trace(mat).real for _, mat in rho)),
               "partition_function_from_ppgf": float(S.partition_function_from_ppgf(S.G)),
               "observables": {k: float(np.real(S.expectation_value(o))) for k, o in observables.items()},
               "flavor_densities": [float(np.real(S.expectation_value(o))) for o in nops],
               "dmft_iterations": len(hist), "dmft_converged": bool(hist[-1]["err_delta"] < dmft_tol),
               "dmft_final_err": float(hist[-1]["err_delta"]), "selfconsistency_residual": residual,
               "n_hyb_poles": int(len(S.hyb.poles)), "dmft_history": hist, "solve_time_s": time.time() - t_order}
        on_G = per_order(S, base, label, S.G, m, topologies, sign_checks, timings, beta, N)
        res["max_abs_sigma_increment_on_converged_G"] = [maxabs(on_G[k]["sig_inc"]) for k in range(1, m + 1)]
        res["max_abs_g_increment_on_converged_G"] = [maxabs(on_G[k]["g_inc"]) for k in range(1, m + 1)]
        results[f"m{m}"] = res
        dump(f"dmft_m{m}")
        print(f"[{base.parent.name}/{base.name}] order {m} done: {len(hist)} dmft iterations, residual {residual:.2e}, eta {S.eta:+.8f}, "
              f"observables {dict((k, round(v, 8)) for k, v in res['observables'].items())}, {res['solve_time_s']:.1f}s", flush=True)
    info["total_time_s"] = time.time() - t_start
    dump("all")
    print(f"[{base.parent.name}/{base.name}] done in {info['total_time_s']:.1f}s -> {base}", flush=True)


# ----------------------------------------------------------------------------- hybridization compression benchmarks

def gen_compress(out, src=None):
    """Benchmark data for the compression of a hybridization to fewer poles as TRIQS/xca's fit_hybridization performs it
    (adapol TriqsDLRCompression: conjugate-pair constrained AAA, then a linear residue fit in imaginary time; SPEC.md 2.1).
    For every bath: the DLR input (frequencies, coefficients, Matsubara sample points and values), the quadrature of the
    residue step, the AAA step by step (support points, weights, residuals, poles before and after the cleanup), every pass
    of the search over the step count, and the result. src: directory of previously generated cases with dmft_single/beta10,
    dmft_two/beta5 and dimer/beta16; the intermediate DMFT baths come from an order-1 DMFT run made here (gen_dmft recipe)."""
    import contextlib
    import io
    import warnings
    warnings.filterwarnings("ignore")
    import adapol.sop_compr as sco
    import adapol.triqs as aq
    from adapol.bra import ConjugatedBarycentricRationalApproximation as CBRA
    from adapol.sop import SumOfSimplePoles
    from triqs.gfs import Gf, MeshDLR, MeshDLRImTime, make_gf_dlr, make_gf_dlr_imfreq, make_gf_dlr_imtime
    src = src or out
    root = out / "compress"
    root.mkdir(parents=True, exist_ok=True)
    clean_res, clean_imag = sco._CLEANUP_RESIDUE_TOL, sco._CLEANUP_IMAG_TOL
    eps = 1e-10
    baths = []  # (name, delta_tau, beta, lamb, tol, max_upwind_steps, source)

    def from_case(rel, nf):
        a = np.loadtxt(src / rel, ndmin=2)
        return a.reshape(a.shape[0], nf, nf)

    for m in (2, 3):
        baths.append((f"single_conv_m{m}", from_case(f"dmft_single/beta10/sc/m{m}/delta_nodes.txt", 2), 10.0, 200.0, 1e-9, 4,
                      f"converged bath of dmft_single/beta10 order {m}"))
    for m in (2, 3):
        baths.append((f"two_conv_m{m}", from_case(f"dmft_two/beta5/sc/m{m}/delta_nodes.txt", 4), 5.0, 100.0, 1e-8, 12,
                      f"converged bath of dmft_two/beta5 order {m}"))
    baths.append(("two_conv_m2_tight", from_case("dmft_two/beta5/sc/m2/delta_nodes.txt", 4), 5.0, 100.0, 1e-9, 4,
                  "the bath of two_conv_m2 at the upstream defaults (tol 1e-9, 4 bracket steps), which the reference cannot compress"))
    baths.append(("dimer16", from_case("dimer/beta16/delta_nodes.txt", 2), 16.0, 320.0, 1e-10, 4, "discrete bath of dimer/beta16 (two exact poles)"))

    def dmft_setup(which, beta, lamb):
        t = 1.0
        if which == "single":
            U = 6.0
            nops = [n("d", 0), n("d", 1)]
            H_loc = U * nops[0] * nops[1] - 0.5 * U * (nops[0] + nops[1])
            gf_struct, block, conserved = [["d", 2]], "d", [nops[0] + nops[1]]
        else:
            H_loc, fops, prm, _ = eg_models(U=3.0, J_H=0.4, dmu=0.0)
            nops = [n("eg", i) for i in range(4)]
            gf_struct, block = [["eg", 4]], "eg"
            conserved = [sum(nops), nops[0] + nops[2] - nops[1] - nops[3]]
        S = BlockSparseSolver(H_loc=H_loc, beta=beta, w_max=lamb / beta, eps=eps, gf_struct=gf_struct, conserved_operators=list(conserved), verbose=False)
        Dw = make_gf_dlr_imfreq(S.Delta_tau[block])
        nu = np.array([complex(x) for x in Dw.mesh])
        D = 2.0 * t
        sq = np.sqrt(nu * nu - D * D)
        sq = np.where((sq.real * nu.real + sq.imag * nu.imag) < 0, -sq, sq)
        nf = S.Delta_tau[block].target_shape[0]
        return S, block, Dw, np.einsum("i,ab->iab", t**2 * 2.0 / D**2 * (nu - sq), np.eye(nf)), t

    for which, beta, lamb, tol_c, steps in (("single", 10.0, 200.0, 1e-9, 4), ("two", 5.0, 100.0, 1e-8, 12)):
        S, block, Dw, D_free, t = dmft_setup(which, beta, lamb)

        def set_bath(D_iw):
            Dw.data[:] = D_iw
            S.Delta_tau[block].data[:] = make_gf_dlr_imtime(Dw).data.real
            return S.Delta_tau[block].data.copy()

        baths.append((f"{which}_free", set_bath(D_free), beta, lamb, tol_c, steps, "free Bethe bath at half filling"))
        D_iw, traj = D_free.copy(), []
        for it in range(1, 101):  # the order-1 DMFT loop of gen_dmft (mix 0.5, tol 1e-7)
            delta = set_bath(D_iw)
            S.eta, S.G = 0.0, S.G0.copy()
            S.solve(max_order=1, tol=1e-8, maxiter=200, mix=1.0, verbose=False)
            D_new = t**2 * make_gf_dlr_imfreq(S.G_tau[block]).data
            err = maxabs(D_new - D_iw) / maxabs(D_new)
            traj.append((err, delta))
            if err < 1e-7:
                break
            D_iw = 0.5 * D_iw + 0.5 * D_new
        last = len(traj)
        for it in sorted({1, 2, 4, 8, (last + 1) // 2, last}):
            if it <= last:
                baths.append((f"{which}_traj{it:02d}", traj[it - 1][1], beta, lamb, tol_c, steps,
                              f"bath of iteration {it} of the order-1 DMFT run from the free bath (err {traj[it - 1][0]:.1e}, {last} iterations)"))

    def padded(rows, width):
        rows = [np.atleast_1d(np.asarray(r)) for r in rows]
        dtype = np.result_type(*rows) if rows else float
        return np.array([np.concatenate([r, np.zeros(width - len(r), dtype=r.dtype)]) for r in rows], dtype=dtype).reshape(len(rows), width)

    def export(name, delta_tau, beta, lamb, tol, steps, source):
        base = root / name
        base.mkdir(parents=True, exist_ok=True)
        r, nf = delta_tau.shape[0], delta_tau.shape[1]
        mesh = MeshDLR(beta, "Fermion", lamb / beta, eps, symmetrize=False)  # the mesh of BlockSparseSolver is not symmetrized
        g = Gf(mesh=MeshDLRImTime(mesh), target_shape=[nf, nf])
        assert g.data.shape[0] == r, "the bath does not live on the DLR time nodes of (beta, lambda, eps)"
        g.data[:] = delta_tau
        rf = np.array([float(w) for w in make_gf_dlr(g).mesh])
        R_in = make_gf_dlr(g).data.copy()
        Z = np.array([complex(w) for w in make_gf_dlr_imfreq(g).mesh])
        sop = SumOfSimplePoles(rf / beta, R_in)
        F = sop(Z)
        itq = sop.get_imtime_quadrature(beta)
        passes, inst = [], []

        class Recording(sco.SumOfPolesCompression):
            def __init__(self, *args, **kwargs):
                inst.append(self)
                super().__init__(*args, **kwargs)

            def _print_pass(self, n_steps, poles, err, aaa_err, note=""):
                passes.append([int(n_steps), int(len(poles)), float(err), float(aaa_err)])

        orig, t0 = sco.SumOfPolesCompression, time.time()
        sco.SumOfPolesCompression = Recording
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                tdc = aq.TriqsDLRCompression(g, tol=tol, max_upwind_steps=steps, verbose=1)
            outcome, message = "ok", ""
        except ValueError as e:
            tdc, outcome, message = None, "failed", str(e)
        finally:
            sco.SumOfPolesCompression = orig
        elapsed = time.time() - t0

        def index_of(zs):
            idx = [int(np.argmin(np.abs(Z - z))) for z in zs]
            assert all(abs(Z[i] - z) <= 1e-12 * max(1.0, abs(z)) for i, z in zip(idx, zs)), "point not found in Z"
            return idx

        s_max = max([p[0] for p in passes], default=0)
        trace = []
        for s in range(1, s_max + 1):  # adapol.aaa with max_steps = s, tol = None, cleanup on
            bra = CBRA(f=np.array([]).reshape([0] + list(F.shape[1:])))
            Zc, Fc, R = Z.copy(), F.copy(), F.copy()
            for _ in range(s):
                Zc, Fc, R = bra.aaa_step(Zc, Fc, R)
            rec = {"support": index_of(bra.z), "weights": bra.w.copy(), "residual": float(bra.residual), "fitting": index_of(Zc),
                   "raw_poles": bra.poles_and_residues()[0]}
            log, n_removed = [], 1
            while n_removed > 0:
                poles, residues = bra.poles_and_residues()
                flagged = np.unique(np.concatenate((np.nonzero(np.max(np.abs(residues), axis=(1, 2)) < clean_res)[0],
                                                    np.nonzero(np.abs(poles.imag) > clean_imag)[0])))
                before = bra.z.copy()
                n_removed, Zc, Fc = bra.remove_froissart_doublets(Zc, Fc, tol=clean_res, imag_tol=clean_imag, verbose=False)
                removed = [z for z in before if len(bra.z) == 0 or np.min(np.abs(bra.z - z)) > 1e-12]
                log.append([flagged.tolist(), index_of(removed)])
                if len(bra.z) == 0:
                    break
            if len(bra.z):
                rec.update({"support_final": index_of(bra.z), "weights_final": bra.w.copy(), "residual_final": float(bra.residual),
                            "poles": bra.poles_and_residues()[0]})
            else:
                rec.update({"support_final": [], "weights_final": np.array([], dtype=complex), "residual_final": float(bra.residual), "poles": np.array([], dtype=complex)})
            rec["log"] = log
            trace.append(rec)
        cache = sorted(((n, v) for (n, nonl), v in (inst[0]._pipeline_cache if inst else {}).items() if not nonl))
        w_s, w_p = max(s_max, 1), max(2 * s_max - 1, 1)
        w_pass = max([len(v[0]) for _, v in cache], default=0)
        write_arr(base / "dlr_rf.txt", rf)
        write_arr(base / "coefs.txt", R_in.reshape(r, nf * nf))
        write_arr(base / "Z.txt", Z)
        write_arr(base / "F.txt", F.reshape(len(Z), nf * nf))
        write_arr(base / "quad_t.txt", itq.t_i)
        write_arr(base / "quad_w.txt", itq.w_i)
        write_arr(base / "aaa_support.txt", padded([t["support"] for t in trace], w_s))
        write_arr(base / "aaa_weights.txt", padded([t["weights"] for t in trace], w_s))
        write_arr(base / "aaa_residual.txt", np.array([t["residual"] for t in trace]))
        write_arr(base / "aaa_fitting.txt", padded([[1.0 if k in t["fitting"] else 0.0 for k in range(r)] for t in trace], r))
        write_arr(base / "aaa_raw_poles.txt", padded([t["raw_poles"] for t in trace], w_p))
        write_arr(base / "aaa_support_final.txt", padded([t["support_final"] for t in trace], w_s))
        write_arr(base / "aaa_weights_final.txt", padded([t["weights_final"] for t in trace], w_s))
        write_arr(base / "aaa_residual_final.txt", np.array([t["residual_final"] for t in trace]))
        write_arr(base / "aaa_counts.txt", np.array([[s + 1, len(t["support"]), len(t["support_final"]), len(t["raw_poles"]), len(t["poles"])]
                                                     for s, t in enumerate(trace)], dtype=float).reshape(len(trace), 5))
        write_arr(base / "aaa_poles.txt", padded([t["poles"] for t in trace], w_p))
        write_arr(base / "pass_steps.txt", np.array([n for n, _ in cache], dtype=float))
        write_arr(base / "pass_poles.txt", padded([v[0] for _, v in cache], max(w_pass, 1)))
        write_arr(base / "pass_error.txt", np.array([v[4] for _, v in cache]))
        write_arr(base / "pass_aaa_error.txt", np.array([v[3] for _, v in cache]))
        write_arr(base / "pass_counts.txt", np.array([[n, len(v[0]), int(v[4] < tol)] for n, v in cache], dtype=float).reshape(len(cache), 3))
        if tdc is not None:
            write_arr(base / "poles.txt", np.array(tdc.poles))
            write_arr(base / "residues.txt", np.array(tdc.residues).reshape(len(tdc.poles), nf * nf))
        summary = {"beta": beta, "lambda": lamb, "max_upwind_steps": steps, "tol": tol, "outcome": (1.0 if tdc is not None else 0.0),
                   "n_poles": (len(tdc.poles) if tdc is not None else -1.0),
                   "aaa_steps": (tdc.aaa_steps if tdc is not None else -1.0), "error": (tdc.error if tdc is not None else -1.0)}
        (base / "summary.txt").write_text("".join(f"{k} {v}\n" for k, v in summary.items()))
        info = {"generator": "gen_refs.py compress", "adapol": "deps/adapol of TRIQS/xca 35b0c59 (snapshot e601b82), TriqsDLRCompression as fit_hybridization calls it",
                "source": source, "beta": beta, "lambda": lamb, "eps": eps, "r": r, "n_flavor": nf, "tol": tol, "max_upwind_steps": steps,
                "outcome": outcome, "message": message, "n_poles": (int(len(tdc.poles)) if tdc is not None else None),
                "aaa_steps": (int(tdc.aaa_steps) if tdc is not None else None), "error": (float(tdc.error) if tdc is not None else None),
                "quadrature_lambda": float(itq.lamb), "passes": passes, "cleanup_log_last": (trace[-1]["log"] if trace else []), "time_s": elapsed,
                "files": {"dlr_rf": "DLR frequencies w_k scaled by beta", "coefs": "DLR coefficients of the bath (r x n*n), the residues of the input sum of poles",
                          "Z": "sample points i w_k / beta in the order of the DLR Matsubara mesh", "F": "the input sum of poles at Z",
                          "aaa_*": "row s = state after s AAA steps: support (indices into Z), weights, residual, fitting mask (1 = still a fitting point), raw poles (complex, sorted by real part); *_final = after the cleanup of Froissart doublets",
                          "aaa_counts": "row s = state after s+1 AAA steps: (steps, support points before the cleanup, after it, poles before, after)",
                          "pass_counts": "one row per pass: (AAA steps, poles, meets the tolerance)",
                          "pass_*": "one row per pass of the search over the step count: steps, real poles, error (imaginary time L2), AAA residual",
                          "poles, residues": "result of the search"}}
        write_json(base / "case.json", info)
        print(f"[compress/{name}] tol {tol:.0e}, {steps} steps budget: {outcome}, " + (f"{len(tdc.poles)} poles, {tdc.aaa_steps} AAA steps, error {tdc.error:.2e}, " if tdc is not None else "")
              + f"{len(passes)} passes, trace up to {s_max} steps, {elapsed:.1f}s", flush=True)

    for name, delta_tau, beta, lamb, tol, steps, source in baths:
        export(name, delta_tau, beta, lamb, tol, steps, source)


def export_case_summaries(base):
    """summary.txt of sc/m<M> and of ed in the layout of the committed references, from the case.json of a finished gen_case run."""
    info = json.loads((base / "case.json").read_text())
    for key, res in info["selfconsistent"].items():
        summary = {"eta": res["eta"], "diff_G": res["diff_G"], "n_ppsc_iter": res["n_ppsc_iter"], "tr_rho": res["tr_rho"],
                   "partition_function_from_ppgf": res["partition_function_from_ppgf"]}
        summary.update({f"obs_{k}": v for k, v in res["observables"].items()})
        write_summary(base / "sc" / key, summary)
    ed = info.get("ed") or {}
    lines = ["# exact diagonalization (pyed, the full Hamiltonian of the model) and the errors of the TRIQS/xca reference against it",
             "# G_tau_dense.txt: G(tau) on tau_dense.txt (2001 points from 0 to beta), columns (mu, kap) of the flavours, flattened"]
    lines += [f"obs_{k} {v!r}" for k, v in (ed.get("observables_full") or {}).items()]
    lines += [f"err_{key} {res['max_abs_err_G_vs_ed']!r}" for key, res in info["selfconsistent"].items() if "max_abs_err_G_vs_ed" in res]
    (base / "ed").mkdir(exist_ok=True)
    (base / "ed" / "summary.txt").write_text("\n".join(lines) + "\n")


NORMALIZATION_SCHEMES = ("classic", "root", "ode+classic", "ode+root", "odeG+classic", "odeG+root")


def solver_for(which, beta, eps=1e-10):
    """A fresh BlockSparseSolver with the exact-pole hybridization of the dimer or the Hubbard atom (the setups of gen_dimer / gen_hubbard)."""
    H_loc = dimer_hamiltonian()[0] if which == "dimer" else hubbard_models()[0]
    poles, coefs = dimer_delta_poles() if which == "dimer" else hubbard_delta_poles()
    lamb = 20.0 * beta
    S = BlockSparseSolver(H_loc=H_loc, beta=beta, w_max=lamb / beta, eps=eps, gf_struct=[["d", 2]], verbose=False)
    d = Dlr(beta, lamb, eps)
    S.fit_hybridization = lambda tol=None, compression=False, verbose=False: S.set_hybridization_poles_and_coefficients(poles, coefs)
    S.set_hybridization_poles_and_coefficients(poles, coefs)
    S.Delta_tau["d"].data[:] = np.einsum("ik,kab->iab", d.K(d.tau, poles), coefs.real)
    return S


def gen_norm(out, which, beta, max_order, schemes):
    """Self-consistent solutions of TRIQS/xca under the normalization schemes other than 'classic' (the sc/m<M> references
    are 'classic'), every solve started from the atomic ppgf with eta = 0: <case>/norm/<scheme>/m<M>/ with the files of
    sc/m<M>, a summary.txt that also holds the keys 'converged' and 'maxiter', and trace.txt with the 'iter = ' lines of
    the reference (iteration, diff_G, Z - 1, eta). 'root' gets at most 20 self-consistency iterations on the Hubbard atom,
    where Halley's method started at eta = 0 does not converge."""
    group = "dimer" if which == "dimer" else "hubbard"
    base = out / group / f"beta{beta:g}"
    base.mkdir(parents=True, exist_ok=True)
    observables = {"n0": n("d", 0), "n1": n("d", 1), "n0n1": n("d", 0) * n("d", 1)}
    tol = 1e-9
    for m in range(1, max_order + 1):
        for scheme in schemes:
            S = solver_for(which, beta)
            (ad, N) = (S.atom_diag, 4)
            maxiter = 20 if (which != "dimer" and scheme == "root") else 200
            S.eta = 0.0
            S.G = S.G0.copy()
            t1 = time.time()
            log = io.StringIO()
            with contextlib.redirect_stdout(log):
                S.solve(max_order=m, tol=tol, maxiter=maxiter, mix=1.0, verbose=True, normalization=scheme)
            trace = [ln for ln in log.getvalue().splitlines() if ln.startswith("iter = ")]
            out_dir = base / "norm" / scheme / f"m{m}"
            out_dir.mkdir(parents=True, exist_ok=True)
            write_arr(out_dir / "eta.txt", np.array([S.eta]))
            write_arr(out_dir / "G_nodes.txt", fock_assemble(ad, S.G, N))
            write_arr(out_dir / "sigma_nodes.txt", fock_assemble(ad, S.Sigma, N))
            write_arr(out_dir / "G_tau_nodes.txt", np.array(S.G_tau["d"].data))
            rho = S.many_body_density_matrix(S.G)
            summary = {"normalization": scheme, "eta": float(S.eta), "diff_G": float(S.diff_G), "converged": int(bool(S.diff_G < tol)),
                       "n_ppsc_iter": int(S.n_ppsc_iter), "maxiter": maxiter,
                       "tr_rho": float(sum(np.trace(mat).real for _, mat in rho)),
                       "partition_function_from_ppgf": float(S.partition_function_from_ppgf(S.G)),
                       **{f"obs_{k}": float(np.real(S.expectation_value(o))) for k, o in observables.items()}}
            write_summary(out_dir, summary)
            (out_dir / "trace.txt").write_text("".join(ln + "\n" for ln in trace))
            print(f"[{group}/beta{beta:g}] norm {scheme} order {m}: converged={summary['converged']}, {S.n_ppsc_iter} iterations, "
                  f"diff_G={S.diff_G:.2e}, eta={S.eta:+.12e}, {time.time() - t1:.1f}s", flush=True)


if __name__ == "__main__":
    # default output directory: generated data stays out of the source tree (target/ is ignored)
    out = Path(__file__).resolve().parents[2] / "target" / "triqs_xca_refs"
    what = sys.argv[1] if len(sys.argv) > 1 else "dlr"
    narg = len(sys.argv)
    # positional arguments after the case name: BETA MAXORDER [BARE_MAX] [OUT]
    if what == "dlr":
        gen_dlr(Path(sys.argv[2]) if narg > 2 else out)
    elif what == "dimer":
        gen_dimer(Path(sys.argv[5]) if narg > 5 else out, float(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]) if narg > 4 else int(sys.argv[3]))
    elif what == "eg_disc":
        gen_eg_disc(Path(sys.argv[5]) if narg > 5 else out, float(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]) if narg > 4 else int(sys.argv[3]))
    elif what == "eg_metal":
        # BETA MAXORDER [BARE_MAX] [OUT] [TOL]
        gen_eg_metal(Path(sys.argv[5]) if narg > 5 else out, float(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]) if narg > 4 else int(sys.argv[3]),
                     tol=float(sys.argv[6]) if narg > 6 else 1e-4)
    elif what in ("dmft1", "dmft2"):
        # BETA MAXORDER [DMFT_TOL] [OUT]
        gen_dmft(Path(sys.argv[5]) if narg > 5 else out, "single" if what == "dmft1" else "two", float(sys.argv[2]), int(sys.argv[3]),
                 dmft_tol=float(sys.argv[4]) if narg > 4 else 1e-7,
                 hyb_tol=float(__import__("os").environ["XCA_HYB_TOL"]) if "XCA_HYB_TOL" in __import__("os").environ else None)
    elif what == "compress":
        # [OUT] [SRC]
        gen_compress(Path(sys.argv[2]) if narg > 2 else out, Path(sys.argv[3]) if narg > 3 else None)
    elif what == "hubbard":
        # BETA MAXORDER [OUT]
        gen_hubbard(Path(sys.argv[4]) if narg > 4 else out, float(sys.argv[2]), int(sys.argv[3]))
    elif what == "corr":
        # WHICH(dimer|hubbard) BETA MAXORDER [OUT]
        gen_corr(Path(sys.argv[5]) if narg > 5 else out, sys.argv[2], float(sys.argv[3]), int(sys.argv[4]))
    elif what == "triangle":
        # BETA MAXORDER [BARE_MAX] [OUT]
        gen_triangle(Path(sys.argv[5]) if narg > 5 else out, float(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]) if narg > 4 else None)
    elif what == "norm":
        # WHICH(dimer|hubbard) BETA MAXORDER [OUT]: the five schemes other than 'classic'
        gen_norm(Path(sys.argv[5]) if narg > 5 else out, sys.argv[2], float(sys.argv[3]), int(sys.argv[4]), NORMALIZATION_SCHEMES[1:])
    else:
        sys.exit(__doc__)
