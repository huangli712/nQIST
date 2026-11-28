"""Verify reference cases from the files on disk (independent of the generator's own bookkeeping).

    python -u verify_case.py <case_dir> [<case_dir> ...]

XCA cases (dimer, e_g, dmft): file shapes, canonical fundamental operators, ascending nodes, topologies and signs against an
independent enumeration, cumulative = sum of increments, increment = sum of topology raw values times their prefactors,
sign identities, ppgf convergence, monotone errors against ED when present.
DLR cases: node mapping, basis matrix, test functions, reflection, time-ordered convolution against the closed form,
inner-product matrix against a trapezoid Gram matrix.
"""
import json
import re
import sys
from pathlib import Path

import numpy as np

COUNTS = {1: 1, 2: 1, 3: 4, 4: 27, 5: 248, 6: 2830}   # OEIS A000699, indexed from the empty diagram


def read_c(path):
    path = Path(path)
    if not path.exists():
        return None
    re_part = np.loadtxt(path, ndmin=2)
    pim = path.with_name(path.stem + ".im" + path.suffix)
    im_part = np.loadtxt(pim, ndmin=2) if pim.exists() else 0.0
    return re_part + 1j * im_part


def rel(a, b):
    return float(np.abs(a - b).max() / max(float(np.abs(b).max()), 1e-300))


def order_of(m):
    """Order number from a case.json key ('m3' or 3)."""
    s = str(m)
    return int(s[1:]) if s.startswith("m") else int(s)


# ---------------------------------------------------------------- independent topology enumeration

def crossing(p, q):
    return p[0] < q[0] < p[1] < q[1] or q[0] < p[0] < q[1] < p[1]


def is_connected(pairs):
    seen, changed = {0}, True
    while changed:
        changed = False
        for j, q in enumerate(pairs):
            if j not in seen and any(crossing(pairs[i], q) for i in seen):
                seen.add(j)
                changed = True
    return len(seen) == len(pairs)


def connected_pairings(m):
    out = []

    def rec(pairs, remaining):
        if not remaining:
            ps = sorted(pairs)
            flat = [x for p in ps for x in p]
            inv = sum(1 for i in range(len(flat)) for j in range(i + 1, len(flat)) if flat[i] > flat[j])
            if is_connected(ps):
                out.append(((-1) ** inv, tuple(tuple(p) for p in ps)))
            return
        a = remaining[0]
        for b in remaining[1:]:
            rec(pairs + [(a, b)], [x for x in remaining if x != a and x != b])

    rec([], list(range(2 * m)))
    return out


# ---------------------------------------------------------------- XCA cases

def verify_xca(base):
    problems, notes = [], []
    info = json.load(open(base / "case.json"))
    if info.get("stage_completed") != "all":
        problems.append("stage_completed = %r" % (info.get("stage_completed"),))
    r, N, nf = info["r"], info["N_fock"], len(info["flavors"])
    nd, beta = info["n_dense"], info["beta"]

    def load(name, shape, where=base):
        a = read_c(where / name)
        if a is None:
            problems.append("missing %s" % name)
            return None
        if a.shape != (shape[0], shape[1] * shape[2]):
            problems.append("%s: shape %s, expected %s" % (name, a.shape, shape))
            return None
        return a.reshape(shape)

    H = load("H_loc.txt", (N, N, 1))
    if H is not None and np.abs(H[:, :, 0] - H[:, :, 0].conj().T).max() > 1e-12 * max(1.0, float(np.abs(H).max())):
        problems.append("H_loc is not Hermitian")
    cs = [load("fundamental_%d.txt" % a, (N, N, 1)) for a in range(nf)]
    if all(c is not None for c in cs):
        eye = np.eye(N)
        for a in range(nf):
            for b in range(nf):
                ca, cb = cs[a][:, :, 0], cs[b][:, :, 0]
                ac = ca @ cb.conj().T + cb.conj().T @ ca
                if np.abs(ac - eye * (a == b)).max() > 1e-12:
                    problems.append("fundamental operators %d,%d violate the canonical anticommutator" % (a, b))
    tau = load("tau.txt", (r, 1, 1))
    if tau is not None:
        tau = tau[:, 0, 0].real
        if tau[0] < 0 or tau[-1] > beta or np.any(np.diff(tau) <= 0):
            problems.append("tau nodes not ascending inside [0, beta]: %g, %g" % (tau[0], tau[-1]))
        notes.append("nodes: tau[0] = %.6g, tau[-1] = %.10g (beta = %g): endpoints %s" % (
            tau[0], tau[-1], beta, "included" if (tau[0] == 0 and tau[-1] == beta) else "NOT included, use the DLR representation there"))
    load("G0_nodes.txt", (r, N, N))
    load("delta_nodes.txt", (r, nf, nf))
    load("tau_dense.txt", (nd + 1, 1, 1))
    tops = {}
    for e in info.get("topologies", []):
        tops.setdefault((e["where"], int(e["order"])), []).append(e)
    stages = (["bare"] if info.get("max_order_bare", 0) > 0 else []) + ["sc/m%d" % m for m in range(1, info["max_order_selfconsistent"] + 1)]
    for st in stages:
        M = info["max_order_bare"] if st == "bare" else int(st.split("m")[1])
        d = base / st
        if not d.is_dir():
            problems.append("missing stage directory %s" % st)
            continue
        cums = [load("sig_cum_m%d.txt" % m, (r, N, N), d) for m in range(1, M + 1)]
        incs = [load("sig_inc_m%d.txt" % m, (r, N, N), d) for m in range(1, M + 1)]
        cumg = [load("g_cum_m%d.txt" % m, (r, nf, nf), d) for m in range(1, M + 1)]
        incg = [load("g_inc_m%d.txt" % m, (r, nf, nf), d) for m in range(1, M + 1)]
        if st == "bare":
            for m in range(1, M + 1):
                load("g_cum_m%d_dense.txt" % m, (nd + 1, nf, nf), d)
                load("g_inc_m%d_dense.txt" % m, (nd + 1, nf, nf), d)
        if all(x is not None for x in cums + incs):
            for m in range(1, M + 1):
                if rel(sum(incs[:m]), cums[m - 1]) > 1e-9:
                    problems.append("%s: sigma cumulative order %d != sum of increments" % (st, m))
        if all(x is not None for x in cumg + incg):
            for m in range(1, M + 1):
                if rel(sum(incg[:m]), cumg[m - 1]) > 1e-9:
                    problems.append("%s: G cumulative order %d != sum of increments" % (st, m))
        for m in range(1, M + 1):
            entries = tops.get((st, m), [])
            if len(entries) != COUNTS.get(m, len(entries)):
                problems.append("%s order %d: %d topologies, expected %s" % (st, m, len(entries), COUNTS.get(m)))
            if m in COUNTS:
                mine = sorted(connected_pairings(m))
                theirs = sorted((int(e["sign"]), tuple(tuple(p) for p in e["pairing"])) for e in entries)
                if mine != theirs:
                    problems.append("%s order %d: topologies/signs differ from the independent enumeration" % (st, m))
            for e in entries:
                if e["sigma_prefactor"] != -int(e["sign"]) or e["g_prefactor"] != ((-1) ** m) * int(e["sign"]):
                    problems.append("%s order %d topology %d: inconsistent prefactors" % (st, m, e["index"]))
            rs = [load("sigma_m%d_topo%d_raw.txt" % (m, e["index"]), (r, N, N), d) for e in entries]
            rg = [load("g_m%d_topo%d_raw.txt" % (m, e["index"]), (r, nf, nf), d) for e in entries]
            if entries and incs[m - 1] is not None and all(x is not None for x in rs):
                tot = sum(e["sigma_prefactor"] * x for e, x in zip(entries, rs))
                if rel(tot, incs[m - 1]) > 1e-6:
                    problems.append("%s order %d: sum of raw sigma topologies != increment (rel %.2e)" % (st, m, rel(tot, incs[m - 1])))
            if entries and incg[m - 1] is not None and all(x is not None for x in rg):
                tot = sum(e["g_prefactor"] * x for e, x in zip(entries, rg))
                if rel(tot, incg[m - 1]) > 1e-6:
                    problems.append("%s order %d: sum of raw G topologies != increment (rel %.2e)" % (st, m, rel(tot, incg[m - 1])))
        if st != "bare":
            load("eta.txt", (1, 1, 1), d)
            Sig = load("sigma_nodes.txt", (r, N, N), d)
            Gp = load("G_nodes.txt", (r, N, N), d)
            Gt = load("G_tau_nodes.txt", (r, nf, nf), d)
            load("G_tau_dense.txt", (nd + 1, nf, nf), d)
            if Sig is not None and cums and cums[-1] is not None:
                notes.append("%s: solver Sigma vs Sigma[final G] rel %.1e" % (st, rel(Sig, cums[-1])))
            if Gt is not None and cumg and cumg[-1] is not None:
                notes.append("%s: solver G_tau vs G[final G] rel %.1e" % (st, rel(Gt, cumg[-1])))
            gd = load("G_tau_dense.txt", (nd + 1, nf, nf), d)
            if gd is not None:
                notes.append("%s: dense G_aa(0) = %s (exact -(1 - <n_a>)); G_aa(beta) = %s (exact -<n_a>)" % (
                    st, np.array2string(np.diag(gd[0].real), precision=6), np.array2string(np.diag(gd[-1].real), precision=6)))
            if Gp is not None and tau is not None and tau[-1] == beta:
                notes.append("%s: -Tr G_pp(beta) = %.10f" % (st, -np.trace(Gp[-1]).real))
    for key, chk in info.get("sign_checks", {}).items():
        if chk["sigma_rel"] > 1e-6 or chk["g_rel"] > 1e-6:
            problems.append("sign identity %s: sigma_rel %.2e, g_rel %.2e" % (key, chk["sigma_rel"], chk["g_rel"]))
    sc = info.get("selfconsistent", {})
    errs = [(order_of(m), res["max_abs_err_G_vs_ed"], res["l2_err_G_vs_ed"]) for m, res in sc.items() if "max_abs_err_G_vs_ed" in res]
    if info.get("ed") is not None and len(errs) < len(sc):
        problems.append("ED reference present but some orders lack an error")
    for (m1, e1, l1), (m2, e2, l2) in zip(errs, errs[1:]):
        if not (e2 < e1 and l2 < l1):
            problems.append("error against ED does not decrease from order %d to %d: %.3e -> %.3e" % (m1, m2, e1, e2))
    for m, res in sc.items():
        if res["diff_G"] > 10 * info["ppsc_tol"]:
            problems.append("order %s: ppgf diff_G %.2e exceeds 10 x tol" % (m, res["diff_G"]))
        if abs(res["tr_rho"] - 1) > 1e-6:
            problems.append("order %s: Tr rho = %r" % (m, res["tr_rho"]))
    return info, problems, notes


# ---------------------------------------------------------------- DLR cases

def verify_dlr(base):
    problems, notes = [], []
    info = json.load(open(base / "case.json"))
    r, beta = info["r"], info["beta"]
    tdp_file = read_c(base / "tau_dense.txt")
    nd = (len(tdp_file) - 1) if tdp_file is not None else 0

    def load(name, shape):
        a = read_c(base / name)
        if a is None:
            problems.append("missing %s" % name)
            return None
        if a.shape != (shape[0], shape[1] * shape[2]):
            problems.append("%s: shape %s, expected %s" % (name, a.shape, shape))
            return None
        return a.reshape(shape)

    def K(t, w):
        w = np.atleast_1d(np.asarray(w, dtype=float))
        return -np.exp(-np.outer(np.asarray(t, dtype=float), w)) / (1 + np.exp(-beta * w))[None, :]

    tau = load("tau.txt", (r, 1, 1))
    xraw = load("itnodes_raw.txt", (r, 1, 1))
    rf = load("rfnodes.txt", (r, 1, 1))
    if tau is None or xraw is None or rf is None:
        return info, problems, notes
    tau, xraw, rf = tau[:, 0, 0].real, xraw[:, 0, 0].real, rf[:, 0, 0].real
    x = np.where(xraw < 0, xraw + 1, xraw)
    if np.abs(x * beta - tau).max() > 1e-13 * beta:
        problems.append("tau != (x mod 1) * beta on the nodes")
    if tau[0] < 0 or tau[-1] > beta or np.any(np.diff(tau) <= 0):
        problems.append("tau nodes not ascending inside [0, beta]")
    notes.append("nodes: tau[0] = %.6g, tau[-1] = %.10g (beta = %g)" % (tau[0], tau[-1], beta))
    def phi(t):
        # basis functions phi_k(x) = -exp(-rf_k x)/(1 + exp(-rf_k)), x = t/beta in [0,1], rf = scaled frequencies; overflow-safe form
        x = np.asarray(t, dtype=float) / beta
        lo, hi = np.minimum(rf, 0.0), np.maximum(rf, 0.0)
        return -np.exp(-np.outer(x, rf) + lo[None, :]) / (np.exp(lo) + np.exp(-hi))[None, :]

    cf2it = load("cf2it.txt", (r, r, 1))
    if cf2it is not None:
        notes.append("cf2it vs analytic basis: %.1e" % rel(cf2it[:, :, 0].real, phi(tau)))
    t2 = info["test_functions"]
    k1 = int(re.search(r"poles\[(\d+)\]", t2["f1"]).group(1))
    poles2 = np.array(t2["f2"]["poles"], dtype=float)
    wts2 = np.array(t2["f2"]["weights"], dtype=float)
    f1 = K(tau, [rf[k1] / beta])[:, 0]
    f2 = K(tau, poles2) @ wts2
    for name, ref in (("f1_nodes.txt", f1), ("f2_nodes.txt", f2), ("f2_reflect_nodes.txt", K(beta - tau, poles2) @ wts2)):
        a = load(name, (r, 1, 1))
        if a is not None:
            notes.append("%s vs analytic: %.1e" % (name, rel(a[:, 0, 0].real, ref)))
    coefs = load("f2_coefs.txt", (r, 1, 1))
    if coefs is not None and cf2it is not None:
        notes.append("cf2it @ f2_coefs vs f2_nodes: %.1e" % rel(cf2it[:, :, 0] @ coefs[:, 0, 0], f2))
    conv = load("conv_f1_f2_nodes.txt", (r, 1, 1))
    convx = load("conv_f1_f2_nodes_exact.txt", (r, 1, 1))
    a1 = rf[k1] / beta
    fa = 1 + np.exp(-beta * a1)
    ex = np.zeros(r)
    for b_, wt in zip(poles2, wts2):
        fb = 1 + np.exp(-beta * b_)
        ex += wt * ((tau * np.exp(-a1 * tau) / fa**2) if a1 == b_ else
                    ((-np.exp(-a1 * tau)) - (-np.exp(-b_ * tau))) / (a1 - b_) / (fa * fb))
    if conv is not None:
        notes.append("convolve vs closed form: %.1e" % rel(conv[:, 0, 0].real, ex))
    if convx is not None:
        notes.append("conv exact file vs closed form: %.1e" % rel(convx[:, 0, 0].real, ex))
    ipm = load("ipmat.txt", (r, r, 1))
    tdp = load("tau_dense.txt", (nd + 1, 1, 1))
    if ipm is not None and tdp is not None:
        td = tdp[:, 0, 0].real
        phid = phi(td)
        gram = np.array([[np.trapezoid(phid[:, i] * phid[:, j], td) for j in range(r)] for i in range(r)]) / beta
        notes.append("ipmat vs trapezoid Gram: %.1e" % rel(ipm[:, :, 0].real, gram))
    return info, problems, notes


if __name__ == "__main__":
    bad = 0
    for case in sys.argv[1:]:
        base = Path(case)
        info = json.load(open(base / "case.json"))
        if "selfconsistent" in info or "topologies" in info:
            info, problems, notes = verify_xca(base)
            sc = info.get("selfconsistent", {})
            print("== %s: XCA case, stage=%s, r=%d, N=%d, flavors=%d, ppsc tol=%g" % (
                case, info.get("stage_completed"), info["r"], info["N_fock"], len(info["flavors"]), info["ppsc_tol"]))
            for m in sorted(sc, key=order_of):
                res = sc[m]
                extra = ", max|G-G_ED|=%.3e" % res["max_abs_err_G_vs_ed"] if "max_abs_err_G_vs_ed" in res else ""
                print("   order %s: eta=%+.8f, %d it, diff_G=%.1e, Tr rho=%.10f%s" % (
                    m, res["eta"], res["n_ppsc_iter"], res["diff_G"], res["tr_rho"], extra))
        else:
            info, problems, notes = verify_dlr(base)
            print("== %s: DLR case, beta=%g, lambda=%g, eps=%g, r=%d" % (case, info["beta"], info["lambda"], info["eps"], info["r"]))
        for n in notes:
            print("   note: %s" % n)
        if problems:
            bad += 1
            for p in problems:
                print("   PROBLEM: %s" % p)
        else:
            print("   OK")
    print("VERIFY_DONE" + (" (problems found)" if bad else " (all OK)"))
