#!/usr/bin/env python3
"""Analysis and plotting for the XCA(1)/XCA(2) two-band Kanamori J-quench study."""
from __future__ import annotations

import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize
import numpy as np

ROOT = Path(__file__).resolve().parent
RES = ROOT / "results_xca"
FIG = ROOT / "figures_xca"
TAB = ROOT / "tables_xca"
FIG.mkdir(exist_ok=True)
TAB.mkdir(exist_ok=True)

C_WIDE = "#0072B2"
C_NARROW = "#D55E00"
C_METAL = "#009E73"
C_OSMP = "#E69F00"
C_MOTT = "#CC79A7"
C_GRAY = "#555555"
C_BLACK = "#111111"

REPS = [("Metal", 0.25), ("OSMP", 2.0), ("Mott", 4.0)]
REGIONS = [("Metal", 0.20, 0.70, C_METAL), ("OSMP", 0.70, 2.55, C_OSMP), ("Mott", 2.55, 4.10, C_MOTT)]


def qdir(u: float) -> Path:
    return RES / "xca1_quench" / f"U{u:.2f}"


def cdir(u: float) -> Path:
    return RES / "xca1_control" / f"U{u:.2f}"


def feqdir(u: float) -> Path:
    return RES / "eq_final_j0" / f"U{u:.2f}"


def setup_style() -> None:
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 9.5, "axes.labelsize": 9.5,
        "axes.titlesize": 10.0, "legend.fontsize": 8.0, "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5, "axes.linewidth": 0.8, "lines.linewidth": 1.45,
        "figure.dpi": 120, "savefig.dpi": 260, "axes.grid": True,
        "grid.alpha": 0.24, "grid.linewidth": 0.5, "legend.frameon": False,
    })


def load_eq(d: Path) -> dict[str, float]:
    lines = (d / "eq_obs.txt").read_text().splitlines()
    hdr = lines[0].lstrip("#").split()
    vals = lines[1].split()
    return {k: float(v) for k, v in zip(hdr, vals)}


def load_meta(d: Path) -> dict[str, str]:
    out = {}
    for line in (d / "meta.txt").read_text().splitlines():
        if "=" in line:
            k, v = line.split("=", 1)
            out[k.strip()] = v.strip()
    return out


def load_rt(d: Path) -> dict[str, np.ndarray]:
    arr = np.loadtxt(d / "rt_obs.txt")
    cols = ["tstp", "t", "n1", "n2", "m", "q", "d1", "d2", "e_int", "p13", "puu", "pud", "pdd", "p04"]
    return {c: arr[:, i] for i, c in enumerate(cols)}


def load_wigner_a0(d: Path):
    arr = np.loadtxt(d / "wigner_a0.dat")
    return arr[:, 0], arr[:, 1], arr[:, 2]


def load_spectra(d: Path, step: int):
    arr = np.loadtxt(d / "spectra.dat")
    m = arr[:, 0] == step
    if not np.any(m):
        raise ValueError(f"step {step} not in {d / 'spectra.dat'}")
    rows = arr[m]
    return rows[:, 1], rows[:, 2], rows[:, 3]


def load_scan() -> list[dict[str, float]]:
    out = []
    for d in sorted((RES / "xca1_scan").glob("U*")):
        if d.is_dir() and (d / "eq_obs.txt").exists():
            out.append(load_eq(d))
    return sorted(out, key=lambda r: r["u_eq"])


def load_xca2() -> dict[float, dict[str, float]]:
    out = {}
    for d in sorted((RES / "xca2_eq").glob("U*")):
        if d.is_dir() and (d / "eq_obs.txt").exists():
            r = load_eq(d)
            if r.get("converged", 1.0) > 0.5:
                out[round(r["u_eq"], 4)] = r
    return out


def clip_a0(x: float) -> float:
    return max(x, 1e-10)


def shade_regions(ax, label: bool = False) -> None:
    for name, lo, hi, col in REGIONS:
        ax.axvspan(lo, hi, color=col, alpha=0.09, lw=0)
        if label:
            ax.text(0.5 * (lo + hi), 0.95, name, transform=ax.get_xaxis_transform(),
                    ha="center", va="top", fontsize=8.5, color="#333333")


def mark_reps(ax) -> None:
    for _, u in REPS:
        ax.axvline(u, color=C_GRAY, ls=":", lw=0.8, alpha=0.8)


def fig01_phase_scan() -> None:
    scan = load_scan()
    xca2 = load_xca2()
    fig, axes = plt.subplots(2, 1, figsize=(6.6, 6.6), sharex=True)
    ax = axes[0]
    shade_regions(ax, label=True)
    us = [r["u_eq"] for r in scan]
    ax.semilogy(us, [clip_a0(r["a0_1"]) for r in scan], "o-", color=C_WIDE, label="wide band (orb 1)")
    ax.semilogy(us, [clip_a0(r["a0_2"]) for r in scan], "s-", color=C_NARROW, label="narrow band (orb 2)")
    if xca2:
        us2 = sorted(xca2)
        ax.semilogy(us2, [clip_a0(xca2[u]["a0_1"]) for u in us2], "o", mfc="none", ms=7, mew=1.2, color=C_WIDE, label="XCA(2) wide")
        ax.semilogy(us2, [clip_a0(xca2[u]["a0_2"]) for u in us2], "s", mfc="none", ms=7, mew=1.2, color=C_NARROW, label="XCA(2) narrow")
    mark_reps(ax)
    ax.set_ylabel(r"$A_0$ proxy  $-\beta G_m(\beta/2)/\pi$")
    ax.set_title(r"XCA(1) equilibrium scan: $t_1=4t_2$, $\beta=40$, $J/U=1/4$, half filling")
    ax.legend(ncol=2, loc="lower left", fontsize=7.3)
    ax = axes[1]
    shade_regions(ax)
    ax.semilogy(us, [r["d1"] for r in scan], "o-", color=C_WIDE, label="wide band $d_1$")
    ax.semilogy(us, [r["d2"] for r in scan], "s-", color=C_NARROW, label="narrow band $d_2$")
    if xca2:
        us2 = sorted(xca2)
        ax.semilogy(us2, [xca2[u]["d1"] for u in us2], "o", mfc="none", ms=7, mew=1.2, color=C_WIDE)
        ax.semilogy(us2, [xca2[u]["d2"] for u in us2], "s", mfc="none", ms=7, mew=1.2, color=C_NARROW)
    mark_reps(ax)
    ax.set_xlabel(r"$U/t_1$")
    ax.set_ylabel("orbital double occupancy $d_m$")
    ax.set_xlim(0.15, 4.10)
    ax.legend(ncol=2, loc="lower left")
    fig.tight_layout()
    fig.savefig(FIG / "fig01_equilibrium_phase_scan.png")
    plt.close(fig)


def fig02_eq_gloc() -> None:
    fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.4), sharex=True)
    for name, u in REPS:
        d = RES / "xca1_scan" / f"U{u:.2f}"
        arr = np.loadtxt(d / "eq_gloc.txt")
        tau = arr[:, 0]
        g1 = 0.5 * (arr[:, 1] + arr[:, 3])
        g2 = 0.5 * (arr[:, 5] + arr[:, 7])
        col = {"Metal": C_METAL, "OSMP": C_OSMP, "Mott": C_MOTT}[name]
        axes[0].semilogy(tau[1:-1], np.abs(g1[1:-1]), color=col, label=f"{name} ($U={u:g}$)")
        axes[1].semilogy(tau[1:-1], np.abs(g2[1:-1]), color=col)
    for ax, title in zip(axes, ["wide band (orb 1)", "narrow band (orb 2)"]):
        ax.set_xlabel(r"$\tau$")
        ax.set_title(title)
        ax.set_xlim(0, 40)
        ax.set_ylim(1e-9, 1.0)
    axes[0].set_ylabel(r"$|G_m(\tau)|$")
    axes[0].legend(loc="lower center", fontsize=7.5)
    fig.tight_layout()
    fig.savefig(FIG / "fig02_equilibrium_matsubara_gloc.png")
    plt.close(fig)


def fig03_quench_doublons() -> None:
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.2))
    for ax, (name, u) in zip(axes, REPS):
        rt = load_rt(qdir(u))
        t = rt["t"]
        ax.plot(t, rt["d1"], "-", color=C_WIDE, label=r"$d_1(t)$ wide")
        ax.plot(t, rt["d2"], "-", color=C_NARROW, label=r"$d_2(t)$ narrow")
        feq = load_eq(feqdir(u))
        ax.axhline(feq["d1"], color=C_WIDE, ls=":", lw=1.0)
        ax.axhline(feq["d2"], color=C_NARROW, ls=":", lw=1.0)
        ax.set_yscale("log")
        ax.set_title(f"{name} ($U={u:g}$)")
        ax.set_xlabel(r"$t\,t_1$")
        ax.set_xlim(0, t[-1])
    axes[0].set_ylabel("orbital double occupancy")
    axes[0].plot([], [], ":", color=C_GRAY, label=r"final $J=0$ eq.")
    h, l = axes[0].get_legend_handles_labels()
    # drop duplicates from the labelled curves, keep exactly one wide/narrow entry
    seen = {}
    for hh, ll in zip(h, l):
        if ll not in seen:
            seen[ll] = hh
    axes[0].legend(list(seen.values()), list(seen.keys()), loc="lower right", fontsize=6.4)
    fig.tight_layout()
    fig.savefig(FIG / "fig03_quench_orbital_doublons.png")
    plt.close(fig)


def fig04_quench_scan() -> None:
    scan = load_scan()
    fig, axes = plt.subplots(2, 2, figsize=(9.2, 6.8))
    cmap = plt.get_cmap("viridis")
    norm = Normalize(vmin=0.25, vmax=4.0)
    for r in scan:
        u = r["u_eq"]
        d = qdir(u)
        if not (d / "rt_obs.txt").exists():
            continue
        rt = load_rt(d)
        col = cmap(norm(u))
        axes[0, 0].plot(rt["t"], rt["d1"] - rt["d1"][0], color=col, lw=1.1)
        axes[0, 1].plot(rt["t"], rt["d2"] - rt["d2"][0], color=col, lw=1.1)
    axes[0, 0].set_title("wide band: change of double occupancy")
    axes[0, 1].set_title("narrow band: change of double occupancy")
    for ax in axes[0]:
        ax.set_xlabel(r"$t\,t_1$")
        ax.set_xlabel(r"$t\,t_1$")
    axes[0, 0].set_ylabel(r"$\Delta d_m(t)$")
    axes[0, 1].set_ylabel(r"$\Delta d_m(t)$")
    us, rel1, rel2, de, drift = [], [], [], [], []
    for r in scan:
        u = r["u_eq"]
        d = qdir(u)
        if not (d / "rt_obs.txt").exists():
            continue
        rt = load_rt(d)
        i = len(rt["t"]) - 1
        us.append(u)
        rel1.append((rt["d1"][i] - rt["d1"][0]) / rt["d1"][0])
        rel2.append((rt["d2"][i] - rt["d2"][0]) / rt["d2"][0])
        de.append(rt["e_int"][0] - r["e_int"])
        drift.append(rt["e_int"][i] - rt["e_int"][1])
    ax = axes[1, 0]
    shade_regions(ax)
    mark_reps(ax)
    ax.plot(us, rel1, "o-", color=C_WIDE, label=r"$\Delta d_1/d_1(0)$")
    ax.plot(us, rel2, "s-", color=C_NARROW, label=r"$\Delta d_2/d_2(0)$")
    ax.set_xlabel(r"$U/t_1$")
    ax.set_ylabel(r"relative change at $t=t_{\max}$")
    ax.set_title("relative double-occupancy change")
    ax.legend(loc="upper left")
    ax = axes[1, 1]
    shade_regions(ax)
    mark_reps(ax)
    ax.plot(us, de, "o-", color=C_BLACK, label=r"$(H_f-H_i)_{\rm eq}$")
    ax.plot(us, drift, "s-", color=C_GRAY, label=r"$E_{\rm int}(t_{\max})-E_{\rm int}(0^+)$")
    ax.axhline(0, color=C_GRAY, lw=0.5)
    ax.set_xlabel(r"$U/t_1$")
    ax.set_ylabel("energy change")
    ax.set_title("quench energy and interaction-energy drift")
    ax.legend(loc="lower left")
    sm = ScalarMappable(norm=norm, cmap=cmap)
    sm.set_array([])
    cbar = fig.colorbar(sm, ax=axes[0, 1], pad=0.02, fraction=0.05)
    cbar.set_label(r"$U/t_1$")
    fig.tight_layout()
    fig.savefig(FIG / "fig04_quench_scan_systematics.png")
    plt.close(fig)


def fig05_multiplets() -> None:
    fig, axes = plt.subplots(1, 3, figsize=(10.4, 3.2), sharey=True)
    for ax, (name, u) in zip(axes, REPS):
        rt = load_rt(qdir(u))
        t = rt["t"]
        ax.semilogy(t, rt["p13"], color="#0072B2", label=r"$p_{13}$")
        ax.semilogy(t, rt["puu"], color="#009E73", label=r"$p_{uu}$")
        ax.semilogy(t, rt["pud"], color="#E69F00", label=r"$p_{ud}$")
        ax.semilogy(t, rt["pdd"], color="#D55E00", label=r"$p_{dd}$")
        ax.set_title(f"{name} ($U={u:g}$)")
        ax.set_xlabel(r"$t\,t_1$")
        ax.set_xlim(0, t[-1])
        ax.set_ylim(1e-5, 1.0)
    axes[0].set_ylabel("multiplet population")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, ncol=4, loc="lower center", bbox_to_anchor=(0.5, 0.0))
    fig.tight_layout(rect=[0, 0.08, 1, 1])
    fig.savefig(FIG / "fig05_multiplet_dynamics.png")
    plt.close(fig)


def fig06_wigner_time() -> None:
    fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.5))
    for name, u in REPS:
        col = {"Metal": C_METAL, "OSMP": C_OSMP, "Mott": C_MOTT}[name]
        qd, cd = qdir(u), cdir(u)
        if not (cd / "wigner_a0.dat").exists():
            continue
        tq, a1q, a2q = load_wigner_a0(qd)
        tc, a1c, a2c = load_wigner_a0(cd)
        h = float(load_meta(qd)["h"])
        axes[0].plot(tq * h, a1q, "-", color=col, label=f"{name} quench")
        axes[0].plot(tc * h, a1c, "--", color=col, alpha=0.8)
        axes[1].plot(tq * h, a2q, "-", color=col, label=f"{name} quench")
        axes[1].plot(tc * h, a2c, "--", color=col, alpha=0.8)
    for ax, title in zip(axes, ["wide band", "narrow band"]):
        ax.set_xlabel(r"$t\,t_1$")
        ax.set_ylabel(r"Wigner $A_m(\omega=0,t)$")
        ax.set_title(title)
    axes[0].plot([], [], "-", color=C_GRAY, label="quench")
    axes[0].plot([], [], "--", color=C_GRAY, label="no-quench control")
    axes[0].legend(loc="center right", fontsize=7.2)
    fig.tight_layout()
    fig.savefig(FIG / "fig06_wigner_weight_at_fermi_level.png")
    plt.close(fig)


def fig07_spectra() -> None:
    step = 180
    fig, axes = plt.subplots(1, 3, figsize=(10.4, 3.3), sharey=True)
    for ax, (name, u) in zip(axes, REPS):
        wq, a1q, a2q = load_spectra(qdir(u), step)
        wc, a1c, a2c = load_spectra(cdir(u), step)
        ax.plot(wq, a1q, "-", color=C_WIDE, label="wide quench")
        ax.plot(wc, a1c, "--", color=C_WIDE, label="wide control")
        ax.plot(wq, a2q, "-", color=C_NARROW, label="narrow quench")
        ax.plot(wc, a2c, "--", color=C_NARROW, label="narrow control")
        ax.axvline(0.0, color=C_GRAY, lw=0.6, ls=":")
        ax.set_title(f"{name} ($U={u:g}$)")
        ax.set_xlabel(r"$\omega/t_1$")
        ax.set_xlim(-5, 5)
    axes[0].set_ylabel(r"$A_m(\omega)$")
    axes[0].legend(loc="upper right", fontsize=7.2)
    fig.tight_layout()
    fig.savefig(FIG / "fig07_wigner_spectra_quench_vs_control.png")
    plt.close(fig)


def fig08_energy() -> None:
    fig, axes = plt.subplots(1, 3, figsize=(10.2, 3.25))
    for ax, (name, u) in zip(axes, REPS):
        qd = qdir(u)
        rt = load_rt(qd)
        ek = np.loadtxt(qd / "ekin.dat")
        t = ek[:, 1]
        eint = rt["e_int"]
        ekin = ek[:, 4]
        etot = eint + ekin
        ax.plot(t, eint, color=C_NARROW, label=r"$E_{\rm int}(t)$")
        ax.plot(t, ekin, color=C_WIDE, label=r"$E_{\rm kin}(t)$")
        ax.plot(t, etot, color=C_BLACK, lw=1.8, label=r"$E_{\rm int}+E_{\rm kin}$")
        ax.set_title(f"{name} ($U={u:g}$)")
        ax.set_xlabel(r"$t\,t_1$")
        ax.set_xlim(0, t[-1])
        m = t >= 1.0
        drift = np.max(np.abs(etot[m] - etot[m][0]))
        ax.text(0.03, 0.95, f"max drift (t>=1): {drift:.2e}", transform=ax.transAxes,
                va="top", fontsize=7.5, color=C_GRAY)
    axes[0].set_ylabel("energy per site")
    axes[0].legend(loc="center right", fontsize=7.2)
    fig.tight_layout()
    fig.savefig(FIG / "fig08_energy_conservation.png")
    plt.close(fig)


def fig09_xca2() -> None:
    scan = load_scan()
    xca2 = load_xca2()
    if not xca2:
        return
    fig, axes = plt.subplots(1, 2, figsize=(8.8, 3.5))
    us = [r["u_eq"] for r in scan]
    ax = axes[0]
    ax.semilogy(us, [clip_a0(r["a0_1"]) for r in scan], "-", color=C_WIDE, label="XCA(1) wide")
    ax.semilogy(us, [clip_a0(r["a0_2"]) for r in scan], "-", color=C_NARROW, label="XCA(1) narrow")
    us2 = sorted(xca2)
    ax.semilogy(us2, [clip_a0(xca2[u]["a0_1"]) for u in us2], "o", mfc="none", ms=7, mew=1.3, color=C_WIDE, label="XCA(2) wide")
    ax.semilogy(us2, [clip_a0(xca2[u]["a0_2"]) for u in us2], "s", mfc="none", ms=7, mew=1.3, color=C_NARROW, label="XCA(2) narrow")
    shade_regions(ax)
    ax.set_xlabel(r"$U/t_1$")
    ax.set_ylabel(r"$A_0$ proxy")
    ax.set_title("XCA(1) vs XCA(2): low-energy weight")
    ax.legend(ncol=2, fontsize=6.8)
    ax = axes[1]
    ax.semilogy(us, [r["d1"] for r in scan], "-", color=C_WIDE, label="XCA(1) wide")
    ax.semilogy(us, [r["d2"] for r in scan], "-", color=C_NARROW, label="XCA(1) narrow")
    ax.semilogy(us2, [xca2[u]["d1"] for u in us2], "o", mfc="none", ms=7, mew=1.3, color=C_WIDE, label="XCA(2) wide")
    ax.semilogy(us2, [xca2[u]["d2"] for u in us2], "s", mfc="none", ms=7, mew=1.3, color=C_NARROW, label="XCA(2) narrow")
    shade_regions(ax)
    ax.set_xlabel(r"$U/t_1$")
    ax.set_ylabel("orbital double occupancy")
    ax.set_title("XCA(1) vs XCA(2): double occupancy")
    ax.legend(ncol=2, fontsize=6.8)
    fig.tight_layout()
    fig.savefig(FIG / "fig09_xca2_equilibrium_crosscheck.png")
    plt.close(fig)


def fig10_validation() -> None:
    scan = {round(r["u_eq"], 4): r for r in load_scan()}
    old_dir = ROOT / "results" / "scan_nca"
    if not old_dir.exists():
        return
    rows = []
    for d in sorted(old_dir.glob("U*")):
        if (d / "eq_obs.txt").exists():
            r = load_eq(d)
            u = round(r["u_eq"], 4)
            if u in scan:
                rows.append((u, r, scan[u]))
    if not rows:
        return
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.4))
    us = [r[0] for r in rows]
    for j, key, ax, lab in [(0, "d1", axes[0], "wide"), (1, "d2", axes[0], "narrow")]:
        col = C_WIDE if key == "d1" else C_NARROW
        ax.semilogy(us, [r[1][key] for r in rows], "o", mfc="none", color=col, label=f"Ppsc NCA {lab}")
        ax.semilogy(us, [r[2][key] for r in rows], "-", color=col, label=f"XCA(1) {lab}")
    axes[0].set_xlabel(r"$U/t_1$"); axes[0].set_ylabel("orbital double occupancy")
    axes[0].set_title("XCA(1) vs Ppsc NCA (ntau=256)")
    axes[0].legend(ncol=2, fontsize=7)
    for key, col, lab in [("a0_1", C_WIDE, "wide"), ("a0_2", C_NARROW, "narrow")]:
        axes[1].semilogy(us, [clip_a0(r[1][key]) for r in rows], "o", mfc="none", color=col, label=f"Ppsc {lab}")
        axes[1].semilogy(us, [clip_a0(r[2][key]) for r in rows], "-", color=col, label=f"XCA(1) {lab}")
    axes[1].set_xlabel(r"$U/t_1$"); axes[1].set_ylabel(r"$A_0$ proxy")
    axes[1].set_title("XCA(1) vs Ppsc NCA: A0 proxy")
    axes[1].legend(ncol=2, fontsize=7)
    fig.tight_layout()
    fig.savefig(FIG / "fig10_validation_xca1_vs_ppsc.png")
    plt.close(fig)


def write_tables() -> None:
    scan = load_scan()
    if scan:
        cols = ["u_eq", "j_eq", "nu", "n1", "n2", "d1", "d2", "e_int", "a0_1", "a0_2", "p13", "puu", "pud", "pdd", "p04", "converged", "iterations"]
        with (TAB / "equilibrium_xca1_scan.csv").open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
            w.writeheader()
            for r in scan:
                w.writerow(r)
    xca2 = load_xca2()
    if xca2:
        cols = ["u_eq", "j_eq", "n1", "n2", "d1", "d2", "e_int", "a0_1", "a0_2", "p13", "puu", "pud", "pdd", "p04", "converged", "iterations"]
        with (TAB / "equilibrium_xca2_metal_osmp.csv").open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
            w.writeheader()
            for u in sorted(xca2):
                w.writerow(xca2[u])
    rows = []
    for r in scan:
        u = r["u_eq"]
        d = qdir(u)
        if not (d / "rt_obs.txt").exists() or not (d / "meta.txt").exists():
            continue
        rt = load_rt(d)
        meta = load_meta(d)
        i = len(rt["t"]) - 1
        rows.append({
            "u_eq": u, "j_eq": r["j_eq"], "d1_0": rt["d1"][0], "d2_0": rt["d2"][0],
            "d1_end": rt["d1"][i], "d2_end": rt["d2"][i],
            "rel_d1": (rt["d1"][i] - rt["d1"][0]) / rt["d1"][0],
            "rel_d2": (rt["d2"][i] - rt["d2"][0]) / rt["d2"][0],
            "pdd_0": rt["pdd"][0], "pdd_end": rt["pdd"][i],
            "e_int_0": rt["e_int"][0], "e_int_end": rt["e_int"][i],
            "eq_e_int": r["e_int"], "delta_e_quench": rt["e_int"][0] - r["e_int"],
            "t_end": rt["t"][i], "elapsed_s": meta.get("elapsed_s", ""),
        })
    if rows:
        cols = list(rows[0].keys())
        with (TAB / "quench_xca1_summary.csv").open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=cols)
            w.writeheader()
            w.writerows(rows)
    # validation against old Ppsc NCA scan
    old_dir = ROOT / "results" / "scan_nca"
    val = []
    if old_dir.exists():
        by_u = {round(r["u_eq"], 4): r for r in scan}
        for d in sorted(old_dir.glob("U*")):
            if not (d / "eq_obs.txt").exists():
                continue
            rp = load_eq(d)
            u = round(rp["u_eq"], 4)
            if u in by_u:
                rx = by_u[u]
                val.append({"u_eq": u, "d1_xca1": rx["d1"], "d1_ppsc": rp["d1"],
                            "d2_xca1": rx["d2"], "d2_ppsc": rp["d2"],
                            "a0_1_xca1": rx["a0_1"], "a0_1_ppsc": rp["a0_1"],
                            "a0_2_xca1": rx["a0_2"], "a0_2_ppsc": rp["a0_2"]})
    if val:
        with (TAB / "validation_xca1_vs_ppsc_nca.csv").open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(val[0].keys()))
            w.writeheader()
            w.writerows(val)


def main() -> None:
    setup_style()
    fig01_phase_scan()
    fig02_eq_gloc()
    fig03_quench_doublons()
    fig04_quench_scan()
    fig05_multiplets()
    fig06_wigner_time()
    fig07_spectra()
    fig08_energy()
    fig09_xca2()
    fig10_validation()
    write_tables()
    print("wrote XCA figures to", FIG)
    print("wrote XCA tables to", TAB)


if __name__ == "__main__":
    main()
