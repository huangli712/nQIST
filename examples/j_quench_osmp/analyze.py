#!/usr/bin/env python3
"""Analysis and plotting for the two-band Kanamori J-quench study.

Reads the run directories under results/ and writes the figures under
figures/ plus CSV summary tables under tables/.
"""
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
RES = ROOT / "results"
FIG = ROOT / "figures"
TAB = ROOT / "tables"
FIG.mkdir(exist_ok=True)
TAB.mkdir(exist_ok=True)

# Colour-blind friendly palette.
C_WIDE = "#0072B2"
C_NARROW = "#D55E00"
C_METAL = "#009E73"
C_OSMP = "#E69F00"
C_MOTT = "#CC79A7"
C_GRAY = "#555555"
C_BLACK = "#111111"

REPS = [
    ("Metal", 0.25),
    ("OSMP", 2.0),
    ("Mott", 4.0),
]
REGIONS = [
    ("Metal", 0.20, 0.70, C_METAL),
    ("OSMP", 0.70, 2.55, C_OSMP),
    ("Mott", 2.55, 4.10, C_MOTT),
]

# Quench data directory naming: U=0.25 -> U0.25, U=2 -> U2.00.
def qdir(u: float) -> Path:
    return RES / "nca_quench" / f"U{u:.2f}"


def cdir(u: float) -> Path:
    return RES / "nca_control" / f"U{u}"


def feqdir(u: float) -> Path:
    return RES / "eq_final_j0" / f"U{u}"


def ekindir(u: float) -> Path:
    return RES / "nca_quench_ekin" / f"U{u}"


def setup_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9.5,
            "axes.labelsize": 9.5,
            "axes.titlesize": 10.0,
            "legend.fontsize": 8.0,
            "xtick.labelsize": 8.5,
            "ytick.labelsize": 8.5,
            "axes.linewidth": 0.8,
            "lines.linewidth": 1.45,
            "figure.dpi": 120,
            "savefig.dpi": 260,
            "axes.grid": True,
            "grid.alpha": 0.24,
            "grid.linewidth": 0.5,
            "legend.frameon": False,
        }
    )


def load_eq(d: Path) -> dict[str, float]:
    lines = (d / "eq_obs.txt").read_text().splitlines()
    hdr = lines[0].lstrip("#").split()
    vals = lines[1].split()
    return {k: float(v) for k, v in zip(hdr, vals)}


def load_meta(d: Path) -> dict[str, str]:
    out: dict[str, str] = {}
    for line in (d / "meta.txt").read_text().splitlines():
        if "=" in line:
            k, v = line.split("=", 1)
            out[k.strip()] = v.strip()
    return out


def load_rt(d: Path) -> dict[str, np.ndarray]:
    arr = np.loadtxt(d / "rt_obs.txt")
    cols = ["tstp", "t", "n1", "n2", "m", "q", "d1", "d2", "e_int", "p13", "puu", "pud", "pdd", "p04"]
    return {c: arr[:, i] for i, c in enumerate(cols)}


def load_wigner_a0(d: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    arr = np.loadtxt(d / "wigner_a0.dat")
    return arr[:, 0], arr[:, 1], arr[:, 2]


def load_spectra(d: Path, step: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    arr = np.loadtxt(d / "spectra.dat")
    m = arr[:, 0] == step
    if not np.any(m):
        raise ValueError(f"step {step} not in {d / 'spectra.dat'}")
    rows = arr[m]
    return rows[:, 1], rows[:, 2], rows[:, 3]


def load_scan() -> list[dict[str, float]]:
    rows = []
    for d in sorted((RES / "scan_nca").glob("U*")):
        if (d / "eq_obs.txt").exists():
            r = load_eq(d)
            r["dir"] = str(d)  # type: ignore[assignment]
            rows.append(r)
    rows.sort(key=lambda r: r["u_eq"])
    return rows


def load_oca_eq() -> dict[float, dict[str, float]]:
    out: dict[float, dict[str, float]] = {}
    for d in sorted((RES / "oca_eq").glob("U*")):
        if (d / "eq_obs.txt").exists():
            r = load_eq(d)
            out[round(r["u_eq"], 4)] = r
    return out


def load_xca_eq(order: int) -> dict[float, dict[str, float]]:
    out: dict[float, dict[str, float]] = {}
    for d in sorted((RES / "xca_eq").glob(f"U*_order{order}")):
        if (d / "eq_obs.txt").exists():
            r = load_eq(d)
            if r.get("converged", 1.0) > 0.5:
                out[round(r["u_eq"], 4)] = r
    return out


def clip_a0(x: float) -> float:
    return max(abs(x), 1e-10)


def shade_regions(ax: plt.Axes, label: bool = False) -> None:
    y0, y1 = ax.get_ylim()
    for name, a, b, col in REGIONS:
        ax.axvspan(a, b, color=col, alpha=0.09, zorder=0)
        if label:
            ax.text(
                0.5 * (a + b),
                0.96,
                name,
                transform=ax.get_xaxis_transform(),
                ha="center",
                va="top",
                fontsize=8.5,
                color=C_GRAY,
            )
    ax.set_ylim(y0, y1)


def mark_reps(ax: plt.Axes) -> None:
    for _, u in REPS:
        ax.axvline(u, color=C_GRAY, lw=0.7, ls=":", alpha=0.8, zorder=1)


def fig01_phase_scan() -> None:
    scan = load_scan()
    oca = load_oca_eq()
    U = np.array([r["u_eq"] for r in scan])
    a01 = np.array([clip_a0(r["a0_1"]) for r in scan])
    a02 = np.array([clip_a0(r["a0_2"]) for r in scan])
    d1 = np.array([r["d1"] for r in scan])
    d2 = np.array([r["d2"] for r in scan])
    j = np.array([r["j_eq"] for r in scan])

    fig, axes = plt.subplots(2, 1, figsize=(6.0, 6.6), sharex=True)
    ax = axes[0]
    ax.semilogy(U, a01, "o-", color=C_WIDE, ms=4, label="wide band (orb 1)")
    ax.semilogy(U, a02, "s-", color=C_NARROW, ms=4, label="narrow band (orb 2)")
    if oca:
        uo = np.array(sorted(oca))
        uo1 = np.array([u for u in uo if oca[u]["a0_1"] > 0])
        uo2 = np.array([u for u in uo if oca[u]["a0_2"] > 0])
        if len(uo1):
            ax.semilogy(
                uo1,
                [clip_a0(oca[u]["a0_1"]) for u in uo1],
                "D",
                mfc="none",
                mec=C_WIDE,
                ms=7,
                mew=1.2,
                label="OCA wide (ntau=64)",
            )
        if len(uo2):
            ax.semilogy(
                uo2,
                [clip_a0(oca[u]["a0_2"]) for u in uo2],
                "D",
                mfc="none",
                mec=C_NARROW,
                ms=7,
                mew=1.2,
                label="OCA narrow (ntau=64)",
            )
    ax.set_ylabel(r"$A_0$ proxy  $-\beta\,G_m(\beta/2)/\pi$")
    ax.set_ylim(5e-10, 10.0)
    ax.set_title(r"Equilibrium NCA scan: $t_1=4t_2$, $\beta=40$, $J/U=0.25$, half filling")
    ax.legend(ncol=2, loc="lower left")
    mark_reps(ax)
    shade_regions(ax, label=True)

    ax = axes[1]
    ax.semilogy(U, d1, "o-", color=C_WIDE, ms=4, label="wide band $d_1$")
    ax.semilogy(U, d2, "s-", color=C_NARROW, ms=4, label="narrow band $d_2$")
    if oca:
        uo = np.array(sorted(oca))
        ax.semilogy(
            uo,
            [oca[u]["d1"] for u in uo],
            "D",
            mfc="none",
            mec=C_WIDE,
            ms=7,
            mew=1.2,
            label="OCA $d_1$",
        )
        ax.semilogy(
            uo,
            [oca[u]["d2"] for u in uo],
            "D",
            mfc="none",
            mec=C_NARROW,
            ms=7,
            mew=1.2,
            label="OCA $d_2$",
        )
    ax.set_xlabel(r"$U/t_1$")
    ax.set_ylabel(r"orbital double occupancy $d_m$")
    ax.set_xlim(0.2, 4.1)
    ax.set_ylim(2e-4, 0.45)
    ax.legend(ncol=2, loc="lower left")
    mark_reps(ax)
    shade_regions(ax, label=False)
    fig.tight_layout()
    fig.savefig(FIG / "fig01_equilibrium_phase_scan.png")
    plt.close(fig)


def fig02_eq_gloc() -> None:
    fig, axes = plt.subplots(1, 2, figsize=(8.2, 3.6), sharey=True)
    for name, u in REPS:
        d = RES / "scan_nca" / f"U{u:.2f}" / "eq_gloc.txt"
        arr = np.loadtxt(d)
        tau = arr[:, 0]
        g1 = 0.5 * (arr[:, 1] + arr[:, 3])
        g2 = 0.5 * (arr[:, 5] + arr[:, 7])
        m = (tau > 0.8) & (tau < 39.2)
        col = {"Metal": C_METAL, "OSMP": C_OSMP, "Mott": C_MOTT}[name]
        axes[0].semilogy(tau[m], np.maximum(np.abs(g1[m]), 1e-10), "-", color=col, label=f"{name} ($U={u:g}$)")
        axes[1].semilogy(tau[m], np.maximum(np.abs(g2[m]), 1e-10), "-", color=col)
    for ax, title in zip(axes, ["wide band (orb 1)", "narrow band (orb 2)"]):
        ax.set_xlabel(r"$\tau$")
        ax.set_title(title)
        ax.set_xlim(0.8, 39.2)
        ax.set_ylim(1e-9, 1.0)
    axes[0].set_ylabel(r"$|G_m(\tau)|$")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, bbox_to_anchor=(0.5, 0.0))
    fig.tight_layout(rect=[0, 0.08, 1, 1])
    fig.savefig(FIG / "fig02_equilibrium_matsubara_gloc.png")
    plt.close(fig)


def fig03_quench_doublons() -> None:
    fig, axes = plt.subplots(1, 3, figsize=(10.2, 3.25), sharey=True)
    for ax, (name, u) in zip(axes, REPS):
        rt = load_rt(qdir(u))
        t = rt["t"]
        ax.semilogy(t, rt["d1"], color=C_WIDE, label=r"$d_1(t)$")
        ax.semilogy(t, rt["d2"], color=C_NARROW, label=r"$d_2(t)$")
        if (feqdir(u) / "eq_obs.txt").exists():
            fe = load_eq(feqdir(u))
            ax.axhline(fe["d1"], color=C_WIDE, ls=":", lw=1.1, alpha=0.9)
            ax.axhline(fe["d2"], color=C_NARROW, ls=":", lw=1.1, alpha=0.9)
        ax.set_title(f"{name} ($U={u:g}$)")
        ax.set_xlabel(r"$t\,t_1$")
        ax.set_xlim(0, t[-1])
        ax.set_ylim(5e-4, 0.4)
    axes[0].plot([], [], ls=":", color=C_GRAY, label="final $J=0$ eq.")
    axes[0].set_ylabel("orbital double occupancy")
    axes[0].legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(FIG / "fig03_quench_orbital_doublons.png")
    plt.close(fig)


def fig04_quench_scan() -> None:
    scan = {round(r["u_eq"], 4): r for r in load_scan()}
    us = sorted([u for u in scan if (qdir(u) / "rt_obs.txt").exists()])
    cmap = plt.cm.viridis
    norm = Normalize(vmin=min(us), vmax=max(us))
    fig, axes = plt.subplots(2, 2, figsize=(9.2, 6.6))
    ax = axes[0, 0]
    for u in us:
        rt = load_rt(qdir(u))
        t = rt["t"]
        ax.plot(t, rt["d1"] - rt["d1"][0], color=cmap(norm(u)), lw=1.2)
    ax.set_xlabel(r"$t\,t_1$")
    ax.set_ylabel(r"$\Delta d_1(t)$")
    ax.set_title("wide band: change of double occupancy")
    ax.set_xlim(0, 20)

    ax = axes[0, 1]
    for u in us:
        rt = load_rt(qdir(u))
        t = rt["t"]
        ax.plot(t, rt["d2"] - rt["d2"][0], color=cmap(norm(u)), lw=1.2)
    ax.set_xlabel(r"$t\,t_1$")
    ax.set_ylabel(r"$\Delta d_2(t)$")
    ax.set_title("narrow band: change of double occupancy")
    ax.set_xlim(0, 20)

    sm = ScalarMappable(norm=norm, cmap=cmap)
    sm.set_array([])
    for ax in axes[0]:
        cb = fig.colorbar(sm, ax=ax, pad=0.012, fraction=0.04)
        cb.set_label(r"$U/t_1$", fontsize=8)
        cb.ax.tick_params(labelsize=7)
        shade_regions_time(ax)

    ax = axes[1, 0]
    rel1 = []
    rel2 = []
    for u in us:
        rt = load_rt(qdir(u))
        i = np.argmin(abs(rt["t"] - 20.0))
        rel1.append((rt["d1"][i] - rt["d1"][0]) / rt["d1"][0])
        rel2.append((rt["d2"][i] - rt["d2"][0]) / rt["d2"][0])
    ax.plot(us, rel1, "o-", color=C_WIDE, ms=4, label=r"$\Delta d_1/d_1(0)$")
    ax.plot(us, rel2, "s-", color=C_NARROW, ms=4, label=r"$\Delta d_2/d_2(0)$")
    ax.set_xlabel(r"$U/t_1$")
    ax.set_ylabel("relative change at $t=20$")
    ax.set_title("late-time relative double-occupancy change")
    ax.set_xlim(0.2, 4.1)
    ax.legend()
    mark_reps(ax)
    shade_regions(ax)

    ax = axes[1, 1]
    de_inj = []
    de_dyn = []
    for u in us:
        rt = load_rt(qdir(u))
        de_inj.append(rt["e_int"][0] - scan[u]["e_int"])
        de_dyn.append(rt["e_int"][-1] - rt["e_int"][0])
    ax.plot(us, de_inj, "o-", color=C_BLACK, ms=4, label=r"$\langle H_f-H_i\rangle_{\rm eq}$")
    ax.plot(us, de_dyn, "s-", color=C_GRAY, ms=4, label=r"$E_{\rm int}(20)-E_{\rm int}(0^+)$")
    ax.axhline(0.0, color=C_GRAY, lw=0.6)
    ax.set_xlabel(r"$U/t_1$")
    ax.set_ylabel("energy change")
    ax.set_title("quench energy and interaction-energy drift")
    ax.set_xlim(0.2, 4.1)
    ax.legend(loc="best")
    mark_reps(ax)
    shade_regions(ax)
    fig.tight_layout()
    fig.savefig(FIG / "fig04_quench_scan_systematics.png")
    plt.close(fig)


def shade_regions_time(ax: plt.Axes) -> None:
    # Time plot currently carries no phase shading; keep the hook explicit.
    return


def fig05_multiplets() -> None:
    fig, axes = plt.subplots(1, 3, figsize=(10.2, 3.25))
    keys = [("p13", "p13", C_WIDE), ("puu", "puu", C_METAL), ("pud", "pud", C_OSMP), ("pdd", "pdd", C_NARROW)]
    for ax, (name, u) in zip(axes, REPS):
        rt = load_rt(qdir(u))
        for key, lab, col in keys:
            ax.semilogy(rt["t"], np.maximum(rt[key], 1e-6), color=col, label=lab)
        ax.set_title(f"{name} ($U={u:g}$)")
        ax.set_xlabel(r"$t\,t_1$")
        ax.set_xlim(0, rt["t"][-1])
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
        qd = qdir(u)
        cd = cdir(u)
        if not (cd / "wigner_a0.dat").exists():
            continue
        tq, a1q, a2q = load_wigner_a0(qd)
        tc, a1c, a2c = load_wigner_a0(cd)
        meta = load_meta(qd)
        h = float(meta["h"])
        axes[0].plot(tq * h, a1q, "-", color=col, label=f"{name} quench")
        axes[0].plot(tc * h, a1c, "--", color=col, alpha=0.8)
        axes[1].plot(tq * h, a2q, "-", color=col, label=f"{name} quench")
        axes[1].plot(tc * h, a2c, "--", color=col, alpha=0.8)
    for ax, title in zip(axes, ["wide band", "narrow band"]):
        ax.set_xlabel(r"$t\,t_1$")
        ax.set_ylabel(r"Wigner $A_m(\omega=0,t)$")
        ax.set_title(title)
        ax.set_xlim(4, 16)
    axes[0].set_ylim(0, 0.24)
    axes[1].set_ylim(0, 0.21)
    axes[0].plot([], [], "-", color=C_GRAY, label="quench")
    axes[0].plot([], [], "--", color=C_GRAY, label="no-quench control")
    axes[0].legend(loc="center right", fontsize=7.2)
    fig.tight_layout()
    fig.savefig(FIG / "fig06_wigner_weight_at_fermi_level.png")
    plt.close(fig)


def fig07_spectra() -> None:
    step = 200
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
        d = ekindir(u)
        if not (d / "ekin.dat").exists():
            ax.set_title(f"{name} ($U={u:g}$)\n(no ekin run)")
            continue
        rt = load_rt(qdir(u))
        ek = np.loadtxt(d / "ekin.dat")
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
        drift = np.max(np.abs(etot[t >= 1.0] - etot[t >= 1.0][0]))
        ax.text(
            0.03,
            0.95,
            f"max drift (t>=1): {drift:.2e}",
            transform=ax.transAxes,
            va="top",
            fontsize=7.5,
            color=C_GRAY,
        )
    axes[0].set_ylabel("energy per site")
    axes[0].legend(loc="center right", fontsize=7.2)
    fig.tight_layout()
    fig.savefig(FIG / "fig08_energy_conservation.png")
    plt.close(fig)


def fig09_oca_eq() -> None:
    oca = load_oca_eq()
    if not oca:
        return
    scan = {round(r["u_eq"], 4): r for r in load_scan()}
    us = sorted(oca)
    fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.4))
    ax = axes[0]
    for key, col, lab in [("a0_1", C_WIDE, "wide"), ("a0_2", C_NARROW, "narrow")]:
        ax.semilogy(us, [clip_a0(scan[u][key]) for u in us], "o-", color=col, label=f"NCA {lab}")
        upos = [u for u in us if oca[u][key] > 0]
        ax.semilogy(upos, [clip_a0(oca[u][key]) for u in upos], "D--", mfc="none", mec=col, color=col, ms=6, label=f"OCA {lab}")
    ax.set_xlabel(r"$U/t_1$")
    ax.set_ylabel(r"$A_0$ proxy")
    ax.set_title("equilibrium NCA vs OCA (OCA ntau=64; A0<0 omitted)")
    ax.legend(ncol=2, fontsize=7.5)
    ax = axes[1]
    for key, col, lab in [("d1", C_WIDE, "wide"), ("d2", C_NARROW, "narrow")]:
        ax.semilogy(us, [scan[u][key] for u in us], "o-", color=col, label=f"NCA {lab}")
        ax.semilogy(us, [oca[u][key] for u in us], "D--", mfc="none", mec=col, color=col, ms=6, label=f"OCA {lab}")
    ax.set_xlabel(r"$U/t_1$")
    ax.set_ylabel("double occupancy")
    ax.set_title("equilibrium double occupancy")
    ax.legend(ncol=2, fontsize=7.5)
    fig.tight_layout()
    fig.savefig(FIG / "fig09_oca_equilibrium_crosscheck.png")
    plt.close(fig)


def write_tables() -> None:
    scan = load_scan()
    cols = ["u_eq", "j_eq", "d1", "d2", "e_int", "a0_1", "a0_2", "p13", "puu", "pud", "pdd", "p04", "converged", "iterations"]
    with (TAB / "equilibrium_nca_scan.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(cols)
        for r in scan:
            w.writerow([r[c] for c in cols])

    oca = load_oca_eq()
    if oca:
        with (TAB / "equilibrium_oca_crosscheck.csv").open("w", newline="") as f:
            w = csv.writer(f)
            w.writerow(cols)
            for u in sorted(oca):
                r = oca[u]
                w.writerow([r[c] for c in cols])
    xca_rows = []
    for order in (1, 2):
        for u, r in sorted(load_xca_eq(order).items()):
            xca_rows.append({"order": order, **{c: r[c] for c in cols}})
    if xca_rows:
        with (TAB / "equilibrium_xca_crosscheck.csv").open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=["order", *cols])
            w.writeheader()
            w.writerows(xca_rows)

    rows = []
    scan_by_u = {round(r["u_eq"], 4): r for r in scan}
    for d in sorted((RES / "nca_quench").glob("U*")):
        if not (d / "rt_obs.txt").exists():
            continue
        u = round(load_eq(d)["u_eq"], 4)
        rt = load_rt(d)
        fe = load_eq(feqdir(u)) if (feqdir(u) / "eq_obs.txt").exists() else {}
        rows.append(
            {
                "u": u,
                "j": scan_by_u[u]["j_eq"],
                "d1_0": rt["d1"][0],
                "d1_5": rt["d1"][np.argmin(abs(rt["t"] - 5.0))],
                "d1_10": rt["d1"][np.argmin(abs(rt["t"] - 10.0))],
                "d1_20": rt["d1"][-1],
                "d2_0": rt["d2"][0],
                "d2_5": rt["d2"][np.argmin(abs(rt["t"] - 5.0))],
                "d2_10": rt["d2"][np.argmin(abs(rt["t"] - 10.0))],
                "d2_20": rt["d2"][-1],
                "eint_f_0": rt["e_int"][0],
                "eint_i_eq": scan_by_u[u]["e_int"],
                "delta_e_inj": rt["e_int"][0] - scan_by_u[u]["e_int"],
                "p13_0": rt["p13"][0],
                "p13_20": rt["p13"][-1],
                "pdd_0": rt["pdd"][0],
                "pdd_20": rt["pdd"][-1],
                "d1_eq_final": fe.get("d1", float("nan")),
                "d2_eq_final": fe.get("d2", float("nan")),
            }
        )
    if rows:
        with (TAB / "quench_nca_summary.csv").open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)


def fig11_xca_eq() -> None:
    xca1 = load_xca_eq(1)
    xca2 = load_xca_eq(2)
    if not xca1 and not xca2:
        return
    scan = {round(r["u_eq"], 4): r for r in load_scan()}
    oca = load_oca_eq()
    fig, axes = plt.subplots(1, 2, figsize=(8.8, 3.5))
    ax = axes[0]
    for key, col, lab in [("a0_1", C_WIDE, "wide"), ("a0_2", C_NARROW, "narrow")]:
        if xca1:
            us = sorted(xca1)
            ax.semilogy(us, [clip_a0(xca1[u][key]) for u in us], "o-", color=col, label=f"XCA(1) {lab}")
        if xca2:
            us2 = sorted(xca2)
            ax.semilogy(us2, [clip_a0(xca2[u][key]) for u in us2], "s--", color=col, mfc="none", ms=6, label=f"XCA(2) {lab}")
        if oca:
            uso = sorted(oca)
            upos = [u for u in uso if oca[u][key] > 0]
            ax.semilogy(upos, [clip_a0(oca[u][key]) for u in upos], "D:", color=col, mfc="none", ms=5, alpha=0.7, label=f"Ppsc OCA ntau64 {lab}")
    ax.set_xlabel(r"$U/t_1$")
    ax.set_ylabel(r"$A_0$ proxy")
    ax.set_title("equilibrium: XCA vs Ppsc")
    ax.legend(ncol=2, fontsize=6.8)
    ax = axes[1]
    for key, col, lab in [("d1", C_WIDE, "wide"), ("d2", C_NARROW, "narrow")]:
        if xca1:
            us = sorted(xca1)
            ax.semilogy(us, [xca1[u][key] for u in us], "o-", color=col, label=f"XCA(1) {lab}")
        if xca2:
            us2 = sorted(xca2)
            ax.semilogy(us2, [xca2[u][key] for u in us2], "s--", color=col, mfc="none", ms=6, label=f"XCA(2) {lab}")
        if oca:
            us = sorted(oca)
            ax.semilogy(us, [oca[u][key] for u in us], "D:", color=col, mfc="none", ms=5, alpha=0.7, label=f"Ppsc OCA ntau64 {lab}")
        if scan:
            ax.semilogy(sorted(scan), [scan[u][key] for u in sorted(scan)], ".", color=col, ms=3, alpha=0.5, label=f"Ppsc NCA ntau256 {lab}")
    ax.set_xlabel(r"$U/t_1$")
    ax.set_ylabel("orbital double occupancy")
    ax.set_title("equilibrium double occupancy")
    ax.legend(ncol=2, fontsize=6.8)
    fig.tight_layout()
    fig.savefig(FIG / "fig11_xca_equilibrium_crosscheck.png")
    plt.close(fig)


def fig10_oca_quench() -> None:
    pairs = [("OSMP", 2.0), ("Mott", 4.0)]
    avail = [(n, u) for n, u in pairs if (RES / "oca_quench" / f"U{u}" / "rt_obs.txt").exists()]
    if not avail:
        return
    fig, axes = plt.subplots(1, len(avail), figsize=(4.6 * len(avail), 3.4), squeeze=False)
    for ax, (name, u) in zip(axes[0], avail):
        oca = load_rt(RES / "oca_quench" / f"U{u}")
        nca = load_rt(RES / "oca_quench_nca_ref" / f"U{u}")
        ax.plot(oca["t"], oca["d1"], "-", color=C_WIDE, label="OCA $d_1$")
        ax.plot(nca["t"], nca["d1"], "--", color=C_WIDE, label="NCA $d_1$")
        ax.plot(oca["t"], oca["d2"], "-", color=C_NARROW, label="OCA $d_2$")
        ax.plot(nca["t"], nca["d2"], "--", color=C_NARROW, label="NCA $d_2$")
        ax.set_title(f"{name} ($U={u:g}$)")
        ax.set_xlabel(r"$t\,t_1$")
        ax.set_xlim(0, 1.0)
        ax.ticklabel_format(axis="y", style="sci", scilimits=(-2, 2))
    axes[0, 0].set_ylabel("orbital double occupancy")
    axes[0, 0].legend(ncol=2, fontsize=7.3, loc="best")
    fig.tight_layout()
    fig.savefig(FIG / "fig10_oca_short_time_quench.png")
    plt.close(fig)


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
    fig09_oca_eq()
    fig10_oca_quench()
    fig11_xca_eq()
    write_tables()
    print("wrote figures to", FIG)
    print("wrote tables to", TAB)


if __name__ == "__main__":
    main()
