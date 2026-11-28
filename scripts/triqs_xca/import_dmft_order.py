#!/usr/bin/env python3
"""Import one self-consistent DMFT order of a reference case into the repository.

Usage: import_dmft_order.py <case dir on the TRIQS side> <case dir in the repository> <m> [--dry-run]

Copies the files the tests read (those of sc/m<M>) and writes summary.txt from the
`selfconsistent.m<M>` entry of case.json. With --dry-run nothing is written; the
summary text goes to stdout instead, so the format can be compared with an order
that was imported before.
"""
import json
import shutil
import sys
from pathlib import Path

FILES = [
    "eta.txt",
    "G_nodes.txt",
    "sigma_nodes.txt",
    "G_tau_nodes.txt",
    "G_iw_nodes.txt",
    "G_iw_nodes.im.txt",
    "delta_nodes.txt",
    "delta_iw_nodes.txt",
    "delta_iw_nodes.im.txt",
    "hyb_poles.txt",
    "hyb_coefs.txt",
    "hyb_coefs.im.txt",
]
KEYS = [
    "eta",
    "diff_G",
    "n_ppsc_iter",
    "tr_rho",
    "partition_function_from_ppgf",
    "dmft_iterations",
    "dmft_converged",
    "dmft_final_err",
    "selfconsistency_residual",
    "n_hyb_poles",
]


def summary_text(res):
    lines = [f"{k} {res[k]}" for k in KEYS]
    lines += [f"obs_{k} {v}" for k, v in res["observables"].items()]
    lines += [f"density_{a} {x}" for a, x in enumerate(res["flavor_densities"])]
    return "\n".join(lines) + "\n"


def main():
    dry = "--dry-run" in sys.argv
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    if len(args) != 3:
        sys.exit(__doc__)
    src, dst, m = Path(args[0]), Path(args[1]), args[2]
    info = json.loads((src / "case.json").read_text())
    res = info["selfconsistent"][f"m{m}"]
    text = summary_text(res)
    if dry:
        sys.stdout.write(text)
        return
    out = dst / "sc" / f"m{m}"
    out.mkdir(parents=True, exist_ok=True)
    for name in FILES:
        if (src / "sc" / f"m{m}" / name).exists():
            shutil.copyfile(src / "sc" / f"m{m}" / name, out / name)
    (out / "summary.txt").write_text(text)
    print("imported to", out)
    for p in sorted(out.iterdir()):
        print(f"  {p.name:24s} {p.stat().st_size:8d} bytes")


if __name__ == "__main__":
    main()
