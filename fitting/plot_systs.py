#!/usr/bin/env python3
"""
msd templates with their up/down variations, per pT bin and pass/fail, from the make_hists.py ROOT file.
One figure per process and systematic, plus systs_yields.md with the effect on the yields.

    python plot_systs.py --tag 261207_syst [--processes Signal ttbar Zjetsbb] [--systs pileup JES]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import mplhep as hep  # noqa: E402
import numpy as np  # noqa: E402
import uproot  # noqa: E402

COLORS = {"Up": "#e42536", "Down": "#5790fc"}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--year", default="2024")
    ap.add_argument("--setup", default="setup_sr.json")
    ap.add_argument("--processes", nargs="+", default=["Signal", "ttbar", "Zjetsbb"])
    ap.add_argument("--systs", nargs="+", help="default: active_systematics of the setup, without UES")
    args = ap.parse_args()

    setup = json.loads(Path(args.setup).read_text())
    systs = args.systs or [s for s in setup["active_systematics"] if s != "UES"]
    pt = setup["categories"]["sr"]["bins"]
    npt = len(pt) - 1
    outdir = Path("results") / args.tag / "syst_plots"
    outdir.mkdir(exist_ok=True)
    plt.style.use(hep.style.CMS)
    lines = ["# Effect of the systematics on the template yields [%] (up / down)", ""]

    with uproot.open(f"results/{args.tag}/fitting_{args.year}_sr_msd.root") as f:
        for proc in args.processes:
            get = lambda cat, i, s: f[f"sr_{cat}_pt{i + 1}_{proc}_{s}"]  # noqa: E731, B023
            header = [f"{c} {pt[i]}-{pt[i + 1]}" for c in ("pass", "fail") for i in range(npt)]
            lines += [f"## {proc}", "", f"| | {' | '.join(header)} | pass total |", "|---" * (len(header) + 2) + "|"]
            nominal = [get(c, i, "nominal").values().sum() for c in ("pass", "fail") for i in range(npt)]
            lines.append("| yield | " + " | ".join(f"{n:.2f}" for n in nominal) + f" | {sum(nominal[:npt]):.2f} |")
            for syst in systs:
                fig, axs = plt.subplots(4, npt, figsize=(7 * npt, 19), sharex=True, gridspec_kw={"height_ratios": [2.4, 1.3, 2.4, 1.3], "hspace": 0.07, "wspace": 0.2})
                cells, tot = [], {"nominal": 0.0, "Up": 0.0, "Down": 0.0}
                for r, cat in enumerate(("pass", "fail")):
                    for i in range(npt):
                        ax, rax = axs[2 * r, i], axs[2 * r + 1, i]
                        h = get(cat, i, "nominal")
                        n, e = h.values(), h.axis().edges()
                        with np.errstate(divide="ignore", invalid="ignore"):
                            stat = np.where(n > 0, np.sqrt(h.variances()) / n, 0)
                        ax.stairs(n, e, color="black", lw=2, label="Nominal")
                        rax.stairs(1 + stat, e, baseline=1 - stat, fill=True, color="0.85", label="MC stat.")
                        eff = {}
                        for d, c in COLORS.items():
                            v = get(cat, i, syst + d).values()
                            eff[d] = 100 * (v.sum() / n.sum() - 1)
                            ax.stairs(v, e, color=c, lw=2, label=f"{d} ({eff[d]:+.1f}%)")
                            with np.errstate(divide="ignore", invalid="ignore"):
                                rax.stairs(np.where(n > 1e-3 * n.sum(), v / n, 1), e, baseline=None, color=c, lw=2)
                            if cat == "pass":
                                tot[d] += v.sum()
                        if cat == "pass":
                            tot["nominal"] += n.sum()
                        cells.append(f"{eff['Up']:+.1f} / {eff['Down']:+.1f}")
                        ax.set_ylim(0, 1.6 * max(n.max(), 1e-6))
                        ax.legend(fontsize=15, loc="upper right", title=f"{cat}, {pt[i]}-{pt[i + 1]} GeV", title_fontsize=15)
                        rax.axhline(1, color="0.4", lw=1)
                        rax.set_ylim(0.5, 1.5)
                        rax.set_xlim(e[0], e[-1])
                        if i == 0:
                            ax.set_ylabel("Events / bin", fontsize=20)
                            rax.set_ylabel("Var. / nom.", fontsize=18)
                for ax in axs[-1]:
                    ax.set_xlabel(r"$m_{SD}$ [GeV]")
                hep.cms.label("WiP", data=False, year=args.year, com=13.6, ax=axs[0, 0], fontsize=15)
                fig.suptitle(f"{proc}: {syst}", y=0.915, fontsize=24)
                fig.savefig(outdir / f"{proc}_{syst}.png", bbox_inches="tight", dpi=70)
                plt.close(fig)
                cells.append(" / ".join(f"{100 * (tot[d] / tot['nominal'] - 1):+.1f}" for d in COLORS))
                lines.append(f"| {syst} | " + " | ".join(cells) + " |")
            lines.append("")
    (outdir / "systs_yields.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
