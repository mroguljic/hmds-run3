#!/usr/bin/env python3
"""
First data/MC scale factor of the anti-QCD requirement P(QCD) < 0.075, from the mu+jets ttbar control region.
See README.md.

1. Top-jet SF: pass rate in data (non-top MC subtracted) over the pass rate in top MC.
2. Signal SF: the shift logit P(QCD) -> a + b logit P(QCD) that makes top MC match data is applied to simulated
   signal jets with nSV > NSV_MIN, and the passing jets are counted again.
   The same is done for top and V jets, which are the other SFs used in the fit.
3. Uncertainty: quadrature sum of one test per assumption (`uncertainties`).

    python studies/antiqcd_sf/antiqcd_sf.py --cache studies/cache/<YYMMDD> --outdir studies/antiqcd_sf/output/<YYMMDD>
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.append(str(Path(__file__).parents[1]))
from control_tt import PQCD_FAIL, PQCD_PASS, PT_MIN, TOP_GROUPS, TOP_WINDOW, W_WINDOW, Probes  # noqa: E402
from trigger_eff import C_MC, MC_GROUPS, MSD_WINDOW, STACK_COLORS, cms_label, savefig, setup_mpl  # noqa: E402

from hbb.common_vars import NSV_MIN  # noqa: E402

CLASSES = ("signal", "top", "V")  # jet classes of fitting/scale_factors.py

PQCD_EDGES = np.array([0, 0.005, 0.01, 0.02, 0.04, 0.075, 0.15, 0.3, 0.6, 1.0])


def logit(q):
    q = np.clip(q, 1e-7, 1 - 1e-7)
    return np.log(q / (1 - q))


MSD_EDGES = np.linspace(*MSD_WINDOW, 24)  # SR binning, 7 GeV
LOGIT_EDGES = np.concatenate([[-99.0], logit(PQCD_EDGES[1:-1]), [99.0]])


def top_sf(p, sel, bkg_scale=1.0):
    """(SF, stat. unc., N data, top purity)"""
    d, t, b = sel & p.data, sel & p.top, sel & p.bkg
    k, n = (d & p.passed).sum(), d.sum()
    bp, ba = bkg_scale * p.w[b & p.passed].sum(), bkg_scale * p.w[b].sum()
    tp, ta = p.w[t & p.passed].sum(), p.w[t].sum()
    eff_d, eff_t = (k - bp) / (n - ba), tp / ta
    neff = ta**2 / (p.w[t] ** 2).sum()
    rel_d = np.sqrt(k / n * (1 - k / n) * n) / (k - bp)
    rel_t = np.sqrt((1 - eff_t) / eff_t / neff)
    return eff_d / eff_t, eff_d / eff_t * np.hypot(rel_d, rel_t), n, ta / (ta + p.w[b].sum())


class PqcdShift:
    """
    Shift logit P -> a + b logit P of top MC, fitted to data (non-top MC fixed, top normalized to data - non-top).
    The chi2 of binned counts is not smooth in (a, b), so the minimum is found with a full scan.
    """

    A, B = np.arange(-60, 121) / 100, np.arange(140, 241) / 200

    def __init__(self, p, sel, bkg_scale=1.0):
        x, w = logit(p.pqcd[sel & p.top]), p.w[sel & p.top]
        order = np.argsort(x)
        self.x, self.cumw = x[order], np.concatenate([[0], np.cumsum(w[order])])
        h = lambda m, w=None: np.histogram(logit(p.pqcd[m]), LOGIT_EDGES, weights=w)[0]  # noqa: E731
        self.data = h(sel & p.data).astype(float)
        self.bkg = bkg_scale * h(sel & p.bkg, p.w[sel & p.bkg])
        self.var = self.data + bkg_scale**2 * h(sel & p.bkg, p.w[sel & p.bkg] ** 2) + 1
        scan = np.array([[self.chi2((a, b)) for b in self.B] for a in self.A])
        self.c2 = scan.min()
        i, j = np.unravel_index(scan.argmin(), scan.shape)
        self.par = (self.A[i], self.B[j])
        self.allowed = [(self.A[i], self.B[j]) for i, j in np.argwhere(scan < self.c2 + 1)]  # 68% CL per parameter
        self.c2_nominal, self.ndf = self.chi2((0.0, 1.0)), len(self.data) - 3

    def top(self, par):
        """Top MC histogram after the shift (the bin edges are moved instead of the jets)."""
        t = np.diff(self.cumw[np.searchsorted(self.x, (LOGIT_EDGES - par[0]) / par[1])])
        return t * (self.data.sum() - self.bkg.sum()) / t.sum()

    def chi2(self, par):
        return ((self.data - self.bkg - self.top(par)) ** 2 / self.var).sum()

    def transfer(self, q, w, par=None):
        """SFs of (pass, fail) for jets with scores q and weights w."""
        a, b = par or self.par
        x0, cut = logit(q), logit(np.array([PQCD_PASS, PQCD_FAIL]))
        y = lambda x: np.array([w[x < cut[0]].sum(), w[(x >= cut[0]) & (x < cut[1])].sum()])  # noqa: E731
        return y(a + b * x0) / y(x0)

    def mc_cut(self):
        """MC value of P(QCD) that is moved to the pass cut."""
        return 1 / (1 + np.exp(-(logit(PQCD_PASS) - self.par[0]) / self.par[1]))


def same_efficiency_cut(p, sel, q, w, bkg_scale=1.0):
    """
    Cross-check of the shift without a formula: the cut on top MC that has the efficiency of P(QCD) < PQCD_PASS in data,
    and the signal SF from using that cut on signal MC.
    """
    t = sel & p.top
    eff = top_sf(p, sel, bkg_scale)[0] * p.w[t & p.passed].sum() / p.w[t].sum()
    order = np.argsort(p.pqcd[t])
    cut = p.pqcd[t][order][np.searchsorted(np.cumsum(p.w[t][order]) / p.w[t].sum(), eff)]
    return cut, w[q < cut].sum() / w[q < PQCD_PASS].sum()


def binned_weights(shift, q, w):
    """
    Alternative to the shift: weight signal jets with data / top MC in bins of P(QCD).
    Returns the signal SF with the total signal yield conserved, and without.
    """
    ratio = (shift.data - shift.bkg) / shift.top((0.0, 1.0))
    wr = w * ratio[np.clip(np.digitize(logit(q), LOGIT_EDGES) - 1, 0, len(ratio) - 1)]
    sf = wr[q < PQCD_PASS].sum() / w[q < PQCD_PASS].sum()
    return sf * w.sum() / wr.sum(), sf


def uncertainties(shifts, q, w):
    """{what could be wrong: changes of the pass SF}, one test per assumption, for jets with scores q and weights w."""
    nominal = shifts["Top window (nominal)"]
    sf = nominal.transfer(q, w)[0]
    stat = [nominal.transfer(q, w, par)[0] - sf for par in nominal.allowed]
    change = lambda k: shifts[k].transfer(q, w)[0] - sf  # noqa: E731
    return {
        "statistics (chi2 < minimum + 1)": [min(stat), max(stat)],
        "non-top background (x 0.5, x 1.5)": [change("Top window, non-top MC x 0.5"), change("Top window, non-top MC x 1.5")],
        "shift depends on jet type (W window)": [change("W window")],
        "shift depends on nSV (nSV >= 2)": [change("Top window, nSV >= 2")],
        "method (weights in P(QCD) bins)": [binned_weights(nominal, q, w)[0] - sf],
    }


def total(unc):
    """Quadrature sums of the negative and of the positive changes."""
    down = np.sqrt(sum(min(0, *v) ** 2 for v in unc.values()))
    up = np.sqrt(sum(max(0, *v) ** 2 for v in unc.values()))
    return down, up


def plot_pqcd(m, plt, hep, plotdir):
    fig, (ax, rax) = plt.subplots(2, 1, figsize=(11, 10), sharex=True, gridspec_kw={"height_ratios": [3, 1.2], "hspace": 0.05})
    e = np.arange(len(PQCD_EDGES))
    x = e[:-1] + 0.5
    before, after = m.bkg + m.top((0.0, 1.0)), m.bkg + m.top(m.par)
    ax.stairs(m.bkg, e, fill=True, color="#9c9ca1", label="Non-top MC")
    ax.stairs(before, e, color="0.35", lw=2, ls="--", label="MC, uncorrected")
    ax.stairs(after, e, color=C_MC, lw=3, label="MC, top jets with fitted P(QCD) shift")
    ax.errorbar(x, m.data, np.sqrt(m.data), fmt="o", color="black", ms=8, label="Data")
    ax.set_ylim(0, 1.7 * max(m.data.max(), before.max()))
    ax.set_ylabel("Probe jets / bin")
    ax.legend(fontsize=17, loc="upper right")
    ax.text(0.03, 0.95, r"$\mu$+jets $t\bar{t}$ CR" + f"\n$p_T$ > {PT_MIN:g} GeV\n{TOP_WINDOW[0]:g} < $m_{{SD}}$ < {TOP_WINDOW[1]:g}", transform=ax.transAxes, va="top", fontsize=17)
    rax.errorbar(x, m.data / before, np.sqrt(m.data) / before, fmt="o", mfc="white", color="0.35", ms=7, label="uncorrected")
    rax.errorbar(x, m.data / after, np.sqrt(m.data) / after, fmt="o", color=C_MC, ms=7, label="with shift")
    rax.axhline(1, color="0.4", lw=1)
    rax.set_ylim(0.5, 1.48)
    rax.set_ylabel("Data / MC", fontsize=18)
    rax.legend(fontsize=14, ncol=2, loc="lower right")
    rax.set_xticks(e, [f"{v:g}" for v in PQCD_EDGES])
    rax.minorticks_off()
    rax.set_xlabel("Probe jet P(QCD) (bins not to scale)")
    i = list(PQCD_EDGES).index(PQCD_PASS)
    for a, top in ((ax, 0.68), (rax, 1)):
        a.axvline(i, ymax=top, color="#e42536", lw=2, ls=":")
    ax.text(i - 0.1, 1.15 * max(m.data.max(), before.max()), "pass", color="#e42536", fontsize=16, ha="right")
    cms_label(hep, ax)
    savefig(fig, plotdir, "pqcd_fit")
    plt.close(fig)


def plot_msd(p, sf, unc, plt, hep, plotdir):
    """
    msd of the probe jets (pT > PT_MIN) for all / pass / fail, before and after the top-jet SF (sf ± unc). The MC is scaled
    to data once, in "all". Top jets removed from pass by the SF are added to fail in the same msd bin.
    """
    sel = p.sr_pt
    norm = (sel & p.data).sum() / p.w[sel & ~p.data].sum()
    passed, failed = sel & p.passed, sel & ~p.passed & (p.pqcd < PQCD_FAIL)

    def hists(m):
        return {g: np.histogram(p.msd[m & (p.group == g)], MSD_EDGES, weights=norm * p.w[m & (p.group == g)])[0] for g in MC_GROUPS}

    h_pass = hists(passed)
    # (title, mask, MC histograms, sign of the change: (1 - SF) x passing top jets)
    panels = [("All P(QCD)", sel, hists(sel), 0), (f"Pass: P(QCD) < {PQCD_PASS:g}", passed, h_pass, -1),
              (f"Fail: {PQCD_PASS:g} < P(QCD) < {PQCD_FAIL:g}", failed, hists(failed), 1)]
    x = 0.5 * (MSD_EDGES[1:] + MSD_EDGES[:-1])
    fig, axs = plt.subplots(2, 3, figsize=(32, 12), sharex=True, gridspec_kw={"height_ratios": [3, 1.3], "hspace": 0.06, "wspace": 0.22})
    rows = []
    for (title, m, mc, sign), ax, rax in zip(panels, *axs):
        data = np.histogram(p.msd[m & p.data], MSD_EDGES)[0]

        def stack(s, mc=mc, sign=sign):
            return [mc[g] + (sign * (1 - s) * h_pass[g] if g in TOP_GROUPS else 0) for g in MC_GROUPS]

        before, after, up, down = (np.sum(stack(s), axis=0) for s in (1.0, sf, sf + unc, sf - unc))
        hep.histplot(stack(sf), MSD_EDGES, stack=True, histtype="fill", ax=ax, color=STACK_COLORS, label=[lab for lab, _ in MC_GROUPS.values()])
        if sign:
            ax.stairs(before, MSD_EDGES, color="black", lw=2, ls="--", label="MC before SF")
            rax.errorbar(x, data / before, np.sqrt(data) / before, fmt="o", mfc="white", color="0.35", ms=7, label="before SF")
            rax.stairs(np.maximum(up, down) / after, MSD_EDGES, baseline=np.minimum(up, down) / after, fill=True, color=C_MC, alpha=0.25, label="SF unc.")
        ax.errorbar(x, data, np.sqrt(data), fmt="o", color="black", ms=8, label="Data")
        rax.errorbar(x, data / after, np.sqrt(data) / after, fmt="o", color=C_MC, ms=7, label="after SF" if sign else "no SF needed")
        ax.set_ylim(0, 1.8 * max(data.max(), before.max(), after.max()))
        ax.set_ylabel("Probe jets / 7 GeV")
        ax.text(0.03, 0.7, f"{title}, $p_T$ > {PT_MIN:g} GeV", transform=ax.transAxes, va="top", fontsize=18)
        h, lab = ax.get_legend_handles_labels()
        ax.legend(h[::-1], lab[::-1], fontsize=16, ncol=2, loc="upper right")
        rax.axhline(1, color="0.4", lw=1)
        rax.set_ylim(0.4, 1.95)
        rax.set_ylabel("Data / MC", fontsize=18)
        rax.set_xlabel("Probe jet $m_{SD}$ [GeV]")
        rax.legend(fontsize=14, ncol=3, loc="upper right")
        cms_label(hep, ax)
        rows.append((data, before, after))
    savefig(fig, plotdir, "msd_cr")
    plt.close(fig)
    return rows


def msd_table(rows):
    """Data/MC of plot_msd in groups of bins."""
    lines, groups = [], [0, 4, 10, 14, 20, 23]
    for lo, hi in zip(groups[:-1], groups[1:]):
        (_, a), (b0, b1), (c0, c1) = ([d[lo:hi].sum() / h[lo:hi].sum() for h in (b, a)] for d, b, a in rows)
        lines.append(f"| {MSD_EDGES[lo]:.0f}-{MSD_EDGES[hi]:.0f} | {a:.2f} | {b0:.2f} -> {b1:.2f} | {c0:.2f} -> {c1:.2f} |")
    return lines


def plot_signal(m, q, w, plt, hep, plotdir):
    fig, ax = plt.subplots(figsize=(11, 9))
    e = np.arange(len(PQCD_EDGES))
    h = lambda x: np.histogram(x, LOGIT_EDGES, weights=w / w.sum())[0]  # noqa: E731
    ax.stairs(h(logit(q)), e, color="0.35", lw=2, ls="--", label="Simulation")
    ax.stairs(h(m.par[0] + m.par[1] * logit(q)), e, color=C_MC, lw=3, label="With the shift from top jets")
    for cut in (PQCD_PASS, PQCD_FAIL):
        ax.axvline(list(PQCD_EDGES).index(cut), ymax=0.8, color="#e42536", lw=2, ls=":")
    ax.set_xticks(e, [f"{v:g}" for v in PQCD_EDGES])
    ax.minorticks_off()
    ax.set_ylim(0, 0.4)
    ax.set_xlabel("Candidate jet P(QCD) (bins not to scale)")
    ax.set_ylabel("Fraction of signal jets")
    ax.text(0.03, 0.95, f"Signal, nSV > {NSV_MIN}\n$p_T$ > {PT_MIN:g} GeV", transform=ax.transAxes, va="top", fontsize=18)
    ax.legend(fontsize=17, loc="upper right")
    cms_label(hep, ax, data=False)
    savefig(fig, plotdir, "signal_pqcd")
    plt.close(fig)


def plot_dependence(rows, sf, unc, plt, hep, plotdir):
    fig, ax = plt.subplots(figsize=(12, 10))
    y = np.arange(len(rows))[::-1]
    ax.axvspan(sf - unc, sf + unc, color=C_MC, alpha=0.2, lw=0, label=f"Top window: {sf:.2f} ± {unc:.2f} (stat. + non-top MC)")
    for yi, r in zip(y, rows):
        ax.plot([r["lo"], r["hi"]], [yi, yi], color="#f89c20", lw=9, alpha=0.6, solid_capstyle="butt")
        ax.errorbar(r["sf"], yi, xerr=r["err"], fmt="o", color="black", ms=8)
    ax.plot([], [], color="#f89c20", lw=9, alpha=0.6, label="Non-top MC ± 50%")
    ax.axvline(1, color="0.5", ls=":", lw=1.5)
    ax.set_yticks(y, [r["name"] for r in rows], fontsize=15)
    ax.minorticks_off()
    ax.set_ylim(-0.7, len(rows) + 1.3)
    ax.set_xlim(0.5, 1.15)
    ax.set_xlabel("Top-jet SF of P(QCD) < 0.075")
    ax.legend(fontsize=16, loc="upper left")
    cms_label(hep, ax)
    savefig(fig, plotdir, "sf_dependence")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cache", type=Path, required=True)
    ap.add_argument("--outdir", type=Path, required=True)
    args = ap.parse_args()
    plotdir = args.outdir / "plots"
    plotdir.mkdir(parents=True, exist_ok=True)

    p = Probes(args.cache)
    sr, n, topw = p.sr_pt, p.nsv, p.window(*TOP_WINDOW)

    regions = {
        "Top window": sr & topw,
        "Top window, 350-450": sr & topw & (p.pt < 450),
        "Top window, 450-550": topw & (p.pt >= 450) & (p.pt < 550),
        "Top window, > 550": topw & (p.pt >= 550),
        "W window": sr & p.window(*W_WINDOW),
        "All msd": sr,
        "All msd, nSV = 0": sr & (n == 0),
        "All msd, nSV = 1": sr & (n == 1),
        "All msd, nSV = 2": sr & (n == 2),
        r"All msd, nSV $\geq$ 3": sr & (n >= 3),
        r"pT > 200, nSV $\geq$ 4": n >= 4,
    }
    rows = []
    for name, sel in regions.items():
        sf, err, nd, purity = top_sf(p, sel)
        lo, hi = sorted(top_sf(p, sel, s)[0] for s in (0.5, 1.5))
        rows.append({"name": name, "label": name.replace(r"$\geq$", ">="), "sf": sf, "err": err, "n": nd, "purity": purity, "lo": lo, "hi": hi})

    mc = pd.read_parquet(args.cache / "sr_mc.parquet")
    mc = mc[mc.FatJet0_nSV > NSV_MIN]
    q, w = {}, {}
    for c in CLASSES:
        m = mc[mc.cls == c]
        q[c], w[c] = np.nan_to_num(m.FatJet0_ParTPQCD.to_numpy(float), nan=1.0), m.w.to_numpy(float)

    shift_regions = {
        "Top window (nominal)": (sr & topw, 1.0),
        "Top window, non-top MC x 0.5": (sr & topw, 0.5),
        "Top window, non-top MC x 1.5": (sr & topw, 1.5),
        "W window": (sr & p.window(*W_WINDOW), 1.0),
        "All msd": (sr, 1.0),
        "Top window, nSV >= 2": (sr & topw & (n >= 2), 1.0),
        "Top window, nSV >= 3": (sr & topw & (n >= 3), 1.0),
        "All msd, nSV >= 3": (sr & (n >= 3), 1.0),
        "pT > 200, nSV >= 4": (n >= 4, 1.0),
    }
    shifts = {k: PqcdShift(p, *v) for k, v in shift_regions.items()}
    nominal = shifts["Top window (nominal)"]

    plt, hep = setup_mpl()
    plot_pqcd(nominal, plt, hep, plotdir)
    # counted top-jet SF in the top window, for the CR plots
    sf_cr = rows[0]["sf"]
    unc_cr = np.hypot(rows[0]["err"], 0.5 * (rows[0]["hi"] - rows[0]["lo"]))
    msd_rows = plot_msd(p, sf_cr, unc_cr, plt, hep, plotdir)
    plot_signal(nominal, q["signal"], w["signal"], plt, hep, plotdir)
    # nSV >= 4 (pT > 200, QCD MC has 1 event) only in the summary table
    plot_dependence(rows[:-1], sf_cr, unc_cr, plt, hep, plotdir)

    result, uncs = {}, {}
    for c in CLASSES:
        sf_pass, sf_fail = nominal.transfer(q[c], w[c])
        uncs[c] = uncertainties(shifts, q[c], w[c])
        unc = max(total(uncs[c]))
        # the variations move jets between pass and fail
        ratio = w[c][q[c] < PQCD_PASS].sum() / w[c][(q[c] >= PQCD_PASS) & (q[c] < PQCD_FAIL)].sum()
        result[c] = {v: {"pass": round(float(sf_pass + d), 4), "fail": round(float(sf_fail - d * ratio), 4)}
                     for v, d in (("nominal", 0), ("up", unc), ("down", -unc))}
    (args.outdir / "antiqcd_sf_2024.json").write_text(json.dumps(result, indent=1) + "\n")

    lines = [
        "# Anti-QCD SF summary (2024)",
        "",
        f"P(QCD) < {PQCD_PASS:g}; probes: control-tt, {MSD_WINDOW[0]:g} <= msd < {MSD_WINDOW[1]:g}, no leptonic-side AK8 jet, pT > {PT_MIN:g} unless stated.",
        "",
        f"## SFs for the fit (jets with nSV > {NSV_MIN})",
        "",
        "| jets | pass (down - up) | fail (down - up) |",
        "|---|---|---|",
        *[f"| {c} | {r['nominal']['pass']:.2f} ({r['down']['pass']:.2f} - {r['up']['pass']:.2f}) | {r['nominal']['fail']:.2f} ({r['down']['fail']:.2f} - {r['up']['fail']:.2f}) |" for c, r in result.items()],
        "",
        "## Uncertainty of the pass SF",
        "",
        "The larger of the two totals is used in both directions.",
        "",
        "| what could be wrong | " + " | ".join(CLASSES) + " |",
        "|---|" + "---|" * len(CLASSES),
        *[f"| {k} | " + " | ".join(" / ".join(f"{x:+.3f}" for x in uncs[c][k]) for c in CLASSES) + " |" for k in uncs["signal"]],
        "| **total** | " + " | ".join("**-{:.3f} / +{:.3f}**".format(*total(uncs[c])) for c in CLASSES) + " |",
        "",
        "## Top-jet SF (counting)",
        "",
        "| probes | N data | top purity | SF | stat | non-top MC x0.5 - x1.5 |",
        "|---|---|---|---|---|---|",
        *[f"| {r['label']} | {r['n']} | {r['purity']:.3f} | {r['sf']:.3f} | {r['err']:.3f} | {r['lo']:.3f} - {r['hi']:.3f} |" for r in rows],
        "",
        "## CR msd: data/MC before -> after the top-jet SF",
        "",
        f"SF of the top window ({sf_cr:.3f} ± {unc_cr:.3f}) for all top jets. MC scaled to data once, in all P(QCD). Plot: `msd_cr`.",
        "",
        "| msd | all | pass | fail |",
        "|---|---|---|---|",
        *msd_table(msd_rows),
        "",
        f"## Signal SF: shift of P(QCD) applied to SR jets with nSV > {NSV_MIN}",
        "",
        "logit P -> a + b logit P. Ranges in brackets: chi2 < minimum + 1.",
        "",
        "| shift fitted in | a | b | chi2/ndf (no shift) | signal pass | signal fail | top pass | V pass |",
        "|---|---|---|---|---|---|---|---|",
    ]
    rng = lambda v, fmt: f"({min(v):{fmt}} - {max(v):{fmt}})"  # noqa: E731
    for k, m in shifts.items():
        s = {c: m.transfer(q[c], w[c]) for c in CLASSES}
        stat = [m.transfer(q["signal"], w["signal"], par)[0] for par in m.allowed]
        (a, b), (a_all, b_all) = m.par, zip(*m.allowed)
        lines.append(f"| {k} | {a:.2f} {rng(a_all, '.2f')} | {b:.2f} {rng(b_all, '.2f')} | {m.c2:.1f}/{m.ndf} ({m.c2_nominal:.0f}) "
                     f"| {s['signal'][0]:.3f} {rng(stat, '.2f')} | {s['signal'][1]:.3f} | {s['top'][0]:.3f} | {s['V'][0]:.3f} |")

    sig = (q["signal"], w["signal"])
    cut, sf_cut = same_efficiency_cut(p, sr & topw, *sig)
    cut_bkg = [same_efficiency_cut(p, sr & topw, *sig, s)[1] for s in (0.5, 1.5)]
    norm, raw = binned_weights(nominal, *sig)
    lines += [
        "",
        "## Other ways to get the signal SF (top window)",
        "",
        "| method | signal pass |",
        "|---|---|",
        f"| Nominal shift: MC jets above P(QCD) = {nominal.mc_cut():.3f} fail | {nominal.transfer(*sig)[0]:.3f} |",
        f"| No formula: MC cut with the data efficiency, P(QCD) < {cut:.3f} (non-top MC x0.5 - x1.5) | {sf_cut:.3f} {rng(cut_bkg, '.2f')} |",
        f"| Weights data / MC in P(QCD) bins, signal yield conserved (not conserved) | {norm:.3f} ({raw:.2f}) |",
    ]
    (args.outdir / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
