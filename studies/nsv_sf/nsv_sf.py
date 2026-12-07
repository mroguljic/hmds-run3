#!/usr/bin/env python3
"""
Data/MC correction of the SV multiplicity, measured in the mu+jets ttbar control region. See README.md.

MC probe jets are reweighted by s^nSV with a free normalization; s (the data/MC factor per SV) is fitted to the nSV
distribution of SR-like probes (pT > 350, P(QCD) < 0.075). The signal nSV > NSV_MIN efficiency SF follows from
applying s^nSV to simulated signal jets.

    python studies/nsv_sf/nsv_sf.py --cache studies/cache/<YYMMDD> --outdir studies/nsv_sf/output/<YYMMDD>
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import brentq, minimize_scalar

sys.path.append(str(Path(__file__).parents[1]))
from control_tt import PQCD_FAIL, PQCD_PASS, PT_MIN, TOP_WINDOW, Probes  # noqa: E402
from trigger_eff import C_MC, cms_label, savefig, setup_mpl  # noqa: E402

from hbb.common_vars import NSV_MIN  # noqa: E402

NBINS = 6  # nSV = 0, 1, 2, 3, 4, >= 5


class Fit:
    """Binned Poisson fit of s in the probes selected by `sel`, using nmin <= nSV <= nmax (nmax = None: no limit)."""

    def __init__(self, p, sel, nmin=0, nmax=None):
        self.n = np.arange(int(p.nsv[sel].max()) + 1)
        self.data = np.bincount(np.minimum(p.nsv[sel & p.data], NBINS - 1), minlength=NBINS).astype(float)
        m = sel & ~p.data
        self.mc = np.bincount(p.nsv[m], weights=p.w[m], minlength=len(self.n))
        self.mc2 = np.bincount(p.nsv[m], weights=p.w[m] ** 2, minlength=len(self.n))
        bins = np.arange(NBINS)
        self.use = (bins >= nmin) & (bins <= (NBINS if nmax is None else nmax))
        self.s = minimize_scalar(self.nll, bounds=(0.5, 2.0), method="bounded", options={"xatol": 1e-6}).x
        f = lambda s: self.nll(s) - self.nll(self.s) - 0.5  # noqa: E731
        stat_data = 0.5 * (brentq(f, self.s, 2.5) - brentq(f, 0.3, self.s))
        self.err = np.hypot(stat_data, self.mc_stat())
        mu = self.predict(self.s)
        self.mc_err = np.sqrt(self.fold(self.mc2 * self.s ** (2 * self.n))) * self.norm(self.s)
        chi2 = (self.data - mu) ** 2 / (mu + self.mc_err**2)
        self.chi2, self.ndf = chi2[self.use].sum(), self.use.sum() - 2

    @staticmethod
    def fold(h):
        h = np.pad(h, (0, max(0, NBINS - len(h))))
        return np.append(h[: NBINS - 1], h[NBINS - 1 :].sum())

    def norm(self, s, mc=None):
        mu = self.fold((self.mc if mc is None else mc) * s**self.n)
        return self.data[self.use].sum() / mu[self.use].sum()

    def predict(self, s, mc=None):
        mc = self.mc if mc is None else mc
        return self.fold(mc * s**self.n) * self.norm(s, mc)

    def nll(self, s, mc=None):
        mu = np.maximum(self.predict(s, mc)[self.use], 1e-9)
        return (mu - self.data[self.use] * np.log(mu)).sum()

    def mc_stat(self, ntoys=200):
        rng = np.random.default_rng(1)
        toys = []
        for _ in range(ntoys):
            mc = np.maximum(rng.normal(self.mc, np.sqrt(self.mc2)), 0)
            toys.append(minimize_scalar(self.nll, args=(mc,), bounds=(0.5, 2.0), method="bounded").x)
        return np.std(toys)


def signal_sf(sig, s):
    """SF of eps(nSV > NSV_MIN) for signal jets with P(QCD) < PQCD_PASS."""
    sig = sig[sig.FatJet0_ParTPQCD < PQCD_PASS]
    n, w = sig.FatJet0_nSV.to_numpy(), sig.w.to_numpy()
    c = w * s**n
    hi = n > NSV_MIN
    return (c[hi].sum() / c.sum()) / (w[hi].sum() / w.sum())


def plot_nsv(fit, total, plt, hep, plotdir):
    fig, (ax, rax) = plt.subplots(2, 1, figsize=(10, 10), sharex=True, gridspec_kw={"height_ratios": [3, 1], "hspace": 0.05})
    edges, x = np.arange(NBINS + 1) - 0.5, np.arange(NBINS)
    before, after = fit.predict(1.0), fit.predict(fit.s)
    ax.stairs(before, edges, color="0.5", lw=2, ls="--", label="MC, uncorrected")
    ax.stairs(after, edges, color=C_MC, lw=3, label=rf"MC $\times\,s^{{nSV}}$, s = {fit.s:.3f} ± {total:.3f}")
    ax.errorbar(x, fit.data, np.sqrt(fit.data), fmt="o", color="black", ms=8, label="Data")
    ax.set_yscale("log")
    ax.set_ylim(0.5, fit.data.max() * 30)
    ax.set_ylabel("Probe jets")
    ax.legend(fontsize=18, loc="upper right")
    ax.text(0.97, 0.66, rf"$\mu$+jets $t\bar{{t}}$ CR, $p_T$ > {PT_MIN:g} GeV, P(QCD) < {PQCD_PASS:g}", transform=ax.transAxes, fontsize=17, ha="right")
    up, down = fit.predict(fit.s + total), fit.predict(fit.s - total)
    hi, lo = np.maximum(up, down) / after - 1, 1 - np.minimum(up, down) / after
    mc_rel = fit.mc_err / after
    rax.stairs(1 + np.hypot(hi, mc_rel), edges, baseline=1 - np.hypot(lo, mc_rel), fill=True, color="0.85", label=r"Unc. on s $\oplus$ MC stat.")
    rax.stairs(1 + hi, edges, baseline=1 - lo, fill=True, color=C_MC, alpha=0.4, label="Unc. on s")
    rax.stairs(before / after, edges, baseline=None, color="0.5", lw=2, ls="--")
    rax.errorbar(x, fit.data / after, np.sqrt(fit.data) / after, fmt="o", color="black", ms=7)
    rax.axhline(1, color="0.4", lw=1)
    rax.set_ylim(0.4, 1.9)
    for i in np.flatnonzero(fit.data / after > 1.9):  # off-scale points
        rax.annotate("", (i, 1.87), (i, 1.5), arrowprops={"arrowstyle": "->", "lw": 2})
        rax.text(i + 0.08, 1.55, f"{fit.data[i] / after[i]:.1f} ± {np.sqrt(fit.data[i]) / after[i]:.1f}", fontsize=14)
    rax.set_ylabel("Ratio to\ncorrected MC", fontsize=17)
    rax.set_xticks(x, [*map(str, range(NBINS - 1)), rf"$\geq${NBINS - 1}"])
    rax.set_xlabel("Probe jet nSV")
    rax.legend(fontsize=14, loc="upper left", ncol=2)
    cms_label(hep, ax)
    savefig(fig, plotdir, "nsv_fit")
    plt.close(fig)


def plot_subsets(fits, total, plt, hep, plotdir):
    fig, ax = plt.subplots(figsize=(12, 9))
    y = np.arange(len(fits))[::-1]
    s0 = next(iter(fits.values()))[0].s
    ax.axvspan(s0 - total, s0 + total, color=C_MC, alpha=0.25, lw=0, label="Nominal ± total unc.")
    for yi, (f, role) in zip(y, fits.values()):
        ax.errorbar(f.s, yi, xerr=f.err, fmt="o" if role != "info" else "s", ms=9, color="black" if role != "info" else "0.55")
    ax.axvline(1, color="0.5", ls=":", lw=1.5)
    ax.set_yticks(y, list(fits), fontsize=16)
    ax.minorticks_off()
    ax.set_ylim(-0.7, len(fits) + 0.4)
    ax.set_xlabel("Data/MC factor per SV, s")
    ax.plot([], [], "s", color="0.55", label="Not used in the uncertainty")
    ax.legend(fontsize=16, loc="upper right")
    cms_label(hep, ax)
    savefig(fig, plotdir, "s_subsets")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cache", type=Path, required=True)
    ap.add_argument("--outdir", type=Path, required=True)
    args = ap.parse_args()
    plotdir = args.outdir / "plots"
    plotdir.mkdir(parents=True, exist_ok=True)

    import pandas as pd

    p = Probes(args.cache)
    mc = pd.read_parquet(args.cache / "sr_mc.parquet")
    sig = mc[mc.cls == "signal"]

    sr, ok = p.sr_pt, p.passed
    # role: nominal / syst (deviation enters the uncertainty) / info (different jet type, shown only)
    fits = {
        "Nominal: pT > 350, P(QCD) < 0.075": (Fit(p, sr & ok), "nominal"),
        "350 < pT < 450": (Fit(p, sr & ok & (p.pt < 450)), "syst"),
        "pT > 450": (Fit(p, ok & (p.pt >= 450)), "syst"),
        "Top mass window": (Fit(p, sr & ok & p.window(*TOP_WINDOW)), "syst"),
        "Fit nSV = 0-3 only": (Fit(p, sr & ok, nmax=3), "syst"),
        "200 < pT < 350": (Fit(p, ok & ~sr), "syst"),
        # without the nSV = 0 bin: only sensitive to the modelling of additional SVs
        "Fit nSV >= 1 only, pT > 350": (Fit(p, sr & ok, nmin=1), "syst"),
        "Fit nSV >= 1 only, pT > 200": (Fit(p, ok, nmin=1), "syst"),
        "SR fail: 0.075 < P(QCD) < 0.6": (Fit(p, sr & ~ok & (p.pqcd < PQCD_FAIL)), "info"),
        "Any P(QCD)": (Fit(p, sr), "info"),
    }
    nom = next(iter(fits.values()))[0]
    syst = max(abs(f.s - nom.s) for f, r in fits.values() if r == "syst")
    total = round(float(np.hypot(nom.err, syst)), 2)
    sf = {k: signal_sf(sig, nom.s + d) for k, d in (("nominal", 0), ("up", total), ("down", -total))}
    extrap = fits["Fit nSV = 0-3 only"][0]
    pred, obs = extrap.predict(extrap.s), extrap.data

    plt, hep = setup_mpl()
    plot_nsv(nom, total, plt, hep, plotdir)
    plot_subsets(fits, total, plt, hep, plotdir)

    (args.outdir / "nsv_sf_2024.json").write_text(json.dumps({"s": round(nom.s, 4), "unc": round(total, 4)}) + "\n")
    top = sr & ok & p.top
    d = p.df
    gen = lambda n, m, b, w: (np.average(n, weights=w), np.average(m, weights=w) / np.average(n, weights=w), np.average(b, weights=w))  # noqa: E731
    g_top = gen(p.nsv[top], d.FatJet0_nSVmatched[top], d.FatJet0_nGenB[top], p.w[top])
    sp = sig[sig.FatJet0_ParTPQCD < PQCD_PASS]
    g_sig = gen(sp.FatJet0_nSV, sp.FatJet0_nSVmatched, sp.FatJet0_nGenB, sp.w)
    lines = [
        "# nSV correction summary (2024)",
        "",
        f"- **s = {nom.s:.3f} ± {total:.3f}** (stat {nom.err:.3f}, syst {syst:.3f} = largest deviation of the 'syst' rows; total rounded)",
        f"- **Signal eps(nSV > {NSV_MIN}) SF = {sf['nominal']:.3f}** ({sf['down']:.3f} - {sf['up']:.3f})",
        "",
        "| probes | role | N data in fit | s | stat | chi2/ndf |",
        "|---|---|---|---|---|---|",
        *[f"| {k} | {r} | {f.data[f.use].sum():.0f} | {f.s:.3f} | {f.err:.3f} | {f.chi2:.1f}/{f.ndf} |" for k, (f, r) in fits.items()],
        "",
        "## nSV distribution, nominal probes",
        "",
        "| nSV | data | MC (scaled to data) | MC x s^nSV |",
        "|---|---|---|---|",
        *[f"| {'>= ' if i == NBINS - 1 else ''}{i} | {nom.data[i]:.0f} | {nom.predict(1.0)[i]:.1f} | {nom.predict(nom.s)[i]:.1f} |" for i in range(NBINS)],
        "",
        f"Extrapolation test (fit nSV 0-3, predict >= 4): {obs[4:].sum():.0f} data, {pred[4:].sum():.1f} predicted "
        f"(nSV = 4: {obs[4]:.0f} / {pred[4]:.1f}, nSV >= 5: {obs[5]:.0f} / {pred[5]:.1f}).",
        "",
        "## Jets the correction is measured on / applied to (P(QCD) < 0.075, pT > 350)",
        "",
        "| | mean nSV | SVs gen-matched to a B/C hadron | mean number of B hadrons |",
        "|---|---|---|---|",
        f"| ttbar CR probes (top MC) | {g_top[0]:.2f} | {g_top[1]:.2f} | {g_top[2]:.2f} |",
        f"| signal | {g_sig[0]:.2f} | {g_sig[1]:.2f} | {g_sig[2]:.2f} |",
    ]
    (args.outdir / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
