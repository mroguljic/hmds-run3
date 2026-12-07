#!/usr/bin/env python3
"""
Shared input for the tagging SF studies (``nsv_sf``, ``antiqcd_sf``): one reduced cache of the mu+jets ttbar
control region and of the simulated SR jets, plus the probe selection and plotting helpers.

    python studies/control_tt.py --cache studies/cache/<YYMMDD>      (~4 min, reads the skims over xrootd)

Writes ``control_tt.parquet`` (probe pT > 200, data + all control-tt MC) and ``sr_mc.parquet`` (SR candidate jets,
pT > 350 and in the msd window: signal with any nSV; ttbar and V(qq)+jets with nSV > NSV_MIN).
The skim location and the MC grouping are those of ``trigger/trigger_eff.py``.
"""
from __future__ import annotations

import argparse
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import fsspec
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

sys.path.append(str(Path(__file__).parent / "trigger"))
from trigger_eff import (  # noqa: E402
    DATA_PREFIX,
    DEFAULT_SIGNAL,
    DEFAULT_SKIMS,
    LEPSIDE_MAX,
    MSD_WINDOW,
    PQCD_PASS,
    YEAR,
    _sumw,
    mc_group,
)

from hbb.common_vars import NSV_MIN  # noqa: E402
from hbb.pileup_update import PILEUP_COLUMNS, needs_update, update_pileup_weights  # noqa: E402

PQCD_FAIL = 0.6  # upper edge of the SR fail region (fitting/make_hists.py)
PT_MIN = 350.0
TOP_WINDOW = (140.0, 200.0)
W_WINDOW = (65.0, 105.0)
TOP_GROUPS = ("tt1l", "tt2l", "singletop")

JET = ["FatJet0_pt", "FatJet0_msd", "FatJet0_ParTPQCD", "FatJet0_nSV"]
GEN = ["FatJet0_nGenB", "FatJet0_nSVmatched"]
SR_CLASSES = {"top": ["TTto4Q", "TTtoLNu2Q"], "V": ["Zto2Q", "Wto2Q"]}


def read(fs, files, columns, filters):
    def one(f):
        names = pq.read_schema(f, filesystem=fs).names
        update = needs_update(names, YEAR)
        cols = [c for c in [*columns, *(PILEUP_COLUMNS if update else [])] if c in names]
        df = pq.read_table(f, columns=cols, filters=filters, filesystem=fs).to_pandas()
        if update:
            df = update_pileup_weights(df).drop(columns=PILEUP_COLUMNS)
        for c in df.columns:
            if df[c].dtype == object:  # all-null columns
                df[c] = df[c].astype(np.float32)
        return df

    with ThreadPoolExecutor(8) as ex:
        dfs = [d for d in ex.map(one, files) if len(d)]
    return pd.concat(dfs, ignore_index=True) if dfs else None


def load(cache, skim_dir=DEFAULT_SKIMS, signal_dir=DEFAULT_SIGNAL):
    cache.mkdir(parents=True, exist_ok=True)
    fs, root = fsspec.core.url_to_fs(skim_dir)
    samples = sorted(Path(p).name for p in fs.ls(root, detail=False))

    out = []
    for s in samples:
        group = "data" if s.startswith(DATA_PREFIX) else mc_group(s)
        if group is None:
            continue
        files = fs.glob(f"{root}/{s}/parquet/nominal/control-tt/*.parquet")
        df = read(fs, files, [*JET, *GEN, "LepSideFatJet_pt", "Mu50", "weight"], [("FatJet0_pt", ">", 200.0)])
        if df is None:
            continue
        df["w"] = 1.0 if group == "data" else df["weight"] / _sumw(fs, f"{root}/{s}")
        out.append(df.drop(columns="weight").assign(group=group))
        print(f"  control-tt {s:45s} {len(df):8d}", flush=True)
    pd.concat(out, ignore_index=True).to_parquet(cache / "control_tt.parquet")

    kin = [("FatJet0_pt", ">", PT_MIN), ("FatJet0_msd", ">", MSD_WINDOW[0]), ("FatJet0_msd", "<", MSD_WINDOW[1])]
    sig = read(fs, fs.glob(f"{fsspec.core.url_to_fs(signal_dir)[1]}/parquet/nominal/signal-all/*.parquet"),
               [*JET, *GEN, "weight"], kin)
    out = [sig.rename(columns={"weight": "w"}).assign(cls="signal")]
    for cls, prefixes in SR_CLASSES.items():
        for s in [s for s in samples if s.startswith(tuple(prefixes))]:
            files = fs.glob(f"{root}/{s}/parquet/nominal/signal-all/*.parquet")
            df = read(fs, files, [*JET, *GEN, "weight"], [*kin, ("FatJet0_nSV", ">", NSV_MIN)])
            if df is None:
                continue
            df["w"] = df["weight"] / _sumw(fs, f"{root}/{s}")
            out.append(df.drop(columns="weight").assign(cls=cls))
            print(f"  SR {s:45s} {len(df):8d}", flush=True)
    pd.concat(out, ignore_index=True).to_parquet(cache / "sr_mc.parquet")


class Probes:
    """control-tt probe jets: Mu50, msd window, no AK8 jet on the leptonic side."""

    def __init__(self, cache):
        d = pd.read_parquet(Path(cache) / "control_tt.parquet")
        d = d[
            d.Mu50.astype(bool)
            & (d.FatJet0_msd >= MSD_WINDOW[0])
            & (d.FatJet0_msd < MSD_WINDOW[1])
            & (d.LepSideFatJet_pt < LEPSIDE_MAX)
        ].reset_index(drop=True)
        self.df = d
        self.pt, self.msd = d.FatJet0_pt.to_numpy(), d.FatJet0_msd.to_numpy()
        self.nsv = d.FatJet0_nSV.to_numpy().astype(int)
        self.pqcd = np.nan_to_num(d.FatJet0_ParTPQCD.to_numpy(float), nan=1.0)
        self.w = d.w.to_numpy(float)
        self.group = d.group.to_numpy()
        self.data = self.group == "data"
        self.top = np.isin(self.group, TOP_GROUPS)
        self.bkg = ~self.data & ~self.top
        self.passed = self.pqcd < PQCD_PASS
        self.sr_pt = self.pt > PT_MIN

    def window(self, lo, hi):
        return (self.msd >= lo) & (self.msd < hi)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--skim-dir", default=DEFAULT_SKIMS)
    p.add_argument("--signal-dir", default=DEFAULT_SIGNAL)
    a = p.parse_args()
    load(a.cache, a.skim_dir, a.signal_dir)
