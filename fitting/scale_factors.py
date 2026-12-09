"""
Per-event data/MC scale factors for the SR templates (signal and non-QCD MC), evaluated from the skim columns.

- triggerSF: ``studies/trigger``, pT x PNet Xbb, same weight in every category.
- nSVSF: ``studies/nsv_sf``, weight s^nSV, normalized to conserve the yield before the nSV cut per dataset, pT bin and
  P(QCD) category. It is measured on jets with P(QCD) < 0.075, hence the normalization within the category.
- antiQCDSF: ``studies/antiqcd_sf``, one number per jet class for pass and for fail, anticorrelated. Measured
  inclusively in nSV, so that the product with nSVSF does not double count.

The measured values are committed in ``src/hbb/data/sf/``.
"""

from __future__ import annotations

import json
from pathlib import Path

import correctionlib
import numpy as np

import hbb

SF_DIR = Path(hbb.__file__).parent / "data" / "sf"
SF_NAMES = ("triggerSF", "nSVSF", "antiQCDSF")
SF_COLUMNS = ["FatJet0_pt", "FatJet0_pnetTXbb", "FatJet0_nSV"]


def is_sf_syst(syst: str) -> bool:
    return syst.removesuffix("Up").removesuffix("Down") in SF_NAMES


class ScaleFactors:
    def __init__(self, year: str, active: list[str]):
        unknown = set(active) - set(SF_NAMES)
        if unknown:
            raise ValueError(f"Unknown scale factors {sorted(unknown)}; available: {SF_NAMES}")
        self.active = active
        if "triggerSF" in active:
            self.trigger = correctionlib.CorrectionSet.from_file(str(SF_DIR / f"trigger_sf_{year}.json"))["trigger_sf"]
        if "nSVSF" in active:
            self.nsv = json.loads((SF_DIR / f"nsv_sf_{year}.json").read_text())
        if "antiQCDSF" in active:
            self.antiqcd = json.loads((SF_DIR / f"antiqcd_sf_{year}.json").read_text())

    @staticmethod
    def jet_class(process):
        return {"Signal": "signal", "ttbar": "top", "singlet": "top"}.get(process, "V")

    def weights(self, process, data, categories, base_weight, pt_bins, syst="nominal"):
        """
        {category: SF weight per event}. `categories` maps "pass" / "fail" to the masks *without* the nSV cut.
        `syst` is e.g. "nSVSFUp"; anything that is not an SF variation gives the nominal SFs.
        """

        def variation(name):
            return {f"{name}Up": "up", f"{name}Down": "down"}.get(syst, "nominal")

        pt = data["FatJet0_pt"].to_numpy(float)
        common = np.ones(len(data))
        if "triggerSF" in self.active:
            xbb = np.nan_to_num(data["FatJet0_pnetTXbb"].to_numpy(float), nan=0.0)
            common = self.trigger.evaluate(variation("triggerSF"), pt, xbb)

        out = {}
        for cat, mask in categories.items():
            w = common.copy()
            if "nSVSF" in self.active:
                shift = {"nominal": 0, "up": 1, "down": -1}[variation("nSVSF")]
                r = (self.nsv["s"] + shift * self.nsv["unc"]) ** data["FatJet0_nSV"].to_numpy(float)
                for lo, hi in zip(pt_bins[:-1], pt_bins[1:]):
                    b = np.asarray(mask) & (pt >= lo) & (pt < hi)
                    num, den = (base_weight[b] * r[b]).sum(), base_weight[b].sum()
                    if num > 0 and den > 0:
                        r[b] *= den / num
                w *= r
            if "antiQCDSF" in self.active:
                w *= self.antiqcd[self.jet_class(process)][variation("antiQCDSF")][cat]
            out[cat] = w
        return out
