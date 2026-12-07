"""
Replace the pileup weights stored in 2024 skims made before the switch to the official LUM POG weights.

Those skims (261005 and older) used ``data/puWeights_2024.json`` clipped at 4, which costs the "up"
variation ~5.5% of its normalization, and they do not store nTrueInt. The weights are constant in each
nTrueInt bin, and the pair (pileupUp / weight, pileupDown / weight) is different in every bin, so the bin can
be recovered exactly and the official, unclipped weights applied without a reskim.

Newer skims store ``Pileup_nTrueInt`` and already have the official weights; they are left untouched.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import correctionlib
import numpy as np
import pandas as pd

DATA = Path(__file__).parent / "data"
OLD_FILE, OLD_NAME, OLD_CLIP = "puWeights_2024.json", "Pileup", 4.0
NEW_FILE, NEW_NAME = "puWeights_2024_CDEFGHI.json.gz", "Collisions24_CDEFGHI_goldenJSON"
PILEUP_COLUMNS = ["pileupUp", "pileupDown"]
TOLERANCE = 1e-5
_KEY = np.pi  # combines the two ratios into one sortable number


@lru_cache(maxsize=1)
def _tables():
    x = np.arange(100) + 0.5
    old = correctionlib.CorrectionSet.from_file(str(DATA / OLD_FILE))[OLD_NAME]
    new = correctionlib.CorrectionSet.from_file(str(DATA / NEW_FILE))[NEW_NAME]
    o = {v: np.minimum(old.evaluate(x, v), OLD_CLIP) for v in ("nominal", "up", "down")}
    n = {v: new.evaluate(x, v) for v in ("nominal", "up", "down")}
    ok = o["nominal"] > 0
    up, down = o["up"][ok] / o["nominal"][ok], o["down"][ok] / o["nominal"][ok]
    order = np.argsort(up + _KEY * down)
    tab = {
        "up": up[order],
        "down": down[order],
        "key": (up + _KEY * down)[order],
        **{f"f_{v}": (n[v][ok] / o["nominal"][ok])[order] for v in n},
    }
    if np.diff(tab["key"]).min() < 10 * TOLERANCE:
        raise RuntimeError("pileup weight ratios are not unique per nTrueInt bin")
    return tab


def needs_update(column_names, year: str) -> bool:
    """True for a 2024 MC skim with the old pileup weights (schema column names as input)."""
    return (
        year == "2024"
        and "Pileup_nTrueInt" not in column_names
        and all(c in column_names for c in PILEUP_COLUMNS)
    )


def update_pileup_weights(events: pd.DataFrame) -> pd.DataFrame:
    """
    Rescale every weight column (``weight*``, ``*Up``, ``*Down``) from the old to the official pileup weights.
    Needs ``weight``, ``pileupUp`` and ``pileupDown``. Raises if the stored ratios do not match the old weights.
    """
    if not len(events):
        return events
    t = _tables()
    w = events["weight"].to_numpy(float)
    nonzero = w != 0
    safe = np.where(nonzero, w, 1.0)
    up, down = (events[c].to_numpy(float) / safe for c in PILEUP_COLUMNS)

    key = up + _KEY * down
    i = np.clip(np.searchsorted(t["key"], key), 1, len(t["key"]) - 1)
    i -= key - t["key"][i - 1] < t["key"][i] - key
    bad = nonzero & (np.maximum(abs(up - t["up"][i]), abs(down - t["down"][i])) > TOLERANCE)
    if bad.any():
        raise RuntimeError(
            f"{bad.sum()}/{len(events)} events have pileup weights that do not come from {OLD_FILE} (clipped at "
            f"{OLD_CLIP:g}); refusing to replace them."
        )

    events = events.copy()
    for c in events.columns:
        if c in ("weight", "weight_noxsec") or (c.endswith(("Up", "Down")) and c not in PILEUP_COLUMNS):
            events[c] = events[c].to_numpy(float) * t["f_nominal"][i]
    events["pileupUp"] = w * t["f_up"][i]
    events["pileupDown"] = w * t["f_down"][i]
    return events
