# Anti-QCD scale factor (first version)

`antiqcd_sf.py` measures how often jets pass P(QCD) < 0.075 (GloParT-v3) in data compared to simulation. It uses top
jets in the mu+jets ttbar control region and extrapolates the result to signal jets.

**Used in the fit** (one number per jet type, no binning in pT, msd or nSV):

| jets | pass: P(QCD) < 0.075 | fail: 0.075 < P(QCD) < 0.6 |
|---|---|---|
| signal | 0.83 ± 0.14 | 1.44 ∓ 0.37 |
| top | 0.86 ± 0.10 | 1.21 ∓ 0.15 |
| V+jets, VV | 0.80 ± 0.16 | 1.14 ∓ 0.12 |

## Usage (from the repo root)

```bash
python studies/control_tt.py --cache studies/cache/<YYMMDD>      # shared with nsv_sf
python studies/antiqcd_sf/antiqcd_sf.py --cache studies/cache/<YYMMDD> --outdir studies/antiqcd_sf/output/<YYMMDD>
```

Output: `summary.md` (all numbers), `antiqcd_sf_2024.json` and `plots/`. To use a new result in the fit, copy the JSON
to `src/hbb/data/sf/` (read by `fitting/scale_factors.py`).

| plot | content |
|---|---|
| `sf_dependence` | top-jet SF in pT, msd and nSV ranges |
| `msd_cr` | msd in the control region for all / pass / fail jets, before and after the top-jet SF |
| `pqcd_fit` | P(QCD) of top jets: data, MC, and MC with the fitted shift (step 2) |
| `signal_pqcd` | P(QCD) of signal jets before and after the same shift |

## Method

**Probe jets.** `control-tt` skim, Mu50 fired, 40 <= msd < 201, no AK8 jet on the leptonic side, pT > 350 GeV. The
nominal measurement uses the top mass window, 140 < msd < 200, with any nSV.

**1. Top-jet SF: counting.** The efficiency is the number of jets with P(QCD) < 0.075 divided by the number of all
probe jets (including P(QCD) > 0.6). In data, the non-top MC is subtracted from both numbers.

    SF = efficiency in data / efficiency in top MC = 0.905 ± 0.013

**2. Signal SF: shifting P(QCD).** Jets in data have higher P(QCD) than in simulation. A jet just below the cut is
then lost, while a jet far below it still passes. Signal has more jets just below the cut than top, so it loses more,
and the top-jet SF cannot be used directly. Instead:

1. Change P(QCD) of every top MC jet with a formula, and fit its two parameters so that the 9-binned P(QCD) distribution
   matches data:

       ln[P_new / (1 - P_new)] = a + b * ln[P_old / (1 - P_old)],     a = 0.10, b = 0.90 (fit results, coincidentally "round" numbers)

   It is a simple shift that keeps P(QCD) between 0 and 1. For example, 0.01 becomes 0.017 and 0.052 becomes 0.075.
2. Apply the same formula to signal MC jets with nSV > 4. Cutting the shifted P(QCD) at 0.075 is the same as cutting the original one at 0.052, so jets with 0.052 < P(QCD) < 0.075 move from pass to fail (with 261207 fit).
3. Signal SF = passing signal jets after / before = 0.83.

The fail SF is counted in the same way (1.44). 

The same formula is applied to the simulated top and V jets with nSV > 4 in the SR. The SF of a set of jets is the fraction of its passing jets with P(QCD) < 0.052. SR top jets have more passing jets just below the cut than the control-region top jets, so their SF (0.86) is lower than the 0.905 counted in the control region.

**3. Uncertainty.** One test for each thing that could be wrong, added in quadrature. Changes of the pass SF:

| what could be wrong | test | signal | top | V |
|---|---|---|---|---|
| limited statistics | fit uncertainty of a and b | -0.01 / +0.02 | -0.01 / +0.03 | -0.02 / +0.03 |
| non-top background in the control region | non-top MC ± 50% | -0.02 / +0.05 | -0.02 / +0.05 | -0.03 / +0.07 |
| the shift depends on the type of jet | fit in the W window | +0.04 | +0.05 | +0.05 |
| the shift depends on nSV | fit with nSV >= 2 | -0.13 | -0.10 | -0.16 |
| method | instead of the shift, weight jets with data/MC in P(QCD) bins | +0.12 | +0.03 | +0.10 |
| **total** | | **-0.14 / +0.14** | **-0.10 / +0.08** | **-0.16 / +0.13** |

The larger side is used in both directions.

In the analysis fit to data there is one nuisance parameter (`antiQCDSF`). It moves jets between pass and fail, in the same direction for signal, top and V.

## Results (261207)

**Top-jet SF**
- 0.905 ± 0.013 in the top window, 0.88 ± 0.02 in the W window, no significant pT dependence. Changing the non-top MC
  by ± 50% moves it by 0.03-0.05.
- The same SF works for 68 < msd < 180 GeV, not only in the top window where it is measured (`msd_cr`). Outside this
  range, data and MC already disagree without the P(QCD) cut.

**Signal SF**

| method | signal SF (pass) |
|---|---|
| nominal shift | 0.83 (0.82-0.85 from the fit uncertainty) |
| shift fitted with non-top MC ± 50%, in the W window, or in all msd | 0.81-0.89 |
| no formula: the cut on top MC that has the data efficiency (0.053), used on signal | 0.84 |
| shift fitted with nSV >= 2 / >= 3, top window | 0.70 / 0.58 |
| shift fitted with nSV >= 3, all msd / nSV >= 4, all msd and pT > 200 | 0.72 / 0.67 |
| no shift: signal weighted with data/MC in P(QCD) bins | 0.95 (1.01 if the yield is not conserved) |



## Combination with the nSV correction

The two corrections are applied one after the other. The anti-QCD SF corrects the fraction of jets with
P(QCD) < 0.075, inclusive in nSV. The nSV correction (`nsv_sf`), measured on jets that pass P(QCD) < 0.075, then
corrects how these jets are distributed in nSV. Their product is the data/MC ratio for jets that pass P(QCD) and have a
given nSV.