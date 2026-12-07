# nSV correction

`nsv_sf.py` measures how well the simulation describes the number of secondary vertices (SVs) in an AK8 jet, in
the mu+jets ttbar control region, and converts it into a scale factor for the SR requirement nSV > 4 on signal.
SVs are counted with the SR definition (ntracks >= 3, dlenSig > 4, dR < 0.8).

## Usage (from the repo root)

```bash
python studies/control_tt.py --cache studies/cache/<YYMMDD>      # shared with antiqcd_sf
python studies/nsv_sf/nsv_sf.py --cache studies/cache/<YYMMDD> --outdir studies/nsv_sf/output/<YYMMDD>
```

Output: `summary.md`, `plots/` and `nsv_sf_2024.json`. To use a new result in the fit, copy the JSON to
`src/hbb/data/sf/` (read by `fitting/scale_factors.py`).

## Method

**Extrapolating to nSV > 4.** Top jets rarely have that many SVs: 6 of 6213 selected data jets so we resort to extrapolation

**Model.** Each simulated jet gets the weight s^nSV, with the total normalization free. s is the data/MC factor
per SV. It is fitted to the data nSV distribution (0, 1, 2, 3, 4, >= 5) with a binned Poisson likelihood.

**Probe jets.** `control-tt` skim, Mu50 fired, 40 <= msd < 201, no AK8 jet on the leptonic side, pT > 350 GeV,
P(QCD) < 0.075 (99% top). No jet trigger is required.

**Uncertainty.** Statistical (data and MC) added in quadrature to the largest change of s between subsets: two pT
ranges, top mass window, fit to nSV 0-3 only, 200 < pT < 350, and fits to probe jets with nSV >= 1 only. The last
ones dominate. The nominal fit includes the jets without any SV and is mostly sensitive to whether a jet has an SV at
all. Without them, the fit is only sensitive to the modelling of additional SVs, and gives s = 1.10 for pT > 200 GeV
(1.06 for pT > 350 GeV).

**Application.** Each simulated jet (signal and non-QCD MC) gets the weight s^nSV / C, where C is the average of
s^nSV over the jets before the nSV cut. Dividing by C keeps the total yield before the cut unchanged, so the
correction only changes the fraction of jets with nSV > 4. C is computed separately for each sample, pT bin and
P(QCD) category (pass / fail). The same s is used in pass and fail.

## Result (261207)

s = 1.043 ± 0.060. For signal with P(QCD) < 0.075, the weights change the nSV > 4 efficiency by a factor
1.09 ± 0.12. This number is only a summary: the fit uses the per-jet weights, with s ± 0.060 as the up/down
variations. The effect is larger for top and V+jets (about ± 23%): their typical jet has only about one SV, so
nSV > 4 selects the far tail of the distribution, which is more sensitive to s.

The corrected simulation describes the data for nSV 0-3. Above that the data are too few to validate it: 11 jets
observed and 18.6 predicted at nSV = 4, 6 observed and 1.4 predicted at nSV >= 5 (prediction from the fit to nSV 0-3).
The uncertainty does not cover the excess at nSV >= 5.
