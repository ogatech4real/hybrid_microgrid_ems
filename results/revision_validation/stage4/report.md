# Stage 4B hydrogen and measured-demand validation

## Fuel-cell witness

All three one-hour witnesses passed with the same realised outcome. Both MILP stages returned optimal. The plant executed 19.99999 kW of fuel-cell output, consumed 1.091017647 kg H₂ and ended at 2.158982353 kg H₂ and SOC 0.500. Executed electric balance residual was zero in all four cells. The measured-in-simulation H₂ inventory change and power/LHV calculation agreed with the consumption ledger within 1e-9 kg. Battery, diesel and electrolysis remained off. Raw unserved energy was 1e-5 kWh, within the approved witness check. This is a simulated P4 mechanism check.

## HY2RES held-out production

The read-only extraction reproduced nine development episodes and one April 12 holdout episode. Fifteen shorter production runs and twenty clock bins with insufficient coverage were excluded. Through-origin least squares on the 355 integrated development bins yielded **189.6932 NL/kWh**. The coefficient was held fixed on April 12.

| April 12 metric | Result | Study-specific threshold |
|---|---:|---:|
| Eligible steady bins within development power support | 102/102, 100% | ≥80% |
| Normalized absolute error | 0.8685% | ≤15% |
| Signed integrated bias | −0.0630% | Absolute value ≤10% |
| Full, untrimmed episode | 2,817.463 NL predicted, 2,813.655 NL recorded | Reported separately |

All three screening thresholds passed. Holdout tank-pressure bin means reached 110.29 bar versus 106.49 bar in development. The coverage result applies to electrical power support. In held-out steady bins, the compressor was active in 17 bins and used 0.5780 kWh, and the purifier used 0.7336 kWh. The production fit stays in NL. Normal-litre reference conditions and the electrical boundary remain unresolved for mass or efficiency calibration.

## January 2 native-scale measured demand

The approved ten users yielded 24 hourly values, 42.516–60.371 kW and 1,170.322 kWh, with January 1 reserved for forecast history. All three cases used zero PV, common terminal bands and the same initial inventory. Totals for DET and ADAPT cover only their certified 23-hour prefixes.

| Policy | Certified hours | Demand / diesel / FC / EL electricity (kWh) | Battery charge / discharge (kWh) | H₂ produced / used (kg) | Diesel fuel (L) | Last certified SOC / H₂ (kg) |
|---|---:|---|---|---|---:|---|
| DET | 23/24 | 1,109.951 / 1,213.115 / 59.577 / 166.394 | 651.792 / 660.067 | 3.245 / 3.250 | 290.885 | 0.310988 / 3.244999949 |
| FIX | 24/24 | 1,170.322 / 1,307.204 / 27.497 / 76.659 | 763.735 / 687.371 | 1.495 / 1.500 | 317.585 | 0.505000 / 3.245000000 |
| ADAPT | 23/24 | 1,109.951 / 1,213.115 / 59.577 / 166.394 | 651.792 / 660.067 | 3.245 / 3.250 | 290.885 | 0.310988 / 3.244999949 |

- **DET and ADAPT** both stopped before the 23:00 dispatch. HiGHS returned Stage 1 infeasible, with no command issued. Their last certified planned and realised H₂ values agreed at 3.244999949 kg, 5.06e-8 kg below the terminal floor. In the exact one-hour constraints, leaving electrolysis off cannot raise inventory, while running at the 10 kW minimum adds about 0.195 kg, above the 3.255 kg ceiling. Electrolysis and fuel-cell use are mutually exclusive. The boundary evidence explains the terminal reachability failure. It leaves the solver's earlier handling of the small bound violation unresolved.
- **FIX** completed and met both terminal bands. Its raw unserved energy of 2.00e-5 kWh failed the existing 1e-7 kWh strict Gate 4F limit. DET and ADAPT each accumulated 3.00e-5 kWh raw shortfall. All three recorded zero engineering loss events under the separate 0.001 kW and 0.001 kWh event convention.
- Maximum absolute electrical residual over certified cells was 1.38e-14 kW. Maximum absolute SOC and H₂ residuals were 1.11e-16 and 1.83e-9 kg. DET and ADAPT each had about 9.39e-8 kWh of electrolyser clipping; FIX had zero. Auxiliary electricity was 4.6225, 2.7475 and 4.6225 kWh for DET, FIX and ADAPT respectively. ADAPT recorded zero emergency checks and releases.

The measured-load run provides feasibility evidence through the completed FIX window. The triplet failed paired qualification, so the fuel totals are diagnostic and support no policy ranking.

## Verification and evidence

35 targeted tests passed. Exactly three one-hour witness dispatches and the three prescribed January 2 policy cases ran. The measured logs contain 70 certified transitions and two separately retained rejected attempts. Frozen verification passed before and after for 85 scientific source files and 12 frozen evidence files. Both local data inputs matched their published MD5s. Configuration and analysis reside in the opt-in `stage4_validation.py` and `stage4_data.py` modules.

[Witness results](witness_summary.json) · [Witness attempts](witness_certified.jsonl) · [HY2RES episode and holdout evidence](hy2res_validation.json) · [Measured demand extraction](norwegian_demand.json) · [Measured-case summary](measured_summary.json) · [Certified operating records](certified_operating.jsonl) · [Certified attempt ledgers](certified_attempts.jsonl) · [Rejected attempts](rejected_attempts.jsonl)
