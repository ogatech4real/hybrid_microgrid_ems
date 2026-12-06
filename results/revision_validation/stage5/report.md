# Stage 5B capacity and forecast validation

All **45 scheduled runs and 684 attempted hours** completed across the three dates. Every transition certified, and **36 of 45 runs passed strict window acceptance**. The nine lag-24 runs completed but failed the strict raw-unserved-energy criterion. This campaign used the **experimental zero Stage 2 reliability allowance**. The frozen baseline retains its 1e-5 kWh allowance. The strict reliability and clipping limits remained 1e-7 kWh per window.

## February qualification

The DET, FIX and ADAPT daily references and both FIX tank fixtures passed strict acceptance, including their terminal checks. The executed low tank filled to **2.500000 kg**, added **0.500000 kg** in hour 1 and consumed **0.750000 kg** in hour 2. Its reference filled to **2.849799 kg**, added **0.849799 kg** and consumed **1.099799 kg**. Both finished at approximately 1.750000 kg and SOC 0.90. Frozen verification passed at this checkpoint, and the campaign continued without changing the manifest.

## Comparison eligibility and findings

| Arm or contrast | Eligible dates out of 3 | Outcome |
|---|---:|---|
| Daily reference policy triplet | 0 | All nine runs passed strict acceptance. The terminal H₂ gap of about 0.250 kg exceeded 0.010 kg on each date. |
| 200 kWh daily battery policy triplet | 1 | February qualified. May and September ended with a 0.020 SOC spread, above 0.005. |
| 200 vs 400 kWh capacity contrast | 0 for every policy | The reference triplets failed terminal matching. Some individual capacity pairs also exceeded the allowed terminal energy or H₂ difference. Executed SOC and inverter limits were active in some windows. The sensitivity evidence is diagnostic. |
| Lag-24 forecast contrast | 0 for every policy | All nine lag-24 runs exceeded strict raw reliability. September FIX also missed its terminal SOC band. |
| Tank control and contrast policy triplets | 3 each | All nine policy-date tank contrasts activated the small tank in execution and qualified. |

**Tank capacity.** The smaller tank increased fuel by **1.410717 L per two-hour fixture** for each of DET, FIX and ADAPT on all three dates. The mean, median, range endpoints and leave-one-date-out mean endpoints round to the same value. Executed fuel-cell output fell from 20.160973 to 13.748625 kWh, and produced and consumed H₂ each fell by 0.349799 kg. Common terminal inventory and balance checks passed. This is the response to the declared synthetic two-hour fixture with native measured demand underneath it.

**Forecast error.** All 216 lag-24 executions used native measured demand. All 1,998 recorded forecast source indices strictly preceded the issue hour. Lead-zero MAE was 5.1783 kW in February, 2.8458 kW in May and 3.3140 kW in September. The nine lag-24 cases had 17.774–73.976 kWh raw unserved energy and 9–13 engineering loss events per day. Stage 2 predicted zero shedding in those cases, and the plant shortfalls arose under the realised demand. One Stage 1 raw shed sum was slightly negative (−2.93e-10 kWh), and its Stage 2 cap inherited that numerical value. All 684 Stage 2 plans had zero raw shedding.

**Policy variability.** In the one eligible 200 kWh daily block, February FIX used 3.650490 L less than DET or ADAPT, and DET and ADAPT tied. This is a single eligible block. No pooled daily ranking is supported. The comparison table keeps all three scheduled dates as the denominator for each contrast. Pooled summaries for the qualifying tank contrasts use the three date blocks and report descriptive paired differences. The dates share one community, so these results carry no population confidence interval.

## Verification and evidence

35 targeted regressions passed, including strict lag-24 causality, executed tank activation, budget limits and rejected-attempt persistence. The run used 1,368 MILP stages and 310.2 seconds of solver wall time. The executed H₂ ledger reconciled exactly at recorded precision across all 684 hours. The rejection log is empty because every attempted transition certified. Window-level scientific exclusions are recorded in the summary and comparison table. Frozen verification passed before, during qualification and after for all 85 scientific source files and 12 archived evidence files.

The manifest, three extracted load slices and source hashes identify the inputs. The operating log retains issued forecasts and source indices, requests, realised ledgers, inventory, residuals and stage shedding. Per-case energy flows, fuel, inventories, clipping and lead-wise forecast metrics are in the summary.

[Manifest](manifest.json) · [Summary](summary.json) · [Comparison table](comparison_table.csv) · [Rejected attempts](rejected_attempts.jsonl) · [Compact operating evidence](certified_attempts.jsonl) · [Measured slices](measured_inputs.json)
