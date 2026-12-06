# Stage 4C January 2 terminal reachability

**No jointly admissible triplet was established.** The original setup stopped DET and ADAPT in the final hour. A common planning guard let all three policies complete with identical terminal inventories, but each still exceeded the original strict raw-shortfall limit of 1e-7 kWh. Fuel totals are diagnostic. No fuel ranking was made.

## Final boundary reconstruction

All six original boundaries were replayed from their recorded realised states, hourly inputs and causal history. Issued actions, simulator ledgers and outcomes matched exactly. The final two horizons had two and one steps. The actual MILP rows imposed terminal SOC 0.495–0.505 and H₂ 3.245–3.255 kg on both horizons for all policies. ADAPT imposed the H₂ floor through its safety-floor argument. The evidence contains the complete raw primals for every feasible stage at these boundaries, the exact terminal rows, adapter output and all four simulator branches.

| Policy | Hour | Prior SOC / H₂ (kg) | Selected first-hour dispatch | Realised SOC / H₂ (kg) |
|---|---|---|---|---|
| DET and ADAPT | 22:00 | 0.443688202 / 3.244999949 | Battery discharge 50.42599 kW, planned shed 1e-5 kW, both H₂ converters OFF | 0.310988228 / 3.244999949 |
| DET and ADAPT | 23:00 | 0.310988228 / 3.244999949 | Stage 1 infeasible (SciPy 2, HiGHS 8), no primal or issued command | No transition |
| FIX | 22:00 | 0.633894711 / 3.245000000 | Diesel 50.426 kW, first-hour shed zero, both H₂ converters OFF | 0.633894711 / 3.245000000 |
| FIX | 23:00 | 0.633894711 / 3.245000000 | Diesel 20 kW and battery discharge 48.97999 kW, shed zero | 0.505000000 / 3.245000000 |

### Why DET and ADAPT stopped

At 19:00 the selected plan already landed about 4.87e-8 kg below the H₂ floor. Executed electrolysis was 9.39e-8 kW below its request for that hour, adding about 1.83e-9 kg to the deficit. Inventory then stayed unchanged through 22:00. The two-step solve at 22:00 reported optimal with both converters off in the final step and terminal H₂ still 5.06e-8 kg below its model row. This shows that a small numerical bound violation was admitted in an earlier horizon. Its persistence through idle hours accounts for the inherited state.

At 23:00, leaving electrolysis off preserves the deficit, and fuel-cell use would reduce inventory. Turning on electrolysis at its 10 kW minimum adds about 0.19502 kg in the one remaining hour, overshooting the ceiling. The converters are mutually exclusive. Earlier dispatch selected the inventory trajectory, numerical feasibility admitted a small deficit and the discrete final-hour controls made it unreachable under the exact band. In two isolated probes, snapping only the inherited H₂ to exactly 3.245 kg restored optimal and certified final transitions. This establishes the boundary trigger with the earlier battery and commitment states held fixed. The reason HiGHS accepted the slight bound violation in the preceding horizon remains unresolved.

### FIX raw shortfall

At 00:00 and 20:00, Stage 1 found zero shedding. Stage 2 used its entire 1e-5 kWh allowance in the first hour of each solve. Realised load shortfall matched the planned shed, yielding 2e-5 kWh over the day with zero engineering loss events. In isolated solves from the same saved states, setting the allowance to zero eliminated both shortfalls. At 00:00 the selected dispatch changed from 27.49725 kW fuel-cell output plus battery discharge to battery-only supply. At 20:00 battery discharge rose by approximately 1e-5 kW. These probes were local, with no state carried into the next dispatch. The original strict 1e-7 kWh comparison limit and baseline allowance were retained for both day-level configurations.

## One alternative, specified before replay

For horizons with 2–12 hours remaining, raise the common planning H₂ floor by 1e-6 kg. Restore the original 3.245 kg floor for the one-hour final solve. The guard is about twenty times the observed deficit and far smaller than one minimum-load electrolyser increment. This tests numerical headroom ahead of the discrete final dispatch. The final H₂ band, SOC bounds, initial states, inputs, reserve policy logic and solver settings stay as in Stage 4B.

| Configuration and policy | Certified hours | Strict pass | Last certified SOC / H₂ (kg) | Diesel (L) | H₂ produced / used (kg) | Raw shed / EL clipping (kWh) |
|---|---:|---|---|---:|---|---|
| Original DET | 23/24 | No | 0.310988 / 3.244999949 | 290.885 | 3.245000 / 3.250000 | 3e-5 / 9.39e-8 |
| Original FIX | 24/24 | No | 0.505000 / 3.245000000 | 317.585 | 1.495000 / 1.500000 | 2e-5 / 0 |
| Original ADAPT | 23/24 | No | 0.310988 / 3.244999949 | 290.885 | 3.245000 / 3.250000 | 3e-5 / 9.39e-8 |
| Guarded DET | 24/24 | No | 0.505000 / 3.245001000 | 328.113 | 3.245001 / 3.250000 | 2e-5 / 0 |
| Guarded FIX | 24/24 | No | 0.505000 / 3.245001000 | 317.585 | 1.495001 / 1.500000 | 2e-5 / 0 |
| Guarded ADAPT | 24/24 | No | 0.505000 / 3.245001000 | 328.113 | 3.245001 / 3.250000 | 2e-5 / 0 |

The original mixed-duration prefixes cannot be paired at terminal time. Their last-certified FIX versus DET/ADAPT differences were 0.194012 SOC and 5.06e-8 kg H₂. For the guarded configuration all three pairwise terminal SOC and H₂ differences were exactly zero. All six runs recorded zero engineering loss events. The guard resolved terminal reachability in this replay, while Stage 2 shedding still prevented strict acceptance. Work stopped after this alternative.

**Verification and provenance.** Twelve targeted regressions passed. Frozen verification passed before and after for 85 scientific source and 12 archived evidence files. Stage 4B input evidence hashes also matched before and after. The machine-readable diagnostic records retain both rejected boundaries, complete two-horizon and one-horizon raw primals where available, the four local probes and all 72 guarded attempts. The final evidence record embeds the exact audit runner for reproduction.

[Comparison summary](comparison_summary.json) · [Diagnostic evidence](diagnostic_evidence.jsonl)
