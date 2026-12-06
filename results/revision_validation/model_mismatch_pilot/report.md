# Stage 3C closed-loop model-mismatch pilot

The opt-in runner advances only the certified realised PA state. It calculates the next forecast with the original Gate 4F causal forecast helper and commits one history observation per certified hour. Each four-cell attempt uses one issued action and a shared pre-state. An uncertified attempt stops its case and is written to a separate rejection log before returning.

## Matched controls and archive comparison

| Case | Certified / requested hours | Actual command clipping | False parameter flags |
|---|---:|---|---:|
| DET, archived nominal prefix | 3 / 3 | 0 hours | 0 |
| FIX, archived nominal prefix | 3 / 3 | 0 hours | 0 |
| ADAPT, archived demand +5% prefix | 10 / 10 | Charge clipped in 2 hours, by 1.864 and 1.865 kW | 0 |
| FIX, synthetic electrolyser | 3 / 3 | 0 hours | 0 |
| FIX, synthetic forecast-only +5% demand | 3 / 3 | 10 kW electrolysis switched OFF in all 3 hours | 0 |

The 16 equivalent archived hours matched SOC, H₂, diesel fuel, unserved energy and release flags exactly. ADAPT released at step 1209 after nine certified observations. The requested 0.952381 kg reserve fell to zero, and predicted reference shedding fell from 1e-5 kW to zero. Actual load still produced 1.895035 kWh unserved in that hour. Under matched parameters the largest actual-versus-plan residuals were 0.004430 SOC in archived ADAPT and 0.195020 kg H₂ in the synthetic forecast-only case. The parameter contrasts were zero, yielding a pilot false-alarm count of 0/22 evaluable control hours.

## Plant-only perturbations and combined case

SOC is fractional. Each signed cell below is executed minus planned. The matched-reference residual was zero at each rejected boundary, so the reference residual also equals the reference plant-parameter contrast.

| Intervention | First detection step | Reference SOC / H₂ (kg) | Actual SOC / H₂ (kg) | Actual command clipping | Failed predicate |
|---|---:|---:|---:|---|---|
| Charge efficiency 0.95 → 0.90 | 1200 | −0.001189497 / 0 | −0.001189497 / 0 | None | Reference SOC residual |
| Electrolyser efficiency 0.65 → 0.60 | 24 | 0 / −0.015001500 | 0 / −0.015001500 | None | Reference H₂ residual |
| Electrolyser minimum 10 → 11 kW | 24 | 0 / −0.195019502 | 0 / −0.195019502 | 10 kW electrolyser switched OFF | Reference H₂ residual |
| Demand forecast error +5% with electrolyser efficiency 0.65 → 0.60 | 24 | 0 / −0.015001500 | 0 / −0.195019502 | 10 kW electrolyser switched OFF | Reference H₂ residual |

All four interventions were detected on the first attempted hour, with zero intervals of detection delay. Each detected 1/1 evaluable active hours and certified 0/3 requested hours. In the combined case the actual-input parameter contrast was zero because both actual-input cells switched off electrolysis. The forecast effect was −0.195019502 kg, the reference parameter effect was −0.015001500 kg and the interaction was +0.015001500 kg.

## Verification and scope

35 targeted regressions passed, including causal forecasts, realised-state propagation, history causality and separate rejection logs. All 54 MILP stage solves in 26 pilot attempts returned optimal. The pilot stores 22 certified operating rows and four separate rejected attempts. A consistency check matched consecutive priors to the previous realised next state and verified the manifest hash and archived comparisons. Frozen verification passed before and after for 85 scientific source files and 12 archived evidence files.

The matched controls exercised multi-hour propagation and a real ADAPT release. The injected cases reached their certification stops in the first hour, so the pilot provides no estimate of post-fault recovery or multi-hour accumulation under mismatch. The four detection opportunities are scenario-specific rather than a population sensitivity estimate. The perturbations are controlled synthetic values.

[Configuration manifest](manifest.json) · [Machine-readable summary](summary.json) · [Certified operating results](certified_operating.jsonl) · [Certified attempts](certified_attempts.jsonl) · [Rejected attempts](rejected_attempts.jsonl)
