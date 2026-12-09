# Forensic report on the four frozen Gate 4F dispatch stops

All four demand +5% boundaries reproduced through the original Gate 4F entry point. FIX denotes `fixed_2kg` and ADAPT denotes `adaptive_release`. The 90 accepted prefix rows matched the archived SOC, H₂, diesel fuel and forecast-reference mismatch values exactly. Both MILP stages returned SciPy status 0 (HiGHS Status 7, Optimal) at every boundary, including both adaptive emergency candidates. The dispatch adapter certified each selected command.

## Checks that stopped execution

The frozen guard at `src/experiments/gate4f_forecast_consistency.py:89` raises “Physical balance or forecast-reference model/plant mismatch” when either execution ledger exceeds 1e-6 kW absolute electrical residual or the maximum absolute forecast-reference SOC/H₂ residual exceeds 1e-3. Only the forecast-reference H₂ residual tripped the guard in these four cases. The rejected hour was excluded from each certified prefix.

| Step / policy | Certified hours | Battery discharge, planned and executed (kW) | Diesel, planned → executed (kW) | Electrolyser, planned → executed (kW) | Electrical residual, actual / reference (kW) | SOC residual, actual / reference | H₂ residual, actual / reference (kg) |
|---|---:|---:|---:|---:|---:|---:|---:|
| 1223 / FIX | 23 | 15.2816103 | 43.6923695 → 43.6923695 | 10 → 0 | 7.11e-15 / 5.33e-15 | 0 / 0 | −0.195019502 / −0.195019502 |
| 1223 / ADAPT | 23 | 15.2816103 | 43.6923695 → 43.6923695 | 10 → 0 | 0 / −1.78e-15 | 0 / 0 | −0.195019502 / −0.195019502 |
| 3221 / FIX | 21 | 9.5377245 | 5.77e-15 → 0 | 9.999990989 → 0 | 0 / 3.55e-15 | −1.11e-16 / −1.11e-16 | −0.195019326 / −0.195019326 |
| 5223 / ADAPT | 23 | 29.5416583 | 20 → 20 | 10 → 0 | 6.22e-15 / 6.22e-15 | 0 / 0 | −0.195019502 / −0.195019502 |

Both plant branches executed the same equipment commands at each boundary. Battery charging and fuel-cell dispatch were zero throughout. The electrolyser commitment changed from ON to OFF in all four cases. Diesel stayed ON at 1223 and 5223 and OFF at 3221. Executed unserved power was zero in both branches at each frozen stop. State residuals are executed minus planned. The JSON preserves unrounded values, commitment commands, raw solver primals, and the complete execution ledgers.

## Mechanisms and Stage 2 counterfactuals

- **1223, both policies.** Stage 1 found 0 kWh unserved. Stage 2 used its entire 1e-5 kWh allowance in the first hour. The planned reference electrical residual was approximately −1e-5 kW with shedding removed and within 6e-14 kW of zero with shedding included. The simulator prioritised community load, reducing the nominal 10 kW electrolysis candidate to 9.999990097 kW. This failed `new_p_el + TOL < min_on` at `src/sim/microgrid_simulator.py:228` (1e-8 kW tolerance and 10 kW minimum). Shutdown removed 0.195019502 kg of planned production.
- **3221, FIX.** The first-hour MILP balance closed with zero first-hour shedding. Its raw commitment was 0.9999990988969434 and its power was 9.99999098896942 kW, consistent with the raw minimum-power constraint `el >= 10 × ue`. The command rounded commitment to 1, then plant enforcement raised power to 10 kW. With the compressor load included, this added approximately 1e-5 kW of demand. The same minimum-power check then shut down electrolysis. This establishes the dispatch mechanism. The reason HiGHS returned that near-integer incumbent, and any causal contribution from the horizon-wide Stage 2 allowance, remain untested.
- **5223, ADAPT.** Stage 1 found 0 kWh unserved. The selected Stage 2 solution used the full 1e-5 kWh allowance in the first hour, accounting for the approximately 1e-5 kW reference shortfall. The same minimum-power check shut down the 10 kW command. The primal establishes the immediate mechanism. A zero-allowance dispatch outcome was tested only at 1223.

At 1223, each policy was re-solved from its captured pre-dispatch state with the same planning inputs, terminal constraints, solver options and, for ADAPT, causal history. Only the Stage 2 reliability allowance was overridden in memory. All solves were optimal, and ADAPT kept the same enforced reserve floor.

| Stage 2 allowance (kWh) | First-hour Stage 2 shedding (kW), both policies | Diesel (kW), both policies | Reference electrolysis (kW) | Reference H₂ residual (kg) | Gate 4F boundary guard |
|---:|---:|---:|---:|---:|---|
| 1e-5 (frozen) | 1e-5 | 43.69236955 | 0 | −0.195019502 | Tripped |
| 5e-6 | 5e-6 | 43.69237455 | 0 | −0.195019502 | Tripped |
| 0 | 0 | 43.69237955 | 10 | 0 | Passed |

The intervention establishes that, for both captured 1223 states, positive Stage 2 allowance enabled the reference rejection at the two tested positive values. Zero allowance closed the reference shortfall with 1e-5 kW more diesel and preserved electrolysis. Actual stressed-load execution still switched electrolysis OFF in every trial because its approximately 2.83 kW shortfall at the planned electrolyser command persisted.

## Reproduction record

Run ` .venv/Scripts/python results/gate4f_failure_forensics/replay_boundaries.py ` from the repository root. The script uses the original P4 input loader and limit of 12 seconds per MILP stage, runs only the four requested prefixes and boundaries, and performs the four single-boundary counterfactuals. This run used Windows 11, Python 3.14.7, NumPy 2.4.2, SciPy 1.17.1 and pandas 2.3.3. The archived Windows execution recorded Python 3.14.0. Repository verification passed for 12 frozen evidence files and 85 scientific source files. Outputs are under the repository's diagnostic `results/` directory.
