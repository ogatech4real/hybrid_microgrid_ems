<div align="center">

# Hydrogen Microgrid EMS

### Execution-Aware Dispatch & Validation

**Reliability-first predictive energy management for islanded PV–battery–hydrogen–diesel microgrids**

<p>
  <img src="https://img.shields.io/badge/RESEARCH-Execution--aware%20EMS-0B3C5D?style=for-the-badge" alt="Execution-aware EMS research" />
  <img src="https://img.shields.io/badge/METHOD-MILP%20%2B%20Simulation-007F86?style=for-the-badge" alt="MILP and simulation" />
  <img src="https://img.shields.io/badge/VALIDATION-Controlled%20%2B%20Measured-7650A4?style=for-the-badge" alt="Controlled and measured-data evidence" />
</p>

<p>
  <img src="https://img.shields.io/badge/Python-3.14%20reference-3776AB?logo=python&logoColor=white" alt="Python 3.14 reference environment" />
  <img src="https://img.shields.io/badge/Optimisation-SciPy%20HiGHS-0F766E" alt="SciPy HiGHS" />
  <img src="https://img.shields.io/badge/System-PV%20%7C%20Battery%20%7C%20H%E2%82%82%20%7C%20Diesel-B7791F" alt="PV battery hydrogen diesel" />
  <img src="https://img.shields.io/badge/Status-Research%20prototype-64748B" alt="Research prototype" />
</p>

*Optimisation → Command certification → Independent execution → Diagnostic attribution → Operating-performance assessment*

**Research software and supporting evidence. Not a deployed controller, certified safety system or physically validated digital twin.**

[Overview](#research-overview) · [System](#system-and-study-boundary) · [Method](#execution-aware-method) · [Results](#verified-research-results) · [Evidence](#evidence-map) · [Reproduce](#verification-and-reproduction) · [Data](#data-provenance-and-licensing) · [Cite](#citing-this-repository)

</div>

---

## Research overview

An optimised dispatch can be mathematically feasible yet fail to execute as planned when component limits, commitment conditions, demand errors or differences between model parameters and plant behaviour are enforced. This project studies that gap through an independently implemented hourly execution simulator and a two-stage, reliability-first, mixed-integer linear programming (MILP) energy management system (EMS).

The study evaluates **three reserve policies** and separates:

1. **Planner–executor consistency** with common inputs and parameters.
2. **Forecast-input response** when demand or PV differs from the reference inputs.
3. **Controlled parameter mismatch** using a four-cell diagnostic comparison.
4. **Operational acceptability**, including unserved electricity, unexecuted electrolyser requests and terminal stored energy.

The main manuscript is **“Execution-Aware Hydrogen Dispatch for Resilient Islanded Energy Communities Under Forecast Uncertainty”**, by Adewale Ogabi, Michael Short, Geetika Aggarwal and Gobind Pillai, School of Computing, Engineering & Digital Technologies, Teesside University, UK. This repository documents the research implementation and its supporting evidence; manuscript acceptance or publication should not be inferred from the repository.

## System and study boundary

![Synthetic islanded PV–battery–hydrogen–diesel microgrid](publication/figures/Figure_01_System_Architecture.png)

The original case is a **synthetic**, hourly, islanded system informed by reconstructed electricity demand for Shageluk, Alaska, and solar-resource inputs. It is **not** a digital replica of a measured Shageluk installation.

| Subsystem | Original research configuration |
|---|---|
| PV | 400 kW |
| Battery | 400 kWh, charge/discharge power limit 120 kW, SOC range 0.20–0.90 |
| Electrolyser | 10–80 kW when committed ON; nominal efficiency 0.65 |
| Hydrogen tank | 100 kg baseline |
| Fuel cell | 5–60 kW when ON; nominal efficiency 0.55 |
| Diesel backup | 20–200 kW when ON; prescribed linear fuel model |
| Control interval / evaluation | 1 hour / 24-hour windows |
| Maximum predictive horizon | 12 hours |

The supervisory simulation enforces electrical balance, inventory availability, converter operating limits, ON–ON ramp restrictions, diesel minimum ON/OFF durations and equipment commitment. **Voltage/frequency dynamics, converter transients, pressure/thermal phenomena, wear, communication failures, hardware safety certification and deployed SCADA control are not validated.**

### Reserve policies

| Policy | Mechanism | Original terminal hydrogen rule |
|---|---|---|
| **DET** — deterministic | No additional positive hydrogen reserve in earlier horizons | 0–0.25 kg |
| **FIX** — fixed reserve | 1.75 kg minimum reserve in earlier horizons | 1.75–2.25 kg |
| **ADAPT** — adaptive reserve | Reserve up to 2 kg based on completed-hour net-demand forecast errors, with conditional emergency release | Dynamic horizon-end reserve, subject to tank capacity |

Each policy uses the same two-stage MILP: first minimise predicted unserved energy; then minimise a fuel-dominated objective subject to the reliability bound. The original Stage 2 allowance is **10⁻⁵ kWh**. The separately configured measured-demand sensitivity campaign sets that allowance to **zero**; it does not retroactively change the original frozen experiments.

## Execution-aware method

![First-step dispatch and four-cell diagnostic workflow](publication/figures/Figure_02_24-Hour%20EMS%20Dispatch%20and%20Evaluation%20Workflow.png)

At each dispatch boundary, the optimiser issues the **first control action** from a receding-horizon plan. An adapter checks selected executable-command constraints. Independent simulated executions start from the **same preceding state and issued action**, preventing diagnostic branches from changing the command retrospectively.

### Original paired transitions

- **Reference execution:** the simulator applies the command to reference demand and PV.
- **Realised execution:** the simulator applies the same command to realised demand and PV.
- **Reference residual:** reference simulation minus the optimiser's predicted next state, testing matched-parameter planner–executor consistency.
- **Forecast-input deviation:** realised execution minus reference execution, testing response to different operating inputs under matched parameters.

Only an approved, certified realised transition advances the original closed-loop state. A failed transition is retained as a rejected attempt; later hours are not imputed.

### Four-cell (`2 × 2`) diagnostic extension

The study-specific four-cell comparison additionally varies the execution-plant parameter vector while keeping the preceding state and issued command fixed:

| Cell | Parameters | Demand/PV inputs |
|---|---|---|
| **MR** | Matched optimiser parameters | Reference inputs |
| **MA** | Matched optimiser parameters | Actual inputs |
| **PR** | Independently altered plant parameters | Reference inputs |
| **PA** | Independently altered plant parameters | Actual inputs |

For battery SOC or hydrogen inventory `q`, the signed contrasts are:

```text
L = q(MR) - optimiser first-step prediction
F = q(MA) - q(MR)
M = q(PR) - q(MR)
I = [q(PA) - q(MA)] - M
q(PA) - optimiser prediction = L + F + M + I
```

Here **L** is planner–executor discrepancy; **F** is the matched-parameter input response; **M** is the parameter effect under reference inputs; **I** is their interaction. This is a **controlled simulator-based attribution identity**, not an experimentally validated physical fault classifier or a general statistical fault-detection rate. Only a certified **PA** transition advances the altered-plant closed-loop experiment.

### Operational acceptance versus comparative eligibility

The study explicitly distinguishes:

- **Certified transition:** the attempted hourly solve, adapter and applicable execution checks pass.
- **Completed run:** all requested hourly transitions are certified.
- **Strictly accepted run:** completion plus terminal SOC/H₂ requirements, raw unserved energy ≤ **10⁻⁷ kWh** and electrolyser-command clipping ≤ **10⁻⁷ kWh** per window.
- **Eligible policy comparison:** strictly accepted cases also satisfy the applicable matching rules for realised inputs, duration, plant configuration and terminal stored energy.

These **10⁻⁷ kWh limits are numerical near-zero research thresholds**, not field-calibrated service standards. The original nominal policy comparisons use identical conditions and strict acceptance but **do not equalise terminal hydrogen inventories**. The subsequent sensitivity campaign applies stricter terminal matching; a low diesel total alone is not evidence of policy superiority.

## Verified research results

The figures and values below are **reported outputs of the accompanying archived research and revision evidence**, not results newly recomputed by this README.

### Original 24-hour campaigns

![Archived campaign dispositions](publication/figures/Figure_03_Experimental_Disposition.png)

| Measure | Archived result |
|---|---:|
| Original aligned-input runs | **36/36** completed and strictly accepted |
| Original forecast-mismatch runs | **32/36** completed |
| Strictly accepted forecast-mismatch runs | **12/36** |
| Completed but non-strict forecast-mismatch runs | **20** |
| Early stopped mismatch runs | **4** |
| Certified forecast-mismatch hourly transitions | **858** |
| Maximum recorded matched-reference consistency statistic | **1.931362 × 10⁻⁷** (software bound 10⁻³) |
| Largest realised-minus-reference SOC difference | **0.0113315** (dimensionless) |
| Largest realised-minus-reference hydrogen inventory difference | **0.529511 kg** |
| Selected ADAPT emergency reserve releases | **8** |

Each campaign is **4 starting offsets × 3 operating conditions × 3 policies = 36 runs**. Original offsets are zero-based hourly indices **1200, 3200, 5200, 7200** in an 8,760-hour constructed input series. A step identifier such as **1223** refers to the absolute hourly index, not 1,223 elapsed hours in a 24-hour run. Original forecast mismatch uses reference planning inputs versus nominal, **demand +5%** or **PV −5%** realised conditions. These are **prescribed stresses**, not calibrated forecast-error samples.

![Archived paired forecast deviations](publication/figures/Figure_04_Forecast_State_Deviations.png)

**Electrolyser forensics.** Four original demand-+5% runs stopped at uncertified first-step executions: FIX and ADAPT at index **1223**, FIX at **3221**, and ADAPT at **5223**. At several boundaries, reconciliation lowered a nominal **10 kW** electrolyser command below minimum stable power, switching electrolysis OFF and causing a hydrogen residual of approximately **−0.195020 kg**. At step 3221, a near-integer commitment/power rounding effect was recorded; its numerical origin was not fully established. The forced-OFF counterfactual was not a feasible universal recovery strategy.

**Conditional energy comparison.** Across four strictly accepted original nominal windows (**96 hours per policy**), FIX utilised approximately **101.5 kWh** more PV and produced **7.00 kg** hydrogen compared with DET, while using approximately **56.08 L** more modelled diesel. FIX retained **1.75 kg** hydrogen at each endpoint whereas DET and ADAPT retained zero. These are **inventory-conditioned descriptive outcomes**, not matched-energy policy rankings. The original nominal runs did not dispatch the fuel cell.

### Controlled plant-parameter interventions

- **22** matched-parameter control hours certified, with **no parameter-mismatch flags**.
- **4/4** deliberately imposed parameter interventions produced detectable parameter-dependent contrasts at the **first active hour**; each altered-plant attempted transition was rejected.
- Interventions: battery charge efficiency **0.95 → 0.90**, electrolyser conversion efficiency **0.65 → 0.60**, electrolyser minimum power **10 → 11 kW**, and combined **demand +5%** plus electrolyser efficiency change.

These tests demonstrate sensitivity to the **four prescribed parameter changes**, not identification of unknown field faults, fault persistence or post-rejection recovery.

### Separately qualified measured-data evidence

**HY2RES electrolyser production:** a proportional pilot-scale production-flow coefficient of **189.6932 NL/kWh** was fitted to **355** eligible five-minute development bins across nine episodes, then evaluated **without refitting** on **102** eligible bins from the **12 April 2024** episode. The held-out normalised absolute production-flow error was **0.8685%**, with signed integrated bias **−0.0630%**. This supports the fitted **normal-litre-domain production relation under the sampled pilot conditions**; it does not calibrate the synthetic P4-scale electrolyser efficiency or validate the fuel cell or entire microgrid.

**Fuel-cell witnesses:** three separate one-hour, solver-backed simulation witnesses each executed approximately **20 kW** fuel-cell power, consumed **1.091018 kg** hydrogen and ended at approximately **2.158982 kg** inventory. They used their **own acceptance envelope** and are not original strictly accepted 24-hour runs.

**Norwegian measured residential demand:** the **2 January 2024** case used unscaled measurements from **ten** residential meters, **1,170.322 kWh** total, with **zero simulated PV**. A declared planning guard permitted completion by all three policies with equal terminal inventories, but strict acceptance still failed because raw unserved energy was approximately **2 × 10⁻⁵ kWh**. These are simulated dispatch results using measured load, not measurements of a co-located operational hydrogen microgrid.

### Capacity and causal-forecast sensitivity (separate configuration)

**45 runs / 684 certified hourly transitions**, over **6 February, 7 May and 3 September 2024** from the Norwegian dataset, using DET/FIX/ADAPT in five configurations per date:

| Configuration | Runs complete | Strict |
|---|---:|---:|
| 400 kWh battery, 100 kg tank, current-hour nowcast | 9 | 9 |
| 200 kWh battery, 100 kg tank, current-hour nowcast | 9 | 9 |
| 400 kWh battery, 100 kg tank, **causal lag-24** lead-zero forecast | 9 | 0 |
| 100 kg tank, two-hour declared excitation fixture | 9 | 9 |
| 2.50 kg tank, matching two-hour fixture | 9 | 9 |
| **Total** | **45** | **36** |

**Lag-24** is an established seasonal-persistence baseline: current-hour demand is forecast using the corresponding hour of the **preceding day**. All **216** lag-24 execution hours used measured demand; all **1,998** logged historical forecast source indices preceded issue. Date-level lead-zero demand MAEs were **5.1783**, **2.8458** and **3.3140 kW**. All nine lag-24 windows completed but accumulated **17.774–73.976 kWh** raw unserved energy per window; Stage 2 had predicted zero shedding to recorded precision. This is a limited causal-forecast stress evaluation, **not** a calibrated operational forecast model or seasonal reliability estimate.

**Hydrogen capacity:** in the declared, partly synthetic **two-hour** fixture, the **2.50 kg** tank reached capacity, reducing fuel-cell electricity from **20.160973** to **13.748625 kWh** and increasing modelled diesel use by approximately **1.410717 L** per fixture versus the nonbinding 100 kg tank. These repeated controlled responses are not independent whole-day tank-sizing observations.

**Battery capacity and policy ranking:** no **200-versus-400 kWh** fuel comparison satisfied the predeclared terminal-matching eligibility requirements. One within-configuration February **200 kWh** three-policy group qualified; FIX used **3.650490 L** less diesel than either DET or ADAPT in that group. There is **no general fuel-performance ranking** of the reserve policies or battery capacities from these limited matched results.

## Repository organisation

```text
src/                          Scientific implementation
  controllers/                MILP, receding-horizon and reserve policies
  models/                     Battery, H2, converters and diesel models
  sim/                        Independent component simulation and metrics
  experiments/                Original, four-cell and measured-data drivers
  forecasting/                Forecast utilities
scripts/pipeline.py           Original archive verification/reproduction/publication
configs/                      Experiment configuration (local; not necessarily released)
data/p4/                       Constructed original hourly inputs
  external/                   Third-party inputs (availability/licensing varies)
evidence/original_24h/         12 frozen original evidence files
results/revision_validation/   Separate revision evidence; must be included explicitly in public release
results/gate4f_failure_forensics/  Separate forensic replay/report (local unless published)
publication/figures/           Figures 1–4 used by manuscript
publication/tables/            Original publication-generator CSVs, not all nine revised manuscript tables
FROZEN_SHA256.json             Archived evidence hash manifest
SCIENTIFIC_SOURCE_SHA256.json  Original scientific source hash manifest
requirements*.txt              Dependency specifications
LICENSE                        Rights-clearance notice; not an open-source grant
```

**Important distinction:** the `publication/tables/` CSV generator predates the complete revised nine-table manuscript. Its existing CSVs must **not** be presented as a full mirror of the latest nine manuscript tables. The original archival evidence and subsequent revision evidence are separate sets. The manuscript PDF is not automatically updated by the original publication pipeline.

## Evidence map

Use the files at the **exact Git commit or GitHub Release tag** you cite. The paths below are intended as a research evidence index; a link works only when that file is committed in the selected version. Some generated `results/` paths may be ignored by Git by default, so verify that required revision-evidence files are **tracked**, rather than assuming that local outputs are present in a public clone.

| Research claim | Supporting file(s) |
|---|---|
| Original frozen case and trace evidence | [`evidence/original_24h/`](evidence/original_24h/) |
| Original archival integrity | [`FROZEN_SHA256.json`](FROZEN_SHA256.json) and [`SCIENTIFIC_SOURCE_SHA256.json`](SCIENTIFIC_SOURCE_SHA256.json) |
| Original electrolyser transition audit | [`evidence/original_24h/gate4g_boundary_audit/`](evidence/original_24h/gate4g_boundary_audit/) and [`evidence/original_24h/gate4h_targeted_check/`](evidence/original_24h/gate4h_targeted_check/) |
| Four-cell control and intervention evidence | [`results/revision_validation/model_mismatch_pilot/`](results/revision_validation/model_mismatch_pilot/) |
| HY2RES holdout | [`results/revision_validation/stage4/hy2res_validation.json`](results/revision_validation/stage4/hy2res_validation.json) |
| One-hour fuel-cell witnesses | [`results/revision_validation/stage4/witness_summary.json`](results/revision_validation/stage4/witness_summary.json) |
| Norwegian January case | [`results/revision_validation/stage4/norwegian_demand.json`](results/revision_validation/stage4/norwegian_demand.json) |
| Jan reachability refinement | [`results/revision_validation/stage4c/`](results/revision_validation/stage4c/) |
| 45-run campaign configuration | [`results/revision_validation/stage5/manifest.json`](results/revision_validation/stage5/manifest.json) |
| 45-run outcomes and eligibility | [`results/revision_validation/stage5/summary.json`](results/revision_validation/stage5/summary.json) and [`comparison_table.csv`](results/revision_validation/stage5/comparison_table.csv) |
| Forecast/command/execution records | [`results/revision_validation/stage5/certified_attempts.jsonl`](results/revision_validation/stage5/certified_attempts.jsonl) |
| Dataset qualification rules | [`results/revision_validation/data_audit/qualification_report.md`](results/revision_validation/data_audit/qualification_report.md) |

## Verification and reproduction

### Requirements

- The frozen Windows reference run used **Python 3.14** (historical patch version requires reconciliation), **NumPy 2.4.2** and **SciPy 1.17.1**. Use `requirements-win314-reference.txt` to inspect the archived reference package versions. Solver behavior can vary with platforms, package versions, tolerances and installed libraries.
- `requirements.txt` lists general core dependencies for the baseline verification and plotting. `openpyxl` is included in the general requirements for re-extracting the Norwegian `.xlsx` workbook with `stage4_data.py`. Its historical reference version is not established.
- Independent measured datasets must be obtained according to their source providers' conditions and placed at the paths required by the corresponding drivers (see the driver configuration). **Do not assume upstream datasets are distributed in this GitHub repository.**

### 1. Verify archived original evidence without solver reruns

From the repository root in **Windows PowerShell**:

```powershell
py -3.14 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe scripts\pipeline.py verify
```

Verification checks the **12 frozen evidence files** and **85 original scientific source files** against their hash manifests and checks archived campaign invariants. README edits and supplementary evidence additions do not alter the frozen results. **Avoid automatically regenerating scientific source files, changing archived CSVs or rewriting line endings.**

### 2. Rebuild original publication materials from frozen evidence

```powershell
.\.venv\Scripts\python.exe scripts\pipeline.py publish --source frozen
```

**Caution:** this pipeline regenerates **original** publication tables and plots; it is not the generator for every newly revised table. For the final manuscript, use the accompanying revision evidence and manually reconciled LaTeX source. This command writes generated outputs and should be run on a working copy, **not** against an immutable archival snapshot.

### 3. Run available regression tests without rewriting the archives

```powershell
.\.venv\Scripts\python.exe -m pytest tests\original24\test_model_mismatch_pilot.py -q
.\.venv\Scripts\python.exe -m pytest tests\original24\test_model_mismatch_validation.py -q
.\.venv\Scripts\python.exe -m pytest tests\original24\test_stage4_validation.py tests\original24\test_stage5_campaign.py -q
```

Some historical tests require original developer fixtures or environment assumptions; report any failures rather than silently altering frozen scientific artifacts. These commands **have not been newly executed as part of the README revision**.

### 4. Optional new experimental runs — separate output only

The original two-campaign runner is exposed through:

```powershell
.\.venv\Scripts\python.exe scripts\pipeline.py reproduce
```

The separate revision drivers include:

```powershell
.\.venv\Scripts\python.exe -m src.experiments.model_mismatch_validation --baseline-smoke --out runs\new_mismatch_smoke
.\.venv\Scripts\python.exe -m src.experiments.stage4_data --out runs\new_measured_extract
.\.venv\Scripts\python.exe -m src.experiments.stage4_validation witness --out runs\new_fc_witness
.\.venv\Scripts\python.exe -m src.experiments.stage5_campaign --out runs\new_stage5
```

The data-extraction driver may require `openpyxl`; full campaigns can be computationally expensive and solver-sensitive. **Use fresh output directories.** The archived manuscript evidence is not overwritten or replaced by new results. Review driver-specific configuration and source-data prerequisites before running. For authoritative original figures, results and accepted classifications, use the evidence cited in this README rather than asserting that a fresh re-solve must be bit-for-bit identical.

## Data provenance and licensing

| Data source | Use in study | Citation and restrictions |
|---|---|---|
| **Alaska Energy Data Gateway** | 2019 Shageluk monthly electricity sales, reconstructed into assumed hourly demand | [Data portal](https://akenergygateway.alaska.edu/explore/data/public_monthly_sales); retain third-party attribution and assess redistribution permission |
| **NREL NSRDB** | 2019 weather/irradiance for modelled PV output | [NSRDB](https://nsrdb.nrel.gov/); consult provider terms before mirroring raw input files |
| **HY2RES pilot measurements** | Separately qualified electrolyser NL-domain flow relation | [Original dataset DOI](https://doi.org/10.5281/zenodo.15166733); dataset credit and licensing remain with its provider |
| **Norwegian Energy Community Dataset, v3** | Residential measured demand, January case and dated sensitivity inputs | [Original dataset DOI](https://doi.org/10.5281/zenodo.18018656); dataset credit and licensing remain with its provider |

The pilot and Norwegian datasets come from **different installations/data sources** and **do not constitute a co-located operating PV–battery–hydrogen–diesel system**. They should not be represented as project-owned datasets or redistributed without permission.

**Rights:** the `LICENSE` file is described here as a **rights-clearance notice**, not an OSI-approved open-source licence. The source is visible for research scrutiny subject to applicable law and rights-holder permission; no commercial or redistribution rights are granted by the notice. Resolve contributor/institutional ownership and third-party redistribution terms **before** treating publication on GitHub as permission to reuse the materials. Existing published GitHub visibility does not cure this issue.

## Limitations and responsible interpretation

- The original Shageluk demand is reconstructed from monthly sales rather than directly measured hourly demand; available PV is modelled from solar-resource data.
- Forecast ±5% perturbations and four plant-parameter interventions are controlled stress/diagnostic conditions, not operational fault/error distributions.
- The four-cell decomposition identifies simulated parameter *effects under imposed interventions*, not unknown field fault causes.
- HY2RES provides pilot-scale measured production-flow evidence; the separately simulated fuel-cell witness is **not** measured fuel-cell validation.
- The 45-run campaign spans only three dates from one measured-demand source. Lag-24 is a causal baseline, **not an advanced validated forecaster**.
- The two-hour tank test deliberately excites hydrogen conversion using partly synthetic conditions; it is not a representative multi-day tank-sizing study.
- Different terminal battery/hydrogen inventories invalidate many apparent fuel-saving comparisons. Completion, strict acceptance and comparison eligibility must not be conflated.
- No field trial, hardware-in-the-loop validation, operational digital twin, SCADA integration, deadline guarantee, real-world protection certification or population-level performance claim is established.

## Citing this repository

**GitHub is the primary software repository and release channel; Zenodo is the intended permanent archival service for approved releases:**

**[github.com/ogatech4real/hybrid_microgrid_ems](https://github.com/ogatech4real/hybrid_microgrid_ems)**

When referring to computational evidence, cite a **specific commit hash** or a **GitHub Release tag** rather than a changing branch. If a stable release is available, prefer its tag and link to its release page. After Zenodo archives an approved release, cite its version-specific DOI for the exact computational evidence. Until then, cite the GitHub tag or commit.

**Suggested software citation (complete the version and date before submission):**

> Ogabi, A., Short, M., Aggarwal, G., and Pillai, G. *Hydrogen Microgrid EMS: Execution-Aware Dispatch and Validation*. Research software and supporting computational evidence. GitHub, version `[tag or commit]`, `[year]`. https://github.com/ogatech4real/hybrid_microgrid_ems

Use contributor names in the software citation only after confirming the repository metadata and attribution with the contributors. For the manuscript, cite the paper's final journal bibliographic details only once those details exist.

**Important data distinction:** The HY2RES and Norwegian dataset DOIs listed above identify **third-party source datasets**, not this repository, its code or a software release. No project software DOI is asserted until the Zenodo archive is published.

**Before fixing a submission version:** confirm contributor and institutional rights, ensure the evidence-map paths are tracked, check the 12 archived evidence-file and 85 scientific source-file hashes, record the selected Git commit, and optionally create a GitHub Release tag. Do not bundle `.git/`, caches, credentials or unreviewed third-party datasets.

## Contact and acknowledgements

**Research contributors:** Adewale Ogabi, Michael Short, Geetika Aggarwal, Gobind Pillai — Teesside University, United Kingdom.

**Correspondence:** [hello@adewaleogabi.info](mailto:hello@adewaleogabi.info) · [GitHub Issues](https://github.com/ogatech4real/hybrid_microgrid_ems/issues)

All quantitative conclusions are limited to the stated data and experiments. The authors should review and approve the scientific release, rights and metadata statements, and final reproducibility package before creating a public GitHub release.
