<div align="center">

# HYDROGEN EMS

### Execution-aware energy intelligence for resilient, islanded communities

**From predictive dispatch to independently checked plant behaviour**

[![Python](https://img.shields.io/badge/Python-3.14%20research%20baseline-3776AB?logo=python&logoColor=white)](#reproduce--verify)
[![Research](https://img.shields.io/badge/Status-Research%20prototype-725CC3)](#scope--limitations)
[![Evidence](https://img.shields.io/badge/Evidence-Frozen%20%26%20hash--verified-167D7F)](#reproduce--verify)
[![System](https://img.shields.io/badge/System-PV%20%7C%20Battery%20%7C%20Hydrogen%20%7C%20Diesel-DA8E20)](#the-energy-system)

**[Explore the system](#the-energy-system)** · **[Discover the findings](#evidence-at-a-glance)** · **[Understand the workflow](#how-the-execution-aware-method-works)** · **[Verify the research](#reproduce--verify)** · **[Industrial relevance](#why-this-matters-beyond-academia)**

</div>

---

> **The central engineering question:** What happens when an energy management optimiser proposes a technically feasible schedule, but an independently constrained supervisory plant does not execute that schedule exactly?
>
> This research makes that difference observable. It evaluates **what was planned**, **what the simulated plant actually executed**, **why their states diverged**, and **what the resulting energy flows mean**—without confusing forecast error with execution inconsistency.

## The energy system

<div align="center">
  <img src="publication/figures/Figure_01_System_Architecture.png" alt="Synthetic islanded microgrid architecture showing solar PV, battery storage, diesel generation, electrolyser, hydrogen tank, fuel cell, community AC bus, and supervisory hydrogen EMS" width="100%">
  <sub>Figure 1 · Research microgrid and supervised energy pathways. Synthetic case study, not a deployed installation.</sub>
</div>

The study models an islanded community energy system combining **solar generation**, **short-duration battery storage**, **hydrogen production and recovery**, and **dispatchable diesel backup**. The supervisory controller coordinates these resources to prioritise electricity service under uncertain demand and photovoltaic (PV) output.

| Model element | Research configuration | Operational role |
|:--|:--|:--|
| Solar PV | **400 kW** | Renewable generation |
| Battery | **400 kWh**, ±**120 kW** | Fast electrical energy buffering |
| Electrolyser | **10–80 kW** when ON | Convert electricity into stored hydrogen |
| Hydrogen tank | **100 kg** | Chemical energy inventory |
| Fuel cell | **5–60 kW** when ON | Recover electricity from hydrogen |
| Diesel generator | **20–200 kW** when ON | Dispatchable support for electricity service |
| Supervisory timestep | **1 hour** | Independently constrained component operation |
| Predictive horizon | Up to **12 hours** | Receding-horizon dispatch planning |

<details>
<summary><strong>What is—and is not—represented in this model?</strong></summary>

The independent supervisory simulator enforces component power limits, converter minimum operating power, hydrogen availability, ramp restrictions, diesel minimum ON/OFF durations and electrical balancing. Hydrogen-production auxiliaries and diesel fuel use are modelled.

This is an **hourly synthetic simulation**. It does **not** validate voltage or frequency dynamics, electrochemical and thermal transients, hydrogen-pressure behaviour, equipment failures, a physical microgrid or field deployment.

</details>

## How the execution-aware method works

A feasible mathematical schedule is only the beginning. Each control decision is checked against an independently implemented plant model, using the **same prior state and requested action** for two parallel diagnostic transitions.

```mermaid
flowchart TD
    A[Prior executed plant state] --> B[Reference inputs and historical forecasts]
    B --> C[Reserve policy: DET / FIX / ADAPT]
    C --> D[Reliability-first MILP]
    D --> E[First-action executability adapter]
    E --> F[Reference-input simulator]
    E --> G[Realised-input simulator]
    A --> F
    A --> G
    F --> H[Optimiser-to-simulator consistency check]
    D -. Predicted next state .-> H
    F --> I[Forecast-induced state difference]
    G --> I
    H --> J{Mandatory checks pass?}
    I --> J
    J -->|Yes| K[Advance realised state and update history]
    K --> B
    J -->|No| L[Stop uncertified; preserve executed prefix]
    style H fill:#eaf4ff,stroke:#3679a8,color:#132b44
    style I fill:#eaf9f3,stroke:#2d8870,color:#17362d
    style L fill:#fff2f0,stroke:#bc5e56,color:#612821
```

<div align="center">
  <img src="publication/figures/Figure_02_24-Hour EMS Dispatch and Evaluation Workflow.png" alt="Workflow diagram showing forecasting, reserve selection, MILP dispatch, executable command adapter, reference/realised simulator branches and mandatory certification" width="100%">
  <sub>Figure 2 · First-step predictive dispatch and paired execution diagnostics.</sub>
</div>

<details>
<summary><strong>Why are there two simulator branches?</strong></summary>

- The **reference-input transition** applies the selected command under the planning inputs. Comparison with the optimiser's predicted next state tests **optimisation–execution agreement**.
- The **realised-input transition** applies the same command and prior state under the actual prescribed demand/PV condition. Its difference from the reference-input transition isolates the **additional forecast-mismatch response**.
- Only the **realised transition** advances the operating trajectory. The reference branch is diagnostic; it cannot retrospectively change the already selected command.

The validation uses distinct battery-state and hydrogen-inventory numerical checks. Their software-defined maximum is a **consistency statistic**, not a common physical-unit error norm.

</details>

### Three reserve-management strategies

| Policy | How it operates | Interpretation |
|:--|:--|:--|
| **DET** · Deterministic | No added positive reserve during earlier horizons; final hydrogen band **0–0.25 kg** | Baseline dispatch |
| **FIX** · Fixed reserve | **1.75 kg** reserve during earlier horizons; final band **1.75–2.25 kg** | Prescribed inventory retention |
| **ADAPT** · Adaptive reserve | History-based reserve of up to **2 kg**, with conditional emergency release | Responds to completed-hour forecast errors |

All three share the same reliability-first MILP formulation. Their terminal hydrogen obligations differ and **must not be treated as energy-equivalent outcomes**.

## Evidence at a glance

<div align="center">

| **36 / 36** | **32 / 36** | **12 / 36** | **858** |
|:--:|:--:|:--:|:--:|
| Aligned-input runs strictly accepted | Mismatch runs completed | Mismatch runs strictly accepted | Certified mismatch transitions |

</div>

Each campaign includes **36 independent 24-hour simulations** across four fixed operating windows, three conditions (nominal, demand +5%, PV −5%) and three reserve policies. The mismatch campaign also recorded **20 completed but non-strict runs** and **4 early terminations**.

<div align="center">
  <a href="publication/figures/Figure_03_Experimental_Disposition.png"><img src="publication/figures/Figure_03_Experimental_Disposition.png" alt="Comparison of strict acceptance, complete non-strict outcomes and early stops in two experimental campaigns" width="75%"></a>
  <sub>Figure 3 · Run dispositions. Click to view at full resolution.</sub>
</div>

<details>
<summary><strong>Result A · Does independently executed dispatch match the optimiser under reference inputs?</strong></summary>

Across **858 certified mismatch transitions**, the maximum recorded reference-input consistency statistic was **1.931362 × 10⁻⁷**, below the prescribed **10⁻³** numerical threshold. Rejected attempts were not counted among certified transitions. This establishes close **numerical agreement in the tested, certified synthetic transitions**, not universal field reliability.

</details>

<details>
<summary><strong>Result B · What changes when the realised demand or PV differs?</strong></summary>

The largest recorded additional differences between the reference-input and realised-input transitions were **0.0113315** in battery state of charge (dimensionless) and **0.529511 kg** in hydrogen inventory. These quantities are distinct from the reference-input consistency statistic.

<a href="publication/figures/Figure_04_Forecast_State_Deviations.png"><img src="publication/figures/Figure_04_Forecast_State_Deviations.png" alt="Absolute differences in battery state of charge and hydrogen inventory under forecast mismatch" width="100%"></a>

<sub>Figure 4 · Absolute forecast-induced storage-state deviations across certified transitions.</sub>

</details>

<details>
<summary><strong>Result C · Why can a very small imbalance stop hydrogen production?</strong></summary>

At one audited stressed boundary, both FIX and ADAPT requested **10 kW** of electrolyser power. The independent simulator executed **0 kW** after a roughly **10⁻⁵ kW** reference electrical shortfall pushed the requested operation below the electrolyser's **10 kW minimum stable power**. The resulting optimiser–simulator hydrogen-inventory difference was about **0.195 kg**. Targeted reoptimisation with the first-step electrolyser OFF was infeasible in those two instances.

Four mismatch runs terminated early overall. The targeted audit identified the mechanism for **two** of them; the other two have recorded certification stops, but their mechanisms were not uniquely established by that audit.

</details>

<details>
<summary><strong>Result D · Does greater PV utilisation necessarily reduce diesel use?</strong></summary>

Not in these trials. Across **four strictly accepted nominal windows** (96 hours per policy), FIX utilised about **101.5 kWh more PV electricity** and produced **7.00 kg of hydrogen**, but consumed approximately **56.08 L more modelled diesel fuel** than DET. FIX finished each window with **1.75 kg hydrogen**; DET and ADAPT finished with zero. The result is a **descriptive operating trade-off**, not proof of lower efficiency or controller superiority under equal terminal energy.

ADAPT selected **eight** conditional emergency reserve releases under stress, but the trials did **not** establish consistent reliability or diesel-saving superiority for the adaptive reserve mechanism.

</details>

## Why this matters beyond academia

The research targets a practical gap between **optimisation-based scheduling** and **executable supervisory decisions**. Potential areas of application include:

| Application opportunity | What this research contributes |
|:--|:--|
| **Microgrid EMS engineering** | Separate planning assumptions from component operating constraints |
| **Hydrogen plant integration** | Identify minimum-load, commitment and power-balance conflicts before claiming executable dispatch |
| **Digital twins and supervisory QA** | Compare predicted, reference-executed and realised-executed storage trajectories |
| **Energy performance analytics** | Account for actual simulated energy flows, conversion activity and terminal inventories |
| **Remote-community resilience studies** | Evaluate short-term reliability consequences under controlled demand/PV perturbations |

**Engineering boundary:** These are **potential applications**, not validated commercial capabilities. Deployment requires physical plant validation, safety engineering, electrical-dynamics studies and supervisory integration.

## Reproduce & verify

### First: verify the archived evidence (no optimiser rerun)

This is the recommended first command for reviewers and other research users.

```powershell
py -3.14 -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python scripts\pipeline.py verify
```

The repository's **frozen research archive** was checked before publication packaging: **12 evidence files** and **85 scientific source files** passed SHA-256 verification, together with the archived case-matrix and outcome invariants. The frozen evidence—not a newly generated solver run—is the basis of the manuscript's reported numerical claims.

### Create publication tables and plots from frozen results

```powershell
.venv\Scripts\python scripts\pipeline.py publish --source frozen
```

The pipeline writes publication material to `publication/tables/`, `publication/figures/` and `publication/reports/`. Figures 1 and 2 are separate architecture/workflow illustrations, not numerically generated by this command.

### Optional: repeat the computational experiments

```powershell
.venv\Scripts\python scripts\pipeline.py reproduce
```

This runs new experiments into a timestamped, ignored `runs/` directory. **Do not substitute new results for frozen manuscript evidence without a documented equivalence check.** The original simulations used Windows Python **3.14** and SciPy/HiGHS, and exact outcomes can be solver-sensitive. Other environment reference files are included for audit, not as guaranteed equivalent installations.

<details>
<summary><strong>Which files are required for each workflow?</strong></summary>

| Workflow | Required material |
|:--|:--|
| Frozen evidence verification | `scripts/`, `src/`, `evidence/original_24h/`, `FROZEN_SHA256.json`, `SCIENTIFIC_SOURCE_SHA256.json` |
| Generate publication tables/plots | The above plus Python dependencies in `requirements.txt` |
| Fresh simulation replay | The above plus `data/external/public_monthly_sales.csv` and `data/external/shageluk_nsrdb_polar_2019.csv` |
| Visual exploration | Four PNGs in `publication/figures/` and archived CSV tables |

`data/p4/P4_2019_hourly_inputs_reconstructed.csv.gz` is a supplied derived research input artifact. The replay code reconstructs its profiles from the original external inputs rather than automatically loading this archive. **If third-party source CSVs have not been released, only the frozen-evidence workflow is immediately reproducible.**

</details>

## Repository map

```text
hybrid_microgrid_ems/
├── README.md                       Research landing page and navigation
├── LICENSE                         Rights notice (not an open-source grant)
├── requirements*.txt               General and environment-reference dependencies
├── FROZEN_SHA256.json              Checksums for archived study evidence
├── SCIENTIFIC_SOURCE_SHA256.json   Checksums for the scientific source snapshot
├── data/
│   ├── external/                   Source inputs and origin/licence metadata*
│   └── p4/                         Derived hourly research input archive
├── evidence/original_24h/          Frozen 24-hour campaign traces and diagnostics
├── scripts/                        Verification, replay and publication pipeline
├── src/                            Component, optimiser, forecast and simulator code
└── publication/
    ├── figures/                    Four explanatory and empirical PNG figures
    └── tables/                     CSV research tables and supplementary summaries
```

<sub>*Availability of third-party source data depends on redistribution clearance. This map describes the intended research release, not a guarantee that every input file has already been published.</sub>

### Direct research links

- **[Frozen aligned-input campaign](evidence/original_24h/gate4c_comparison/)** · **[Frozen mismatch campaign](evidence/original_24h/gate4f_forecast_consistency/)**
- **[Boundary diagnostics](evidence/original_24h/gate4g_boundary_audit/)** · **[Targeted reoptimisation evidence](evidence/original_24h/gate4h_targeted_check/)**
- **[Publication CSV tables](publication/tables/)** · **[Figures](publication/figures/)**
- **[Independent simulator](src/sim/microgrid_simulator.py)** · **[Predictive optimisation](src/controllers/milp_deterministic.py)** · **[Adaptive reserve](src/controllers/gate4_adaptive_reserve.py)**
- **[Research verification CLI](scripts/pipeline.py)**

## Data provenance

- **Community electricity:** 2019 Shageluk monthly sales, obtained from the **Alaska Center for Energy and Power / Alaska Energy Data Gateway** collection. Hourly load is a **modelled reconstruction**, not a measured Shageluk hourly trace. The supplied sales dataset documentation identifies **CC BY 4.0**; retain source attribution and licence information.
- **Solar resource:** 2019 irradiance and temperature inputs from the **National Solar Radiation Database (NSRDB)**, used to produce a modelled tilted-array PV series. Confirm the applicable third-party data redistribution conditions before publicly mirroring the source CSV.
- **Simulation data:** Independently generated dispatch requests, executed state trajectories, acceptance classifications and paired diagnostic outputs. The original 24-hour experiment artifacts in `evidence/` are frozen and checksummed.

Source links: [Alaska Energy Data Gateway source dataset](https://github.com/acep-aedg/aedg-data-pond) · [NSRDB](https://nsrdb.nrel.gov/).

## Scope & limitations

<details>
<summary><strong>Read the scientific limitations before using these results</strong></summary>

- **Research simulation only.** No hardware-in-the-loop, field installation or physical grid stability validation is claimed.
- **Synthetic community demand.** Monthly electricity sales are disaggregated using an assumed hourly shape; PV is derived from solar-resource modelling.
- **Controlled perturbations.** Demand +5% and PV −5% are deterministic stress cases, not samples from a calibrated uncertainty distribution.
- **Short horizon.** Four selected 24-hour windows do not establish seasonal, annual or multiday hydrogen-storage performance.
- **Modelled diesel fuel.** Fuel consumption uses a prescribed linear relationship; it is not an empirical diesel-engine calibration.
- **Unequal end inventories.** Cross-policy fuel differences are descriptive and must be read alongside terminal hydrogen and battery states.
- **Platform sensitivity.** Passing a new solver run does not automatically reproduce archived numerical evidence exactly.

</details>

## Research and collaboration

**Manuscript:** *Execution-Aware Hydrogen Dispatch for Resilient Islanded Energy Communities Under Forecast Uncertainty*

**Research team:** Adewale Ogabi, Michael Short, Geetika Aggarwal and Gobind Pillai

**Affiliation:** School of Computing, Engineering & Digital Technologies, Teesside University, United Kingdom.

For research discussion, technical verification or potential collaboration, please **[open a GitHub issue](https://github.com/ogatech4real/hybrid_microgrid_ems/issues)** or contact the corresponding author at **[hello@adewaleogabi.info](mailto:hello@adewaleogabi.info)**.

**Rights and reuse:** The supplied `LICENSE` is currently a **rights-clearance notice**, not an MIT/Apache or other open-source licence. Public visibility does not itself grant commercial reuse, redistribution or patent rights. Confirm software, figures and data rights with all relevant rights holders before making the repository public.

**Citation:** Please cite the final article after publication. A DOI and publication status are intentionally not asserted here until formally assigned.

---

<div align="center">

### Better energy decisions require more than better schedules.

**They require evidence that the schedules can be executed.**

[Back to the top](#hydrogen-ems)

</div>
