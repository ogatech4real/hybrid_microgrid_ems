from __future__ import annotations

import os
import copy
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from .common import build, dataset, results_dir
from ..utils.config import load_config
from .runner import run
from ..sim.kpis import eens, lolp, diesel_runtime, battery_efc
from ..controllers.rule_based import RuleBasedConfig, decide as rule_decide
from ..controllers.mpc_deterministic import MPCConfig, solve_first_action as det_mpc
from ..controllers.mpc_risk import RiskMPCConfig, solve_first_action as risk_mpc
from ..controllers.forecast_scenarios import ScenarioConfig
from ..forecasting.forecasters import ForecastConfig, make_forecaster


CLR_RULE = "#4C72B0"
CLR_DET = "#DD8452"
CLR_RISK = "#55A868"
CLR_RED = "#C44E52"
CLR_PURPLE = "#8172B3"
CLR_BROWN = "#937860"
CLR_TEAL = "#64B5CD"


def _ensure_dir(p: str):
    os.makedirs(p, exist_ok=True)


def _save_table(df: pd.DataFrame, out_csv: str, out_tex: str, caption: str, label: str):
    df.to_csv(out_csv, index=False)

    try:
        tex = df.to_latex(index=False, caption=caption, label=label, float_format="%.4g")
    except Exception:
        cols = list(df.columns)

        def fmt(x):
            if isinstance(x, float):
                return f"{x:.4g}"
            return str(x)

        lines = [
            "\\begin{table}[t]",
            "\\centering",
            f"\\caption{{{caption}}}",
            f"\\label{{{label}}}",
            "\\begin{tabular}{" + "l" * len(cols) + "}",
            "\\hline",
            " & ".join(cols) + " \\\\",
            "\\hline",
        ]
        for _, row in df.iterrows():
            lines.append(" & ".join(fmt(v) for v in row.values) + " \\\\")
        lines.extend(["\\hline", "\\end{tabular}", "\\end{table}"])
        tex = "\n".join(lines)

    with open(out_tex, "w", encoding="utf-8") as f:
        f.write(tex)


def _plot_bar(vals: dict, title: str, ylabel: str, out: str, colors: list[str] | None = None):
    names = list(vals.keys())
    values = [vals[k] for k in names]

    if colors is None:
        colors = [CLR_RULE, CLR_DET, CLR_RISK]

    plt.figure(figsize=(7, 4))
    bars = plt.bar(names, values, color=colors[: len(names)])

    plt.title(title)
    plt.ylabel(ylabel)

    for bar in bars:
        height = float(bar.get_height())
        plt.text(
            bar.get_x() + bar.get_width() / 2,
            height,
            f"{height:.2f}",
            ha="center",
            va="bottom",
            fontsize=9,
        )

    plt.tight_layout()
    plt.savefig(out, dpi=300)
    plt.close()


def _plot_timeseries(
    df: pd.DataFrame,
    cols: list[str],
    title: str,
    out: str,
    start=None,
    end=None,
    ylabel: str | None = None,
):
    dd = df.copy()
    if start is not None:
        dd = dd.loc[start:]
    if end is not None:
        dd = dd.loc[:end]

    plt.figure(figsize=(10, 4))
    for c in cols:
        if c in dd.columns:
            plt.plot(dd.index, dd[c], label=c)

    plt.legend()
    plt.title(title)
    if ylabel is not None:
        plt.ylabel(ylabel)
    plt.tight_layout()
    plt.savefig(out, dpi=300)
    plt.close()


def _plot_energy_balance(out: pd.DataFrame, dt_h: float, out_path: str):
    totals = {
        "Load": float((out["load_kw"] * dt_h).sum()),
        "PV": float((out["pv_kw"] * dt_h).sum()),
        "Diesel": float((out["p_dg_kw"] * dt_h).sum()),
        "Fuel cell": float((out["p_fc_kw"] * dt_h).sum()),
        "Battery discharge": float((out["p_bat_dis_kw"] * dt_h).sum()),
        "Curtailment": float((out["p_curt_kw"] * dt_h).sum()),
        "Unserved": float((out["p_unserved_kw"] * dt_h).sum()),
    }

    plt.figure(figsize=(10, 4))
    plt.bar(
        list(totals.keys()),
        list(totals.values()),
        color=[CLR_PURPLE, CLR_RULE, CLR_DET, CLR_RISK, CLR_TEAL, CLR_BROWN, CLR_RED],
    )
    plt.xticks(rotation=25, ha="right")
    plt.ylabel("Energy (kWh)")
    plt.title("Evaluation-period energy balance (diagnostic)")
    plt.tight_layout()
    plt.savefig(out_path, dpi=300)
    plt.close()


def _plot_battery_efc(tab: pd.DataFrame, figs: str):
    controllers = tab["Controller"]
    efc = tab["battery_efc"]
    colors = [CLR_RULE, CLR_DET, CLR_RISK]

    plt.figure(figsize=(7, 4))
    bars = plt.bar(controllers, efc, color=colors)

    plt.ylabel("Battery equivalent full cycles (EFC)")
    plt.title("Battery degradation across control strategies")

    for bar in bars:
        height = float(bar.get_height())
        plt.text(
            bar.get_x() + bar.get_width() / 2,
            height,
            f"{height:.2f}",
            ha="center",
            va="bottom",
            fontsize=9,
        )

    plt.tight_layout()
    plt.savefig(os.path.join(figs, "battery_degradation_comparison.png"), dpi=300)
    plt.close()


def _plot_reliability_two_panel(tab: pd.DataFrame, figs: str):
    controllers = tab["Controller"].tolist()
    eens_vals = tab["eens_kwh"].to_numpy(dtype=float)
    lolp_vals = tab["lolp"].to_numpy(dtype=float)

    colors = [CLR_RULE, CLR_DET, CLR_RISK]
    x = np.arange(len(controllers))

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))

    bars1 = axes[0].bar(x, eens_vals, color=colors)
    axes[0].set_xticks(x, controllers)
    axes[0].set_ylabel("EENS (kWh)")
    axes[0].set_title("Expected energy not served")

    for bar in bars1:
        h = float(bar.get_height())
        axes[0].text(
            bar.get_x() + bar.get_width() / 2,
            h,
            f"{h:.2f}",
            ha="center",
            va="bottom",
            fontsize=9,
        )

    bars2 = axes[1].bar(x, lolp_vals, color=colors)
    axes[1].set_xticks(x, controllers)
    axes[1].set_ylabel("LOLP")
    axes[1].set_title("Loss of load probability")

    for bar in bars2:
        h = float(bar.get_height())
        axes[1].text(
            bar.get_x() + bar.get_width() / 2,
            h,
            f"{h:.4f}",
            ha="center",
            va="bottom",
            fontsize=9,
        )

    fig.suptitle("Reliability comparison across control strategies")
    fig.tight_layout()
    fig.savefig(os.path.join(figs, "reliability_comparison.png"), dpi=300)
    plt.close(fig)


def _plot_energy_breakdown(tab: pd.DataFrame, figs: str):
    controllers = tab["Controller"]

    diesel = tab["diesel_fuel_l"].to_numpy(dtype=float)
    curtail = tab["curtail_kwh"].to_numpy(dtype=float)
    unserved = tab["unserved_kwh"].to_numpy(dtype=float)

    x = np.arange(len(controllers))
    width = 0.25

    plt.figure(figsize=(9, 4))
    bars1 = plt.bar(x - width, diesel, width, label="Diesel fuel (L)", color=CLR_DET)
    bars2 = plt.bar(x, curtail, width, label="Curtailment (kWh)", color=CLR_RISK)
    bars3 = plt.bar(x + width, unserved, width, label="Unserved energy (kWh)", color=CLR_RED)

    plt.xticks(x, controllers)
    plt.ylabel("Energy metrics")
    plt.title("Energy utilisation and system losses")
    plt.legend()

    for bars in (bars1, bars2, bars3):
        for bar in bars:
            h = float(bar.get_height())
            plt.text(
                bar.get_x() + bar.get_width() / 2,
                h,
                f"{h:.1f}",
                ha="center",
                va="bottom",
                fontsize=8,
            )

    plt.tight_layout()
    plt.savefig(os.path.join(figs, "energy_breakdown.png"), dpi=300)
    plt.close()


def _plot_soc_h2_comparison(
    out_rule: pd.DataFrame,
    out_risk: pd.DataFrame,
    figs: str,
    start=None,
    end=None,
):
    rr = out_rule.copy()
    rk = out_risk.copy()

    if start is not None:
        rr = rr.loc[start:]
        rk = rk.loc[start:]
    if end is not None:
        rr = rr.loc[:end]
        rk = rk.loc[:end]

    plt.figure(figsize=(10, 4))

    if "soc" in rr.columns:
        plt.plot(rr.index, rr["soc"], label="Rule-based SOC", color=CLR_RULE, linestyle="--")
    if "soc" in rk.columns:
        plt.plot(rk.index, rk["soc"], label="Proposed EMS SOC", color=CLR_RISK)

    if "h2_kg" in rr.columns:
        plt.plot(rr.index, rr["h2_kg"], label="Rule-based H2", color=CLR_DET, linestyle="--")
    if "h2_kg" in rk.columns:
        plt.plot(rk.index, rk["h2_kg"], label="Proposed EMS H2", color=CLR_PURPLE)

    plt.title("Battery SOC and hydrogen inventory comparison")
    plt.ylabel("State / inventory")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(figs, "soc_h2_comparison.png"), dpi=300)
    plt.close()


def _plot_relative_changes(tab: pd.DataFrame, figs: str):
    rule = tab.loc[tab["Controller"] == "Rule-based"].iloc[0]
    det = tab.loc[tab["Controller"] == "Deterministic MPC"].iloc[0]
    risk = tab.loc[tab["Controller"] == "Proposed EMS"].iloc[0]

    metrics = ["diesel_runtime_h", "eens_kwh", "battery_efc"]
    labels = ["Diesel runtime", "EENS", "Battery EFC"]

    det_change = [100.0 * (det[m] - rule[m]) / rule[m] if rule[m] != 0 else 0.0 for m in metrics]
    risk_change = [100.0 * (risk[m] - rule[m]) / rule[m] if rule[m] != 0 else 0.0 for m in metrics]

    x = np.arange(len(labels))
    width = 0.35

    plt.figure(figsize=(8, 4))
    plt.bar(x - width / 2, det_change, width, label="Det MPC vs Rule-based", color=CLR_DET)
    plt.bar(x + width / 2, risk_change, width, label="Proposed EMS vs Rule-based", color=CLR_RISK)

    plt.axhline(0.0, color="black", linewidth=0.8)
    plt.xticks(x, labels)
    plt.ylabel("Relative change (%)")
    plt.title("Relative change in key metrics vs rule-based dispatch")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(figs, "relative_change_vs_rule_based.png"), dpi=300)
    plt.close()


def _select_drought_window(df: pd.DataFrame, weeks: int = 6) -> tuple[pd.Timestamp, pd.Timestamp]:
    dt_h = (df.index[1] - df.index[0]).total_seconds() / 3600.0
    steps = int((weeks * 7 * 24) / dt_h)
    deficit = np.clip(df["load_kw"].values - df["pv_kw"].values, 0.0, None)

    if len(deficit) <= steps:
        return df.index[0], df.index[-1]

    csum = np.convolve(deficit, np.ones(steps), mode="valid")
    i0 = int(np.argmax(csum))
    return df.index[i0], df.index[i0 + steps - 1]


def _select_h2_activity_window(out: pd.DataFrame, days: int = 7) -> tuple[pd.Timestamp, pd.Timestamp]:
    if "p_el_kw" not in out.columns or "p_fc_kw" not in out.columns:
        return out.index[0], out.index[min(len(out) - 1, 48 * days - 1)]

    dt_h = (out.index[1] - out.index[0]).total_seconds() / 3600.0
    steps = max(1, int(round(days * 24 / dt_h)))

    activity = out["p_el_kw"].abs().fillna(0.0) + out["p_fc_kw"].abs().fillna(0.0)

    if len(activity) <= steps:
        return out.index[0], out.index[-1]

    rolling = activity.rolling(window=steps, min_periods=1).sum()
    end_idx = int(np.argmax(rolling.to_numpy()))
    start_idx = max(0, end_idx - steps + 1)

    return out.index[start_idx], out.index[end_idx]


def _plot_hydrogen_activity_window(
    out_risk: pd.DataFrame,
    figs: str,
    start=None,
    end=None,
):
    dd = out_risk.copy()
    if start is not None:
        dd = dd.loc[start:]
    if end is not None:
        dd = dd.loc[:end]

    fig, axes = plt.subplots(2, 1, figsize=(10, 5.8), sharex=True)

    if "p_el_kw" in dd.columns:
        axes[0].plot(dd.index, dd["p_el_kw"], label="Electrolyzer power", color=CLR_DET)
    if "p_fc_kw" in dd.columns:
        axes[0].plot(dd.index, dd["p_fc_kw"], label="Fuel cell power", color=CLR_RISK)

    axes[0].set_ylabel("Power (kW)")
    axes[0].set_title("Hydrogen conversion activity")
    axes[0].legend()

    if "h2_kg" in dd.columns:
        axes[1].plot(dd.index, dd["h2_kg"], label="Hydrogen inventory", color=CLR_PURPLE)

    axes[1].set_ylabel("Hydrogen (kg)")
    axes[1].set_title("Hydrogen inventory")
    axes[1].legend()

    fig.suptitle("Hydrogen production and utilization")
    fig.tight_layout()
    fig.savefig(os.path.join(figs, "hydrogen_cycle.png"), dpi=300)
    plt.close(fig)


def _plot_drought_two_panel(
    out: pd.DataFrame,
    figs: str,
    filename: str,
    title_prefix: str,
    start,
    end,
):
    dd = out.loc[start:end].copy()

    fig, axes = plt.subplots(2, 1, figsize=(12, 6), sharex=True)

    power_cols = [
        ("load_kw", "Load", CLR_DET),
        ("pv_kw", "PV", CLR_RULE),
        ("p_dg_kw", "Diesel", CLR_RISK),
        ("p_fc_kw", "Fuel cell", CLR_PURPLE),
    ]

    for col, label, color in power_cols:
        if col in dd.columns:
            axes[0].plot(dd.index, dd[col], label=label, color=color)

    axes[0].set_ylabel("Power (kW)")
    axes[0].set_title(f"{title_prefix}: dispatch during drought window")
    axes[0].legend(ncol=4, fontsize=9)

    if "soc" in dd.columns:
        axes[1].plot(dd.index, dd["soc"], label="SOC", color=CLR_RED)
    if "h2_kg" in dd.columns:
        axes[1].plot(dd.index, dd["h2_kg"], label="H2 inventory", color=CLR_PURPLE)

    axes[1].set_ylabel("State / inventory")
    axes[1].set_title(f"{title_prefix}: storage state during drought window")
    axes[1].legend()

    fig.tight_layout()
    fig.savefig(os.path.join(figs, filename), dpi=300)
    plt.close(fig)




def _clamp_initial_state(st0: MicrogridState, prm):
    st = copy.deepcopy(st0)
    st.battery.soc = float(np.clip(st.battery.soc, prm.battery.soc_min, prm.battery.soc_max))
    st.h2.m_kg = float(np.clip(st.h2.m_kg, 0.0, prm.hydrogen.tank_kg))
    return st


class StridedController:
    def __init__(self, solve_fn, stride: int):
        self.solve_fn = solve_fn
        self.stride = max(1, int(stride))
        self._last_action = None

    def __call__(self, st, ld, pv, i):
        if (self._last_action is None) or (i % self.stride == 0):
            self._last_action = self.solve_fn(st, ld, pv, i)
        return self._last_action


def run_paper(config_path: str):
    cfg = load_config(config_path)
    prm, st0 = build(cfg)
    df = dataset(cfg)

    outdir = results_dir(cfg)
    figs = os.path.join(outdir, "figures")
    tabs = os.path.join(outdir, "tables")
    _ensure_dir(figs)
    _ensure_dir(tabs)

    H = int(cfg["control"]["horizon_steps"])
    dt_h = float(prm.dt_h)
    stride = int(cfg["control"].get("mpc_stride", 1))

    fcfg = ForecastConfig(**cfg["forecasting"])
    pv_forecaster = make_forecaster(fcfg)
    ld_forecaster = make_forecaster(fcfg)

    def get_hat(i: int):
        hist = df.iloc[:i]
        if len(hist) < max(2, fcfg.lags + 5):
            pv_hat = np.full(H, float(df.iloc[i]["pv_kw"]))
            ld_hat = np.full(H, float(df.iloc[i]["load_kw"]))
            return pv_hat, ld_hat

        pv_hist = hist["pv_kw"].tail(fcfg.window)
        ld_hist = hist["load_kw"].tail(fcfg.window)
        pv_hat = pv_forecaster.forecast(pv_hist, H)
        ld_hat = ld_forecaster.forecast(ld_hist, H)

        if len(pv_hat) < H:
            pv_hat = np.pad(pv_hat, (0, H - len(pv_hat)), mode="edge")
        if len(ld_hat) < H:
            ld_hat = np.pad(ld_hat, (0, H - len(ld_hat)), mode="edge")

        return pv_hat, ld_hat

    rb = RuleBasedConfig(**cfg["control"]["rule_based"])
    controller_rule = lambda st, ld, pv, i: rule_decide(st, ld, pv, prm, rb)

    w = cfg["control"]["weights"]
    mcfg = MPCConfig(H, float(w["diesel"]), float(w["curtailment"]), float(w["unmet_load"]))
    det_solver = lambda st, ld, pv, i: det_mpc(
        st,
        np.r_[pv, get_hat(i)[0][1:]],
        np.r_[ld, get_hat(i)[1][1:]],
        prm,
        mcfg,
    )
    controller_mpc = StridedController(det_solver, stride=stride)

    r = cfg["control"]["risk_mpc"]
    sc = ScenarioConfig(
        n=int(r["scenario_count"]),
        pv_sigma=float(r["pv_error_sigma"]),
        load_sigma=float(r["load_error_sigma"]),
        pv_bias=float(r.get("pv_error_bias", 0.0)),
        load_bias=float(r.get("load_error_bias", 0.0)),
        seed=int(cfg.get("seed", 42)),
    )
    rcfg = RiskMPCConfig(
        H=H,
        risk_epsilon=float(cfg["control"].get("risk_epsilon", 0.05)),
        w_diesel=float(w["diesel"]),
        w_curt=float(w["curtailment"]),
        w_unmet=float(w["unmet_load"]),
        reserve_quantile=float(r["reserve_quantile"]),
        reserve_kwh_per_kw_deficit=float(r["reserve_kwh_per_kw_deficit"]),
        scenario=sc,
    )
    risk_solver = lambda st, ld, pv, i: risk_mpc(
        st,
        np.r_[pv, get_hat(i)[0][1:]],
        np.r_[ld, get_hat(i)[1][1:]],
        prm,
        rcfg,
    )
    controller_risk = StridedController(risk_solver, stride=stride)

    out_rule = run(df, prm, st0, controller_rule)
    out_mpc = run(df, prm, st0, controller_mpc)
    out_risk = run(df, prm, st0, controller_risk)

    out_rule.to_csv(os.path.join(outdir, "typical_year_rule.csv"))
    out_mpc.to_csv(os.path.join(outdir, "typical_year_mpc.csv"))
    out_risk.to_csv(os.path.join(outdir, "typical_year_risk.csv"))

    def metrics(out: pd.DataFrame):
        return dict(
            diesel_runtime_h=float(diesel_runtime(out, dt_h)),
            diesel_fuel_l=float(out["diesel_fuel_l"].sum()),
            eens_kwh=float(eens(out, dt_h)),
            lolp=float(lolp(out)),
            battery_efc=float(battery_efc(out, dt_h, float(prm.battery.e_kwh))),
            curtail_kwh=float((out["p_curt_kw"] * dt_h).sum()),
            unserved_kwh=float((out["p_unserved_kw"] * dt_h).sum()),
            electrolyzer_stress=float(out["el_stress"].sum()),
            fuelcell_stress=float(out["fc_stress"].sum()),
        )

    tab = pd.DataFrame(
        [
            {"Controller": "Rule-based", **metrics(out_rule)},
            {"Controller": "Deterministic MPC", **metrics(out_mpc)},
            {"Controller": "Proposed EMS", **metrics(out_risk)},
        ]
    )

    _save_table(
        tab,
        os.path.join(tabs, "controller_comparison.csv"),
        os.path.join(tabs, "controller_comparison.tex"),
        caption="Comparison of control strategies on measured-data simulation.",
        label="tab:controller_comparison",
    )

    _plot_energy_balance(out_risk, dt_h, os.path.join(figs, "energy_balance.png"))
    _plot_bar(
        {
            "Rule-based": tab.loc[0, "diesel_runtime_h"],
            "Det MPC": tab.loc[1, "diesel_runtime_h"],
            "Risk MPC": tab.loc[2, "diesel_runtime_h"],
        },
        "Diesel runtime comparison",
        "Diesel runtime (h)",
        os.path.join(figs, "diesel_runtime_comparison.png"),
        colors=[CLR_RULE, CLR_DET, CLR_RISK],
    )
    _plot_battery_efc(tab, figs)
    _plot_reliability_two_panel(tab, figs)
    _plot_energy_breakdown(tab, figs)
    _plot_relative_changes(tab, figs)

    start = df.index[int(len(df) * 0.5)]
    end = start + pd.Timedelta(days=7)

    _plot_timeseries(
        out_mpc,
        ["pv_kw", "load_kw", "p_dg_kw", "p_fc_kw", "p_el_kw", "soc", "h2_kg"],
        "Dispatch profile (Deterministic MPC)",
        os.path.join(figs, "mpc_dispatch_profile.png"),
        start,
        end,
        ylabel="Power / state",
    )
    _plot_timeseries(
        out_risk,
        ["soc", "h2_kg", "p_dg_kw", "p_fc_kw", "p_el_kw"],
        "Hydrogen reserve and diesel activation (Proposed EMS)",
        os.path.join(figs, "h2_reserve_profile.png"),
        start,
        end,
        ylabel="State / power",
    )
    _plot_timeseries(
        out_risk,
        ["pv_kw", "p_curt_kw"],
        "PV generation and curtailment",
        os.path.join(figs, "pv_curtailment.png"),
        start,
        end,
        ylabel="Power (kW)",
    )
    _plot_soc_h2_comparison(out_rule, out_risk, figs, start, end)

    h2_start, h2_end = _select_h2_activity_window(out_risk, days=7)
    _plot_hydrogen_activity_window(out_risk, figs, h2_start, h2_end)

    if "validation" in cfg and "drought_window_weeks" in cfg["validation"]:
        w0, w1 = _select_drought_window(df, weeks=int(cfg["validation"]["drought_window_weeks"]))
        _plot_drought_two_panel(out_rule, figs, "drought_rule.png", "Rule-based", w0, w1)
        _plot_drought_two_panel(out_risk, figs, "drought_risk.png", "Proposed EMS", w0, w1)

    if "sensitivity" in cfg:
        sens = cfg["sensitivity"]
        pv_factors = list(map(float, sens["pv_factors"]))
        h2_caps = list(map(float, sens["h2_caps_kg"]))
        heat = np.zeros((len(h2_caps), len(pv_factors)))
        base_tank = float(prm.hydrogen.tank_kg)

        for i_h, h2c in enumerate(h2_caps):
            prm2 = copy.deepcopy(prm)
            prm2.hydrogen.tank_kg = float(h2c)
            for i_p, f in enumerate(pv_factors):
                df2 = df.copy()
                df2["pv_kw"] = df2["pv_kw"] * float(f)
                out = run(df2, prm2, st0, controller_risk)
                heat[i_h, i_p] = float(diesel_runtime(out, dt_h))

        plt.figure(figsize=(7, 5))
        im = plt.imshow(heat, aspect="auto", origin="lower")
        plt.xticks(range(len(pv_factors)), [str(x) for x in pv_factors])
        plt.yticks(range(len(h2_caps)), [str(int(x)) for x in h2_caps])
        plt.xlabel("PV oversizing factor")
        plt.ylabel("H$_2$ storage capacity (kg)")
        plt.title("Diesel runtime sensitivity (h)")
        plt.colorbar(im)
        plt.tight_layout()
        plt.savefig(os.path.join(figs, "sensitivity_heatmap.png"), dpi=300)
        plt.close()

        prm.hydrogen.tank_kg = base_tank

    print("WARNING: legacy heuristic controllers; diagnostic plots are not validated MPC evidence.")
    print(f"Legacy diagnostic outputs saved to: {outdir}")
    print(f"Figures: {figs}")
    print(f"Tables:  {tabs}")