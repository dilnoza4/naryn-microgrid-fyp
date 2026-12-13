"""Print and plot the results of the forecasting models (run after train_forecast.py).

Saves to results/figures/:
  model_comparison.png     error of every model on the 2022 validation year (year and winter)
  rmse_by_horizon.png      error by hours ahead
  forecast_week.png        one winter week: actual sunlight vs LightGBM forecast and cautious forecast
  feature_importance.png   which inputs LightGBM relies on most

Usage: python src/plot_forecast_results.py .
"""
import json
import sys
from pathlib import Path

import lightgbm as lgb
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from features import build_dataset  # noqa: E402
from train_forecast import FEATURES  # noqa: E402

NAVY, ORANGE, BLUE, TEAL, GREY = "#14213D", "#D9642B", "#2F6FB0", "#2A9D8F", "#9AA3B2"
NAMES = {"persistence": "Persistence (yesterday)", "clearsky_persistence": "Clear-sky persistence",
         "climatology": "Climatology", "ridge": "Ridge regression", "lightgbm": "LightGBM",
         "lightgbm_q20": "LightGBM cautious (q20)"}
plt.rcParams.update({"font.size": 13, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": "#E6E8EE"})


def main(root):
    root = Path(root)
    res, out = root / "results", root / "results" / "figures"
    out.mkdir(parents=True, exist_ok=True)
    val = pd.read_csv(res / "forecast_validation_2022.csv")
    summ = json.loads((res / "forecast_summary.json").read_text())

    # ---- printed summary ----
    print("Validation year 2022, daytime hours (skill = error reduction vs clear-sky persistence)\n")
    tab = val.pivot(index="model", columns="period", values=["RMSE", "skill_vs_csp_%"])
    tab = tab.reindex(list(NAMES))
    tab.index = [NAMES[m] for m in tab.index]
    print(tab.round(1).to_string())
    print(f"\nCautious forecast: actual sunlight above it in {100 * summ['q20_coverage_all']:.0f} % of hours "
          f"(winter {100 * summ['q20_coverage_winter']:.0f} %, target about 80 %)")
    e = summ["next24h_energy_RMSE_kWh_m2"]
    print(f"Next-24 h energy error: LightGBM {e['lgb']:.2f} vs clear-sky persistence {e['csp']:.2f} kWh/m2")

    # ---- model comparison ----
    point = [m for m in NAMES if m != "lightgbm_q20"]
    fig, ax = plt.subplots(figsize=(10, 5.2))
    x = np.arange(len(point))
    for k, (period, colour) in enumerate([("all", NAVY), ("winter Nov-Mar", BLUE)]):
        v = val[val.period == period].set_index("model").loc[point, "RMSE"]
        ax.bar(x + (k - 0.5) * 0.38, v.values, 0.38, color=colour,
               label="whole year" if period == "all" else "winter (Nov–Mar)")
        for i, y in enumerate(v.values):
            ax.text(i + (k - 0.5) * 0.38, y + 1.5, f"{y:.0f}", ha="center", fontsize=11)
    ax.set_xticks(x, [NAMES[m].replace(" (", "\n(") for m in point], fontsize=11)
    ax.set_ylabel("RMSE (W/m²), lower is better")
    ax.set_title("Forecast error on the 2022 validation year", loc="left", fontweight="bold")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / "model_comparison.png", dpi=120)
    plt.close(fig)

    # ---- by horizon ----
    hz = pd.read_csv(res / "rmse_by_horizon_2022.csv")
    fig, ax = plt.subplots(figsize=(10, 5.2))
    for col, c, ls in [("persistence", GREY, "--"), ("clearsky_persistence", BLUE, "--"),
                       ("ridge", TEAL, "-"), ("lightgbm", ORANGE, "-")]:
        ax.plot(hz.h, hz[col], ls, color=c, lw=2.6, label=NAMES[col])
    ax.set_xlabel("hours ahead")
    ax.set_ylabel("RMSE (W/m²)")
    ax.set_title("Error by forecast horizon (2022)", loc="left", fontweight="bold")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / "rmse_by_horizon.png", dpi=120)
    plt.close(fig)

    # ---- one winter week: forecasts issued at local midnight ----
    clean = pd.read_csv(root / "data/clean/naryn_hourly_clean.csv", index_col="time_utc", parse_dates=True)
    clim = pd.read_csv(root / "models/climatology_kt.csv", index_col=[0, 1]).iloc[:, 0]
    df = pd.DataFrame({"ghi": clean.nasa_ghi, "t2m": clean.t2m_site,
                       "snow": clean.snow_on_ground.astype(int)})["2022-11-10":"2022-12-01"]
    ds = build_dataset(df, clim)
    li = ds.index.tz_convert("Asia/Bishkek")
    sel = ds[(li.hour == 0) & (li >= pd.Timestamp("2022-11-16", tz="Asia/Bishkek"))
             & (li < pd.Timestamp("2022-11-23", tz="Asia/Bishkek"))].copy()
    cs = sel.cs_target.fillna(0).to_numpy()
    for name in ["lightgbm", "lightgbm_q20"]:
        k = lgb.Booster(model_file=str(root / f"models/{name}.txt")).predict(sel[FEATURES])
        sel[name] = np.where(cs > 20, np.clip(k, 0, 1.5) * cs, 0)
    sel["t"] = pd.DatetimeIndex(sel.target_time).tz_convert("Asia/Bishkek")
    sel = sel.sort_values("t")
    fig, ax = plt.subplots(figsize=(13, 4.8))
    ax.fill_between(sel.t, sel.lightgbm_q20, sel.lightgbm, color=ORANGE, alpha=0.18, lw=0)
    ax.plot(sel.t, sel.ghi_target, color=NAVY, lw=2.4, label="actual (NASA POWER)")
    ax.plot(sel.t, sel.lightgbm, color=ORANGE, lw=2.2, label="LightGBM, issued at 00:00 for 24 h")
    ax.plot(sel.t, sel.lightgbm_q20, color=ORANGE, lw=1.4, ls="--", label="cautious forecast (q20)")
    ax.set_ylabel("sunlight (W/m²)")
    ax.set_title("16–22 November 2022 (validation year)", loc="left", fontweight="bold")
    ax.legend(loc="upper right", fontsize=11)
    fig.tight_layout()
    fig.savefig(out / "forecast_week.png", dpi=120)
    plt.close(fig)

    # ---- feature importance ----
    imp = pd.read_csv(res / "lightgbm_feature_importance.csv", index_col=0).iloc[:, 0][:12][::-1]
    fig, ax = plt.subplots(figsize=(9, 5.6))
    ax.barh(imp.index, imp.values * 100, color=NAVY)
    ax.set_xlabel("share of total gain (%)")
    ax.set_title("LightGBM: most useful inputs", loc="left", fontweight="bold")
    ax.grid(axis="y", visible=False)
    fig.tight_layout()
    fig.savefig(out / "feature_importance.png", dpi=120)
    plt.close(fig)
    print(f"\nCharts saved in {out.relative_to(root)}/")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else ".")
