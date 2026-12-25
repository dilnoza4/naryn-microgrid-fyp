"""Paired weekly comparison of the controllers over ALL winter weeks of the validation year 2022.

The 14-day replay in replay.py shows one chosen dark period. To avoid selecting favourable days,
this script replays every full week of January-March (12 weeks from 1 January) and
November-December (8 weeks from 1 November). Each week starts from the same battery state (60 %),
and all controllers get identical weather, load and battery. The locked years 2023-2024 are not used.

Controllers
  simple        fixed thresholds (15 % / 25 %), charges at any temperature
  simple_prot   simple thresholds with the same cold-charging protection as the smart controller
  no_forecast   smart rule without the forecast term (load priority + 15 % reserve + no cold charging)
  smart         smart rule with the cautious LightGBM forecast
  perfect       smart rule with the real sun of the next 24 h (upper bound for this rule)

Usage: python src/winter_weeks.py .      -> results/winter_weeks_2022.csv, winter_weeks_summary.json, box_warming_sensitivity.csv
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import replay as R  # noqa: E402

BLOCKS = [("2022-01-01", 12), ("2022-11-01", 8)]
SEED, N_BOOT = 42, 10000


def kpis(inp, res, house):
    lamp_h = np.array([h in house.lamp_hours for h in inp["hour"]])
    router, lamp = np.array(res["router"], bool), np.array(res["lamp"], bool)
    crit = float((~router).sum() * house.router_w)
    flex = float((lamp_h & ~lamp).sum() * house.lamp_w)
    return dict(router_off_h=int((~router).sum()), lamp_off_h=int((lamp_h & ~lamp).sum()),
                ens_critical_wh=crit, ens_flexible_wh=flex, ens_total_wh=crit + flex,
                frozen_charge_h=res["totals"]["frozen_charge_h"],
                battery_below0_h=int((np.array(res["t_battery"]) < 0).sum()))


def box_sensitivity(root, weeks_by_block, tables):
    """Totals over the same 20 weeks for different warming of the battery box (assumed constant)."""
    rows = []
    for box in (0.0, 5.0, 10.0, 15.0, 20.0):
        house, t = R.House(box_warming_c=box), {}
        for name in ("simple", "simple_prot", "smart"):
            tot = [kpis(w, R.run(w, house, tables, "simple" if name.startswith("simple") else "smart",
                                 protect_simple=name == "simple_prot"), house) for w in weeks_by_block]
            t[name + "_router_off_h"] = sum(k["router_off_h"] for k in tot)
            t[name + "_ens_total_wh"] = sum(k["ens_total_wh"] for k in tot)
            if name == "simple":
                t["simple_frozen_charge_h"] = sum(k["frozen_charge_h"] for k in tot)
                t["battery_below0_h"] = sum(k["battery_below0_h"] for k in tot)
        rows.append(dict(box_warming_c=box, **t))
    d = pd.DataFrame(rows)
    d.to_csv(root / "results/box_warming_sensitivity.csv", index=False)
    print(d.to_string(index=False))


def main(root="."):
    root, rows, tables, all_weeks = Path(root), [], R.BatteryTables(), []
    for start, weeks in BLOCKS:
        full = R.load_inputs(root, start, weeks * 7)
        clean = pd.read_csv(root / "data/clean/naryn_hourly_clean.csv", index_col="time_utc", parse_dates=True)
        hrs = pd.date_range(full.index[0], periods=weeks * 168 + 24, freq="h").tz_convert("UTC")
        pv_all = clean.loc[hrs, "nasa_ghi"].to_numpy() * R.PV_PER_GHI
        real24 = np.array([pv_all[i + 1:i + 25].sum() for i in range(len(full))])
        for w in range(weeks):
            sl = slice(w * 168, (w + 1) * 168)
            wk = full.iloc[sl].copy()
            all_weeks.append(wk)
            for box in (10.0, 0.0):
                house = R.House(box_warming_c=box)
                for name in ("simple", "simple_prot", "no_forecast", "smart", "perfect"):
                    inp = wk.copy()
                    if name == "no_forecast":
                        inp["fc24"] = 1e9
                    if name == "perfect":
                        inp["fc24"] = real24[sl]
                    res = R.run(inp, house, tables, "simple" if name.startswith("simple") else "smart",
                                protect_simple=name == "simple_prot")
                    rows.append(dict(week_start=str(wk.index[0].date()), box=box, controller=name,
                                     mean_air_c=round(float(wk.tair.mean()), 1), sun_wh=round(float(wk.pv.sum()), 0),
                                     **kpis(inp, res, house)))
    df = pd.DataFrame(rows)
    df.to_csv(root / "results/winter_weeks_2022.csv", index=False)
    rng, out = np.random.default_rng(SEED), {}
    for box in (10.0, 0.0):
        d = df[df.box == box]
        out[f"box_{box:g}"] = {"totals": d.groupby("controller")[["router_off_h", "lamp_off_h", "ens_critical_wh",
                               "ens_total_wh", "frozen_charge_h", "battery_below0_h"]].sum().to_dict("index")}
        for k in ("router_off_h", "ens_total_wh", "frozen_charge_h"):
            p = d.pivot(index="week_start", columns="controller", values=k)
            for ref in ("simple", "simple_prot", "no_forecast"):
                x = (p.smart - p[ref]).to_numpy(float)
                b = x[rng.integers(0, len(x), (N_BOOT, len(x)))].mean(1)
                out[f"box_{box:g}"][f"{k}: smart - {ref}, mean per week [95 % CI]"] = [
                    round(float(v), 2) for v in (x.mean(), *np.percentile(b, [2.5, 97.5]))] + [
                    f"better {int((x < 0).sum())}, equal {int((x == 0).sum())}, worse {int((x > 0).sum())}"]
    (root / "results/winter_weeks_summary.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))
    d = df[df.box == 10].pivot(index="week_start", columns="controller", values="router_off_h")
    print(d.join(df[(df.box == 10) & (df.controller == "smart")].set_index("week_start")[["mean_air_c", "sun_wh", "battery_below0_h"]]).to_string())

    box_sensitivity(root, all_weeks, tables)


if __name__ == "__main__":
    main(*sys.argv[1:])
