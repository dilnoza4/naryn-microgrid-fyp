"""Run each part of the system on an input you choose.

  python src/demo.py forecast --date 2022-11-22 --hour 7      # AI forecast of the next 24 h vs reality
  python src/demo.py forecast --date 2022-06-10 --hour 9 --inputs   # also print the 22 model inputs
  python src/demo.py battery --temp -15                       # what the battery can do at -15 degC
  python src/demo.py replay                                   # winter test: simple vs smart controller
  python src/demo.py replay --start 2022-01-10 --days 7 --box 0 --lamp-w 15

Dates are local Naryn time. 2015-2021 = training years, 2022 = validation year,
2023-2024 = locked test years (refused here, used only in the final evaluation).
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import replay  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
TZ = "Asia/Bishkek"


# ------------------------------------------------------------------ forecast
def forecast(date, hour, show_inputs=False, root=ROOT):
    """Make the 24-hour forecast that the Pi would make at <date> <hour>:00 and compare it with reality."""
    import lightgbm as lgb
    from features import CS_MIN, build_dataset
    from train_forecast import FEATURES

    issue_local = pd.Timestamp(f"{date} {hour:02d}:00", tz=TZ)
    replay.check_locked(str(issue_local.date()), 2)
    issue = issue_local.tz_convert("UTC")
    clean = pd.read_csv(root / "data/clean/naryn_hourly_clean.csv", index_col="time_utc", parse_dates=True)
    clim = pd.read_csv(root / "models/climatology_kt.csv", index_col=[0, 1]).iloc[:, 0]
    df = pd.DataFrame({"ghi": clean.nasa_ghi, "t2m": clean.t2m_site,
                       "snow": clean.snow_on_ground.astype(int)})[issue - pd.Timedelta(days=4): issue + pd.Timedelta(days=2)]
    ds = build_dataset(df, clim)
    rows = ds.loc[issue].sort_values("h")                      # 24 rows: h = 1..24
    X = rows[FEATURES]
    cs = rows.cs_target.to_numpy()
    out = pd.DataFrame({"time": (rows.target_time.dt.tz_convert(TZ)).dt.strftime("%d %b %H:%M").to_numpy(),
                        "clear_sky": cs, "actual": rows.ghi_target.to_numpy()})
    for name, col in [("lightgbm", "forecast"), ("lightgbm_q20", "cautious")]:
        k = lgb.Booster(model_file=str(root / f"models/{name}.txt")).predict(X)
        out[col] = np.where(cs > CS_MIN, np.clip(k, 0, 1.5) * cs, 0.0)
        out[col + "_k"] = np.where(cs > CS_MIN, k, np.nan)

    print(f"\nForecast made at {issue_local:%d %b %Y %H:%M} (Naryn time) for the next 24 hours")
    print("Sunshine in W/m2. clear_sky = sunshine on a perfectly clear day (pvlib).")
    print("AI predicts the clear-sky index k (0 = fully cloudy, 1 = clear); forecast = k x clear_sky.\n")
    print(f"{'hour':>13s} {'clear_sky':>9s} {'k':>5s} {'forecast':>9s} {'cautious':>9s} {'actual':>7s}")
    for r in out.itertuples():
        if r.clear_sky <= CS_MIN:
            continue
        print(f"{r.time:>13s} {r.clear_sky:9.0f} {r.forecast_k:5.2f} {r.forecast:9.0f} {r.cautious:9.0f} {r.actual:7.0f}")
    day = out[out.clear_sky > CS_MIN]
    err = day.forecast - day.actual
    pv = replay.PV_PER_GHI
    print(f"\nNext 24 h for the 100 W panel: forecast {day.forecast.sum() * pv:.0f} Wh, "
          f"cautious {day.cautious.sum() * pv:.0f} Wh, real {day.actual.sum() * pv:.0f} Wh")
    print(f"House needs {replay.House().need_wh:.0f} Wh/day -> "
          f"{'enough sun expected' if day.cautious.sum() * pv * 0.95 >= replay.House().need_wh else 'NOT enough: the smart controller saves energy'}")
    print(f"Error over these daylight hours: RMSE {np.sqrt(np.mean(err ** 2)):.0f} W/m2, "
          f"cautious below reality in {np.mean(day.cautious <= day.actual) * 100:.0f} % of hours")
    if show_inputs:
        print("\nThe 22 inputs the model saw (first look-ahead hour, h = 1):")
        for k, v in X.iloc[0].items():
            print(f"  {k:16s} {v:10.3f}")
    return out


# ------------------------------------------------------------------ battery
def battery(temp, soc=0.5, wh=240.0, p_dis=120.0, p_ch=120.0):
    """What the battery can store and deliver at a given temperature (fitted battery model)."""
    from battery_model import BatteryLimits
    lim = BatteryLimits(e_nom_wh=wh, p_dis_rated_w=p_dis, p_ch_rated_w=p_ch)
    r = lim.limits(temp, soc)
    print(f"\nBattery {wh:.0f} Wh at {temp:g} degC, {soc * 100:.0f} % charged")
    print(f"  capacity ratio vs 25 degC : {lim.capacity_ratio(temp):.3f}")
    print(f"  usable energy             : {r['e_max_wh']:.0f} Wh (of {wh:.0f} Wh)")
    print(f"  max discharge power       : {r['p_dis_max_w']:.0f} W")
    print(f"  max charge power          : {r['p_ch_max_w']:.0f} W")
    print(f"  charging blocked (< 0 degC): {r['charging_blocked']}")
    print(f"  outside tested range      : {r['outside_tested_range']}"
          + ("  -> extra 20 % safety margin applied" if r["outside_tested_range"] else ""))
    return r


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("forecast", help="24-hour AI solar forecast for a chosen date and hour")
    f.add_argument("--date", default="2022-11-22")
    f.add_argument("--hour", type=int, default=7)
    f.add_argument("--inputs", action="store_true", help="also print the 22 model inputs")
    b = sub.add_parser("battery", help="battery limits at a chosen temperature")
    b.add_argument("--temp", type=float, default=-15)
    b.add_argument("--soc", type=float, default=0.5)
    b.add_argument("--wh", type=float, default=240.0)
    r = sub.add_parser("replay", help="winter test: simple vs smart controller")
    r.add_argument("--start")
    r.add_argument("--days", type=int, default=14)
    r.add_argument("--box", type=float, default=10.0)
    r.add_argument("--battery-wh", type=float, default=240.0)
    r.add_argument("--router-w", type=float, default=3.0)
    r.add_argument("--lamp-w", type=float, default=10.0)
    a = ap.parse_args(argv)
    if a.cmd == "forecast":
        return forecast(a.date, a.hour, a.inputs)
    if a.cmd == "battery":
        return battery(a.temp, a.soc, a.wh)
    args = [str(ROOT), "--days", str(a.days), "--box", str(a.box), "--battery-wh", str(a.battery_wh),
            "--router-w", str(a.router_w), "--lamp-w", str(a.lamp_w)] + (["--start", a.start] if a.start else [])
    return replay.main(args)


if __name__ == "__main__":
    main(sys.argv[1:])
