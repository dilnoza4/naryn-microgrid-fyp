"""Build the data for the simulator's replay mode and embed it in docs/index.html.

For a real Naryn period (16-29 November 2022, inside the 2022 validation year) it saves, per hour:
  pv     solar power a 100 W panel would give (NASA POWER sunlight x 0.085: horizontal panel,
         85 % performance ratio)
  tair   site temperature t2m_site (degC)
  fc24   the trained LightGBM cautious forecast (q20) of solar energy over the next 24 h (Wh),
         made with only the data available at that hour
  fc24p  the same with the point forecast (Wh)
  dpv    the point forecast for this hour made 24 h earlier (W), for the chart
  dq     the cautious forecast for this hour made 24 h earlier (W), for the chart
plus lookup tables from the fitted battery model (models/battery_model.json):
  capacity ratio, discharge-power factor and charge-power factor for -30..30 degC.

The simulator runs two controllers on these hours (fixed rules vs forecast-aware).
Usage: python src/build_replay.py .
"""
import json
import re
import sys
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from battery_model import BatteryLimits  # noqa: E402
from features import CS_MIN, build_dataset  # noqa: E402
from train_forecast import FEATURES  # noqa: E402

START, END = "2022-11-16 00:00", "2022-11-29 23:00"     # local time, Asia/Bishkek
PV_PER_GHI = 0.085                                      # W of panel output per W/m2 of sunlight
TZ = "Asia/Bishkek"


def main(root):
    root = Path(root)
    clean = pd.read_csv(root / "data/clean/naryn_hourly_clean.csv", index_col="time_utc",
                        parse_dates=True)
    clim = pd.read_csv(root / "models/climatology_kt.csv", index_col=[0, 1]).iloc[:, 0]
    df = pd.DataFrame({"ghi": clean.nasa_ghi, "t2m": clean.t2m_site,
                       "snow": clean.snow_on_ground.astype(int)})["2022-11-12":"2022-12-02"]
    ds = build_dataset(df, clim)
    cs = ds.cs_target.fillna(0).to_numpy()
    for name in ["lightgbm", "lightgbm_q20"]:
        k = lgb.Booster(model_file=str(root / f"models/{name}.txt")).predict(ds[FEATURES])
        ds[name] = np.where(cs > CS_MIN, np.clip(k, 0, 1.5) * cs, 0.0) * PV_PER_GHI   # W

    hours = pd.date_range(pd.Timestamp(START, tz=TZ), pd.Timestamp(END, tz=TZ), freq="h")
    hours_utc = hours.tz_convert("UTC")
    fc24 = ds.groupby(level=0)[["lightgbm_q20", "lightgbm"]].sum()          # issue time -> Wh
    ahead = ds[(ds.h == 24) & ds.target_time.notna()].set_index("target_time")[["lightgbm", "lightgbm_q20"]]
    rows = clean.loc[hours_utc]
    data = {
        "period": "16–29 November 2022, Naryn",
        "t": [h.strftime("%d %b %H:%M") for h in hours],
        "hour": [int(h.hour) for h in hours],
        "pv": (rows.nasa_ghi * PV_PER_GHI).round(1).tolist(),
        "tair": rows.t2m_site.round(1).tolist(),
        "fc24": fc24.loc[hours_utc, "lightgbm_q20"].round(0).tolist(),
        "fc24p": fc24.loc[hours_utc, "lightgbm"].round(0).tolist(),
        "dpv": ahead.reindex(hours_utc)["lightgbm"].fillna(0).round(1).tolist(),
        "dq": ahead.reindex(hours_utc)["lightgbm_q20"].fillna(0).round(1).tolist(),
    }
    # battery model lookup tables (fractions of the rated values)
    lim = BatteryLimits(e_nom_wh=1.0, p_dis_rated_w=1.0, p_ch_rated_w=1.0)
    temps = list(range(-30, 31))
    data["bat"] = {"t0": -30,
                   "cap": [round(lim.capacity_ratio(t), 4) for t in temps],
                   "pdis": [round(lim.p_dis_max_w(t, 0.5), 4) for t in temps],
                   "pch": [round(lim.p_ch_max_w(t, 0.5), 4) for t in temps]}

    # real values for the summary
    a = np.array(data["pv"])
    print(f"{data['period']}: {len(hours)} hours, solar energy {a.sum() / 1000:.2f} kWh "
          f"({a.sum() / 14:.0f} Wh per day), temperature {min(data['tair'])} to {max(data['tair'])} degC")
    daily = pd.Series(a, index=hours).resample("D").sum()
    q = pd.Series(data["fc24"], index=hours)
    print("Forecast check, next-24 h energy issued at 00:00 vs actual (Wh):")
    for d in daily.index[:-1]:
        print(f"  {d:%d %b}: cautious forecast {q.loc[d]:5.0f}   actual {daily.loc[d]:5.0f}")

    js = json.dumps(data, separators=(",", ":"), ensure_ascii=False)
    for target in [root / "docs/index.html"]:
        html = target.read_text(encoding="utf-8")
        new, n = re.subn(r"/\*REPLAY_DATA_START\*/.*?/\*REPLAY_DATA_END\*/",
                         lambda _: f"/*REPLAY_DATA_START*/{js}/*REPLAY_DATA_END*/", html, flags=re.S)
        if n != 1:
            sys.exit(f"replay data marker not found in {target}")
        target.write_text(new, encoding="utf-8")
        print(f"Embedded replay data in {target.relative_to(root)} ({len(js) / 1000:.0f} kB)")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else ".")
