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
Inputs come from src/replay.py (load_inputs), so the web page and the Python replay match.
Usage: python src/build_replay.py .
"""
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from replay import BatteryTables, load_inputs  # noqa: E402

START, DAYS = "2022-11-16", 14                           # default period (local time, Asia/Bishkek)
# Periods offered in the simulator's "What if?" panel (all in 2015-2022; 2023-2024 stay locked)
PERIODS = [
    ("nov22", "16–29 Nov 2022 · dark days", "November 2022", "2022-11-16", 14),
    ("dec22", "1–10 Dec 2022", "December 2022", "2022-12-01", 10),
    ("feb22", "1–14 Feb 2022 · very cold", "February 2022", "2022-02-01", 14),
    ("jun22", "1–7 Jun 2022 · summer", "June 2022", "2022-06-01", 7),
]
FIELDS = ["t", "hour", "pv", "tair", "fc24", "fc24p", "dpv", "dq"]


def period_data(root, start, days):
    """Hourly inputs of one period, computed by the same code as the Python replay."""
    inp = load_inputs(root, start, days)
    return {
        "t": [h.strftime("%d %b %H:%M") for h in inp.index],
        "hour": [int(h) for h in inp.hour],
        "pv": inp.pv.tolist(),
        "tair": inp.tair.tolist(),
        "fc24": inp.fc24.tolist(),
        "fc24p": inp.fc24p.tolist(),
        "dpv": inp.dpv.tolist(),
        "dq": inp.dq.tolist(),
    }


def main(root):
    root = Path(root)
    periods = []
    for pid, label, month, start, days in PERIODS:
        d = period_data(root, start, days)
        periods.append({"id": pid, "label": label, "month": month, "start": start, "days": days, **d})
    data = {"period": "16–29 November 2022, Naryn"}
    data.update({k: periods[0][k] for k in FIELDS})      # default period at the top level
    hours = pd.DatetimeIndex(pd.date_range(pd.Timestamp(START), periods=DAYS * 24, freq="h"))
    data["periods"] = periods
    data["bat"] = BatteryTables().as_dict()             # battery model lookup tables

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
