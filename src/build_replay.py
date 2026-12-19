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

START, DAYS = "2022-11-16", 14                           # local time, Asia/Bishkek


def main(root):
    root = Path(root)
    inp = load_inputs(root, START, DAYS)                 # same code as the Python replay
    hours = inp.index
    data = {
        "period": "16–29 November 2022, Naryn",
        "t": [h.strftime("%d %b %H:%M") for h in hours],
        "hour": [int(h) for h in inp.hour],
        "pv": inp.pv.tolist(),
        "tair": inp.tair.tolist(),
        "fc24": inp.fc24.tolist(),
        "fc24p": inp.fc24p.tolist(),
        "dpv": inp.dpv.tolist(),
        "dq": inp.dq.tolist(),
    }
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
