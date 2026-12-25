"""Winter replay: a simple controller vs the forecast-aware (smart) controller, hour by hour.

This is the Python version of the "Winter test" in the web simulator (docs/index.html).
Both use the same rules and the same input data, so they give the same results.

A small off-grid house is replayed through real Naryn weather:
  * a 100 W solar panel (power = NASA POWER sunshine x 0.085)
  * a 240 Wh lithium battery whose capacity and charging power depend on its temperature
    (tables from the fitted battery model, models/battery_model.json)
  * an essential device (router, 3 W, always wanted)
  * an evening lamp (10 W, wanted at 07:00 and 17:00-22:59 local time)

Simple controller (today's practice):
  everything on until the battery drops below 15 %, then EVERYTHING off (router too)
  until it is back above 25 %. It charges at any temperature.
Smart controller (my project):
  keeps a battery reserve that grows when the cautious AI forecast says the next 24 h
  will not bring enough sun; the lamp is switched off first so the router stays on.
  It never charges below 0 degC.

Usage:
  python src/replay.py .                              # 16-29 Nov 2022, battery in a box (+10 degC)
  python src/replay.py . --box 0                      # battery outside, as cold as the air
  python src/replay.py . --start 2022-12-01 --days 10 # another period (computed from the data)
"""
import argparse
import json
import re
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))

PV_PER_GHI = 0.085          # W of panel output per W/m2 of sunlight (100 W panel, 85 % performance)
TZ = "Asia/Bishkek"

# ---- controller settings ----
SIMPLE_CUT_BELOW = 0.15     # simple controller cuts everything below this state of charge
SIMPLE_BACK_ON_ABOVE = 0.25 # ... and switches back on above this
SMART_BASE_RESERVE = 0.15   # smart controller always keeps at least 15 % for the router
SMART_ROUTER_FLOOR = 0.05   # router is switched off only if the battery would fall below 5 %
NO_CHARGE_BELOW_C = 0.0     # smart controller never charges a battery below 0 degC


@dataclass
class House:
    battery_wh: float = 240.0
    router_w: float = 3.0
    lamp_w: float = 10.0
    lamp_hours: tuple = (7, 17, 18, 19, 20, 21, 22)
    eta_charge: float = 0.95
    eta_discharge: float = 0.95
    p_charge_w: float = 120.0
    start_soc: float = 0.6
    box_warming_c: float = 10.0     # insulated box: battery this much warmer than the air

    @property
    def need_wh(self):
        """Energy the house needs in 24 h (router all day + lamp hours)."""
        return self.router_w * 24 + self.lamp_w * len(self.lamp_hours)


# ---------------------------------------------------------------- battery tables
class BatteryTables:
    """Capacity and charge-power factors per whole degree (-30..30 degC), linearly interpolated.
    Built from the fitted battery model; the web simulator embeds exactly these tables."""

    def __init__(self, t0=-30, cap=None, pch=None, pdis=None):
        if cap is None:
            from battery_model import BatteryLimits
            lim = BatteryLimits(e_nom_wh=1.0, p_dis_rated_w=1.0, p_ch_rated_w=1.0)
            temps = range(-30, 31)
            cap = [round(lim.capacity_ratio(t), 4) for t in temps]
            pdis = [round(lim.p_dis_max_w(t, 0.5), 4) for t in temps]
            pch = [round(lim.p_ch_max_w(t, 0.5), 4) for t in temps]
        self.t0, self.cap, self.pch, self.pdis = t0, list(cap), list(pch), list(pdis or [])

    def _look(self, arr, t):
        x = max(-30.0, min(30.0, t)) - self.t0
        i = int(np.floor(x))
        f = x - i
        if i >= len(arr) - 1:
            return arr[-1]
        return arr[i] * (1 - f) + arr[i + 1] * f

    def capacity(self, t):
        return self._look(self.cap, t)

    def charge_power(self, t):
        return self._look(self.pch, t)

    def as_dict(self):
        return {"t0": self.t0, "cap": self.cap, "pdis": self.pdis, "pch": self.pch}


# ---------------------------------------------------------------- inputs
def load_inputs(root, start, days):
    """Hourly inputs for the replay, computed from the cleaned data and the trained models.
    Returns a DataFrame indexed by local time with columns:
      hour, pv (W), tair (degC), fc24 (cautious forecast of the next 24 h, Wh),
      fc24p (best-guess forecast, Wh), dpv / dq (forecast for this hour made 24 h before, W)."""
    import lightgbm as lgb
    from features import CS_MIN, build_dataset
    from train_forecast import FEATURES

    root = Path(root)
    t_start = pd.Timestamp(start, tz=TZ)
    hours = pd.date_range(t_start, periods=int(days) * 24, freq="h")
    hours_utc = hours.tz_convert("UTC")
    clean = pd.read_csv(root / "data/clean/naryn_hourly_clean.csv", index_col="time_utc", parse_dates=True)
    clim = pd.read_csv(root / "models/climatology_kt.csv", index_col=[0, 1]).iloc[:, 0]
    lo, hi = hours_utc[0] - pd.Timedelta(days=4), hours_utc[-1] + pd.Timedelta(days=3)
    df = pd.DataFrame({"ghi": clean.nasa_ghi, "t2m": clean.t2m_site,
                       "snow": clean.snow_on_ground.astype(int)})[lo:hi]
    ds = build_dataset(df, clim)
    cs = ds.cs_target.fillna(0).to_numpy()
    for name in ["lightgbm", "lightgbm_q20"]:
        k = lgb.Booster(model_file=str(root / f"models/{name}.txt")).predict(ds[FEATURES])
        ds[name] = np.where(cs > CS_MIN, np.clip(k, 0, 1.5) * cs, 0.0) * PV_PER_GHI   # W
    fc24 = ds.groupby(level=0)[["lightgbm_q20", "lightgbm"]].sum()                # issue time -> Wh
    ahead = ds[(ds.h == 24) & ds.target_time.notna()].set_index("target_time")[["lightgbm", "lightgbm_q20"]]
    rows = clean.loc[hours_utc]
    out = pd.DataFrame(index=hours)
    out["hour"] = hours.hour
    out["pv"] = (rows.nasa_ghi.to_numpy() * PV_PER_GHI).round(1)
    out["tair"] = rows.t2m_site.to_numpy().round(1)
    out["fc24"] = fc24.loc[hours_utc, "lightgbm_q20"].to_numpy().round(0)
    out["fc24p"] = fc24.loc[hours_utc, "lightgbm"].to_numpy().round(0)
    out["dpv"] = ahead.reindex(hours_utc)["lightgbm"].fillna(0).to_numpy().round(1)
    out["dq"] = ahead.reindex(hours_utc)["lightgbm_q20"].fillna(0).to_numpy().round(1)
    return out


def load_web_inputs(root):
    """The exact inputs embedded in the web simulator (docs/index.html)."""
    html = (Path(root) / "docs/index.html").read_text(encoding="utf-8")
    m = re.search(r"/\*REPLAY_DATA_START\*/(.*?)/\*REPLAY_DATA_END\*/", html, re.S)
    d = json.loads(m.group(1))
    out = pd.DataFrame({"label": d["t"], "hour": d["hour"], "pv": d["pv"], "tair": d["tair"],
                        "fc24": d["fc24"], "fc24p": d["fc24p"], "dpv": d["dpv"], "dq": d["dq"]})
    b = d["bat"]
    return out, BatteryTables(b["t0"], b["cap"], b["pch"], b["pdis"])


# ---------------------------------------------------------------- one controller step
def decide_simple(soc, cut, want_lamp):
    """Fixed rules: cut everything below 15 %, back on above 25 %."""
    if cut and soc > SIMPLE_BACK_ON_ABOVE:
        cut = False
    if not cut and soc < SIMPLE_CUT_BELOW:
        cut = True
    router_on = not cut
    lamp_on = (not cut) and want_lamp
    return router_on, lamp_on, cut


def decide_smart(soc, cap_wh, pv_w, fc24_wh, want_lamp, house):
    """Forecast-aware rule: keep a reserve that grows when tomorrow looks dark.
    Returns router_on, lamp_on, reason ('' / 'forecast' / 'low' / 'empty')."""
    available_wh = soc * cap_wh
    expected_sun_wh = fc24_wh * house.eta_charge
    shortfall_wh = max(0.0, house.need_wh - expected_sun_wh)            # sun missing tomorrow
    reserve_wh = SMART_BASE_RESERVE * cap_wh + min(house.router_w * 24, shortfall_wh)
    router_on = available_wh - max(0.0, house.router_w - pv_w) / house.eta_discharge >= SMART_ROUTER_FLOOR * cap_wh
    enough = available_wh - max(0.0, house.router_w + house.lamp_w - pv_w) / house.eta_discharge >= reserve_wh
    lamp_on = want_lamp and router_on and enough
    reason = ""
    if want_lamp and not lamp_on:
        reason = "empty" if not router_on else ("forecast" if shortfall_wh > 0 else "low")
    return router_on, lamp_on, reason


# ---------------------------------------------------------------- replay
def run(inputs, house=None, tables=None, controller="smart", protect_simple=False):
    """Replay one controller through all hours. Returns a dict with per-hour lists and totals.
    protect_simple=True gives the simple controller the same cold-charging rules as the smart one."""
    house = house or House()
    tables = tables or BatteryTables()
    soc, cut = house.start_soc, False
    lamp_set = set(house.lamp_hours)
    res = {k: [] for k in ["soc", "lamp", "router", "charge", "reason", "t_battery"]}
    tot = dict(router_off_h=0, lamp_h=0, lamp_wanted_h=0, frozen_charge_h=0, wasted_wh=0.0)
    for hour, pv, tair, fc24 in zip(inputs["hour"], inputs["pv"], inputs["tair"], inputs["fc24"]):
        t_bat = tair + house.box_warming_c
        cap_wh = house.battery_wh * tables.capacity(t_bat)
        want = hour in lamp_set
        reason = ""
        if controller == "simple":
            router, lamp, cut = decide_simple(soc, cut, want)
            charge_ok, p_charge = True, house.p_charge_w
            if protect_simple:
                charge_ok = t_bat >= NO_CHARGE_BELOW_C
                p_charge = house.p_charge_w * tables.charge_power(t_bat)
        else:
            router, lamp, reason = decide_smart(soc, cap_wh, pv, fc24, want, house)
            charge_ok = t_bat >= NO_CHARGE_BELOW_C
            p_charge = house.p_charge_w * tables.charge_power(t_bat)
        load = (house.router_w if router else 0) + (house.lamp_w if lamp else 0)
        net = pv - load
        charge = "none"
        if net >= 0:                                          # surplus sun: charge the battery
            room = max(0.0, (1 - soc) * cap_wh / house.eta_charge)
            ch = min(net, p_charge, room) if charge_ok else 0.0
            if ch > 0.5:
                charge = "frozen" if t_bat < 0 else "charging"
            elif net > 1:
                charge = "blocked" if not charge_ok else ("full" if room < 1 else "none")
            if charge == "frozen":
                tot["frozen_charge_h"] += 1
            tot["wasted_wh"] += net - ch
            soc += ch * house.eta_charge / cap_wh
        else:                                                 # deficit: discharge the battery
            draw = -net / house.eta_discharge
            if draw > soc * cap_wh:                           # not enough: drop the lamp first
                if lamp:
                    lamp, reason = False, reason or "empty"
                d2 = max(0.0, (house.router_w if router else 0) - pv) / house.eta_discharge
                if d2 > soc * cap_wh:
                    router, soc = False, 0.0
                else:
                    soc -= d2 / cap_wh
            else:
                soc -= draw / cap_wh
        soc = max(0.0, min(1.0, soc))
        if want:
            tot["lamp_wanted_h"] += 1
            tot["lamp_h"] += int(lamp)
        tot["router_off_h"] += int(not router)
        for k, v in zip(res, [soc, lamp, router, charge, reason, t_bat]):
            res[k].append(v)
    res["totals"] = tot
    return res


def compare(inputs, house=None, tables=None):
    return {c: run(inputs, house, tables, c) for c in ["simple", "smart"]}


def print_report(inputs, out, house):
    f, s = out["simple"]["totals"], out["smart"]["totals"]
    print(f"\nHouse: battery {house.battery_wh:.0f} Wh, router {house.router_w:g} W, lamp {house.lamp_w:g} W "
          f"at {list(house.lamp_hours)}, box +{house.box_warming_c:g} degC, needs {house.need_wh:.0f} Wh/day")
    print(f"{'':38s}{'simple':>8s}{'smart':>8s}")
    print(f"{'Hours the router had no power':38s}{f['router_off_h']:8d}{s['router_off_h']:8d}")
    print(f"{'Hours of evening light (of ' + str(f['lamp_wanted_h']) + ')':38s}{f['lamp_h']:8d}{s['lamp_h']:8d}")
    print(f"{'Hours charging a frozen battery':38s}{f['frozen_charge_h']:8d}{s['frozen_charge_h']:8d}")
    # day by day
    print("\nDay by day (router-off hours / lamp hours):")
    n = len(inputs)
    labels = inputs["label"] if "label" in inputs else [str(t)[:10] for t in inputs.index]
    labels = list(labels)
    for d in range(0, n, 24):
        sl = slice(d, min(n, d + 24))
        sun = float(np.sum(np.asarray(inputs["pv"])[sl]))
        fc = float(np.asarray(inputs["fc24"])[d])
        cells = []
        for c in ["simple", "smart"]:
            r = out[c]
            off = sum(not x for x in r["router"][sl])
            lamp = sum(r["lamp"][sl])
            cells.append(f"{c} {off:2d} off / {lamp} lamp")
        print(f"  {labels[d][:6]:8s} sun {sun:4.0f} Wh (AI said {fc:4.0f})   " + "   ".join(cells))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("root", nargs="?", default=".")
    ap.add_argument("--start", help="local start date, e.g. 2022-12-01 (default: the web simulator's period)")
    ap.add_argument("--days", type=int, default=14)
    ap.add_argument("--box", type=float, default=10.0, help="battery box warming in degC (0 = outside)")
    ap.add_argument("--battery-wh", type=float, default=240.0)
    ap.add_argument("--router-w", type=float, default=3.0)
    ap.add_argument("--lamp-w", type=float, default=10.0)
    a = ap.parse_args(argv)
    house = House(battery_wh=a.battery_wh, router_w=a.router_w, lamp_w=a.lamp_w, box_warming_c=a.box)
    if a.start:
        check_locked(a.start, a.days)
        inputs, tables = load_inputs(a.root, a.start, a.days), BatteryTables()
        inputs["label"] = [t.strftime("%d %b %H:%M") for t in inputs.index]
        print(f"Replay {a.start} for {a.days} days (inputs computed from the data and the trained models)")
    else:
        inputs, tables = load_web_inputs(a.root)
        print("Replay 16-29 November 2022 (the same inputs as the web simulator)")
    out = compare(inputs, house, tables)
    print_report(inputs, out, house)
    return out


def check_locked(start, days):
    """Training 2015-2021 (allowed, with a note), validation 2022 (fair check),
    test 2023-2024 (locked: refused until the final evaluation)."""
    t0 = pd.Timestamp(start)
    t1 = t0 + pd.Timedelta(days=days)
    if t1.year >= 2023 or t0.year >= 2023:
        sys.exit("2023-2024 are locked test years (used only in the final evaluation). Choose a date up to 2022.")
    if t0.year < 2015:
        sys.exit("The cleaned data starts in 2015.")
    if t0.year <= 2021:
        print("Note: this date is in the training years (2015-2021). The model has already seen it, "
              "so the forecast looks better than its real accuracy. Use 2022 for a fair check.")


if __name__ == "__main__":
    main(sys.argv[1:])
