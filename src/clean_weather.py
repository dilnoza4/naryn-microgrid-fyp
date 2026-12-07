"""Clean and merge the hourly weather data for Naryn (2015-2024).

Inputs (data/raw):
  nasa_power/  NASA POWER hourly, cell 41.43N 75.99E (primary forecast/replay source)
  era5_land/   ERA5-Land via Open-Meteo: 2 m temperature, snow depth (~9 km grid, 2045 m)
  era5/        ERA5 via Open-Meteo: radiation, cloud, snowfall, precipitation, wind (~25 km)

Output (data/clean):
  naryn_hourly_clean.csv   one row per UTC hour, 2015-01-01 00:00 .. 2024-12-31 23:00
  weather_cleaning_report.txt

Usage: python clean_weather.py <project_root>
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

LOCAL_TZ = "Asia/Bishkek"  # UTC+6, no DST
MAX_INTERP_GAP_H = 3        # interpolate only short gaps; longer gaps stay NaN and are flagged


def load_nasa(raw):
    frames = []
    for f in sorted((raw / "nasa_power").glob("*.csv")):
        lines = f.read_text().splitlines()
        start = lines.index("-END HEADER-") + 1
        frames.append(pd.read_csv(f, skiprows=start))
    d = pd.concat(frames, ignore_index=True)
    d["time_utc"] = pd.to_datetime(
        dict(year=d.YEAR, month=d.MO, day=d.DY, hour=d.HR), utc=True)
    d = d.drop(columns=["YEAR", "MO", "DY", "HR"]).replace(-999.0, np.nan)
    d = d.rename(columns={
        "ALLSKY_SFC_SW_DWN": "nasa_ghi", "CLRSKY_SFC_SW_DWN": "nasa_ghi_clearsky",
        "ALLSKY_SFC_SW_DNI": "nasa_dni", "ALLSKY_SFC_SW_DIFF": "nasa_dhi",
        "ALLSKY_KT": "nasa_kt", "T2M": "nasa_t2m", "RH2M": "nasa_rh2m",
        "WS10M": "nasa_ws10m", "PRECTOTCORR": "nasa_precip_mm", "PS": "nasa_ps_kpa"})
    return d


def load_openmeteo(folder, prefix, rename):
    frames = [pd.read_csv(f, skiprows=3) for f in sorted(folder.glob("*.csv"))]
    d = pd.concat(frames, ignore_index=True)
    d["time_utc"] = pd.to_datetime(d["time"], utc=True)
    d = d.drop(columns=["time"])
    d = d.rename(columns=lambda c: prefix + rename.get(c.split(" (")[0], c.split(" (")[0]))
    return d.rename(columns={prefix + "time_utc": "time_utc"})


def dedupe_and_reindex(d, name, report):
    n_dup = d.duplicated("time_utc").sum()
    d = d.drop_duplicates("time_utc").set_index("time_utc").sort_index()
    full = pd.date_range("2015-01-01", "2024-12-31 23:00", freq="h", tz="UTC")
    missing = len(full.difference(d.index))
    d = d.reindex(full)
    report.append(f"{name}: {n_dup} duplicate timestamps removed, {missing} missing hours added")
    return d


def best_lag(a, b, max_lag=3):
    """Lag (hours) of b that best matches a, by correlation of daytime values."""
    scores = {k: a.corr(b.shift(k)) for k in range(-max_lag, max_lag + 1)}
    return max(scores, key=scores.get), scores


def load_station(raw):
    """Naryn WMO 36974 (41.43N 76.00E, 2039 m, in Naryn town): temperature and daily snow depth.
    Meteostat observation-only files (no model gap-filling). The station reports every 3 h UTC."""
    names = "date hour temp dwpt rhum prcp snow wdir wspd wpgt pres tsun coco".split()
    h = pd.read_csv(raw / "station_naryn" / "hourly_obs_36974.csv.gz", header=None, names=names)
    h.index = (pd.to_datetime(h.date) + pd.to_timedelta(h.hour, "h")).dt.tz_localize("UTC")
    h = h.loc["2015":"2024"]
    temp = h.temp.where(h.index.hour % 3 == 0)
    names = "date tavg tmin tmax prcp snow wdir wspd wpgt pres tsun".split()
    dd = pd.read_csv(raw / "station_naryn" / "daily_obs_36974.csv.gz", header=None, names=names,
                     parse_dates=["date"]).set_index("date").loc["2015":"2024"]
    snow_cm = dd.snow / 10.0  # mm -> cm
    return temp.rename("station_t2m"), snow_cm


def correct_temperature(df, rep):
    """ERA5-Land misses Naryn's valley cold pools (too warm on winter nights). Fit a mean bias
    per (month, UTC hour) against station observations on TRAIN years only, smooth it over
    hours, and apply it to ERA5-Land to get a complete hourly site temperature."""
    obs = df[["station_t2m", "era5l_t2m"]].dropna()
    train = obs[obs.index.year <= 2021]
    bias = (train.era5l_t2m - train.station_t2m).groupby(
        [train.index.month, train.index.hour]).mean().unstack()          # 12 x 8 (3-hourly)
    hours = np.arange(24)
    table = pd.DataFrame(index=bias.index, columns=hours, dtype=float)
    for m in bias.index:  # circular linear interpolation 3-hourly -> hourly
        x = np.r_[bias.columns.values, bias.columns.values[0] + 24]
        y = np.r_[bias.loc[m].values, bias.loc[m].values[0]]
        table.loc[m] = np.interp(hours, x, y)
    b = table.stack()
    key = pd.MultiIndex.from_arrays([df.index.month, df.index.hour])
    df["t2m_site"] = df.era5l_t2m - b.reindex(key).values

    rep.append("\nSite temperature (t2m_site) = ERA5-Land minus month x hour bias vs Naryn station,"
               " fitted on 2015-2021 synoptic observations only.")
    for name, yrs in [("train 2015-21", obs.index.year <= 2021), ("val 2022", obs.index.year == 2022),
                      ("test 2023-24", obs.index.year >= 2023)]:
        o = df.loc[obs.index[yrs]]
        w = o.index.month.isin([12, 1, 2])
        line = f"  {name}: MAE vs station  "
        for c in ["nasa_t2m", "era5l_t2m", "t2m_site"]:
            e = o[c] - o.station_t2m
            line += f"{c} {e.abs().mean():.2f} (winter bias {e[w].mean():+.2f})  "
        rep.append(line)


def scale_snow(df, snow_cm, rep):
    """ERA5-Land overestimates snow depth at Naryn. The station reports depth only on days
    with snow (never 0), so absence cannot be validated; depth is rescaled by the median
    station/ERA5-Land ratio fitted on train years."""
    e5 = (df.era5l_snow_depth_m * 100).tz_convert(LOCAL_TZ).resample("D").mean()
    e5.index = e5.index.tz_localize(None)
    j = pd.concat([e5.rename("e5"), snow_cm.rename("st")], axis=1).dropna()
    j = j[j.e5 > 0]
    tr, te = j[j.index.year <= 2021], j[j.index.year >= 2023]
    ratio = float((tr.st / tr.e5).median())
    df["snow_depth_site_cm"] = df.era5l_snow_depth_m * 100 * ratio
    rep.append(f"\nSnow: station reports depth on {len(snow_cm.dropna())} days (only days with snow, "
               f"never 0). ERA5-Land/station depth ratio {1 / ratio:.2f} -> ERA5-Land scaled by "
               f"{ratio:.3f} (fitted 2015-2021).")
    rep.append(f"  test 2023-24 depth MAE on station days: raw {(te.e5 - te.st).abs().mean():.1f} cm, "
               f"scaled {(te.e5 * ratio - te.st).abs().mean():.1f} cm")
    days = (df.snow_depth_site_cm.resample("D").mean() > 1).groupby(lambda t: t.year).sum()
    st_days = snow_cm.dropna().groupby(snow_cm.dropna().index.year).size()
    rep.append("  snow days/yr (scaled depth > 1 cm) vs station-reported: "
               + ", ".join(f"{y}: {days.get(y, 0)}/{st_days.get(y, 0)}" for y in range(2015, 2025)))


def main(root):
    root = Path(root)
    raw, out = root / "data" / "raw", root / "data" / "clean"
    out.mkdir(parents=True, exist_ok=True)
    rep = []

    nasa = dedupe_and_reindex(load_nasa(raw), "NASA POWER", rep)
    e5l = dedupe_and_reindex(load_openmeteo(raw / "era5_land", "era5l_", {
        "temperature_2m": "t2m", "snow_depth": "snow_depth_m"}), "ERA5-Land", rep)
    e5l = e5l[["era5l_t2m", "era5l_snow_depth_m"]]  # other columns are empty on Open-Meteo
    e5 = dedupe_and_reindex(load_openmeteo(raw / "era5", "era5_", {
        "shortwave_radiation": "ghi", "direct_radiation": "bhi", "diffuse_radiation": "dhi",
        "temperature_2m": "t2m", "snowfall": "snowfall_cm", "precipitation": "precip_mm",
        "cloud_cover": "cloud_pct", "wind_speed_10m": "ws10m"}), "ERA5", rep)
    e5 = e5.drop(columns=["era5_snow_depth"], errors="ignore")
    e5["era5_ws10m"] = e5["era5_ws10m"] / 3.6  # km/h -> m/s
    # Open-Meteo stores radiation and precipitation as the mean/sum over the PRECEDING hour
    # (label = end of interval); NASA POWER labels the start of the hour. Shift by -1 h so
    # both describe the same interval (checked below with a lag-correlation test).
    accum = ["era5_ghi", "era5_bhi", "era5_dhi", "era5_snowfall_cm", "era5_precip_mm"]
    e5[accum] = e5[accum].shift(-1)
    rep.append("ERA5 radiation/precip shifted -1 h (end-of-hour -> start-of-hour label); "
               "last hour of 2024 becomes NaN")

    df = nasa.join(e5l).join(e5)

    # --- physical range checks: out-of-range values -> NaN -------------------
    bounds = {
        "nasa_ghi": (0, 1400), "nasa_ghi_clearsky": (0, 1400), "nasa_dni": (0, 1400),
        "nasa_dhi": (0, 1000), "nasa_kt": (0, 1), "nasa_t2m": (-50, 45),
        "nasa_rh2m": (0, 100), "nasa_ws10m": (0, 60), "nasa_precip_mm": (0, 100),
        "era5l_t2m": (-50, 45), "era5l_snow_depth_m": (0, 10),
        "era5_ghi": (0, 1400), "era5_t2m": (-50, 45), "era5_cloud_pct": (0, 100),
    }
    rep.append("\nOut-of-range values set to NaN:")
    for c, (lo, hi) in bounds.items():
        bad = ((df[c] < lo) | (df[c] > hi)).sum()
        df.loc[(df[c] < lo) | (df[c] > hi), c] = np.nan
        rep.append(f"  {c}: {bad}")

    # All-sky GHI should not exceed clear-sky by much (cloud enhancement allowed to 1.2x).
    over = (df.nasa_ghi > 1.2 * df.nasa_ghi_clearsky + 20).sum()
    rep.append(f"  nasa_ghi > 1.2*clear-sky+20 (kept, flagged): {over}")
    df["flag_ghi_above_clearsky"] = df.nasa_ghi > 1.2 * df.nasa_ghi_clearsky + 20

    # --- night handling -------------------------------------------------------
    night = df.nasa_ghi_clearsky.fillna(0) <= 0
    df["is_day"] = ~night
    for c in ["nasa_ghi", "nasa_dni", "nasa_dhi"]:
        df.loc[night & df[c].isna(), c] = 0.0
    df.loc[night, "nasa_kt"] = np.nan  # clearness index is undefined at night (was -999)

    # --- gap filling ----------------------------------------------------------
    rep.append(f"\nMissing values before gap filling (max {MAX_INTERP_GAP_H} h interpolated):")
    # nasa_kt is NaN at night by definition, so it is neither interpolated nor counted as missing.
    rep.append(f"  nasa_kt NaN during daytime (left as NaN): {int(df.nasa_kt[~night].isna().sum())}")
    value_cols = [c for c in df.columns if not c.startswith(("flag_", "is_")) and c != "nasa_kt"]
    for c in value_cols:
        n0 = df[c].isna().sum()
        df[c] = df[c].interpolate(limit=MAX_INTERP_GAP_H, limit_area="inside")
        rep.append(f"  {c}: {n0} -> {df[c].isna().sum()}")
    df["flag_any_missing"] = df[value_cols].isna().any(axis=1)

    # --- consistency checks between sources ----------------------------------
    day = df.is_day
    lag, scores = best_lag(df.nasa_ghi[day], df.era5_ghi[day])
    rep.append("\nGHI timestamp alignment, corr(NASA, ERA5 shifted by k h): "
               + ", ".join(f"{k}:{v:.3f}" for k, v in scores.items()) + f"  -> best k={lag}")
    rep.append(f"GHI daily-sum correlation NASA vs ERA5: "
               f"{df.nasa_ghi.resample('D').sum().corr(df.era5_ghi.resample('D').sum()):.3f}")
    for c in ["era5l_t2m", "era5_t2m"]:
        diff = (df.nasa_t2m - df[c])
        rep.append(f"Temperature NASA - {c}: mean {diff.mean():+.2f} C, "
                   f"MAE {diff.abs().mean():.2f} C, corr {df.nasa_t2m.corr(df[c]):.3f}")
    rep.append("Note: NASA POWER's MERRA-2 cell averages ~2987 m, the site and ERA5-Land "
               "cell are ~2045 m, so NASA temperatures are expected to read colder.")

    # --- derived columns used by the forecast and battery models -------------
    df["clearsky_index"] = (df.nasa_ghi / df.nasa_ghi_clearsky).where(df.nasa_ghi_clearsky > 20)
    df["clearsky_index"] = df["clearsky_index"].clip(0, 1.5)
    station_t, station_snow = load_station(raw)
    df = df.join(station_t)
    correct_temperature(df, rep)
    scale_snow(df, station_snow, rep)
    df["snow_on_ground"] = df.snow_depth_site_cm > 1.0
    local = df.index.tz_convert(LOCAL_TZ)
    df.insert(0, "time_local", local.strftime("%Y-%m-%d %H:%M"))
    df["year"], df["month"], df["hour_local"] = local.year, local.month, local.hour
    df["split"] = np.select([df.year <= 2021, df.year == 2022], ["train", "val"], "test")

    df.index.name = "time_utc"
    df.round(4).to_csv(out / "naryn_hourly_clean.csv")

    rep.append(f"\nRows: {len(df)}  ({df.index.min()} .. {df.index.max()})")
    rep.append("Split counts: " + df.split.value_counts().sort_index().to_dict().__str__())
    rep.append(f"Rows with any remaining NaN: {int(df.flag_any_missing.sum())}")
    (out / "weather_cleaning_report.txt").write_text("\n".join(rep) + "\n")
    print("\n".join(rep))


if __name__ == "__main__":
    main(sys.argv[1])
