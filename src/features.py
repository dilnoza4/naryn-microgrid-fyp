"""Shared feature code for the 24-hour solar forecast.

The same functions are meant to run on historical data (NASA POWER + site temperature)
and later on live testbed readings on the Raspberry Pi. Everything here uses only
information available at the issue time t, plus the sun position (computable offline).

Input: an hourly DataFrame indexed by UTC hour-start with columns
    ghi        measured irradiance over the hour [W/m2]   (NASA POWER now, PV/light sensor later)
    t2m        ambient temperature [C]
    snow       snow-on-ground flag (0/1)
Output: one row per (issue time t, horizon h = 1..24) with features and the target
    kt_target = ghi(t+h) / clearsky(t+h).
"""
import numpy as np
import pandas as pd
import pvlib

LAT, LON, ALT = 41.43, 75.99, 2040
LOCAL_TZ = "Asia/Bishkek"
HORIZONS = range(1, 25)
CS_MIN = 20.0       # W/m2; below this the clear-sky index is undefined (night, sunrise/sunset)
SUN_KT = 0.6        # 'direct sun' threshold, proxy for the light-sensor count (Zubov et al., 2024)


def solar_geometry(index):
    """Clear-sky GHI and sun elevation at the middle of each hour (labels are hour-start)."""
    loc = pvlib.location.Location(LAT, LON, altitude=ALT)
    mid = index + pd.Timedelta("30min")
    cs = loc.get_clearsky(mid, model="ineichen").ghi.to_numpy()
    elev = loc.get_solarposition(mid).apparent_elevation.to_numpy()
    return pd.DataFrame({"cs": cs, "elev": elev}, index=index)


def state_features(df):
    """Features describing recent conditions at issue time t (uses data <= t only)."""
    geo = solar_geometry(df.index)
    cs = geo.cs
    kt = (df.ghi / cs).where(cs > CS_MIN).clip(0, 1.5)
    valid = kt.dropna()
    s = pd.DataFrame(index=df.index)
    s["kt_last"] = kt.ffill()
    s["kt_mean3"] = valid.rolling(3).mean().reindex(df.index).ffill()
    s["kt_mean6"] = valid.rolling(6).mean().reindex(df.index).ffill()
    s["hours_since_sun"] = df.index.to_series().where(kt.notna()).ffill().pipe(
        lambda x: (df.index.to_series() - x).dt.total_seconds() / 3600)
    e24 = df.ghi.rolling(24, min_periods=20).sum()
    c24 = cs.rolling(24, min_periods=20).sum()
    s["kt_day24"] = (e24 / c24).clip(0, 1.5)
    s["kt_day48"] = (df.ghi.rolling(48, min_periods=40).sum()
                     / cs.rolling(48, min_periods=40).sum()).clip(0, 1.5)
    s["sun_count24"] = (kt > SUN_KT).astype(float).rolling(24, min_periods=20).sum()
    s["kt_std24"] = kt.rolling(24, min_periods=1).std()
    s["t2m"] = df.t2m
    s["t2m_d3"] = df.t2m - df.t2m.shift(3)
    s["t2m_d24"] = df.t2m - df.t2m.shift(24)
    s["t2m_max24"] = df.t2m.rolling(24, min_periods=20).max()
    s["snow"] = df.snow.astype(float)
    local = df.index.tz_convert(LOCAL_TZ)
    s["issue_hour"] = local.hour
    return s, kt, geo


def build_dataset(df, clim_kt=None):
    """Stack all (issue time, horizon) pairs. clim_kt: Series indexed (month, local hour)
    with the mean clear-sky index from TRAINING years only."""
    s, kt, geo = state_features(df)
    local = df.index.tz_convert(LOCAL_TZ)
    parts = []
    for h in HORIZONS:
        tgt = pd.DataFrame(index=df.index)
        tgt["h"] = h
        tgt["cs_target"] = geo.cs.shift(-h)
        tgt["elev_target"] = geo.elev.shift(-h)
        tgt["kt_lag24_target"] = kt.shift(24 - h)        # same hour, previous day (known at t)
        tgt["ghi_lag24_target"] = df.ghi.shift(24 - h)
        th = pd.Series(local.hour, index=df.index).shift(-h)
        tm = pd.Series(local.month, index=df.index).shift(-h)
        doy = pd.Series(local.dayofyear, index=df.index).shift(-h)
        tgt["target_hour"] = th
        tgt["doy_sin"] = np.sin(2 * np.pi * doy / 365.25)
        tgt["doy_cos"] = np.cos(2 * np.pi * doy / 365.25)
        if clim_kt is not None:
            key = pd.MultiIndex.from_arrays([tm.fillna(1).astype(int), th.fillna(0).astype(int)])
            tgt["clim_kt_target"] = clim_kt.reindex(key).to_numpy()
        tgt["ghi_target"] = df.ghi.shift(-h)
        tgt["kt_target"] = kt.shift(-h)
        tgt["target_time"] = df.index.to_series().shift(-h)
        parts.append(s.join(tgt))
    out = pd.concat(parts)
    out.index.name = "issue_time"
    return out


def climatology(df, years):
    """Mean clear-sky index per (local month, local hour) over the given years."""
    geo = solar_geometry(df.index)
    kt = (df.ghi / geo.cs).where(geo.cs > CS_MIN).clip(0, 1.5)
    local = df.index.tz_convert(LOCAL_TZ)
    m = pd.Series(local.year, index=df.index).isin(years)
    return kt[m].groupby([local.month[m], local.hour[m]]).mean()
