"""95 % confidence intervals for the forecast improvement on the validation year 2022.

The RMSE of each model is computed on the same validation hours as train_forecast.py. To see how
much the improvement could change by chance, whole weeks are resampled with replacement
(block bootstrap, 10,000 draws), because errors within one week are not independent.

Skill of model A over model B = 1 - RMSE(A) / RMSE(B), in %.
Compared: LightGBM against clear-sky persistence, climatology and ridge regression,
for the whole year and for winter (November-March). The 2023-2024 test years are not used.

Usage: python src/forecast_ci.py .
"""
import sys
from pathlib import Path

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from features import CS_MIN, LOCAL_TZ, build_dataset  # noqa: E402
from train_forecast import FEATURES  # noqa: E402

SEED, N_BOOT = 42, 10000
WINTER_MONTHS = [11, 12, 1, 2, 3]
PAIRS = [("lgb", "csp"), ("lgb", "clim"), ("lgb", "ridge")]


def validation_set(root):
    """Feature rows issued and targeted in 2022 (daylight hours only), as in train_forecast.py."""
    clean = pd.read_csv(root / "data/clean/naryn_hourly_clean.csv", index_col="time_utc", parse_dates=True)
    clean = clean["2021-12-20":"2022-12-31 18:00"]          # a few December 2021 days give the 2022 lags
    clim = pd.read_csv(root / "models/climatology_kt.csv", index_col=[0, 1]).iloc[:, 0]
    ds = build_dataset(pd.DataFrame({"ghi": clean.nasa_ghi, "t2m": clean.t2m_site,
                                     "snow": clean.snow_on_ground.astype(int)}), clim)
    issue_year = ds.index.tz_convert(LOCAL_TZ).year
    target_year = pd.DatetimeIndex(ds.target_time).tz_convert(LOCAL_TZ).year
    keep = (ds.cs_target > CS_MIN) & ds.kt_target.notna() & (issue_year == 2022) & (target_year == 2022)
    return ds[keep]


def predictions(root, v):
    """Clear-sky index predicted by each model for the validation rows."""
    return {
        "lgb": lgb.Booster(model_file=str(root / "models/lightgbm.txt")).predict(v[FEATURES]),
        "ridge": joblib.load(root / "models/ridge.joblib").predict(v[FEATURES]),
        "csp": v.kt_mean3.fillna(v.clim_kt_target).to_numpy(),
        "clim": v.clim_kt_target.to_numpy(),
    }


def main(root="."):
    root = Path(root)
    v = validation_set(root)
    pred = predictions(root, v)
    week = ((v.index.tz_convert(LOCAL_TZ).dayofyear - 1) // 7).to_numpy()
    month = pd.DatetimeIndex(v.target_time).tz_convert(LOCAL_TZ).month
    rng = np.random.default_rng(SEED)

    for period, mask in [("all", np.ones(len(v), bool)), ("winter", month.isin(WINTER_MONTHS))]:
        # squared error in W/m2 for every row and model
        sq_err = {m: (np.clip(p, 0, 1.5) * v.cs_target.to_numpy() - v.ghi_target.to_numpy()) ** 2
                  for m, p in pred.items()}
        weeks = np.unique(week[mask])
        week_sum = {m: np.array([e[mask & (week == w)].sum() for w in weeks]) for m, e in sq_err.items()}
        week_n = np.array([(mask & (week == w)).sum() for w in weeks])
        draws = rng.integers(0, len(weeks), (N_BOOT, len(weeks)))

        def rmse(m):
            return np.sqrt(week_sum[m].sum() / week_n.sum())

        def boot_rmse(m):
            return np.sqrt(week_sum[m][draws].sum(1) / week_n[draws].sum(1))

        print(f"{period}: {int(mask.sum())} hours, RMSE (W/m2):",
              {m: round(float(rmse(m)), 1) for m in pred})
        for a, b in PAIRS:
            skill = 100 * (1 - rmse(a) / rmse(b))
            low, high = np.percentile(100 * (1 - boot_rmse(a) / boot_rmse(b)), [2.5, 97.5])
            print(f"  {a} vs {b}: skill {skill:.1f} %  [95 % CI {low:.1f} to {high:.1f}]")


if __name__ == "__main__":
    main(*sys.argv[1:])
