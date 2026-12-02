"""Train and validate the first 24-hour solar forecasters (FYP I, Milestone 2).

Models (all predict the clear-sky index kt for hours t+1..t+24; GHI = kt * clear-sky):
  persistence           GHI(t+h) = GHI(t+h-24)
  clear-sky persistence kt(t+h) = mean kt of the last 3 daylight hours
  climatology           kt(t+h) = 2015-2021 mean kt for that month and hour
  ridge                 linear model on the shared features
  lightgbm              gradient-boosted trees, point forecast (L2)
  lightgbm_q20          gradient-boosted trees, 20 % lower quantile (cautious forecast)

Data: train 2015-2021, validation 2022. The 2023-2024 test years are NOT touched here,
as stated in the proposal (they are used once, for the final evaluation).

Usage: python train_forecast.py <project_root>
"""
import json
import sys
import time
from pathlib import Path

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).parent))
from features import CS_MIN, LOCAL_TZ, build_dataset, climatology  # noqa: E402

TRAIN_YEARS, VAL_YEARS = range(2015, 2022), [2022]
FEATURES = ["h", "issue_hour", "target_hour", "doy_sin", "doy_cos", "cs_target", "elev_target",
            "clim_kt_target", "kt_lag24_target", "kt_last", "kt_mean3", "kt_mean6",
            "hours_since_sun", "kt_day24", "kt_day48", "sun_count24", "kt_std24",
            "t2m", "t2m_d3", "t2m_d24", "t2m_max24", "snow"]
Q_LOW = 0.2


def metrics(obs, pred):
    e = pred - obs
    rmse = float(np.sqrt(np.mean(e ** 2)))
    return {"MAE": float(np.mean(np.abs(e))), "RMSE": rmse, "nRMSE_%": 100 * rmse / float(obs.mean()),
            "bias": float(e.mean())}


def main(root):
    root = Path(root)
    out_m, out_r = root / "models", root / "results"
    out_m.mkdir(exist_ok=True)
    out_r.mkdir(exist_ok=True)

    raw = pd.read_csv(root / "data" / "clean" / "naryn_hourly_clean.csv",
                      index_col="time_utc", parse_dates=True)
    df = pd.DataFrame({"ghi": raw.nasa_ghi, "t2m": raw.t2m_site,
                       "snow": raw.snow_on_ground.astype(int)})
    clim = climatology(df, TRAIN_YEARS)
    clim.to_csv(out_m / "climatology_kt.csv")

    t0 = time.time()
    ds = build_dataset(df, clim)
    issue_year = ds.index.tz_convert(LOCAL_TZ).year
    target_year = pd.DatetimeIndex(ds.target_time).tz_convert(LOCAL_TZ).year
    day = (ds.cs_target > CS_MIN) & ds.kt_target.notna()
    tr = ds[day & issue_year.isin(TRAIN_YEARS) & target_year.isin(TRAIN_YEARS)]
    va = ds[day & issue_year.isin(VAL_YEARS) & target_year.isin(VAL_YEARS)]
    print(f"dataset built in {time.time() - t0:.0f}s: train {len(tr):,} rows, val {len(va):,} rows")

    Xtr, ytr, Xva, yva = tr[FEATURES], tr.kt_target, va[FEATURES], va.kt_target
    preds_kt = {
        "persistence": (va.ghi_lag24_target / va.cs_target).fillna(va.clim_kt_target),
        "clearsky_persistence": va.kt_mean3.fillna(va.clim_kt_target),
        "climatology": va.clim_kt_target,
    }

    # Ridge: choose alpha by leave-one-year-out CV inside the training years
    yrs = tr.index.tz_convert(LOCAL_TZ).year
    best = None
    for a in [0.01, 0.1, 1, 10, 100, 1000]:
        errs = []
        for y in TRAIN_YEARS:
            f = yrs == y
            m = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), Ridge(alpha=a))
            m.fit(Xtr[~f], ytr[~f])
            errs.append(np.mean((m.predict(Xtr[f]) - ytr[f]) ** 2))
        if best is None or np.mean(errs) < best[0]:
            best = (np.mean(errs), a)
    ridge = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), Ridge(alpha=best[1]))
    ridge.fit(Xtr, ytr)
    preds_kt["ridge"] = pd.Series(ridge.predict(Xva), index=va.index)
    joblib.dump(ridge, out_m / "ridge.joblib")
    print(f"ridge alpha={best[1]}")

    params = dict(learning_rate=0.05, num_leaves=31, min_data_in_leaf=200, feature_fraction=0.8,
                  bagging_fraction=0.8, bagging_freq=1, lambda_l2=1.0, verbose=-1, seed=42,
                  num_threads=4)
    # Number of trees is chosen by leave-one-year-out CV inside 2015-2021, so the 2022
    # validation year is never used for fitting or early stopping.
    tr_year = tr.index.tz_convert(LOCAL_TZ).year
    info = {}
    for name, extra in [("lightgbm", {"objective": "regression"}),
                        ("lightgbm_q20", {"objective": "quantile", "alpha": Q_LOW})]:
        t0 = time.time()
        its = []
        for y in TRAIN_YEARS:
            f = tr_year == y
            b = lgb.train({**params, **extra}, lgb.Dataset(Xtr[~f], ytr[~f]),
                          num_boost_round=3000, valid_sets=[lgb.Dataset(Xtr[f], ytr[f])],
                          callbacks=[lgb.early_stopping(100, verbose=False)])
            its.append(b.best_iteration)
        n_trees = int(np.median(its))
        b = lgb.train({**params, **extra}, lgb.Dataset(Xtr, ytr), num_boost_round=n_trees)
        b.save_model(str(out_m / f"{name}.txt"))
        preds_kt[name] = pd.Series(b.predict(Xva), index=va.index)
        info[name] = {"trees": n_trees, "cv_trees_per_year": its,
                      "train_s": round(time.time() - t0, 1),
                      "size_kb": round((out_m / f"{name}.txt").stat().st_size / 1024, 1)}
        print(name, info[name])
        if name == "lightgbm":
            imp = pd.Series(b.feature_importance("gain"), index=FEATURES).sort_values(ascending=False)
            (imp / imp.sum()).round(4).to_csv(out_r / "lightgbm_feature_importance.csv")

    # ---- evaluation on 2022 (daytime target hours) ----
    obs = va.ghi_target
    winter = pd.DatetimeIndex(va.target_time).tz_convert(LOCAL_TZ).month.isin([11, 12, 1, 2, 3])
    rows = []
    for name, k in preds_kt.items():
        ghi = k.clip(0, 1.5) * va.cs_target
        for period, mask in [("all", np.ones(len(va), bool)), ("winter Nov-Mar", winter)]:
            rows.append({"model": name, "period": period, **metrics(obs[mask], ghi[mask])})
    res = pd.DataFrame(rows)
    for period in res.period.unique():
        ref = res[(res.period == period) & (res.model == "clearsky_persistence")].RMSE.iloc[0]
        res.loc[res.period == period, "skill_vs_csp_%"] = 100 * (1 - res.RMSE / ref)
    res = res.round(2)
    res.to_csv(out_r / "forecast_validation_2022.csv", index=False)

    # by horizon (LightGBM vs clear-sky persistence)
    hz = []
    for h in range(1, 25):
        m = (va.h == h).to_numpy()
        r = {"h": h}
        for name in ["clearsky_persistence", "persistence", "ridge", "lightgbm"]:
            g = preds_kt[name].clip(0, 1.5) * va.cs_target
            r[name] = round(float(np.sqrt(np.mean((g[m] - obs[m]) ** 2))), 1)
        hz.append(r)
    hz = pd.DataFrame(hz)
    hz.to_csv(out_r / "rmse_by_horizon_2022.csv", index=False)

    # lower quantile: share of hours where actual >= forecast (target ~80 %)
    q = preds_kt["lightgbm_q20"].clip(0, 1.5) * va.cs_target
    cov = float((obs >= q).mean())
    cov_w = float((obs[winter] >= q[winter]).mean())

    # next-24 h energy per issue time (what the dispatch actually uses)
    e = pd.DataFrame({"obs": obs, "lgb": preds_kt["lightgbm"].clip(0, 1.5) * va.cs_target,
                      "csp": preds_kt["clearsky_persistence"].clip(0, 1.5) * va.cs_target,
                      "q20": q}).groupby(level=0).sum() / 1000
    e_rmse = {c: round(float(np.sqrt(np.mean((e[c] - e.obs) ** 2))), 3) for c in ["lgb", "csp", "q20"]}

    summary = {"train_rows": len(tr), "val_rows": len(va), "ridge_alpha": best[1], **info,
               "q20_coverage_all": round(cov, 3), "q20_coverage_winter": round(cov_w, 3),
               "next24h_energy_RMSE_kWh_m2": e_rmse,
               "mean_next24h_energy_kWh_m2": round(float(e.obs.mean()), 3)}
    (out_r / "forecast_summary.json").write_text(json.dumps(summary, indent=1))
    print(res.to_string(index=False))
    print(hz.to_string(index=False))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main(sys.argv[1])
