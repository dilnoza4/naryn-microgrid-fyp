"""Fit the temperature-dependent battery model and validate it on a held-out temperature.

  capacity ratio  r(T) = C(T) / C(25 C)           quadratic in T (also linear tested)
  resistance      R(T) = R25 * exp(B (1/T_K - 1/298.15))   Arrhenius, for R0 and R10
  SOC shape       g(SOC) = R(SOC) / R(20-80 %)    averaged over temperatures
  OCV(SOC)        rested voltage before pulses, averaged over temperatures

Validation (proposal RQ2/O4): fit on 25, 10, 0, -20 C and predict -10 C; compare with a
model that ignores temperature. Success = capacity error below 5 %.
The final model is refitted on all five temperatures and written to models/battery_model.json.

Usage: python fit_battery.py <project_root>
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HOLDOUT = -10.0
TREF_K = 298.15


def fit_capacity(t, r, deg):
    # force r(25) = 1 by fitting r - 1 on (T - 25) without intercept
    x = np.asarray(t) - 25.0
    X = np.column_stack([x ** k for k in range(1, deg + 1)])
    coef, *_ = np.linalg.lstsq(X, np.asarray(r) - 1.0, rcond=None)
    return coef


def eval_capacity(coef, t):
    x = np.asarray(t, float) - 25.0
    return 1.0 + sum(c * x ** (k + 1) for k, c in enumerate(coef))


def fit_arrhenius(t, r):
    tk = np.asarray(t) + 273.15
    X = np.column_stack([np.ones_like(tk), 1 / tk - 1 / TREF_K])
    (a, b), *_ = np.linalg.lstsq(X, np.log(np.asarray(r)), rcond=None)
    return float(np.exp(a)), float(b)


def eval_arrhenius(r25, b, t):
    return r25 * np.exp(b * (1 / (np.asarray(t, float) + 273.15) - 1 / TREF_K))


def main(root):
    root = Path(root)
    res_dir = root / "results"
    cap = pd.read_csv(res_dir / "battery_capacity.csv")
    resist = pd.read_csv(res_dir / "battery_resistance.csv")
    pul = pd.read_csv(res_dir / "battery_pulses.csv")
    rep, rows = [], []

    cap["T"] = cap.batt_temp_during_discharge
    c25 = cap.loc[cap.temp_setpoint_c == 25]
    for col in ["capacity_ah", "capacity_aged_corrected_ah"]:
        cap[col + "_ratio"] = cap[col] / float(c25[col].iloc[0])
    resist["T"] = resist.batt_temp

    # ---------- held-out temperature validation ----------
    trn, tst = cap[cap.temp_setpoint_c != HOLDOUT], cap[cap.temp_setpoint_c == HOLDOUT]
    for col, label in [("capacity_ah", "raw (ageing included)"),
                       ("capacity_aged_corrected_ah", "ageing-corrected")]:
        y = float(tst[col].iloc[0])
        c25v = float(c25[col].iloc[0])
        preds = {"ignore temperature": c25v}
        for deg, name in [(1, "linear"), (2, "quadratic")]:
            coef = fit_capacity(trn["T"], trn[col + "_ratio"], deg)
            preds[name] = c25v * float(eval_capacity(coef, tst["T"].iloc[0]))
        for name, pv in preds.items():
            rows.append(dict(quantity=f"capacity {label}", model=name, measured=round(y, 4),
                             predicted=round(pv, 4), error_pct=round(100 * (pv - y) / y, 2)))

    rtr, rts = resist[resist.temp_setpoint_c != HOLDOUT], resist[resist.temp_setpoint_c == HOLDOUT]
    for col in ["r0_mohm", "r10_mohm"]:
        y = float(rts[col].iloc[0])
        r25, b = fit_arrhenius(rtr["T"], rtr[col])
        for name, pv in [("ignore temperature", float(rtr.loc[rtr.temp_setpoint_c == 25, col].iloc[0])),
                         ("Arrhenius", float(eval_arrhenius(r25, b, rts["T"].iloc[0])))]:
            rows.append(dict(quantity=col, model=name, measured=y, predicted=round(pv, 2),
                             error_pct=round(100 * (pv - y) / y, 2)))
    val = pd.DataFrame(rows)
    val.to_csv(res_dir / "battery_validation_holdout_m10C.csv", index=False)
    rep.append(f"Held-out temperature {HOLDOUT} C (model fitted on the other four):")
    rep.append(val.to_string(index=False))

    # ---------- final fit on all temperatures ----------
    cap_coef = {col: fit_capacity(cap["T"], cap[col + "_ratio"], 2).tolist()
                for col in ["capacity_ah", "capacity_aged_corrected_ah"]}
    arr = {col: fit_arrhenius(resist["T"], resist[col]) for col in ["r0_mohm", "r10_mohm"]}

    pul["soc_bin"] = (pul.soc * 10).round() / 10
    one = pul[pul.c_rate == 1].copy()
    mid = one[one.soc_bin.between(0.2, 0.8)].groupby("temp_setpoint_c").r10_ohm.mean()
    one["g"] = one.r10_ohm / one.temp_setpoint_c.map(mid)
    g = one.groupby("soc_bin").g.mean().reindex(np.round(np.arange(0, 1.01, 0.1), 1))
    g = g.interpolate(limit_direction="both")
    ocv = pd.read_csv(res_dir / "battery_ocv.csv", index_col=0).mean(axis=1)
    ocv = ocv.reindex(np.round(np.arange(0, 1.01, 0.1), 1)).interpolate(limit_direction="both")

    model = {
        "source": "Panasonic 18650PF (Kollmeyer 2018), HPPC tests; fitted by src/fit_battery.py",
        "cell": {"c_nom_ah": 2.9, "v_max": 4.2, "v_min": 2.5,
                 "c25_measured_ah": float(c25.capacity_ah.iloc[0])},
        # coldest/warmest battery temperatures at which pulses were measured (-20 / +26 C)
        "tested_range_c": [round(float(resist["T"].min()), 1), round(float(resist["T"].max()), 1)],
        "capacity_ratio_quadratic_coef": {
            "conservative_raw": cap_coef["capacity_ah"],
            "ageing_corrected": cap_coef["capacity_aged_corrected_ah"]},
        "resistance_arrhenius": {k: {"r25_mohm": v[0], "B_kelvin": v[1]} for k, v in arr.items()},
        "resistance_soc_factor": {f"{k:.1f}": round(float(v), 4) for k, v in g.items()},
        "ocv_v": {f"{k:.1f}": round(float(v), 4) for k, v in ocv.items()},
        "rules": {
            "below_tested_range": "use the -20 C values times safety_factor (no extrapolation)",
            "safety_factor": 0.8,
            "above_25C": "hold the 25 C values",
            "charge_min_temp_c": 0.0,
            "charge_derate_below_c": 10.0, "charge_derate_factor": 0.5,
            "i_dis_max_c": 3.4, "i_ch_max_c": 0.5,
            "note": "charge temperature and current limits are placeholders: set them from the "
                    "testbed battery's datasheet",
        },
    }
    out = root / "models" / "battery_model.json"
    out.write_text(json.dumps(model, indent=1))

    rep.append("\nFinal fit (all temperatures):")
    for k, v in cap_coef.items():
        rep.append(f"  capacity ratio {k}: r(T) = 1 + {v[0]:.5f}(T-25) + {v[1]:.7f}(T-25)^2")
    for k, (r25, b) in arr.items():
        rep.append(f"  {k}: R(T) = {r25:.2f} * exp({b:.0f} (1/T_K - 1/298.15))")
    rep.append("  fit residuals (capacity ratio, raw): " + ", ".join(
        f"{t:.0f}C {100 * (eval_capacity(cap_coef['capacity_ah'], t) - r):+.2f}%"
        for t, r in zip(cap["T"], cap["capacity_ah_ratio"])))
    rep.append("  fit residuals (R10): " + ", ".join(
        f"{t:.0f}C {100 * (eval_arrhenius(*arr['r10_mohm'], t) / r - 1):+.1f}%"
        for t, r in zip(resist["T"], resist["r10_mohm"])))
    rep.append(f"\nModel written to {out.relative_to(root)}")
    (res_dir / "battery_fit_report.txt").write_text("\n".join(rep) + "\n")
    print("\n".join(rep))


if __name__ == "__main__":
    main(sys.argv[1])
