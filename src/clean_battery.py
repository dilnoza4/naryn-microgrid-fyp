"""Convert and clean the Panasonic 18650PF lab data (Kollmeyer, 2018).

Each .mat file holds one test segment in a struct `meas` with columns
Time [s], Voltage [V], Current [A] (negative = discharge), Ah, Wh, Power [W],
Battery_Temp_degC, Chamber_Temp_degC, TimeStamp.

Cleaning per file:
  * drop rows with NaN in Time/Voltage/Current
  * sort by Time, drop duplicate timestamps
  * flag (not drop) voltages outside the cell's 2.5-4.2 V window +-0.05 V
  * add chamber set-point temperature (from the folder name) and the test type
Output (data/clean/panasonic/):
  <temp>/<test folder>/<file>.csv.gz   one cleaned time series per file
  battery_index.csv                    one row per file with summary statistics
  battery_cleaning_report.txt

Usage: python clean_battery.py <project_root>
"""
import hashlib
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.io as sio

COLS = ["Time", "Voltage", "Current", "Ah", "Wh", "Power", "Battery_Temp_degC",
        "Chamber_Temp_degC"]
V_MIN, V_MAX, V_TOL = 2.5, 4.2, 0.05


CYCLES = ["us06", "hwfet", "hwft", "udds", "la92", "_nn_"]
NAME_RULES = [("dis5_10p", "hppc_discharge"),   # full discharge between HPPC pulses (to 0 % SOC)
              ("hppc", "hppc_pulse"), ("dispulse", "hppc_pulse"),
              ("c20", "c20_ocv"), ("dis1c", "discharge_1c"),
              ("cycle_", "drive_cycle")] + [(c, "drive_cycle") for c in CYCLES] + [
              ("prechg", "charge"), ("charge", "charge"), ("pause", "pause")]


def test_type(folder, name):
    """Classify by file name first (folder names such as 'C20 OCV and 1C discharge tests'
    contain several test kinds), then fall back to the folder."""
    n = name.lower()
    for key, label in NAME_RULES:
        if key in n:
            return label
    if re.search(r"_ts\d+", n):
        return "test_header"
    f = folder.lower()
    for key, label in [("eis", "eis"), ("drive", "drive_cycle"), ("pulse", "hppc_pulse")]:
        if key in f:
            return label
    return "other"


def is_combined_file(name):
    """Files holding several drive cycles in one record; the readme says the same data
    is also provided as split files, so these must not be counted twice."""
    n = name.lower() + "_"
    return sum(c in n for c in ["us06", "hwfet", "udds", "la92", "_nn_"]) >= 2


def test_date(name):
    m = re.match(r"(\d\d)-(\d\d)-(\d\d)", name)
    return f"20{m.group(3)}-{m.group(1)}-{m.group(2)}" if m else None


def load_mat(path):
    m = sio.loadmat(path, squeeze_me=True, struct_as_record=False)
    meas = m.get("meas")
    if meas is None:
        return None
    data = {}
    for c in COLS:
        v = getattr(meas, c, None)
        if v is not None:
            data[c] = np.atleast_1d(np.asarray(v, dtype=float))
    n = min((len(v) for v in data.values()), default=0)
    return pd.DataFrame({k: v[:n] for k, v in data.items()})


def main(root):
    root = Path(root)
    src = root / "data" / "raw" / "panasonic_18650pf" / "Panasonic 18650PF Data"
    out = root / "data" / "clean" / "panasonic"
    out.mkdir(parents=True, exist_ok=True)
    rows, rep = [], []

    for f in sorted(src.rglob("*.mat")):
        rel = f.relative_to(src)
        temp_dir = rel.parts[0]
        t_set = float(re.match(r"(-?\d+)degC", temp_dir).group(1))
        folder = "/".join(rel.parts[1:-1])
        ttype = test_type(folder, f.stem)
        # "Trise" folders: chamber held at the set-point but the cell is allowed to self-heat,
        # so battery temperature rises above the chamber. Keep them separate from isothermal tests.
        trise = "trise" in temp_dir.lower()
        rec = dict(file=str(rel), test_date=test_date(f.stem), temp_setpoint_c=t_set,
                   trise=trise, test_folder=folder, test_type=ttype,
                   combined_duplicate=is_combined_file(f.stem))
        try:
            d = load_mat(f)
        except Exception as e:  # unreadable file: record and move on
            rec["status"] = f"read_error: {e}"
            rows.append(rec)
            continue
        if d is None or len(d) < 2 or not {"Time", "Voltage", "Current"} <= set(d.columns):
            rec["status"] = "no_timeseries"
            rows.append(rec)
            continue
        n0 = len(d)
        d = d.dropna(subset=["Time", "Voltage", "Current"])
        n_nan = n0 - len(d)
        n_zero_v = int((d.Voltage < 1.0).sum())  # logger artefacts: a Li-ion cell never reads ~0 V
        d = d[d.Voltage >= 1.0]
        unsorted = int((d.Time.diff() < 0).sum())
        d = d.sort_values("Time", kind="stable")
        n_dup = int(d.Time.duplicated().sum())
        d = d.drop_duplicates("Time").reset_index(drop=True)
        d["flag_v_out_of_range"] = (d.Voltage < V_MIN - V_TOL) | (d.Voltage > V_MAX + V_TOL)
        d.insert(0, "temp_setpoint_c", t_set)
        d.insert(1, "trise", trise)
        d.insert(2, "test_type", ttype)

        dest = out / rel.with_suffix(".csv.gz")
        dest.parent.mkdir(parents=True, exist_ok=True)
        d.to_csv(dest, index=False, float_format="%.6g")

        dt = d.Time.diff().median()
        content_hash = hashlib.sha1(
            d[["Time", "Voltage", "Current"]].to_numpy().tobytes()).hexdigest()
        rec.update(
            content_hash=content_hash, status="ok", rows=len(d), dropped_nan=n_nan, dropped_zero_v=n_zero_v,
            unsorted_steps=unsorted,
            duplicate_times=n_dup, duration_h=round(d.Time.iloc[-1] / 3600, 3),
            median_dt_s=round(float(dt), 3) if pd.notna(dt) else None,
            v_min=d.Voltage.min(), v_max=d.Voltage.max(),
            i_min=d.Current.min(), i_max=d.Current.max(),
            ah_discharged=round(-d.Ah.min(), 4) if "Ah" in d else None,
            wh_discharged=round(-d.Wh.min(), 4) if "Wh" in d else None,
            batt_temp_mean=round(d.Battery_Temp_degC.mean(), 2) if "Battery_Temp_degC" in d else None,
            batt_temp_min=round(d.Battery_Temp_degC.min(), 2) if "Battery_Temp_degC" in d else None,
            n_v_out_of_range=int(d.flag_v_out_of_range.sum()),
            clean_file=str(dest.relative_to(out)))
        rows.append(rec)

    idx = pd.DataFrame(rows)
    # Exact copies of the same record saved under two names (e.g. 0degC 3619_DisPulse ==
    # 0degC_5pulse_HPPC): identical Time/Voltage/Current arrays. Keep the first, flag the rest.
    idx["exact_duplicate"] = (idx.status == "ok") & idx.content_hash.duplicated() \
        & idx.content_hash.notna()
    idx["use_for_training"] = ((idx.status == "ok") & ~idx.combined_duplicate
                               & ~idx.exact_duplicate)
    idx.to_csv(out / "battery_index.csv", index=False)

    ok = idx[idx.status == "ok"]
    rep.append(f"Files: {len(idx)}  converted: {len(ok)}  skipped: {len(idx) - len(ok)}")
    rep.append(idx.status.str.split(":").str[0].value_counts().to_string())
    rep.append("\nConverted files per temperature and test type:")
    rep.append(ok.pivot_table(index="test_type", columns="temp_setpoint_c", values="file",
                              aggfunc="count", fill_value=0).to_string())
    rep.append(f"\nRows kept: {int(ok.rows.sum()):,}; dropped NaN rows: {int(ok.dropped_nan.sum())}; "
               f"duplicate timestamps removed: {int(ok.duplicate_times.sum())}; "
               f"files with out-of-order time: {int((ok.unsorted_steps > 0).sum())}")
    rep.append(f"Samples outside {V_MIN}-{V_MAX} V (+-{V_TOL}): {int(ok.n_v_out_of_range.sum())} "
               "(flagged, kept)")
    rep.append(f"Rows with ~0 V logger artefacts dropped: {int(ok.dropped_zero_v.sum())}")
    rep.append(f"\nTrise (self-heating) files: {int(ok.trise.sum())}; combined multi-cycle files "
               f"(duplicate of split files): {int(ok.combined_duplicate.sum())}; exact duplicate "
               f"records: {int(idx.exact_duplicate.sum())}; files marked use_for_training: "
               f"{int(idx.use_for_training.sum())}")

    rep.append("\nCAPACITY REFERENCE (full discharge to 2.5 V during the HPPC test at each "
               "temperature, low rate):")
    cap = ok[(ok.test_type == "hppc_discharge") & ~ok.trise].sort_values("test_date")
    rep.append(cap[["temp_setpoint_c", "test_date", "ah_discharged", "v_min",
                    "batt_temp_mean"]].to_string(index=False))
    c20 = ok[ok.file.str.contains("C20 OCV Test")]
    if len(c20):
        rep.append(f"25 C C/20 capacity at start of tests: {c20.ah_discharged.max():.3f} Ah "
                   "(rated 2.9 Ah)")
    end = ok[(ok.test_type == "discharge_1c") & ok.file.str.contains("end_of_tests")]
    if len(end):
        rep.append(f"25 C 1C capacity at END of tests: {end.ah_discharged.max():.3f} Ah")
    rep.append(
        "CAUTION 1: drive cycles at 0/-10/-20 C were stopped on purpose at 2.32/2.03/1.74 Ah "
        "(80/70/60 % DOD), so their Ah is NOT a capacity. Use the HPPC full discharge above.\n"
        "CAUTION 2: temperatures were tested in the order 25 -> 10 -> 0 -> -10 -> -20 C while the "
        "cell aged (1C capacity 2.8 -> 2.3 Ah over ~110 cycles, per the dataset readme), so the "
        "drop at cold temperatures mixes cold effect and ageing. Correct for ageing (e.g. "
        "using test_date) before fitting capacity vs temperature.\n"
        "CAUTION 3: battery case temperature rises during tests; use Battery_Temp_degC, not the "
        "chamber set-point, as the model input.")
    (out / "battery_cleaning_report.txt").write_text("\n".join(rep) + "\n")
    print("\n".join(rep))


if __name__ == "__main__":
    main(sys.argv[1])
