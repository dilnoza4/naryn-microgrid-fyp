"""Extract battery parameters from the cleaned Panasonic 18650PF HPPC tests.

For each test temperature:
  capacity     Ah delivered from full charge to the 2.5 V cut-off (0.3C discharge between
               HPPC pulses; the tester's Ah counter runs across the whole HPPC procedure)
  resistance   from every 10 s discharge pulse (0.5, 1, 2, 4, 6C) at each 5-10 % SOC step:
                 R0  = dV/dI over the first sample (~0.1 s)  -> ohmic resistance
                 R10 = dV/dI after 10 s                       -> includes fast polarisation
  OCV          rested voltage just before each pulse set, against SOC
Ageing: the cell lost capacity during the test campaign (warm tests first, cold last), so a
state-of-health factor is estimated from cumulative Ah throughput between 25 C reference
tests and used to produce an ageing-corrected capacity next to the raw one.

Usage: python battery_params.py <project_root>
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

V_CUT = 2.5
PULSE_C = [0.5, 1, 2, 4, 6]
C_NOM = 2.9


def capacity_from_discharge(path):
    d = pd.read_csv(path)
    dis = d[(d.Current < -0.1)]
    hit = dis[dis.Voltage <= V_CUT + 0.005]
    end = hit.index[0] if len(hit) else dis.index[-1]
    seg = d.loc[:end]
    segd = seg[seg.Current < -0.1]
    return dict(capacity_ah=float(-d.Ah.loc[end]), reached_cutoff=bool(len(hit)),
                batt_temp_during_discharge=float(segd.Battery_Temp_degC.mean()),
                batt_temp_min=float(segd.Battery_Temp_degC.min()))


def pulses(path, capacity):
    """One row per discharge pulse."""
    d = pd.read_csv(path)
    i = d.Current.to_numpy()
    v = d.Voltage.to_numpy()
    t = d.Time.to_numpy()
    start = np.where((i[1:] < -0.5) & (np.abs(i[:-1]) < 0.05))[0] + 1
    rows = []
    for k in start:
        stop = k
        while stop + 1 < len(i) and i[stop + 1] < -0.5:
            stop += 1
        dur = t[stop] - t[k] + (t[k] - t[k - 1])
        if dur < 9:   # pulse cut short (voltage limit) -> not a full 10 s pulse
            continue
        i_p = float(np.median(i[k:stop + 1]))
        v0 = float(v[k - 1])
        k10 = k + int(np.searchsorted(t[k:stop + 1], t[k] + 9.9))
        k10 = min(k10, stop)
        ah_before = float(-d.Ah.iloc[k - 1])
        rows.append(dict(
            c_rate=round(-i_p / C_NOM, 1), current_a=-i_p, v_rest=v0,
            r0_ohm=(v0 - v[k]) / (-i[k]), r10_ohm=(v0 - v[k10]) / (-i[k10]),
            dod_ah=ah_before, soc=1 - ah_before / capacity,
            batt_temp=float(d.Battery_Temp_degC.iloc[k]), time_s=float(t[k])))
    return pd.DataFrame(rows)


def main(root):
    root = Path(root)
    pan = root / "data" / "clean" / "panasonic"
    out = root / "results"
    out.mkdir(exist_ok=True)
    idx = pd.read_csv(pan / "battery_index.csv")
    ok = idx[idx.use_for_training & (idx.status == "ok")].copy()
    rep = []

    # ---------- ageing: cumulative discharge throughput by test date ----------
    ok["start"] = pd.to_datetime(ok.file.str.extract(r"/(\d\d-\d\d-\d\d_\d\d\.\d\d)")[0],
                                 format="%m-%d-%y_%H.%M")
    thr = ok.sort_values("start")
    thr["throughput_ah"] = thr.ah_discharged.clip(lower=0).fillna(0).cumsum()
    throughput_at = thr.set_index("file").throughput_ah

    # ---------- capacity per temperature ----------
    caps = []
    for _, r in ok[(ok.test_type == "hppc_discharge") & ~ok.trise].iterrows():
        c = capacity_from_discharge(pan / r.clean_file)
        caps.append(dict(file=r.file, temp_setpoint_c=r.temp_setpoint_c, test_date=r.test_date,
                         throughput_ah=throughput_at[r.file], **c))
    caps = pd.DataFrame(caps).sort_values("throughput_ah")

    # 25 C reference points for state of health (SOH)
    ref = caps[caps.temp_setpoint_c == 25]
    c0 = float(ref.capacity_ah.iloc[0])
    anchors = [(float(t), float(c) / c0) for t, c in zip(ref.throughput_ah, ref.capacity_ah)]
    # End of campaign: 1C capacity at 25 C. The dataset readme gives 2.8 Ah at 1C at the start;
    # the measured end value is used relative to that.
    end = ok[(ok.test_type == "discharge_1c") & ok.file.str.contains("end_of_tests")]
    end_row = end.loc[end.ah_discharged.idxmax()]
    soh_end = float(end_row.ah_discharged) / 2.8
    anchors.append((float(throughput_at[end_row.file]), soh_end))
    anchors = sorted(anchors)
    xs, ys = zip(*anchors)
    caps["soh_est"] = np.interp(caps.throughput_ah, xs, ys)
    caps["capacity_aged_corrected_ah"] = caps.capacity_ah / caps.soh_est
    rep.append("State-of-health anchors (cumulative throughput Ah -> SOH): "
               + ", ".join(f"{x:.0f}->{y:.3f}" for x, y in anchors))
    rep.append("Assumption: capacity fades linearly with Ah throughput between anchors.")

    # keep one capacity value per temperature: the test run at the time the pulses were taken
    first = caps.sort_values("throughput_ah").groupby("temp_setpoint_c").head(1)
    rep.append("\nCapacity to 2.5 V at 0.3C (first HPPC run per temperature):")
    rep.append(first[["temp_setpoint_c", "test_date", "batt_temp_during_discharge", "capacity_ah",
                      "soh_est", "capacity_aged_corrected_ah", "reached_cutoff"]]
               .round(3).to_string(index=False))
    caps.round(4).to_csv(out / "battery_capacity_tests.csv", index=False)
    first.round(4).to_csv(out / "battery_capacity.csv", index=False)

    # ---------- resistance and OCV per temperature ----------
    allp = []
    for _, r in ok[(ok.test_type == "hppc_pulse") & ~ok.trise].iterrows():
        cap = float(first.loc[first.temp_setpoint_c == r.temp_setpoint_c, "capacity_ah"].iloc[0])
        p = pulses(pan / r.clean_file, cap)
        p.insert(0, "temp_setpoint_c", r.temp_setpoint_c)
        allp.append(p)
    p = pd.concat(allp, ignore_index=True)
    p = p[(p.soc > -0.02) & (p.r0_ohm > 0) & (p.r10_ohm > 0)]
    p.round(5).to_csv(out / "battery_pulses.csv", index=False)
    rep.append(f"\nDischarge pulses extracted: {len(p)}")
    rep.append(p.pivot_table(index="c_rate", columns="temp_setpoint_c", values="r0_ohm",
                             aggfunc="count").fillna(0).astype(int).to_string())

    p["soc_bin"] = (p.soc * 10).round() / 10
    mid = p[(p.soc_bin.between(0.2, 0.8)) & (p.c_rate == 1)]
    res = mid.groupby("temp_setpoint_c").agg(
        batt_temp=("batt_temp", "mean"), r0_mohm=("r0_ohm", lambda x: 1000 * x.mean()),
        r10_mohm=("r10_ohm", lambda x: 1000 * x.mean()), n=("r0_ohm", "size")).round(2)
    res.to_csv(out / "battery_resistance.csv")
    rep.append("\nResistance at 1C, SOC 20-80 % (mOhm):")
    rep.append(res.to_string())

    ocv = p[p.c_rate == 0.5].groupby(["temp_setpoint_c", "soc_bin"]).v_rest.mean().unstack(0)
    ocv.round(4).to_csv(out / "battery_ocv.csv")
    rep.append("\nRested voltage before pulses (approx. OCV) by SOC:")
    rep.append(ocv.round(3).to_string())
    (out / "battery_params_report.txt").write_text("\n".join(rep) + "\n")
    print("\n".join(rep))


if __name__ == "__main__":
    main(sys.argv[1])
