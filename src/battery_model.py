"""Temperature-aware battery limits for the dispatch optimiser (energy, discharge and charge limits).

The Panasonic 18650PF fit (models/battery_model.json) gives the SHAPE of the cold effect.
The actual size and ratings come from the testbed battery's datasheet / capacity test:

    lim = BatteryLimits(e_nom_wh=12.8 * 50, p_dis_rated_w=300, p_ch_rated_w=150,
                        charge_min_temp_c=0.0)
    lim.limits(temp_c=-15, soc=0.6)
    -> {'e_max_wh': ..., 'p_dis_max_w': ..., 'p_ch_max_w': ..., 'charging_blocked': False, ...}

Rules:
  * inside the tested range (about -19 to 26 C): fitted curves
  * colder than tested: values at the coldest tested temperature times a safety factor
    (no extrapolation), and the hour is flagged
  * warmer than 25 C: 25 C values (no credit for heat)
  * charging is blocked below charge_min_temp_c and derated below charge_derate_below_c
"""
import json
from pathlib import Path

import numpy as np

DEFAULT_PARAMS = Path(__file__).resolve().parent.parent / "models" / "battery_model.json"


class BatteryLimits:
    def __init__(self, e_nom_wh, p_dis_rated_w, p_ch_rated_w, params_path=DEFAULT_PARAMS,
                 mode="conservative_raw", charge_min_temp_c=None, safety_factor=None):
        self.p = json.loads(Path(params_path).read_text())
        rules = self.p["rules"]
        self.e_nom_wh = float(e_nom_wh)
        self.p_dis_rated_w = float(p_dis_rated_w)
        self.p_ch_rated_w = float(p_ch_rated_w)
        self.coef = self.p["capacity_ratio_quadratic_coef"][mode]
        self.t_lo, self.t_hi = self.p["tested_range_c"]
        self.t_hi = min(self.t_hi, 25.0)
        self.sf = rules["safety_factor"] if safety_factor is None else safety_factor
        self.t_ch_min = rules["charge_min_temp_c"] if charge_min_temp_c is None else charge_min_temp_c
        self.t_derate, self.derate = rules["charge_derate_below_c"], rules["charge_derate_factor"]
        soc_keys = sorted(self.p["ocv_v"], key=float)
        self._soc = np.array([float(k) for k in soc_keys])
        self._ocv = np.array([self.p["ocv_v"][k] for k in soc_keys])
        self._g = np.array([self.p["resistance_soc_factor"][k] for k in soc_keys])
        r = self.p["resistance_arrhenius"]["r10_mohm"]
        self._r25, self._b = r["r25_mohm"] / 1000, r["B_kelvin"]
        c = self.p["cell"]
        self._vmin, self._vmax, self._cnom = c["v_min"], c["v_max"], c["c_nom_ah"]
        self._pdis_ref = self._cell_pdis(25.0, 0.5)
        self._pch_ref = self._cell_pch(25.0, 0.5)

    # ---- cell-level physics (Panasonic shape) ----
    def _clamp(self, t):
        return float(np.clip(t, self.t_lo, self.t_hi))

    def capacity_ratio(self, t):
        x = self._clamp(t) - 25.0
        r = 1.0 + sum(c * x ** (k + 1) for k, c in enumerate(self.coef))
        return min(r, 1.0) * (self.sf if t < self.t_lo else 1.0)

    def resistance_ohm(self, t, soc):
        tk = self._clamp(t) + 273.15
        r = self._r25 * np.exp(self._b * (1 / tk - 1 / 298.15))
        return float(r * np.interp(soc, self._soc, self._g) / (self.sf if t < self.t_lo else 1.0))

    def ocv(self, soc):
        return float(np.interp(soc, self._soc, self._ocv))

    def _cell_pdis(self, t, soc):
        """Max discharge power: current limited by V >= v_min and by the current rating."""
        r = self.resistance_ohm(t, soc)
        i = (self.ocv(soc) - self._vmin) / r
        i = min(max(i, 0.0), self.p["rules"]["i_dis_max_c"] * self._cnom)
        return i * (self.ocv(soc) - i * r)

    def _cell_pch(self, t, soc):
        i = (self._vmax - self.ocv(soc)) / self.resistance_ohm(t, soc)
        i = min(max(i, 0.0), self.p["rules"]["i_ch_max_c"] * self._cnom)
        return i * (self.ocv(soc) + i * self.resistance_ohm(t, soc))

    # ---- system-level limits used by the optimiser ----
    def e_max_wh(self, t):
        return self.e_nom_wh * self.capacity_ratio(t)

    def p_dis_max_w(self, t, soc):
        return self.p_dis_rated_w * min(1.0, self._cell_pdis(t, soc) / self._pdis_ref)

    def p_ch_max_w(self, t, soc):
        if t < self.t_ch_min:
            return 0.0
        f = min(1.0, self._cell_pch(t, soc) / self._pch_ref)
        if t < self.t_derate:
            f *= self.derate
        return self.p_ch_rated_w * f

    def limits(self, temp_c, soc):
        return {"e_max_wh": self.e_max_wh(temp_c),
                "p_dis_max_w": self.p_dis_max_w(temp_c, soc),
                "p_ch_max_w": self.p_ch_max_w(temp_c, soc),
                "charging_blocked": temp_c < self.t_ch_min,
                "outside_tested_range": temp_c < self.t_lo}
