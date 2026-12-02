import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from battery_model import BatteryLimits  # noqa: E402


@pytest.fixture
def lim():
    return BatteryLimits(e_nom_wh=1000, p_dis_rated_w=500, p_ch_rated_w=200)


def test_no_gain_above_25c(lim):
    assert lim.e_max_wh(40) == pytest.approx(lim.e_max_wh(25)) == pytest.approx(1000)


def test_capacity_and_power_fall_with_cold(lim):
    temps = [25, 10, 0, -10, -20]
    e = [lim.e_max_wh(t) for t in temps]
    p = [lim.p_dis_max_w(t, 0.5) for t in temps]
    assert all(np.diff(e) < 0) and all(np.diff(p) < 0)


def test_no_extrapolation_below_tested_range(lim):
    # colder than tested: constant, reduced by the safety factor, and flagged
    assert lim.e_max_wh(-25) == pytest.approx(lim.e_max_wh(-40))
    assert lim.e_max_wh(-25) == pytest.approx(0.8 * lim.e_max_wh(-20))
    assert lim.limits(-25, 0.5)["outside_tested_range"]
    assert not lim.limits(-20, 0.5)["outside_tested_range"]


def test_no_charging_below_minimum_temperature(lim):
    assert lim.p_ch_max_w(-0.1, 0.5) == 0.0
    assert lim.limits(-5, 0.5)["charging_blocked"]
    assert lim.p_ch_max_w(0.0, 0.5) > 0.0


def test_charge_derated_when_cool(lim):
    assert lim.p_ch_max_w(5, 0.5) <= 0.5 * lim.p_ch_rated_w + 1e-9


def test_limits_never_exceed_ratings(lim):
    for t in np.arange(-30, 40, 2.5):
        for soc in np.linspace(0, 1, 11):
            assert 0 <= lim.p_dis_max_w(t, soc) <= lim.p_dis_rated_w + 1e-9
            assert 0 <= lim.p_ch_max_w(t, soc) <= lim.p_ch_rated_w + 1e-9
            assert 0 < lim.e_max_wh(t) <= lim.e_nom_wh + 1e-9


def test_charge_limit_tapers_near_full(lim):
    assert lim.p_ch_max_w(25, 1.0) < lim.p_ch_max_w(25, 0.5)


def test_custom_charge_temperature(tmp_path):
    lim = BatteryLimits(1000, 500, 200, charge_min_temp_c=5.0)
    assert lim.p_ch_max_w(3, 0.5) == 0.0
