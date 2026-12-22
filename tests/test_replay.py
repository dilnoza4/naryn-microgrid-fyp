"""Tests for the winter replay and the two controllers (src/replay.py)."""
import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
import replay  # noqa: E402


@pytest.fixture(scope="module")
def web():
    return replay.load_web_inputs(ROOT)


def hours(n, pv=0.0, tair=10.0, fc24=500.0, start_hour=0):
    """Synthetic input: n hours with constant sun, temperature and forecast."""
    return pd.DataFrame({"hour": [(start_hour + i) % 24 for i in range(n)],
                         "pv": [pv] * n, "tair": [tair] * n, "fc24": [fc24] * n})


def test_house_needs_142_wh_per_day():
    assert replay.House().need_wh == 3 * 24 + 10 * 7 == 142


def test_matches_web_simulator_insulated_box(web):
    inputs, tables = web
    out = replay.compare(inputs, replay.House(box_warming_c=10), tables)
    f, s = out["simple"]["totals"], out["smart"]["totals"]
    assert (f["router_off_h"], s["router_off_h"]) == (37, 0)
    assert (f["lamp_h"], s["lamp_h"], f["lamp_wanted_h"]) == (95, 80, 98)
    assert (f["frozen_charge_h"], s["frozen_charge_h"]) == (4, 0)


def test_matches_web_simulator_battery_outside(web):
    inputs, tables = web
    out = replay.compare(inputs, replay.House(box_warming_c=0), tables)
    f, s = out["simple"]["totals"], out["smart"]["totals"]
    assert (f["router_off_h"], s["router_off_h"]) == (37, 36)
    assert (f["lamp_h"], s["lamp_h"]) == (94, 41)
    assert (f["frozen_charge_h"], s["frozen_charge_h"]) == (47, 0)


def test_battery_level_stays_between_0_and_1(web):
    inputs, tables = web
    for c, r in replay.compare(inputs, tables=tables).items():
        assert all(0.0 <= x <= 1.0 for x in r["soc"]), c


def test_simple_controller_cuts_everything_below_15_percent():
    house = replay.House(start_soc=0.14)
    r = replay.run(hours(3, start_hour=20), house, controller="simple")
    assert r["router"][0] is False and r["lamp"][0] is False


def test_smart_controller_never_charges_a_frozen_battery():
    house = replay.House(box_warming_c=0, start_soc=0.5)
    sunny_and_frozen = hours(5, pv=15.0, tair=-8.0, start_hour=10)   # weak sun: battery never full
    smart = replay.run(sunny_and_frozen, house, controller="smart")
    simple = replay.run(sunny_and_frozen, house, controller="simple")
    assert smart["totals"]["frozen_charge_h"] == 0 and set(smart["charge"]) == {"blocked"}
    assert simple["totals"]["frozen_charge_h"] == 5


def test_smart_controller_drops_the_lamp_before_a_dark_day():
    house = replay.House(start_soc=0.30)
    evening, dark_tomorrow = hours(1, start_hour=18, fc24=0.0), hours(1, start_hour=18, fc24=500.0)
    r_dark = replay.run(evening, house, controller="smart")
    r_sunny = replay.run(dark_tomorrow, house, controller="smart")
    assert r_dark["router"][0] and not r_dark["lamp"][0] and r_dark["reason"][0] == "forecast"
    assert r_sunny["lamp"][0]


def test_locked_test_years_are_refused():
    with pytest.raises(SystemExit):
        replay.check_locked("2023-01-05", 3)
    replay.check_locked("2022-11-16", 14)      # validation year is allowed


def test_web_simulator_periods_match_the_data_and_models():
    """Every period offered in the web simulator equals a fresh computation from the data and models."""
    import json
    import re
    import numpy as np
    html = (ROOT / "docs/index.html").read_text(encoding="utf-8")
    data = json.loads(re.search(r"/\*REPLAY_DATA_START\*/(.*?)/\*REPLAY_DATA_END\*/", html, re.S).group(1))
    assert data["periods"][0]["t"] == data["t"]                # default period is the first one
    for p in data["periods"]:
        assert p["start"] < "2023"                              # never the locked test years
        fresh = replay.load_inputs(ROOT, p["start"], p["days"])
        for k in ["pv", "tair", "fc24"]:
            assert np.allclose(fresh[k].to_numpy(), p[k]), (p["id"], k)
