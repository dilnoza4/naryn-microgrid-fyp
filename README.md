# Naryn microgrid FYP

Code and data for "AI-Driven Microgrid Energy Management System for Remote Communities: Naryn", a final year project at the University of Central Asia by Dilnoza Baidulloeva. The case study is a small off-grid solar-battery system on the UCA Naryn campus, Kyrgyzstan (41.43 N, 75.99 E, about 2040 m).

- **Simulator v0.7 (current, with the What-if panel):** https://dilnoza4.github.io/naryn-microgrid-fyp/
- **Simulator v0.6:** https://dilnoza4.github.io/naryn-microgrid-fyp/v0.6/
- **Data:** [data/README.md](data/README.md) (sources, columns, cleaning steps, limitations)
- **Wiring plan:** [docs/WIRING.md](docs/WIRING.md)

## How it works

```
 open data (2015-2024)          trained once on a laptop                 every hour on site (no internet)
 ---------------------          -------------------------                --------------------------------
 NASA POWER sunshine   --+      clean + 22 inputs (features.py)          read sensors
 ERA5 temperature, snow  +-->   LightGBM 24 h solar forecast      -->    forecast the next 24 h of sun
 Naryn station (check)   |      (train_forecast.py)                      compare with the energy the house needs
 Panasonic battery tests-+-->   battery model vs temperature      -->    decide: keep the router on, drop the lamp
                                (fit_battery.py, battery_model.py)       first, never charge below 0 degC
```

Until the hardware is built, the "every hour" part runs as a **replay** on real Naryn weather
(`src/replay.py`, shown visually in the web simulator).

## What is real, simulated or not built yet

| Part | Status |
|---|---|
| Data download and cleaning, 2015–2024 hourly | **Working** (real data) |
| 24-hour solar forecast (LightGBM, best + cautious) | **Working**, trained and validated on real data |
| Temperature-aware battery model | **Working**, fitted on real lab data, 8 unit tests |
| Simple and smart controllers, winter replay | **Working in simulation** (real weather and forecasts, modelled house) |
| Web simulator: winter test with a "What if?" panel (period, battery, loads, box) and step-by-step wiring guide | **Working** (visualisation of the same replay and the wiring plan) |
| Indoor testbed (panel at a window), ESP8266 firmware, Pi logger | **Not built yet**; next phase |
| 24-hour optimiser (MPC) controller | **Planned** for the next phase; the smart controller here is a first rule-based version |

## Installation

Python 3.10 on Linux, macOS or Windows.

```
git clone https://github.com/dilnoza4/naryn-microgrid-fyp.git
cd naryn-microgrid-fyp
pip install -r requirements.txt
```

The cleaned data (`data/clean/`) and trained models (`models/`) are in the repository, so everything below runs
without downloading anything. No API keys or passwords are needed.

## Running it

All commands run from the repository root. In VS Code the same commands are in **Run and Debug**
(the `DEMO` entries ask for the date, hour or temperature).

| What | Command |
|---|---|
| AI forecast made at a chosen date and hour, compared with reality | `python src/demo.py forecast --date 2022-11-22 --hour 7` |
| ... and show the 22 model inputs | `python src/demo.py forecast --date 2022-06-10 --hour 9 --inputs` |
| Battery limits at a chosen temperature | `python src/demo.py battery --temp -15` |
| Winter test, simple vs smart controller (same as the web page) | `python src/demo.py replay` |
| Winter test for another period / settings | `python src/demo.py replay --start 2022-01-10 --days 7 --box 0 --lamp-w 15` |
| All unit tests (17) | `python -m pytest -v` |
| Replay of all 20 winter weeks and the battery-box test | `python src/winter_weeks.py .` |
| Confidence intervals of the forecast improvement | `python src/forecast_ci.py .` |
| Retrain the forecast models (about 1.5 min) | `python src/train_forecast.py .` |
| Rebuild the web simulator's data from the models | `python src/build_replay.py .` |

Dates are Naryn local time. **2015–2021** are training years, **2022** is the validation year, and
**2023–2024 are locked test years**: the tools refuse them so they stay unused until the final evaluation.

## Configuration

- House and controller settings: top of [src/replay.py](src/replay.py) (`House` and the `SIMPLE_` / `SMART_` constants),
  or as command-line options (`--battery-wh`, `--router-w`, `--lamp-w`, `--box`).
- Forecast inputs (features): [src/features.py](src/features.py); training years and model settings: [src/train_forecast.py](src/train_forecast.py).
- Battery model rules (safety factor, minimum charge temperature): `models/battery_model.json`, used by [src/battery_model.py](src/battery_model.py).

## Repository layout

```
data/        raw downloads and cleaned data, documented in data/README.md
src/         download_weather.py, download_panasonic.py   download the raw data
             clean_weather.py, clean_battery.py           build data/clean
             features.py, train_forecast.py               solar forecast features and models
             plot_forecast_results.py                     result tables and charts
             battery_params.py, fit_battery.py            battery parameters from the lab data
             battery_model.py                             temperature-aware battery limits
             replay.py                                    simple vs smart controller, hourly replay
             demo.py                                      run the forecast, battery model and replay on chosen inputs
             build_replay.py                              embeds the replay inputs in the web simulator
models/      trained forecast models and the fitted battery model (battery_model.json)
results/     validation tables, figures, battery tables and reports
tests/       unit tests: battery model (8) and replay/controllers (8)
docs/        web simulator (GitHub Pages) and WIRING.md
```

## Solar forecast: first models (validation year 2022)

Scripts: `src/features.py` holds the shared feature code, meant to run on both the historical data and the
live Pi readings. `src/train_forecast.py` trains and validates the models. Run them with `python src/train_forecast.py .`

- **Task:** every hour, forecast hourly GHI for the next 24 h using only local inputs. These are recent
  irradiance, the sun position, a 'direct sun' count, temperature, snow and calendar features. Models predict the clear-sky index,
  and GHI = index × clear-sky (pvlib Ineichen).
- **Data use:** models are fitted on 2015–2021. Ridge alpha and the number of LightGBM trees are chosen by leave-one-year-out
  CV inside 2015–2021. 2022 is used only to report the scores below. **2023–2024 has not been used at all.**
- **Metrics** cover daytime target hours only (night is trivially 0). Skill is measured against clear-sky persistence.

| Model | RMSE all (W/m²) | Skill all | RMSE winter Nov–Mar | Skill winter |
|---|---|---|---|---|
| Persistence (yesterday) | 118.1 | −6 % | 81.3 | −5 % |
| Clear-sky persistence | 111.5 | 0 | 77.1 | 0 |
| Climatology | 105.1 | +6 % | 81.6 | −6 % |
| Ridge (linear sanity check) | 90.8 | +19 % | 65.1 | +16 % |
| **LightGBM** | **86.9** | **+22 %** | 65.0 | +16 % |

- **Target, RMSE at least 10 % below clear-sky persistence: met.** This holds overall and in winter.
- **Lower quantile (LightGBM, 20 %):** the actual value is above the cautious forecast in 79 % of hours
  (77 % in winter). The target is about 80 %.
- **Next-24 h energy:** RMSE is 0.81 kWh/m² for LightGBM against 1.09 for clear-sky persistence, with a mean of 4.56.
- **Model size on disk:** about 0.3 MB for the point model and 0.6 MB for the quantile model. Training takes under a minute on the laptop.
- **Open points:**
  - In winter, all models over-forecast by about +9 W/m², probably because of snow on the panels and fog.
  - Ridge almost matches LightGBM in winter, which matters for the rule "keep LightGBM only if it beats
    the simpler models".

## Battery model (temperature-aware limits)

Run in order: `python src/battery_params.py .` → `python src/fit_battery.py .` → `python -m pytest tests`

**Extracted from the Panasonic HPPC tests** (`results/battery_capacity.csv`, `battery_resistance.csv`,
`battery_ocv.csv`, `battery_pulses.csv`):

| Battery temp | Capacity 0.3C (Ah) | Ageing-corrected (Ah) | R0 at 1C (mΩ) | R10 at 1C (mΩ) |
|---|---|---|---|---|
| 26 °C | 2.83 | 2.83 | 21.6 | 40.8 |
| 12 °C | 2.65 | 2.67 | 31.1 | 58.1 |
| 2 °C | 2.50 | 2.56 | 43.0 | 87.1 |
| −9 °C | 2.37 | 2.54 | 61.7 | 134.6 |
| −19 °C | 2.24 | 2.45 | 82.0 | 220.6 |

There are 230 discharge pulses in total, at 0.5–6C and SOC 0–100 %. At −20 °C the tester skipped the 4C and 6C pulses.

**Fitted model** (`models/battery_model.json`):
- capacity ratio is quadratic in temperature;
- resistance follows an Arrhenius curve;
- there is an SOC factor for resistance and an OCV(SOC) curve.

**Held-out check at −10 °C** (fitted on the other four temperatures), against the target of < 5 %:

| Quantity | Model error | Error if temperature is ignored |
|---|---|---|
| Capacity (raw) | −0.4 % | +19.4 % |
| Capacity (ageing-corrected) | −2.2 % | +11.4 % |
| R10 resistance | +1.9 % | −69.7 % |
| R0 resistance | −5.2 % | −65.1 % |

**Ageing.** The cell's state of health is estimated from cumulative Ah throughput. It is anchored on the 25 °C tests in
March and April and on the end-of-campaign 1C test (SOH 0.86). The fade is assumed linear between anchors.
- The default `conservative_raw` mode keeps ageing inside the cold effect, so it never overstates capacity.
- `ageing_corrected` is the best estimate.

**Runtime limits** (`src/battery_model.py`, for Equations 4–6 of the dispatch):
- `BatteryLimits(e_nom_wh, p_dis_rated_w, p_ch_rated_w).limits(temp_c, soc)` returns E_max, P_dis,max, P_ch,max and flags.
- The Panasonic curves give the *shape* of the cold effect. The testbed battery's own datasheet and capacity test set the size.
- Example for a 1 kWh battery rated 500 W: at −10 °C E_max is 830 Wh and P_dis,max is 355 W (at 50 % SOC), and charging is blocked.
- Below −20 °C: the −20 °C values times 0.8, flagged, with no extrapolation. Above 25 °C: the 25 °C values.
- **Placeholders to replace from the testbed battery datasheet:** the minimum charge temperature (0 °C), the charge
  derating below 10 °C (×0.5) and the current ratings.
- Unit tests: `tests/test_battery_model.py`, 8 tests, all passing.

## Controllers and winter replay

`src/replay.py` replays real hours (16–29 Nov 2022 by default) through two controllers with the same battery model.
The web simulator uses exactly the same inputs and rules (checked by `tests/test_replay.py`).

| Over 14 days | Simple | Smart (battery in a box) | Simple | Smart (battery outside) |
|---|---|---|---|---|
| Hours the router had no power | 37 | 0 | 37 | 36 |
| Hours of evening light (of 98) | 95 | 80 | 94 | 41 |
| Hours charging a frozen battery | 4 | 0 | 47 | 0 |

With the battery outside, the smart controller refuses to charge below 0 °C and also runs short:
the insulated box is needed. In the coldest weeks the +10 °C box is not enough either: in 10–16 January 2022 (mean air −15 °C) the battery
is below 0 °C 73 % of the time, the smart controller loses the router for 29 h, and the simple one keeps it on
only by charging a frozen battery for 26 h. A heated box and a controller that also plans for blocked charging are next steps. The house (3 W router, 10 W lamp) and the +10 °C box are assumptions; the indoor testbed
will check the replay against measured battery and load data.

## Acknowledgements

Data: NASA POWER, ERA5 and ERA5-Land (Copernicus, via Open-Meteo), Meteostat and the Panasonic 18650PF dataset (Kollmeyer, 2018); see [data/README.md](data/README.md).

This README was written with help from Claude (Anthropic), an AI assistant.
