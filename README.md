# Naryn microgrid FYP

Code and data for the final year project "AI-Driven Microgrid Energy Management System for Remote Communities" (University of Central Asia, COMP4811). The case study is a small off-grid solar-battery system on the UCA Naryn campus, Kyrgyzstan (41.43 N, 75.99 E, about 2040 m).

**Data:** see [data/README.md](data/README.md) for the sources, folder layout, column dictionary, time conventions, cleaning steps and known limitations.

**Testbed wiring simulator:** https://dilnoza4.github.io/naryn-microgrid-fyp/ shows the indoor testbed being wired step by step, then running. The file is [docs/index.html](docs/index.html) and runs in any browser.

## Repository layout

```
data/        raw downloads and cleaned data, documented in data/README.md
src/         download_weather.py, download_panasonic.py   download the raw data
             clean_weather.py, clean_battery.py           build data/clean
             features.py, train_forecast.py               solar forecast features and first models
             battery_params.py, fit_battery.py            battery parameters from the lab data
             battery_model.py                             temperature-aware battery limits
models/      trained forecast models and the fitted battery model (battery_model.json)
results/     validation tables, feature importance, battery parameter tables and reports
tests/       unit tests (python -m pytest tests)
docs/        testbed wiring simulator, published with GitHub Pages
```

All scripts are run from the repository root, for example `python src/clean_weather.py .`. Python 3.10; install the packages with `pip install -r requirements.txt`.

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
| Ridge | 90.8 | +19 % | 65.1 | +16 % |
| **LightGBM** | **86.9** | **+22 %** | 65.0 | +16 % |

- **Proposal target, RMSE at least 10 % below clear-sky persistence: met.** This holds overall and in winter.
- **Lower quantile (LightGBM, 20 %):** the actual value is above the cautious forecast in 79 % of hours
  (77 % in winter). The target is about 80 %.
- **Next-24 h energy:** RMSE is 0.81 kWh/m² for LightGBM against 1.09 for clear-sky persistence, with a mean of 4.56.
- **Model size on disk:** about 0.3 MB for the point model and 0.6 MB for the quantile model. Training takes under a minute on the laptop.
- **Open points:**
  - In winter, all models over-forecast by about +9 W/m², probably because of snow on the panels and fog.
  - Ridge almost matches LightGBM in winter, which matters for the proposal's rule "keep LightGBM only if it beats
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

**Held-out check at −10 °C** (fitted on the other four temperatures), against the proposal target of < 5 %:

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
