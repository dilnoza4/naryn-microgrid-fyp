# Data

Hourly weather data for Naryn, Kyrgyzstan (UCA Naryn campus, 41.43 N, 75.99 E, about 2040 m) for 2015 to 2024, and laboratory test data for a Panasonic 18650PF lithium-ion cell from -20 to 25 degC. The data was collected for a final year project on solar-battery energy management in a cold, high-altitude site.

If you only want ready-to-use data, take the two files in "Quick start". Everything else is the raw material and the record of how the clean files were made.

## Quick start

| You need | Use this file | Rows |
|---|---|---|
| Hourly weather for Naryn, 2015-2024 | `clean/naryn_hourly_clean.csv` | 87,672 (one per hour) |
| What each weather column means | `clean/naryn_hourly_clean_columns.csv` | 34 columns described |
| Battery tests, one file per test | `clean/panasonic/<folder>/<file>.csv.gz` | 191 files, 8.5 million rows |
| List of all battery tests with flags | `clean/panasonic/battery_index.csv` | 198 rows |

```python
import pandas as pd

weather = pd.read_csv("data/clean/naryn_hourly_clean.csv", parse_dates=["time_utc"], index_col="time_utc")
train = weather[weather.split == "train"]

index = pd.read_csv("data/clean/panasonic/battery_index.csv")
usable = index[index.use_for_training]
one_test = pd.read_csv("data/clean/panasonic/" + usable.clean_file.iloc[0])   # .csv.gz is read directly
```

## Folder layout

```
data/
├── README.md                          this file
├── raw/                               downloads exactly as received (never edited)
│   ├── nasa_power/                    10 CSV files, one per year
│   ├── era5_land/                     10 CSV files, one per year
│   ├── era5/                          10 CSV files, one per year
│   ├── station_naryn/                 hourly_obs_36974.csv.gz, daily_obs_36974.csv.gz
│   └── panasonic_18650pf/
│       ├── _mendeley_metadata.json    dataset record incl. SHA-256 of every file
│       └── Panasonic 18650PF Data/    original folders: one per temperature, .mat files,
│                                      EIS .csv files, the authors' readme and plot script
└── clean/                             produced by src/clean_weather.py and src/clean_battery.py
    ├── naryn_hourly_clean.csv         merged, checked and corrected weather (UTC hourly)
    ├── naryn_hourly_clean_columns.csv data dictionary for the file above
    ├── weather_cleaning_report.txt    what the cleaning script found and changed
    └── panasonic/
        ├── battery_index.csv          one row per original .mat file, with flags
        ├── battery_cleaning_report.txt
        └── <temperature>/<test folder>/<file>.csv.gz   same folder names as the raw data
```

## Sources

| Folder | Source | What it contains | How it was obtained |
|---|---|---|---|
| `raw/nasa_power` | NASA POWER, NASA Langley Research Center | Irradiance (all-sky, clear-sky, direct, diffuse), clearness index, temperature, humidity, wind, precipitation, pressure | POWER hourly API, community RE, point 41.43, 75.99, UTC |
| `raw/era5_land` | ERA5-Land, ECMWF / Copernicus Climate Change Service | 2 m temperature and snow depth (the radiation columns are empty from this service) | Open-Meteo archive API, `models=era5_land`, nearest cell 41.5, 75.9, 2045 m |
| `raw/era5` | ERA5, ECMWF / Copernicus Climate Change Service | Radiation, temperature, snowfall, precipitation, cloud, wind | Open-Meteo archive API, `models=era5`, nearest cell 41.5, 76.0 |
| `raw/station_naryn` | Naryn weather station, WMO 36974 (41.43 N, 76.00 E, 2039 m, in Naryn town), via Meteostat | Measured temperature (hourly file) and snow depth (daily file) | Meteostat bulk files, observations only (no model gap-filling) |
| `raw/panasonic_18650pf` | Kollmeyer (2018), University of Wisconsin-Madison, Mendeley Data | Voltage, current, Ah, Wh, power and temperatures for a 2.9 Ah cell at 25, 10, 0, -10 and -20 degC | Mendeley public API, every file checked against its SHA-256 hash |

All downloads can be repeated with `python src/download_weather.py data/raw` and `python src/download_panasonic.py data/raw/panasonic_18650pf`. A fresh re-download on 3 December 2026 gave byte-identical weather and station files.

### Citing and reuse

Cite the original providers when you use this data:

- NASA POWER: NASA Langley Research Center (LaRC) POWER Project, https://power.larc.nasa.gov
- ERA5-Land: Muñoz-Sabater, J. et al. (2021). ERA5-Land: a state-of-the-art global reanalysis dataset for land applications. Earth System Science Data, 13, 4349-4383. https://doi.org/10.5194/essd-13-4349-2021
- ERA5: Hersbach, H. et al. (2020). The ERA5 global reanalysis. Quarterly Journal of the Royal Meteorological Society, 146, 1999-2049. https://doi.org/10.1002/qj.3803
- ERA5 and ERA5-Land were accessed through Open-Meteo, https://open-meteo.com
- Naryn station data: Meteostat, https://meteostat.net
- Battery data: Kollmeyer, P. (2018). Panasonic 18650PF Li-ion Battery Data, Mendeley Data, V1. https://doi.org/10.17632/wykht8y7tg.1 (CC BY 4.0)

Check each provider's terms before redistributing the raw files. The Meteostat bulk data is published for non-commercial use.

## Time conventions

- `time_utc` is the start of the hour in UTC, and every value describes that hour. NASA POWER already uses this convention.
- Open-Meteo labels accumulated values (radiation, snowfall, precipitation) at the end of the hour. In the clean file these ERA5 columns were shifted back by one hour. A lag test and a comparison with the sun position computed by pvlib confirm the alignment (correlation 0.998 at zero offset).
- Local time is Asia/Bishkek, UTC+6, with no daylight saving. `year`, `month`, `hour_local` and `split` use local time, so the last six UTC hours of 2024 carry `year = 2025` and `split = test`.

## Raw file formats

- NASA POWER CSV: a text header ends with the line `-END HEADER-`. Columns are `YEAR, MO, DY, HR` (UTC) followed by the parameters. `-999` means missing; the clearness index `ALLSKY_KT` is -999 at night.
- Open-Meteo CSV (ERA5-Land, ERA5): line 1-2 are the grid cell (latitude, longitude, elevation), line 3 is empty, line 4 is the header with units in brackets, for example `temperature_2m (°C)`. Wind speed is in km/h.
- Meteostat hourly observations file (gzip CSV, no header): `date, hour, temp, dwpt, rhum, prcp, snow, wdir, wspd, wpgt, pres, tsun, coco`. The station reports every 3 h UTC. The observation-only files are used because the default Meteostat files fill gaps with model values.
- Meteostat daily observations file (gzip CSV, no header): `date, tavg, tmin, tmax, prcp, snow, wdir, wspd, wpgt, pres, tsun`. `snow` is depth in mm and is only reported on days with snow.
- Panasonic `.mat` files: one MATLAB struct `meas` with `TimeStamp, Voltage, Current, Ah, Wh, Power, Battery_Temp_degC, Time, Chamber_Temp_degC`. Current is negative during discharge. The authors' `Readme file - desc of tests performed.txt` explains the test plan.

## Clean weather file

`clean/naryn_hourly_clean.csv` has one row per UTC hour from 2015-01-01 00:00 to 2024-12-31 23:00 (87,672 rows, no gaps, no duplicates). Every column is described in `clean/naryn_hourly_clean_columns.csv`.

Recommended columns:

| Purpose | Column |
|---|---|
| Solar irradiance | `nasa_ghi`, `nasa_ghi_clearsky`, `clearsky_index` |
| Air temperature | `t2m_site` |
| Snow | `snow_depth_site_cm`, `snow_on_ground` |
| Train / validation / test | `split` |

The other source columns are kept so that every correction can be checked.

What the cleaning did (full numbers in `clean/weather_cleaning_report.txt`):

1. Put all sources on one UTC hourly index and checked for duplicates and missing hours (none found).
2. Replaced `-999` with empty values, set night irradiance to 0, and checked physical ranges (no values out of range; 2 hours flagged where all-sky irradiance exceeds clear-sky by more than 20 %).
3. Aligned ERA5 accumulated values to start-of-hour labels (shift of -1 h).
4. Built `t2m_site`. Against 26,318 station measurements (2015-2024), ERA5-Land is about 3 degC too warm in winter and up to 6 degC on winter evenings, because it misses cold air pooling in the Naryn valley. A mean bias per month and hour of day was fitted on 2015-2021 only and subtracted. On the 2023-2024 test years the winter bias went from +3.0 to -0.2 degC and the mean absolute error from 2.91 to 2.42 degC.
5. Built `snow_depth_site_cm`. ERA5-Land snow depth is about 2.2 times the station depth, so it was scaled by 0.464 (fitted on 2015-2021). On the test winters the error went from 16 cm to 5.9 cm.

Known limitations:

- Irradiance comes from satellite and reanalysis products, not a sensor on site, so local effects such as snow on panels or valley fog are smoothed.
- The station reports snow depth only on days with snow, so snow-free days could not be checked. `snow_on_ground` shows about 150 snow days a year against about 70 reported by the station; treat it as an upper estimate.
- The station has gaps before 2021 (in 2019 only 70 % of 3-hourly readings exist).

## Clean battery files

Each original `.mat` test file is converted to a gzip CSV at the same relative path under `clean/panasonic/`, for example `clean/panasonic/25degC/Drive cycles/03-18-17_02.17 25degC_Cycle_1_Pan18650PF.csv.gz`. Folder and file names keep the original spelling (with spaces), so they can be matched to the authors' documentation.

Columns of every battery CSV:

| Column | Unit | Meaning |
|---|---|---|
| `temp_setpoint_c` | degC | Chamber temperature the test was run at (from the folder name) |
| `trise` | true/false | Test where the chamber started cold and the cell was allowed to warm up |
| `test_type` | text | `charge`, `pause`, `drive_cycle`, `hppc_pulse`, `hppc_discharge`, `discharge_1c`, `c20_ocv`, `test_header`, `eis`, `other` |
| `Time` | s | Time since the start of the file |
| `Voltage` | V | Terminal voltage |
| `Current` | A | Negative = discharge |
| `Ah`, `Wh` | Ah, Wh | Counters, reset at the start of each charge, test or drive cycle (they run across a whole HPPC test) |
| `Power` | W | Negative = discharge |
| `Battery_Temp_degC` | degC | Measured cell case temperature (use this, not the chamber) |
| `Chamber_Temp_degC` | degC | Measured chamber temperature |
| `flag_v_out_of_range` | true/false | Voltage outside 2.45-4.25 V (11 samples, kept) |

`clean/panasonic/battery_index.csv` has one row per original file. The most useful columns:

| Column | Meaning |
|---|---|
| `file`, `clean_file` | Original path and cleaned path (relative to `raw/.../Panasonic 18650PF Data/` and `clean/panasonic/`) |
| `test_date`, `temp_setpoint_c`, `trise`, `test_type` | When and how the test was run |
| `status` | `ok`, or `no_timeseries` for 7 header files without measurements |
| `rows`, `duration_h`, `median_dt_s` | Size and sampling interval (0.1 s for drive cycles, slower for charges and pauses) |
| `v_min`, `v_max`, `i_min`, `i_max`, `ah_discharged`, `wh_discharged` | Summary values |
| `batt_temp_mean`, `batt_temp_min` | Cell temperature during the test |
| `dropped_nan`, `dropped_zero_v`, `duplicate_times` | Rows removed by cleaning |
| `combined_duplicate` | Long file that repeats drive cycles also given as separate files (6 files) |
| `exact_duplicate` | Same measurements saved twice under different names (3 files) |
| `use_for_training` | `ok` and not a duplicate (182 files). Filter on this to avoid counting data twice |

Things to know before using the battery data:

- Capacity at each temperature comes from the HPPC full discharges (`test_type == hppc_discharge`): 2.83 Ah at 25 degC, 2.65 at 10, 2.50 at 0, 2.37 at -10 and 2.24 at -20 (0.3C to 2.5 V).
- The drive cycles at 0, -10 and -20 degC were stopped on purpose after 80, 70 and 60 % depth of discharge, so their Ah is not a capacity.
- The cell aged during the campaign (1C capacity at 25 degC fell from about 2.8 to 2.4 Ah), and the temperatures were tested from warm to cold. Part of the capacity loss at low temperature is ageing.
- The EIS impedance spectra (`.csv` files in the raw folders) are not converted.

## Rebuilding the clean data

```bash
python src/download_weather.py data/raw
python src/download_panasonic.py data/raw/panasonic_18650pf
python src/clean_weather.py .
python src/clean_battery.py .
```

Run from the project root. Needs Python 3.10 and the packages in `requirements.txt`.
