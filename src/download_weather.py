"""Download the hourly weather data for Naryn, 2015-2024 (one file per year and source).

  NASA POWER  hourly API, community RE, point 41.43 N 75.99 E      -> data/raw/nasa_power/
  ERA5-Land   Open-Meteo archive API, models=era5_land             -> data/raw/era5_land/
  ERA5        Open-Meteo archive API, models=era5 (radiation etc.) -> data/raw/era5/
  Station     Naryn WMO 36974, Meteostat bulk files (validation)   -> data/raw/station_naryn/

Files that already exist are skipped. Usage: python download_weather.py <raw_dir>
"""
import sys
import time
import urllib.request
from pathlib import Path

LAT, LON = 41.43, 75.99
YEARS = range(2015, 2025)
HEADERS = {"User-Agent": "Mozilla/5.0 (X11; Linux x86_64) python-urllib"}

NASA = ("https://power.larc.nasa.gov/api/temporal/hourly/point?parameters="
        "ALLSKY_SFC_SW_DWN,CLRSKY_SFC_SW_DWN,ALLSKY_SFC_SW_DNI,ALLSKY_SFC_SW_DIFF,ALLSKY_KT,"
        "T2M,RH2M,WS10M,PRECTOTCORR,PS&community=RE&longitude={lon}&latitude={lat}"
        "&start={y}0101&end={y}1231&format=CSV&time-standard=UTC")
OPEN_METEO = ("https://archive-api.open-meteo.com/v1/archive?latitude={lat}&longitude={lon}"
              "&start_date={y}-01-01&end_date={y}-12-31&hourly={vars}&models={model}"
              "&timezone=GMT&format=csv")
ERA5L_VARS = ("temperature_2m,shortwave_radiation,direct_radiation,diffuse_radiation,snow_depth,"
              "snowfall,precipitation,wind_speed_10m")
ERA5_VARS = ("temperature_2m,shortwave_radiation,direct_radiation,diffuse_radiation,snow_depth,"
             "snowfall,precipitation,cloud_cover,wind_speed_10m")
# Observations only: the default Meteostat files fill gaps with model values.
STATION = ["https://bulk.meteostat.net/v2/hourly/obs/36974.csv.gz",
           "https://bulk.meteostat.net/v2/daily/obs/36974.csv.gz"]


def fetch(url, dest):
    if dest.exists() and dest.stat().st_size > 0:
        return "exists"
    for attempt in range(3):
        try:
            req = urllib.request.Request(url, headers=HEADERS)
            with urllib.request.urlopen(req, timeout=120) as r:
                data = r.read()
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(data)
            return f"{len(data) / 1e3:.0f} kB"
        except Exception as e:  # network hiccup: retry
            err = e
            time.sleep(3)
    return f"FAILED ({err})"


def main(raw):
    raw = Path(raw)
    jobs = []
    for y in YEARS:
        jobs.append((NASA.format(lat=LAT, lon=LON, y=y),
                     raw / "nasa_power" / f"nasa_power_naryn_hourly_{y}.csv"))
        jobs.append((OPEN_METEO.format(lat=LAT, lon=LON, y=y, vars=ERA5L_VARS, model="era5_land"),
                     raw / "era5_land" / f"era5_land_naryn_hourly_{y}.csv"))
        jobs.append((OPEN_METEO.format(lat=LAT, lon=LON, y=y, vars=ERA5_VARS, model="era5"),
                     raw / "era5" / f"era5_naryn_hourly_{y}.csv"))
    for url in STATION:
        kind = url.split("/")[-3]
        jobs.append((url, raw / "station_naryn" / f"{kind}_obs_36974.csv.gz"))
    for url, dest in jobs:
        print(f"{dest.relative_to(raw)!s:52} {fetch(url, dest)}")
        if "open-meteo" in url:
            time.sleep(1)  # be polite to the free API


if __name__ == "__main__":
    main(sys.argv[1])
