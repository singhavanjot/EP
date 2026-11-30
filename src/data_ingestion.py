"""Module 1: Historical AQI and weather data ingestion with API fallbacks."""

import logging
import os
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
import pandas as pd
import requests
from dotenv import load_dotenv

from config import (
    API_CONFIG,
    CITIES,
    MAX_RETRIES,
    RAW_DATA_DIR,
    REQUEST_TIMEOUT_SECONDS,
    RETRY_BACKOFF_FACTOR,
)

load_dotenv()
logger = logging.getLogger(__name__)

# Per-city diagnostic trail for UI visibility (no secrets included)
_INGESTION_STATUS: Dict[str, Dict[str, str]] = {}


def get_ingestion_status(city: str) -> Dict[str, str]:
    """Return the latest per-provider status messages for a city."""
    return dict(_INGESTION_STATUS.get(city, {}))


def _record_status(city: str, provider: str, message: str) -> None:
    _INGESTION_STATUS.setdefault(city, {})[provider] = message


# Official CPCB National AQI breakpoints: (B_LO, B_HI, I_LO, I_HI)
_PM25_BREAKPOINTS = [
    (0.0, 30.0, 0.0, 50.0),
    (30.0, 60.0, 51.0, 100.0),
    (60.0, 90.0, 101.0, 200.0),
    (90.0, 120.0, 201.0, 300.0),
    (120.0, 250.0, 301.0, 400.0),
    (250.0, 500.0, 401.0, 500.0),
]

_PM10_BREAKPOINTS = [
    (0.0, 50.0, 0.0, 50.0),
    (50.0, 100.0, 51.0, 100.0),
    (100.0, 250.0, 101.0, 200.0),
    (250.0, 350.0, 201.0, 300.0),
    (350.0, 430.0, 301.0, 400.0),
    (430.0, 600.0, 401.0, 500.0),
]


def _compute_sub_index(concentration: float, breakpoints: list) -> float:
    """Compute CPCB pollutant sub-index via piecewise linear interpolation."""
    cp = max(0.0, float(concentration))
    for b_lo, b_hi, i_lo, i_hi in breakpoints:
        if cp <= b_hi:
            return ((i_hi - i_lo) / (b_hi - b_lo)) * (cp - b_lo) + i_lo
    return 500.0


def calculate_cpcb_aqi(pm25: Optional[float] = None, pm10: Optional[float] = None) -> Optional[float]:
    """Calculate CPCB National AQI from PM2.5 and/or PM10 concentrations (ug/m3).

    Uses the official CPCB linear interpolation formula between pollutant breakpoints
    and returns the maximum sub-index across available pollutants.

    Args:
        pm25: PM2.5 concentration in ug/m3.
        pm10: PM10 concentration in ug/m3.

    Returns:
        Calculated CPCB AQI rounded to 1 decimal place (max 500.0), or None if no valid input.
    """
    sub_indices = []
    if pm25 is not None and pd.notna(pm25) and float(pm25) >= 0:
        sub_indices.append(_compute_sub_index(float(pm25), _PM25_BREAKPOINTS))
    if pm10 is not None and pd.notna(pm10) and float(pm10) >= 0:
        sub_indices.append(_compute_sub_index(float(pm10), _PM10_BREAKPOINTS))
    if not sub_indices:
        return None
    return round(min(500.0, max(sub_indices)), 1)


def _get_secret(key: str) -> str:
    """Read an API key from environment variables (.env) or Streamlit Cloud secrets."""
    val = os.getenv(key, "").strip()
    if val:
        return val
    try:
        import streamlit as st

        if key in st.secrets:
            return str(st.secrets[key]).strip()
    except Exception:
        pass
    return ""


def _request_with_retry(
    url: str,
    params: Optional[Dict[str, Any]] = None,
    headers: Optional[Dict[str, str]] = None,
    max_retries: int = MAX_RETRIES,
    timeout: int = REQUEST_TIMEOUT_SECONDS,
) -> Optional[requests.Response]:
    """Execute an HTTP GET request with exponential backoff retries.

    Args:
        url: Target endpoint URL.
        params: Optional query parameters.
        headers: Optional HTTP headers.
        max_retries: Maximum number of attempts.
        timeout: Request timeout in seconds.

    Returns:
        Response object if status is 200 OK, otherwise None.
    """
    for attempt in range(1, max_retries + 1):
        try:
            response = requests.get(
                url,
                params=params,
                headers=headers,
                timeout=timeout,
            )
            if response.status_code == 200:
                return response
            if response.status_code in (401, 403, 404, 410):
                logger.warning("Permanent HTTP %d from %s; skipping retries.", response.status_code, url)
                return None
            if response.status_code == 429:
                logger.warning("Rate-limited (429) on %s (attempt %d/%d).", url, attempt, MAX_RETRIES)
            else:
                logger.warning(
                    "HTTP %d from %s (attempt %d/%d).",
                    response.status_code,
                    url,
                    attempt,
                    MAX_RETRIES,
                )
        except requests.RequestException as exc:
            logger.warning("Request error on %s (attempt %d/%d): %s", url, attempt, MAX_RETRIES, exc)

        if attempt < max_retries:
            sleep_seconds = RETRY_BACKOFF_FACTOR ** attempt
            time.sleep(sleep_seconds)

    return None


def _save_raw_csv(df: pd.DataFrame, city: str, source: str, start_date: str, end_date: str) -> Path:
    """Persist a raw DataFrame to data/raw/{city}_{source}_{daterange}.csv."""
    RAW_DATA_DIR.mkdir(parents=True, exist_ok=True)
    safe_city = city.lower().replace(" ", "_")
    daterange = f"{start_date}_to_{end_date}".replace(":", "-")
    output_path = RAW_DATA_DIR / f"{safe_city}_{source}_{daterange}.csv"
    df.to_csv(output_path, index=False)
    return output_path


def generate_synthetic_data(
    city: str,
    start_date: str,
    end_date: str,
    seed: Optional[int] = None,
) -> pd.DataFrame:
    """Generate realistic hourly AQI and weather data for development and demos.

    Produces diurnal AQI patterns with weekday morning/evening traffic peaks,
    meteorological effects (wind dispersion, humidity), and occasional severe
    episodes.

    Args:
        city: City name (must be in config.CITIES or uses default baseline).
        start_date: Start date string (YYYY-MM-DD).
        end_date: End date string (YYYY-MM-DD).
        seed: Optional random seed for reproducibility.

    Returns:
        DataFrame with columns: timestamp, city, aqi, pm25, pm10, temperature,
        humidity, wind_speed, source.
    """
    city_baselines = {
        "Ludhiana": 155.0,
        "Amritsar": 135.0,
        "Chandigarh": 95.0,
    }
    base_aqi = city_baselines.get(city, 120.0)

    if seed is None:
        seed = sum(ord(ch) for ch in city) + 42
    rng = np.random.default_rng(seed)

    timestamps = pd.date_range(start=start_date, end=end_date, freq="h")
    if len(timestamps) == 0:
        timestamps = pd.date_range(end=pd.Timestamp.now().floor("h"), periods=24 * 14, freq="h")

    n = len(timestamps)
    hours = timestamps.hour.to_numpy()
    weekdays = timestamps.weekday.to_numpy() < 5

    # Diurnal temperature (C), humidity (%), wind_speed (m/s)
    temperature = 22.0 + 7.5 * np.sin((hours - 9) * np.pi / 12) + rng.normal(0, 1.5, n)
    humidity = np.clip(62.0 - 16.0 * np.sin((hours - 9) * np.pi / 12) + rng.normal(0, 4.0, n), 20.0, 98.0)
    wind_speed = np.clip(2.8 + 1.4 * np.sin((hours - 10) * np.pi / 12) + rng.normal(0, 0.7, n), 0.3, 12.0)

    # Traffic-window bump (8-10 AM and 5-8 PM on weekdays)
    morning_peak = (hours >= 8) & (hours < 10) & weekdays
    evening_peak = (hours >= 17) & (hours < 20) & weekdays
    traffic_bump = np.where(morning_peak, 32.0, 0.0) + np.where(evening_peak, 45.0, 0.0)

    # Multi-day synoptic episode wave + weather dispersion
    day_index = np.arange(n) / 24.0
    episode_wave = 35.0 * np.sin(day_index * 2 * np.pi / 5.5) + 20.0 * np.cos(day_index * 2 * np.pi / 11.0)
    weather_effect = -8.5 * (wind_speed - 2.8) + 0.45 * (humidity - 60.0)

    # Occasional severe spike episodes
    spikes = np.where(rng.random(n) < 0.03, rng.uniform(70.0, 160.0, n), 0.0)

    aqi = base_aqi + traffic_bump + episode_wave + weather_effect + spikes + rng.normal(0, 14.0, n)
    aqi = np.clip(np.round(aqi, 1), 18.0, 485.0)

    pm25 = np.clip(np.round(aqi * 0.58 + rng.normal(0, 5.0, n), 1), 5.0, 350.0)
    pm10 = np.clip(np.round(aqi * 1.12 + rng.normal(0, 8.0, n), 1), 10.0, 500.0)

    return pd.DataFrame(
        {
            "timestamp": timestamps,
            "city": city,
            "aqi": aqi,
            "pm25": pm25,
            "pm10": pm10,
            "temperature": np.round(temperature, 1),
            "humidity": np.round(humidity, 1),
            "wind_speed": np.round(wind_speed, 2),
            "source": "synthetic",
        }
    )


def _fetch_cpcb_aqi(city: str, start_date: str, end_date: str) -> Optional[pd.DataFrame]:
    """Attempt to pull AQI records from the CPCB data.gov.in API."""
    cfg = API_CONFIG["cpcb"]
    api_key = _get_secret(cfg["env_var"])
    if not api_key:
        _record_status(city, "CPCB", "Skipped (CPCB_API_KEY not set)")
        logger.info("CPCB API key (%s) not configured; skipping CPCB fetch.", cfg["env_var"])
        return None
    if api_key == "3b01bcb8-0b14-4abf-b6f2-c1bfd384ba69":
        _record_status(city, "CPCB", "Skipped (CPCB_API_KEY is resource ID, not API key)")
        logger.warning("CPCB_API_KEY is set to the dataset resource ID; skipping CPCB fetch.")
        return None

    city_info = CITIES.get(city, {})
    params = {
        "api-key": api_key,
        "format": "json",
        "limit": 1000,
        "filters[city]": city,
    }
    if city_info.get("cpcb_station"):
        params["filters[station]"] = city_info["cpcb_station"]

    resp = _request_with_retry(cfg["base_url"], params=params, max_retries=1, timeout=6)
    if resp is None:
        _record_status(city, "CPCB", "Request failed / unreachable")
        return None

    try:
        records = resp.json().get("records", [])
        if not records:
            logger.warning("CPCB returned 0 records for %s.", city)
            return None

        rows = []
        for rec in records:
            ts = rec.get("last_update") or rec.get("date")
            pollutant_avg = rec.get("pollutant_avg")
            if ts and pollutant_avg is not None:
                rows.append(
                    {
                        "timestamp": pd.to_datetime(ts, errors="coerce"),
                        "city": city,
                        "aqi": pd.to_numeric(pollutant_avg, errors="coerce"),
                        "source": "cpcb",
                    }
                )
        df = pd.DataFrame(rows).dropna(subset=["timestamp", "aqi"])
        if df.empty:
            return None
        mask = (df["timestamp"] >= pd.to_datetime(start_date)) & (
            df["timestamp"] <= pd.to_datetime(end_date) + pd.Timedelta(days=1)
        )
        filtered = df.loc[mask].copy()
        return filtered if not filtered.empty else df
    except Exception as exc:
        logger.warning("Failed parsing CPCB response for %s: %s", city, exc)
        return None


def _fetch_openaq_aqi(city: str, start_date: str, end_date: str) -> Optional[pd.DataFrame]:
    """Fallback AQI pull from the OpenAQ v3 API."""
    cfg = API_CONFIG["openaq"]
    api_key = _get_secret(cfg["env_var"])
    if not api_key:
        _record_status(city, "OpenAQ v3", "Skipped (OPENAQ_API_KEY not set)")
        logger.info("OpenAQ API key (%s) not configured; skipping OpenAQ fetch.", cfg["env_var"])
        return None
    headers = {"X-API-Key": api_key}

    city_info = CITIES.get(city, {})
    candidate_loc_ids = []
    if city_info.get("openaq_location_id"):
        candidate_loc_ids.append(city_info["openaq_location_id"])

    # Also search nearby OpenAQ v3 locations by coordinates in case ID changed
    if city_info.get("lat") and city_info.get("lon"):
        search_resp = _request_with_retry(
            f"{cfg['base_url']}/locations",
            params={
                "coordinates": f"{city_info['lat']},{city_info['lon']}",
                "radius": 25000,
                "limit": 5,
            },
            headers=headers,
        )
        if search_resp is not None:
            for loc in search_resp.json().get("results", []):
                lid = loc.get("id")
                if lid and lid not in candidate_loc_ids:
                    candidate_loc_ids.append(lid)

    if not candidate_loc_ids:
        _record_status(city, "OpenAQ v3", "No OpenAQ locations found")
        return None

    best_df: Optional[pd.DataFrame] = None
    best_loc_id: Optional[int] = None
    fresh_cutoff = pd.to_datetime(end_date) - pd.Timedelta(days=1)

    for location_id in candidate_loc_ids:
        loc_url = f"{cfg['base_url']}/locations/{location_id}/sensors"
        loc_resp = _request_with_retry(loc_url, headers=headers)
        if loc_resp is None:
            continue

        try:
            sensors = loc_resp.json().get("results", [])
            pm25_sensor_id = None
            for s in sensors:
                param = (s.get("parameter") or {}).get("name", "").lower()
                if param == "pm25":
                    pm25_sensor_id = s.get("id")
                    break
            if not pm25_sensor_id:
                continue

            params = {
                "datetime_from": f"{start_date}T00:00:00Z",
                "datetime_to": f"{end_date}T23:59:59Z",
                "limit": 1000,
            }
            # Prefer hourly aggregates (504 rows for 21d) so sub-hourly readings don't hit limit=1000
            results = []
            for endpoint in ("hours", "measurements"):
                meas_url = f"{cfg['base_url']}/sensors/{pm25_sensor_id}/{endpoint}"
                resp = _request_with_retry(meas_url, params=params, headers=headers)
                if resp is not None:
                    results = resp.json().get("results", [])
                    if results:
                        break
            if not results:
                continue

            rows = []
            for item in results:
                ts = (item.get("period") or {}).get("datetimeTo", {}).get("utc")
                val = item.get("value")
                if ts is not None and val is not None:
                    pm25 = float(val)
                    aqi_val = calculate_cpcb_aqi(pm25=pm25)
                    if aqi_val is not None:
                        rows.append(
                            {
                                "timestamp": pd.to_datetime(ts, utc=True).tz_convert("Asia/Kolkata").tz_localize(None),
                                "city": city,
                                "aqi": aqi_val,
                                "pm25": round(pm25, 1),
                                "source": "openaq_v3",
                            }
                        )
            df = pd.DataFrame(rows).dropna(subset=["timestamp", "aqi"])
            if not df.empty:
                if df["timestamp"].max() >= fresh_cutoff:
                    _record_status(city, "OpenAQ v3", f"OK ({len(df)} rows from location {location_id})")
                    return df
                if best_df is None or df["timestamp"].max() > best_df["timestamp"].max():
                    best_df = df
                    best_loc_id = location_id
        except Exception as exc:
            logger.warning("Failed parsing OpenAQ v3 response for %s: %s", city, exc)

    if best_df is not None:
        _record_status(
            city,
            "OpenAQ v3",
            f"OK ({len(best_df)} rows from location {best_loc_id}, latest {best_df['timestamp'].max().strftime('%Y-%m-%d')})",
        )
        return best_df

    _record_status(city, "OpenAQ v3", "0 measurements in date range")
    return None


def _fetch_openweather_aqi(city: str, start_date: str, end_date: str) -> Optional[pd.DataFrame]:
    """Free-tier OpenWeatherMap Air Pollution History fallback."""
    cfg = API_CONFIG["openweather"]
    api_key = _get_secret(cfg["env_var"])
    city_info = CITIES.get(city)
    if not api_key or not city_info:
        _record_status(city, "OWM Air", "Skipped (OPENWEATHER_API_KEY not set)")
        return None

    start_ts = int(datetime.strptime(start_date, "%Y-%m-%d").timestamp())
    end_ts = int(datetime.strptime(end_date, "%Y-%m-%d").timestamp()) + 86399
    params = {
        "lat": city_info["lat"],
        "lon": city_info["lon"],
        "start": start_ts,
        "end": end_ts,
        "appid": api_key,
    }
    resp = _request_with_retry(cfg["air_pollution_url"], params=params)
    if resp is None:
        _record_status(city, "OWM Air", "Request failed / unauthorized")
        return None

    try:
        items = resp.json().get("list", [])
        rows = []
        for item in items:
            dt = pd.to_datetime(item.get("dt"), unit="s", utc=True).tz_convert("Asia/Kolkata").tz_localize(None)
            comps = item.get("components", {})
            pm25 = comps.get("pm2_5")
            pm10 = comps.get("pm10")
            if pm25 is not None or pm10 is not None:
                cpcb_aqi = calculate_cpcb_aqi(pm25=pm25, pm10=pm10)
                if cpcb_aqi is not None:
                    rows.append(
                        {
                            "timestamp": dt,
                            "city": city,
                            "aqi": cpcb_aqi,
                            "pm25": round(float(pm25), 1) if pm25 is not None else None,
                            "pm10": round(float(pm10), 1) if pm10 is not None else None,
                            "source": "openweathermap_air",
                        }
                    )
        df = pd.DataFrame(rows).dropna(subset=["timestamp", "aqi"])
        if not df.empty:
            _record_status(city, "OWM Air", f"OK ({len(df)} rows)")
            return df
        _record_status(city, "OWM Air", "0 rows returned")
        return None
    except Exception as exc:
        _record_status(city, "OWM Air", f"Parse error: {exc}")
        logger.warning("Failed parsing OpenWeatherMap Air Pollution response for %s: %s", city, exc)
        return None


def _fetch_openmeteo_aqi(city: str, start_date: str, end_date: str) -> Optional[pd.DataFrame]:
    """Free Open-Meteo Air Quality API fallback (no API key required)."""
    city_info = CITIES.get(city)
    if not city_info:
        return None

    params = {
        "latitude": city_info["lat"],
        "longitude": city_info["lon"],
        "start_date": start_date,
        "end_date": end_date,
        "hourly": "pm2_5,pm10",
        "timezone": "Asia/Kolkata",
    }
    resp = _request_with_retry(API_CONFIG["openmeteo"]["air_quality_url"], params=params)
    if resp is None:
        _record_status(city, "Open-Meteo AQI", "Request failed")
        return None

    try:
        hourly = resp.json().get("hourly", {})
        times = hourly.get("time", [])
        pm25_list = hourly.get("pm2_5", [])
        pm10_list = hourly.get("pm10", [])
        if not times or not pm25_list:
            _record_status(city, "Open-Meteo AQI", "0 rows returned")
            return None

        df = pd.DataFrame(
            {
                "timestamp": pd.to_datetime(times),
                "city": city,
                "pm25": pd.to_numeric(pm25_list, errors="coerce"),
                "pm10": pd.to_numeric(pm10_list, errors="coerce") if pm10_list else None,
            }
        ).dropna(subset=["timestamp", "pm25"])
        if df.empty:
            _record_status(city, "Open-Meteo AQI", "0 valid PM2.5 rows")
            return None
        df["aqi"] = df.apply(
            lambda r: calculate_cpcb_aqi(pm25=r["pm25"], pm10=r["pm10"] if "pm10" in r else None),
            axis=1,
        )
        df = df.dropna(subset=["aqi"])
        df["source"] = "openmeteo_aqi"
        _record_status(city, "Open-Meteo AQI", f"OK ({len(df)} rows)")
        return df[["timestamp", "city", "aqi", "pm25", "pm10", "source"]]
    except Exception as exc:
        _record_status(city, "Open-Meteo AQI", f"Parse error: {exc}")
        logger.warning("Failed parsing Open-Meteo AQI response for %s: %s", city, exc)
        return None


def _fetch_dharun_aqi(city: str) -> Optional[pd.DataFrame]:
    """Fetch latest official CPCB/PPCB/CPCC station AQI from api.dharun.dev."""
    url = API_CONFIG["dharun"]["base_url"]
    resp = _request_with_retry(url, params={"city": city}, max_retries=2, timeout=10)
    if resp is None:
        _record_status(city, "CPCB Live (dharun.dev)", "Request failed")
        return None

    try:
        stations = resp.json().get("data", [])
        if not stations:
            _record_status(city, "CPCB Live (dharun.dev)", "0 stations returned")
            return None

        # Prefer station matching config cpcb_station, otherwise first valid station
        preferred_name = (CITIES.get(city, {}).get("cpcb_station") or "").lower()
        chosen = None
        for stn in stations:
            if preferred_name and preferred_name in str(stn.get("station", "")).lower():
                chosen = stn
                break
        if chosen is None:
            chosen = stations[0]

        aqi_val = pd.to_numeric(chosen.get("aqi"), errors="coerce")
        if pd.isna(aqi_val):
            _record_status(city, "CPCB Live (dharun.dev)", "No numeric AQI")
            return None

        updated_str = chosen.get("updated")
        ts = pd.to_datetime(updated_str, errors="coerce")
        if pd.isna(ts):
            ts = pd.Timestamp.now()
        ts = ts.floor("h")

        pollutants = chosen.get("pollutants", {})
        pm25 = (pollutants.get("PM2.5") or {}).get("avg")
        pm10 = (pollutants.get("PM10") or {}).get("avg")
        stn_name = chosen.get("station", city)

        _record_status(city, "CPCB Live (dharun.dev)", f"OK (AQI {int(aqi_val)} at {stn_name})")
        return pd.DataFrame(
            [
                {
                    "timestamp": ts,
                    "city": city,
                    "aqi": round(float(aqi_val), 1),
                    "pm25": round(float(pm25), 1) if pm25 is not None else None,
                    "pm10": round(float(pm10), 1) if pm10 is not None else None,
                    "source": "cpcb_live",
                }
            ]
        )
    except Exception as exc:
        _record_status(city, "CPCB Live (dharun.dev)", f"Parse error: {exc}")
        logger.warning("Failed parsing api.dharun.dev response for %s: %s", city, exc)
        return None


def fetch_aqi_data(city: str, start_date: str, end_date: str) -> pd.DataFrame:
    """Fetch historical AQI data with CPCB -> OpenAQ v3 -> OWM Air -> Open-Meteo -> synthetic fallback.

    Args:
        city: Target city name.
        start_date: Start date string (YYYY-MM-DD).
        end_date: End date string (YYYY-MM-DD).

    Returns:
        DataFrame containing timestamp, city, aqi, and source columns.
    """
    df = _fetch_cpcb_aqi(city, start_date, end_date)
    source = "cpcb"

    if df is None:
        df = _fetch_openaq_aqi(city, start_date, end_date)
        source = "openaq"

    if df is None:
        df = _fetch_openweather_aqi(city, start_date, end_date)
        source = "openweathermap_air"

    if df is None:
        df = _fetch_openmeteo_aqi(city, start_date, end_date)
        source = "openmeteo_aqi"
    elif df["timestamp"].max() < pd.to_datetime(end_date) - pd.Timedelta(days=1):
        # Backfill stale station tail (e.g., station outage) with OWM Air / Open-Meteo AQI
        last_ts = df["timestamp"].max()
        tail_start = last_ts.strftime("%Y-%m-%d")
        tail_df = _fetch_openweather_aqi(city, tail_start, end_date) or _fetch_openmeteo_aqi(city, tail_start, end_date)
        if tail_df is not None and not tail_df.empty:
            tail_df = tail_df[tail_df["timestamp"] > last_ts].copy()
            if not tail_df.empty:
                tail_src = str(tail_df["source"].iloc[0])
                df = pd.concat([df, tail_df], ignore_index=True)
                df["source"] = f"{source}+{tail_src}"
                source = f"{source}+{tail_src}"

    if df is None:
        logger.info("Using synthetic AQI fallback for %s (%s to %s).", city, start_date, end_date)
        synth = generate_synthetic_data(city, start_date, end_date)
        df = synth[["timestamp", "city", "aqi", "pm25", "pm10", "source"]].copy()
        source = "synthetic"

    # Overlay latest official CPCB/PPCB station reading from api.dharun.dev
    live_df = _fetch_dharun_aqi(city)
    if live_df is not None and not live_df.empty:
        live_ts = live_df["timestamp"].iloc[0]
        df = df[df["timestamp"] != live_ts]
        df = pd.concat([df, live_df], ignore_index=True).sort_values("timestamp").reset_index(drop=True)
        source = f"{source}+cpcb_live" if source != "cpcb_live" else "cpcb_live"
        df["source"] = source

    _save_raw_csv(df, city, f"aqi_{source}", start_date, end_date)
    return df


def fetch_weather_data(city: str, start_date: str, end_date: str) -> pd.DataFrame:
    """Fetch historical weather data via Open-Meteo (free) with OWM free-tier and synthetic fallbacks.

    Args:
        city: Target city name.
        start_date: Start date string (YYYY-MM-DD).
        end_date: End date string (YYYY-MM-DD).

    Returns:
        DataFrame with timestamp, city, temperature, humidity, wind_speed, source.
    """
    cfg = API_CONFIG["openweather"]
    api_key = _get_secret(cfg["env_var"])
    city_info = CITIES.get(city)

    # Primary historical weather: Open-Meteo Archive (free, hourly, no key required)
    if city_info:
        om_params = {
            "latitude": city_info["lat"],
            "longitude": city_info["lon"],
            "start_date": start_date,
            "end_date": end_date,
            "hourly": "temperature_2m,relative_humidity_2m,wind_speed_10m",
            "timezone": "Asia/Kolkata",
        }
        om_resp = _request_with_retry(API_CONFIG["openmeteo"]["base_url"], params=om_params)
        if om_resp is not None:
            try:
                hourly = om_resp.json().get("hourly", {})
                times = hourly.get("time", [])
                if times:
                    om_df = pd.DataFrame(
                        {
                            "timestamp": pd.to_datetime(times),
                            "city": city,
                            "temperature": hourly.get("temperature_2m"),
                            "humidity": hourly.get("relative_humidity_2m"),
                            "wind_speed": hourly.get("wind_speed_10m"),
                            "source": "openmeteo",
                        }
                    ).dropna(subset=["timestamp"])
                    if not om_df.empty:
                        _record_status(city, "Open-Meteo Weather", f"OK ({len(om_df)} rows)")
                        _save_raw_csv(om_df, city, "weather_openmeteo", start_date, end_date)
                        return om_df
            except Exception as exc:
                _record_status(city, "Open-Meteo Weather", f"Parse error: {exc}")
                logger.warning("Failed parsing Open-Meteo response for %s: %s", city, exc)

    # Free-tier OpenWeatherMap fallback (/data/2.5/forecast)
    if api_key and city_info:
        params = {
            "lat": city_info["lat"],
            "lon": city_info["lon"],
            "units": "metric",
            "appid": api_key,
        }
        resp = _request_with_retry(cfg["base_url"], params=params)
        if resp is not None:
            try:
                items = resp.json().get("list", [])
                rows = []
                for item in items:
                    dt = pd.to_datetime(item.get("dt"), unit="s", utc=True)
                    local_dt = dt.tz_convert("Asia/Kolkata").tz_localize(None)
                    main = item.get("main", {})
                    wind = item.get("wind", {})
                    rows.append(
                        {
                            "timestamp": local_dt,
                            "city": city,
                            "temperature": main.get("temp"),
                            "humidity": main.get("humidity"),
                            "wind_speed": wind.get("speed"),
                            "source": "openweathermap",
                        }
                    )
                df = pd.DataFrame(rows).dropna(subset=["timestamp"])
                if not df.empty:
                    _record_status(city, "OWM Weather", f"OK ({len(df)} rows)")
                    _save_raw_csv(df, city, "weather_openweathermap", start_date, end_date)
                    return df
            except Exception as exc:
                _record_status(city, "OWM Weather", f"Parse error: {exc}")
                logger.warning("Failed parsing OpenWeatherMap response for %s: %s", city, exc)
        else:
            _record_status(city, "OWM Weather", "Request failed")

    synth = generate_synthetic_data(city, start_date, end_date)
    weather_df = synth[["timestamp", "city", "temperature", "humidity", "wind_speed", "source"]].copy()
    _save_raw_csv(weather_df, city, "weather_synthetic", start_date, end_date)
    return weather_df
