"""Rainfall & Terrain Analysis - SINGLE-FILE version: features 1-5 (no other project files needed).
Run with:  streamlit run Adi.py
Needs:     pip install streamlit requests pandas numpy plotly pydeck
Theme:     Add .streamlit/config.toml next to this file for the dark GIS palette.
"""
import math
import os
import re
import smtplib
import ssl
from datetime import datetime, timedelta, timezone
from email.message import EmailMessage

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import pydeck as pdk
import requests
import streamlit as st

# ======================= Step 1: location lookup =======================
GEOCODING_URL = "https://geocoding-api.open-meteo.com/v1/search"


def search_locations(query: str, max_results: int = 5) -> list[dict]:
    """Return matching places as dicts: name, region, country, latitude, longitude.

    Returns an empty list if nothing matches. Raises RuntimeError on network/API failure.
    """
    query = query.strip()
    if len(query) < 2:
        return []
    try:
        resp = requests.get(
            GEOCODING_URL,
            params={"name": query, "count": max_results, "language": "en", "format": "json"},
            timeout=10,
        )
        resp.raise_for_status()
    except requests.RequestException as exc:
        raise RuntimeError(f"Could not reach the location service: {exc}") from exc

    results = resp.json().get("results", [])
    return [
        {
            "name": r.get("name", ""),
            "region": r.get("admin1", ""),
            "country": r.get("country", ""),
            "latitude": r["latitude"],
            "longitude": r["longitude"],
        }
        for r in results
    ]


def label(place: dict) -> str:
    """Human-readable label, e.g. 'Pune, Maharashtra, India'."""
    parts = [place["name"], place["region"], place["country"]]
    return ", ".join(p for p in parts if p)


# ======================= Step 2: fetch forecast ========================
FORECAST_URL = "https://api.open-meteo.com/v1/forecast"


class ForecastError(Exception):
    """Raised when the forecast cannot be fetched or is unusable."""


def fetch_forecast(latitude: float, longitude: float, days: int = 3) -> dict:
    """Fetch hourly precipitation (mm) and precipitation probability (%).

    Returns a dict:
        hourly   -> {"time": [...], "precipitation": [...], "precipitation_probability": [...]}
        timezone -> timezone name of the location, e.g. "Asia/Kolkata"
        fetched_at -> UTC time (ISO text) when the data was downloaded
    Raises ForecastError with a user-friendly message on any problem.
    """
    params = {
        "latitude": latitude,
        "longitude": longitude,
        "hourly": "precipitation,precipitation_probability",
        "forecast_days": days,
        "timezone": "auto",
    }
    try:
        resp = requests.get(FORECAST_URL, params=params, timeout=15)
    except requests.Timeout as exc:
        raise ForecastError("The weather service took too long to respond. Please try again.") from exc
    except requests.RequestException as exc:
        raise ForecastError("Could not connect to the weather service. Check your internet.") from exc

    if resp.status_code == 429:
        raise ForecastError("Too many requests to the weather service. Wait a minute and retry.")
    if resp.status_code != 200:
        raise ForecastError(f"Weather service returned an error (code {resp.status_code}).")

    try:
        data = resp.json()
    except ValueError as exc:
        raise ForecastError("Weather service sent an unreadable response.") from exc

    hourly = data.get("hourly")
    if not hourly or "time" not in hourly or "precipitation" not in hourly:
        raise ForecastError("Forecast data has no rainfall information for this location.")

    return {
        "hourly": hourly,
        "timezone": data.get("timezone", "UTC"),
        "fetched_at": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
    }


# ======================= Step 3: process data ==========================
class ProcessingError(Exception):
    """Raised when the forecast data is unusable."""


def build_dataframe(forecast: dict) -> pd.DataFrame:
    """Turn the raw forecast into a table: time, rain_mm, rain_prob_pct.

    - Missing or negative rain values are treated as missing, counted in
      df.attrs["missing_hours"], and replaced with 0 so totals still work.
    - Probability is optional; if the API did not send it, the column is empty.
    """
    hourly = forecast.get("hourly", {})
    times = hourly.get("time", [])
    rain = hourly.get("precipitation", [])
    prob = hourly.get("precipitation_probability") or [None] * len(times)

    if not times or len(times) != len(rain) or len(times) != len(prob):
        raise ProcessingError("Forecast data is incomplete or its columns do not match.")

    df = pd.DataFrame({
        "time": pd.to_datetime(times, errors="coerce"),
        "rain_mm": pd.to_numeric(pd.Series(rain), errors="coerce"),
        "rain_prob_pct": pd.to_numeric(pd.Series(prob), errors="coerce"),
    })

    df = df.dropna(subset=["time"]).reset_index(drop=True)
    if df.empty:
        raise ProcessingError("No valid forecast times were found.")

    df.loc[df["rain_mm"] < 0, "rain_mm"] = float("nan")
    df.attrs["missing_hours"] = int(df["rain_mm"].isna().sum())
    df["rain_mm"] = df["rain_mm"].fillna(0.0).round(2)
    return df


def summarize(df: pd.DataFrame) -> dict:
    """Totals the later steps need."""
    peak = df.loc[df["rain_mm"].idxmax()]
    daily = (
        df.groupby(df["time"].dt.date)["rain_mm"].sum().round(2)
        .rename_axis("date").reset_index(name="rain_mm")
    )
    return {
        "total_mm": round(float(df["rain_mm"].sum()), 2),
        "max_hourly_mm": round(float(peak["rain_mm"]), 2),
        "peak_time": peak["time"],
        "rainy_hours": int((df["rain_mm"] > 0).sum()),
        "max_daily_mm": round(float(daily["rain_mm"].max()), 2),
        "daily": daily,
        "missing_hours": df.attrs.get("missing_hours", 0),
    }


# ======================= Step 4: assess rainfall =======================
NO_LIGHT = "No / Light"
MODERATE = "Moderate"
HEAVY = "Heavy"

DEFAULT_THRESHOLDS = {"moderate_min_mm": 15.6, "heavy_min_mm": 64.5}


class ThresholdError(ValueError):
    """Raised when the configured thresholds do not make sense."""


def validate_thresholds(t: dict) -> None:
    if t["moderate_min_mm"] <= 0:
        raise ThresholdError("The moderate limit must be greater than 0 mm.")
    if t["heavy_min_mm"] <= t["moderate_min_mm"]:
        raise ThresholdError("The heavy limit must be higher than the moderate limit.")


def classify(rain_mm: float, t: dict = DEFAULT_THRESHOLDS) -> str:
    """Category for one daily rainfall total in mm."""
    if rain_mm >= t["heavy_min_mm"]:
        return HEAVY
    if rain_mm >= t["moderate_min_mm"]:
        return MODERATE
    return NO_LIGHT


def assess(summary: dict, t: dict = DEFAULT_THRESHOLDS) -> dict:
    """Classify each day and the whole period (based on the wettest day)."""
    validate_thresholds(t)
    daily = summary["daily"].copy()
    daily["category"] = daily["rain_mm"].apply(lambda mm: classify(mm, t))
    worst = daily.loc[daily["rain_mm"].idxmax()]
    return {
        "category": classify(float(worst["rain_mm"]), t),
        "basis_mm": float(worst["rain_mm"]),
        "basis_date": worst["date"],
        "daily": daily,
        "thresholds": dict(t),
    }


# ======================= Demo data =====================================
_EVENT_MM = [5, 9, 14, 18, 14, 9, 5]
_EVENT_START_HOUR = 14


def make_demo_forecast(days: int = 3) -> dict:
    start = datetime.now().replace(hour=0, minute=0, second=0, microsecond=0)
    event_day = 1 if days > 1 else 0
    times, rain, prob = [], [], []
    for i in range(days * 24):
        t = start + timedelta(hours=i)
        times.append(t.strftime("%Y-%m-%dT%H:00"))
        day, hour = divmod(i, 24)
        k = hour - _EVENT_START_HOUR
        if day == event_day and 0 <= k < len(_EVENT_MM):
            rain.append(float(_EVENT_MM[k]))
            prob.append(90)
        else:
            rain.append(0.0)
            prob.append(10)
    return {
        "hourly": {"time": times, "precipitation": rain, "precipitation_probability": prob},
        "timezone": "Demo",
        "fetched_at": "sample data (not a real forecast)",
    }


# ======================= Step 5: heavy-rain alert + email ==============
SAFETY_TIPS = [
    "Avoid travelling through low-lying or waterlogged areas.",
    "Move vehicles and valuables away from flood-prone spots.",
    "Keep phones charged and emergency contacts handy.",
    "Follow instructions from your local authority and official weather warnings.",
]


class AlertError(Exception):
    """Raised when the alert email cannot be sent."""


def check_alert(daily: pd.DataFrame, summary: dict, threshold_mm: float) -> dict:
    """Alert triggers when any day's forecast rain reaches the alert threshold."""
    hit = daily[daily["rain_mm"] >= threshold_mm]
    worst = daily.loc[daily["rain_mm"].idxmax()]
    return {
        "triggered": not hit.empty,
        "threshold_mm": threshold_mm,
        "days": [(str(r["date"]), float(r["rain_mm"])) for _, r in hit.iterrows()],
        "worst_date": str(worst["date"]),
        "worst_mm": float(worst["rain_mm"]),
        "peak_hour_mm": summary["max_hourly_mm"],
        "peak_time": summary["peak_time"],
    }


def build_email(place: str, alert: dict, fetched_at: str, demo: bool = False) -> tuple[str, str]:
    """Subject and plain-text body for the alert email."""
    tag = "[DEMO - sample data] " if demo else ""
    subject = f"{tag}Heavy rainfall alert for {place}"
    lines = [
        f"{tag}HEAVY RAINFALL ALERT - {place}",
        "",
        f"Forecast rain of {alert['worst_mm']} mm is expected on {alert['worst_date']}, "
        f"which reaches the alert limit of {alert['threshold_mm']} mm per day.",
        f"Heaviest hour: {alert['peak_hour_mm']} mm around "
        f"{alert['peak_time'].strftime('%d %b %Y, %H:%M')}.",
        "",
        "Days at or above the limit:",
    ]
    lines += [f"  - {d}: {mm} mm" for d, mm in alert["days"]]
    lines += ["", "Precautions:"] + [f"  - {tip}" for tip in SAFETY_TIPS]
    lines += [
        "",
        f"Forecast data last updated: {fetched_at}.",
        "This is an automated forecast estimate, not an official warning, and the "
        "alert limit is a project setting, not a universal standard.",
    ]
    return subject, "\n".join(lines)


def valid_email(address: str) -> bool:
    return bool(re.fullmatch(r"[^@\s]+@[^@\s]+\.[^@\s]+", address.strip()))


def get_email_settings() -> dict | None:
    """Read SMTP login from .streamlit/secrets.toml ([email]) or environment variables."""
    try:
        sec = st.secrets["email"]
        if sec.get("sender") and sec.get("password"):
            return {
                "sender": sec["sender"],
                "password": sec["password"],
                "host": sec.get("host", "smtp.gmail.com"),
                "port": int(sec.get("port", 465)),
            }
    except Exception:
        pass
    sender, password = os.getenv("RAIN_ALERT_EMAIL"), os.getenv("RAIN_ALERT_PASSWORD")
    if sender and password:
        return {
            "sender": sender,
            "password": password,
            "host": os.getenv("RAIN_ALERT_SMTP_HOST", "smtp.gmail.com"),
            "port": int(os.getenv("RAIN_ALERT_SMTP_PORT", "465")),
        }
    return None


def send_email(settings: dict, recipient: str, subject: str, body: str) -> None:
    """Send one email over SMTP. Raises AlertError with a friendly message on failure."""
    if not valid_email(recipient):
        raise AlertError("Please enter a valid email address.")
    msg = EmailMessage()
    msg["From"], msg["To"], msg["Subject"] = settings["sender"], recipient.strip(), subject
    msg.set_content(body)
    try:
        if settings["port"] == 465:
            server = smtplib.SMTP_SSL(
                settings["host"], 465, context=ssl.create_default_context(), timeout=20
            )
        else:
            server = smtplib.SMTP(settings["host"], settings["port"], timeout=20)
            server.starttls(context=ssl.create_default_context())
        with server:
            server.login(settings["sender"], settings["password"])
            server.send_message(msg)
    except smtplib.SMTPAuthenticationError as exc:
        raise AlertError(
            "Email login failed. For Gmail, use an App Password "
            "(requires 2-step verification), not your normal password."
        ) from exc
    except smtplib.SMTPRecipientsRefused as exc:
        raise AlertError("The email server rejected the recipient address.") from exc
    except smtplib.SMTPException as exc:
        raise AlertError(f"The email could not be sent ({exc.__class__.__name__}).") from exc
    except OSError as exc:
        raise AlertError("Could not connect to the email server. Check your internet.") from exc


# ======================= Feature 2: elevation backend =======================
ELEVATION_URL = "https://api.open-meteo.com/v1/elevation"
BATCH_SIZE = 100
KM_PER_DEG = 111.32


class ElevationError(Exception):
    """Raised when elevation data cannot be fetched or is unusable."""


def build_grid(lat: float, lon: float, radius_km: float, n: int):
    """Square n x n grid centred on (lat, lon). Returns lats (S->N), lons (W->E), cell size in m."""
    half_lat = radius_km / KM_PER_DEG
    half_lon = radius_km / (KM_PER_DEG * max(math.cos(math.radians(lat)), 0.01))
    lats = np.linspace(lat - half_lat, lat + half_lat, n)
    lons = np.linspace(lon - half_lon, lon + half_lon, n)
    cell_m = 2 * radius_km * 1000 / (n - 1)
    return lats, lons, cell_m


def fetch_elevation_grid(lats: np.ndarray, lons: np.ndarray) -> np.ndarray:
    """Download elevation (m) for every grid point. Returns array shape (len(lats), len(lons))."""
    lon_g, lat_g = np.meshgrid(lons, lats)
    flat_lat, flat_lon = lat_g.ravel(), lon_g.ravel()
    values: list = []
    for i in range(0, flat_lat.size, BATCH_SIZE):
        chunk_lat, chunk_lon = flat_lat[i:i + BATCH_SIZE], flat_lon[i:i + BATCH_SIZE]
        params = {
            "latitude": ",".join(f"{v:.5f}" for v in chunk_lat),
            "longitude": ",".join(f"{v:.5f}" for v in chunk_lon),
        }
        try:
            resp = requests.get(ELEVATION_URL, params=params, timeout=15)
        except requests.Timeout as exc:
            raise ElevationError("The elevation service took too long to respond. Try again.") from exc
        except requests.RequestException as exc:
            raise ElevationError("Could not connect to the elevation service. Check your internet.") from exc
        if resp.status_code == 429:
            raise ElevationError("Too many requests to the elevation service. Wait a minute and retry.")
        if resp.status_code != 200:
            raise ElevationError(f"Elevation service returned an error (code {resp.status_code}).")
        try:
            elev = resp.json().get("elevation")
        except ValueError as exc:
            raise ElevationError("Elevation service sent an unreadable response.") from exc
        if not elev or len(elev) != len(chunk_lat):
            raise ElevationError("Elevation data is incomplete for this location.")
        values.extend(elev)

    z = np.array([np.nan if v is None else v for v in values], dtype=float)
    if np.isnan(z).all():
        raise ElevationError("No elevation data is available for this location.")
    z[np.isnan(z)] = np.nanmean(z)
    return z.reshape(len(lats), len(lons))


def make_demo_dem(n: int) -> np.ndarray:
    """Synthetic terrain (hills, a river valley and a basin) for demo mode."""
    x = np.linspace(-1, 1, n)
    X, Y = np.meshgrid(x, x)
    z = 540 + 40 * X + 25 * Y
    z += 110 * np.exp(-((X + 0.6) ** 2 + (Y - 0.5) ** 2) / 0.15)
    z += 70 * np.exp(-((X - 0.7) ** 2 + (Y + 0.6) ** 2) / 0.10)
    z -= 35 * np.exp(-((X - 0.1) ** 2 + (Y + 0.1) ** 2) / 0.05)
    z -= 20 * np.exp(-((Y - 0.3 * np.sin(2.5 * X)) ** 2) / 0.02)
    z += np.random.default_rng(1).normal(0, 0.4, z.shape)
    return z


def _smooth(z: np.ndarray) -> np.ndarray:
    r, c = z.shape
    p = np.pad(z, 1, mode="edge")
    return sum(p[i:i + r, j:j + c] for i in range(3) for j in range(3)) / 9.0


def flow_accumulation(z: np.ndarray, cell_m: float):
    """D8 flow accumulation. Returns (cells draining through each cell, interior sinks mask)."""
    zf = _smooth(z) + np.random.default_rng(0).normal(0, 1e-3, z.shape)
    rows, cols = zf.shape
    acc = np.ones_like(zf)
    sinks = np.zeros(zf.shape, dtype=bool)
    for idx in np.argsort(-zf, axis=None):
        r, c = divmod(int(idx), cols)
        best, br, bc = 0.0, -1, -1
        for dr in (-1, 0, 1):
            for dc in (-1, 0, 1):
                if dr == 0 and dc == 0:
                    continue
                rr, cc = r + dr, c + dc
                if 0 <= rr < rows and 0 <= cc < cols:
                    dist = cell_m * (1.4142 if dr and dc else 1.0)
                    drop = (zf[r, c] - zf[rr, cc]) / dist
                    if drop > best:
                        best, br, bc = drop, rr, cc
        if br < 0:
            if 0 < r < rows - 1 and 0 < c < cols - 1:
                sinks[r, c] = True
        else:
            acc[br, bc] += acc[r, c]
    return acc, sinks


def analyze(z, lats, lons, cell_m, low_pct=20.0, flat_deg=3.0) -> dict:
    """Slope, relief, low-lying mask and water-accumulation risk for the grid."""
    n = z.shape[0]
    gy, gx = np.gradient(z, cell_m)
    slope = np.degrees(np.arctan(np.hypot(gx, gy)))
    aspect = np.arctan2(-gx, -gy)
    zen, az, s = np.radians(45), np.radians(315), np.radians(slope)
    hill = np.clip(np.cos(zen) * np.cos(s) + np.sin(zen) * np.sin(s) * np.cos(az - aspect), 0, 1)

    thr = float(np.percentile(z, low_pct))
    low = z <= thr

    acc, sinks = flow_accumulation(z, cell_m)
    rank = z.ravel().argsort().argsort().reshape(z.shape) / max(z.size - 1, 1)
    lowness = 1 - rank
    flatness = np.clip(1 - slope / (2 * flat_deg), 0, 1)
    acc_n = np.log(acc) / max(np.log(acc.max()), 1e-9)
    score = 0.45 * lowness + 0.25 * flatness + 0.30 * acc_n
    risk = np.where(sinks | (score >= 0.65), "High", np.where(score >= 0.50, "Medium", "Low"))

    lon_g, lat_g = np.meshgrid(lons, lats)
    cells = pd.DataFrame({
        "lat": lat_g.ravel(),
        "lon": lon_g.ravel(),
        "elev": z.ravel().round(1),
        "slope": slope.ravel().round(1),
        "flow_cells": acc.ravel().astype(int),
        "score": score.ravel().round(2),
        "risk": risk.ravel(),
        "low_lying": low.ravel(),
        "sink": sinks.ravel(),
    })
    c = n // 2
    stats = {
        "center_elev": float(z[c, c]),
        "min": float(z.min()),
        "max": float(z.max()),
        "mean": float(z.mean()),
        "relief": float(z.max() - z.min()),
        "mean_slope": float(slope.mean()),
        "max_slope": float(slope.max()),
        "low_threshold": thr,
        "low_area_pct": float(low.mean() * 100),
        "below_center_pct": float((z < z[c, c]).mean() * 100),
        "high_risk_pct": float((risk == "High").mean() * 100),
        "medium_risk_pct": float((risk == "Medium").mean() * 100),
        "sink_count": int(sinks.sum()),
        "center_risk": str(risk[c, c]),
    }
    return {
        "z": z, "slope": slope, "hill": hill, "acc": acc, "score": score,
        "risk": risk, "low": low, "sinks": sinks, "cells": cells, "stats": stats, "thr": thr,
    }


def colorize(values, stops, vmin, vmax, alpha=255) -> list:
    """Map values to [r, g, b, a] lists using colour stops [(0..1, (r, g, b)), ...]."""
    t = np.clip((np.asarray(values, float) - vmin) / max(vmax - vmin, 1e-9), 0, 1)
    pos = [p for p, _ in stops]
    rgb = [np.interp(t, pos, [col[k] for _, col in stops]) for k in range(3)]
    a = np.broadcast_to(np.asarray(alpha, float), t.shape)
    return np.stack(rgb + [a], axis=1).round().astype(int).tolist()


# ======================= Feature 2: elevation maps and graphs =======================
TERRAIN = [
    (0, (46, 125, 50)), (0.3, (163, 196, 80)), (0.55, (238, 220, 130)),
    (0.8, (166, 116, 74)), (1, (245, 245, 245)),
]
DEPTH = [(0, (198, 219, 239)), (0.5, (66, 146, 198)), (1, (8, 48, 107))]
RISK_COLORS = {"High": [214, 39, 40, 210], "Medium": [255, 152, 0, 180], "Low": [0, 0, 0, 0]}
TOOLTIP = {"text": "Elevation: {elev} m\nSlope: {slope}°\nWater-accumulation risk: {risk}"}


@st.cache_data(show_spinner=False, ttl=3600)
def load_dem(lat, lon, radius_km, n):
    lats, lons, cell_m = build_grid(lat, lon, radius_km, n)
    return lats, lons, cell_m, fetch_elevation_grid(lats, lons)


@st.cache_data(show_spinner=False, ttl=600)
def _cached_forecast(lat: float, lon: float, days: int) -> dict:
    return fetch_forecast(lat, lon, days)


@st.cache_data(show_spinner=False, ttl=600)
def _cached_search_locations(query: str, max_results: int = 5) -> list[dict]:
    return search_locations(query, max_results)


# ======================= Native UI / Theme Helpers =======================
DEMO_PLACE = {
    "name": "Demo City",
    "region": "Sample data",
    "country": "",
    "latitude": 0.0,
    "longitude": 0.0,
}

_PLOT_BG = "rgba(17, 24, 39, 0.72)"
_GRID_COLOR = "rgba(148, 163, 184, 0.16)"
_AXIS_LINE = "rgba(148, 163, 184, 0.28)"
_TEXT_COLOR = "#e2e8f0"


def _style_fig(
    fig: go.Figure,
    title: str | None = None,
    height: int = 360,
    margin: dict | None = None,
    **layout_kw,
) -> go.Figure:
    base_margin = dict(l=12, r=12, t=44 if title else 16, b=12)
    if margin:
        base_margin.update(margin)
    fig.update_layout(
        template="plotly_dark",
        title=dict(text=title, x=0.0, xanchor="left", font=dict(size=14, color="#f1f5f9")) if title else None,
        height=height,
        margin=base_margin,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor=_PLOT_BG,
        font=dict(color=_TEXT_COLOR, size=12),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1.0, bgcolor="rgba(0,0,0,0)"),
        xaxis=dict(gridcolor=_GRID_COLOR, zerolinecolor=_AXIS_LINE),
        yaxis=dict(gridcolor=_GRID_COLOR, zerolinecolor=_AXIS_LINE),
    )
    if layout_kw:
        fig.update_layout(**layout_kw)
    return fig


def _badge(text: str, color: str = "blue", icon: str | None = None) -> None:
    if hasattr(st, "badge"):
        st.badge(text, color=color, icon=icon)
    else:
        st.caption(text)


def _segmented(label_text: str, options: list, default=None, key: str | None = None, help_text: str | None = None):
    fallback = options[0] if default is None else default
    if hasattr(st, "segmented_control"):
        val = st.segmented_control(label_text, options, default=fallback, key=key, help=help_text)
        return fallback if val is None else val
    idx = options.index(fallback) if fallback in options else 0
    return st.radio(label_text, options, index=idx, horizontal=True, key=key, help=help_text)


def _multi_pills(label_text: str, options: list, default: list | None = None, key: str | None = None, help_text: str | None = None) -> list:
    init = list(options) if default is None else list(default)
    if hasattr(st, "pills"):
        val = st.pills(label_text, options, selection_mode="multi", default=init, key=key, help=help_text)
        return list(val) if val is not None else []
    return st.multiselect(label_text, options, default=init, key=key, help=help_text)


def _metric_card(parent, title: str, value: str, delta: str | None = None, delta_color: str = "normal", help_text: str | None = None) -> None:
    with parent.container(border=True):
        st.metric(title, value, delta=delta, delta_color=delta_color, help=help_text)


def _render_module_header(title: str, subtitle: str, demo: bool) -> None:
    h_col, b_col = st.columns([6, 1], vertical_alignment="center")
    with h_col:
        st.header(title)
        st.caption(subtitle)
    with b_col:
        if demo:
            _badge("Demo data", color="orange", icon=":material/science:")
        else:
            _badge("Live API", color="green", icon=":material/satellite_alt:")


def _render_handoff_banner(title: str, body: str, target_key: str | None = None, target_label: str | None = None) -> None:
    pages = st.session_state.get("_nav_pages", {})
    with st.container(border=True):
        c_txt, c_btn = st.columns([4.5, 1.5], vertical_alignment="center")
        with c_txt:
            st.markdown(f"**{title}**")
            st.caption(body)
        with c_btn:
            if target_key and target_key in pages:
                st.page_link(pages[target_key], label=target_label or "Next step", icon=":material/arrow_forward:")


def _enable_demo_cb() -> None:
    st.session_state["demo_mode"] = True


def _clear_site_cb() -> None:
    st.session_state["location"] = None
    st.session_state["_real_location"] = None
    for k in ("loc_query", "popover_loc_query", "inline_loc_query"):
        if k in st.session_state:
            st.session_state[k] = ""


def _location_picker(key_prefix: str, button_label: str = "Set active site") -> None:
    q_key = f"{key_prefix}_loc_query"
    p_key = f"{key_prefix}_loc_pick"
    query = st.text_input("Search city or area", placeholder="e.g. Pune, Thane, Kalyan", key=q_key)
    if not query or len(query.strip()) < 2:
        st.caption("Type at least 2 characters to search Open-Meteo geocoding.")
        return

    try:
        matches = _cached_search_locations(query)
    except RuntimeError as err:
        st.error(str(err))
        return

    if not matches:
        st.warning("No matching location found. Try a different spelling or a nearby city.")
        return

    choice = st.selectbox("Matching locations", matches, format_func=label, key=p_key)
    st.caption(f"Coordinates: {choice['latitude']:.4f}, {choice['longitude']:.4f}")
    if st.button(button_label, type="primary", icon=":material/location_on:", key=f"{key_prefix}_apply_btn", width="stretch"):
        st.session_state["location"] = choice
        st.session_state["_real_location"] = choice
        st.rerun()


def _render_active_site_bar(selected: dict | None, demo: bool) -> None:
    with st.container(border=True):
        c_site, c_mode, c_switch, c_clear = st.columns([4.4, 1.3, 1.4, 0.9], vertical_alignment="center")
        with c_site:
            if selected:
                st.markdown(f"**Active Site:** {label(selected)}")
                st.caption(
                    f"Coordinates: {selected['latitude']:.3f}, {selected['longitude']:.3f}"
                    + ("  ·  Synthetic sample location" if demo else "  ·  Open-Meteo & OSM zone centre")
                )
            else:
                st.markdown("**Active Site:** None selected")
                st.caption("Choose a city or toggle Demo Mode in the sidebar to begin analysis.")
        with c_mode:
            if demo:
                _badge("Demo Mode", color="orange", icon=":material/science:")
            elif selected:
                _badge("Active", color="green", icon=":material/check_circle:")
            else:
                _badge("Pending", color="gray", icon=":material/location_off:")
        with c_switch:
            if demo:
                st.button(
                    "Switch site",
                    icon=":material/swap_horiz:",
                    disabled=True,
                    key="site_switch_disabled",
                    width="stretch",
                    help="Disable Demo Mode in the sidebar to search live locations.",
                )
            else:
                btn_txt = "Switch site" if selected else "Select site"
                with st.popover(btn_txt, icon=":material/swap_horiz:", width="stretch"):
                    st.markdown("**Select analysis location**")
                    _location_picker("popover", button_label="Apply site")
        with c_clear:
            st.button(
                "Clear",
                icon=":material/close:",
                disabled=demo or selected is None,
                on_click=_clear_site_cb,
                key="site_clear_btn",
                width="stretch",
            )


def _render_site_required(module_name: str) -> None:
    with st.container(border=True):
        st.subheader(f"Select a location to run {module_name}")
        st.caption("All five analysis modules share the same active location and pass outputs downstream.")
        c_search, c_demo = st.columns([3, 1.4], vertical_alignment="top")
        with c_search:
            _location_picker("inline", button_label="Analyze this site")
        with c_demo:
            st.markdown("**Or explore sample data**")
            st.caption("Loads synthetic rainfall, terrain, surface, and drain layers for Demo City.")
            st.button(
                "Enable Demo Mode",
                icon=":material/science:",
                on_click=_enable_demo_cb,
                key=f"demo_btn_{module_name}",
                width="stretch",
            )


# ------------------------------ PyDeck & Plotly helpers ---------------------
def _view(lat, lon, radius_km, pitch=0, bearing=0):
    zoom = np.log2(156543 * np.cos(np.radians(lat)) * 350 / (radius_km * 1000)) - 0.3
    return pdk.ViewState(latitude=lat, longitude=lon, zoom=float(zoom), pitch=pitch, bearing=bearing)


def _cells(df, color_col, cell_m, extruded=False, opacity=0.75, coverage=1.0):
    return pdk.Layer(
        "GridCellLayer",
        df,
        get_position="[lon, lat]",
        cell_size=cell_m,
        get_fill_color=color_col,
        get_elevation="h" if extruded else 0,
        elevation_scale=1,
        extruded=extruded,
        opacity=opacity,
        coverage=coverage,
        pickable=True,
    )


def _marker(lat, lon, cell_m, z=0.0):
    return pdk.Layer(
        "ScatterplotLayer",
        [{"lat": lat, "lon": lon, "z": z}],
        get_position="[lon, lat, z]",
        get_radius=cell_m * 0.7,
        get_fill_color=[230, 0, 0, 255],
        get_line_color=[255, 255, 255],
        stroked=True,
        line_width_min_pixels=2,
    )


def _deck(layers, view):
    st.pydeck_chart(pdk.Deck(layers=layers, initial_view_state=view, map_style=None, tooltip=TOOLTIP))


def _heat(z, lats, lons, scale, cbar, lat0, lon0, title):
    fig = go.Figure(go.Heatmap(z=z, x=lons, y=lats, colorscale=scale, colorbar=dict(title=cbar)))
    fig.add_trace(go.Scatter(
        x=[lon0], y=[lat0], mode="markers", showlegend=False,
        marker=dict(symbol="x", size=12, color="#ef4444"), hoverinfo="skip",
    ))
    return _style_fig(
        fig,
        title=title,
        height=400,
        xaxis_title="Longitude",
        yaxis_title="Latitude",
        yaxis=dict(scaleanchor="x", scaleratio=1 / np.cos(np.radians(lat0)), gridcolor=_GRID_COLOR),
    )


# ======================= Fragment: Elevation 3D view =======================
@st.fragment
def _elevation_3d_panel(
    cells: pd.DataFrame, z: np.ndarray, lats: np.ndarray, lons: np.ndarray,
    s: dict, radius_km: float, exag: int, lat: float, lon: float,
    cell_m: float, zmin: float,
) -> None:
    mode = _segmented("3D style", ["Smooth surface", "Map blocks"], default="Smooth surface", key="elev_3d_style")
    st.caption(f"Vertical exaggeration ×{exag} (adjust in the sidebar). Switching style only refreshes this view.")
    if mode == "Map blocks":
        _deck(
            [_cells(cells, "c_elev", cell_m, extruded=True, opacity=0.95),
             _marker(lat, lon, cell_m, (s["center_elev"] - zmin) * exag + 30)],
            _view(lat, lon, radius_km, pitch=55, bearing=25),
        )
    else:
        fig = go.Figure(go.Surface(
            z=z, x=lons, y=lats, colorscale="Earth", colorbar=dict(title="m"),
            contours_z=dict(show=True, usecolormap=True, project_z=True),
        ))
        fig.add_trace(go.Scatter3d(
            x=[lon], y=[lat], z=[s["center_elev"] + 5], mode="markers",
            marker=dict(size=6, color="#ef4444"), name="City centre",
        ))
        _style_fig(
            fig,
            height=580,
            margin=dict(l=0, r=0, t=12, b=0),
            scene=dict(
                aspectmode="manual",
                aspectratio=dict(x=1, y=1, z=max(0.05, exag * max(s["relief"], 1) / (2000 * radius_km))),
                xaxis_title="Longitude",
                yaxis_title="Latitude",
                zaxis_title="Elevation (m)",
            ),
        )
        st.plotly_chart(fig, width="stretch")


# ======================= Feature 2: Elevation page =======================
def render_elevation(selected: dict, demo: bool):
    sb = st.sidebar
    sb.subheader(":material/terrain: Elevation Settings")
    radius_km = sb.slider("Analysis radius (km)", 2, 20, 5)
    n = sb.select_slider("Grid detail (points per side)", options=[21, 31, 41], value=31,
                         help="More points = finer map, but more downloads.")
    with sb.expander("Risk & 3D thresholds", expanded=False):
        low_pct = st.slider("Low-lying = lowest % of the area", 5, 40, 20)
        flat_deg = st.slider("Treat ground as flat below (° slope)", 1.0, 10.0, 3.0, 0.5)
        exag = st.slider("3D vertical exaggeration", 1, 10, 3)

    place, lat, lon = label(selected), selected["latitude"], selected["longitude"]
    _render_module_header("Elevation Analysis", "Terrain slope, relief, low-lying basins, and D8 flow accumulation.", demo)

    try:
        with st.spinner("Downloading elevation grid..."):
            if demo:
                lats, lons, cell_m = build_grid(lat, lon, radius_km, n)
                z = make_demo_dem(n)
            else:
                lats, lons, cell_m, z = load_dem(lat, lon, radius_km, n)
    except ElevationError as err:
        st.error(str(err))
        return

    res = analyze(z, lats, lons, cell_m, low_pct, flat_deg)
    s, cells = res["stats"], res["cells"].copy()
    st.session_state["terrain"] = {
        "place": place, "sink_count": s["sink_count"],
        "high_risk_pct": s["high_risk_pct"], "mean_slope": s["mean_slope"],
    }
    cells["h"] = (cells["elev"] - cells["elev"].min()) * exag
    zmin, zmax = float(z.min()), float(z.max())
    cells["c_elev"] = colorize(cells["elev"], TERRAIN, zmin, zmax, 255)

    st.caption(
        f"Area analysed: {2 * radius_km} km × {2 * radius_km} km around {place} "
        f"({n}×{n} points, one every {cell_m:.0f} m). "
        "Elevation source: Copernicus DEM (~90 m) via Open-Meteo."
        if not demo else
        "Demo mode: synthetic terrain, not real elevation data."
    )

    rain = st.session_state.get("assessment")
    if rain and st.session_state.get("assessment_place") == place and rain["category"] != NO_LIGHT:
        st.info(
            f"Rainfall handoff: **{rain['category']}** rain forecast ({rain['basis_mm']} mm on "
            f"{rain['basis_date']}). In this terrain, **{s['high_risk_pct']:.0f}%** of the area is "
            f"high water-accumulation risk and **{s['medium_risk_pct']:.0f}%** medium.",
            icon=":material/water_drop:",
        )

    m = st.columns(5)
    _metric_card(m[0], "Centre elevation", f"{s['center_elev']:.0f} m")
    _metric_card(m[1], "Lowest / highest", f"{s['min']:.0f} / {s['max']:.0f} m")
    _metric_card(m[2], "Relief (max − min)", f"{s['relief']:.0f} m")
    _metric_card(m[3], "Average slope", f"{s['mean_slope']:.1f}°", delta=f"Max {s['max_slope']:.1f}°", delta_color="off")
    _metric_card(m[4], "Centre water risk", s["center_risk"], delta=f"{s['sink_count']} sink(s)", delta_color="off")

    tabs = st.tabs([
        ":material/map: Elevation Map",
        ":material/view_in_ar: 3D Terrain",
        ":material/landscape: Slope & Relief",
        ":material/water: Low-Lying Areas",
        ":material/waves: Water Accumulation",
        ":material/show_chart: Profiles & Data",
    ])

    with tabs[0]:
        with st.container(border=True):
            _deck([_cells(cells, "c_elev", cell_m, opacity=0.68), _marker(lat, lon, cell_m)], _view(lat, lon, radius_km))
            st.caption(
                "Legend: Green = low elevation · Yellow/brown = mid elevation · White = high peaks · "
                "Red marker = site centre. Hover any cell for elevation, slope, and risk."
            )
        fig = go.Figure(go.Contour(
            z=z, x=lons, y=lats, colorscale="Earth", line=dict(width=0.6),
            contours=dict(showlabels=True, labelfont=dict(size=10, color="#f8fafc")),
            colorbar=dict(title="m"),
        ))
        _style_fig(
            fig, title="Topographic contour map", height=440,
            xaxis_title="Longitude", yaxis_title="Latitude",
            yaxis=dict(scaleanchor="x", scaleratio=1 / np.cos(np.radians(lat)), gridcolor=_GRID_COLOR),
        )
        st.plotly_chart(fig, width="stretch")

    with tabs[1]:
        _elevation_3d_panel(cells, z, lats, lons, s, radius_km, exag, lat, lon, cell_m, zmin)

    with tabs[2]:
        c1, c2 = st.columns(2)
        c1.plotly_chart(_heat(res["slope"], lats, lons, "YlOrRd", "°", lat, lon, "Slope (degrees)"), width="stretch")
        c2.plotly_chart(_heat(res["hill"], lats, lons, "gray", "light", lat, lon, "Relief shading (sun from NW)"), width="stretch")
        bins = [0, 2, 5, 10, 20, 90]
        names = ["Flat (<2°)", "Gentle (2–5°)", "Moderate (5–10°)", "Steep (10–20°)", "Very steep (>20°)"]
        share = pd.Series(pd.cut(res["slope"].ravel(), bins=bins, labels=names, include_lowest=True)).value_counts(normalize=True).reindex(names) * 100
        fig = go.Figure(go.Bar(
            x=names, y=share.values,
            marker_color=["#22c55e", "#84cc16", "#eab308", "#f97316", "#ef4444"],
            text=[f"{v:.0f}%" for v in share.values], textposition="outside",
        ))
        _style_fig(fig, title="Share of area by slope class", yaxis_title="% of area", height=340)
        st.plotly_chart(fig, width="stretch")
        st.caption(
            f"Maximum slope: {s['max_slope']:.1f}°. Slopes come from a ~90 m terrain model, "
            "so small cuttings, embankments and buildings are smoothed out."
        )

    with tabs[3]:
        st.caption(
            f"Low-lying means the lowest **{low_pct}%** of the analysed area "
            f"(elevation ≤ **{s['low_threshold']:.1f} m**). Darker blue = further below threshold."
        )
        low_df = cells[cells["low_lying"]].copy()
        low_df["c_low"] = colorize(res["thr"] - low_df["elev"], DEPTH, 0, max(res["thr"] - zmin, 1e-9), 215)
        with st.container(border=True):
            _deck([_cells(low_df, "c_low", cell_m, opacity=0.9), _marker(lat, lon, cell_m)], _view(lat, lon, radius_km))
            st.caption("Legend: Light blue = near threshold · Deep navy = deepest low-lying cells · Red marker = site centre.")

        c1, c2 = st.columns([3, 2])
        fig = go.Figure(go.Histogram(x=z.ravel(), nbinsx=30, marker_color="#38bdf8"))
        fig.add_vline(x=res["thr"], line_dash="dash", line_color="#60a5fa", annotation_text="low-lying limit")
        fig.add_vline(x=s["center_elev"], line_color="#ef4444", annotation_text="city centre")
        _style_fig(fig, title="Elevation distribution", xaxis_title="Elevation (m)", yaxis_title="Cells", height=340)
        c1.plotly_chart(fig, width="stretch")
        with c2:
            st.markdown("**10 lowest points**")
            st.dataframe(
                cells.nsmallest(10, "elev")[["lat", "lon", "elev", "slope"]],
                hide_index=True, width="stretch",
                column_config={
                    "lat": st.column_config.NumberColumn("Latitude", format="%.4f"),
                    "lon": st.column_config.NumberColumn("Longitude", format="%.4f"),
                    "elev": st.column_config.NumberColumn("Elevation (m)", format="%.1f"),
                    "slope": st.column_config.NumberColumn("Slope (°)", format="%.1f"),
                },
            )
        st.caption(f"{s['below_center_pct']:.0f}% of the area is lower than the city centre.")

    with tabs[4]:
        st.caption(
            "Water collects where ground is **low, flat, and downstream** of larger catchments "
            "(D8 flow routing from elevation rank, flatness, and upstream accumulation)."
        )
        risk_df = cells[cells["risk"] != "Low"].copy()
        risk_df["c_risk"] = risk_df["risk"].map(RISK_COLORS)
        layers = [_cells(risk_df, "c_risk", cell_m, opacity=0.8)]
        thr_acc = max(np.percentile(res["acc"], 95), 4)
        flow_df = cells[cells["flow_cells"] >= thr_acc].copy()
        if not flow_df.empty:
            flow_df["c_flow"] = [[30, 110, 255, 230]] * len(flow_df)
            layers.append(_cells(flow_df, "c_flow", cell_m, opacity=0.9, coverage=0.45))
        sink_df = cells[cells["sink"]].copy()
        if not sink_df.empty:
            layers.append(pdk.Layer(
                "ScatterplotLayer", sink_df, get_position="[lon, lat]",
                get_radius=cell_m * 0.4, get_fill_color=[168, 85, 247, 240], pickable=True,
            ))
        layers.append(_marker(lat, lon, cell_m))
        with st.container(border=True):
            _deck(layers, _view(lat, lon, radius_km))
            st.caption(
                "Legend: Red = High risk · Orange = Medium risk · Blue = likely drainage paths · "
                "Purple dots = closed depressions (sinks) · Red circle = site centre."
            )

        c1, c2 = st.columns(2)
        counts = pd.Series(res["risk"].ravel()).value_counts().reindex(["High", "Medium", "Low"]).fillna(0)
        fig = go.Figure(go.Pie(labels=counts.index, values=counts.values, hole=0.58, sort=False,
                               marker=dict(colors=["#ef4444", "#f59e0b", "#22c55e"])))
        _style_fig(fig, title="Area by water-accumulation risk", height=340)
        c1.plotly_chart(fig, width="stretch")
        c2.plotly_chart(
            _heat(np.log10(res["acc"]), lats, lons, "Blues", "log10(cells)", lat, lon, "Flow accumulation (where water gathers)"),
            width="stretch",
        )

        st.markdown("**Top 10 water-accumulation hotspots**")
        st.dataframe(
            cells.sort_values(["score", "flow_cells"], ascending=False).head(10)[
                ["lat", "lon", "elev", "slope", "flow_cells", "risk"]
            ],
            hide_index=True, width="stretch",
            column_config={
                "lat": st.column_config.NumberColumn("Latitude", format="%.4f"),
                "lon": st.column_config.NumberColumn("Longitude", format="%.4f"),
                "elev": st.column_config.NumberColumn("Elevation (m)", format="%.1f"),
                "slope": st.column_config.NumberColumn("Slope (°)", format="%.1f"),
                "flow_cells": st.column_config.NumberColumn("Upstream cells", format="%d"),
                "risk": st.column_config.TextColumn("Risk"),
            },
        )
        st.caption(
            f"{s['sink_count']} closed depression(s) found. Risk is relative to this area, uses no drainage "
            "networks, rivers or buildings, and is an estimate - not an official flood map."
        )

    with tabs[5]:
        km = np.linspace(-radius_km, radius_km, n)
        c = n // 2
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=km, y=z[c, :], name="West → East", fill="tozeroy",
                                 line=dict(color="#22c55e"), fillcolor="rgba(34,197,94,0.16)"))
        fig.add_trace(go.Scatter(x=km, y=z[:, c], name="South → North", line=dict(color="#38bdf8")))
        fig.add_vline(x=0, line_dash="dot", line_color="#94a3b8", annotation_text="city centre")
        _style_fig(
            fig, title="Elevation profiles through the city centre",
            xaxis_title="Distance from centre (km)", yaxis_title="Elevation (m)", height=380,
            yaxis=dict(range=[zmin - 0.05 * s["relief"] - 1, zmax + 0.05 * s["relief"] + 1], gridcolor=_GRID_COLOR),
        )
        st.plotly_chart(fig, width="stretch")

        c_sum, c_dl = st.columns([3, 1.4], vertical_alignment="bottom")
        with c_sum:
            st.markdown("**Terrain summary**")
            st.dataframe(
                pd.DataFrame({
                    "Measure": [
                        "Mean elevation", "Lowest point", "Highest point", "Relief", "Average slope",
                        "Low-lying area", "High water-risk area", "Closed depressions",
                    ],
                    "Value": [
                        f"{s['mean']:.1f} m", f"{s['min']:.1f} m", f"{s['max']:.1f} m", f"{s['relief']:.1f} m",
                        f"{s['mean_slope']:.1f}°", f"{s['low_area_pct']:.0f}%", f"{s['high_risk_pct']:.0f}%",
                        str(s["sink_count"]),
                    ],
                }),
                hide_index=True, width="stretch",
            )
        with c_dl:
            st.download_button(
                "Download grid data (CSV)", res["cells"].to_csv(index=False),
                file_name="elevation_grid.csv", mime="text/csv", icon=":material/download:", width="stretch",
            )

    st.divider()
    _render_handoff_banner(
        "Next in pipeline: Surface Characteristics",
        f"Terrain slope ({s['mean_slope']:.1f}°) and {s['sink_count']} closed depression(s) are saved for "
        "Drainage Infrastructure. Continue to quantify impermeable surfaces and runoff volume.",
        target_key="surface", target_label="Open Surface Analysis",
    )


# ======================= Fragment: Rainfall Email Panel =======================
@st.fragment
def _rainfall_email_panel(place: str, alert: dict, fetched_at: str, demo: bool) -> None:
    st.markdown("**Email notification**")
    recipient = st.text_input("Send alert to (email address)", key="alert_email", placeholder="name@example.com")
    subject, body_text = build_email(place, alert, fetched_at, demo)
    with st.expander("Preview email"):
        st.text(f"Subject: {subject}\n\n{body_text}")

    email_settings = get_email_settings()
    if email_settings is None:
        with st.expander("How to set up email sending"):
            st.markdown(
                "Create a file `.streamlit/secrets.toml` next to `Adi.py`:\n"
                "```toml\n[email]\nsender = \"you@gmail.com\"\npassword = \"your-app-password\"\n```\n"
                "For Gmail, create an **App Password** (Google Account → Security → 2-Step Verification "
                "→ App passwords). Never share or commit this file. Restart the app afterwards."
            )
    can_send = bool(alert["triggered"] and email_settings and valid_email(recipient or ""))
    if not alert["triggered"]:
        st.caption("Emails are only sent when an alert is triggered.")
    elif recipient and not valid_email(recipient):
        st.caption("Enter a valid email address to enable sending.")

    sent_key = f"{place}|{alert['worst_date']}|{alert['worst_mm']}|{recipient}"
    sent = st.session_state.setdefault("sent_alerts", {})
    if st.button("Send alert email", icon=":material/send:", disabled=not can_send, type="primary"):
        try:
            with st.spinner("Sending email..."):
                send_email(email_settings, recipient, subject, body_text)
            sent[sent_key] = datetime.now().strftime("%H:%M")
            st.success(f"Alert email sent to {recipient}.")
        except AlertError as err:
            st.error(str(err))
    elif sent_key in sent:
        st.caption(f"An alert for this forecast was already sent to {recipient} at {sent[sent_key]}.")


# ======================= Feature 1: Rainfall page (steps 2-5) =======================
def render_rainfall(selected: dict, demo: bool):
    sb = st.sidebar
    sb.subheader(":material/water_drop: Rainfall Settings")
    days = sb.slider("Forecast period (days)", min_value=1, max_value=7, value=3)
    with sb.expander("Daily thresholds & alerts", expanded=True):
        moderate_min = st.number_input("Moderate rain starts at (mm/day)", min_value=0.1,
                                       value=DEFAULT_THRESHOLDS["moderate_min_mm"], step=0.5)
        heavy_min = st.number_input("Heavy rain starts at (mm/day)", min_value=0.1,
                                    value=DEFAULT_THRESHOLDS["heavy_min_mm"], step=0.5)
        alert_threshold = st.number_input("Alert when a day's rain reaches (mm)", min_value=0.1,
                                          value=DEFAULT_THRESHOLDS["heavy_min_mm"], step=0.5)
        st.caption("Defaults follow IMD 24-hour categories (heavy rain: 64.5 mm or more). "
                   "Not a universal standard - change them to match your local guidance.")
    thresholds = {"moderate_min_mm": moderate_min, "heavy_min_mm": heavy_min}

    place = label(selected)
    _render_module_header(
        "Rainfall Forecast Analysis",
        "Hourly Open-Meteo precipitation retrieval, daily risk classification, and email alerting.",
        demo,
    )

    try:
        forecast = make_demo_forecast(days) if demo else _cached_forecast(selected["latitude"], selected["longitude"], days)
    except ForecastError as err:
        st.error(str(err))
        return
    st.session_state["forecast"] = forecast

    try:
        df = build_dataframe(forecast)
        summary = summarize(df)
    except ProcessingError as err:
        st.error(str(err))
        return
    st.session_state["df"], st.session_state["summary"] = df, summary

    try:
        result = assess(summary, thresholds)
    except ThresholdError as err:
        st.error(str(err))
        return
    st.session_state["assessment"] = result
    st.session_state["assessment_place"] = place

    alert = check_alert(result["daily"], summary, alert_threshold)
    st.session_state["alert"] = alert

    st.caption(
        f"Forecast received: {len(forecast['hourly']['time'])} hourly records "
        f"(timezone {forecast['timezone']}, fetched {forecast['fetched_at']})."
    )
    if summary["missing_hours"]:
        st.warning(f"{summary['missing_hours']} hour(s) had missing rainfall data and were counted as 0 mm.")

    m = st.columns(4)
    _metric_card(m[0], "Total rain expected", f"{summary['total_mm']} mm", delta=f"{days}-day window", delta_color="off")
    if summary["max_hourly_mm"] > 0:
        _metric_card(m[1], "Heaviest hour", f"{summary['max_hourly_mm']} mm",
                     delta=summary["peak_time"].strftime("%d %b, %H:%M"), delta_color="off")
    else:
        _metric_card(m[1], "Heaviest hour", "No rain expected")
    _metric_card(m[2], "Hours with rain", str(summary["rainy_hours"]))
    _metric_card(m[3], "Wettest day", f"{result['basis_mm']} mm", delta=result["category"], delta_color="off")

    cat_text = (f"Rainfall category: **{result['category']}** — wettest day "
                f"{result['basis_date']} with {result['basis_mm']} mm expected.")
    (st.error if result["category"] == HEAVY else st.warning if result["category"] == MODERATE else st.success)(cat_text)

    tabs = st.tabs([":material/bar_chart: Forecast Charts", ":material/notifications: Heavy Rain Alert", ":material/table_chart: Data & Raw Preview"])

    with tabs[0]:
        c_daily, c_hourly = st.columns([2, 3])
        with c_daily:
            daily_df = result["daily"].copy()
            d_colors = ["#ef4444" if c == HEAVY else "#f59e0b" if c == MODERATE else "#22c55e" for c in daily_df["category"]]
            fig_d = go.Figure(go.Bar(
                x=daily_df["date"].astype(str), y=daily_df["rain_mm"], marker_color=d_colors,
                text=[f"{v:.1f}" for v in daily_df["rain_mm"]], textposition="outside",
            ))
            fig_d.add_hline(y=thresholds["moderate_min_mm"], line_dash="dot", line_color="#f59e0b", annotation_text="Moderate")
            fig_d.add_hline(y=thresholds["heavy_min_mm"], line_dash="dash", line_color="#ef4444", annotation_text="Heavy")
            _style_fig(fig_d, title="Daily rainfall totals (mm)", yaxis_title="mm", height=350)
            st.plotly_chart(fig_d, width="stretch")

        with c_hourly:
            fig_h = go.Figure()
            fig_h.add_bar(x=df["time"], y=df["rain_mm"], name="Rain (mm/hr)", marker_color="#38bdf8")
            if df["rain_prob_pct"].notna().any():
                fig_h.add_trace(go.Scatter(
                    x=df["time"], y=df["rain_prob_pct"], name="Probability (%)",
                    mode="lines", line=dict(color="#a78bfa", width=2), yaxis="y2",
                ))
            _style_fig(
                fig_h, title="Hourly rainfall & precipitation probability", height=350, yaxis_title="mm / hr",
                yaxis2=dict(title="Prob (%)", overlaying="y", side="right", range=[0, 105], showgrid=False),
            )
            st.plotly_chart(fig_h, width="stretch")

        st.markdown("**Category for each day**")
        st.dataframe(
            result["daily"], hide_index=True, width="stretch",
            column_config={
                "date": st.column_config.DateColumn("Date", format="YYYY-MM-DD"),
                "rain_mm": st.column_config.NumberColumn("Rainfall (mm)", format="%.2f"),
                "category": st.column_config.TextColumn("Category"),
            },
        )
        max_prob = df["rain_prob_pct"].max()
        if pd.notna(max_prob):
            st.caption(f"Highest chance of rain in any hour: {int(max_prob)}%. "
                       "Chance of rain (%) and rainfall amount (mm) are different things.")
        st.caption(f"Limits used: moderate from {thresholds['moderate_min_mm']} mm/day, "
                   f"heavy from {thresholds['heavy_min_mm']} mm/day. Forecasts are estimates, not guarantees.")

    with tabs[1]:
        if alert["triggered"]:
            st.error(
                f"**HEAVY RAINFALL ALERT — {place}**: {alert['worst_mm']} mm is forecast on "
                f"{alert['worst_date']} (alert limit: {alert_threshold} mm/day).",
                icon=":material/warning:",
            )
            with st.container(border=True):
                st.markdown("**Recommended precautions**")
                for tip in SAFETY_TIPS:
                    st.write(f"- {tip}")
        else:
            st.success(
                f"No heavy-rainfall alert. Highest daily forecast is {alert['worst_mm']} mm, "
                f"below the {alert_threshold} mm/day limit.",
                icon=":material/check_circle:",
            )
        with st.container(border=True):
            _rainfall_email_panel(place, alert, forecast["fetched_at"], demo)

    with tabs[2]:
        st.markdown("**Hourly forecast table**")
        st.dataframe(
            df, hide_index=True, width="stretch",
            column_config={
                "time": st.column_config.DatetimeColumn("Time", format="YYYY-MM-DD HH:mm"),
                "rain_mm": st.column_config.NumberColumn("Rainfall (mm)", format="%.2f"),
                "rain_prob_pct": st.column_config.ProgressColumn("Rain probability (%)", min_value=0, max_value=100, format="%d"),
            },
        )
        with st.expander("Preview raw forecast response (first 6 entries)"):
            st.write({k: v[:6] for k, v in forecast["hourly"].items()})

    st.divider()
    _render_handoff_banner(
        "Next in pipeline: Elevation Analysis",
        f"Forecast peak ({result['basis_mm']} mm on {result['basis_date']}) is saved and linked to "
        "Elevation, Surface, and Drainage modules. Inspect low-lying terrain and flow sinks next.",
        target_key="elevation", target_label="Open Elevation Analysis",
    )


# ======================= Features 3-5: shared helpers =======================
OVERPASS_URLS = [
    "https://overpass-api.de/api/interpreter",
    "https://overpass.kumi.systems/api/interpreter",
]

SURFACES = ["Rooftops", "Roads & Pavements", "Concrete", "Gardens & Open Soil"]
RUNOFF_C = {
    "Rooftops": (0.90, 0.975),
    "Roads & Pavements": (0.90, 0.975),
    "Concrete": (0.90, 0.975),
    "Gardens & Open Soil": (0.30, 0.425),
}
SURF_COLORS = {
    "Rooftops": [239, 108, 0, 210],
    "Roads & Pavements": [69, 90, 100, 220],
    "Concrete": [176, 190, 197, 200],
    "Gardens & Open Soil": [67, 160, 71, 190],
}
SAMPLE_AREAS_HA = {"Rooftops": 2.0, "Roads & Pavements": 1.5, "Concrete": 0.5, "Gardens & Open Soil": 1.0}

HIGHWAY_WIDTH_M = {
    "motorway": 14, "trunk": 12, "primary": 10, "secondary": 8, "tertiary": 7,
    "residential": 5.5, "unclassified": 5, "living_street": 5, "service": 3.5,
    "pedestrian": 3, "track": 3, "cycleway": 2, "footway": 1.5, "steps": 1.5, "path": 1,
}
SKIP_HIGHWAY = {"proposed", "construction", "razed", "abandoned"}
PAVED = {"paved", "asphalt", "concrete", "concrete:plates", "concrete:lanes", "paving_stones", "sett", "cobblestone", "metal"}
GREEN_LEISURE = {"park", "garden", "playground", "recreation_ground", "pitch", "nature_reserve"}
GREEN_LANDUSE = {"grass", "forest", "meadow", "recreation_ground", "village_green", "orchard", "farmland", "cemetery", "allotments", "greenfield", "flowerbed"}
GREEN_NATURAL = {"wood", "grassland", "scrub", "wetland", "heath"}


class OSMError(Exception):
    """Raised when OpenStreetMap data cannot be fetched."""


def zone_bounds(lat, lon, radius_km):
    half_lat = radius_km / KM_PER_DEG
    half_lon = radius_km / (KM_PER_DEG * max(math.cos(math.radians(lat)), 0.01))
    return lat - half_lat, lon - half_lon, lat + half_lat, lon + half_lon


def _xy(pts, lat0, lon0):
    a = np.asarray(pts, float)
    x = (a[:, 0] - lon0) * KM_PER_DEG * 1000 * math.cos(math.radians(lat0))
    y = (a[:, 1] - lat0) * KM_PER_DEG * 1000
    return x, y


def _poly_area(pts, lat0, lon0):
    x, y = _xy(pts, lat0, lon0)
    return float(0.5 * abs(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y)))


def _line_len(pts, lat0, lon0):
    x, y = _xy(pts, lat0, lon0)
    return float(np.hypot(np.diff(x), np.diff(y)).sum())


def _num(v):
    try:
        return float(str(v).replace(",", ".").split()[0])
    except (ValueError, IndexError):
        return None


def fetch_osm_elements(lat, lon, radius_km):
    s, w, n, e = zone_bounds(lat, lon, radius_km)
    b = f"({s:.6f},{w:.6f},{n:.6f},{e:.6f})"
    query = (
        '[out:json][timeout:60];('
        f'way["building"]{b};way["highway"]{b};way["area:highway"]{b};way["place"="square"]{b};'
        f'way["amenity"="parking"]{b};'
        f'way["leisure"~"^({"|".join(GREEN_LEISURE)})$"]{b};'
        f'way["landuse"~"^({"|".join(GREEN_LANDUSE)}|garages)$"]{b};'
        f'way["natural"~"^({"|".join(GREEN_NATURAL)})$"]{b};'
        f'way["waterway"~"^(drain|ditch|stream|river|canal)$"]{b};'
        ');out geom;'
    )
    last = "Could not reach the map-data service."
    for url in OVERPASS_URLS:
        try:
            resp = requests.post(url, data={"data": query}, timeout=75)
        except requests.Timeout:
            last = "The map-data service took too long to respond. Try a smaller radius."
            continue
        except requests.RequestException:
            last = "Could not connect to the map-data service. Check your internet."
            continue
        if resp.status_code in (429, 503, 504):
            last = "The map-data service is busy. Wait a minute and retry."
            continue
        if resp.status_code != 200:
            last = f"Map-data service returned an error (code {resp.status_code})."
            continue
        try:
            return resp.json().get("elements", [])
        except ValueError:
            last = "Map-data service sent an unreadable response."
    raise OSMError(last)


def _area_category(tags):
    paved = tags.get("surface") in PAVED
    if tags.get("amenity") == "parking" or tags.get("landuse") == "garages":
        return "concrete"
    if "highway" in tags or "area:highway" in tags or tags.get("place") == "square":
        return "concrete"
    if tags.get("leisure") in GREEN_LEISURE:
        return "concrete" if paved else "green"
    if tags.get("landuse") in GREEN_LANDUSE or tags.get("natural") in GREEN_NATURAL:
        return "green"
    return "concrete" if paved else None


def parse_osm(elements, lat0, lon0):
    out = {"roofs": [], "roads": [], "concrete": [], "green": [], "drains": []}
    for el in elements:
        if el.get("type") != "way":
            continue
        tags, geom = el.get("tags", {}), el.get("geometry") or []
        if len(geom) < 2:
            continue
        pts = [[g["lon"], g["lat"]] for g in geom]
        closed = len(pts) >= 4 and pts[0] == pts[-1]
        if "waterway" in tags:
            out["drains"].append({
                "path": pts, "type": tags["waterway"], "name": tags.get("name", ""),
                "length_m": _line_len(pts, lat0, lon0),
            })
        elif "building" in tags:
            if closed:
                out["roofs"].append({"polygon": pts, "area_m2": _poly_area(pts, lat0, lon0)})
        elif "highway" in tags and not (tags.get("area") == "yes" and closed):
            h = tags["highway"]
            if h in SKIP_HIGHWAY:
                continue
            width = _num(tags.get("width")) or HIGHWAY_WIDTH_M.get(h, 4.0)
            length = _line_len(pts, lat0, lon0)
            out["roads"].append({"path": pts, "type": h, "width": width, "length_m": length, "area_m2": length * width})
        elif closed:
            cat = _area_category(tags)
            if cat:
                out[cat].append({"polygon": pts, "area_m2": _poly_area(pts, lat0, lon0)})
    return out


@st.cache_data(show_spinner=False, ttl=3600)
def load_osm(lat, lon, radius_km):
    return parse_osm(fetch_osm_elements(lat, lon, radius_km), lat, lon)


def make_demo_drains(lat, lon, radius_km):
    s, w, n, e = zone_bounds(lat, lon, radius_km)
    pt = lambda fx, fy: [w + (e - w) * fx, s + (n - s) * fy]
    lines = [
        ([pt(0, .85), pt(1, .85)], "drain"),
        ([pt(0, .6), pt(.7, .6)], "drain"),
        ([pt(.25, 0), pt(.25, 1)], "ditch"),
        ([pt(0, .2), pt(.45, .2)], "drain"),
    ]
    return [{"path": p, "type": t, "name": "", "length_m": _line_len(p, lat, lon)} for p, t in lines]


def drain_density_grid(drains, lat, lon, radius_km, n):
    s, w, nn, e = zone_bounds(lat, lon, radius_km)
    length_m = np.zeros((n, n))
    cell_m = 2 * radius_km * 1000 / n
    for d in drains:
        p = np.asarray(d["path"], float)
        for a, b in zip(p[:-1], p[1:]):
            dx = (b[0] - a[0]) * KM_PER_DEG * 1000 * math.cos(math.radians(lat))
            dy = (b[1] - a[1]) * KM_PER_DEG * 1000
            seg_m = math.hypot(dx, dy)
            parts = max(1, math.ceil(seg_m / (cell_m / 4)))
            for k in range(parts):
                mid = a + (b - a) * (k + 0.5) / parts
                ix = int(np.clip((mid[0] - w) / (e - w) * n, 0, n - 1))
                iy = int(np.clip((mid[1] - s) / (nn - s) * n, 0, n - 1))
                length_m[iy, ix] += seg_m / parts
    cell_km2 = (2 * radius_km / n) ** 2
    return length_m / 1000 / cell_km2


def get_rain(selected: dict, demo: bool):
    place = label(selected)
    res, summ = st.session_state.get("assessment"), st.session_state.get("summary")
    if res and summ and st.session_state.get("assessment_place") == place:
        return {"daily_mm": float(res["basis_mm"]), "hourly_mm": float(summ["max_hourly_mm"]),
                "source": "Rainfall Forecast feature (wettest forecast day)"}
    try:
        fc = make_demo_forecast(3) if demo else _cached_forecast(selected["latitude"], selected["longitude"], 3)
        sm = summarize(build_dataframe(fc))
        return {"daily_mm": float(sm["max_daily_mm"]), "hourly_mm": float(sm["max_hourly_mm"]),
                "source": "sample forecast (demo)" if demo else "live 3-day forecast (wettest day)"}
    except (ForecastError, ProcessingError):
        return None


def _stored(key: str, place: str):
    d = st.session_state.get(key)
    return d if d and d.get("place") == place else None


# ======================= Feature 3: Surface Characteristics =======================
def classify_surfaces(geo: dict, area_total_m2: float, paved_share: float) -> pd.DataFrame:
    roof = sum(r["area_m2"] for r in geo["roofs"])
    road = sum(r["area_m2"] for r in geo["roads"])
    conc = sum(r["area_m2"] for r in geo["concrete"])
    green = sum(r["area_m2"] for r in geo["green"])
    mapped = roof + road + conc + green
    scale = min(1.0, area_total_m2 / mapped) if mapped > 0 else 1.0
    roof, road, conc, green = (v * scale for v in (roof, road, conc, green))
    rest = max(area_total_m2 - mapped * scale, 0.0)
    rows = [
        ("Rooftops", roof, 0.0),
        ("Roads & Pavements", road, 0.0),
        ("Concrete", conc, rest * paved_share),
        ("Gardens & Open Soil", green, rest * (1 - paved_share)),
    ]
    df = pd.DataFrame(rows, columns=["Surface", "Mapped (m²)", "Assumed (m²)"])
    df["Area (m²)"] = df["Mapped (m²)"] + df["Assumed (m²)"]
    return df


def surface_runoff(areas_m2: dict, C: dict, P_mm: float) -> pd.DataFrame:
    rows = []
    for s in SURFACES:
        A, c = float(areas_m2[s]), float(C[s])
        rows.append({
            "Surface": s, "Area (m²)": A, "Area (ha)": A / 1e4, "C": c,
            "Runoff (m³)": P_mm * A * c / 1000, "Infiltrated (m³)": P_mm * A * (1 - c) / 1000,
        })
    df = pd.DataFrame(rows)
    df["Area share (%)"] = df["Area (m²)"] / max(df["Area (m²)"].sum(), 1e-9) * 100
    df["Runoff share (%)"] = df["Runoff (m³)"] / max(df["Runoff (m³)"].sum(), 1e-9) * 100
    df["Runoff (litres)"] = df["Runoff (m³)"] * 1000
    return df


def _poly_layer(items, name, color, cap=6000):
    data = [{"polygon": it["polygon"], "kind": name, "info": f"{it['area_m2']:,.0f} m²", "color": color}
            for it in items[:cap]]
    return pdk.Layer(
        "PolygonLayer", data, get_polygon="polygon", get_fill_color="color",
        get_line_color=[255, 255, 255, 45], line_width_min_pixels=1, pickable=True,
    )


def render_surface(selected: dict, demo: bool):
    sb = st.sidebar
    sb.subheader(":material/layers: Surface Settings")
    place, lat, lon = label(selected), selected["latitude"], selected["longitude"]
    OSM, MAN = "OpenStreetMap (automatic)", "Manual entry"
    source = "Demo" if demo else sb.radio("Surface data source", [OSM, MAN])
    radius_km = sb.slider("Area radius (km)", 0.2, 1.5, 0.5, 0.1, disabled=source != OSM)
    paved_share = sb.slider("Unmapped land that is paved (%)", 0, 100, 40, 5, disabled=source != OSM) / 100
    with sb.expander("Runoff coefficients (C)", expanded=False):
        extreme = st.checkbox("Extreme storm (≥ 25-year): use adjusted C", value=False)
        C = {s: st.number_input(f"C - {s}", 0.0, 1.0, RUNOFF_C[s][1 if extreme else 0], 0.01, key=f"c_{s}_{extreme}")
             for s in SURFACES}

    _render_module_header(
        "Surface Characteristics Analysis",
        "Land-cover classification, composite runoff coefficient (C), and volume estimation (V = P × A × C ÷ 1000).",
        demo,
    )

    rain = get_rain(selected, demo)
    with st.container(border=True):
        st.markdown("**1. Design rainfall & surface areas**")
        P = st.number_input("Design rainfall depth P for one event / day (mm)", 0.0, 1000.0,
                            float(rain["daily_mm"]) if rain else 64.5, 0.5)
        st.caption(f"Default taken from: {rain['source']}." if rain else "Forecast unavailable - enter rainfall manually.")
        if P == 0:
            st.warning("No rain is forecast, so runoff will be 0. Enter a design rainfall to test a storm.")

        geo = None
        if source == OSM:
            try:
                with st.spinner("Downloading buildings, roads and land cover from OpenStreetMap..."):
                    geo = load_osm(lat, lon, radius_km)
            except OSMError as err:
                st.error(f"{err} You can switch to **Manual entry** in the sidebar.")
                return
            area_total = (2 * radius_km * 1000) ** 2
            area_df = classify_surfaces(geo, area_total, paved_share)
            if area_df["Mapped (m²)"].sum() <= 0:
                st.warning("OpenStreetMap has no mapped buildings or roads here. Use **Manual entry** instead.")
                return
            areas = dict(zip(area_df["Surface"], area_df["Area (m²)"]))
        else:
            if demo:
                st.info("Demo: the 5-hectare dense Kalyan block from the Drainage reference document.")
            cols = st.columns(4)
            ha = {s: cols[i].number_input(f"{s} (ha)", 0.0, 10000.0, SAMPLE_AREAS_HA[s], 0.1, key=f"ha_{s}", disabled=demo)
                  for i, s in enumerate(SURFACES)}
            areas = {s: v * 1e4 for s, v in ha.items()}
            area_df = pd.DataFrame({
                "Surface": SURFACES, "Mapped (m²)": [areas[s] for s in SURFACES],
                "Assumed (m²)": 0.0, "Area (m²)": [areas[s] for s in SURFACES],
            })
            area_total = sum(areas.values())

    if area_total <= 0:
        st.warning("Total area is 0. Enter at least one surface area.")
        return

    res = surface_runoff(areas, C, P)
    tot_A, tot_V = res["Area (m²)"].sum(), res["Runoff (m³)"].sum()
    c_comp = float((res["Area (m²)"] * res["C"]).sum() / tot_A)
    roof_pct = float(res.loc[res["Surface"] == "Rooftops", "Area share (%)"].iloc[0])
    open_pct = float(res.loc[res["Surface"] == "Gardens & Open Soil", "Area share (%)"].iloc[0])
    st.session_state["surface"] = {
        "place": place, "df": res, "A_total_m2": tot_A, "c_comp": c_comp,
        "P_mm": P, "total_runoff_L": tot_V * 1000, "roof_pct": roof_pct, "open_pct": open_pct,
    }

    m = st.columns(4)
    _metric_card(m[0], "Total area", f"{tot_A / 1e4:,.2f} ha")
    _metric_card(m[1], "Composite C", f"{c_comp:.3f}", delta="Adjusted extreme" if extreme else "Standard storm", delta_color="off")
    _metric_card(m[2], "Total runoff", f"{tot_V:,.0f} m³", delta=f"{tot_V * 1000:,.0f} L", delta_color="off")
    _metric_card(m[3], "Impermeable share", f"{100 - open_pct:.0f}%", delta=f"Rooftops {roof_pct:.0f}%", delta_color="off")

    tabs = st.tabs([":material/map: Surface Map", ":material/bar_chart: Areas & Runoff", ":material/description: Report"])
    with tabs[0]:
        if geo is None:
            st.info("The surface map needs the **OpenStreetMap** data source (not manual / demo mode).")
        else:
            layers = [
                _poly_layer(geo["green"], "Garden / open soil", SURF_COLORS["Gardens & Open Soil"]),
                _poly_layer(geo["concrete"], "Concrete / paved", SURF_COLORS["Concrete"]),
                pdk.Layer(
                    "PathLayer",
                    [{"path": r["path"], "width": r["width"], "kind": "Road: " + r["type"], "info": f"width ≈ {r['width']:g} m"}
                     for r in geo["roads"]],
                    get_path="path", get_color=SURF_COLORS["Roads & Pavements"], get_width="width",
                    width_units="meters", width_min_pixels=1, pickable=True,
                ),
                _poly_layer(geo["roofs"], "Rooftop", SURF_COLORS["Rooftops"]),
            ]
            with st.container(border=True):
                st.pydeck_chart(pdk.Deck(layers=layers, initial_view_state=_view(lat, lon, radius_km), map_style=None, tooltip={"text": "{kind}\n{info}"}))

    with tabs[1]:
        c1, c2 = st.columns(2)
        fig = go.Figure(go.Pie(
            labels=res["Surface"], values=res["Area (m²)"], hole=0.55, sort=False,
            marker=dict(colors=[f"rgb({v[0]},{v[1]},{v[2]})" for v in SURF_COLORS.values()]),
        ))
        _style_fig(fig, title="Share of area", height=350)
        c1.plotly_chart(fig, width="stretch")

        fig = go.Figure()
        fig.add_bar(x=res["Surface"], y=res["Runoff (m³)"], name="Runoff", marker_color="#ef4444")
        fig.add_bar(x=res["Surface"], y=res["Infiltrated (m³)"], name="Soaks into ground", marker_color="#22c55e")
        _style_fig(fig, title=f"Where {P:g} mm of rain goes", yaxis_title="m³", height=350, barmode="stack")
        c2.plotly_chart(fig, width="stretch")

    with tabs[2]:
        show = res[["Surface", "Area (ha)", "Area share (%)", "C", "Runoff (m³)", "Runoff (litres)", "Runoff share (%)"]].round(3)
        st.dataframe(show, hide_index=True, width="stretch")
        st.download_button("Download surface report (CSV)", show.to_csv(index=False), file_name="surface_runoff_report.csv", mime="text/csv")

    st.divider()
    _render_handoff_banner(
        "Next in pipeline: Drainage Infrastructure",
        f"Composite C ({c_comp:.3f}), rooftop share ({roof_pct:.0f}%), open ground ({open_pct:.0f}%), and "
        f"runoff volume ({tot_V * 1000:,.0f} L) are ready to feed Drainage and Water Storage.",
        target_key="drainage", target_label="Open Drainage Analysis",
    )


# ======================= Feature 4: Drainage Infrastructure =======================
DRAIN_SHAPES = ["Rectangular", "Trapezoidal", "Circular"]
DR_WATCH, DR_OVER = 0.80, 1.00
MCDA_W = {
    "Drainage deficit": 0.25, "Rainfall potential": 0.20, "Runoff imperviousness": 0.20,
    "Terrain slope": 0.15, "Open space & soil": 0.20,
}
COL = {
    "seg": "Segment", "shape": "Shape", "b": "Width / dia (m)", "H": "Depth H (m)",
    "z": "Side slope z", "S": "Slope S", "n": "Manning n", "silt": "Silt depth (m)",
    "A": "Catchment (ha)", "il": "Invert level (m)",
}


def drain_capacity(shape, b, H, z, S, n, silt=0.0):
    if shape == "Circular":
        H = b
    if min(b, H, S, n) <= 0:
        return None
    zero = {"y": 0.0, "A": 0.0, "P": 0.0, "R": 0.0, "V": 0.0, "Q": 0.0}
    if shape == "Circular":
        y = max(0.8 * b - silt, 0.0)
        if y <= 0:
            return zero
        th = 2 * math.acos(1 - 2 * min(y / b, 1.0))
        A, P = b * b / 8 * (th - math.sin(th)), b * th / 2
    else:
        y = max(H - max(0.30, 0.30 * H) - silt, 0.0)
        if y <= 0:
            return zero
        A, P = (b * y, b + 2 * y) if shape == "Rectangular" else ((b + z * y) * y, b + 2 * y * math.sqrt(1 + z * z))
    R = A / P
    V = R ** (2 / 3) * math.sqrt(S) / n
    return {"y": y, "A": A, "P": P, "R": R, "V": V, "Q": A * V}


def peak_runoff(c, i_mm_hr, area_ha):
    return c * i_mm_hr * area_ha / 360


def shave_loop(q_runoff, q_cap, i, c_rwh, a_max_ha, step=0.05):
    if q_cap <= 0:
        return None, float("inf")
    a = 0.0
    while a <= a_max_ha + 1e-9:
        q_net = max(0.0, q_runoff - peak_runoff(c_rwh, i, a))
        if q_net / q_cap <= DR_OVER:
            return a, q_net / q_cap
        a += step
    return None, max(0.0, q_runoff - peak_runoff(c_rwh, i, a_max_ha)) / q_cap


def mcda_scores(dr, daily_mm, c_comp, slope_pct, open_pct):
    clip = lambda v: float(np.clip(v, 0, 100))
    return {
        "Drainage deficit": clip((dr - DR_WATCH) / (1.5 - DR_WATCH) * 100),
        "Rainfall potential": clip(daily_mm / 152 * 100),
        "Runoff imperviousness": clip((c_comp - 0.10) / (0.85 - 0.10) * 100),
        "Terrain slope": 100.0 if slope_pct <= 4 else clip((15 - slope_pct) / (15 - 4) * 100),
        "Open space & soil": clip(open_pct / 30 * 100),
    }


def route_actions(dr, backflow, zone_gap, roof_pct, slope_pct, open_pct):
    acts = []
    if backflow:
        acts.append("O1: backflow - flap / non-return gates or detention basin")
    if zone_gap:
        acts.append("O1: coverage gap - add drains, desilt, or build a detention basin")
    if dr < DR_WATCH:
        acts.append("O4: standard conservation RWH")
    else:
        rooftop_ok, pit_ok = roof_pct >= 25, (slope_pct <= 4 and open_pct >= 10)
        if rooftop_ok:
            acts.append("O2: rooftop RWH storage tanks")
        if pit_ok:
            acts.append("O3: recharge pits / trenches / bioswales")
        if dr > DR_OVER and not (rooftop_ok or pit_ok):
            acts.append("O1: civic drain upgrade or desilting")
    return "; ".join(acts) if acts else "No action flagged"


def _default_segments(area_ha):
    return pd.DataFrame([
        {COL["seg"]: "Roadside box drain (clean)", COL["shape"]: "Rectangular", COL["b"]: 1.0, COL["H"]: 1.0, COL["z"]: 0.0, COL["S"]: 0.002, COL["n"]: 0.015, COL["silt"]: 0.0, COL["A"]: area_ha, COL["il"]: None},
        {COL["seg"]: "Same drain, silted", COL["shape"]: "Rectangular", COL["b"]: 1.0, COL["H"]: 1.0, COL["z"]: 0.0, COL["S"]: 0.002, COL["n"]: 0.025, COL["silt"]: 0.0, COL["A"]: area_ha, COL["il"]: None},
        {COL["seg"]: "Circular culvert", COL["shape"]: "Circular", COL["b"]: 0.9, COL["H"]: 0.9, COL["z"]: 0.0, COL["S"]: 0.004, COL["n"]: 0.013, COL["silt"]: 0.0, COL["A"]: 3.0, COL["il"]: None},
    ])


@st.fragment
def _drainage_mcda_panel(out: pd.DataFrame) -> None:
    pick = st.selectbox("Segment for the site-suitability breakdown", out["Segment"].tolist(), key="mcda_seg_pick")
    sc = out.loc[out["Segment"] == pick, "_scores"].iloc[0]
    total_score = sum(MCDA_W[k] * sc[k] for k in MCDA_W)
    fig = go.Figure(go.Bar(
        x=list(MCDA_W), y=[MCDA_W[k] * sc[k] for k in MCDA_W],
        marker_color="#22c55e", text=[f"{MCDA_W[k] * sc[k]:.1f}" for k in MCDA_W], textposition="outside",
    ))
    _style_fig(fig, title=f"RWH suitability score = {total_score:.1f} / 100", yaxis_title="Weighted points", height=340)
    st.plotly_chart(fig, width="stretch")


def render_drainage(selected: dict, demo: bool):
    sb = st.sidebar
    sb.subheader(":material/waves: Drainage Settings")
    place, lat, lon = label(selected), selected["latitude"], selected["longitude"]
    radius_km = sb.slider("Area radius (km)", 0.2, 1.5, 0.5, 0.1, key="drain_radius", disabled=demo)
    grid_n = sb.select_slider("Sub-zones per side (coverage check)", options=[3, 4, 5, 6], value=4)
    dd_min = sb.number_input("Low drainage density below (km/km²)", 0.1, 20.0, 1.0, 0.1)

    rain = get_rain(selected, demo)
    with sb.expander("Storm parameters", expanded=True):
        preset = st.radio("Rainfall intensity i", ["Forecast peak hour", "Moderate cloudburst (75 mm/hr)", "Severe cloudburst (100 mm/hr)", "Custom"])
        if preset == "Forecast peak hour":
            i_mm = rain["hourly_mm"] if rain and rain["hourly_mm"] > 0 else 75.0
        elif preset.startswith("Moderate"):
            i_mm = 75.0
        elif preset.startswith("Severe"):
            i_mm = 100.0
        else:
            i_mm = st.number_input("Custom intensity (mm/hr)", 1.0, 500.0, 60.0, 5.0)
        t_hr = st.number_input("Storm duration (hours)", 0.25, 24.0, 1.0, 0.25)

    with sb.expander("Backflow check & RWH", expanded=False):
        use_mwl = st.checkbox("Compare drain invert with river / lake level", False)
        mwl = st.number_input("Max water level of receiving water (m)", value=0.0, disabled=not use_mwl)
        c_rwh = st.number_input("Rooftop runoff coefficient", 0.1, 1.0, 0.85, 0.05)
        eta = st.slider("Collection efficiency η", 0.75, 0.90, 0.85, 0.01)

    _render_module_header("Drainage Infrastructure Analysis", "CPHEEO Rational Method + Manning's equation, coverage density checks, and RWH peak shaving.", demo)

    drains, inv_ok = [], True
    if demo:
        drains = make_demo_drains(lat, lon, radius_km)
        st.info("Demo: synthetic drain network (the south-east corner has no drains on purpose).")
    else:
        try:
            with st.spinner("Downloading drains from OpenStreetMap..."):
                drains = load_osm(lat, lon, radius_km)["drains"]
        except OSMError as err:
            inv_ok = False
            st.warning(f"{err} Drain inventory is unavailable - the capacity check below still works.")

    area_km2 = (2 * radius_km) ** 2
    terrain = _stored("terrain", place)
    zone_gap = False

    if inv_ok:
        with st.expander("1. Drainage locations and density map", expanded=True):
            total_km = sum(d["length_m"] for d in drains) / 1000
            dd = total_km / area_km2
            dd_grid = drain_density_grid(drains, lat, lon, radius_km, grid_n)
            n_low = int((dd_grid < dd_min).sum())
            zone_gap = dd < dd_min or (bool(terrain and terrain["sink_count"] > 0) and n_low > 0)

            m = st.columns(4)
            _metric_card(m[0], "Drains mapped", f"{len(drains)}")
            _metric_card(m[1], "Total drain length", f"{total_km:.2f} km")
            _metric_card(m[2], "Drainage density D_d", f"{dd:.2f} km/km²")
            _metric_card(m[3], "Sub-zones below limit", f"{n_low} of {grid_n * grid_n}")

    surf = _stored("surface", place)
    with st.expander("Catchment characteristics (taken from Surface analysis - editable)", expanded=surf is None):
        c1, c2, c3, c4 = st.columns(4)
        c_comp = c1.number_input("Composite runoff coeff C", 0.05, 1.0, round(surf["c_comp"], 3) if surf else 0.73, 0.01, key=f"d_c_{surf is not None}")
        roof_pct = c2.number_input("Rooftop share (%)", 0.0, 100.0, round(surf["roof_pct"], 1) if surf else 40.0, 1.0, key=f"d_r_{surf is not None}")
        open_pct = c3.number_input("Open ground share (%)", 0.0, 100.0, round(surf["open_pct"], 1) if surf else 10.0, 1.0, key=f"d_o_{surf is not None}")
        slope_default = (math.tan(math.radians(terrain["mean_slope"])) * 100) if terrain else 2.0
        slope_pct = c4.number_input("Ground slope (%)", 0.0, 100.0, round(slope_default, 1), 0.5, key=f"d_s_{terrain is not None}")
    P_daily = rain["daily_mm"] if rain and rain["daily_mm"] > 0 else 100.0

    with st.container(border=True):
        st.markdown("**2. Drain segments (editable)**")
        seg = st.data_editor(
            _default_segments(5.0 if not surf else round(min(5.0, surf["A_total_m2"] / 1e4), 2)),
            num_rows="dynamic", hide_index=True, width="stretch", key="drain_segments",
        )

    rows = []
    for _, r in seg.iterrows():
        try:
            shape = r[COL["shape"]]
            vals = [float(r[COL[k]]) for k in ("b", "H", "z", "S", "n", "silt", "A")]
        except (TypeError, ValueError, KeyError):
            continue
        if shape not in DRAIN_SHAPES or any(math.isnan(v) for v in vals):
            continue
        b, H, z, S, n, silt, A = vals
        cap = drain_capacity(shape, b, H, z, S, n, silt)
        if cap is None or A <= 0:
            continue
        q_run = peak_runoff(c_comp, i_mm, A)
        dr = q_run / cap["Q"] if cap["Q"] > 0 else 99.0
        status = "Adequate" if dr < DR_WATCH else "Watch zone" if dr <= DR_OVER else "Overloaded"
        q_exc = max(0.0, q_run - cap["Q"])
        il = r.get(COL["il"])
        backflow = bool(use_mwl and il is not None and pd.notna(il) and float(il) < mwl)
        a_rwh, dr_new = shave_loop(q_run, cap["Q"], i_mm, c_rwh, A)
        roof_avail = A * roof_pct / 100
        sc = mcda_scores(dr, P_daily, c_comp, slope_pct, open_pct)
        score = sum(MCDA_W[k] * sc[k] for k in MCDA_W)
        rows.append({
            "Segment": r[COL["seg"]], "Q runoff (m³/s)": q_run, "Q capacity (m³/s)": cap["Q"],
            "Velocity (m/s)": cap["V"], "DR": dr, "Status": status, "Excess volume (m³)": q_exc * t_hr * 3600,
            "Backflow": "YES" if backflow else "no",
            "RWH area to fix (ha)": a_rwh if a_rwh is not None else float("nan"),
            "DR after RWH": dr_new, "Roof area available (ha)": roof_avail,
            "Harvest per event (L)": roof_avail * 1e4 * P_daily * c_rwh * eta,
            "RWH suitability (0-100)": score,
            "Actions": route_actions(dr, backflow, zone_gap, roof_pct, slope_pct, open_pct),
            "_scores": sc, "_Q": q_run, "_Qc": cap["Q"], "_conveyed": min(q_run, cap["Q"]) * t_hr * 3600 * 1000,
        })
    if not rows:
        st.warning("Enter at least one complete, valid drain segment in the table.")
        return

    out = pd.DataFrame(rows)
    st.session_state["drainage"] = {
        "place": place, "conveyed_L": float(out["_conveyed"].sum()),
        "worst_dr": float(out["DR"].max()), "excess_m3": float(out["Excess volume (m³)"].sum()),
        "i_mm": i_mm, "t_hr": t_hr,
    }

    tabs = st.tabs([":material/compare_arrows: Demand vs Capacity", ":material/water_drop: RWH Relief & Site Score", ":material/table_chart: Full Table"])
    with tabs[0]:
        fig = go.Figure(go.Bar(x=out["Segment"], y=out["DR"], text=out["DR"].round(2), textposition="outside"))
        _style_fig(fig, title="Demand-to-capacity ratio (DR)", height=360)
        st.plotly_chart(fig, width="stretch")
    with tabs[1]:
        _drainage_mcda_panel(out)
    with tabs[2]:
        full = out.drop(columns=[c for c in out.columns if c.startswith("_")])
        st.dataframe(full.round(3), hide_index=True, width="stretch")
        st.download_button("Download drainage report (CSV)", full.to_csv(index=False), file_name="drainage_report.csv", mime="text/csv")

    st.divider()
    _render_handoff_banner(
        "Next in pipeline: Water Storage Capacity",
        f"Conveyed storm volume ({float(out['_conveyed'].sum()):,.0f} L over {t_hr:g} h) is saved as diverted flow (D).",
        target_key="storage", target_label="Open Storage Capacity",
    )


# ======================= Feature 5: Water Storage Capacity =======================
def storage_calc(tanks: pd.DataFrame, R_L: float, D_L: float, eta: float) -> dict:
    T = float(tanks["capacity"].sum())
    W0 = float(tanks["water"].sum())
    E = T - W0
    H = max(R_L - D_L, 0.0) * eta
    W = min(H, E)
    U = (W0 + W) / T * 100 if T > 0 else 0.0
    A = max(0.0, H - E)
    return {"T": T, "W0": W0, "E": E, "R": R_L, "D": D_L, "eta": eta, "H": H, "W": W, "U": U, "A": A,
            "U_before": W0 / T * 100 if T > 0 else 0.0, "overflow": H - W}


def render_storage(selected: dict, demo: bool):
    sb = st.sidebar
    sb.subheader(":material/water: Storage Settings")
    place = label(selected)
    eta = sb.slider("Collection efficiency η", 0.50, 1.00, 0.80, 0.05)
    d_mode = sb.radio("Runoff diverted away from harvesting (D)", ["None (D = 0)", "From drainage analysis", "Manual"])
    tank_size = sb.number_input("Standard tank size for suggestions (litres)", 500.0, 1e6, 5000.0, 500.0)

    _render_module_header("Water Storage Capacity Analysis", "Event harvest balance, empty tank capacity check, utilization ratio, and additional tank sizing.", demo)

    surf = _stored("surface", place)
    if surf:
        chosen = _multi_pills("Surfaces that feed the tanks", SURFACES, default=SURFACES, key="storage_surfaces")
        sel = surf["df"][surf["df"]["Surface"].isin(chosen)]
        R_L = float(sel["Runoff (litres)"].sum())
    else:
        rain = get_rain(selected, demo)
        c1, c2, c3 = st.columns(3)
        A_m2 = c1.number_input("Catchment area (m²)", 1.0, 1e8, 1000.0, 100.0)
        C_in = c2.number_input("Runoff coefficient C", 0.05, 1.0, 0.85, 0.05)
        P_in = c3.number_input("Rainfall (mm)", 0.0, 1000.0, float(rain["daily_mm"]) if rain else 64.5, 0.5)
        R_L = P_in * A_m2 * C_in

    D_L = 0.0
    if d_mode == "From drainage analysis":
        dr = _stored("drainage", place)
        if dr:
            D_L = dr["conveyed_L"]
    elif d_mode == "Manual":
        D_L = st.number_input("Diverted volume D (litres)", 0.0, 1e12, 0.0, 100.0)
    D_L = min(D_L, R_L)

    tanks_in = st.data_editor(
        pd.DataFrame({"Tank": ["Tank 1", "Tank 2"], "Capacity (L)": [10000.0, 5000.0], "Water now (L)": [2000.0, 0.0]}),
        num_rows="dynamic", hide_index=True, width="stretch", key="tank_table",
    )
    tanks = pd.DataFrame({
        "name": tanks_in["Tank"].fillna("Tank").astype(str),
        "capacity": pd.to_numeric(tanks_in["Capacity (L)"], errors="coerce").fillna(0.0),
        "water": pd.to_numeric(tanks_in["Water now (L)"], errors="coerce").fillna(0.0),
    })
    tanks = tanks[tanks["capacity"] > 0].reset_index(drop=True)
    if tanks.empty:
        st.warning("Add at least one tank with a capacity above 0 litres.")
        return
    tanks["water"] = tanks["water"].clip(upper=tanks["capacity"])

    r = storage_calc(tanks, R_L, D_L, eta)
    st.session_state["storage"] = {"place": place, **r}

    m = st.columns(5)
    _metric_card(m[0], "Total capacity (T)", f"{r['T']:,.0f} L")
    _metric_card(m[1], "Water stored (W₀)", f"{r['W0']:,.0f} L")
    _metric_card(m[2], "Empty capacity (E)", f"{r['E']:,.0f} L")
    _metric_card(m[3], "Harvestable (H)", f"{r['H']:,.0f} L")
    _metric_card(m[4], "Utilization (U)", f"{r['U']:.1f}%", delta=f"{r['U'] - r['U_before']:+.1f} pts", delta_color="off")

    if r["A"] > 0:
        st.warning(f"Additional storage required: **{r['A']:,.0f} L** (~{math.ceil(r['A'] / tank_size)} tank(s) of {tank_size:,.0f} L).")

    rep = pd.DataFrame({
        "Item": ["T", "W0", "E", "R", "D", "eta", "H", "W", "U", "A", "overflow"],
        "Value": [r["T"], r["W0"], r["E"], r["R"], r["D"], r["eta"], r["H"], r["W"], r["U"], r["A"], r["overflow"]],
    }).round(2)
    st.dataframe(rep, hide_index=True, width="stretch")
    st.download_button("Download storage report (CSV)", rep.to_csv(index=False), file_name="storage_report.csv", mime="text/csv")


# ======================= Overview Executive Hub =======================
def _pipeline_snapshot(place: str | None) -> dict:
    if not place:
        return {"done": 0, "rain": None, "terrain": None, "surface": None, "drainage": None, "storage": None}
    rain = st.session_state.get("assessment") if st.session_state.get("assessment_place") == place else None
    terrain = _stored("terrain", place)
    surface = _stored("surface", place)
    drainage = _stored("drainage", place)
    storage = _stored("storage", place)
    done = sum(x is not None for x in (rain, terrain, surface, drainage, storage))
    return {"done": done, "rain": rain, "terrain": terrain, "surface": surface, "drainage": drainage, "storage": storage}


def render_overview(selected: dict | None, demo: bool) -> None:
    st.title("Rainfall & Terrain Analysis")
    st.caption("End-to-end stormwater screening workspace.")
    if not selected:
        _render_site_required("the analysis pipeline")
        return
    place = label(selected)
    snap = _pipeline_snapshot(place)
    st.progress(float(snap["done"] / 5.0))
    st.caption(f"Pipeline completion: {snap['done']} of 5 stages ready for {place}.")


# ======================= Router =======================
st.set_page_config(page_title="Rainfall & Terrain Analysis", page_icon=":material/water_drop:", layout="wide", initial_sidebar_state="expanded")


def _active_context() -> tuple[dict | None, bool]:
    demo = bool(st.session_state.get("demo_mode", False))
    if demo:
        selected = DEMO_PLACE
        st.session_state["location"] = selected
    else:
        selected = st.session_state.get("_real_location")
        if selected is None:
            curr = st.session_state.get("location")
            selected = curr if (curr and curr.get("name") != DEMO_PLACE["name"]) else None
        st.session_state["location"] = selected
    return selected, demo


p_overview = st.Page(lambda: render_overview(*_active_context()), title="Overview", icon=":material/dashboard:", url_path="overview", default=True)
p_rainfall = st.Page(lambda: (render_rainfall(*_active_context()) if _active_context()[0] else _render_site_required("Rainfall Forecast")), title="Rainfall Forecast", icon=":material/water_drop:", url_path="rainfall")
p_elevation = st.Page(lambda: (render_elevation(*_active_context()) if _active_context()[0] else _render_site_required("Elevation Analysis")), title="Elevation Analysis", icon=":material/terrain:", url_path="elevation")
p_surface = st.Page(lambda: (render_surface(*_active_context()) if _active_context()[0] else _render_site_required("Surface Characteristics")), title="Surface Characteristics", icon=":material/layers:", url_path="surface")
p_drainage = st.Page(lambda: (render_drainage(*_active_context()) if _active_context()[0] else _render_site_required("Drainage Infrastructure")), title="Drainage Infrastructure", icon=":material/waves:", url_path="drainage")
p_storage = st.Page(lambda: (render_storage(*_active_context()) if _active_context()[0] else _render_site_required("Water Storage Capacity")), title="Water Storage Capacity", icon=":material/water:", url_path="storage")

st.session_state["_nav_pages"] = {
    "overview": p_overview, "rainfall": p_rainfall, "elevation": p_elevation,
    "surface": p_surface, "drainage": p_drainage, "storage": p_storage,
}

pg = st.navigation(
    {"Workspace": [p_overview], "Analysis Pipeline": [p_rainfall, p_elevation, p_surface, p_drainage, p_storage]},
    position="sidebar",
)

st.sidebar.divider()
st.sidebar.toggle("Demo mode (sample data)", value=False, key="demo_mode")
sidebar_status_slot = st.sidebar.empty()
st.sidebar.divider()

_sel, _demo = _active_context()
_render_active_site_bar(_sel, _demo)
pg.run()

with sidebar_status_slot.container():
    if _sel:
        _snap = _pipeline_snapshot(label(_sel))
        st.caption(f"Pipeline readiness: {_snap['done']} / 5 complete")
        st.progress(float(_snap["done"] / 5.0))
    else:
        st.caption("Pipeline readiness: select a site")