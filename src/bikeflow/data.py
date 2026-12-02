"""Loading, cleaning and aggregation of Citi Bike trips (BikeFlow project).

Statistical unit i = (start station, day, time slot).
  Y_i  : number of departures observed in the unit
  e_i  : exposure = slot length, in hours
  X_ij : duration (minutes) of the j-th trip leaving in the unit (amounts, step 11)
"""
from __future__ import annotations

import io
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

# The standalone monthly archive no longer exists: June 2022 is a zip nested in the yearly archive.
SOURCE_URL = "https://s3.amazonaws.com/tripdata/2022-citibike-tripdata.zip"
SOURCE_MEMBER = "2022-citibike-tripdata/202206-citibike-tripdata.zip"
MONTH_START = pd.Timestamp("2022-06-01")
MONTH_END = pd.Timestamp("2022-07-01")

# Slots follow usage regimes; unequal lengths give a varying exposure.
SLOTS = [  # (name, first hour included, first hour excluded)
    ("night", 0, 6),
    ("morning_peak", 6, 10),
    ("midday", 10, 16),
    ("evening_peak", 16, 19),
    ("evening", 19, 24),
]
SLOT_HOURS = {name: end - start for name, start, end in SLOTS}
HOLIDAYS = {pd.Timestamp("2022-06-20")}  # Juneteenth (federal holiday, observed on the Monday)
CENTRE = (40.7580, -73.9855)  # Times Square, reference point for centrality
MAX_DURATION_MIN = 24 * 60

DTYPES = {
    "ride_id": "string",
    "rideable_type": "category",
    "start_station_name": "string",
    "start_station_id": "string",  # mixed identifier formats: must be read as text
    "end_station_name": "string",
    "end_station_id": "string",
    "member_casual": "category",
}


class _HttpRangeFile(io.RawIOBase):
    """Read-only remote file based on HTTP Range requests.

    Lets us read one member of a large zip without downloading the whole archive.
    """

    def __init__(self, url: str):
        self.url, self.pos = url, 0
        head = urllib.request.Request(url, method="HEAD")
        self.size = int(urllib.request.urlopen(head).headers["Content-Length"])

    def seekable(self):
        return True

    def readable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, offset, whence=0):
        self.pos = {0: offset, 1: self.pos + offset, 2: self.size + offset}[whence]
        return self.pos

    def readinto(self, buf):
        if len(buf) == 0 or self.pos >= self.size:
            return 0
        end = min(self.pos + len(buf), self.size) - 1
        req = urllib.request.Request(self.url, headers={"Range": f"bytes={self.pos}-{end}"})
        data = urllib.request.urlopen(req).read()
        buf[: len(data)] = data
        self.pos += len(data)
        return len(data)


def download(dest_dir: str | Path, url: str = SOURCE_URL, member: str = SOURCE_MEMBER) -> list[Path]:
    """Extract the June 2022 CSV files from the official yearly archive (zip within a zip)."""
    dest_dir = Path(dest_dir)
    dest_dir.mkdir(parents=True, exist_ok=True)
    outer = zipfile.ZipFile(io.BufferedReader(_HttpRangeFile(url), 1 << 20))
    inner = zipfile.ZipFile(io.BytesIO(outer.read(member)))
    out = []
    for name in inner.namelist():
        if name.endswith(".csv") and not name.startswith("__MACOSX"):
            target = dest_dir / Path(name).name
            target.write_bytes(inner.read(name))
            out.append(target)
    return sorted(out)


def load_trips(paths) -> pd.DataFrame:
    """Read one or several trip CSV files with explicit dtypes."""
    if isinstance(paths, (str, Path)):
        paths = [paths]
    frames = [
        pd.read_csv(p, dtype=DTYPES, parse_dates=["started_at", "ended_at"])
        for p in paths
    ]
    return pd.concat(frames, ignore_index=True)


def quality_report(trips: pd.DataFrame) -> pd.DataFrame:
    """Summary of the quality checks on the raw trips."""
    dur = (trips["ended_at"] - trips["started_at"]).dt.total_seconds() / 60
    checks = {
        "rows": len(trips),
        "duplicated ride_id": int(trips["ride_id"].duplicated().sum()),
        "fully duplicated rows": int(trips.duplicated().sum()),
        "start outside the month": int(((trips["started_at"] < MONTH_START) | (trips["started_at"] >= MONTH_END)).sum()),
        "missing start station": int(trips["start_station_id"].isna().sum()),
        "missing end station": int(trips["end_station_id"].isna().sum()),
        "missing end coordinates": int(trips["end_lat"].isna().sum()),
        "duration <= 0": int((dur <= 0).sum()),
        "duration < 1 min": int((dur < 1).sum()),
        "duration > 24 h": int((dur > MAX_DURATION_MIN).sum()),
    }
    return pd.Series(checks, name="value").to_frame()


def clean_trips(trips: pd.DataFrame) -> pd.DataFrame:
    """Keep the month, compute durations and flag usable ones.

    A trip starting outside the month is dropped. A trip with no end station or longer than 24 h
    is still a departure (counted in Y) but has no valid amount (flag ``amount_ok``).
    """
    t = trips.drop_duplicates("ride_id")
    t = t[(t["started_at"] >= MONTH_START) & (t["started_at"] < MONTH_END)].copy()
    t["duration_min"] = (t["ended_at"] - t["started_at"]).dt.total_seconds() / 60
    t["amount_ok"] = (
        t["end_station_id"].notna()
        & (t["duration_min"] > 0)
        & (t["duration_min"] <= MAX_DURATION_MIN)
    )
    t["date"] = t["started_at"].dt.normalize()
    hour = t["started_at"].dt.hour
    t["slot"] = pd.cut(
        hour,
        bins=[s for _, s, _ in SLOTS] + [24],
        right=False,
        labels=[n for n, _, _ in SLOTS],
    )
    return t.reset_index(drop=True)


def station_table(trips: pd.DataFrame, radius_km: float = 0.5) -> pd.DataFrame:
    """Station covariates: median position, distance to the centre, local density."""
    st = (
        trips.groupby("start_station_id")
        .agg(
            station_name=("start_station_name", "first"),
            lat=("start_lat", "median"),
            lng=("start_lng", "median"),
        )
        .reset_index()
    )
    st["dist_centre_km"] = haversine_km(st["lat"], st["lng"], *CENTRE)
    lat = np.radians(st["lat"].to_numpy())[:, None]
    lng = np.radians(st["lng"].to_numpy())[:, None]
    d = _haversine_rad(lat, lng, lat.T, lng.T)
    st["n_stations_500m"] = (d < radius_km).sum(axis=1) - 1
    return st


def build_units(trips: pd.DataFrame) -> pd.DataFrame:
    """Complete station x day x slot grid, zeros included."""
    stations = station_table(trips)
    dates = pd.date_range(MONTH_START, MONTH_END - pd.Timedelta(days=1), freq="D")
    slots = [n for n, _, _ in SLOTS]
    grid = pd.MultiIndex.from_product(
        [stations["start_station_id"], dates, slots],
        names=["start_station_id", "date", "slot"],
    ).to_frame(index=False)

    counts = (
        trips.groupby(["start_station_id", "date", "slot"], observed=True)
        .size()
        .rename("y")
        .reset_index()
    )
    counts["slot"] = counts["slot"].astype(str)
    u = grid.merge(counts, how="left", on=["start_station_id", "date", "slot"])
    u["y"] = u["y"].fillna(0).astype(int)
    u["exposure_h"] = u["slot"].map(SLOT_HOURS).astype(float)
    u["slot"] = pd.Categorical(u["slot"], categories=slots, ordered=True)
    u["day_of_week"] = pd.Categorical(
        u["date"].dt.day_name(),
        categories=["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"],
        ordered=True,
    )
    u["weekend"] = u["date"].dt.day_of_week >= 5
    u["holiday"] = u["date"].isin(HOLIDAYS)
    u["day_of_month"] = u["date"].dt.day
    u = u.merge(stations, on="start_station_id", how="left")
    u.insert(0, "unit_id", np.arange(len(u)))
    return u


def attach_unit_id(trips: pd.DataFrame, units: pd.DataFrame) -> pd.DataFrame:
    """Link each trip (amount) to its unit."""
    key = units[["unit_id", "start_station_id", "date", "slot"]].copy()
    key["slot"] = key["slot"].astype(str)
    t = trips.copy()
    t["slot"] = t["slot"].astype(str)
    return t.merge(key, on=["start_station_id", "date", "slot"], how="left")


def prepare(raw_dir: str | Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Full pipeline: (download if needed) -> load -> clean -> aggregate.

    Returns ``(trips, units)``: cleaned trips (with ``duration_min`` and ``amount_ok``) and the
    station x day x slot table with ``y``, ``exposure_h`` and covariates.
    """
    raw_dir = Path(raw_dir)
    paths = sorted(raw_dir.glob("202206-citibike-tripdata*.csv"))
    if not paths:
        paths = download(raw_dir)
    trips = clean_trips(load_trips(paths))
    return trips, build_units(trips)


def raw_rates(units: pd.DataFrame, by: str) -> pd.DataFrame:
    """Raw rate sum(Y) / sum(e) for each level of a covariate."""
    g = units.groupby(by, observed=True).agg(
        n_units=("y", "size"), sum_y=("y", "sum"), sum_e=("exposure_h", "sum"),
        mean_y=("y", "mean"), var_y=("y", "var"), zero_share=("y", lambda s: (s == 0).mean()),
    )
    g["rate_per_h"] = g["sum_y"] / g["sum_e"]
    return g


def haversine_km(lat1, lng1, lat2, lng2):
    return _haversine_rad(np.radians(lat1), np.radians(lng1), np.radians(lat2), np.radians(lng2))


def _haversine_rad(lat1, lng1, lat2, lng2):
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lng2 - lng1) / 2) ** 2
    return 2 * 6371.0 * np.arcsin(np.sqrt(a))
