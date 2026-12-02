# Data sheet — Citi Bike trips, June 2022

## Source and licence

| Item | Value |
|---|---|
| Publisher | Citi Bike (Lyft / NYC Bike Share), New York City |
| URL | <https://s3.amazonaws.com/tripdata/2022-citibike-tripdata.zip> |
| Member used | `2022-citibike-tripdata/202206-citibike-tripdata.zip` (4 CSV files) |
| Licence | Citi Bike Data License Agreement, <https://citibikenyc.com/data-sharing-policy> (checked 2026-12-02). Grants a non-exclusive, royalty-free licence to use the data for any lawful purpose. The data may not be redistributed as a stand-alone dataset, but may be used as source material in non-commercial analyses and reports. This is why the repository ships the download script and never the raw files. |
| Download date | 2026-12-01 |
| Access | public, downloaded by `scripts/download_data.py` (HTTP range requests, only the June member is read) |

The standalone monthly archive (`202206-citibike-tripdata.csv.zip`) no longer exists at its former address;
June 2022 is now a zip nested in the yearly archive.

## Size

| Stage | Rows |
|---|---|
| Raw trips (4 files: 1,000,000 + 1,000,000 + 1,000,000 + 343,914) | 3,343,914 |
| Dropped: start outside June 2022 | 641 |
| Cleaned trips | 3,343,273 |
| Of which with a valid amount (duration) | 3,336,901 |
| Statistical units (1,557 stations × 30 days × 5 slots) | 233,550 |

## Mapping to the project roles

| Role | Definition |
|---|---|
| Unit i | (start station, day, time slot) |
| Count Y_i | number of departures in the unit; zeros included |
| Exposure e_i | slot length in hours: night 6, morning_peak 4, midday 6, evening_peak 3, evening 5 |
| Groups | start station (1,557 levels, very unequal sizes) |
| Covariates | slot, day of week, weekend, holiday (Juneteenth, 2022-06-20), distance to Times Square, stations within 500 m, latitude, longitude, day of month |
| Amounts X_ij | trip duration in minutes, linked to the unit through `unit_id` |

## Data dictionary (raw trips)

| Column | Type | Description |
|---|---|---|
| `ride_id` | text | unique trip identifier |
| `rideable_type` | category | bike type (classic, electric, docked) |
| `started_at`, `ended_at` | datetime | trip start and end |
| `start_station_name`, `start_station_id` | text | start station (identifier read as text: formats are mixed) |
| `end_station_name`, `end_station_id` | text | end station, missing for some trips |
| `start_lat`, `start_lng` | float | start coordinates |
| `end_lat`, `end_lng` | float | end coordinates, missing for some trips |
| `member_casual` | category | rider type: member or casual |

## Known quality issues

- 641 trips start outside June 2022 (rentals opened in May): dropped.
- 6,324 trips have no end station and 4,273 last more than 24 h; 6,372 trips in total have no valid amount. They keep their departure in Y_i but are excluded from the amounts of step 11.
- Station identifiers mix formats (`5137.10`): they must be read as text.
- No duplicated `ride_id`; the operator already removes trips under 60 s.
- Y_i is observed departures, not demand: an empty station cannot record a departure (censoring).
- One month only: no seasonality can be studied, and nothing is known about weather, which is a common factor across stations.

## Loading

```python
from bikeflow import data
trips, units = data.prepare("data/raw")   # downloads the data first if needed
```
