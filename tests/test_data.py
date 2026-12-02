import pandas as pd

from bikeflow import data as D

def _toy():
    rows = [
        ("a", "2022-06-01 07:10", "2022-06-01 07:20", "S1", "S2"),
        ("b", "2022-06-01 07:50", "2022-06-01 08:05", "S1", None),
        ("c", "2022-06-02 23:00", "2022-06-04 01:00", "S2", "S1"),
        ("d", "2022-05-31 12:00", "2022-05-31 12:10", "S2", "S1"),
    ]
    df = pd.DataFrame(rows, columns=["ride_id", "started_at", "ended_at", "start_station_id", "end_station_id"])
    df["started_at"] = pd.to_datetime(df.started_at); df["ended_at"] = pd.to_datetime(df.ended_at)
    df["start_station_name"] = df.start_station_id
    df["start_lat"] = [40.75, 40.75, 40.76, 40.76]; df["start_lng"] = [-73.98] * 4
    return df

def test_clean_and_units():
    t = D.clean_trips(_toy())
    assert len(t) == 3  # the May trip is dropped
    assert t.amount_ok.tolist() == [True, False, False]
    u = D.build_units(t)
    assert len(u) == 2 * 30 * len(D.SLOTS)
    assert u.y.sum() == 3
    cell = u[(u.start_station_id == "S1") & (u.date == "2022-06-01") & (u.slot == "morning_peak")]
    assert cell.y.item() == 2 and cell.exposure_h.item() == 4
    assert set(u.exposure_h) == set(D.SLOT_HOURS.values())

def test_attach_unit_id():
    t = D.clean_trips(_toy()); u = D.build_units(t)
    tt = D.attach_unit_id(t, u)
    assert tt.unit_id.notna().all()
