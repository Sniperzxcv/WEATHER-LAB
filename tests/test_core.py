"""
Core self-test (no GUI needed):   python tests/test_core.py

Exercises CRUD, validation, manual-edit protection, CSV round trip, cascade delete, the stray-reading
guard and all four forecasting models.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from weatherlab import ALL_MODELS, HORIZON, Store, analyze, synthetic_history  # noqa: E402


def run():
    import tempfile
    import time
    tmp = Path(tempfile.mkdtemp()) / "t.db"
    s = Store(tmp)
    assert len(s.list_locations()) == 3
    lid = s.add_location("Testville", 10, 20, "TV", "n")
    try:
        s.add_location("testville", 1, 1)
        raise AssertionError("duplicate name accepted")
    except ValueError:
        pass
    s.update_location(lid, "Testville 2", 11, 21, "TV", "x")
    assert s.get_location(lid)["name"] == "Testville 2"

    demo = synthetic_history(10, 20, 300)
    assert s.upsert_readings(lid, demo, "synthetic") == 300
    rid = s.add_reading(lid, "2020-01-01", {"temp_max": 30, "temp_min": 24, "humidity": 80})
    assert s.get_reading(rid)["temp_mean"] == 27
    try:
        s.add_reading(lid, "2020-01-01", {"temp_max": 30})
        raise AssertionError("duplicate date accepted")
    except ValueError:
        pass
    try:
        s.add_reading(lid, "2020-01-02", {"humidity": 140})
        raise AssertionError("bad humidity accepted")
    except ValueError:
        pass
    s.update_reading(rid, "2020-01-01", {"temp_max": 31, "temp_min": 24})
    # manual rows must survive a bulk refresh
    manual_row = demo.iloc[-1].copy()
    mdate = manual_row["date"]
    ex = s.list_readings(lid, mdate, mdate).iloc[0]
    s.update_reading(int(ex["id"]), mdate, {"temp_max": 40, "temp_min": 30})
    s.upsert_readings(lid, demo, "api")
    assert s.list_readings(lid, mdate, mdate).iloc[0]["temp_max"] == 40, "manual edit overwritten!"
    assert s.list_readings(lid, "2020-01-01", "2020-01-01").iloc[0]["source"] == "manual"
    csv = tmp.parent / "out.csv"
    assert s.export_csv(lid, csv) > 300
    assert s.delete_readings([rid]) == 1
    ok, bad = s.import_csv(lid, csv)
    assert ok > 300 and bad == 0, (ok, bad)

    t0 = time.time()
    res = analyze(s.list_readings(lid))
    print(f"analyze: {time.time() - t0:.1f}s, best={res.best}, origins={res.n_origins}, "
          f"days used={res.n_days}, stray old rows skipped={res.skipped_old}")
    assert res.skipped_old == 1 and res.n_days == 300, "stray 2020 row should be excluded from training"
    print(res.scores.round(2).to_string())
    for m in ALL_MODELS:
        fc = res.forecasts[m]
        assert len(fc) == HORIZON and not fc.isna().any(axis=None)
        assert (fc["humidity"].between(0, 100)).all() and (fc["precip"] >= 0).all()
        assert (fc["temp_max"] >= fc["temp_min"]).all()
    print(res.forecasts[res.best][["temp_min", "temp_max", "humidity", "precip", "pressure"]].round(1).to_string())
    for h, d in res.insights:
        print(" -", h, "|", d)
    s.delete_location(lid)
    assert s.list_readings(lid).empty, "cascade delete failed"
    try:
        analyze(synthetic_history(0, 0, 40))
        raise AssertionError("short history accepted")
    except ValueError:
        pass
    print("SELFTEST OK")


if __name__ == "__main__":
    run()
