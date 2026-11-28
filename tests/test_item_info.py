import datetime as dt

import pandas as pd

from recsys import item_info


def test_details_from_record():
    r = {"parent_asin": "A1", "store": "2K", "average_rating": "4.3", "rating_number": "223", "description": ["  First part.", "Second part. "],
         "features": ["Fast", "", 3, "Fun"],
         "details": {"Release date": "September 16, 2016", "Rated": "Everyone", "Manufacturer": "2K Games"}}
    d = item_info.details_from_record(r)
    assert d["description"] == "First part. Second part."
    assert d["features"] == ["Fast", "Fun"]
    assert (d["release_date"], d["date_source"]) == (dt.date(2016, 9, 16), "release")
    assert (d["rated"], d["publisher"], d["manufacturer"]) == ("Everyone", "2K", "2K Games")
    assert (d["rating"], d["rating_count"]) == (4.3, 223)
    assert item_info.details_from_record({"parent_asin": "A9", "average_rating": None})["rating"] is None


def test_first_listed_date_is_used_and_marked_when_no_release_date():
    d = item_info.details_from_record({"parent_asin": "A2", "details": {"Date First Available": "March 3, 2019"}})
    assert (d["release_date"], d["date_source"]) == (dt.date(2019, 3, 3), "first_available")
    empty = item_info.details_from_record({"parent_asin": "A3", "details": None})
    assert empty["release_date"] is None and empty["date_source"] is None and empty["features"] == []
    assert item_info.parse_date("not a date") is None


def test_review_stats():
    t = pd.Timestamp("2021-01-01", tz="UTC")
    df = pd.DataFrame({"itemId": ["x", "x", "y"], "rating": [4.0, 5.0, 2.0],
                       "timestamp": [t, t + pd.Timedelta(days=10), t]})
    s = item_info.review_stats(df).set_index("item_id")
    assert s.loc["x", "reviews"] == 2 and s.loc["x", "mean_rating"] == 4.5
    assert (s.loc["x", "first_review"], s.loc["x", "last_review"]) == (dt.date(2021, 1, 1), dt.date(2021, 1, 11))
    # last 5 days of the data: only x's second review
    r = item_info.review_stats(df, recent_days=5).set_index("item_id")["recent_reviews"]
    assert (r["x"], r["y"]) == (1, 0)
