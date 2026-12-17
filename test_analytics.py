"""Unit and API tests for AdPulse analytics engine and FastAPI endpoints."""

from __future__ import annotations

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from app.analytics import (
    DatasetValidationError,
    compute_audience_metrics,
    compute_data_quality,
    compute_experiment_metrics,
    compute_timing_metrics,
    query_records,
    validate_and_prepare_dataframe,
)
from app.main import app


def _sample_df() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "Unnamed: 0": [0, 1, 2, 3, 4, 5, 6, 7],
            "user id": [101, 102, 103, 104, 105, 106, 107, 108],
            "test group": ["ad", "ad", "ad", "ad", "psa", "psa", "psa", "psa"],
            "converted": [True, True, False, False, True, False, False, False],
            "total ads": [5, 120, 15, 30, 8, 60, 12, 3],
            "most ads day": [
                "Monday",
                "Monday",
                "Tuesday",
                "Wednesday",
                "Monday",
                "Friday",
                "Saturday",
                "Sunday",
            ],
            "most ads hour": [16, 16, 10, 14, 16, 20, 8, 2],
        }
    )


def test_validate_and_prepare_drops_unnamed_and_adds_frequency_group() -> None:
    df = validate_and_prepare_dataframe(_sample_df())
    assert "Unnamed: 0" not in df.columns
    assert "ad_frequency_group" in df.columns
    assert list(df["ad_frequency_group"].astype(str)) == [
        "1-10",
        "100+",
        "11-25",
        "26-50",
        "1-10",
        "51-100",
        "11-25",
        "1-10",
    ]


def test_validate_rejects_missing_columns() -> None:
    bad = pd.DataFrame({"user id": [1], "test group": ["ad"]})
    with pytest.raises(DatasetValidationError, match="Missing required columns"):
        validate_and_prepare_dataframe(bad)


def test_validate_rejects_invalid_group() -> None:
    df = _sample_df()
    df.loc[0, "test group"] = "control"
    with pytest.raises(DatasetValidationError, match="unsupported values"):
        validate_and_prepare_dataframe(df)


def test_validate_rejects_invalid_hour() -> None:
    df = _sample_df()
    df.loc[0, "most ads hour"] = 25
    with pytest.raises(DatasetValidationError, match="between 0 and 23"):
        validate_and_prepare_dataframe(df)


def test_experiment_metrics_and_sql_validation() -> None:
    df = validate_and_prepare_dataframe(_sample_df())
    exp = compute_experiment_metrics(df)

    assert exp["total_users"] == 8
    assert exp["ad"]["users"] == 4
    assert exp["ad"]["conversions"] == 2
    assert exp["ad"]["conversion_rate"] == pytest.approx(50.0)
    assert exp["psa"]["users"] == 4
    assert exp["psa"]["conversions"] == 1
    assert exp["psa"]["conversion_rate"] == pytest.approx(25.0)
    assert exp["absolute_diff_pp"] == pytest.approx(25.0)
    assert exp["relative_lift_pct"] == pytest.approx(100.0)
    assert exp["statistics"]["degrees_of_freedom"] == 1
    assert 0.0 <= exp["statistics"]["p_value"] <= 1.0
    assert exp["sql_validation_match"] is True


def test_audience_and_timing_metrics() -> None:
    df = validate_and_prepare_dataframe(_sample_df())
    aud = compute_audience_metrics(df, test_group="ad", converted="all")
    assert aud["total_users"] == 4
    band_map = {b["band"]: b for b in aud["frequency_bands"]}
    assert band_map["100+"]["users"] == 1
    assert band_map["100+"]["conversion_rate"] == pytest.approx(100.0)

    timing = compute_timing_metrics(df, test_group="all")
    assert len(timing["by_day"]) == 7
    assert len(timing["by_hour"]) == 24
    assert len(timing["heatmap"]) == 7 * 24
    assert timing["peak_day"]["day"] == "Monday"


def test_data_quality_and_query_records() -> None:
    df = validate_and_prepare_dataframe(_sample_df())
    dq = compute_data_quality(df)
    assert dq["total_rows"] == 8
    assert dq["total_missing"] == 0
    assert dq["duplicate_user_ids"] == 0

    res = query_records(df, test_group="ad", sort_by="total_ads", sort_dir="desc", page=1, page_size=2)
    assert res["filtered_records"] == 4
    assert len(res["records"]) == 2
    assert res["records"][0]["total_ads"] == 120


def test_api_endpoints() -> None:
    client = TestClient(app)
    health = client.get("/api/health")
    assert health.status_code == 200
    assert health.json()["status"] == "ok"

    for route in ("/api/overview", "/api/experiment", "/api/audience", "/api/timing", "/api/statistics", "/api/records"):
        resp = client.get(route)
        assert resp.status_code == 200

    csv_resp = client.get("/api/export/csv?test_group=psa")
    assert csv_resp.status_code == 200
    assert "text/csv" in csv_resp.headers["content-type"]

    bad_upload = client.post(
        "/api/dataset/upload",
        files={"file": ("bad.txt", b"hello", "text/plain")},
    )
    assert bad_upload.status_code == 400
