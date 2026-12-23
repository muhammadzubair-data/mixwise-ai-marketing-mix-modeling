from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from mixwise.data import generate
from mixwise.io import (UploadError, channel_key, csv_bytes, guess_columns, prepare, read_csv_bytes,
                        to_number)

SAMPLES = Path(__file__).resolve().parents[1] / "sample_data"


def _csv(df: pd.DataFrame, sep: str = ",") -> bytes:
    return df.to_csv(index=False, sep=sep).encode()


def test_reads_semicolon_messy_export_and_guesses_columns():
    df, notes = read_csv_bytes((SAMPLES / "messy_export.csv").read_bytes())
    assert any("';'" in n for n in notes)
    g = guess_columns(df)
    assert g["week"] == "Week Starting" and g["revenue"] == "Net Sales"
    assert len(g["spend"]) == 5 and set(g["controls"]) == {"Promo Week", "Holiday Week"}
    frame, channels, labels, controls, issues = prepare(df, g["week"], g["revenue"], g["spend"], g["controls"])
    assert len(frame) == 156 and frame["week"].is_monotonic_increasing
    assert set(channels) == {"paid_search", "paid_social", "online_video", "display", "email"}
    assert labels["paid_search"] == "Paid Search"
    assert frame["revenue"].dtype == float and frame["revenue"].iloc[0] > 1e5
    msgs = " ".join(m for _, m in issues)
    assert "sorted" in msgs and "treated as 0" in msgs


def test_messy_and_clean_samples_give_same_numbers():
    clean = pd.read_csv(SAMPLES / "weekly_marketing_demo.csv", parse_dates=["week"])
    raw, _ = read_csv_bytes((SAMPLES / "messy_export.csv").read_bytes())
    g = guess_columns(raw)
    frame, *_ = prepare(raw, g["week"], g["revenue"], g["spend"], g["controls"])
    assert np.allclose(frame["revenue"], clean["revenue"])
    assert np.allclose(frame["spend_paid_search"], clean["spend_search"])


def test_to_number_handles_currency_and_blanks():
    s = to_number(pd.Series(["$1,234.50", " 2 000 ", "", "abc", "-"]))
    assert s.iloc[0] == 1234.5 and s.iloc[1] == 2000
    assert s.iloc[2:].isna().all()


def test_latin1_file_is_read():
    raw = "week,revenue,spend_café\n2024-01-01,100,5\n".encode("latin-1")
    df, notes = read_csv_bytes(raw)
    assert "spend_café" in df.columns and any("Latin-1" in n for n in notes)


@pytest.mark.parametrize("raw, match", [
    (b"", "empty"),
    (b"only_one_column\n1\n2\n", "two columns"),
    (b"a,a\n1,2\n", "unique"),
])
def test_rejects_unusable_files(raw, match):
    with pytest.raises(UploadError, match=match):
        read_csv_bytes(raw)


def test_rejects_oversize_file():
    with pytest.raises(UploadError, match="larger"):
        read_csv_bytes(b"x" * (5 * 1024 * 1024 + 1))


def _demo_raw():
    df = generate()
    df["week"] = df["week"].dt.strftime("%Y-%m-%d")
    return df.astype(str)


def test_rejects_daily_data_duplicate_weeks_bad_dates_and_negative_spend():
    raw = _demo_raw()
    daily = raw.copy()
    daily["week"] = pd.date_range("2024-01-01", periods=len(daily), freq="D").strftime("%Y-%m-%d")
    with pytest.raises(UploadError, match="weekly"):
        prepare(daily, "week", "revenue", ["spend_search"])
    dup = raw.copy()
    dup.loc[3, "week"] = dup.loc[2, "week"]
    with pytest.raises(UploadError, match="more than once"):
        prepare(dup, "week", "revenue", ["spend_search"])
    bad = raw.copy()
    bad.loc[0, "week"] = "not a date"
    with pytest.raises(UploadError, match="could not be read"):
        prepare(bad, "week", "revenue", ["spend_search"])
    neg = raw.copy()
    neg.loc[0, "spend_search"] = "-5"
    with pytest.raises(UploadError, match="negative"):
        prepare(neg, "week", "revenue", ["spend_search"])


def test_rejects_short_history_and_missing_revenue():
    raw = _demo_raw()
    with pytest.raises(UploadError, match="at least 40"):
        prepare(raw.head(30), "week", "revenue", ["spend_search"])
    miss = raw.copy()
    miss.loc[4, "revenue"] = ""
    with pytest.raises(UploadError, match="Revenue is missing"):
        prepare(miss, "week", "revenue", ["spend_search"])


def test_mapping_errors():
    raw = _demo_raw()
    with pytest.raises(UploadError, match="at least one spend"):
        prepare(raw, "week", "revenue", [])
    with pytest.raises(UploadError, match="must all be different"):
        prepare(raw, "week", "revenue", ["revenue"])


def test_warnings_for_gaps_zero_spend_constant_control_and_collinearity():
    raw = _demo_raw().drop(index=[50]).reset_index(drop=True)      # one missing week
    raw["spend_zero"] = "0"
    raw["spend_twin"] = (pd.to_numeric(raw["spend_search"]) * 1.01).astype(str)
    raw["flat"] = "1"
    frame, channels, labels, controls, issues = prepare(
        raw, "week", "revenue", ["spend_search", "spend_zero", "spend_twin"], ["flat", "promo"])
    msgs = " ".join(m for _, m in issues)
    assert "not 7 days" in msgs
    assert "spend_zero: no spend" in msgs and "zero" not in channels
    assert "move together" in msgs
    assert "flat: constant" in msgs and controls == ["promo"]


def test_channel_key_normalises_names():
    assert channel_key("spend_search") == "search"
    assert channel_key("Paid Social Cost") == "paid_social"
    assert channel_key("TV (spend)") == "tv"


def test_csv_export_neutralises_formulas():
    out = csv_bytes(pd.DataFrame({"a": ["=HYPERLINK(1)", "+1", "safe", "@x"], "b": [1, 2, 3, 4]})).decode()
    assert "'=HYPERLINK" in out and "'+1" in out and "'@x" in out and "\nsafe," in out
