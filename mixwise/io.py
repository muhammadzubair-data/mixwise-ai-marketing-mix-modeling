"""Reading, mapping and validating uploaded weekly marketing data, and safe CSV export."""
from __future__ import annotations

import csv
import io
import re

import numpy as np
import pandas as pd

MAX_BYTES = 5 * 1024 * 1024
MAX_ROWS = 1_000
MAX_COLS = 60
MAX_CHANNELS = 8
MIN_WEEKS = 40

_WEEK_NAMES = ("week", "week_start", "date", "week_starting", "period", "ds")
_REVENUE_HINTS = ("revenue", "sales", "kpi", "conversion_value", "conversions_value", "gmv", "income")
_SPEND_HINTS = ("spend", "cost", "investment", "budget")
_CONTROL_HINTS = ("promo", "holiday", "event", "price", "discount", "launch", "competitor")


class UploadError(ValueError):
    """The file could not be used at all."""


def read_csv_bytes(raw: bytes) -> tuple[pd.DataFrame, list[str]]:
    if not raw:
        raise UploadError("The file is empty.")
    if len(raw) > MAX_BYTES:
        raise UploadError(f"The file is larger than {MAX_BYTES // (1024 * 1024)} MB.")
    notes = []
    for enc in ("utf-8-sig", "latin-1"):
        try:
            text = raw.decode(enc)
            if enc != "utf-8-sig":
                notes.append("Read as Latin-1 because the file is not valid UTF-8.")
            break
        except UnicodeDecodeError:
            continue
    sample = text[:20_000]
    try:
        sep = csv.Sniffer().sniff(sample, delimiters=",;\t|").delimiter
    except csv.Error:
        sep = ","
    if sep != ",":
        notes.append(f"Delimiter detected: {sep!r}.")
    header = next(csv.reader(io.StringIO(text.splitlines()[0] if text.strip() else ""), delimiter=sep), [])
    header = [h.strip() for h in header]
    if len(set(header)) != len(header):
        raise UploadError("Column names must be unique.")
    try:
        df = pd.read_csv(io.StringIO(text), sep=sep, dtype=str, nrows=MAX_ROWS + 1,
                         skipinitialspace=True)
    except (pd.errors.ParserError, pd.errors.EmptyDataError) as exc:
        raise UploadError(f"Could not parse the CSV: {exc}") from exc
    if df.empty or df.shape[1] < 2:
        raise UploadError("The file needs a header row and at least two columns.")
    if len(df) > MAX_ROWS:
        raise UploadError(f"More than {MAX_ROWS:,} rows. Weekly data for an MMM rarely needs more; "
                          "aggregate or trim the file.")
    if df.shape[1] > MAX_COLS:
        raise UploadError(f"More than {MAX_COLS} columns.")
    df.columns = [str(c).strip() for c in df.columns]
    if len(set(df.columns)) != len(df.columns):
        raise UploadError("Column names must be unique.")
    return df, notes


def _n(count: int, noun: str) -> str:
    return f"{count} {noun}" + ("" if count == 1 else "s")


def to_number(s: pd.Series) -> pd.Series:
    """Parse numbers written with currency symbols, thousands separators or spaces."""
    cleaned = s.astype(str).str.strip().str.replace(r"[\s$€£,]", "", regex=True)
    cleaned = cleaned.replace({"": np.nan, "nan": np.nan, "None": np.nan, "-": np.nan})
    return pd.to_numeric(cleaned, errors="coerce")


def guess_columns(df: pd.DataFrame) -> dict[str, object]:
    lower = {c: c.lower() for c in df.columns}
    week = next((c for c in df.columns if lower[c] in _WEEK_NAMES), None)
    if week is None:
        for c in df.columns:
            parsed = pd.to_datetime(df[c], errors="coerce", format="mixed")
            if parsed.notna().mean() > 0.9:
                week = c
                break
    revenue = next((c for c in df.columns if c != week and any(h in lower[c] for h in _REVENUE_HINTS)), None)
    spend = [c for c in df.columns if c not in (week, revenue) and any(h in lower[c] for h in _SPEND_HINTS)]
    controls = [c for c in df.columns if c not in (week, revenue, *spend)
                and any(h in lower[c] for h in _CONTROL_HINTS)]
    return {"week": week, "revenue": revenue, "spend": spend[:MAX_CHANNELS], "controls": controls}


def channel_key(col: str) -> str:
    key = re.sub(r"[^0-9a-zA-Z]+", "_", col).strip("_").lower()
    key = re.sub(r"^(spend|cost)_|_(spend|cost)$", "", key)
    return key or re.sub(r"[^0-9a-zA-Z]+", "_", col).strip("_").lower() or "channel"


def channel_label(key: str) -> str:
    return key.replace("_", " ").title()


def prepare(df: pd.DataFrame, week_col: str, revenue_col: str, spend_cols: list[str],
            control_cols: list[str] | None = None):
    """Return (clean frame, channel->column map, labels, issues).

    The clean frame has columns week, revenue, spend_<key> and the controls.
    issues is a list of (level, message) with level "error" or "warning".
    Raises UploadError if errors make the data unusable.
    """
    control_cols = [c for c in (control_cols or []) if c not in (week_col, revenue_col, *spend_cols)]
    issues: list[tuple[str, str]] = []
    if not week_col or not revenue_col:
        raise UploadError("Choose a week (date) column and a revenue column.")
    if not spend_cols:
        raise UploadError("Choose at least one spend column.")
    if len(spend_cols) > MAX_CHANNELS:
        raise UploadError(f"At most {MAX_CHANNELS} spend columns.")
    if week_col in spend_cols or revenue_col in spend_cols or week_col == revenue_col:
        raise UploadError("The week, revenue and spend columns must all be different.")

    weeks = pd.to_datetime(df[week_col], errors="coerce", format="mixed")
    if weeks.isna().any():
        bad = df.loc[weeks.isna(), week_col].head(3).tolist()
        raise UploadError(f"{int(weeks.isna().sum())} week values could not be read as dates, e.g. {bad}.")
    if weeks.duplicated().any():
        raise UploadError(f"{int(weeks.duplicated().sum())} weeks appear more than once. "
                          "Aggregate to one row per week first.")
    order = np.argsort(weeks.to_numpy())
    if not (order == np.arange(len(order))).all():
        issues.append(("warning", "Rows were not in date order; they have been sorted."))
    df = df.iloc[order].reset_index(drop=True)
    weeks = weeks.iloc[order].reset_index(drop=True)
    gaps = weeks.diff().dt.days.dropna()
    if len(gaps) and gaps.median() != 7:
        raise UploadError(f"Rows are {gaps.median():.0f} days apart on median. The model expects weekly data; "
                          "aggregate daily or monthly data to weeks first.")
    if (gaps != 7).any():
        issues.append(("warning", f"{int((gaps != 7).sum())} gaps between consecutive weeks are not 7 days. "
                                  "Adstock assumes consecutive weeks, so fill missing weeks if you can."))

    revenue = to_number(df[revenue_col])
    if revenue.isna().any():
        raise UploadError(f"Revenue is missing or not numeric in {int(revenue.isna().sum())} rows.")
    if (revenue <= 0).any():
        issues.append(("warning", f"{int((revenue <= 0).sum())} weeks have zero or negative revenue; "
                                  "percentage errors are undefined for them, so check these rows."))

    out = pd.DataFrame({"week": weeks, "revenue": revenue})
    channels, labels, used = {}, {}, set()
    for col in spend_cols:
        values = to_number(df[col])
        if values.isna().any():
            issues.append(("warning", f"{col}: {_n(int(values.isna().sum()), 'blank or non-numeric value')} treated as 0."))
            values = values.fillna(0.0)
        if (values < 0).any():
            raise UploadError(f"{col}: spend cannot be negative ({int((values < 0).sum())} rows).")
        if values.sum() == 0:
            issues.append(("warning", f"{col}: no spend at all, so it was left out."))
            continue
        if (values > 0).mean() < 0.1:
            issues.append(("warning", f"{col}: spend in fewer than 10% of weeks; its estimate will be weak."))
        key = channel_key(col)
        while key in used:
            key += "_2"
        used.add(key)
        channels[key] = f"spend_{key}"
        labels[key] = channel_label(key)
        out[f"spend_{key}"] = values.astype(float)
    if not channels:
        raise UploadError("None of the chosen spend columns has any spend.")

    for col in control_cols:
        values = to_number(df[col])
        if values.isna().all():
            issues.append(("warning", f"{col}: not numeric, so it was left out of the controls."))
            continue
        if values.isna().any():
            issues.append(("warning", f"{col}: {_n(int(values.isna().sum()), 'blank value')} treated as 0."))
        out[col] = values.fillna(0.0).astype(float)
    controls = [c for c in control_cols if c in out.columns and out[c].std() > 0]
    for c in control_cols:
        if c in out.columns and c not in controls:
            issues.append(("warning", f"{c}: constant, so it was left out of the controls."))
            out = out.drop(columns=c)

    n = len(out)
    if n < MIN_WEEKS:
        raise UploadError(f"Only {n} weeks. The model needs at least {MIN_WEEKS}; two years or more is better.")
    if n < 78:
        issues.append(("warning", f"{n} weeks of data. With less than 18 months, seasonality and media "
                                  "effects are hard to tell apart."))
    if n < len(channels) * 10 + 10:
        issues.append(("warning", "Few weeks for this many channels; expect wide intervals."))
    corr = out[[channels[k] for k in channels]].corr().abs()
    for i, a in enumerate(channels):
        for b in list(channels)[i + 1:]:
            if corr.loc[channels[a], channels[b]] > 0.85:
                issues.append(("warning", f"{labels[a]} and {labels[b]} spend move together "
                                          f"(r = {corr.loc[channels[a], channels[b]]:.2f}); the model can't "
                                          "reliably split credit between them."))
    return out, channels, labels, controls, issues


_FORMULA = re.compile(r"^[=+\-@\t\r]")


def csv_bytes(df: pd.DataFrame) -> bytes:
    """CSV for download, with spreadsheet formula injection neutralised."""
    safe = df.copy()
    for c in safe.columns:
        if safe[c].dtype == object:
            safe[c] = safe[c].map(lambda v: "'" + v if isinstance(v, str) and _FORMULA.match(v) else v)
    return safe.to_csv(index=False).encode("utf-8")
