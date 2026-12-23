"""Synthetic weekly marketing data with a known ground truth.

The generator uses the same functional form as the model (geometric adstock
followed by a Michaelis-Menten / Hill saturation with slope 1), so the demo can
show how close the fitted parameters come to the true ones. Real data never
matches its model this well; the comparison is a sanity check, not evidence of
accuracy on real campaigns.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

CHANNELS: dict[str, str] = {
    "search": "Paid Search",
    "social": "Paid Social",
    "video": "Online Video",
    "display": "Display",
    "email": "Email",
}


@dataclass(frozen=True)
class TruthChannel:
    decay: float          # geometric adstock carry-over per week
    half_sat_ratio: float  # half-saturation point / mean adstocked spend
    beta: float           # weekly revenue at full saturation (USD)


@dataclass(frozen=True)
class Truth:
    channels: dict[str, TruthChannel] = field(default_factory=lambda: {
        "search": TruthChannel(0.10, 1.0, 120_000),
        "social": TruthChannel(0.35, 1.2, 70_000),
        "video": TruthChannel(0.60, 1.5, 60_000),
        "display": TruthChannel(0.25, 0.8, 18_000),
        "email": TruthChannel(0.15, 1.0, 22_000),
    })
    base: float = 250_000
    trend_per_week: float = 400
    season_amp: float = 0.12
    holiday_lift: float = 0.18
    promo_lift: float = 0.08
    noise_sd: float = 0.02


TRUTH = Truth()


def adstock(x: np.ndarray, decay: float) -> np.ndarray:
    """Geometric adstock: a[t] = x[t] + decay * a[t-1] (not normalised)."""
    x = np.asarray(x, dtype=float)
    out = np.empty_like(x)
    carry = 0.0
    for i, v in enumerate(x):
        carry = v + decay * carry
        out[i] = carry
    return out


def hill(a: np.ndarray, k: float) -> np.ndarray:
    """Saturation a / (a + k), in [0, 1). k is the half-saturation point."""
    a = np.asarray(a, dtype=float)
    return a / (a + k) if k > 0 else np.ones_like(a)


def half_sat_scale(adstocked: np.ndarray) -> float:
    """Reference level for half-saturation ratios: mean adstocked spend in active weeks."""
    active = adstocked[adstocked > 0]
    return float(active.mean()) if active.size else 1.0


def holiday_flags(dates: pd.DatetimeIndex) -> np.ndarray:
    """1 for weeks (Monday start) that overlap Black Friday to 24 December."""
    flags = np.zeros(len(dates), dtype=int)
    for i, start in enumerate(dates):
        end = start + pd.Timedelta(days=6)
        for year in {start.year, end.year}:
            nov1 = pd.Timestamp(year=year, month=11, day=1)
            first_thu = nov1 + pd.Timedelta(days=(3 - nov1.weekday()) % 7)
            black_friday = first_thu + pd.Timedelta(days=22)
            xmas_eve = pd.Timestamp(year=year, month=12, day=24)
            if start <= xmas_eve and end >= black_friday:
                flags[i] = 1
    return flags


def generate(weeks: int = 156, seed: int = 8, start: str = "2023-01-02") -> pd.DataFrame:
    """Weekly revenue, spend per channel, promo and holiday flags."""
    rng = np.random.default_rng(seed)
    dates = pd.date_range(start, periods=weeks, freq="W-MON")
    t = np.arange(weeks)
    holiday = holiday_flags(dates)
    promo = (rng.random(weeks) < 0.15).astype(int)
    season = np.sin(2 * np.pi * t / 52.18) + 0.4 * np.cos(4 * np.pi * t / 52.18)

    spend_levels = {"search": 18_000, "social": 14_000, "video": 10_000, "display": 6_000, "email": 1_500}
    spend: dict[str, np.ndarray] = {}
    for ch, level in spend_levels.items():
        wiggle = 1 + 0.10 * season + 0.30 * holiday + rng.normal(0, 0.30, weeks)
        s = level * np.clip(wiggle, 0.2, None)
        if ch == "video":  # flighted: bursts of 4-8 weeks on, 2-5 off
            on = np.zeros(weeks, dtype=bool)
            i = 0
            while i < weeks:
                run = rng.integers(4, 9)
                on[i:i + run] = True
                i += run + rng.integers(2, 6)
            s = np.where(on, s * 1.5, 0.0)
        if ch == "display":  # step change: display budget doubled in year 2
            s = s * np.where(t >= 60, 1.6, 0.8)
        spend[ch] = np.round(s, 2)

    # Additive form, matching the model: base, trend, seasonality and events add up.
    revenue = (TRUTH.base + TRUTH.trend_per_week * t
               + TRUTH.base * (TRUTH.season_amp * season + TRUTH.holiday_lift * holiday
                               + TRUTH.promo_lift * promo))
    for ch, p in TRUTH.channels.items():
        a = adstock(spend[ch], p.decay)
        k = p.half_sat_ratio * half_sat_scale(a)
        revenue = revenue + p.beta * hill(a, k)
    revenue = revenue + rng.normal(0, TRUTH.noise_sd * TRUTH.base, weeks)

    df = pd.DataFrame({"week": dates, "revenue": np.round(revenue, 2)})
    for ch in CHANNELS:
        df[f"spend_{ch}"] = spend[ch]
    df["promo"] = promo
    df["holiday"] = holiday
    return df


def true_contributions(df: pd.DataFrame) -> dict[str, float]:
    """Ground-truth total media revenue per channel for a generated frame."""
    out = {}
    for ch, p in TRUTH.channels.items():
        a = adstock(df[f"spend_{ch}"].to_numpy(), p.decay)
        k = p.half_sat_ratio * half_sat_scale(a)
        out[ch] = float((p.beta * hill(a, k)).sum())
    return out
