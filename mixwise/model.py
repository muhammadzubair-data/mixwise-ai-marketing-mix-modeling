"""Marketing mix model: adstock + saturation features, constrained regression,
time-based holdout, residual block bootstrap, response curves and a budget
optimiser.

Everything here is correlational. The model attributes revenue to channels by
how revenue moved with spend after controlling for trend, seasonality, promos
and holidays. It cannot separate a channel's effect from anything that moved
with it but was not measured. Lift tests are the way to confirm it.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy.optimize import minimize, nnls

from .data import adstock, half_sat_scale, hill

DECAY_GRID = tuple(round(x, 2) for x in np.arange(0.0, 0.81, 0.1))
RATIO_GRID = (0.5, 0.75, 1.0, 1.5, 2.0, 3.0)
PERIOD = 52.18


@dataclass
class ChannelParams:
    decay: float
    k_ratio: float
    k: float          # absolute half-saturation point (adstocked USD)
    beta: float       # weekly revenue at full saturation


@dataclass
class MMMResult:
    channels: list[str]
    labels: dict[str, str]
    params: dict[str, ChannelParams]
    feature_names: list[str]
    coef: np.ndarray
    weeks: pd.Series
    y: np.ndarray
    fitted: np.ndarray
    spend: pd.DataFrame                 # one column per channel key
    media: pd.DataFrame                 # weekly contribution per channel
    base: np.ndarray
    metrics: dict[str, float]
    holdout: dict[str, object]
    boot_params: np.ndarray             # (n_boot, n_channels, 3): beta, decay, k
    boot_contrib: np.ndarray            # (n_boot, n_channels) total contribution
    reference_spend: dict[str, float]   # weekly spend used as the "current plan"
    notes: list[str] = field(default_factory=list)


# ---------------------------------------------------------------- features
def control_matrix(n: int, controls: pd.DataFrame | None) -> tuple[np.ndarray, list[str]]:
    t = np.arange(n)
    cols = [np.ones(n), t / 52.0,
            np.sin(2 * np.pi * t / PERIOD), np.cos(2 * np.pi * t / PERIOD),
            np.sin(4 * np.pi * t / PERIOD), np.cos(4 * np.pi * t / PERIOD)]
    names = ["intercept", "trend", "season_sin1", "season_cos1", "season_sin2", "season_cos2"]
    if controls is not None:
        for c in controls.columns:
            cols.append(controls[c].to_numpy(dtype=float))
            names.append(c)
    return np.column_stack(cols), names


def media_feature(spend: np.ndarray, decay: float, k_ratio: float) -> tuple[np.ndarray, float]:
    a = adstock(spend, decay)
    k = k_ratio * half_sat_scale(a)
    return hill(a, k), k


def _fit_coef(X: np.ndarray, y: np.ndarray, n_media: int) -> np.ndarray:
    """Least squares with media coefficients >= 0 and controls unconstrained.

    Controls are projected out first (Frisch-Waugh-Lovell), so the bounded part
    is a plain non-negative least squares on the residualised media columns.
    """
    n_ctrl = X.shape[1] - n_media
    C, M = X[:, :n_ctrl], X[:, n_ctrl:]
    Q, _ = np.linalg.qr(C)
    y_r = y - Q @ (Q.T @ y)
    if n_media:
        M_r = M - Q @ (Q.T @ M)
        beta, _ = nnls(M_r, y_r, maxiter=50 * max(n_media, 1))
    else:
        beta = np.empty(0)
    gamma, *_ = np.linalg.lstsq(C, y - M @ beta, rcond=None)
    return np.r_[gamma, beta]


def _metrics(y: np.ndarray, yhat: np.ndarray) -> dict[str, float]:
    resid = y - yhat
    ss_res = float((resid ** 2).sum())
    ss_tot = float(((y - y.mean()) ** 2).sum())
    return {
        "r2": 1 - ss_res / ss_tot if ss_tot > 0 else float("nan"),
        "mape": float(np.mean(np.abs(resid) / np.abs(y))) if np.all(y != 0) else float("nan"),
        "rmse": float(np.sqrt(np.mean(resid ** 2))),
    }


def feature_bank(spend: pd.DataFrame) -> dict[tuple[str, float, float], tuple[np.ndarray, float]]:
    """Media features for every grid point. They depend only on spend, so one
    bank serves the holdout fit, the final fit and every bootstrap refit."""
    return {(c, d, r): media_feature(spend[c].to_numpy(), d, r)
            for c in spend.columns for d in DECAY_GRID for r in RATIO_GRID}


def residual_bank(bank, C: np.ndarray, rows: slice):
    """Media features with the controls projected out, for the given rows."""
    Q, _ = np.linalg.qr(C[rows])
    return Q, {key: f[rows] - Q @ (Q.T @ f[rows]) for key, (f, _k) in bank.items()}


def _select(chans: list[str], bank, C: np.ndarray, y: np.ndarray, rows: slice, rounds: int,
            init: dict[str, tuple[float, float]] | None = None, rbank=None) -> dict[str, tuple[float, float]]:
    """Coordinate descent over (decay, half-saturation ratio) per channel,
    scored by squared error on the given rows. Uses the same projection as
    _fit_coef, so every candidate is a small non-negative least squares."""
    Q, rb = rbank if rbank is not None else residual_bank(bank, C, rows)
    yr = y[rows] - Q @ (Q.T @ y[rows])
    choice = dict(init) if init else {c: (0.3, 1.0) for c in chans}
    for _ in range(rounds):
        changed = False
        for c in chans:
            others = [rb[(o, *choice[o])] for o in chans if o != c]
            best, best_sse = choice[c], np.inf
            for d in DECAY_GRID:
                for r in RATIO_GRID:
                    _, rnorm = nnls(np.column_stack(others + [rb[(c, d, r)]]), yr)
                    if rnorm < best_sse - 1e-9:
                        best, best_sse = (d, r), rnorm
            if best != choice[c]:
                changed = True
            choice[c] = best
        if not changed:
            break
    return choice


def _design(chans, bank, C, choice):
    M = np.column_stack([bank[(c, *choice[c])][0] for c in chans])
    return np.hstack([C, M]), M


def _block_bootstrap(chans, bank, C, fitted, resid, choice, n_boot, block, seed):
    """Moving-block residual bootstrap. Each replicate re-selects decay and
    saturation (one coordinate pass from the fitted values) and refits the
    coefficients, so the intervals include some hyperparameter uncertainty."""
    rng = np.random.default_rng(seed)
    n = len(resid)
    starts_max = max(n - block, 1)
    rbank = residual_bank(bank, C, slice(0, n))
    params = np.empty((n_boot, len(chans), 3))   # beta, decay, k
    contrib = np.empty((n_boot, len(chans)))
    for b in range(n_boot):
        idx = np.concatenate([np.arange(s, s + block) for s in rng.integers(0, starts_max, n // block + 1)])[:n]
        y_star = fitted + resid[idx]
        ch = _select(chans, bank, C, y_star, slice(0, n), 1, init=choice, rbank=rbank)
        X, M = _design(chans, bank, C, ch)
        betas = _fit_coef(X, y_star, len(chans))[-len(chans):]
        for i, c in enumerate(chans):
            params[b, i] = (betas[i], ch[c][0], bank[(c, *ch[c])][1])
            contrib[b, i] = betas[i] * M[:, i].sum()
    return params, contrib


# ---------------------------------------------------------------- fitting
def fit_mmm(df: pd.DataFrame, channels: dict[str, str], *, week_col: str = "week",
            revenue_col: str = "revenue", control_cols: list[str] | None = None,
            holdout_weeks: int = 26, rounds: int = 3, n_boot: int = 200,
            block: int = 4, reference_weeks: int = 52, seed: int = 11) -> MMMResult:
    """channels maps a channel key to its spend column name."""
    df = df.sort_values(week_col).reset_index(drop=True)
    n = len(df)
    if n < 40:
        raise ValueError(f"Need at least 40 weekly rows to fit the model, got {n}.")
    holdout_weeks = int(min(max(holdout_weeks, 0), n // 3))
    keys = list(channels)
    spend = pd.DataFrame({k: df[channels[k]].astype(float).to_numpy() for k in keys})
    y = df[revenue_col].astype(float).to_numpy()
    controls = df[control_cols].astype(float) if control_cols else None
    C, ctrl_names = control_matrix(n, controls)
    notes: list[str] = []

    bank = feature_bank(spend)

    # 1) holdout: choose hyperparameters and coefficients on the training weeks only
    holdout: dict[str, object] = {"weeks": holdout_weeks}
    if holdout_weeks:
        train = slice(0, n - holdout_weeks)
        test = slice(n - holdout_weeks, n)
        ch_train = _select(keys, bank, C, y, train, rounds)
        X, _ = _design(keys, bank, C, ch_train)
        coef = _fit_coef(X[train], y[train], len(keys))
        pred = X @ coef
        base_coef = _fit_coef(C[train], y[train], 0)
        holdout.update(_metrics(y[test], pred[test]))
        holdout["baseline_mape"] = _metrics(y[test], (C @ base_coef)[test])["mape"]
        holdout["pred"] = pred[test]
        holdout["start"] = df[week_col].iloc[n - holdout_weeks]

    # 2) final model on all weeks
    choice = _select(keys, bank, C, y, slice(0, n), rounds)
    X, M = _design(keys, bank, C, choice)
    coef = _fit_coef(X, y, len(keys))
    fitted = X @ coef
    betas = coef[-len(keys):]
    media = pd.DataFrame({k: betas[i] * M[:, i] for i, k in enumerate(keys)})
    base = fitted - media.sum(axis=1).to_numpy()
    params = {k: ChannelParams(choice[k][0], choice[k][1], bank[(k, *choice[k])][1], float(betas[i]))
              for i, k in enumerate(keys)}
    for k in keys:
        if params[k].beta <= 1e-6:
            notes.append(f"{k}: the model found no measurable effect (coefficient at the zero bound).")
        elif choice[k][0] == DECAY_GRID[-1] or choice[k][1] in (RATIO_GRID[0], RATIO_GRID[-1]):
            notes.append(f"{k}: a fitted parameter sits at the edge of the search grid, so its response curve is less reliable.")

    if n_boot:
        boot_params, boot_contrib = _block_bootstrap(keys, bank, C, fitted, y - fitted, choice, n_boot, block, seed)
    else:
        boot_params, boot_contrib = np.empty((0, len(keys), 3)), np.empty((0, len(keys)))
    ref_n = min(reference_weeks, n)
    reference = {k: float(spend[k].iloc[-ref_n:].mean()) for k in keys}

    return MMMResult(
        channels=keys, labels={k: k for k in keys},
        params=params, feature_names=ctrl_names + [f"media_{k}" for k in keys], coef=coef,
        weeks=df[week_col], y=y, fitted=fitted, spend=spend, media=media, base=base,
        metrics=_metrics(y, fitted), holdout=holdout, boot_params=boot_params,
        boot_contrib=boot_contrib, reference_spend=reference, notes=notes,
    )


# ---------------------------------------------------------------- summaries
def contribution_table(m: MMMResult, labels: dict[str, str] | None = None, level: float = 0.9) -> pd.DataFrame:
    labels = labels or {}
    lo_q, hi_q = (1 - level) / 2, 1 - (1 - level) / 2
    rows = []
    total_rev = float(m.y.sum())
    for i, k in enumerate(m.channels):
        contrib = float(m.media[k].sum())
        spend = float(m.spend[k].sum())
        boot_c = m.boot_contrib[:, i] if len(m.boot_contrib) else np.array([contrib])
        rows.append({
            "channel": labels.get(k, k), "key": k, "spend": spend, "contribution": contrib,
            "share_of_revenue": contrib / total_rev,
            "roas": contrib / spend if spend > 0 else np.nan,
            "roas_low": float(np.quantile(boot_c, lo_q)) / spend if spend > 0 else np.nan,
            "roas_high": float(np.quantile(boot_c, hi_q)) / spend if spend > 0 else np.nan,
            "decay": m.params[k].decay, "half_sat_ratio": m.params[k].k_ratio,
            "marginal_roas": marginal_response(m, k, m.reference_spend[k]),
        })
    return pd.DataFrame(rows)


def _p(m: MMMResult, key: str, boot: int | None) -> tuple[float, float, float]:
    if boot is None:
        p = m.params[key]
        return p.beta, p.decay, p.k
    beta, decay, k = m.boot_params[boot, m.channels.index(key)]
    return float(beta), float(decay), float(k)


def response(m: MMMResult, key: str, weekly_spend, boot: int | None = None):
    """Steady-state weekly revenue from a constant weekly spend."""
    beta, decay, k = _p(m, key, boot)
    a = np.asarray(weekly_spend, dtype=float) / (1 - decay)
    return beta * a / (a + k)


def marginal_response(m: MMMResult, key: str, weekly_spend: float, boot: int | None = None) -> float:
    """Extra weekly revenue per extra dollar of weekly spend, at steady state."""
    beta, decay, k = _p(m, key, boot)
    a = weekly_spend / (1 - decay)
    return float(beta * k / (1 - decay) / (a + k) ** 2)


def plan_revenue(m: MMMResult, spend: dict[str, float], boot: int | None = None) -> float:
    return float(sum(response(m, k, spend.get(k, 0.0), boot) for k in m.channels))


def plan_interval(m: MMMResult, spend: dict[str, float], level: float = 0.9) -> tuple[float, float]:
    if not len(m.boot_params):
        v = plan_revenue(m, spend)
        return v, v
    vals = np.array([plan_revenue(m, spend, b) for b in range(len(m.boot_params))])
    return float(np.quantile(vals, (1 - level) / 2)), float(np.quantile(vals, 1 - (1 - level) / 2))


def optimize_budget(m: MMMResult, total: float, bounds: dict[str, tuple[float, float]]) -> dict[str, float]:
    """Maximise steady-state weekly media revenue for a fixed weekly budget.

    bounds gives (min, max) weekly spend per channel in USD. The response curves
    are concave, so the local optimum SLSQP finds is the global one.
    """
    keys = m.channels
    lo = np.array([bounds[k][0] for k in keys], dtype=float)
    hi = np.array([bounds[k][1] for k in keys], dtype=float)
    if np.any(lo < 0) or np.any(hi < lo):
        raise ValueError("Each channel needs 0 <= min <= max.")
    if total < lo.sum() - 1e-6 or total > hi.sum() + 1e-6:
        raise ValueError(f"Budget {total:,.0f} is outside what the bounds allow "
                         f"({lo.sum():,.0f} to {hi.sum():,.0f}).")
    scale = max(total, 1.0)
    cur = np.array([m.reference_spend[k] for k in keys])
    x0 = cur * (total / cur.sum()) if cur.sum() > 0 else np.full(len(keys), total / len(keys))
    x0 = np.clip(x0, lo, hi)

    def neg(xs):
        return -plan_revenue(m, dict(zip(keys, xs * scale))) / scale

    def grad(xs):
        return -np.array([marginal_response(m, k, x * scale) for k, x in zip(keys, xs)])

    res = minimize(neg, x0 / scale, jac=grad, method="SLSQP",
                   bounds=list(zip(lo / scale, hi / scale)),
                   constraints=[{"type": "eq", "fun": lambda xs: xs.sum() - total / scale,
                                 "jac": lambda xs: np.ones_like(xs)}],
                   options={"ftol": 1e-12, "maxiter": 500})
    x = np.clip(res.x * scale, lo, hi)
    x *= total / x.sum() if x.sum() > 0 else 1.0
    return dict(zip(keys, x.tolist()))


def compare_plans(m: MMMResult, current: dict[str, float], proposed: dict[str, float],
                  level: float = 0.9) -> dict[str, float]:
    cur, new = plan_revenue(m, current), plan_revenue(m, proposed)
    if len(m.boot_params):
        diffs = np.array([plan_revenue(m, proposed, b) - plan_revenue(m, current, b)
                          for b in range(len(m.boot_params))])
        lo, hi = np.quantile(diffs, [(1 - level) / 2, 1 - (1 - level) / 2])
    else:
        lo = hi = new - cur
    return {"current": cur, "proposed": new, "uplift": new - cur, "uplift_low": float(lo),
            "uplift_high": float(hi), "current_spend": sum(current.values()),
            "proposed_spend": sum(proposed.values())}
