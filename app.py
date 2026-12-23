"""MixWise AI | ZubairLabs: marketing mix modelling and budget planning."""
from __future__ import annotations

import io
from html import escape

import numpy as np
import pandas as pd
import streamlit as st

from mixwise import charts
from mixwise.data import CHANNELS, TRUTH, generate, true_contributions
from mixwise.io import UploadError, csv_bytes, guess_columns, prepare, read_csv_bytes
from mixwise.model import (compare_plans, contribution_table, fit_mmm, marginal_response,
                           optimize_budget, plan_interval, plan_revenue, response)

st.set_page_config(page_title="MixWise AI | ZubairLabs", page_icon="assets/icon.svg", layout="wide")

st.markdown("""
<style>
.mw-hero{background:linear-gradient(120deg,#1e1145 0%,#3b1f86 55%,#5b33c9 100%);border-radius:18px;
 padding:26px 30px 22px;margin:0 0 18px;color:#fff;position:relative;overflow:hidden}
.mw-hero:after{content:"";position:absolute;right:-40px;top:-60px;width:260px;height:260px;border-radius:50%;
 background:radial-gradient(circle,rgba(255,255,255,.16),rgba(255,255,255,0) 70%)}
.mw-eyebrow{font-size:.74rem;letter-spacing:.14em;text-transform:uppercase;color:#d8ccff;font-weight:600}
.mw-hero h1{color:#fff;font-size:2rem;margin:.2rem 0 .3rem;padding:0;line-height:1.2}
.mw-hero p{color:#ece6ff;margin:0 0 .8rem;max-width:860px}
.mw-pill{display:inline-block;font-size:.78rem;padding:3px 10px;border-radius:999px;margin:0 6px 4px 0;
 background:rgba(255,255,255,.14);border:1px solid rgba(255,255,255,.28);color:#fff}
.mw-pill.warn{background:rgba(251,179,21,.22);border-color:rgba(251,179,21,.6)}
.mw-note{font-size:.88rem;opacity:.8}
div[data-testid="stMetric"]{border-radius:14px}
</style>""", unsafe_allow_html=True)

DEMO_CONTROLS = ["promo", "holiday"]
LEVEL = 0.9


# ---------------------------------------------------------------- state & data
def init_state() -> None:
    ss = st.session_state
    ss.setdefault("upload", None)        # dict(name, frame csv, channels, labels, controls, issues)
    ss.setdefault("uploader_gen", 0)
    ss.setdefault("source", "demo")
    ss.setdefault("scenarios", [])


def theme_mode() -> str:
    try:
        return "dark" if st.context.theme.type == "dark" else "light"
    except Exception:
        return "light"


@st.cache_data(show_spinner=False)
def demo_frame() -> pd.DataFrame:
    return generate()


@st.cache_data(show_spinner=False, max_entries=8)
def fit_cached(frame_csv: bytes, channels: tuple, controls: tuple, holdout: int, n_boot: int, ref_weeks: int):
    df = pd.read_csv(io.BytesIO(frame_csv), parse_dates=["week"])
    return fit_mmm(df, dict(channels), control_cols=list(controls) or None, holdout_weeks=holdout,
                   n_boot=n_boot, reference_weeks=ref_weeks)


def active_dataset():
    ss = st.session_state
    if ss.source == "upload" and ss.upload:
        u = ss.upload
        df = pd.read_csv(io.BytesIO(u["frame"]), parse_dates=["week"])
        return df, u["channels"], u["labels"], u["controls"], u["name"], False
    df = demo_frame()
    return df, {k: f"spend_{k}" for k in CHANNELS}, dict(CHANNELS), DEMO_CONTROLS, "Synthetic demo", True


def get_model():
    df, channels, labels, controls, name, is_demo = active_dataset()
    s = st.session_state
    with st.spinner("Fitting the marketing mix model…"):
        m = fit_cached(df.to_csv(index=False).encode(), tuple(channels.items()), tuple(controls),
                       s.get("opt_holdout", 26), s.get("opt_boot", 150), s.get("opt_ref", 52))
    return df, m, labels, name, is_demo


def hero(eyebrow: str, title: str, text: str, is_demo: bool, extra: list[str] | None = None) -> None:
    pills = ['<span class="mw-pill">Synthetic demonstration data</span>' if is_demo
             else '<span class="mw-pill">Your uploaded data · this session only</span>',
             '<span class="mw-pill warn">Correlational model, not causal proof</span>']
    pills += [f'<span class="mw-pill">{escape(p)}</span>' for p in (extra or [])]
    st.markdown(f'<div class="mw-hero"><div class="mw-eyebrow">{escape(eyebrow)}</div><h1>{escape(title)}</h1>'
                f'<p>{escape(text)}</p>{"".join(pills)}</div>', unsafe_allow_html=True)


def money(v: float, digits: int = 0) -> str:
    sign = "-" if v < 0 else ""
    v = abs(v)
    if v >= 1e6:
        return f"{sign}${v / 1e6:,.2f}M"
    if v >= 1e4:
        return f"{sign}${v / 1e3:,.1f}k"
    return f"{sign}${v:,.{digits}f}"


def money_k(v: float) -> str:
    sign = "-" if v < 0 else ""
    v = abs(v)
    return f"{sign}${v / 1e3:,.1f}k" if v >= 1000 else f"{sign}${v:,.0f}"


def period(m) -> str:
    return f"{m.weeks.iloc[0]:%d %b %Y} – {m.weeks.iloc[-1]:%d %b %Y}"


def max_observed(m, key: str) -> float:
    return float(m.spend[key].max())


def footer(name: str) -> None:
    st.divider()
    st.caption(f"MixWise AI · built by [ZubairLabs](https://zubairlabs.com) · data: {name} · "
               "estimates are model-based and correlational; confirm big budget moves with lift tests.")


# ---------------------------------------------------------------- pages
def page_overview():
    df, m, labels, name, is_demo = get_model()
    table = contribution_table(m, labels, LEVEL)
    mode = theme_mode()
    hero("Marketing mix overview", "Where your revenue comes from",
         "Weekly revenue split into a non-media base and the part the model attributes to each channel, "
         "with return on ad spend and how sure the model is about it.", is_demo, [period(m)])

    media_total = float(m.media.to_numpy().sum())
    spend_total = float(m.spend.to_numpy().sum())
    rev_total = float(m.y.sum())
    if len(m.boot_contrib):
        tot = m.boot_contrib.sum(axis=1)
        lo, hi = np.quantile(tot, [(1 - LEVEL) / 2, 1 - (1 - LEVEL) / 2])
        media_help = f"90% interval {money(lo)} – {money(hi)}"
    else:
        media_help = None
    r1, r2 = st.columns(3), st.columns(3)
    r1[0].metric("Weeks of data", f"{len(m.y)}", period(m), delta_color="off", delta_arrow="off", border=True)
    r1[1].metric("Revenue", money(rev_total), border=True)
    r1[2].metric("Media spend", money(spend_total), f"{spend_total / rev_total:.1%} of revenue",
                 delta_color="off", delta_arrow="off", border=True)
    r2[0].metric("Media-driven revenue", money(media_total), f"{media_total / rev_total:.1%} of revenue",
                 delta_color="off", delta_arrow="off", border=True, help=media_help)
    r2[1].metric("Blended media ROAS", f"{media_total / spend_total:.2f}", "revenue per $1 of media",
                 delta_color="off", delta_arrow="off", border=True)
    if m.holdout.get("weeks"):
        r2[2].metric("Holdout forecast error", f"{m.holdout['mape']:.1%}",
                     f"vs {m.holdout['baseline_mape']:.1%} without media", delta_color="off", delta_arrow="off",
                     border=True,
                     help=f"Mean absolute % error (MAPE) on the last {m.holdout['weeks']} weeks, forecast by a model "
                          "fitted without them. The comparison model has trend, seasonality and events but no media.")
    else:
        r2[2].metric("In-sample R²", f"{m.metrics['r2']:.2f}", border=True)

    left, right = st.columns([1.7, 1])
    with left:
        st.subheader("Weekly revenue decomposition")
        st.plotly_chart(charts.decomposition(m, labels, mode), width="stretch")
    with right:
        st.subheader("ROAS by channel")
        st.plotly_chart(charts.roas_bars(table, mode, m.channels), width="stretch")
        st.caption("Bars show the point estimate; whiskers the 90% bootstrap interval.")

    st.subheader("What the model suggests")
    st.markdown("\n".join(f"- {line}" for line in insights(m, table, labels)))
    footer(name)


def insights(m, table: pd.DataFrame, labels: dict[str, str]) -> list[str]:
    out = []
    t = table.set_index("key")
    best = t["roas"].idxmax()
    out.append(f"**{labels[best]}** has the highest average return: about **{t.loc[best, 'roas']:.2f}** of revenue "
               f"per $1 (90% interval {t.loc[best, 'roas_low']:.2f}–{t.loc[best, 'roas_high']:.2f}).")
    mr = t["marginal_roas"]
    hi_k, lo_k = mr.idxmax(), mr.idxmin()
    if hi_k != lo_k and mr[hi_k] > 1.5 * max(mr[lo_k], 1e-9):
        out.append(f"At current spend, the next $1 earns most in **{labels[hi_k]}** (≈{mr[hi_k]:.2f}) and least in "
                   f"**{labels[lo_k]}** (≈{mr[lo_k]:.2f}). Moving budget from the second towards the first is the "
                   "direction the model points to; the Budget Optimizer sizes it.")
    sat = {k: float(response(m, k, m.reference_spend[k]) / m.params[k].beta) for k in m.channels
           if m.params[k].beta > 0}
    heavy = [labels[k] for k, v in sat.items() if v >= 0.7]
    if heavy:
        out.append(f"Close to saturation at current spend (≥70% of the modelled maximum): {', '.join(heavy)}. "
                   "Extra money there buys little.")
    under = [labels[k] for k in m.channels if mr[k] >= 1.0 and m.reference_spend[k] < 0.5 * max_observed(m, k)]
    if under:
        out.append(f"Spending well below its own past peak while still returning over $1 at the margin: "
                   f"{', '.join(under)}.")
    weak = [labels[k] for k in m.channels if t.loc[k, "roas_low"] <= 0.05]
    if weak:
        out.append(f"The interval reaches zero for {', '.join(weak)}: the data can't rule out no effect. "
                   "A geo or holdout lift test would settle it.")
    edge = [labels.get(n.partition(":")[0], n) for n in m.notes if "edge of the search grid" in n]
    zero = [labels.get(n.partition(":")[0], n) for n in m.notes if "no measurable effect" in n]
    if zero:
        out.append(f"No measurable effect found for {', '.join(zero)} (coefficient at zero).")
    if edge:
        out.append(f"For {', '.join(edge)}, a fitted carry-over or saturation value sits at the edge of the search "
                   "grid, so those response curves are less certain. See Model Diagnostics.")
    return out


def nice_note(note: str, labels: dict[str, str]) -> str:
    key, _, rest = note.partition(": ")
    return f"{labels.get(key, key)}: {rest}" if rest else note


def page_channels():
    df, m, labels, name, is_demo = get_model()
    table = contribution_table(m, labels, LEVEL)
    mode = theme_mode()
    hero("Channel performance", "Contribution, ROAS and carry-over by channel",
         "How much revenue the model credits to each channel, what it cost, and how long each channel's effect "
         "lingers after the money is spent.", is_demo, [period(m)])
    show = table[["channel", "spend", "contribution", "share_of_revenue", "roas", "roas_low", "roas_high",
                  "marginal_roas", "decay", "half_sat_ratio"]]
    st.dataframe(show, hide_index=True, width="stretch", column_config={
        "channel": "Channel",
        "spend": st.column_config.NumberColumn("Spend", format="dollar"),
        "contribution": st.column_config.NumberColumn("Modelled revenue", format="dollar"),
        "share_of_revenue": st.column_config.NumberColumn("Share of all revenue", format="percent"),
        "roas": st.column_config.NumberColumn("ROAS", format="%.2f"),
        "roas_low": st.column_config.NumberColumn("ROAS 5%", format="%.2f"),
        "roas_high": st.column_config.NumberColumn("ROAS 95%", format="%.2f"),
        "marginal_roas": st.column_config.NumberColumn("Marginal ROAS now", format="%.2f",
                                                       help="Revenue from the next $1 of weekly spend at the current level."),
        "decay": st.column_config.NumberColumn("Weekly carry-over", format="%.1f"),
        "half_sat_ratio": st.column_config.NumberColumn("Half-saturation ÷ avg spend", format="%.2f"),
    })
    a, b = st.columns(2)
    with a:
        st.subheader("Spend share vs revenue share")
        st.plotly_chart(charts.share_bars(table, mode), width="stretch")
        st.caption("A channel whose revenue share beats its spend share is pulling more than its weight on average.")
    with b:
        st.subheader("How long effects last")
        st.plotly_chart(charts.carryover(m, labels, mode), width="stretch")
        st.caption("Share of a week's ad effect still active in later weeks (geometric adstock).")

    st.subheader("Weekly view")
    key = st.selectbox("Channel", m.channels, format_func=lambda k: labels[k], key="ch_weekly")
    st.plotly_chart(charts.channel_weekly(m, key, labels[key], mode), width="stretch")

    weekly = pd.DataFrame({"week": m.weeks.dt.date, "actual_revenue": m.y, "fitted_revenue": m.fitted,
                           "base": m.base} | {f"media_{k}": m.media[k] for k in m.channels}
                          | {f"spend_{k}": m.spend[k] for k in m.channels})
    d1, d2 = st.columns(2)
    d1.download_button("⬇️ Channel summary (CSV)", csv_bytes(table.drop(columns=["key"])),
                       "mixwise_channel_summary.csv", "text/csv", width="stretch")
    d2.download_button("⬇️ Weekly decomposition (CSV)", csv_bytes(weekly.round(2)),
                       "mixwise_weekly_decomposition.csv", "text/csv", width="stretch")
    footer(name)


def page_curves():
    df, m, labels, name, is_demo = get_model()
    mode = theme_mode()
    hero("Response curves", "Diminishing returns, channel by channel",
         "Steady-state weekly revenue for a constant weekly spend. The dot is the average of the last "
         f"{min(st.session_state.get('opt_ref', 52), len(m.y))} weeks; the shaded band is the 90% bootstrap interval.",
         is_demo)
    cols = st.columns(2)
    rows = []
    for i, k in enumerate(m.channels):
        with cols[i % 2]:
            st.plotly_chart(charts.response_curve(m, k, labels[k], mode, max_observed(m, k)),
                            width="stretch")
        cur = m.reference_spend[k]
        r = float(response(m, k, cur))
        rows.append({"channel": labels[k], "current_weekly_spend": cur, "weekly_revenue": r,
                     "saturation": r / m.params[k].beta if m.params[k].beta > 0 else np.nan,
                     "marginal_roas": marginal_response(m, k, cur), "max_observed_weekly_spend": max_observed(m, k)})
    st.subheader("At current spend")
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch", column_config={
        "channel": "Channel",
        "current_weekly_spend": st.column_config.NumberColumn("Weekly spend", format="dollar"),
        "weekly_revenue": st.column_config.NumberColumn("Modelled weekly revenue", format="dollar"),
        "saturation": st.column_config.NumberColumn("Share of modelled maximum", format="percent"),
        "marginal_roas": st.column_config.NumberColumn("Marginal ROAS", format="%.2f"),
        "max_observed_weekly_spend": st.column_config.NumberColumn("Highest week observed", format="dollar"),
    })
    st.caption("Curves beyond the highest weekly spend in the data are extrapolation: the model has never seen "
               "spend at that level, so treat that part with extra caution.")
    footer(name)


def page_optimizer():
    df, m, labels, name, is_demo = get_model()
    mode = theme_mode()
    hero("Budget optimizer", "Re-split the same budget for more revenue",
         "Finds the weekly split that maximises modelled media revenue for a total budget, inside the limits you "
         "set per channel.", is_demo)
    cur = m.reference_spend
    cur_total = float(sum(cur.values()))
    a, b, c = st.columns([1.2, 1, 1])
    total = a.number_input("Total weekly budget (USD)", min_value=0.0, value=float(round(cur_total, -2)),
                           step=500.0, key="opt_total")
    lo_pct = b.slider("Minimum per channel (% of current)", 0, 100, 50, 5, key="opt_lo")
    hi_pct = c.slider("Maximum per channel (% of current)", 100, 300, 150, 10, key="opt_hi")

    limits = pd.DataFrame({"channel": [labels[k] for k in m.channels],
                           "current": [cur[k] for k in m.channels],
                           "min_weekly": [cur[k] * lo_pct / 100 for k in m.channels],
                           "max_weekly": [cur[k] * hi_pct / 100 for k in m.channels]})
    with st.expander("Per-channel limits (edit to lock or cap a channel)"):
        limits = st.data_editor(limits, hide_index=True, width="stretch", key=f"lim_{lo_pct}_{hi_pct}",
                                disabled=["channel", "current"], column_config={
                                    "channel": "Channel",
                                    "current": st.column_config.NumberColumn("Current weekly", format="dollar"),
                                    "min_weekly": st.column_config.NumberColumn("Min weekly", min_value=0.0, format="dollar"),
                                    "max_weekly": st.column_config.NumberColumn("Max weekly", min_value=0.0, format="dollar"),
                                })
    bounds = {k: (float(limits.loc[i, "min_weekly"] or 0), float(limits.loc[i, "max_weekly"] or 0))
              for i, k in enumerate(m.channels)}
    try:
        plan = optimize_budget(m, total, bounds)
    except ValueError as exc:
        st.error(str(exc))
        footer(name)
        return
    # Compare against the current mix scaled to the same budget, so the uplift is reallocation only.
    scaled = {k: v * total / cur_total for k, v in cur.items()} if cur_total else cur
    cmp = compare_plans(m, scaled, plan, LEVEL)
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Media revenue, current mix", money(cmp["current"]), "per week", delta_color="off", delta_arrow="off", border=True,
              help="Current channel shares scaled to the budget above.")
    k2.metric("Media revenue, optimised", money(cmp["proposed"]),
              f"{cmp['uplift']:+,.0f} USD/wk", border=True)
    k3.metric("Weekly uplift, 90% range", f"{money_k(cmp['uplift_low'])} – {money_k(cmp['uplift_high'])}", border=True,
              help="Across bootstrap refits of the model, applying the same two plans.")
    k4.metric("Media ROAS", f"{cmp['proposed'] / total:.2f}" if total else "–",
              f"from {cmp['current'] / total:.2f}" if total else None, delta_color="off", delta_arrow="off", border=True)

    st.plotly_chart(charts.plan_bars(m.channels, labels, scaled, plan, mode, "Optimised"), width="stretch")
    rows = []
    for k in m.channels:
        rows.append({"channel": labels[k], "current_weekly": scaled[k], "optimised_weekly": plan[k],
                     "change": plan[k] / scaled[k] - 1 if scaled[k] else np.nan,
                     "marginal_roas_now": marginal_response(m, k, scaled[k]),
                     "marginal_roas_after": marginal_response(m, k, plan[k]),
                     "beyond_observed": "yes" if plan[k] > max_observed(m, k) else ""})
    out = pd.DataFrame(rows)
    st.dataframe(out, hide_index=True, width="stretch", column_config={
        "channel": "Channel",
        "current_weekly": st.column_config.NumberColumn("Current mix", format="dollar"),
        "optimised_weekly": st.column_config.NumberColumn("Optimised", format="dollar"),
        "change": st.column_config.NumberColumn("Change", format="percent"),
        "marginal_roas_now": st.column_config.NumberColumn("Marginal ROAS now", format="%.2f"),
        "marginal_roas_after": st.column_config.NumberColumn("Marginal ROAS after", format="%.2f"),
        "beyond_observed": st.column_config.TextColumn("Above highest week seen"),
    })
    if (out["beyond_observed"] == "yes").any():
        st.warning("Some channels go above any weekly spend seen in the data. That part of the curve is "
                   "extrapolated; tighten the maximum or test the increase gradually.", icon="⚠️")
    st.info("Moves are steady-state estimates: what a week looks like once the new split has run long enough for "
            "carry-over to settle. Shift budget in steps and measure, rather than all at once.", icon="ℹ️")
    st.download_button("⬇️ Optimised plan (CSV)", csv_bytes(out.round(4)), "mixwise_optimised_plan.csv", "text/csv")
    footer(name)


def page_scenarios():
    df, m, labels, name, is_demo = get_model()
    mode = theme_mode()
    hero("Scenario planner", "What if we changed the weekly spend?",
         "Move each channel up or down and see the modelled weekly revenue, with its interval. Save scenarios to "
         "compare them side by side.", is_demo)
    cur = m.reference_spend
    cols = st.columns(min(len(m.channels), 4))
    pct = {}
    for i, k in enumerate(m.channels):
        pct[k] = cols[i % len(cols)].slider(f"{labels[k]} (now {money(cur[k])}/wk)", -100, 200, 0, 5,
                                            format="%d%%", key=f"sc_{k}")
    new = {k: cur[k] * (1 + pct[k] / 100) for k in m.channels}
    cmp = compare_plans(m, cur, new, LEVEL)
    lo, hi = plan_interval(m, new, LEVEL)
    d_spend = cmp["proposed_spend"] - cmp["current_spend"]
    a, b, c, d = st.columns(4)
    a.metric("Weekly spend", money(cmp["proposed_spend"]), f"{d_spend:+,.0f} USD", delta_color="off", delta_arrow="off", border=True)
    b.metric("Weekly media revenue", money(cmp["proposed"]), f"{cmp['uplift']:+,.0f} USD", border=True,
             help=f"90% interval {money(lo)} – {money(hi)}")
    c.metric("Change, 90% range", f"{money_k(cmp['uplift_low'])} – {money_k(cmp['uplift_high'])}", border=True)
    d.metric("Δ revenue ÷ Δ spend", f"{cmp['uplift'] / d_spend:.2f}" if abs(d_spend) > 1 else "–",
             "per $1 of net change" if abs(d_spend) > 1 else "budget unchanged",
             delta_color="off", delta_arrow="off", border=True,
             help="Change in modelled weekly revenue divided by the net change in weekly spend. When some channels "
                  "go up and others down, part of the change comes from the reallocation itself.")
    st.plotly_chart(charts.plan_bars(m.channels, labels, cur, new, mode, "Scenario"), width="stretch")

    s1, s2, _ = st.columns([1, 1, 3])
    if s1.button("💾 Save scenario", width="stretch"):
        st.session_state.scenarios = (st.session_state.scenarios + [{
            "scenario": f"Scenario {len(st.session_state.scenarios) + 1}",
            **{labels[k]: f"{pct[k]:+d}%" for k in m.channels},
            "weekly_spend": round(cmp["proposed_spend"]), "weekly_media_revenue": round(cmp["proposed"]),
            "change_vs_now": round(cmp["uplift"]), "change_low": round(cmp["uplift_low"]),
            "change_high": round(cmp["uplift_high"])}])[-5:]
    if s2.button("🗑 Clear saved", width="stretch"):
        st.session_state.scenarios = []
    if st.session_state.scenarios:
        saved = pd.DataFrame(st.session_state.scenarios)
        st.dataframe(saved, hide_index=True, width="stretch", column_config={
            "scenario": "Scenario",
            "weekly_spend": st.column_config.NumberColumn("Weekly spend", format="dollar"),
            "weekly_media_revenue": st.column_config.NumberColumn("Weekly media revenue", format="dollar"),
            "change_vs_now": st.column_config.NumberColumn("Change vs now", format="dollar"),
            "change_low": st.column_config.NumberColumn("Change 5%", format="dollar"),
            "change_high": st.column_config.NumberColumn("Change 95%", format="dollar")})
        st.download_button("⬇️ Saved scenarios (CSV)", csv_bytes(saved), "mixwise_scenarios.csv", "text/csv")
    st.caption("Scenarios are steady-state and assume everything else (prices, competitors, seasonality) stays as "
               "it was. Big jumps outside past spend levels are extrapolation.")
    footer(name)


def page_diagnostics():
    df, m, labels, name, is_demo = get_model()
    mode = theme_mode()
    hero("Model diagnostics", "How well the model fits, and where to doubt it",
         "In-sample fit, a forecast of held-out weeks from a model that never saw them, residuals, and, for the "
         "demo data, a check against the known true parameters.", is_demo)
    h = m.holdout
    rows = [{"check": "In-sample R²", "value": f"{m.metrics['r2']:.3f}"},
            {"check": "In-sample MAPE", "value": f"{m.metrics['mape']:.2%}"},
            {"check": "In-sample RMSE", "value": f"${m.metrics['rmse']:,.0f}"}]
    if h.get("weeks"):
        rows += [{"check": f"Holdout MAPE (last {h['weeks']} weeks)", "value": f"{h['mape']:.2%}"},
                 {"check": "Holdout MAPE, controls-only baseline", "value": f"{h['baseline_mape']:.2%}"},
                 {"check": "Holdout R²", "value": f"{h['r2']:.3f}"}]
    rows.append({"check": "Bootstrap replicates", "value": str(len(m.boot_params))})
    a, b = st.columns([1, 2])
    a.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch",
                column_config={"check": "Check", "value": "Value"})
    with b:
        st.plotly_chart(charts.fit_chart(m, mode), width="stretch")
    st.subheader("Residuals")
    st.plotly_chart(charts.residual_chart(m, mode), width="stretch")
    st.caption("Runs of same-sign residuals point to something the model is missing: an event, a price change, "
               "a tracking break.")

    if is_demo:
        st.subheader("Against the known truth (demo only)")
        tc = true_contributions(df)
        table = contribution_table(m, labels, LEVEL).set_index("key")
        truth = pd.DataFrame([{
            "channel": labels[k], "true_decay": TRUTH.channels[k].decay, "fitted_decay": m.params[k].decay,
            "true_roas": tc[k] / table.loc[k, "spend"], "fitted_roas": table.loc[k, "roas"],
            "interval": f"{table.loc[k, 'roas_low']:.2f} – {table.loc[k, 'roas_high']:.2f}",
            "true_roas_in_interval": "yes" if table.loc[k, "roas_low"] <= tc[k] / table.loc[k, "spend"]
            <= table.loc[k, "roas_high"] else "no"} for k in m.channels])
        st.dataframe(truth.round(2), hide_index=True, width="stretch", column_config={
            "channel": "Channel", "true_decay": "True carry-over", "fitted_decay": "Fitted carry-over",
            "true_roas": "True ROAS", "fitted_roas": "Fitted ROAS", "interval": "90% interval",
            "true_roas_in_interval": "Truth inside interval"})
        st.caption("The synthetic data comes from the same model form, so this is a best case. Across 20 synthetic "
                   "datasets (scripts/recovery_check.py) the true ROAS fell inside the 90% interval 80–100% of the "
                   "time per channel; small channels like Email and Display had the least reliable carry-over.")

    st.subheader("Control coefficients")
    n_media = len(m.channels)
    ctrl = pd.DataFrame({"term": m.feature_names[:-n_media], "coefficient": m.coef[:-n_media]})
    st.dataframe(ctrl.round(2), hide_index=True, width="stretch", column_config={
        "term": "Term", "coefficient": st.column_config.NumberColumn("Coefficient (USD per week)", format="localized")})
    if m.notes:
        for n in m.notes:
            st.warning(nice_note(n, labels), icon="⚠️")
    footer(name)


def use_upload(payload: dict) -> None:
    # Runs as a button callback, before the sidebar radio (key "source") is drawn.
    st.session_state.upload = payload
    st.session_state.source = "upload"
    st.session_state.scenarios = []


def remove_upload() -> None:
    st.session_state.upload = None
    st.session_state.source = "demo"
    st.session_state.uploader_gen += 1
    st.session_state.scenarios = []


def page_data():
    ss = st.session_state
    _df, _m, _labels, name, is_demo = get_model()
    hero("Data & upload", "Bring your own weekly data",
         "Upload one row per week: a date, revenue (or another KPI in money), spend per channel and optional "
         "control columns such as promotions or holidays. Files stay in this browser session and are never stored.",
         is_demo)
    up = st.file_uploader("Weekly marketing CSV", type=["csv", "txt"], key=f"uploader_{ss.uploader_gen}",
                          help="Up to 5 MB, 1,000 weeks and 8 spend columns. Commas, semicolons or tabs.")
    if up is not None:
        try:
            raw_df, notes = read_csv_bytes(up.getvalue())
        except UploadError as exc:
            st.error(str(exc))
            raw_df = None
        if raw_df is not None:
            for n in notes:
                st.caption(n)
            g = guess_columns(raw_df)
            cols = list(raw_df.columns)
            st.markdown(f"**{escape(up.name)}** · {len(raw_df):,} rows × {len(cols)} columns. Check the mapping:")
            c1, c2 = st.columns(2)
            week_col = c1.selectbox("Week (date) column", cols, index=cols.index(g["week"]) if g["week"] in cols else 0)
            rev_opts = [c for c in cols if c != week_col]
            revenue_col = c2.selectbox("Revenue column", rev_opts,
                                       index=rev_opts.index(g["revenue"]) if g["revenue"] in rev_opts else 0)
            rest = [c for c in cols if c not in (week_col, revenue_col)]
            spend_cols = st.multiselect("Spend columns (one per channel)", rest,
                                        default=[c for c in g["spend"] if c in rest], max_selections=8)
            control_cols = st.multiselect("Control columns (optional)", [c for c in rest if c not in spend_cols],
                                          default=[c for c in g["controls"] if c in rest and c not in spend_cols])
            try:
                frame, channels, labels, controls, issues = prepare(raw_df, week_col, revenue_col, spend_cols,
                                                                    control_cols)
            except UploadError as exc:
                st.error(str(exc))
            else:
                for level, msg in issues:
                    st.warning(msg, icon="⚠️")
                st.success(f"Ready: {len(frame)} weeks, {len(channels)} channels, {len(controls)} controls, "
                           f"{frame['week'].min():%d %b %Y} – {frame['week'].max():%d %b %Y}.", icon="✅")
                st.button("Use this data", type="primary", on_click=use_upload, args=({
                    "name": up.name, "frame": frame.to_csv(index=False).encode(), "channels": channels,
                    "labels": labels, "controls": controls, "issues": issues},))
                st.dataframe(frame.head(10), hide_index=True, width="stretch",
                             column_config={"week": st.column_config.DateColumn("week", format="YYYY-MM-DD")})

    if ss.upload:
        st.info(f"In use this session: **{escape(ss.upload['name'])}**", icon="📄")
        st.button("🗑 Remove uploaded data", on_click=remove_upload)

    with st.expander("📄 Expected format and sample files"):
        st.markdown("""
- **One row per week**, consecutive weeks, at least 40 (two years or more is much better).
- **Revenue**: numbers; `$` signs and thousands separators are fine.
- **Spend columns**: one per channel, in the same currency. Blank cells count as zero; negatives are rejected.
- **Controls** (optional): numeric columns such as `promo` (0/1), `holiday` (0/1) or a price index.
- Columns are guessed from their names; you can change the mapping before using the file.
""")
        demo = generate()
        s1, s2 = st.columns(2)
        s1.download_button("⬇️ Demo data (CSV)", csv_bytes(demo), "weekly_marketing_demo.csv", "text/csv",
                           width="stretch")
        try:
            messy = open("sample_data/messy_export.csv", "rb").read()
            s2.download_button("⬇️ Messy export example (CSV)", messy, "messy_export.csv", "text/csv",
                               width="stretch")
        except OSError:
            pass
    footer(name)


def page_method():
    df, m, labels, name, is_demo = get_model()
    hero("Methodology & limitations", "How MixWise works, and what it can't tell you",
         "A transparent, classical marketing mix model. No paid APIs, no black boxes.", is_demo)
    st.markdown("""
### The model
Weekly revenue is modelled as

**revenue = base + Σ channel effects + noise**

- **Base**: intercept, linear trend, two annual Fourier terms (seasonality) and any control columns
  (promotions, holidays, prices).
- **Carry-over (adstock)**: each channel's spend is carried into later weeks geometrically,
  `a[t] = spend[t] + decay × a[t-1]`, with decay chosen from 0.0–0.8.
- **Diminishing returns (saturation)**: the carried-over spend goes through `a / (a + k)`, where `k`
  is the half-saturation point, chosen as 0.5–3× the channel's average carried-over spend.
- **Fitting**: decay and `k` are picked per channel by coordinate descent over that grid. Coefficients are
  least squares with media effects kept non-negative (controls are projected out, then non-negative least squares).

### Checking it
- **Holdout**: the last 26 weeks (configurable) are hidden, the whole selection is redone on the earlier weeks,
  and the held-out weeks are forecast. The same is done for a controls-only model as a baseline.
- **Uncertainty**: a moving-block residual bootstrap (4-week blocks). Every replicate refits the
  coefficients and re-selects decay and saturation from the fitted values, so intervals include part of the
  parameter uncertainty. They still understate it: the grid, the model form and unmeasured drivers are fixed.

### Planning
- **Response curves** are steady state: the weekly revenue once a constant weekly spend has run long enough for
  carry-over to settle (`spend / (1 − decay)`).
- **The optimizer** maximises the sum of these curves for a fixed weekly budget, within per-channel limits
  (SLSQP; the curves are concave, so the optimum is global). Its uplift is compared with the current mix scaled to
  the same budget, so it reflects reallocation only.

### Limitations
- **Correlation, not causation.** The model credits channels for revenue that moved with their spend. Anything
  unmeasured that moved with spend (a competitor pausing, a PR spike, budget raised *because* sales were high) can be
  mistaken for media impact. Use geo or holdout **lift tests** to confirm big decisions, and feed results back.
- **Channels that always move together can't be separated.** The upload check warns when two spend columns are
  highly correlated.
- **No interaction between channels**, no halo or brand-building effects beyond the decay window, no price
  elasticity unless you add price as a control.
- **Extrapolation** beyond the highest weekly spend in the data is shaded on the curves and flagged by the optimizer.
- **Synthetic demo**: the demo data comes from the same model form, so its fit is a best case. Real data is messier.
""")
    footer(name)


# ---------------------------------------------------------------- shell
init_state()
st.logo("assets/logo.svg", icon_image="assets/icon.svg", size="large")

pages = [
    st.Page(page_overview, title="Mix Overview", icon="📊", url_path="overview", default=True),
    st.Page(page_channels, title="Channel Performance", icon="📣", url_path="channels"),
    st.Page(page_curves, title="Response Curves", icon="📈", url_path="curves"),
    st.Page(page_optimizer, title="Budget Optimizer", icon="🎯", url_path="optimizer"),
    st.Page(page_scenarios, title="Scenario Planner", icon="🧪", url_path="scenarios"),
    st.Page(page_diagnostics, title="Model Diagnostics", icon="🩺", url_path="diagnostics"),
    st.Page(page_data, title="Data & Upload", icon="🗂️", url_path="data"),
    st.Page(page_method, title="Methodology & Limitations", icon="📘", url_path="method"),
]
nav = st.navigation(pages)

with st.sidebar:
    st.markdown("**Data source**")
    options = ["demo"] + (["upload"] if st.session_state.upload else [])
    names = {"demo": "Synthetic demo (156 weeks)",
             "upload": f"Uploaded: {st.session_state.upload['name']}" if st.session_state.upload else ""}
    if st.session_state.source not in options:
        st.session_state.source = "demo"
    st.radio("Data source", options, format_func=names.get, key="source", label_visibility="collapsed")
    st.markdown("**Model settings**")
    st.select_slider("Holdout weeks", [0, 13, 26], value=26, key="opt_holdout",
                     help="Most recent weeks hidden from the model to test its forecasts.")
    st.select_slider("Bootstrap replicates", [50, 100, 150, 200], value=150, key="opt_boot",
                     help="More replicates give steadier intervals but take longer.")
    st.select_slider("'Current' spend = average of last", [13, 26, 52], value=52, key="opt_ref",
                     format_func=lambda w: f"{w} weeks")
    st.caption("No paid APIs. Uploaded files stay in this browser session.")

nav.run()
