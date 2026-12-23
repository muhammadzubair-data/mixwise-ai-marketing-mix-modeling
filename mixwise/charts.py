"""Plotly figure builders. Colours come from a validated categorical palette
with separate light and dark steps; a channel keeps its colour on every page."""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from .model import MMMResult, response

SERIES = {
    "light": ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"],
    "dark": ["#338ced", "#e76624", "#00a888", "#d28e05", "#e24d8b", "#0aac23", "#9887ef", "#eb6263"],
}
NEUTRAL = {"light": "#b8bdc7", "dark": "#4b5060"}
INK = {"light": "#191919", "dark": "#efefef"}
INK_2 = {"light": "#666666", "dark": "#9c9c9c"}
GRID = {"light": "rgba(0,0,0,0.08)", "dark": "rgba(255,255,255,0.08)"}
ACCENT = {"light": "#6d28d9", "dark": "#a78bfa"}


def colours(channels: list[str], mode: str) -> dict[str, str]:
    pal = SERIES["dark" if mode == "dark" else "light"]
    return {c: pal[i % len(pal)] for i, c in enumerate(channels)}


def _style(fig: go.Figure, mode: str, height: int = 380, legend: bool = True) -> go.Figure:
    m = "dark" if mode == "dark" else "light"
    fig.update_layout(
        height=height, margin=dict(l=8, r=8, t=36, b=8),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color=INK[m], size=13), showlegend=legend,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0, font=dict(color=INK_2[m])),
        hoverlabel=dict(font_size=13),
    )
    fig.update_xaxes(gridcolor=GRID[m], zeroline=False, linecolor=GRID[m], tickfont=dict(color=INK_2[m]))
    fig.update_yaxes(gridcolor=GRID[m], zeroline=False, linecolor=GRID[m], tickfont=dict(color=INK_2[m]))
    return fig


def decomposition(m: MMMResult, labels: dict[str, str], mode: str) -> go.Figure:
    md = "dark" if mode == "dark" else "light"
    col = colours(m.channels, mode)
    x = m.weeks
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=x, y=m.base, name="Base (non-media)", stackgroup="one", mode="none",
                             fillcolor=NEUTRAL[md], hovertemplate="$%{y:,.0f}"))
    for k in m.channels:
        fig.add_trace(go.Scatter(x=x, y=m.media[k], name=labels.get(k, k), stackgroup="one", mode="none",
                                 fillcolor=col[k], hovertemplate="$%{y:,.0f}"))
    fig.add_trace(go.Scatter(x=x, y=m.y, name="Actual revenue", mode="lines",
                             line=dict(color=INK[md], width=2), hovertemplate="$%{y:,.0f}"))
    fig.update_layout(hovermode="x unified", yaxis_title="Weekly revenue (USD)")
    return _style(fig, mode, 420)


def roas_bars(table: pd.DataFrame, mode: str, channels: list[str]) -> go.Figure:
    md = "dark" if mode == "dark" else "light"
    col = colours(channels, mode)
    t = table.sort_values("roas")
    fig = go.Figure(go.Bar(
        y=[f"{c}  {v:.2f}" for c, v in zip(t["channel"], t["roas"])], x=t["roas"], orientation="h",
        marker=dict(color=[col[k] for k in t["key"]], cornerradius=4),
        error_x=dict(type="data", symmetric=False, array=t["roas_high"] - t["roas"],
                     arrayminus=t["roas"] - t["roas_low"], color=INK_2[md], thickness=1.5, width=4),
        customdata=np.c_[t["roas_low"], t["roas_high"]],
        hovertext=t["channel"],
        hovertemplate="%{hovertext}<br>ROAS %{x:.2f} (90%: %{customdata[0]:.2f}–%{customdata[1]:.2f})<extra></extra>",
    ))
    fig.update_layout(xaxis_title="Revenue per $1 of spend (whole period)")
    return _style(fig, mode, 320, legend=False)


def share_bars(table: pd.DataFrame, mode: str) -> go.Figure:
    md = "dark" if mode == "dark" else "light"
    spend_share = table["spend"] / table["spend"].sum()
    rev_share = table["contribution"] / max(table["contribution"].sum(), 1e-9)
    fig = go.Figure()
    fig.add_trace(go.Bar(x=table["channel"], y=spend_share, name="Share of media spend",
                         marker=dict(color=NEUTRAL[md], cornerradius=4), hovertemplate="%{y:.1%}"))
    fig.add_trace(go.Bar(x=table["channel"], y=rev_share, name="Share of media-driven revenue",
                         marker=dict(color=ACCENT[md], cornerradius=4), hovertemplate="%{y:.1%}"))
    fig.update_layout(barmode="group", bargap=0.3, bargroupgap=0.08, yaxis_tickformat=".0%")
    return _style(fig, mode, 340)


def carryover(m: MMMResult, labels: dict[str, str], mode: str, weeks: int = 10) -> go.Figure:
    col = colours(m.channels, mode)
    w = np.arange(weeks)
    fig = go.Figure()
    for k in m.channels:
        d = m.params[k].decay
        fig.add_trace(go.Scatter(x=w, y=d ** w, name=f"{labels.get(k, k)} (decay {d:.1f})", mode="lines+markers",
                                 line=dict(color=col[k], width=2), marker=dict(size=8),
                                 hovertemplate="week %{x}: %{y:.0%} of the original effect"))
    fig.update_layout(xaxis_title="Weeks after spend", yaxis_title="Effect still active",
                      yaxis_tickformat=".0%", hovermode="x unified")
    return _style(fig, mode, 340)


def channel_weekly(m: MMMResult, key: str, label: str, mode: str) -> go.Figure:
    col = colours(m.channels, mode)[key]
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.16,
                        subplot_titles=(f"{label}: weekly spend", f"{label}: modelled weekly revenue"))
    fig.add_trace(go.Bar(x=m.weeks, y=m.spend[key], marker=dict(color=col), name="Spend",
                         hovertemplate="$%{y:,.0f}<extra>spend</extra>"), row=1, col=1)
    fig.add_trace(go.Scatter(x=m.weeks, y=m.media[key], mode="lines", line=dict(color=col, width=2),
                             name="Modelled revenue", hovertemplate="$%{y:,.0f}<extra>revenue</extra>"), row=2, col=1)
    fig.update_layout(hovermode="x unified")
    return _style(fig, mode, 460, legend=False)


def response_curve(m: MMMResult, key: str, label: str, mode: str, max_observed: float) -> go.Figure:
    md = "dark" if mode == "dark" else "light"
    col = colours(m.channels, mode)[key]
    cur = m.reference_spend[key]
    top = max(cur * 2.5, max_observed * 1.25, 1.0)
    xs = np.linspace(0, top, 80)
    mid = response(m, key, xs)
    fig = go.Figure()
    if len(m.boot_params):
        curves = np.array([response(m, key, xs, b) for b in range(len(m.boot_params))])
        lo, hi = np.quantile(curves, 0.05, axis=0), np.quantile(curves, 0.95, axis=0)
        fig.add_trace(go.Scatter(x=np.r_[xs, xs[::-1]], y=np.r_[hi, lo[::-1]], fill="toself",
                                 fillcolor=_alpha(col, 0.18), line=dict(width=0), hoverinfo="skip",
                                 name="90% interval"))
    fig.add_vrect(x0=max_observed, x1=top, fillcolor=GRID[md], line_width=0,
                  annotation_text="beyond observed spend", annotation_position="top left",
                  annotation_font_color=INK_2[md], annotation_font_size=11)
    fig.add_trace(go.Scatter(x=xs, y=mid, mode="lines", line=dict(color=col, width=2), name=label,
                             hovertemplate="spend $%{x:,.0f}/wk → revenue $%{y:,.0f}/wk<extra></extra>"))
    y_cur = float(response(m, key, cur))
    fig.add_trace(go.Scatter(x=[cur], y=[y_cur], mode="markers+text", text=["current"],
                             textposition="top left", textfont=dict(color=INK[md]),
                             marker=dict(size=11, color=col, line=dict(color=INK[md], width=2)),
                             name="Current weekly spend",
                             hovertemplate="current $%{x:,.0f}/wk → $%{y:,.0f}/wk<extra></extra>"))
    fig.update_layout(title=dict(text=label, font=dict(size=15)), xaxis_title="Weekly spend (USD)",
                      yaxis_title="Weekly revenue (USD)", hovermode="closest")
    return _style(fig, mode, 330, legend=False)


def plan_bars(channels: list[str], labels: dict[str, str], current: dict[str, float],
              proposed: dict[str, float], mode: str, proposed_name: str = "Proposed") -> go.Figure:
    md = "dark" if mode == "dark" else "light"
    names = [labels.get(k, k) for k in channels]
    fig = go.Figure()
    fig.add_trace(go.Bar(x=names, y=[current[k] for k in channels], name="Current",
                         marker=dict(color=NEUTRAL[md], cornerradius=4), hovertemplate="$%{y:,.0f}/wk"))
    fig.add_trace(go.Bar(x=names, y=[proposed[k] for k in channels], name=proposed_name,
                         marker=dict(color=ACCENT[md], cornerradius=4), hovertemplate="$%{y:,.0f}/wk"))
    fig.update_layout(barmode="group", bargap=0.3, bargroupgap=0.08, yaxis_title="Weekly spend (USD)")
    return _style(fig, mode, 340)


def fit_chart(m: MMMResult, mode: str) -> go.Figure:
    md = "dark" if mode == "dark" else "light"
    fig = go.Figure()
    h = m.holdout
    if h.get("weeks"):
        fig.add_vrect(x0=h["start"], x1=m.weeks.iloc[-1], fillcolor=GRID[md], line_width=0,
                      annotation_text="holdout", annotation_position="top left",
                      annotation_font_color=INK_2[md])
    fig.add_trace(go.Scatter(x=m.weeks, y=m.y, name="Actual", mode="lines",
                             line=dict(color=INK[md], width=2), hovertemplate="$%{y:,.0f}"))
    fig.add_trace(go.Scatter(x=m.weeks, y=m.fitted, name="Fitted (all weeks)", mode="lines",
                             line=dict(color=ACCENT[md], width=2), hovertemplate="$%{y:,.0f}"))
    if h.get("weeks"):
        fig.add_trace(go.Scatter(x=m.weeks.iloc[-h["weeks"]:], y=h["pred"], name="Forecast from training weeks only",
                                 mode="lines", line=dict(color=SERIES[md][1], width=2, dash="dash"),
                                 hovertemplate="$%{y:,.0f}"))
    fig.update_layout(hovermode="x unified", yaxis_title="Weekly revenue (USD)")
    return _style(fig, mode, 400)


def residual_chart(m: MMMResult, mode: str) -> go.Figure:
    md = "dark" if mode == "dark" else "light"
    resid = m.y - m.fitted
    fig = go.Figure(go.Bar(x=m.weeks, y=resid, marker=dict(color=NEUTRAL[md]),
                           hovertemplate="%{x|%d %b %Y}: $%{y:,.0f}<extra></extra>"))
    fig.update_layout(yaxis_title="Actual − fitted (USD)")
    return _style(fig, mode, 260, legend=False)


def _alpha(hex_colour: str, a: float) -> str:
    h = hex_colour.lstrip("#")
    r, g, b = (int(h[i:i + 2], 16) for i in (0, 2, 4))
    return f"rgba({r},{g},{b},{a})"
