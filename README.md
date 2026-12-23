<p align="center"><img src="assets/logo.svg" alt="MixWise AI" width="300"></p>

<h1 align="center">MixWise AI · Marketing Mix Modeling & Budget Optimization</h1>

<p align="center"><b>Find out which ad channels actually drive revenue, where the next dollar works hardest, and how to re-split the same budget for more return, with honest uncertainty on every number.</b></p>

<p align="center"><a href="https://mixwise-ai-zubairlabs.streamlit.app/"><b>▶ Open the live app: mixwise-ai-zubairlabs.streamlit.app</b></a></p>

<p align="center">
<a href="https://mixwise-ai-zubairlabs.streamlit.app/"><img src="https://static.streamlit.io/badges/streamlit_badge_black_white.svg" alt="Open in Streamlit"></a>
<a href="https://github.com/muhammadzubair-data/mixwise-ai-marketing-mix-modeling/actions/workflows/ci.yml"><img src="https://github.com/muhammadzubair-data/mixwise-ai-marketing-mix-modeling/actions/workflows/ci.yml/badge.svg" alt="CI"></a>
<img src="https://img.shields.io/badge/Python-3.11%20%7C%203.12-3b1f86?logo=python&logoColor=white" alt="Python">
<img src="https://img.shields.io/badge/Streamlit-1.52-6d28d9?logo=streamlit&logoColor=white" alt="Streamlit">
<img src="https://img.shields.io/badge/tests-46%20unit%20%2B%2013%20browser-0aac23" alt="Tests">
<img src="https://img.shields.io/badge/paid%20APIs-none-555" alt="No paid APIs">
</p>

![MixWise AI overview](assets/screenshots/overview.png)

## Live app

**https://mixwise-ai-zubairlabs.streamlit.app/** runs on Streamlit Community Cloud, deployed from `app.py` on `main` with Python 3.11.

Checked in a browser after deployment on 23 Dec 2026:

- The overview shows the same demo results as the local run (156 weeks, $20.35M media-driven revenue, blended ROAS 2.49, holdout error 1.2% vs 3.2% without media).
- Uploading `sample_data/messy_export.csv` (semicolons, renamed columns, `$` strings, shuffled rows, one blank cell) is read and auto-mapped: 156 weeks, 5 channels, 2 controls, with warnings for the sorting and the blank cell.
- On that upload, the Budget Optimizer re-splits the same budget for about +$7.7k a week (90% range $4.8k–$9.2k). All five response curves render, scenarios save, Diagnostics hides the demo-only truth table, and export buttons are present.
- "Remove uploaded data" returns the session to the demo, and the dark theme renders correctly.

The free tier puts the app to sleep after a while without visitors; the first visit after that takes about a minute to wake it.

## Why this project

Marketing teams spend across search, social, video, display and email, and every platform reports its own ROAS. Those reports overlap and overclaim. A **marketing mix model (MMM)** works from the top down instead: it explains weekly revenue with spend per channel, while controlling for trend, seasonality, promotions and holidays. Since cookie tracking weakened, MMM has become the standard way for brands and agencies to answer three questions:

1. **What did each channel really contribute?** (revenue, ROAS and how sure we are)
2. **Where are we saturating?** (diminishing returns per channel)
3. **How should we split next quarter's budget?** (an optimised plan within limits you set)

MixWise AI does this with a transparent, classical model you can read end to end. There's no black box and no paid API, and it ships as a Streamlit app, a CLI and a tested Python package.

## What's inside

| Page | What it shows |
|---|---|
| 📊 **Mix Overview** | Revenue split into a base plus each channel, KPIs, ROAS with 90% intervals, and plain-English suggestions generated from the numbers |
| 📣 **Channel Performance** | Contribution, ROAS, marginal ROAS, carry-over, spend share vs revenue share, weekly view, CSV exports |
| 📈 **Response Curves** | Diminishing-returns curve per channel with a bootstrap band, current spend marker and shaded extrapolation zone |
| 🎯 **Budget Optimizer** | Best split of a weekly budget within per-channel limits, uplift with a 90% range, flags for spend above anything seen |
| 🧪 **Scenario Planner** | Move channels up or down, see modelled revenue with intervals, save and export scenarios |
| 🩺 **Model Diagnostics** | Fit, holdout forecast vs a controls-only baseline, residuals, control coefficients, and a check against the known truth for the demo data |
| 🗂️ **Data & Upload** | Upload your own weekly CSV, auto-mapped columns you can change, validation warnings and errors, session-only storage |
| 📘 **Methodology & Limitations** | Exactly how the model works and what it can't tell you |

Light and dark themes are both built in; charts use a colour-blind-checked palette with separate light and dark steps.

<table>
<tr><td><img src="assets/screenshots/budget_optimizer.png" alt="Budget optimizer"></td><td><img src="assets/screenshots/response_curves.png" alt="Response curves"></td></tr>
<tr><td align="center">Budget optimizer</td><td align="center">Response curves with 90% bands</td></tr>
<tr><td><img src="assets/screenshots/channel_performance.png" alt="Channel performance"></td><td><img src="assets/screenshots/model_diagnostics.png" alt="Model diagnostics"></td></tr>
<tr><td align="center">Channel performance</td><td align="center">Model diagnostics</td></tr>
<tr><td><img src="assets/screenshots/scenario_planner.png" alt="Scenario planner"></td><td><img src="assets/screenshots/data_upload.png" alt="Data upload"></td></tr>
<tr><td align="center">Scenario planner (Search +30%, Display −40%)</td><td align="center">Messy semicolon export, auto-mapped</td></tr>
</table>

<p align="center"><img src="assets/screenshots/overview_dark.png" alt="Dark theme" width="85%"><br><sub>Dark theme</sub></p>

## Architecture

![Architecture](assets/architecture.svg)

```
mixwise/
  data.py      synthetic weekly data with a known ground truth; adstock and saturation transforms
  model.py     feature grid, constrained fit, holdout, block bootstrap, response curves, optimizer
  io.py        CSV reading (encoding/delimiter sniffing), column guessing, validation, safe CSV export
  charts.py    Plotly figures with a validated light/dark palette
app.py         8-page Streamlit app
scripts/       make_samples.py · mmm_report.py (CLI) · recovery_check.py · capture_screenshots.py
tests/         test_model.py · test_io.py · test_app.py (AppTest) · e2e_ui.py (Playwright)
sample_data/   weekly_marketing_demo.csv · messy_export.csv
```

## The model in one paragraph

Weekly revenue = **base** (intercept, trend, two annual Fourier terms, promo/holiday or any control columns) + **Σ channel effects** + noise. Each channel's spend is carried over with **geometric adstock** (`a[t] = spend[t] + decay·a[t−1]`), then passed through a **saturation curve** `a / (a + k)`. Decay (0.0–0.8) and the half-saturation point `k` (0.5–3× average adstocked spend) are chosen per channel by coordinate descent. Coefficients come from least squares, with media effects held **non-negative**: controls are projected out, then NNLS. Uncertainty comes from a **moving-block residual bootstrap** that also re-selects decay and saturation in each replicate. The optimizer maximises the sum of steady-state response curves with SLSQP; the curves are concave, so the optimum is global.

## Results on the synthetic demo

All figures come from running the app and `scripts/` on the bundled demo data (156 weeks, 5 channels, seed 8).

| Metric | Value |
|---|---|
| Revenue / media spend | $65.49M / $8.18M |
| Media-driven revenue | $20.35M (31.1% of revenue) |
| Blended media ROAS | 2.49 |
| In-sample R² / MAPE | 0.986 / 0.88% |
| **Holdout MAPE (last 26 weeks)** | **1.24%**, vs 3.16% for a model with no media |

| Channel | Fitted ROAS (90% interval) | True ROAS | Fitted / true carry-over |
|---|---|---|---|
| Paid Search | 3.38 (2.76–4.55) | 3.20 | 0.1 / 0.10 |
| Paid Social | 2.35 (1.46–3.70) | 2.13 | 0.4 / 0.35 |
| Online Video | 1.99 (1.85–2.28) | 2.27 | 0.6 / 0.60 |
| Display | 1.03 (0.41–1.67) | 1.20 | 0.0 / 0.25 |
| Email | 3.97 (2.76–10.12) | 7.24 | 0.0 / 0.15 |

**Budget optimizer (default limits 50–150% of current):** re-splitting the same $53,200/week moves money from Display and Paid Social into Paid Search, Online Video and Email. Modelled media revenue rises by about **$7,766 per week**; the 90% range across bootstrap refits is $5.2k–$9.1k.

**Does it recover the truth in general?** `python -m scripts.recovery_check --seeds 20 --boot 150` fits 20 independent synthetic datasets:

| Channel | True ROAS inside 90% interval | Carry-over within 0.1 of truth |
|---|---|---|
| Paid Search | 95% | 100% |
| Paid Social | 100% | 70% |
| Online Video | 80% | 100% |
| Display | 95% | 20% |
| Email | 90% | 30% |

Median holdout MAPE is 1.05%, against 2.69% for the controls-only baseline. The large channels are recovered well. Small channels (Display, Email) get wide intervals and unreliable carry-over, which is what you'd expect from real data too, and the app says so on the page.

> The demo data is generated from the same model form, so these numbers are a best case. On real data, expect wider intervals and treat the results as a starting point for lift tests, not a verdict.

## Quick start

```bash
git clone https://github.com/muhammadzubair-data/mixwise-ai-marketing-mix-modeling.git
cd mixwise-ai-marketing-mix-modeling
python -m pip install -r requirements.txt
streamlit run app.py
```

CLI on any weekly CSV:

```bash
python -m scripts.mmm_report sample_data/messy_export.csv --boot 150
```

```
156 weeks, 5 channels, controls: Promo Week, Holiday Week
in-sample R² 0.986, MAPE 0.89%
holdout MAPE 1.16% (controls-only baseline 3.16%)

channel          spend      revenue   ROAS  90% interval   marginal  decay
Paid Search     2,863,695   9,657,324   3.37   2.74–4.63       1.78    0.1
Paid Social     2,298,585   5,467,859   2.38   1.48–3.75       1.16    0.4
Online Video    1,535,740   3,064,135   2.00   1.86–2.32       1.70    0.6
Display         1,246,508   1,308,276   1.05   0.42–1.68       0.26    0.0
Email             230,898     923,834   4.00   2.16–10.59      2.96    0.2
...
  modelled media revenue 132,513 -> 140,197 per week (+7,684; 90% +4,794 to +9,164)
```

(The messy export holds the same weeks as the demo with one Email cell blanked, so its numbers differ slightly from the app's demo figures.)

## Bring your own data

One row per week, with these columns:

| Column | Example names it recognises | Notes |
|---|---|---|
| Week | `week`, `date`, `Week Starting` | consecutive weeks, at least 40 (two years or more is better) |
| Revenue | `revenue`, `sales`, `Net Sales`, `gmv` | `$` signs and thousands separators are fine |
| Spend (1–8) | `spend_search`, `Paid Social Cost`, `tv_spend` | blanks count as 0; negatives are rejected |
| Controls (optional) | `promo`, `holiday`, `price`, `event` | numeric, e.g. 0/1 flags |

The upload check catches daily or monthly data, duplicate weeks, unreadable dates, missing revenue, negative spend, missing weeks, constant controls, channels with no spend and pairs of channels that move together (r > 0.85). Files are read in memory for that browser session only; nothing is written to disk or shared between sessions.

## Testing

| Suite | What it covers | Result |
|---|---|---|
| `tests/test_model.py` (18) | adstock/saturation maths, holiday flags, constrained fit vs OLS, decomposition adds up, holdout beats baseline, truth recovery, response-curve derivative, optimizer budget/bounds/KKT, impossible budgets | ✅ pass |
| `tests/test_io.py` (14) | messy semicolon export, currency parsing, Latin-1, oversize/empty/duplicate-header files, daily data, duplicate weeks, bad dates, negative spend, short history, gaps, collinearity, formula-injection-safe CSV | ✅ pass |
| `tests/test_app.py` (14) | every page renders via Streamlit AppTest, KPIs, optimizer errors, scenario saving, **session isolation** of uploads and scenarios | ✅ pass |
| `tests/e2e_ui.py` (13 checks) | real browser: upload → map → use, all pages in one session, downloaded CSVs checked for consistency, remove upload, reject daily data, dark theme | ✅ pass |

46 pytest tests pass on Python 3.11 and 3.12, and all 13 browser checks pass locally. GitHub Actions runs the test matrix, the CLI, a 5-seed recovery check and the Playwright suite on every push.

```bash
pip install -r requirements-dev.txt
python -m pytest -q
streamlit run app.py --server.headless true &  python tests/e2e_ui.py
```

## Limitations

- **Correlation, not causation.** The model credits channels for revenue that moved with their spend. Anything unmeasured that moved with spend can be mistaken for media impact: a competitor pausing, a PR spike, or budgets raised *because* sales were high. Confirm big moves with geo or holdout lift tests.
- **Channels that always move together can't be separated.** The upload check warns about this; the model can't fix it.
- **Intervals understate uncertainty.** They include coefficient and part of the parameter uncertainty, but not the choice of model form or the search grid.
- **Steady-state planning.** The optimizer and scenarios describe a week after the new split has settled. They ignore the transition, and they flag spend above anything in the data as extrapolation.
- **No channel interactions, halo effects or price elasticity** unless you add them as controls.
- **Synthetic demo data.** No real company's data is included.

## Tech stack

Python · pandas · NumPy · SciPy (NNLS, SLSQP) · Plotly · Streamlit · pytest · Playwright · GitHub Actions

---

<p align="center">Built by <a href="https://zubairlabs.com">ZubairLabs</a> · <a href="https://github.com/muhammadzubair-data">GitHub</a></p>
