"""Fit the model to a weekly CSV from the command line and print a summary.

    python -m scripts.mmm_report sample_data/messy_export.csv --boot 100
"""
import argparse
import sys
from pathlib import Path

from mixwise.io import UploadError, guess_columns, prepare, read_csv_bytes
from mixwise.model import compare_plans, contribution_table, fit_mmm, optimize_budget


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("csv", type=Path)
    ap.add_argument("--boot", type=int, default=150)
    ap.add_argument("--holdout", type=int, default=26)
    ap.add_argument("--min-pct", type=float, default=50)
    ap.add_argument("--max-pct", type=float, default=150)
    args = ap.parse_args()
    try:
        raw, notes = read_csv_bytes(args.csv.read_bytes())
        g = guess_columns(raw)
        frame, channels, labels, controls, issues = prepare(raw, g["week"], g["revenue"], g["spend"], g["controls"])
    except (UploadError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    for n in notes:
        print("note:", n)
    for _, msg in issues:
        print("warning:", msg)
    m = fit_mmm(frame, channels, control_cols=controls or None, holdout_weeks=args.holdout, n_boot=args.boot)
    print(f"\n{len(frame)} weeks, {len(channels)} channels, controls: {', '.join(controls) or 'none'}")
    print(f"in-sample R² {m.metrics['r2']:.3f}, MAPE {m.metrics['mape']:.2%}")
    if m.holdout.get("weeks"):
        print(f"holdout MAPE {m.holdout['mape']:.2%} (controls-only baseline {m.holdout['baseline_mape']:.2%})")
    t = contribution_table(m, labels)
    print("\nchannel          spend      revenue   ROAS  90% interval   marginal  decay")
    for _, r in t.iterrows():
        print(f"{r['channel']:<14} {r['spend']:>10,.0f} {r['contribution']:>11,.0f} {r['roas']:>6.2f}"
              f"  {r['roas_low']:>5.2f}–{r['roas_high']:<6.2f} {r['marginal_roas']:>8.2f} {r['decay']:>6.1f}")
    cur = m.reference_spend
    total = sum(cur.values())
    plan = optimize_budget(m, total, {k: (v * args.min_pct / 100, v * args.max_pct / 100) for k, v in cur.items()})
    c = compare_plans(m, cur, plan)
    print(f"\nre-split of ${total:,.0f}/week within {args.min_pct:.0f}–{args.max_pct:.0f}% of current:")
    for k in m.channels:
        print(f"  {labels[k]:<14} {cur[k]:>9,.0f} -> {plan[k]:>9,.0f}")
    print(f"  modelled media revenue {c['current']:,.0f} -> {c['proposed']:,.0f} per week "
          f"({c['uplift']:+,.0f}; 90% {c['uplift_low']:+,.0f} to {c['uplift_high']:+,.0f})")
    print("\nModel-based, correlational estimates; confirm large moves with lift tests.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
