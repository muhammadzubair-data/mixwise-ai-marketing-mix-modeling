"""How often does the model recover the known truth? Fits many synthetic
datasets and reports how often the true ROAS falls inside the 90% interval,
and how often the fitted decay is within 0.1 of the true one."""
import argparse

import numpy as np

from mixwise.data import CHANNELS, TRUTH, generate, true_contributions
from mixwise.model import contribution_table, fit_mmm


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=20)
    ap.add_argument("--boot", type=int, default=150)
    args = ap.parse_args()
    inside, decay_ok, mape, base_mape = {k: 0 for k in CHANNELS}, {k: 0 for k in CHANNELS}, [], []
    for seed in range(args.seeds):
        df = generate(seed=seed)
        m = fit_mmm(df, {k: f"spend_{k}" for k in CHANNELS}, control_cols=["promo", "holiday"], n_boot=args.boot)
        tc = true_contributions(df)
        for _, row in contribution_table(m).iterrows():
            k = row["key"]
            true_roas = tc[k] / row["spend"]
            inside[k] += row["roas_low"] <= true_roas <= row["roas_high"]
            decay_ok[k] += abs(row["decay"] - TRUTH.channels[k].decay) <= 0.1 + 1e-9
        mape.append(m.holdout["mape"])
        base_mape.append(m.holdout["baseline_mape"])
    n = args.seeds
    print(f"{n} synthetic datasets, {args.boot} bootstrap replicates each")
    print(f"holdout MAPE: median {np.median(mape):.2%} (controls-only baseline {np.median(base_mape):.2%})")
    print("channel   true ROAS in 90% interval   decay within 0.1")
    for k in CHANNELS:
        print(f"{k:9} {inside[k] / n:>14.0%} {decay_ok[k] / n:>20.0%}")


if __name__ == "__main__":
    main()
