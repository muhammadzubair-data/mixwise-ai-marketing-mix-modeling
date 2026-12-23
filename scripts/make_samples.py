"""Write the sample CSVs in sample_data/ from the synthetic generator."""
from pathlib import Path

from mixwise.data import CHANNELS, generate

OUT = Path(__file__).resolve().parents[1] / "sample_data"


def main() -> None:
    OUT.mkdir(exist_ok=True)
    df = generate()
    df.to_csv(OUT / "weekly_marketing_demo.csv", index=False)

    # A deliberately messy export: semicolons, renamed columns, currency
    # strings, shuffled rows and a blank spend cell.
    messy = df.rename(columns={"week": "Week Starting", "revenue": "Net Sales"}
                      | {f"spend_{k}": f"{v} Cost" for k, v in CHANNELS.items()}
                      | {"promo": "Promo Week", "holiday": "Holiday Week"})
    messy["Net Sales"] = messy["Net Sales"].map(lambda v: f"${v:,.2f}")
    messy = messy.sample(frac=1.0, random_state=3).reset_index(drop=True)
    messy["Email Cost"] = messy["Email Cost"].astype(object)
    messy.loc[5, "Email Cost"] = ""
    messy.to_csv(OUT / "messy_export.csv", index=False, sep=";")
    print(f"wrote {len(df)} weeks to {OUT}")


if __name__ == "__main__":
    main()
