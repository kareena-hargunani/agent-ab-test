"""Clean the Upworthy exploratory packages file.  Usage: python3 ingest.py --packages <csv> --out eda_out
Output: one row per distinct headline, in groups that differ only by headline (same test, same image)."""
import argparse
import os
import sys
import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--packages", required=True)
ap.add_argument("--out", default="eda_out")
args = ap.parse_args()
os.makedirs(args.out, exist_ok=True)
df = pd.read_csv(args.packages, low_memory=False)
need = ["clickability_test_id", "created_at", "headline", "eyecatcher_id", "impressions", "clicks"]
missing = [c for c in need if c not in df.columns]
if missing:
    sys.exit(f"missing columns {missing}; found {list(df.columns)}")
def log(step): print(f"{step:34}{len(df):>8} rows{df.clickability_test_id.nunique():>8} tests")
log("raw")

df["created_at"] = pd.to_datetime(df.created_at.str.slice(0, 19).str.replace("T", " "), format="%Y-%m-%d %H:%M:%S")
day = df.created_at.dt.strftime("%Y-%m-%d")
bad = day.between("2013-06-25", "2014-01-10")
for col in ["problem", "randomization_imbalance_risk", "randomization_imbalace_risk"]:
    if col in df.columns:
        bad |= df[col].astype(str).str.lower().isin(["1", "1.0", "true"])
df = df[~df.clickability_test_id.isin(df.loc[bad, "clickability_test_id"])]
log("drop randomization-risk tests")

df = df.dropna(subset=need)
df = df[(df.impressions > 0) & (df.clicks >= 0) & (df.clicks <= df.impressions)]
log("drop missing/invalid")

keys = ["clickability_test_id", "eyecatcher_id"]
df = df.assign(headline=df.headline.str.strip())
df = df.groupby(keys + ["headline"], as_index=False).agg(
    created_at=("created_at", "min"), impressions=("impressions", "sum"), clicks=("clicks", "sum"))
df = df[df.groupby(keys).headline.transform("size") >= 2]
df = df.assign(ctr=df.clicks / df.impressions)
log("keep headline-only comparisons")

df.to_csv(os.path.join(args.out, "headline_arms.csv"), index=False)
if len(df):
    print(f"\ndates {df.created_at.min():%Y-%m-%d} to {df.created_at.max():%Y-%m-%d}")
    print(f"median impressions/arm {df.impressions.median():.0f}; pooled CTR {df.clicks.sum()/df.impressions.sum():.4f}")
