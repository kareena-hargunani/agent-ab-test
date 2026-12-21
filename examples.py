"""List pilot tests from the AI's worst miss to its best call.  Usage: python3 examples.py"""
import argparse
import numpy as np, pandas as pd
from common import load_pairs

ap = argparse.ArgumentParser()
ap.add_argument("--pilot", default="results/pilot_claude-haiku-5-5_forecast_confirm.csv")
ap.add_argument("--out", default="eda_out/pilot_examples.csv")
a = ap.parse_args()

r = pd.read_csv(a.pilot, dtype={"test": str, "image": str})
share = r.groupby(["test", "image"]).chose_B.mean().rename("ai_share_B").reset_index()
arms = pd.read_csv("eda_out/headline_arms.csv", dtype={"clickability_test_id": str, "eyecatcher_id": str})
ctr = {(x.clickability_test_id, x.eyecatcher_id, x.headline): x.ctr for x in arms.itertuples()}

m = load_pairs().astype({"test": str, "image": str}).merge(share, on=["test", "image"])
m["ctr_A"] = [ctr[(x.test, x.image, x.A)] for x in m.itertuples()]
m["ctr_B"] = [ctr[(x.test, x.image, x.B)] for x in m.itertuples()]
m["z"] = m.d / np.sqrt(m.se2)                       # how clear the real result is
m["score"] = (m.ai_share_B - .5) * m.z              # very negative = confident AI, clear result, wrong way
m["verdict"] = np.select([m.score < 0, m.score > 0], ["wrong", "right"], "tie")
m["clear_result"] = m.z.abs() > 1.96
m = m.sort_values("score")[["verdict", "clear_result", "A", "B", "ctr_A", "ctr_B", "ai_share_B", "z", "score", "test"]]
m.to_csv(a.out, index=False)

for x in m.head(10).itertuples():
    print(f"\n[{x.verdict}{', clear result' if x.clear_result else ', noisy result'}]")
    print(f"  A  readers {x.ctr_A:.2%}  AI {1-x.ai_share_B:.0%}  {x.A}")
    print(f"  B  readers {x.ctr_B:.2%}  AI {x.ai_share_B:.0%}  {x.B}")
print(f"\nAll {len(m)} tests saved to {a.out}")
