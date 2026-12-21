"""Shared: one random headline pair per comparison group, log-odds lift, and a date-based holdout."""
import numpy as np, pandas as pd

SD_LIFT = 0.377   # sd of true log-odds lift on dev tests, from refit.py

def load_pairs(path="eda_out/headline_arms.csv", seed=0):
    d = pd.read_csv(path)
    d["created_at"] = pd.to_datetime(d.created_at.str.slice(0, 19), format="%Y-%m-%d %H:%M:%S")
    r = np.random.default_rng(seed); rows = []
    for (tid, img), g in d.groupby(["clickability_test_id", "eyecatcher_id"]):
        a, b = g.iloc[r.choice(len(g), 2, replace=False)].itertuples()
        lo = lambda x: np.log((x.clicks + .5) / (x.impressions - x.clicks + .5))
        v = lambda x: 1 / (x.clicks + .5) + 1 / (x.impressions - x.clicks + .5)
        rows.append((tid, img, g.created_at.min(), a.headline, b.headline, lo(b) - lo(a), v(a) + v(b)))
    p = pd.DataFrame(rows, columns=["test", "image", "date", "A", "B", "d", "se2"])
    first = p.groupby("test").date.min().sort_values()
    held = set(first.index[int(.8 * len(first)):])      # latest 20% of tests: do not touch until the end
    p["split"] = np.where(p.test.isin(held), "holdout", "dev")
    return p
