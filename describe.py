"""How big are true headline lifts once sampling noise is removed? Development tests only (the held-out tests are not used)."""
import argparse, os
import numpy as np, pandas as pd
from common import load_pairs
ap = argparse.ArgumentParser()
ap.add_argument("--out", default="eda_out")
out = ap.parse_args().out
d = pd.read_csv(os.path.join(out, "headline_arms.csv"))
# development tests only: the latest 20% of tests are held out (same rule as common.load_pairs)
dev = set(load_pairs(os.path.join(out, "headline_arms.csv")).query("split == 'dev'").test)
d = d[d.clickability_test_id.isin(dev)]
keys = ["clickability_test_id", "eyecatcher_id"]
g = d.groupby(keys)
print("comparison groups:", g.ngroups, "| tests:", d.clickability_test_id.nunique())
print("arms per group:\n", g.size().value_counts().sort_index().to_string())
print("impressions/arm quantiles:", d.impressions.quantile([.1,.5,.9]).to_dict())
# method of moments: within-group spread of CTR minus expected binomial spread
def report(name, x, B=300):
    parts = []
    for _, a in x.groupby(keys):
        n, c = a.impressions.to_numpy(float), a.clicks.to_numpy(float)
        p = c.sum() / n.sum()
        parts.append(((n*(c/n-p)**2).sum() - (len(n)-1)*p*(1-p), n.sum()-(n**2).sum()/n.sum(), a.clickability_test_id.iat[0]))
    t = pd.DataFrame(parts, columns=["q","w","id"]).groupby("id")[["q","w"]].sum().to_numpy()
    r = np.random.default_rng(0)
    sd = lambda s: np.sqrt(max(2 * s[:,0].sum() / s[:,1].sum(), 0)) * 100
    boot = [sd(t[r.integers(0, len(t), len(t))]) for _ in range(B)]
    p = x.clicks.sum() / x.impressions.sum()
    print(f"{name:12} tests={len(t):5} CTR={p:.2%}  SD of true pairwise lift={sd(t):.3f}pp  95% CI [{np.percentile(boot,2.5):.3f}, {np.percentile(boot,97.5):.3f}]")
report("dev", d)
year = pd.to_datetime(d.created_at.str.slice(0, 19), format="%Y-%m-%d %H:%M:%S").dt.year
for y in sorted(year.unique()):
    report(str(y), d[year == y])
