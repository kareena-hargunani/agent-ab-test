"""Is a normal prior on log-odds lift reasonable? Fits on dev tests only."""
import json
import numpy as np
from scipy.optimize import minimize
from scipy.stats import norm
from common import load_pairs

p = load_pairs(); dev = p[p.split == "dev"]
d, se2 = dev.d.to_numpy(), dev.se2.to_numpy()
print(f"dev pairs {len(dev)} (to {dev.date.max():%Y-%m-%d}); holdout pairs {len(p)-len(dev)} untouched")

def ll_mix(w, tau):  # d ~ sum_k w_k N(0, tau_k^2 + se^2)
    return np.log(sum(wk * norm.pdf(d, 0, np.sqrt(t * t + se2)) for wk, t in zip(w, tau))).sum()
def fit(K):
    def unpack(x):
        w = np.exp(np.r_[0, x[:K-1]]); return w / w.sum(), np.exp(x[K-1:])
    x0 = np.r_[np.zeros(K-1), np.log(np.linspace(.15, .6, K) if K > 1 else [.3])]
    res = minimize(lambda x: -ll_mix(*unpack(x)), x0, method="Nelder-Mead",
                   options={"maxiter": 20000, "xatol": 1e-7, "fatol": 1e-9})
    w, tau = unpack(res.x)
    return w, tau, -res.fun, 2 * (2*K - 1) + 2 * res.fun
fits = {K: fit(K) for K in (1, 2, 3)}
for K, (w, tau, ll, aic) in fits.items():
    print(f"{K} normal(s): weights {np.round(w,3)}  sd {np.round(tau,3)}  AIC {aic:.1f}")

w1, t1 = fits[1][0], fits[1][1]
z = np.abs(d) / np.sqrt(t1[0]**2 + se2)
for c in (2, 3, 4):
    print(f"share beyond {c} sd: observed {np.mean(z > c):.2%}  normal predicts {2*norm.sf(c):.2%}")
best = min(fits, key=lambda k: fits[k][3])
w, tau = fits[best][:2]
print(f"chosen: {best} component(s); overall sd of true log-odds lift {np.sqrt((w*tau**2).sum()):.3f}")
for y, g in dev.groupby(dev.date.dt.year):
    s = np.sqrt(max(np.mean(g.d**2 - g.se2), 0))
    print(f"  {y}: pairs {len(g):4}  moment sd {s:.3f}")
json.dump({"w": w.tolist(), "tau": tau.tolist()}, open("eda_out/prior.json", "w"))
