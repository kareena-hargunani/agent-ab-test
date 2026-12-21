"""How accurate must the AI be? Honest AI (true accuracy = claimed accuracy) at each accuracy level, no alarm.
Part 1: fixed traffic, 3,100 users per headline. Part 2: sequential testing (looks every 500 users, stop at 95% certainty, cap 100,000).
Per-test averages from simulated tests; 'wrong' is wrong calls per 200 tests."""
import numpy as np
from scipy.stats import norm
from common import SD_LIFT

V, P, N = SD_LIFT**2, 0.0114, 3100
POOL, STEP, LOOKS = 200000, 500, 200
lo = lambda c, n: np.log((c + .5) / (n - c + .5))

def draw(r, rho):
    d = np.sqrt(V) * r.standard_normal(POOL)
    z = rho * d / np.sqrt(V) + np.sqrt(1 - rho**2) * r.standard_normal(POOL)
    pb = 1 / (1 + np.exp(-(np.log(P / (1 - P)) + d)))
    return d, CLAIM_M(rho, z), pb

CLAIM_M = lambda rho, z: (rho * np.sqrt(V) * z, V * (1 - rho**2))

def posterior(x, se2, m, v):
    return norm.cdf((m / v + x / se2) / np.sqrt(1 / v + 1 / se2))

def fixed(rho, seed):
    r = np.random.default_rng(seed)
    d, (m1, v1), pb = draw(r, rho)
    a = r.binomial(N, P, POOL); b = r.binomial(N, pb)
    x = lo(b, N) - lo(a, N); se2 = 1/(a+.5) + 1/(N-a+.5) + 1/(b+.5) + 1/(N-b+.5)
    zc = np.abs(x / np.sqrt(se2)) > norm.ppf(.95)
    out = {"z-test": (x > 0) == (d > 0), "z-test called": zc, "z-test wrong": zc & ((x > 0) != (d > 0))}
    l1 = -.5 * np.log(v1 + se2) - .5 * (x - m1)**2 / (v1 + se2); l0 = -.5 * np.log(V + se2) - .5 * x**2 / (V + se2)
    p1, p0 = posterior(x, se2, m1, v1), posterior(x, se2, 0, V)
    for w, name in ((0.0, "history only"), (1.0, "full trust"), (0.8, "80% trust")):
        q = 1 / (1 + (1 - w) / w * np.exp(np.clip(l0 - l1, -500, 500))) if w > 0 else 0
        prob = q * p1 + (1 - q) * p0
        c = (prob > .95) | (prob < .05); right = (prob > .5) == (d > 0)
        out[name] = right; out[name + " called"] = c; out[name + " wrong"] = c & ~right
    return out

def sequential(rho, seed):
    r = np.random.default_rng(seed)
    d, (m1, v1), pb = draw(r, rho)
    a = np.zeros(POOL); b = np.zeros(POOL)
    res = {w: dict(done=np.zeros(POOL, bool), users=np.full(POOL, STEP * LOOKS, float), wrong=np.zeros(POOL, bool)) for w in (0.0, 1.0)}
    for i in range(1, LOOKS + 1):
        a += r.binomial(STEP, P, POOL); b += r.binomial(STEP, pb); n = STEP * i
        x = lo(b, n) - lo(a, n); se2 = 1/(a+.5) + 1/(n-a+.5) + 1/(b+.5) + 1/(n-b+.5)
        p1, p0 = posterior(x, se2, m1, v1), posterior(x, se2, 0, V)
        for w, o in res.items():
            prob = p1 if w == 1.0 else p0
            new = ~o["done"] & ((prob > .95) | (prob < .05))
            o["users"][new] = n; o["wrong"][new] = (prob[new] > .5) != (d[new] > 0); o["done"] |= new
    return res

grid = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)
print("Part 1: fixed traffic, 3,100 users per headline (picks / called / wrong per 200)")
f0 = fixed(0.0, 1)
print(f"  {'':12}{'z-test':>22}{'history only':>22}")
print(f"  {'':12}" + "".join(f"{f0[k].mean():9.1%}{f0[k + ' called'].mean():8.1%}{f0[k + ' wrong'].mean() * 200:6.1f}  " for k in ("z-test", "history only")))
print(f"  {'accuracy':>8}{'full trust':>30}{'80% trust':>28}")
for rho in grid:
    o = fixed(rho, 2)
    print(f"  {rho:8.1f}" + "".join(f"{o[k].mean():10.1%}{o[k + ' called'].mean():9.1%}{o[k + ' wrong'].mean() * 200:7.1f}   " for k in ("full trust", "80% trust")))

print("\nPart 2: sequential testing (users per headline / wrong per 200)")
base = sequential(0.0, 3)[0.0]
print(f"  history only: {base['users'].mean():,.0f} users, {base['wrong'].mean() * 200:.1f} wrong")
for rho in (0.2, 0.4, 0.6, 0.8):
    o = sequential(rho, 4)[1.0]
    print(f"  accuracy {rho:.1f}, full trust: {o['users'].mean():,.0f} users ({1 - o['users'].mean() / base['users'].mean():.1%} saved), {o['wrong'].mean() * 200:.1f} wrong")
