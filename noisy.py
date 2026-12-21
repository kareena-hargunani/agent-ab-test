"""AI-feature sensitivity: what if each test's measurement is noisier than a plain click count?
Noise multiplier k scales the sampling variance (e.g. non-deterministic AI output). The analyst knows k (honest variance),
so the observed lift gets extra noise of variance (k-1)*se2 and the variance used in the posterior is k*se2.
3,100 users per arm, streams of 200 tests, agent claims 0.8. Alarm line recalibrated at each k (5% false alarms for a good AI)."""
import numpy as np
from scipy.stats import norm
from common import SD_LIFT

V, P, N = SD_LIFT**2, 0.0114, 3100
POOL, STREAMS, T, CLAIM = 40000, 4000, 200, 0.8

def pool(true, k, seed):
    r = np.random.default_rng(seed)
    d = np.sqrt(V) * r.standard_normal(POOL)
    z = true * d / np.sqrt(V) + np.sqrt(1 - true**2) * r.standard_normal(POOL)
    m1, v1 = CLAIM * np.sqrt(V) * z, V * (1 - CLAIM**2)
    pb = 1 / (1 + np.exp(-(np.log(P / (1 - P)) + d)))
    a = r.binomial(N, P, POOL); b = r.binomial(N, pb)
    lo = lambda c: np.log((c + .5) / (N - c + .5))
    se2 = 1/(a+.5) + 1/(N-a+.5) + 1/(b+.5) + 1/(N-b+.5)
    x = lo(b) - lo(a) + np.sqrt((k - 1) * se2) * r.standard_normal(POOL); se2 = k * se2
    logn = lambda m, v: -.5 * np.log(v) - .5 * (x - m)**2 / v
    l1, l0 = logn(m1, v1 + se2), logn(0, V + se2)
    post = lambda m, v: norm.cdf((m / v + x / se2) / np.sqrt(1 / v + 1 / se2))
    p1, p0 = post(m1, v1), post(0, V)
    zf = x / np.sqrt(se2); zc = np.abs(zf) > norm.ppf(.95)
    out = {"z-test": dict(pick=(x > 0) == (d > 0), called=zc, wrong=zc & ((x > 0) != (d > 0))), "lbf": l1 - l0}
    for w, name in ((0.0, "history only"), (1.0, "full trust"), (0.8, "80% trust")):
        q = 1 / (1 + (1 - w) / w * np.exp(np.clip(l0 - l1, -500, 500))) if w > 0 else 0
        prob = q * p1 + (1 - q) * p0
        called = (prob > .95) | (prob < .05); right = (prob > .5) == (d > 0)
        out[name] = dict(pick=right, called=called, wrong=called & ~right)
    return out

def alarms(lbf, h):
    s = np.zeros(STREAMS); at = np.full(STREAMS, T)
    for t in range(T):
        s = np.maximum(0, s - lbf[:, t])
        at[(s > h) & (at == T)] = t
    return at

ix = np.random.default_rng(9).integers(0, POOL, (STREAMS, T))
for k in (1, 1.5, 2, 3):
    good = pool(CLAIM, k, 1); bad = pool(0.0, k, 1)
    lo, hi = 0.0, 50.0
    for _ in range(30):
        h = (lo + hi) / 2
        lo, hi = (h, hi) if np.mean(alarms(good["lbf"][ix], h) < T) > .05 else (lo, h)
    print(f"\n=== noise x{k} (alarm line {hi:.2f}) ===")
    print(f"  {'':18}{'good AI (0.8)':^26}{'random AI':^26}\n  {'policy':18}{'pick':>8}{'called':>9}{'wrong':>8}{'pick':>10}{'called':>9}{'wrong':>8}")
    for name in ("z-test", "history only", "full trust", "80% trust"):
        row = ""
        for o in (good, bad):
            row += "".join(f"{o[name][c][ix].mean() if c != 'wrong' else o[name][c][ix].sum(1).mean():{'8.1%' if c != 'wrong' else '8.1f'}}" if False else
                           (f"{o[name]['pick'][ix].mean():10.1%}" if c == 'pick' else f"{o[name]['called'][ix].mean():9.1%}" if c == 'called' else f"{o[name]['wrong'][ix].sum(1).mean():8.1f}") for c in ("pick", "called", "wrong"))
        print(f"  {name:18}{row}")
    at = alarms(bad["lbf"][ix], hi); after = np.arange(T)[None, :] > at[:, None]
    f = lambda c: np.where(after, bad["history only"][c][ix], bad["80% trust"][c][ix])
    med = np.median(np.where(at < T, at + 1, T + 1))
    print(f"  {'80% + alarm':18}{'':26}{f('pick').mean():10.1%}{f('called').mean():9.1%}{f('wrong').sum(1).mean():8.1f}   median alarm test {med:.0f}")
