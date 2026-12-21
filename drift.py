"""Step 3: a good AI degrades partway through. Does the alarm catch it, and does a long good record delay detection?
Fixed traffic (3,100 users/arm), agent claims 0.8, true accuracy 0.8 until test C, then 'after' (0.0 or 0.4) for 200 more tests.
Alarm line is the same as in capped.py (5% false alarms within 200 tests for an agent that stays good).
Wrong calls and picks are counted over the 200 tests after the change only.
Also reports how well the tally locates the change: first test after it last sat at zero, minus the true change point."""
import numpy as np
from scipy.stats import norm
from common import SD_LIFT

V, P, N = SD_LIFT**2, 0.0114, 3100
POOL, STREAMS, AFTER, CLAIM = 40000, 4000, 200, 0.8

def pool(true, seed):
    r = np.random.default_rng(seed)
    d = np.sqrt(V) * r.standard_normal(POOL)
    z = true * d / np.sqrt(V) + np.sqrt(1 - true**2) * r.standard_normal(POOL)
    m1, v1 = CLAIM * np.sqrt(V) * z, V * (1 - CLAIM**2)
    pb = 1 / (1 + np.exp(-(np.log(P / (1 - P)) + d)))
    a = r.binomial(N, P, POOL); b = r.binomial(N, pb)
    lo = lambda c: np.log((c + .5) / (N - c + .5))
    x = lo(b) - lo(a); se2 = 1/(a+.5) + 1/(N-a+.5) + 1/(b+.5) + 1/(N-b+.5)
    logn = lambda m, v: -.5 * np.log(v) - .5 * (x - m)**2 / v
    l1, l0 = logn(m1, v1 + se2), logn(0, V + se2)
    post = lambda m, v: norm.cdf((m / v + x / se2) / np.sqrt(1 / v + 1 / se2))
    p1, p0 = post(m1, v1), post(0, V)
    out = {"lbf": l1 - l0}
    for w in (0.0, 0.8, 1.0):
        q = 1 / (1 + (1 - w) / w * np.exp(np.clip(l0 - l1, -500, 500))) if w > 0 else 0
        prob = q * p1 + (1 - q) * p0
        called = (prob > .95) | (prob < .05); right = (prob > .5) == (d > 0)
        out[w] = dict(pick=right, called=called, wrong=called & ~right)
    return out

def alarms(lbf, h, T):
    """Returns the test at which the alarm rings (T if never) and the first test after the tally last sat at zero."""
    s = np.zeros(lbf.shape[0]); at = np.full(lbf.shape[0], T); last0 = np.zeros(lbf.shape[0], int)
    for t in range(T):
        s = np.maximum(0, s - lbf[:, t])
        last0 = np.where((s == 0) & (at == T), t + 1, last0)
        at[(s > h) & (at == T)] = t
    return at, last0

good = pool(CLAIM, 1)
ix0 = np.random.default_rng(9).integers(0, POOL, (STREAMS, 200))
lo, hi = 0.0, 50.0
for _ in range(30):
    h = (lo + hi) / 2
    lo, hi = (h, hi) if np.mean(alarms(good["lbf"][ix0], h, 200)[0] < 200) > .05 else (lo, h)
H = hi
print(f"alarm line {H:.2f}")

for after in (0.0, 0.4):
    bad = pool(after, 2)
    for C in (25, 100):
        T = C + AFTER
        ix = np.random.default_rng(10).integers(0, POOL, (STREAMS, T))
        pre = np.arange(T)[None, :] < C
        g = lambda k, w=None: (good[k][ix] if w is None else good[w][k][ix])
        b = lambda k, w=None: (bad[k][ix] if w is None else bad[w][k][ix])
        mix = lambda k, w: np.where(pre, g(k, w), b(k, w))
        lbf = np.where(pre, g("lbf"), b("lbf"))
        print(f"\n=== AI is 0.8 for {C} tests, then true accuracy {after} for {AFTER} tests ===")
        print(f"  {'policy (tests after the change)':34}{'picks':>8}{'wrong calls':>13}")
        post = ~pre
        def show(name, pick, wrong):
            print(f"  {name:34}{pick[:, C:].mean():8.1%}{wrong[:, C:].sum(1).mean():13.1f}")
        for w, name in ((0.0, "history only"), (1.0, "full trust"), (0.8, "80% trust")):
            show(name, mix("pick", w), mix("wrong", w))
        at, last0 = alarms(lbf, H, T); aft = np.arange(T)[None, :] > at[:, None]
        for w, name in ((1.0, "full trust + alarm"), (0.8, "80% trust + alarm")):
            show(name, np.where(aft, mix("pick", 0.0), mix("pick", w)), np.where(aft, mix("wrong", 0.0), mix("wrong", w)))
        false = at < C; caught = (at >= C) & (at < T); delay = at[caught] - C + 1
        print(f"  alarm before the change (false): {false.mean():.1%}")
        print(f"  alarm within 200 tests after the change: {caught.mean():.1%}  (median {np.median(delay):.0f} tests after, "
              f"within 25: {np.mean((at >= C) & (at < C + 25)):.0%}, within 50: {np.mean((at >= C) & (at < C + 50)):.0%}, within 100: {np.mean((at >= C) & (at < C + 100)):.0%})")
        ok = (at >= C) & (at < T); err = last0[ok] - C
        print(f"  estimated change point minus true: median {np.median(err):.0f}, middle 80% {np.percentile(err, 10):.0f} to {np.percentile(err, 90):.0f}")
