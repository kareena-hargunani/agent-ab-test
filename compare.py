"""Step 2: does an alarm beat fixed partial trust? Streams of 200 tests, pretend agent, normal lift prior.
Each test looks every 500 users/arm (max 100,000) and stops at P(B>A) > .95 or < .05."""
import numpy as np
from scipy.stats import norm
from common import SD_LIFT

V, P, STEP, LOOKS = SD_LIFT**2, 0.0114, 500, 200
POOL, STREAMS, T = 40000, 4000, 200

def pool(true, claimed, weights, seed):
    """Simulate POOL tests; return, per trust weight, users, wrong, and the log Bayes factor (agent vs history)."""
    r = np.random.default_rng(seed)
    d = np.sqrt(V) * r.standard_normal(POOL)
    z = true * d / np.sqrt(V) + np.sqrt(1 - true**2) * r.standard_normal(POOL)
    m1, v1 = claimed * np.sqrt(V) * z, V * (1 - claimed**2)
    pb = 1 / (1 + np.exp(-(np.log(P / (1 - P)) + d)))
    a = np.zeros(POOL); b = np.zeros(POOL)
    out = {w: dict(done=np.zeros(POOL, bool), users=np.full(POOL, STEP * LOOKS), wrong=np.zeros(POOL, bool),
                   lbf=np.zeros(POOL)) for w in weights}
    logn = lambda x, m, v: -.5 * np.log(v) - .5 * (x - m)**2 / v
    for i in range(1, LOOKS + 1):
        a += r.binomial(STEP, P, POOL); b += r.binomial(STEP, pb); n = STEP * i
        lo = lambda c: np.log((c + .5) / (n - c + .5))
        x = lo(b) - lo(a); se2 = 1/(a+.5) + 1/(n-a+.5) + 1/(b+.5) + 1/(n-b+.5)
        l1, l0 = logn(x, m1, v1 + se2), logn(x, 0, V + se2)
        post = lambda m, v: norm.cdf((m / v + x / se2) / np.sqrt(1 / v + 1 / se2))
        p1, p0 = post(m1, v1), post(0, V)
        for w, o in out.items():
            q = 1 / (1 + (1 - w) / w * np.exp(np.clip(l0 - l1, -500, 500))) if w > 0 else 0
            prob = q * p1 + (1 - q) * p0
            live = ~o["done"]
            o["lbf"][live] = (l1 - l0)[live]
            new = live & ((prob > .95) | (prob < .05))
            o["users"][new] = n; o["wrong"][new] = (prob[new] > .5) != (d[new] > 0); o["done"] |= new
    return out

def alarms(lbf, h):                    # first test index at which the alarm rings (T if never)
    s = np.zeros(STREAMS); at = np.full(STREAMS, T)
    for t in range(T):
        s = np.maximum(0, s - lbf[:, t])
        at[(s > h) & (at == T)] = t
    return at

for claimed in (0.6, 0.8):
    W = (1.0, 0.8, 0.5, 0.0)
    ix = np.random.default_rng(9).integers(0, POOL, (STREAMS, T))
    good = pool(claimed, claimed, W, 1)
    lo, hi = 0.0, 50.0
    for _ in range(30):
        h = (lo + hi) / 2
        lo, hi = (h, hi) if np.mean(alarms(good[1.0]["lbf"][ix], h) < T) > .05 else (lo, h)
    print(f"\n=== agent claims {claimed} (alarm line {hi:.2f}) ===")
    for true in (claimed, 0.4, 0.0, -0.38):
        o = good if true == claimed else pool(true, claimed, W, 1)
        print(f"\ntrue accuracy {true}")
        print(f"  {'policy':24}{'wrong per 200 tests':>20}{'mean users/arm':>16}{'alarmed':>9}")
        def show(name, wrong, users, rang=""):
            print(f"  {name:24}{wrong:20.1f}{users:16.0f}{rang:>9}")
        for w, name in ((0.0, "history only"), (1.0, "full trust"), (0.8, "fixed 80% trust"), (0.5, "fixed 50% trust")):
            show(name, o[w]["wrong"][ix].sum(1).mean(), o[w]["users"][ix].mean())
        for w in (1.0, 0.8):
            at = alarms(o[w]["lbf"][ix], hi)
            after = np.arange(T)[None, :] > at[:, None]      # switch to history only after the alarm
            pick = lambda k: np.where(after, o[0.0][k][ix], o[w][k][ix])
            show(f"{int(w*100)}% trust + alarm", pick("wrong").sum(1).mean(), pick("users").mean(), f"{np.mean(at < T):.0%}")
