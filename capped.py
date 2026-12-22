"""Accuracy check: every test gets 3,100 users per arm (real median). Streams of 200 tests, simulated AI.
pick = share of tests where the favored headline is truly better (forced choice at 3,100 users).
called = share reaching 95% certainty; wrong = wrong calls per 200 tests among those.
Frequentist baseline: z-test on this test's data only, called when one-sided p < .05 in either direction."""
import numpy as np
from scipy.stats import norm
from common import SD_LIFT

V, P, N = SD_LIFT**2, 0.0114, 3100
POOL, STREAMS, T = 40000, 4000, 200

def prob_positive(m, v, x, se2):
    """P(true lift > 0) when the prior is Normal(m, v) and the observed lift x has noise variance se2."""
    return norm.cdf((m / v + x / se2) / np.sqrt(1 / v + 1 / se2))

def pool(true, claimed, weights, seed):
    """Simulate POOL tests; return, per trust weight, users, wrong, and the log Bayes factor (agent vs history)."""
    r = np.random.default_rng(seed)
    d = np.sqrt(V) * r.standard_normal(POOL)
    z = true * d / np.sqrt(V) + np.sqrt(1 - true**2) * r.standard_normal(POOL)
    m1, v1 = claimed * np.sqrt(V) * z, V * (1 - claimed**2)
    pb = 1 / (1 + np.exp(-(np.log(P / (1 - P)) + d)))
    a = r.binomial(N, P, POOL); b = r.binomial(N, pb)
    lo = lambda c: np.log((c + .5) / (N - c + .5))
    x = lo(b) - lo(a); se2 = 1/(a+.5) + 1/(N-a+.5) + 1/(b+.5) + 1/(N-b+.5)
    logn = lambda m, v: -.5 * np.log(v) - .5 * (x - m)**2 / v
    l1, l0 = logn(m1, v1 + se2), logn(0, V + se2)
    p1, p0 = prob_positive(m1, v1, x, se2), prob_positive(0, V, x, se2)
    out = {}
    for w in weights:
        q = 1 / (1 + (1 - w) / w * np.exp(np.clip(l0 - l1, -500, 500))) if w > 0 else 0
        prob = q * p1 + (1 - q) * p0
        called = (prob > .95) | (prob < .05); right = (prob > .5) == (d > 0)
        out[w] = dict(pick=right, called=called, wrong=called & ~right, lbf=l1 - l0)
    zf = x / np.sqrt(se2)
    out["freq"] = dict(pick=(x > 0) == (d > 0), called=np.abs(zf) > norm.ppf(.95),
                       wrong=(np.abs(zf) > norm.ppf(.95)) & ((x > 0) != (d > 0)))
    return out

def alarms(lbf, h):
    """lbf: streams x tests log Bayes factors (AI vs history). Returns the first test index at which each
    stream's tally exceeds h (the number of tests if it never does)."""
    n_streams, n_tests = lbf.shape
    s = np.zeros(n_streams); at = np.full(n_streams, n_tests)
    for t in range(n_tests):
        s = np.maximum(0, s - lbf[:, t])
        at[(s > h) & (at == n_tests)] = t
    return at

def alarm_line(lbf, level=.05, iters=30):
    """Smallest h (by bisection) at which a truthful AI's streams ring the alarm in at most `level` of cases."""
    lo, hi = 0.0, 50.0
    for _ in range(iters):
        h = (lo + hi) / 2
        lo, hi = (h, hi) if np.mean(alarms(lbf, h) < lbf.shape[1]) > level else (lo, h)
    return hi

if __name__ == "__main__":
    for claimed in (0.2, 0.6, 0.8):
        W = (1.0, 0.8, 0.5, 0.0)
        ix = np.random.default_rng(9).integers(0, POOL, (STREAMS, T))
        good = pool(claimed, claimed, W, 1)
        hi = alarm_line(good[1.0]["lbf"][ix])
        print(f"\n=== agent claims {claimed} (alarm line {hi:.2f}) ===")
        for true in (claimed, 0.4, 0.0, -0.4):
            if true > claimed: continue
            o = good if true == claimed else pool(true, claimed, W, 1)
            print(f"\ntrue accuracy {true}\n  {'policy':20}{'pick':>8}{'called':>9}{'wrong/200':>11}{'median alarm':>14}")
            def show(name, pick, called, wrong, med=""):
                print(f"  {name:20}{pick.mean():8.1%}{called.mean():9.1%}{wrong.sum(1).mean():11.1f}{med:>14}")
            print(f"  one test favors history by at least 3 to 1: {np.mean(o[1.0]['lbf'] <= -np.log(3)):.1%}")
            show("frequentist z-test", *(o["freq"][k][ix] for k in ("pick", "called", "wrong")))
            for w, name in ((0.0, "history only"), (1.0, "full trust"), (0.8, "fixed 80% trust"), (0.5, "fixed 50% trust")):
                show(name, *(o[w][k][ix] for k in ("pick", "called", "wrong")))
            for w in (1.0, 0.8):
                at = alarms(o[w]["lbf"][ix], hi)
                after = np.arange(T)[None, :] > at[:, None]
                med = np.median(np.where(at < T, at + 1, T + 1))
                show(f"{int(w*100)}% + alarm", *(np.where(after, o[0.0][k][ix], o[w][k][ix]) for k in ("pick", "called", "wrong")),
                     med=f">{T}" if med > T else f"{med:.0f}")
