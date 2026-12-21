"""Power analysis: how much traffic does a headline test need? Log-odds lift d, baseline click rate 1.14%.
Headline A has the baseline rate p1; headline B has odds p1/(1-p1) * exp(d), as in the simulations.
Variance of the observed lift: 1/(n p1 (1-p1)) + 1/(n p2 (1-p2)). Two-sided 5% test (cutoff 1.96), 80% power.
Last block: expected share of tests called by this test when true lifts ~ Normal(0, 0.377^2).
capped.py's z-test row uses the looser cutoff 1.645, to match the Bayesian 95% threshold, so its call rate is higher."""
import numpy as np
from scipy.stats import norm
from scipy.integrate import quad
from scipy.optimize import brentq
from common import SD_LIFT

P, ZA, ZB = 0.0114, norm.ppf(.975), norm.ppf(.8)
rate_b = lambda d: 1 / (1 + np.exp(-(np.log(P / (1 - P)) + d)))
se2 = lambda n, d: (1 / (P * (1 - P)) + 1 / (rate_b(d) * (1 - rate_b(d)))) / n
mde = lambda n: brentq(lambda d: d - (ZA + ZB) * np.sqrt(se2(n, d)), 1e-6, 5)

print("Smallest lift detected with 80% power")
print(f"{'users/arm':>10}{'lift (log odds)':>17}{'rate of B':>11}{'relative lift':>15}")
for n in (1000, 3100, 10000, 30000, 100000):
    d = mde(n)
    print(f"{n:10,}{d:17.2f}{rate_b(d):11.2%}{rate_b(d) / P - 1:15.0%}")

print("\nUsers per arm for 80% power")
for d in (0.2, SD_LIFT, 0.6):
    print(f"  lift {d:.3f}: {(ZA + ZB)**2 * se2(1, d) / d**2:,.0f}")

print("\nExpected share of tests called by this test, true lifts ~ Normal(0, 0.377^2)")
for n in (1000, 3100, 10000, 30000, 100000):
    def pw(d):
        s = np.sqrt(se2(n, d))
        return norm.cdf(-ZA + abs(d) / s) + norm.cdf(-ZA - abs(d) / s)
    print(f"  {n:7,}: {quad(lambda d: pw(d) * norm.pdf(d, 0, SD_LIFT), -3, 3, limit=200)[0]:.1%}")
