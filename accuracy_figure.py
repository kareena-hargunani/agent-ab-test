"""Figure for the README: picks and share of tests called, by the AI's true accuracy, at 3,100 users per headline.
Full trust, no alarm. One line has the claimed accuracy equal to the true accuracy; the other fixes the claim at 0.8.
Same simulation as capped.py, with 200,000 tests per point.  Usage: python3 accuracy_figure.py  (writes figures/picks_calls_by_accuracy.png)"""
import os
import numpy as np
from scipy.stats import norm
from common import SD_LIFT

V, P, N, POOL = SD_LIFT**2, 0.0114, 3100, 200_000
ACC = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]

def simulate(true, claimed, seed=1):
    r = np.random.default_rng(seed)                        # same seed: same tests for every accuracy
    d = np.sqrt(V) * r.standard_normal(POOL)
    z = true * d / np.sqrt(V) + np.sqrt(1 - true**2) * r.standard_normal(POOL)
    pb = 1 / (1 + np.exp(-(np.log(P / (1 - P)) + d)))
    a = r.binomial(N, P, POOL); b = r.binomial(N, pb)
    lo = lambda c: np.log((c + .5) / (N - c + .5))
    x = lo(b) - lo(a); se2 = 1/(a+.5) + 1/(N-a+.5) + 1/(b+.5) + 1/(N-b+.5)
    post = lambda m, v: norm.cdf((m / v + x / se2) / np.sqrt(1 / v + 1 / se2))
    p_ai = post(claimed * np.sqrt(V) * z, V * (1 - claimed**2)); p_hist = post(0, V)
    out = {}
    for name, p in (("ai", p_ai), ("hist", p_hist)):
        out[name] = ((p > .5) == (d > 0)).mean() * 100, ((p > .95) | (p < .05)).mean() * 100
    zf = np.abs(x / np.sqrt(se2)) > norm.ppf(.95)
    out["z"] = (((x > 0) == (d > 0)).mean() * 100, zf.mean() * 100)
    return out

if __name__ == "__main__":
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    matched = [simulate(t, t) for t in ACC]
    fixed = [simulate(t, 0.8) for t in ACC]
    hist, zt = matched[0]["hist"], matched[0]["z"]
    for t, m, f in zip(ACC, matched, fixed):
        print(f"{t:.1f}  claim=true picks {m['ai'][0]:.1f} called {m['ai'][1]:.1f} | claim 0.8 picks {f['ai'][0]:.1f} called {f['ai'][1]:.1f}")
    print("history only", [round(v, 1) for v in hist], "z-test", [round(v, 1) for v in zt])
    INK, MUTED, GRID, SURFACE = "#191919", "#666666", "#e6e6e6", "#ffffff"
    C1, C2 = "#257de0", "#f47230"
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.3), dpi=200, facecolor=SURFACE)
    for k, (ax, title) in enumerate(zip(axes, ("Share of correct picks (%)", "Share of tests called (%)"))):
        ax.set_facecolor(SURFACE)
        ax.plot(ACC, [m["ai"][k] for m in matched], color=C1, lw=2.2, marker="o", ms=4.5, mec=SURFACE, mew=1)
        ax.plot(ACC, [f["ai"][k] for f in fixed], color=C2, lw=2.2, marker="o", ms=4.5, mec=SURFACE, mew=1)
        ax.axhline(hist[k], color=MUTED, lw=1.2, ls=(0, (4, 3)))
        if k == 1: ax.axhline(zt[k], color=MUTED, lw=1.2, ls=(0, (1, 2)))
        ax.set_title(title, fontsize=11, color=INK, loc="left", pad=8)
        ax.set_xlabel("true accuracy of the AI (correlation with the true lift)", fontsize=9, color=MUTED)
        ax.set_xlim(-0.02, 0.98); ax.set_xticks(ACC)
        ax.tick_params(colors=MUTED, labelsize=9, length=0)
        for sp in ("top", "right"): ax.spines[sp].set_visible(False)
        ax.spines["left"].set_color(GRID); ax.spines["bottom"].set_color(GRID)
        ax.grid(axis="y", color=GRID, lw=0.8); ax.set_axisbelow(True)
    pk, cl = axes
    pk.set_ylim(70, 90); cl.set_ylim(20, 55)
    pk.text(0.98, hist[0] - 0.5, "history only and z-test", color=MUTED, fontsize=9, ha="right", va="top")
    cl.text(0.98, hist[1] - 0.8, "history only", color=MUTED, fontsize=9, ha="right", va="top")
    cl.text(0.98, zt[1] + 0.8, "z-test", color=MUTED, fontsize=9, ha="right", va="bottom")
    from matplotlib.lines import Line2D
    fig.legend([Line2D([], [], color=C1, lw=2.2, marker="o", ms=4.5), Line2D([], [], color=C2, lw=2.2, marker="o", ms=4.5)],
               ["full trust, claimed accuracy equal to true accuracy", "full trust, claimed accuracy fixed at 0.8"],
               loc="upper left", bbox_to_anchor=(0.01, 0.925), ncol=2, frameon=False, fontsize=9.5, labelcolor=INK, columnspacing=2.5)
    fig.suptitle("Full trust, no alarm, 3,100 users per headline: picks and calls by the AI's true accuracy", x=0.01, y=0.985, ha="left", fontsize=11.5, color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.88))
    os.makedirs("figures", exist_ok=True)
    fig.savefig("figures/picks_calls_by_accuracy.png", facecolor=SURFACE, bbox_inches="tight", pad_inches=0.15)
