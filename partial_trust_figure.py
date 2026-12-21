"""Figure for the README: how partial trust (w = 0.8) combines the AI prior and the history-only prior for one test.
Parameters are the project's: SD of true lifts 0.377, claimed accuracy 0.8, 3,100 users per headline, baseline click rate 1.14%.
Usage: python3 partial_trust_figure.py   (writes figures/partial_trust.png)"""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import norm
from common import SD_LIFT

V, P, N = SD_LIFT**2, 0.0114, 3100
RHO, W, SIGNAL = 0.8, 0.8, 1.0        # claimed accuracy, trust weight, the AI's signal z for this test (one SD above average)
S2 = 2 / (N * P * (1 - P))            # sampling variance of one test's observed lift
m0, v0 = 0.0, V                       # history-only prior
m1, v1 = RHO * np.sqrt(V) * SIGNAL, V * (1 - RHO**2)   # AI prior

def posterior(m, v, x):
    var = 1 / (1 / v + 1 / S2)
    return var * (m / v + x / S2), var

def analyse(x):
    (mu0, var0), (mu1, var1) = posterior(m0, v0, x), posterior(m1, v1, x)
    l0, l1 = norm.pdf(x, m0, np.sqrt(v0 + S2)), norm.pdf(x, m1, np.sqrt(v1 + S2))
    q = W * l1 / (W * l1 + (1 - W) * l0)             # weight on the AI prior after seeing x
    p_mix = q * (1 - norm.cdf(0, mu1, np.sqrt(var1))) + (1 - q) * (1 - norm.cdf(0, mu0, np.sqrt(var0)))
    return dict(mu0=mu0, sd0=np.sqrt(var0), mu1=mu1, sd1=np.sqrt(var1), q=q, p_mix=p_mix,
                p0=1 - norm.cdf(0, mu0, np.sqrt(var0)), p1=1 - norm.cdf(0, mu1, np.sqrt(var1)))

if __name__ == "__main__":
    from matplotlib.lines import Line2D
    INK, MUTED, GRID, SURFACE = "#191919", "#666666", "#e6e6e6", "#ffffff"
    C_HIST, C_AI, C_MIX = "#257de0", "#f47230", "#00b894"     # validated categorical slots 1-3
    grid = np.linspace(-0.9, 1.0, 600)
    cases = [("The AI's signal and the data agree", 0.30), ("The AI's signal and the data disagree", -0.25)]
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.3), sharey=True, dpi=200, facecolor=SURFACE)
    for ax, (title, x) in zip(axes, cases):
        a = analyse(x)
        d0 = norm.pdf(grid, a["mu0"], a["sd0"]); d1 = norm.pdf(grid, a["mu1"], a["sd1"])
        dm = a["q"] * d1 + (1 - a["q"]) * d0
        ax.set_facecolor(SURFACE)
        ax.axvline(0, color=MUTED, lw=1, ls=(0, (4, 3)), zorder=1)
        ax.plot(grid, d0, color=C_HIST, lw=2, zorder=2)
        ax.plot(grid, d1, color=C_AI, lw=2, zorder=2)
        ax.plot(grid, dm, color=C_MIX, lw=2.6, zorder=3)
        ax.plot([x], [0], marker="v", ms=9, color=INK, clip_on=False, zorder=4, mec=SURFACE, mew=1.5)
        ax.text(0.0, 3.05, " B better \u2192", ha="left", va="top", fontsize=8.5, color=MUTED)
        ax.text(0.0, 3.05, "\u2190 A better ", ha="right", va="top", fontsize=8.5, color=MUTED)
        ax.set_title(f"{title} (observed lift {x:+.2f}, marked \u25bc)", fontsize=10.5, color=INK, loc="left", pad=8)
        ax.set_xlim(grid[0], grid[-1]); ax.set_ylim(0, 3.15)
        ax.set_xlabel("true lift (log odds of a click, B minus A)", fontsize=9, color=MUTED, labelpad=6)
        ax.tick_params(colors=MUTED, labelsize=9, length=0)
        for sp in ("top", "right", "left"): ax.spines[sp].set_visible(False)
        ax.spines["bottom"].set_color(GRID)
        ax.set_yticks([])
        ax.text(0.0, -0.30,
                f"Updated weight on the AI prior after this test:  q = {a['q']:.2f}\n"
                f"P(B is better):  P_history = {a['p0']:.2f}  |  P_AI = {a['p1']:.2f}  |  P (80% trust) = {a['p_mix']:.2f}",
                transform=ax.transAxes, ha="left", va="top", fontsize=8.6, color=INK, linespacing=1.6)
    handles = [Line2D([], [], color=C_HIST, lw=2.2), Line2D([], [], color=C_AI, lw=2.2), Line2D([], [], color=C_MIX, lw=2.8)]
    fig.legend(handles, ["history only", "AI only", "80% trust: mixture of the two"], loc="upper left", bbox_to_anchor=(0.01, 0.925),
               ncol=3, frameon=False, fontsize=9.5, labelcolor=INK, handlelength=2.2, columnspacing=2.2)
    fig.suptitle("Posterior for the true lift in one test, by prior (claimed accuracy 0.8; the AI predicts a lift of +0.30)",
                 x=0.01, ha="left", fontsize=11.5, color=INK, y=0.985)
    fig.tight_layout(rect=(0, 0.0, 1, 0.89))
    os.makedirs("figures", exist_ok=True)
    fig.savefig("figures/partial_trust.png", facecolor=SURFACE, bbox_inches="tight", pad_inches=0.15)
    for title, x in cases:
        a = analyse(x); print(title, x, {k: round(float(v), 3) for k, v in a.items()})
