"""Pilot: does a real LLM's preference track real lifts?
Test sets (see PILOT_PLAN.md): pilot = the original 50 dev tests; explore = 200 other dev tests; confirm = 200 held-out tests.
The held-out set is only sampled with --set confirm --confirm-holdout, once, after the prompt is chosen on the explore set.
Needs ANTHROPIC_API_KEY. Use --mock for a free dry run (random answers, saved as pilot_mock*.csv)."""
import argparse, csv, os, random, sys, threading
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import pandas as pd
from common import load_pairs, SD_LIFT

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="claude-haiku-5-5")
ap.add_argument("--set", choices=["pilot", "explore", "confirm"], default="pilot", dest="subset")
ap.add_argument("--confirm-holdout", action="store_true", help="required for --set confirm; the held-out tests are used once")
ap.add_argument("--workers", type=int, default=4, help="parallel API calls")
ap.add_argument("--tests", type=int, default=None, help="default 50 for pilot, 200 otherwise")
ap.add_argument("--calls", type=int, default=10, help="calls per headline order")
ap.add_argument("--mock", action="store_true")
ap.add_argument("--prompt", choices=["user", "forecast", "feed"], default="user")
ap.add_argument("--out", default="eda_out")
ap.add_argument("--score-only", action="store_true", help="score saved answers; no API calls")
args = ap.parse_args()

args.tests = args.tests or (50 if args.subset == "pilot" else 200)
p = load_pairs()
dev = p[p.split == "dev"].drop_duplicates("test")
if args.subset == "pilot":
    sample = dev.sample(args.tests, random_state=1)
elif args.subset == "explore":
    sample = dev[~dev.test.isin(dev.sample(50, random_state=1).test)].sample(args.tests, random_state=2)
else:
    if not args.confirm_holdout:
        sys.exit("The held-out tests can be used once. Choose the prompt on the explore set first, then add --confirm-holdout.")
    sample = p[p.split == "holdout"].drop_duplicates("test").sample(args.tests, random_state=3)
suffix = {"user": "", "forecast": "_forecast", "feed": "_feed"}[args.prompt] + {"pilot": "", "explore": "_explore", "confirm": "_confirm"}[args.subset]
out = os.path.join(args.out, f"pilot_{'mock' if args.mock else args.model}{suffix}.csv")
seen = set()
if os.path.exists(out):
    seen = {(r["test"], r["image"], r["order"], r["i"]) for r in csv.DictReader(open(out))}
if not (args.mock or args.score_only):
    import anthropic
    client = anthropic.Anthropic(max_retries=5)

QUESTIONS = {
    "user": ("You are browsing a news and stories website around 2014. Two headlines link to the same story.\n"
             "1: {first}\n2: {second}\nWhich would you click? Reply with only 1 or 2."),
    "forecast": ("A news and stories website ran an A/B test around 2014, showing two headlines for the same story "
                 "to randomly assigned readers.\n1: {first}\n2: {second}\n"
                 "Which headline got the higher click-through rate? Reply with only 1 or 2."),
    "feed": ("It is 2014 and you are scrolling through your social media feed on your phone, in no hurry and not looking "
             "for anything in particular. Two posts link to the same story, with different headlines.\n1: {first}\n2: {second}\n"
             "You can only tap one. Which do you tap? Reply with only 1 or 2."),
}

def ask(first, second):
    if args.mock:
        return random.choice("12")
    msg = client.messages.create(model=args.model, max_tokens=1000, messages=[{"role": "user", "content": QUESTIONS[args.prompt].format(first=first, second=second)}])
    return "".join(b.text for b in msg.content if b.type == "text").strip()[:1]

new_file = not os.path.exists(out)
jobs = [] if args.score_only else [(t, order, i) for t in sample.itertuples() for order in ("AB", "BA") for i in range(args.calls)
                                   if (str(t.test), str(t.image), order, str(i)) not in seen]
lock = threading.Lock()
with open(out, "a", newline="") as f:
    w = csv.DictWriter(f, ["test", "image", "order", "i", "chose_B"])
    if new_file: w.writeheader()
    def run(job):
        t, order, i = job
        try:
            ans = ask(t.A, t.B) if order == "AB" else ask(t.B, t.A)
        except Exception as e:
            print(f"call failed ({type(e).__name__}); rerun to resume", file=sys.stderr); return
        if ans not in ("1", "2"): return
        with lock:
            w.writerow(dict(test=t.test, image=t.image, order=order, i=i, chose_B=int((ans == "2") == (order == "AB")))); f.flush()
    with ThreadPoolExecutor(args.workers) as ex:
        list(ex.map(run, jobs))

r = pd.read_csv(out, dtype={"test": str, "image": str})
g = r.groupby(["test", "image"]).chose_B.agg(["sum", "size"]).reset_index()
g["s"] = np.log((g["sum"] + .5) / (g["size"] - g["sum"] + .5))
m = sample.astype({"test": str, "image": str}).merge(g, on=["test", "image"]).sort_values(["test", "image"]).reset_index(drop=True)
s, d = m.s.to_numpy(), m.d.to_numpy()
tau2 = SD_LIFT**2  # dev-set variance of true log-odds lift, from refit.py
def corr(ix):     # correlation with the TRUE lift: covariance / (sd of signal * sd of true lift)
    return np.cov(s[ix], d[ix])[0, 1] / (s[ix].std(ddof=1) * np.sqrt(tau2))
rng = np.random.default_rng(0); n = len(m)
boot = [corr(rng.integers(0, n, n)) for _ in range(4000)]
print(f"tests {n}; share choosing B {r.chose_B.mean():.2f}")
print(f"noise-corrected correlation {corr(np.arange(n)):.2f}  95% CI [{np.nanpercentile(boot,2.5):.2f}, {np.nanpercentile(boot,97.5):.2f}]")
lean = np.sign(m["sum"] / m["size"] - .5).to_numpy()
print(f"answers {len(r)}; picked the observed winner {(lean == np.sign(d))[lean != 0].sum()} of {(lean != 0).sum()}")
