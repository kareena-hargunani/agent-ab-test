# Pilot plan

**Purpose:** decide whether any prompt earns trust as a prior for a real model, and fix the decision rule before seeing results.

## Design
- **Prompts (three, fixed in advance):**
  - `user`: "Which would you click?" on a news site
  - `forecast`: "Which headline got the higher click-through rate?"
  - `feed`: a reader scrolling a social media feed in 2014, tapping one of two posts
- **Test sets:**
  - `explore`: 200 development tests that no prompt has been run on
  - `confirm`: 200 held-out tests, used once
- **Calls:** 10 per headline order per test. Model: Claude Haiku 5.5.
- **Precision:** the 95% interval narrows with the square root of the number of tests. I expect about ±0.17 at 200 tests.

## Procedure
1. Run all three prompts on `explore`. Report all three results, whatever they show.
2. If all three correlations are at or below 0, stop. Do not run `confirm`. Report a null result (see below).
3. Otherwise, choose the prompt with the highest noise-corrected correlation and run only that prompt on `confirm`, once.

## Decision rule (set before running)
- **If the lower bound of the `confirm` interval is above 0:** use that lower bound, rounded down to the nearest 0.05, as the claimed accuracy for the real model, with 80% trust and the alarm on.
- **Otherwise:** the claimed accuracy for the real model is 0, so the analysis uses history only.
- **Null result:** report plainly that no prompt was shown to be informative, give all three estimates and intervals, and do not add further prompts to look for one that works.
- **A negative correlation is not flipped,** even in the `confirm` set.

## Commands
```bash
# Explore: three prompts on 200 development tests
python3 pilot.py --set explore --prompt user --out results
python3 pilot.py --set explore --prompt forecast --out results
python3 pilot.py --set explore --prompt feed --out results

# Confirm: the chosen prompt, once, on the held-out tests
python3 pilot.py --set confirm --confirm-holdout --prompt <chosen> --out results
```
Needs `ANTHROPIC_API_KEY` in your environment. Runs resume if interrupted. Each run makes about 4,000 calls, using 4 parallel workers. My rough estimate at Haiku prices is a few cents per run, but check your usage page.
