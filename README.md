# Bad-Prior Alarm for AI-Informed A/B Tests

[![tests](https://github.com/kareena-hargunani/agent-ab-test/actions/workflows/tests.yml/badge.svg)](https://github.com/kareena-hargunani/agent-ab-test/actions/workflows/tests.yml)

A simulation study of using AI predictions as the starting belief in an A/B test, and of how to tell when that AI is less accurate than assumed.

## Motivation

A/B tests are traditionally analyzed with frequentist tests, which use only the data from the test itself. That makes small effects expensive to confirm. At the baseline click rate in the Upworthy data (1.14%), detecting a 10% relative lift with 80% power at a two-sided 5% level takes about 143,000 users per variant, and a 20% lift about 37,000. The sample size per variant is calculated using the following formula:

```
n = (z[1-a/2] + z[1-b])^2 * [p1(1-p1) + p2(1-p2)] / (p2 - p1)^2
```

where p1 is the baseline rate, p2 is the rate after the lift, and z[1-a/2] = 1.96 and z[1-b] = 0.84 for a two-sided 5% test with 80% power. For a 10% lift, p2 = 1.254%, so n = 7.85 × 0.02365 / 0.00114² ≈ 143,000. Solved the other way, the median test in the data has 3,100 users per variant, enough to detect a rise from 1.14% to only about 2.0%, close to an 80% relative lift.

Empirical Bayes can reduce the data needed. It estimates a prior from a company's past experiments and combines it with the test's results. A strong prior that is wrong biases the result, though, and platforms are cautious about it: several default to flat or near-flat priors ([arXiv overview](https://arxiv.org/pdf/2608.12949)) and offer informed priors as an advanced option to use with care ([Statsig](https://www.statsig.com/perspectives/informed-bayesian-ab-testing)).

Concretely, with a Normal(m, v) prior for the true lift and an observed lift x with sampling variance s², Bayes' rule gives a normal posterior:

```
posterior variance = 1 / (1/v + 1/s²)
posterior mean     = posterior variance × (m/v + x/s²)
```

The posterior mean is an average of the prior mean m and the observed lift x, weighted by their precisions, 1/v and 1/s². A prior with variance v is worth as much as a test with sampling variance v. At the baseline rate, the history-only prior (v = 0.377²) is worth about 1,250 users per headline, and a prior from an AI with accuracy 0.8, whose variance is 0.377² × (1 − 0.8²), about 3,500. See full formulas under Methodology, Posterior, picks and calls.

AI could supply a sharper prior for each test. AI agents can simulate how users respond to a variant, which could screen treatments before live traffic is spent ([Hut & Masoero, 2026](https://cdn.amazon.science/d8/f7/0669d70a48ca903756a75cafad92/agentlabcolmdeanonymized-camera-readyv2-camera-ready-1.pdf)), or a model can forecast directly which variant wins. The same paper proposes an extension: treat the simulation as an informative prior, combine it with early real data to speed go/no-go decisions, and so lower the accuracy needed for practical value. This project tests this. An accurate prediction helps a test reach a call sooner. An inaccurate one makes the test confidently wrong, and a confident wrong prior does the most damage when the sample is small. This project does not take an AI's accuracy as given. It asks how accurate the AI must be for the prior to pay off, and how quickly we can tell that its accuracy has fallen below what was assumed.

**Possible applications.** A team running many experiments could use the AI prior while monitoring it across completed tests, and fall back to a history-only prior once the evidence turns against it.

## Summary

I built a simulation of Bayesian A/B tests with an alarm that monitors the AI across completed tests, to measure how quickly it detects an AI that is less accurate than claimed, and whether monitoring beats simply trusting the AI less. 

**Data:** headline A/B tests from the Upworthy Research Archive. Upworthy was a U.S. media publisher that tested headlines and images for every article it published, measuring how often readers clicked each version. The archive, released by Cornell researchers ([Matias et al., 2021](https://www.nature.com/articles/s41597-021-00934-7)), covers January 2013 to April 2015 and records clicks and impressions per headline, with no data on individual readers. I use 1,996 tests (8,921 headline variants) from the exploratory sample, after dropping tests flagged as randomization risks.

**Terms.** *History only* is a prior built from past tests, with no AI. *Accuracy* is the correlation between the AI's prediction and the true lift, where 0 is a random guess. *True accuracy* is the accuracy the AI actually has: a true accuracy of 0.4 means its predictions have a correlation of 0.4 with the true lift. *Claimed accuracy* is the accuracy the analysis assumes when it builds the AI prior: a claimed accuracy of 0.4 means the prior is built as if the AI's predictions had a correlation of 0.4 with the true lift. *Synthetic predictor* is a prediction I generate in the simulation, with an accuracy I choose, to behave like an AI with that accuracy. Real AI predictions are used only in the pilot. *Trust* is the weight put on the AI prior against the history-only prior. *Alarm* is a monitor that watches the AI across completed tests and switches later tests to history only.


**Validation:** synthetic predictors with a chosen accuracy, so detection speed and error rates can be measured against the truth. The latest 20% of tests are held out from the log-odds fit, and a sample of 200 of them was used once, for the final test of the real-AI pilot.

**Results**
- At 3,100 users per headline, history only (and a standard z-test) picks the better headline 81.9% of the time. Full trust in an AI whose true accuracy matches the claimed 0.8 raises that to 85.6%. Full trust in an AI that claims 0.8 but has a true accuracy of 0 lowers it to 72.8%. Formulas are under Methodology, Posterior, picks and calls.
- 80% trust plus the alarm keeps most of the gain (84.9%) and almost all the protection (81.7%).
- When its true accuracy matches its claim, an AI needs an accuracy of about 0.6 or more to raise the share of correct picks by more than 1.5 percentage points (from 81.9% to over 83.4%) or to save more than 4% of users. Below 0.5 the gain in correct picks is about 1 percentage point or less.
- A test needs about 8,300 users per headline to detect a true lift of 0.377 log odds (one standard deviation of the true lifts) with 80% power at a two-sided 5% level, so at 3,100 most tests cannot reach a call. The formula is under Results, Traffic needed.
- If the AI's accuracy drops from 0.8 to 0 partway through, the alarm rings a median of 11 tests later regardless of how long its accuracy had been 0.8, and wrong calls fall from 5.8 to 1.2 per 200 tests.
- A pilot with a real model (Claude Haiku 5.5) on 200 development tests gave correlations of 0.11, 0.12 and 0.06 with the true lift for three ways of asking the question. Each 95% interval includes 0. The forecast prompt, run once on 200 held-out tests, gave 0.44 (95% CI 0.24 to 0.64). By the decision rule fixed in advance, the claimed accuracy for this model is 0.20, the interval's lower bound rounded down to the nearest 0.05.

**Conclusion:** partial trust limits the damage in each test, and monitoring limits how long the damage lasts. The case depends on the AI being able to reach high accuracy: at a claimed 0.6 there is little to gain, and the real model tested supports a claimed accuracy of only 0.2, where trusting it adds under 0.5 percentage points of correct picks and saves under 1% of users.

## Methodology

### Data and Lift Estimation
1. Drop tests flagged or dated as randomization risks (June 25, 2013 to January 10, 2014)
2. Compare only headlines that share a test and an image
3. Define lift as the difference in log odds of a click between two headlines, adding 0.5 to each count so that arms with zero clicks stay finite
4. Estimate the spread of *true* lifts by maximum likelihood, separating it from sampling noise (standard deviation about 0.377)

### Priors
| Prior | Definition |
|---|---|
| History only | Normal(0, 0.377²) |
| AI | Normal(ρ × 0.377 × z, 0.377² × (1 − ρ²)), where ρ is claimed accuracy and z is the AI's signal |
| Partial trust | Mixture: weight w on the AI prior and 1 − w on history only, the same w for every test. Full trust is w = 1 and history only is w = 0. Formula under Posterior, picks and calls |

### Posterior, picks and calls
Let x be the observed lift (log odds of B minus log odds of A) and s² its sampling variance, where c is clicks and n is impressions for each headline:

```
s² = 1/(c_A + 0.5) + 1/(n_A - c_A + 0.5) + 1/(c_B + 0.5) + 1/(n_B - c_B + 0.5)
```

Each prior is a normal distribution with mean m and variance v. With ρ the claimed accuracy and z the AI's signal for this test:

| Prior | m | v |
|---|---|---|
| AI | ρ × 0.377 × z | 0.377² × (1 − ρ²) |
| History only | 0 | 0.377² |

For one prior, P(B is better) is the posterior probability that the true lift is above 0. P_AI is this probability computed with the AI prior's m and v, and P_history with the history-only prior's:

```
posterior variance   σ² = 1 / (1/v + 1/s²)
posterior mean       μ  = σ² × (m/v + x/s²)
P(B is better)          = Φ(μ / σ)
```

Φ is the standard normal cumulative distribution function.

- **Pick:** headline B if P(B is better) > 0.5, otherwise A. For a single prior this is the same as μ > 0. *Picks* is the share of tests where the pick matches the sign of the true lift.
- **Call:** a winner is called when P(B is better) is above 0.95 or below 0.05.
- **Partial trust:** the prior is w × (AI prior) + (1 − w) × (history-only prior). After seeing x, each component's weight is updated by how well it predicted x:
  ```
  q = w × L_AI / (w × L_AI + (1 − w) × L_history)
  P(B is better) = q × P_AI + (1 − q) × P_history
  ```
  L is the density of x under each prior, Normal(m, v + s²), and P_AI and P_history are P(B is better) computed with each prior alone, using the formulas above. P is the mixture's P(B is better). w is fixed in advance; q is recomputed for every test, so an AI whose signal fits the data poorly loses weight within that test.
- **z-test:** picks B if x > 0 and calls a winner when |x / s| > 1.645.

Why the picks differ: with history only, m = 0, so μ = x × 0.377² / (0.377² + s²) always has the sign of x, and history only picks the same headline as the z-test. With the AI prior, μ is pulled toward m = ρ × 0.377 × z, and at 3,100 users the prior carries roughly half the weight. When the AI's true accuracy matches its claim of 0.8, the pull more often points the right way and picks rise to 85.6%. When the true accuracy is 0, the pull is just as strong but unrelated to the truth, and picks fall to 72.8%.

![Posterior for the true lift in one test under history only, AI only and 80% trust](figures/partial_trust.png)

The figure shows one test at 3,100 users per headline. The AI has a claimed accuracy of 0.8 and predicts a lift of +0.30. Each curve is the posterior for the true lift under one prior, and the green curve is the 80% trust mixture. When the observed lift is +0.30, the data fit the AI prior, the updated weight q rises from the starting weight w = 0.80 to 0.87, and P(B is better) is 0.952, just above the 0.95 cutoff, so B is called the winner. When the observed lift is -0.25, the data fit the AI prior less well, q falls to 0.61, and P(B is better) is 0.44, between P_history (0.19) and P_AI (0.60). The test picks A, but no winner is called because P(B is better) is neither greater than 0.95 nor less than 0.05. 

### Alarm
- After each completed test, compute the log Bayes factor of the AI prior against history only
- Accumulate the evidence against the AI in a cumulative sum tally with a floor of zero
- Once the tally crosses the alarm line h, later tests use history only
- The line is set by simulation so that an AI whose true accuracy matches its claimed accuracy is flagged in only 5% of runs of 200 tests (h = 5.61 at a claimed accuracy of 0.8).

```
log BF_t = log L_AI - log L_history
S_t      = max(0, S_(t-1) - log BF_t)
```

L is the density of the observed lift x under each prior, Normal(m, v + s²), with m and v from the Priors table. A positive log BF_t means the AI prior predicted x better than history only, and a negative one means it predicted worse. The tally S_t starts at 0.

Treating the two tests in the figure above as consecutive tests (claimed accuracy 0.8, so the alarm line is 5.61):
- **Test 1 (observed lift +0.30):** L_AI = 1.21 and L_history = 0.71, so log BF = +0.53 and S = max(0, 0 − 0.53) = 0. The AI prior predicted better, and the tally has no credit to bank.
- **Test 2 (observed lift −0.25):** L_AI = 0.30 and L_history = 0.76, so log BF = −0.94 and S = max(0, 0 -(-0.94)) = 0.94. The AI prior predicted worse, and the tally rises.

### Validation
Each choice below answers one question about the method.

| Choice | Why |
|---|---|
| Synthetic predictors with a true accuracy equal to, below or opposite to the claimed accuracy | The true accuracy of a real AI is unknown, so I set it. A tally above the alarm line h means the AI looks worse than its claimed accuracy. A tally below h means there is no evidence that it is worse. |
| Streams of 200 tests run one after another | The alarm watches the AI across completed tests, so it needs a sequence. 200 tests is also the window for the 5% false-alarm rate that sets the alarm line |
| Fixed traffic of 3,100 users per headline | 3,100 is the median in the data. Every test gets the same amount of data, so the policies can be compared on the share of correct picks |
| Sequential testing: stop at 95% certainty or 100,000 users per headline | Shows what a better prior saves in practice, as fewer users per test. The 100,000 cap keeps a test that never reaches 95% from running forever |
| Frequentist z-test baseline, fixed traffic only | The z-test is the standard analysis, so it shows what the Bayesian policies add. It calls a winner at one-sided p < .05 in either direction, which is the same two-sided 10% as the Bayesian 95% rule. |
| Metrics: share of correct picks, share of tests reaching 95% certainty, wrong calls per 200 tests, users per headline | Picks measure every test's decision, including tests with no call. Tests reaching 95% measure how often a conclusion is possible. Wrong calls measure the cost of confident errors. Users per headline measure how many users are needed to make a call or at the 100,000 cap. |

## Results

### Fixed traffic
The AI claims 0.8. *Picks* is how often the favored headline is truly better. *Called* is the share of tests reaching 95% certainty. *Wrong* is wrong calls per 200 tests.

| Policy | True accuracy 0.8: picks | called | wrong | True accuracy 0: picks | called | wrong |
|---|---|---|---|---|---|---|
| Frequentist z-test | 81.9% | 36.5% | 1.9 | 81.9% | 36.5% | 1.9 |
| History only | 81.9% | 28.0% | 0.8 | 81.9% | 28.0% | 0.8 |
| Full trust | 85.6% | 41.6% | 0.9 | 72.8% | 29.5% | 5.7 |
| 80% trust | 85.0% | 37.6% | 0.7 | 78.9% | 27.8% | 1.6 |
| 50% trust | 84.1% | 33.7% | 0.6 | 80.9% | 27.7% | 1.0 |
| Full trust + alarm | 85.5% | 41.3% | 0.9 | 81.3% | 28.1% | 1.2 |
| 80% trust + alarm | 84.9% | 37.4% | 0.7 | 81.7% | 28.0% | 0.9 |

The same comparison when the AI claims 0.6:

| Policy | True accuracy 0.6: picks | called | wrong | True accuracy 0: picks | called | wrong |
|---|---|---|---|---|---|---|
| Frequentist z-test | 81.9% | 36.5% | 1.9 | 81.9% | 36.5% | 1.9 |
| History only | 81.9% | 28.0% | 0.8 | 81.9% | 28.0% | 0.8 |
| Full trust | 83.2% | 33.3% | 0.8 | 79.5% | 26.3% | 1.4 |
| 80% trust | 83.1% | 32.0% | 0.8 | 80.7% | 27.1% | 1.0 |
| 50% trust | 82.7% | 30.3% | 0.8 | 81.4% | 27.5% | 0.9 |
| Full trust + alarm | 83.2% | 33.2% | 0.8 | 81.6% | 27.8% | 0.9 |
| 80% trust + alarm | 83.0% | 31.9% | 0.8 | 81.7% | 27.9% | 0.9 |

The z-test picks the same share of winners as history only. It calls more tests (36.5% vs 28.0%) and makes more wrong calls (1.9 vs 0.8), because shrinking toward zero raises the bar for calling a winner. An AI with true accuracy 0.8 under full trust beats it on all three measures (85.6%, 41.6%, 0.9). When the AI claims 0.6 and its true accuracy is 0.6 (second table), full trust makes fewer wrong calls than the z-test (0.8 vs 1.9) but also calls fewer tests (33.3% vs 36.5%). The simulated lifts come from the same distribution as the history prior, which favors the Bayesian rows.

The same comparison when the AI claims 0.2, the claimed accuracy the pilot supports (alarm line 3.22):

| Policy | True accuracy 0.2: picks | called | wrong | True accuracy 0: picks | called | wrong |
|---|---|---|---|---|---|---|
| Frequentist z-test | 81.9% | 36.5% | 1.9 | 81.9% | 36.5% | 1.9 |
| History only | 81.9% | 28.0% | 0.8 | 81.9% | 28.0% | 0.8 |
| Full trust | 82.0% | 28.3% | 0.8 | 81.7% | 27.6% | 0.8 |
| 80% trust | 81.9% | 28.2% | 0.8 | 81.7% | 27.7% | 0.8 |
| 50% trust | 81.9% | 28.1% | 0.8 | 81.8% | 27.8% | 0.8 |
| Full trust + alarm | 82.0% | 28.3% | 0.8 | 81.8% | 27.7% | 0.8 |
| 80% trust + alarm | 81.9% | 28.2% | 0.8 | 81.8% | 27.8% | 0.8 |

At a claimed 0.2 the AI prior is close to the history-only prior, so a wrong claim does little damage (at most 0.2 percentage points of correct picks when the true accuracy is 0), and there is little to gain.

When the true accuracy is 0, the median alarm comes at test 11 for an AI that claims 0.8 and at test 26 for one that claims 0.6. A smaller overstatement takes much longer to detect: for an AI with a claimed accuracy of 0.6, one whose true accuracy is 0.4 is flagged at a median of test 143. That delay costs little, because even a true accuracy of 0.6 raises the share of correct picks by only 1.3 percentage points. At a claimed 0.2 the alarm is nearly idle: for an AI whose true accuracy is 0 the median alarm is test 150, for one at the claimed 0.2 it is above 200, and even an AI at -0.4 is flagged only at test 46. The alarm earns its place when the claim is high.

### Sequential testing
When tests can run until they are confident, the value of an accurate prior shows up mainly as saved users.

| Policy | True accuracy 0.8: users per headline | wrong per 200 | True accuracy 0: users per headline | wrong per 200 |
|---|---|---|---|---|
| History only | 18,017 | 5.9 | 18,017 | 5.9 |
| Full trust | 16,367 | 5.5 | 15,335 | 22.9 |
| 80% trust | 17,148 | 5.0 | 17,106 | 9.7 |
| 80% trust + alarm | 17,164 | 5.1 | 17,972 | 6.1 |

### How accurate must the AI be?
Here the AI's true accuracy equals its claimed accuracy at every level shown. No alarm, full trust. Fixed traffic is 3,100 users per headline, and sequential testing uses the earlier rules. *Picks* is the share of tests where the favored headline is truly better.

| Accuracy | Picks | Gain over history only (percentage points) | Called | Wrong per 200 | Users saved, sequential |
|---|---|---|---|---|---|
| z-test | 81.9% | | 36.9% | 1.9 | |
| History only | 81.9% | | 28.1% | 0.9 | |
| 0.2 | 82.2% | +0.3 | 28.7% | 0.8 | 0.7% |
| 0.4 | 82.6% | +0.7 | 30.2% | 0.8 | 1.9% |
| 0.6 | 83.5% | +1.6 | 33.5% | 0.8 | 4.2% |
| 0.8 | 85.7% | +3.8 | 41.8% | 0.9 | 9.3% |

Below an accuracy of about 0.5, trusting the AI raises the share of correct picks by about 1 percentage point or less and saves under 2% of users. Matching the z-test's call rate takes an accuracy of about 0.7 (36.7%), with half its wrong calls. For comparison, the pilot's best prompt had a correlation of 0.44 (0.24 to 0.64) on 200 held-out tests, and its lower bound of 0.24 supports a claimed accuracy of 0.2. This run uses 200,000 simulated tests, so figures differ from the tables above by up to about 0.3 percentage points of simulation error.

![Share of correct picks and share of tests called, by the AI's true accuracy](figures/picks_calls_by_accuracy.png)

### Traffic needed (power)
Click rate 1.14%, two-sided 5% test, 80% power. One standard deviation of the true lifts is 0.377 log odds. The variance of the observed lift is 1 / (n p₁(1 − p₁)) + 1 / (n p₂(1 − p₂)). Its square root is the standard error that the z-test divides by, about 0.24 at 3,100 users per headline.

- *Users per headline:* users shown each of the two headlines.
- *Smallest lift detected:* the smallest true lift, in log odds, that the test detects with 80% power at that traffic.
- *Relative lift:* the same lift as a share of the 1.14% baseline click rate, (p₂ − p₁) / p₁.
- *Tests called:* the share of tests where the two-sided 5% test finds a winner, averaged over true lifts drawn as in the data, which include tests with almost no true difference.

| Users per headline | Smallest lift detected (log odds) | Relative lift | Tests called, true lifts as in the data |
|---|---|---|---|
| 1,000 | 0.98 | 162% | 14% |
| 3,100 | 0.59 | 79% | 29% |
| 10,000 | 0.35 | 41% | 51% |
| 30,000 | 0.21 | 22% | 69% |
| 100,000 | 0.11 | 12% | 83% |

Detecting a lift of 0.2 takes about 31,700 users per headline, 0.377 (one standard deviation of the true lifts) about 8,300, and 0.6 about 3,000. The z-test in the fixed-traffic table uses a looser cutoff (one-sided p < .05 in either direction, equal to a two-sided 10% test) to match the 95% threshold of the Bayesian rows, so it calls more tests (36.5% at 3,100) than the 29% here.

```
n = (z[1-a/2] + z[1-b])² × [1/(p1(1-p1)) + 1/(p2(1-p2))] / d²
p2 = 1 / (1 + exp(-(log(p1/(1-p1)) + d)))
```

With z[1-a/2] = 1.96 and z[1-b] = 0.84. For d = 0.377 and p1 = 1.14%, p2 = 1.65%, so n = 7.85 × (88.7 + 61.5) / 0.377² ≈ 8,300. At 3,100 users per headline the standard error is √((88.7 + 61.5) / 3,100) ≈ 0.22, so the expected z for a lift of 0.377 is 0.377 / 0.22 ≈ 1.7. That is below 1.96, and the power is about 40%.

### An AI whose accuracy drops partway through
**Scenario.** A team has used an AI to predict which headline will win, and for months its accuracy has matched the claimed 0.8. Then the vendor updates the model, or someone changes the prompt. The AI still returns confident predictions, but they are now no better than a coin flip. No one knows, and every new test starts from a confident, wrong prior.

**How it is detected.** After each completed test, the alarm compares how well the AI prior and the history-only prior explained the result. While the AI is as accurate as claimed, the AI prior explains results better than history only, and the tally stays at zero. After the update the history-only prior explains results better more often than the AI prior, so the tally climbs until it crosses the alarm line.

**What happens next.** Later tests use the history-only prior, which caps the damage. The simulation stops at the switch. How a team investigates and decides whether to bring the AI back is left as an extension.

**Simulation.** The AI claims 0.8 and is that accurate for the first 100 tests. Then its true accuracy drops at once, and I count the next 200 tests. 3,100 users per headline.

| Policy | Drops to 0.0: picks | wrong per 200 | Drops to 0.4: picks | wrong per 200 |
|---|---|---|---|---|
| History only | 82.3% | 1.0 | 82.3% | 1.0 |
| Full trust | 73.2% | 5.8 | 79.2% | 3.6 |
| 80% trust | 79.6% | 1.8 | 82.1% | 1.5 |
| Full trust + alarm | 81.8% | 1.2 | 81.8% | 1.4 |
| 80% trust + alarm | 82.2% | 1.0 | 82.3% | 1.0 |

The alarm rings at a median of 11 tests after a drop to 0.0 and 27 tests after a drop to 0.4. The same medians come out when the AI is at 0.8 for only 25 tests before the drop, so a long run at the claimed accuracy does not delay the alarm. The cumulative sum tally sits at its floor of zero while the AI is as accurate as claimed, so it stores no credit. Alarms before the drop were 2.5% in the 100-test case, within the 5% budget for 200 tests, and those streams had already switched to history only. Within 50 tests of a drop to 0.0, 97% are caught, and for a drop to 0.4, 75%.

### Noisier measurements (AI-feature sensitivity)
AI features can add variance that a click count does not have, for example because the same user can get different outputs. I scale the sampling variance of each test by a factor k, with the analyst correctly accounting for it. The AI claims 0.8 and each test has 3,100 users per headline. At k = 1 these are the fixed-traffic numbers.

| Noise factor k | z-test: picks / wrong | History only: called | Full trust, true accuracy 0.8: picks / called | Full trust, true accuracy 0: picks / wrong | 80% trust + alarm, true accuracy 0: picks / wrong | Median alarm test |
|---|---|---|---|---|---|---|
| 1 | 81.9% / 1.9 | 28.0% | 85.6% / 41.6% | 72.8% / 5.7 | 81.7% / 0.9 | 11 |
| 1.5 | 78.9% / 2.5 | 18.1% | 84.2% / 36.4% | 67.8% / 8.1 | 78.5% / 0.9 | 14 |
| 2 | 76.4% / 2.8 | 12.3% | 83.2% / 33.6% | 64.3% / 10.0 | 76.0% / 0.8 | 17 |
| 3 | 73.1% / 3.3 | 6.3% | 82.1% / 30.1% | 60.2% / 12.6 | 72.3% / 0.6 | 22 |

With more noise, an AI with true accuracy 0.8 is worth more (the gap in correct picks over history only grows from 3.7 to 9.0 percentage points) and one with true accuracy 0 does more damage under full trust (wrong calls rise from 5.7 to 12.6). The alarm still limits the damage but takes longer to ring, from test 11 to test 22. This is a simulation of the variance argument, not data from a real AI feature. The factor k is assumed known and the same for every test. Real AI-feature variance would have to be estimated, and a wrong estimate would distort the calls.

### Pilot with a real model
I asked Claude Haiku 5.5 about 200 development tests, 10 times in each headline order, with three prompts fixed in advance in `PILOT_PLAN.md`: "Which would you click?", "Which got the higher click-through rate?" (forecast), and a social-feed scenario ("Which do you tap?").

| Prompt | Noise-corrected correlation (95% CI) | Picked observed winner | Answers |
|---|---|---|---|
| Which would you click? | 0.11 (-0.04, 0.27) | 101 of 189 | 3,995 |
| Which got the higher click-through rate? | 0.12 (-0.08, 0.32) | 111 of 192 | 3,716 |
| Social-feed scenario | 0.06 (-0.13, 0.25) | 106 of 195 | 4,000 |

All three intervals include 0, so no prompt shows a signal on these tests. The best of three is biased upward, and 0.11 and 0.12 are not distinguishable. The forecast prompt was chosen to run once on 200 held-out tests, as `PILOT_PLAN.md` sets out:

| Prompt | Noise-corrected correlation (95% CI) | Picked observed winner | Answers |
|---|---|---|---|
| Which got the higher click-through rate? | 0.44 (0.24, 0.64) | 104 of 197 | 3,771 |

The interval is above 0, so the decision rule sets the claimed accuracy for this model at 0.20: the lower bound, 0.24, rounded down to the nearest 0.05, used with 80% trust and the alarm on. At an accuracy of 0.2 the break-even table shows a gain of under 0.5 percentage points of correct picks and under 1% of users saved, so the real model is only minimally useful.

Cautions on reading the held-out result:
- **The two sets disagree.** The same prompt scored 0.12 (-0.08, 0.32) on the development tests and 0.44 (0.24, 0.64) on the held-out tests, and the intervals barely overlap. I cannot say whether the difference is chance, a shift in the later tests, or a real difference between the two sets. Treat 0.44 as an upper estimate. The claimed accuracy of 0.20 is deliberately lower.
- **The correction depends on 0.377.** The noise-corrected correlation divides by the spread of true lifts fit on development tests. The held-out tests have larger sampling variance (mean s² 0.135 against 0.083), and their implied spread of true lifts is about 0.41, which gives a correlation of 0.40. The raw correlation with the observed lift is 0.30, and 0.23 without the largest 5% of observed lifts.
- **Some answers are missing.** An answer is dropped when the reply is not "1" or "2" or the call fails: 284 of 4,000 on the development forecast run and 229 of 4,000 on the held-out run, balanced across headline orders.
- **Extra checks on the held-out answers.** The model was called on the held-out tests once, but I then computed the diagnostics above on the same saved answers. They did not change the decision.

## Key Design Decisions

**Why log odds, not percentage points?**
Click rates fell between 2013 and 2015, and absolute lifts fell with them. A relative measure keeps a change in the baseline from looking like a change in the effect.

**Why monitor across tests, not within one?**
One test carries little information about the AI's accuracy. With an AI that claims 0.6 but has a true accuracy of 0, only 9.5% of single tests favor history over the AI by a likelihood ratio of at least 3 to 1 (`capped.py` prints this).

**Why set the alarm line by simulation?**
The cumulative sum tally picks out the worst recent stretch, so it cannot be read directly as the probability that the AI is less accurate than claimed. Simulating an AI whose true accuracy matches its claim gives a line with a known false-alarm rate under the model's assumptions.

**Why a cumulative sum tally with a floor at zero?**
Without the floor, a long run of tests where the AI matches its claim would bank evidence in its favor and delay the alarm after a drop. With it, detection time after a drop does not depend on how long the AI matched its claim.

**Why partial trust *and* an alarm?**
They address different problems. Partial trust reduces the harm in each test before anything is known about the AI. The alarm stops the harm from continuing.

## Known Limitations

1. **Synthetic predictors**: the simulation tables and charts use generated predictions with a chosen true accuracy and claimed accuracy, not the real model's answers. A real model's errors may be less random than the generated ones, so the alarm could behave differently with it. The real model is used only in the pilot, to estimate its accuracy. I have not built or tested the step that turns the real model's answers (the share of "B" answers out of about 20) into the standardized signal z that the prior uses, and the alarm was never run on the real model's answers.
2. **Shape of true lifts**: the simulations assume a normal distribution. A two-part distribution (about 22% of pairs with essentially no difference) fit the data better.
3. **Known spread**: the standard deviation of true lifts is estimated but treated as exact.
4. **Sequential tests**: with concurrent experiments, more decisions would be exposed to a prior from an AI less accurate than claimed before the alarm.
5. **Abrupt change only**: accuracy drops at once at a single point. A gradual decline, or a drop that reverses, is not simulated.
6. **No recovery or team response**: once the alarm rings, the AI is not reinstated. How a team finds what changed and decides whether to bring the AI back, for example by running it in shadow mode (it keeps predicting, but its predictions are not used as a prior until its accuracy is confirmed), is left as an extension.
7. **False-alarm rate**: 5% is a choice, not derived from the cost of missed and false alarms.
8. **Pilot size and design**: 400 tests in total (200 development, 200 held-out), so the intervals are wide. Only Claude Haiku 5.5 is tested, other models may have different accuracy. The model compares two headlines side by side, unlike a reader who sees one. About 6% of answers to the forecast prompt are missing because the reply was not "1" or "2", spread across tests.
9. **Training data**: the model may have seen these headlines or results.
10. **Low power at fixed traffic**: at 3,100 users per headline, only 28% to 42% of tests reach a call, depending on the policy. This is not directly comparable to the usual 80% power target, which is power at one chosen true lift. Here the call rate is averaged over all true lifts, including the roughly 22% of pairs with almost no difference, so it stays below 80% even at 100,000 users per headline (83% for a two-sided 5% z-test). The wrong-call counts therefore cover only the minority of tests that reach a call (picks cover all tests), and the sequential tests cover the longer-running case.
11. **Baseline click rate**: the 1.14% baseline used in the simulations comes from all tests, including the held-out period. On development tests alone it is 1.18%.

## Setup

```bash
pip install -r requirements.txt
pip install -r requirements-dev.txt   # only to run the tests
```

Download `upworthy-archive-exploratory-packages-03.12.2020.csv` from the [Upworthy Research Archive](https://osf.io/jd64p/) into the project folder. The archive is described in Matias et al. (2021), [*Scientific Data*](https://www.nature.com/articles/s41597-021-00934-7).

## Usage

```bash
# Prepare the data (run these first)
python3 ingest.py --packages upworthy-archive-exploratory-packages-03.12.2020.csv --out eda_out
python3 refit.py

# Main results
python3 capped.py      # fixed traffic and detection speed
python3 compare.py     # sequential testing
python3 drift.py       # AI that degrades partway through
python3 breakeven.py   # accuracy needed for an AI prior to pay off
python3 power.py       # traffic needed for 80% power
python3 noisy.py       # sensitivity to noisier measurements
python3 partial_trust_figure.py   # figure of the partial-trust posterior (needs matplotlib)
python3 accuracy_figure.py        # figure of picks and calls by true accuracy (needs matplotlib)

# Score the saved pilot answers (no API key needed)
python3 pilot.py --score-only --set explore --prompt user --out results
python3 pilot.py --score-only --set explore --prompt forecast --out results
python3 pilot.py --score-only --set explore --prompt feed --out results
python3 pilot.py --score-only --set confirm --confirm-holdout --prompt forecast --out results

# List the worst and best calls on the held-out tests
python3 examples.py

# Run the tests (no data file needed)
pytest

# Run a prompt on the 200 development tests (see PILOT_PLAN.md)
python3 pilot.py --set explore --prompt feed --out results
```

New model calls need `ANTHROPIC_API_KEY` set in your environment.

## Testing

```bash
pip install -r requirements-dev.txt
pytest
```

The 30 tests run in seconds, need no data file or API key, and run on Python 3.11 and 3.12 through GitHub Actions on every push.

- **Alarm math:** the posterior is checked against numerical integration, alarm times against hand-computed cases, the tally's floor at zero, and the false-alarm rate of the alarm line.
- **README numbers:** the alarm lines (3.22, 5.36, 5.61) and the traffic needed for 80% power (about 8,300 users per headline) are pinned, so the README cannot drift from the code.
- **Data preparation:** lift and variance formulas, the date holdout and pair construction, on small synthetic CSVs.
- **Not tested:** how good the model's answers are. CI makes no API calls, and the pilot answers are saved CSVs in `results/`.

## Project Structure

```
agent-ab-test/
├── ingest.py        # Data cleaning
├── describe.py      # True lift size by year (development tests)
├── common.py        # Headline pairs, date holdout, shared constant
├── refit.py         # Distribution of true log-odds lifts
├── compare.py       # Alarm vs. partial trust, sequential testing
├── capped.py        # Alarm vs. partial trust, fixed traffic, detection speed
├── drift.py         # AI that degrades partway through
├── breakeven.py     # Accuracy needed for an AI prior to pay off
├── power.py         # Power analysis
├── noisy.py         # Sensitivity to noisier measurements
├── partial_trust_figure.py   # Partial-trust figure
├── accuracy_figure.py        # Picks and calls by true accuracy figure
├── figures/         # Figures used in this README
├── pilot.py         # Real-model pilot
├── PILOT_PLAN.md    # Pilot design and decision rule
├── examples.py      # Worst and best pilot calls on the held-out tests
├── results/         # Saved pilot answers
├── eda_out/         # Generated data and output (not committed)
├── tests/           # Formula checks, alarm behavior, README numbers (run by CI on every push)
├── pytest.ini
├── .github/workflows/tests.yml   # CI: compile every script, run the tests
├── requirements.txt
├── requirements-dev.txt          # adds pytest
└── README.md
```
