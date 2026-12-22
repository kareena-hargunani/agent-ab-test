"""capped.py: posterior, simulated tests, the alarm tally, and the alarm line.

The first three groups check the math against closed forms or hand-worked cases.
The last group pins the README's alarm lines to the code that produced them."""
import numpy as np
import pytest
from scipy.integrate import quad
from scipy.stats import norm

import capped
from common import SD_LIFT

V = SD_LIFT ** 2


# ---- posterior: P(true lift > 0 | prior, observed lift) -----------------------------------------------------------

def test_posterior_matches_numerical_integration():
    m, v, x, se2 = 0.1, 0.05, 0.3, 0.06
    unnorm = lambda t: norm.pdf(t, m, np.sqrt(v)) * norm.pdf(x, t, np.sqrt(se2))
    expected = quad(unnorm, 0, np.inf)[0] / quad(unnorm, -np.inf, np.inf)[0]
    assert capped.prob_positive(m, v, x, se2) == pytest.approx(expected, abs=1e-6)


def test_posterior_is_antisymmetric_around_zero():
    m, v, x, se2 = 0.2, 0.08, 0.15, 0.05
    assert capped.prob_positive(-m, v, -x, se2) == pytest.approx(1 - capped.prob_positive(m, v, x, se2))


def test_posterior_with_no_information_in_the_data_returns_the_prior():
    m, v = 0.2, 0.08
    assert capped.prob_positive(m, v, 5.0, 1e12) == pytest.approx(norm.cdf(m / np.sqrt(v)), abs=1e-6)


def test_posterior_with_exact_data_follows_the_data():
    assert capped.prob_positive(0, V, 0.4, 1e-12) == pytest.approx(1.0)
    assert capped.prob_positive(0, V, -0.4, 1e-12) == pytest.approx(0.0)


# ---- alarm tally: S_t = max(0, S_{t-1} - log BF_t); rings when S_t > h ---------------------------------------------

def test_alarm_never_rings_when_ai_always_wins():
    assert (capped.alarms(np.full((3, 50), 1.0), h=0.1) == 50).all()


def test_alarm_ring_time_when_history_always_wins():
    lbf = np.full((2, 20), -1.0)                     # tally is 1, 2, 3, 4 ... after tests 0, 1, 2, 3 ...
    assert (capped.alarms(lbf, h=2.5) == 2).all()    # first tally above 2.5 is 3, after test index 2
    assert (capped.alarms(lbf, h=3.0) == 3).all()    # strictly greater: a tally of exactly 3 does not ring


def test_tally_cannot_go_below_zero():
    """One big AI win must not bank credit: the tally floors at 0, so history evidence starts from zero afterwards."""
    lbf = np.array([[5.0, -1, -1, -1, -1, -1]])
    assert capped.alarms(lbf, h=2.5)[0] == 3         # without the floor the tally would stay negative and never ring


def test_streams_are_scored_independently():
    lbf = np.array([[-1.0] * 5, [1.0] * 5, [-2.0] * 5])
    assert list(capped.alarms(lbf, h=1.5)) == [1, 5, 0]


# ---- simulated tests -----------------------------------------------------------------------------------------------

@pytest.fixture(scope="module")
def sims():
    W = (1.0, 0.8, 0.5, 0.0)
    return {k: capped.pool(true, claimed, W, seed=1) for k, (true, claimed) in
            {"truthful": (0.8, 0.8), "useless": (0.0, 0.8), "claim0": (0.0, 0.0), "useless_c6": (0.0, 0.6)}.items()}


def test_pool_is_reproducible():
    a = capped.pool(0.4, 0.8, (1.0, 0.0), seed=3)
    b = capped.pool(0.4, 0.8, (1.0, 0.0), seed=3)
    assert np.array_equal(a[1.0]["lbf"], b[1.0]["lbf"])


def test_wrong_calls_are_a_subset_of_calls(sims):
    for out in sims.values():
        for o in out.values():
            assert not (o["wrong"] & ~o["called"]).any()


def test_truthful_ai_has_positive_expected_log_bayes_factor(sims):
    assert sims["truthful"][1.0]["lbf"].mean() > 0.2


def test_useless_ai_has_negative_expected_log_bayes_factor(sims):
    assert sims["useless"][1.0]["lbf"].mean() < -0.2


def test_ai_that_claims_zero_accuracy_is_the_history_prior(sims):
    """claimed = 0 gives the AI prior Normal(0, V), the same as history only: no evidence either way, same calls."""
    o = sims["claim0"]
    assert np.allclose(o[1.0]["lbf"], 0)
    assert np.array_equal(o[1.0]["called"], o[0.0]["called"])
    assert np.array_equal(o[1.0]["pick"], o[0.0]["pick"])


def test_history_only_does_not_depend_on_the_claimed_accuracy(sims):
    for k in ("called", "pick", "wrong"):
        assert np.array_equal(sims["useless"][0.0][k], sims["useless_c6"][0.0][k])


def test_trusting_a_truthful_ai_beats_history_only(sims):
    o = sims["truthful"]
    assert o[1.0]["pick"].mean() > o[0.0]["pick"].mean() + 0.01


def test_trusting_a_useless_ai_is_worse_than_history_only(sims):
    o = sims["useless"]
    assert o[1.0]["pick"].mean() < o[0.0]["pick"].mean() - 0.03


# ---- alarm line: bisection so a truthful AI rings the alarm in at most 5% of streams -------------------------------

def make_streams(true, claimed, n_streams=1000, n_tests=100):
    lbf = capped.pool(true, claimed, (1.0,), seed=1)[1.0]["lbf"]
    return lbf[np.random.default_rng(9).integers(0, capped.POOL, (n_streams, n_tests))]


def test_alarm_line_holds_the_false_alarm_rate_at_the_target():
    streams = make_streams(0.8, 0.8)
    h = capped.alarm_line(streams)
    rate = lambda line: np.mean(capped.alarms(streams, line) < streams.shape[1])
    assert rate(h) <= 0.05
    assert rate(h - 1e-3) > 0.05                     # and the line is as low as it can be


def test_stricter_target_gives_a_higher_line():
    streams = make_streams(0.8, 0.8)
    assert capped.alarm_line(streams, level=0.01) > capped.alarm_line(streams, level=0.10)


def test_useless_ai_rings_far_more_often_than_a_truthful_one():
    h = capped.alarm_line(make_streams(0.8, 0.8))
    bad = make_streams(0.0, 0.8)
    assert np.mean(capped.alarms(bad, h) < bad.shape[1]) > 0.9


@pytest.mark.parametrize("claimed, h_readme", [(0.2, 3.22), (0.6, 5.36), (0.8, 5.61)])
def test_alarm_lines_match_the_readme(claimed, h_readme):
    """Same seeds and sizes as the script (4,000 streams of 200 tests). Tolerance covers numpy RNG differences."""
    good = capped.pool(claimed, claimed, (1.0,), seed=1)
    ix = np.random.default_rng(9).integers(0, capped.POOL, (capped.STREAMS, capped.T))
    assert capped.alarm_line(good[1.0]["lbf"][ix]) == pytest.approx(h_readme, abs=0.1)
