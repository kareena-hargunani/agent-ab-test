"""common.load_pairs: one random headline pair per (test, image), log-odds lift with +0.5 correction, date holdout."""
import numpy as np
import pandas as pd
import pytest
from common import load_pairs


def write_arms(tmp_path, n_tests=10, arms=3, images=("img1",)):
    rows = []
    for t in range(n_tests):
        for img in images:
            for k in range(arms):
                rows.append(dict(clickability_test_id=f"t{t}", eyecatcher_id=img,
                                 created_at=f"2020-01-{t + 1:02d} 10:00:00.123456+00:00",
                                 headline=f"h{t}_{img}_{k}", clicks=10 * (k + 1), impressions=1000))
    path = tmp_path / "arms.csv"
    pd.DataFrame(rows).to_csv(path, index=False)
    return str(path), pd.DataFrame(rows)


def test_one_row_per_test_and_image(tmp_path):
    path, _ = write_arms(tmp_path, n_tests=5, images=("img1", "img2"))
    p = load_pairs(path)
    assert len(p) == 10
    assert p.groupby(["test", "image"]).size().eq(1).all()


def test_pair_is_two_different_headlines_from_the_same_group(tmp_path):
    path, arms = write_arms(tmp_path)
    p = load_pairs(path)
    assert (p.A != p.B).all()
    key = arms.set_index("headline")
    for r in p.itertuples():
        assert key.loc[r.A, "clickability_test_id"] == r.test == key.loc[r.B, "clickability_test_id"]


def test_lift_and_variance_formulas(tmp_path):
    """d = logodds(B) - logodds(A) with +0.5 on each cell; se2 = sum of 1/(c+.5) + 1/(n-c+.5) over both arms."""
    path, arms = write_arms(tmp_path)
    p = load_pairs(path)
    key = arms.set_index("headline")
    lo = lambda h: np.log((key.loc[h, "clicks"] + .5) / (key.loc[h, "impressions"] - key.loc[h, "clicks"] + .5))
    v = lambda h: 1 / (key.loc[h, "clicks"] + .5) + 1 / (key.loc[h, "impressions"] - key.loc[h, "clicks"] + .5)
    for r in p.itertuples():
        assert r.d == pytest.approx(lo(r.B) - lo(r.A))
        assert r.se2 == pytest.approx(v(r.A) + v(r.B))


def test_zero_click_arm_has_finite_lift(tmp_path):
    """The +0.5 correction keeps log-odds finite when an arm has no clicks."""
    rows = [dict(clickability_test_id="t0", eyecatcher_id="i", created_at="2020-01-01 10:00:00", headline=h,
                 clicks=c, impressions=1000) for h, c in (("a", 0), ("b", 5))]
    path = tmp_path / "zero.csv"
    pd.DataFrame(rows).to_csv(path, index=False)
    p = load_pairs(str(path))
    assert np.isfinite(p.d).all() and np.isfinite(p.se2).all()


def test_holdout_is_the_latest_20_percent_of_tests(tmp_path):
    path, _ = write_arms(tmp_path, n_tests=10)
    p = load_pairs(path)
    assert set(p[p.split == "holdout"].test) == {"t8", "t9"}
    assert p[p.split == "dev"].date.max() < p[p.split == "holdout"].date.min()


def test_same_seed_same_pairs_different_seed_can_differ(tmp_path):
    path, _ = write_arms(tmp_path, n_tests=30, arms=5)
    a, b, c = load_pairs(path, seed=1), load_pairs(path, seed=1), load_pairs(path, seed=2)
    pd.testing.assert_frame_equal(a, b)
    assert not (a.A.equals(c.A) and a.B.equals(c.B))
