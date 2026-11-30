"""Ticket #806: Benjamini-Hochberg FDR and a within-race shuffle placebo.

Contract pinned here (the coder implements what these tests call):

- ``benjamini_hochberg(pvalues, q)`` returns a boolean ``numpy`` mask in input order: the step-up
  procedure at level ``q`` (reject every p-value up to the largest rank k, in ascending order,
  with ``p_(k) <= k / m * q``). A NaN p-value is never rejected and does not count toward ``m``.
- ``shuffle_within_race(frame, columns, *, race_col="race_id", seed)`` permutes the named columns
  jointly (one permutation per race, applied to all of them) among that race's rows, leaves every
  other column in place, does not mutate its input, and is deterministic for a seed.

Every value is synthetic and generated here; expected rejections are worked by hand or by the
plain reference loop below, never by the code under test.
"""

from __future__ import annotations  # noqa: I001 (fdr sorts as third-party until it exists)

import numpy as np
import pandas as pd
import pytest

from horsetrack.core.eval.fdr import benjamini_hochberg, shuffle_within_race

# --------------------------------------------------------------------------- BH


def reference_bh(pvalues: list[float], q: float) -> list[bool]:
    """Textbook step-up, written independently: largest rank k with p_(k) <= k*q/m."""
    m = len(pvalues)
    order = sorted(range(m), key=lambda i: pvalues[i])
    cutoff = 0
    for rank, i in enumerate(order, start=1):
        if pvalues[i] <= rank * q / m:
            cutoff = rank
    rejected = set(order[:cutoff])
    return [i in rejected for i in range(m)]


HAND_CASES = [
    # (p-values, q, expected mask in input order)
    ([0.01, 0.04, 0.03, 0.2], 0.1, [True, True, True, False]),
    # same p-values, tighter q: thresholds .0125 .025 .0375 .05 -> only 0.01 passes
    ([0.01, 0.04, 0.03, 0.2], 0.05, [True, False, False, False]),
    # step-up: 0.04 and 0.045 miss their own thresholds (.0333, .0333... .05*2/3) but the largest
    # rank passes (0.049 <= 0.05), so all three are rejected
    ([0.04, 0.045, 0.049], 0.05, [True, True, True]),
    # input order is kept: sorted .001 .02 .9 -> two rejections, the 0.9 stays
    ([0.02, 0.9, 0.001], 0.05, [True, False, True]),
    # a single p-value is compared to q itself
    ([0.03], 0.05, [True]),
    ([0.08], 0.05, [False]),
    # m counts every test: a tiny p among many large ones faces 1/10 of q
    ([0.004] + [0.9] * 9, 0.05, [True] + [False] * 9),
    ([0.006] + [0.9] * 9, 0.05, [False] * 10),
]


@pytest.mark.parametrize(("pvalues", "q", "expected"), HAND_CASES)
def test_bh_rejects_the_hand_computed_set(pvalues, q, expected):
    mask = benjamini_hochberg(pvalues, q)
    assert isinstance(mask, np.ndarray)
    assert mask.dtype == bool
    assert mask.tolist() == expected
    # a numpy array and a Series give the same answer as a list
    assert benjamini_hochberg(np.array(pvalues), q).tolist() == expected
    assert benjamini_hochberg(pd.Series(pvalues), q).tolist() == expected


def test_bh_matches_an_independent_reference_on_random_vectors():
    rng = np.random.default_rng(806)
    for m in (2, 5, 17, 60):
        for q in (0.01, 0.05, 0.2):
            # a mix of small (signal) and uniform (null) p-values, with ties
            p = np.concatenate([rng.uniform(0, 0.02, m // 4), rng.uniform(0, 1, m - m // 4)])
            p = np.round(p, 3)
            rng.shuffle(p)
            assert benjamini_hochberg(p, q).tolist() == reference_bh(p.tolist(), q)


def test_bh_with_no_p_under_its_threshold_rejects_nothing():
    for pvalues, q in [([0.5, 0.6, 0.9], 0.05), ([0.2, 0.3], 0.1), ([1.0, 1.0, 1.0, 1.0], 0.5)]:
        mask = benjamini_hochberg(pvalues, q)
        assert mask.dtype == bool
        assert mask.shape == (len(pvalues),)
        assert not mask.any()
    # no tests at all: an empty mask, not an error
    empty = benjamini_hochberg([], 0.05)
    assert empty.shape == (0,)
    assert empty.dtype == bool


def test_nan_p_values_are_never_rejected():
    nan = float("nan")
    # a NaN stays False while the valid small p-values are still rejected
    assert benjamini_hochberg([nan, 0.001, 0.002], 0.05).tolist() == [False, True, True]
    assert benjamini_hochberg([0.001, nan, 0.5, nan], 0.05).tolist() == [True, False, False, False]
    # NaNs are excluded from m: two valid tests at q 0.05 have thresholds .025 and .05, so 0.02
    # is rejected; counting the NaN (m=3, threshold .0167) would not reject it
    assert benjamini_hochberg([0.02, nan, 0.9], 0.05).tolist() == [True, False, False]
    # all NaN: nothing rejected
    assert benjamini_hochberg([nan, nan], 0.5).tolist() == [False, False]
    # a NaN never changes the answer for the valid entries
    p = [0.01, 0.04, 0.03, 0.2]
    with_nan = benjamini_hochberg([p[0], nan, p[1], p[2], nan, p[3]], 0.1)
    assert with_nan.tolist() == [True, False, True, True, False, False]


# --------------------------------------------------------------------------- shuffle


def make_frame(n_races: int = 30, size: int = 8, *, interleave: bool = True) -> pd.DataFrame:
    """Races of ``size`` rows; ``a`` is unique per row, ``b`` is a function of ``a``."""
    rows = []
    for r in range(n_races):
        for k in range(size + (r % 3)):  # uneven race sizes
            a = r * 100 + k
            rows.append({"race_id": f"R{r:03d}", "a": a, "b": a * 10 + 7, "other": a % 5})
    frame = pd.DataFrame(rows)
    if interleave:
        # rows of one race are not contiguous
        frame = frame.sample(frac=1.0, random_state=3).reset_index(drop=True)
    frame["tag"] = [f"row{i}" for i in range(len(frame))]
    return frame


def test_shuffle_keeps_each_races_multiset_of_values():
    frame = make_frame()
    out = shuffle_within_race(frame, ["a", "b"], seed=11)
    assert len(out) == len(frame)
    for column in ("a", "b"):
        for race, original in frame.groupby("race_id")[column]:
            shuffled = out.loc[out["race_id"] == race, column]
            assert sorted(shuffled.tolist()) == sorted(original.tolist())
        # nothing crossed races: every value of a race came from that race
        assert sorted(out[column].tolist()) == sorted(frame[column].tolist())
    # the placebo is not the identity
    assert not out["a"].equals(frame["a"])


def test_shuffle_moves_columns_jointly_and_keeps_other_columns():
    frame = make_frame()
    before = frame.copy(deep=True)
    out = shuffle_within_race(frame, ["a", "b"], seed=5)
    # the input is not modified
    pd.testing.assert_frame_equal(frame, before)
    # same columns in the same order, same row order and index for everything else
    assert list(out.columns) == list(frame.columns)
    for column in ("race_id", "other", "tag"):
        assert out[column].tolist() == frame[column].tolist()
    assert out.index.tolist() == frame.index.tolist()
    # a and b moved together: b is still the function of a that built the pair
    assert (out["b"] == out["a"] * 10 + 7).all()
    # and the pairing really was permuted, a row's a differs from its original in most rows
    assert (out["a"] != frame["a"]).mean() > 0.5

    # a different set of named columns: only those move, the unnamed one stays
    out_a = shuffle_within_race(frame, ["a"], seed=5)
    assert out_a["b"].tolist() == frame["b"].tolist()
    assert out_a["other"].tolist() == frame["other"].tolist()
    assert not out_a["a"].equals(frame["a"])
    assert (out_a["b"] != out_a["a"] * 10 + 7).any()  # a alone moved, so the pairing broke

    # a different race column name is honoured; single-row races cannot move
    renamed = frame.rename(columns={"race_id": "meeting"})
    solo = pd.DataFrame({"meeting": ["solo"], "a": [-1], "b": [-9], "other": [0], "tag": ["s"]})
    single = pd.concat([renamed, solo], ignore_index=True)
    out_r = shuffle_within_race(single, ["a", "b"], race_col="meeting", seed=2)
    assert out_r.loc[out_r["meeting"] == "solo", ["a", "b"]].to_numpy().tolist() == [[-1, -9]]
    for race, original in single.groupby("meeting")["a"]:
        got = out_r.loc[out_r["meeting"] == race, "a"]
        assert sorted(got.tolist()) == sorted(original.tolist())


def test_shuffle_is_deterministic_for_a_seed():
    frame = make_frame()
    first = shuffle_within_race(frame, ["a", "b"], seed=42)
    second = shuffle_within_race(frame, ["a", "b"], seed=42)
    pd.testing.assert_frame_equal(first, second)
    # row order of the input does not matter to a fixed seed's result per race
    # (the same frame, copied, gives the same answer)
    pd.testing.assert_frame_equal(first, shuffle_within_race(frame.copy(), ["a", "b"], seed=42))
    # different seeds give different placebos, and neither is the original
    other = shuffle_within_race(frame, ["a", "b"], seed=43)
    assert not first["a"].equals(other["a"])
    assert not first["a"].equals(frame["a"])
    assert not other["a"].equals(frame["a"])
