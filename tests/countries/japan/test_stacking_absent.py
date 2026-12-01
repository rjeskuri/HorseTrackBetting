"""Ticket #1026: let the stack keep races a member does not cover
(`horsetrack.countries.japan.models.stacking`).

Contract pinned here (the coder implements what these tests call):

- `join_members(frame, folds, predictions, *, members, absent="drop") -> Level2`. "drop" (the
  default) is #418's behaviour unchanged: a race is kept only when every runner has every
  member's logp. "zero": a member with no prediction for any runner of a race gives logp 0.0 for
  each runner (a race constant, which the within-race softmax ignores), and each such runner gets
  one provenance row for that member with `member_fold` `ABSENT` ("absent") and a null
  `member_train_end`. A member that predicts only part of a race still drops the race. Any other
  `absent` value is a ValueError.
- `check_level2` / `_check_provenance`: ABSENT rows are exempt from the provenance and in-sample
  checks; a present prediction is held to every check as before (D9 nesting, the per-row rule and
  the scored row's fold train_end), and an ABSENT provenance row never stands in for a present
  prediction.
- `fold_windows`: D9's window (train_from, train_to, years, eligible) counts only training rows
  where at least one member is present.

Every frame is synthetic and in memory: one race every 14 days, three runners, 2010 to mid-2018.
"""

from __future__ import annotations  # noqa: I001

import dataclasses
from datetime import date, timedelta

import numpy as np
import pandas as pd
import pytest

from horsetrack.core.eval.folds import load_country_scheme, walk_forward
from horsetrack.countries.japan.models import stacking as st
from horsetrack.countries.japan.models.meta import MetaFit, MetaSpec

MEMBERS = ["a", "b"]
FIRST_DAY = date(2010, 1, 2)
LAST_DAY = date(2018, 6, 30)
RUNNERS = 3
SCORED_FROM = date(2018, 1, 1)
REFORM = pd.Timestamp(2014, 6, 7)
ERA = "era_pre_reform"


def store_frame() -> pd.DataFrame:
    """A race every 14 days, three runners each, on index labels that are not positions."""
    rows = []
    day, k = FIRST_DAY, 0
    while day <= LAST_DAY:
        for i in range(RUNNERS):
            rows.append(
                {
                    "race_id": f"jra:{day.isoformat()}:QQV:01",
                    "horse_id": f"h{k}-{i}",
                    "race_date": pd.Timestamp(day),
                    "won": int(i == k % RUNNERS),
                    "ln_q_final": float(np.log((i + 1 + (k % 4)) / (6 + 3 * (k % 4)))),
                    ERA: bool(pd.Timestamp(day) < REFORM),
                }
            )
        day, k = day + timedelta(days=14), k + 1
    frame = pd.DataFrame(rows)
    frame.index = frame.index * 5 + 7000
    return frame


FRAME = store_frame()
RACES = list(dict.fromkeys(FRAME["race_id"]))
FOLDS = [
    f
    for f in walk_forward(FRAME["race_date"], scheme=load_country_scheme("japan"))
    if f.test_start >= SCORED_FROM
]


def predictions(starts: dict[str, date] | None = None) -> pd.DataFrame:
    """Each member's out-of-fold predictions from its start day on (default: every race). The
    member fold is the race's year and the member trained through 1 November of the year before:
    before every race day of the year and before the train_end of any fold that scores it."""
    starts = starts or dict.fromkeys(MEMBERS, FIRST_DAY)
    parts = []
    for m, (member, start) in enumerate(starts.items()):
        rows = FRAME.loc[FRAME["race_date"] >= pd.Timestamp(start)]
        years = rows["race_date"].dt.year
        parts.append(
            pd.DataFrame(
                {
                    "race_id": rows["race_id"].to_numpy(),
                    "horse_id": rows["horse_id"].to_numpy(),
                    "member": member,
                    "logp": -0.3 - 0.5 * m - 0.35 * ((np.arange(len(rows)) * (3 + m)) % 5),
                    "member_fold": years.astype(str).to_numpy(),
                    "member_train_end": pd.to_datetime(
                        [pd.Timestamp(y - 1, 11, 1) for y in years]
                    ).to_numpy(),
                }
            )
        )
    out = pd.concat(parts, ignore_index=True)
    out["member_train_end"] = pd.to_datetime(out["member_train_end"]).astype("datetime64[ns]")
    return out


def without(preds: pd.DataFrame, member: str, races, horses=None) -> pd.DataFrame:
    """`preds` less `member`'s rows on `races` (only `horses` of them, when given)."""
    hit = (preds["member"] == member) & preds["race_id"].isin(list(races))
    if horses is not None:
        hit &= preds["horse_id"].isin(list(horses))
    return preds.loc[~hit].reset_index(drop=True)


def races_in(year: int, every: int, offset: int = 0) -> list[str]:
    """Every `every`-th race of `year`, from the `offset`-th."""
    of_year = [r for r in RACES if r.split(":")[1].startswith(str(year))]
    return of_year[offset::every]


# b covers no runner of these races: some train every scored fold, some are scored (2018), and
# both eras are among them
B_GAPS = races_in(2011, 6) + races_in(2013, 5, 2) + races_in(2016, 4, 1) + races_in(2018, 3)


def labels_of(races) -> list:
    return list(FRAME.index[FRAME["race_id"].isin(list(races))])


def is_null(value) -> bool:
    return value is None or pd.isna(value)


# ------------------------------------------------------------------------------------------------
# The join


def test_absent_zero_keeps_a_race_a_member_does_not_cover() -> None:
    assert st.ABSENT == "absent"
    preds = without(predictions(), "b", B_GAPS)
    gap_labels = set(labels_of(B_GAPS))
    covered = FRAME.loc[~FRAME.index.isin(list(gap_labels))]
    assert gap_labels and len(covered) > len(gap_labels)

    # the default drops every race b does not cover, as #418 does; "drop" spelt out is the same
    for level2 in (
        st.join_members(FRAME, FOLDS, preds, members=MEMBERS),
        st.join_members(FRAME, FOLDS, preds, members=MEMBERS, absent="drop"),
    ):
        assert sorted(level2.frame.index) == sorted(covered.index)
        assert not set(level2.frame["race_id"]) & set(B_GAPS)
        assert not level2.provenance["member_fold"].astype(str).eq(st.ABSENT).any()

    level2 = st.join_members(FRAME, FOLDS, preds, members=MEMBERS, absent="zero")
    # every race is kept, on the frame's own labels
    assert sorted(level2.frame.index) == sorted(FRAME.index)
    by_key = preds.set_index(["race_id", "horse_id", "member"])["logp"]
    gaps = level2.frame.loc[sorted(gap_labels)]
    # b is exactly 0.0 on every runner of a race it does not cover; a keeps its own logp
    assert (gaps["b"].to_numpy(dtype=float) == 0.0).all()
    want_a = [by_key[(r, h, "a")] for r, h in zip(gaps["race_id"], gaps["horse_id"], strict=True)]
    np.testing.assert_allclose(gaps["a"].to_numpy(dtype=float), want_a)
    # a covered race keeps both members' logp, none of them zero
    rest = level2.frame.loc[covered.index]
    for member in MEMBERS:
        want = [
            by_key[(r, h, member)] for r, h in zip(rest["race_id"], rest["horse_id"], strict=True)
        ]
        np.testing.assert_allclose(rest[member].to_numpy(dtype=float), want)
        assert (rest[member].to_numpy(dtype=float) != 0.0).all()

    # the folds keep every row, as positions into the level-2 frame
    assert len(level2.folds) == len(FOLDS)
    for old, new in zip(FOLDS, level2.folds, strict=True):
        for name in ("train_idx", "test_idx"):
            assert set(level2.frame.index[getattr(new, name)]) == set(
                FRAME.index[getattr(old, name)]
            ), name

    # provenance: one row per (row, member); b's row on an uncovered runner is ABSENT, no end
    prov = level2.provenance
    assert len(prov) == len(FRAME) * len(MEMBERS)
    assert not prov.duplicated([st.ROW, "member"]).any()
    absent = prov["member_fold"].astype(str).eq(st.ABSENT)
    assert set(prov.loc[absent, st.ROW]) == gap_labels
    assert set(prov.loc[absent, "member"]) == {"b"}
    assert prov.loc[absent, "member_train_end"].map(is_null).all()
    present = prov.loc[~absent]
    assert len(present) == len(FRAME) * 2 - len(gap_labels)
    assert not present["member_train_end"].map(is_null).any()
    gap_rows = prov.loc[prov[st.ROW].isin(list(gap_labels))]
    assert sorted(gap_rows.loc[gap_rows["member"] == "a", "member_fold"].astype(str).unique()) == (
        sorted({str(d.year) for d in FRAME.loc[sorted(gap_labels), "race_date"]})
    )


@pytest.mark.parametrize(
    ("member", "race", "runners"),
    [
        ("b", races_in(2012, 7, 3)[0], [0]),  # one runner of a training race
        ("b", races_in(2015, 7, 2)[1], [1, 2]),  # two of three
        ("a", races_in(2017, 5, 1)[0], [2]),  # the other member
        ("b", races_in(2018, 2, 1)[0], [1]),  # a scored race
    ],
)
def test_a_member_covering_part_of_a_race_still_drops_it(
    member: str, race: str, runners: list[int]
) -> None:
    horses = list(FRAME.loc[FRAME["race_id"] == race, "horse_id"].iloc[runners])
    # the partly covered race and, elsewhere, races b does not cover at all
    preds = without(without(predictions(), member, [race], horses), "b", B_GAPS)
    assert race not in B_GAPS

    for absent in ("drop", "zero"):
        level2 = st.join_members(FRAME, FOLDS, preds, members=MEMBERS, absent=absent)
        # no partial fill: the race leaves the level-2 frame, its provenance and its folds
        assert race not in set(level2.frame["race_id"]), absent
        assert not set(level2.provenance["race_id"]) & {race}, absent
        dropped = set(labels_of([race]))
        for new in level2.folds:
            used = set(level2.frame.index[new.train_idx]) | set(level2.frame.index[new.test_idx])
            assert not used & dropped, absent
        # the frame never carries a zero for a member that predicted part of the race
        kept_gaps = set(level2.frame["race_id"]) & set(B_GAPS)
        assert kept_gaps == (set(B_GAPS) if absent == "zero" else set()), absent

    # a race that b does not cover at all and a partly covers is dropped too
    gap = B_GAPS[4]
    one = list(FRAME.loc[FRAME["race_id"] == gap, "horse_id"].iloc[[0]])
    level2 = st.join_members(
        FRAME, FOLDS, without(preds, "a", [gap], one), members=MEMBERS, absent="zero"
    )
    assert gap not in set(level2.frame["race_id"])
    assert set(B_GAPS) - {gap} <= set(level2.frame["race_id"])


@pytest.mark.parametrize("absent", ["fill", "Zero", "", None, 0])
def test_an_unknown_absent_mode_refuses(absent) -> None:
    preds = without(predictions(), "b", B_GAPS)
    with pytest.raises(ValueError):
        st.join_members(FRAME, FOLDS, preds, members=MEMBERS, absent=absent)


# ------------------------------------------------------------------------------------------------
# The race's probabilities


def _softmax(u: np.ndarray, race: np.ndarray) -> np.ndarray:
    out = np.empty_like(u)
    for r in pd.unique(race):
        hit = race == r
        e = np.exp(u[hit] - u[hit].max())
        out[hit] = e / e.sum()
    return out


@pytest.mark.parametrize(
    ("coef_a", "coefs_b", "segments", "quadratic"),
    [
        (0.8, (-3.0, 0.5, 4.0), False, False),
        (1.3, (-0.7, 2.5, 9.0), True, False),
        (-0.4, (1.0, -5.0, 0.25), True, True),
    ],
)
def test_an_absent_member_leaves_the_races_probabilities_unchanged(
    coef_a: float, coefs_b: tuple[float, ...], segments: bool, quadratic: bool
) -> None:
    preds = without(predictions(), "b", B_GAPS)
    level2 = st.join_members(FRAME, FOLDS, preds, members=MEMBERS, absent="zero")
    gaps = level2.frame.loc[level2.frame["race_id"].isin(B_GAPS)]
    covered = level2.frame.loc[~level2.frame["race_id"].isin(B_GAPS)].iloc[: 3 * 40]
    assert gaps[ERA].any() and not gaps[ERA].all(), "both eras among the uncovered races"
    seg = [ERA] if segments else []
    q2 = {"ln_q_final^2": 0.11} if quadratic else {}
    era_a = {f"a:{ERA}": -0.6} if segments else {}

    def fitted(members: list[str], coef: dict[str, float]) -> MetaFit:
        spec = MetaSpec(members, quadratic=quadratic, segment_cols=seg, form="offset", ridge=1.0)
        names = [name for name, _, _ in spec.terms()]
        assert set(coef) == set(names)
        return MetaFit(
            spec=spec,
            coef=pd.Series(coef, dtype=float),
            se=pd.Series(dict.fromkeys(names, 0.1), dtype=float),
            loglik=-1.0,
            n_races=1,
        )

    # the stack without b's term, and the same from first principles
    alone = fitted(["a"], {"a": coef_a, **era_a, **q2})
    q_gaps = np.exp(gaps["ln_q_final"].to_numpy(dtype=float))
    want = alone.predict(gaps, q_gaps)
    race = gaps["race_id"].to_numpy()
    ln_q = np.log(q_gaps)
    ln_q = ln_q - np.log(pd.Series(q_gaps).groupby(race).transform("sum").to_numpy())
    era = gaps[ERA].to_numpy(dtype=float) if segments else 0.0
    a = gaps["a"].to_numpy(dtype=float)
    u = ln_q + coef_a * a + (-0.6 * a * era if segments else 0.0)
    u = u + (0.11 * ln_q**2 if quadratic else 0.0)
    np.testing.assert_allclose(want, _softmax(u, race), rtol=1e-9)

    q_covered = np.exp(covered["ln_q_final"].to_numpy(dtype=float))
    on_covered = []
    for coef_b in coefs_b:
        era_b = {f"b:{ERA}": 1.7 * coef_b} if segments else {}
        full = fitted(["a", "b"], {"a": coef_a, "b": coef_b, **era_a, **era_b, **q2})
        got = full.predict(gaps, q_gaps)
        np.testing.assert_allclose(got, want, rtol=1e-9, atol=1e-12)
        on_covered.append(full.predict(covered, q_covered))
    # where b predicts, its coefficient moves the race: the uncovered races' match is not vacuous
    assert max(np.abs(on_covered[0] - x).max() for x in on_covered[1:]) > 1e-3


# ------------------------------------------------------------------------------------------------
# The checks


def _set(preds: pd.DataFrame, race: str, member: str, column: str, value, runner: int = 1):
    horse = FRAME.loc[FRAME["race_id"] == race, "horse_id"].iloc[runner]
    hit = (preds["member"] == member) & (preds["race_id"] == race) & (preds["horse_id"] == horse)
    assert hit.sum() == 1
    preds = preds.copy()
    preds.loc[hit, column] = value
    return preds


def _day(race: str) -> pd.Timestamp:
    return pd.Timestamp(race.split(":")[1])


TRAIN_GAP = races_in(2016, 4, 1)[2]  # b covers none of it; it trains every scored fold
SCORED_GAP = races_in(2018, 3)[2]  # b covers none of it; 2018-Q1 scores it
TRAIN_FULL = races_in(2015, 9, 4)[0]
SCORED_FULL = races_in(2018, 3, 1)[1]


@pytest.mark.parametrize(
    ("case", "race", "member", "column", "value"),
    [
        ("valid", None, None, None, None),
        # a present prediction in-sample for its row, in a covered race and beside an absent one
        ("in-sample", TRAIN_FULL, "b", "member_train_end", "race day"),
        ("in-sample", TRAIN_GAP, "a", "member_train_end", "race day"),
        ("in-sample", TRAIN_GAP, "a", "member_train_end", "race day + 40"),
        ("in-sample", SCORED_GAP, "a", "member_train_end", "race day"),
        # a scored row's present member trained past its fold's train_end, before its race day
        ("past train_end", SCORED_GAP, "a", "member_train_end", "fold end + 1"),
        ("past train_end", SCORED_FULL, "b", "member_train_end", "fold end + 1"),
        # a present prediction without provenance, beside an absent one
        ("no provenance", TRAIN_GAP, "a", "member_train_end", None),
        ("no provenance", SCORED_GAP, "a", "member_fold", None),
        ("no provenance", TRAIN_GAP, "a", "member_fold", "  "),
    ],
)
def test_check_level2_exempts_absent_rows_and_still_refuses_an_in_sample_row(
    case: str, race: str | None, member: str | None, column: str | None, value
) -> None:
    assert TRAIN_GAP in B_GAPS and SCORED_GAP in B_GAPS
    assert TRAIN_FULL not in B_GAPS and SCORED_FULL not in B_GAPS
    preds = without(predictions(), "b", B_GAPS)
    if race is not None:
        if value == "race day":
            value = _day(race)
        elif value == "race day + 40":
            value = _day(race) + pd.Timedelta(days=40)
        elif value == "fold end + 1":
            value = pd.Timestamp(FOLDS[0].train_end) + pd.Timedelta(days=1)
            assert value < _day(race)
        preds = _set(preds, race, member, column, value)
    level2 = st.join_members(FRAME, FOLDS, preds, members=MEMBERS, absent="zero")
    assert set(B_GAPS) <= set(level2.frame["race_id"])

    if case == "valid":
        # the ABSENT rows (no member_train_end) pass; D9 is met from 2010 on every fold
        windows = st.check_level2(level2)
        assert [w.test_start for w in windows] == [f.test_start for f in FOLDS]
        assert all(w.eligible for w in windows)
        calls: list[int] = []

        def fit(rows: pd.DataFrame) -> int:
            calls.append(len(rows))
            return len(calls)

        oof, _ = st.stacked_oof(level2, fit, lambda model, rows: np.full(len(rows), 0.5))
        assert calls and set(oof.index[oof.notna()]) >= set(labels_of([SCORED_GAP]))
        return
    with pytest.raises(st.InvalidProvenance):
        st.check_level2(level2, min_seasons=0.0)
    calls = []
    with pytest.raises(st.InvalidProvenance):
        st.stacked_oof(level2, lambda rows: calls.append(1), lambda m, rows: np.zeros(len(rows)))
    assert calls == [], "the fit ran before the refusal"


@pytest.mark.parametrize(
    "where",
    [
        "one runner of a covered training race",
        "every runner of a covered training race",
        "every runner of a covered scored race",
        "a's row beside b's absent one",
    ],
)
def test_an_absent_row_never_passes_as_provenance_for_a_present_prediction(where: str) -> None:
    preds = without(predictions(), "b", B_GAPS)
    level2 = st.join_members(FRAME, FOLDS, preds, members=MEMBERS, absent="zero")
    st.check_level2(level2)  # valid as joined
    prov = level2.provenance.copy()
    if where.startswith("one runner"):
        hit = (prov["race_id"] == TRAIN_FULL) & (prov["member"] == "b")
        hit &= prov["horse_id"] == prov.loc[hit, "horse_id"].iloc[0]
    elif where.endswith("training race"):
        hit = (prov["race_id"] == TRAIN_FULL) & (prov["member"] == "b")
    elif where.endswith("scored race"):
        hit = (prov["race_id"] == SCORED_FULL) & (prov["member"] == "a")
    else:
        hit = (prov["race_id"] == TRAIN_GAP) & (prov["member"] == "a")
    assert hit.any()
    # the frame still holds the member's real (non-zero) logp on those rows
    rows = level2.frame.loc[prov.loc[hit, st.ROW]]
    member = prov.loc[hit, "member"].iloc[0]
    assert (rows[member].to_numpy(dtype=float) != 0.0).all()
    prov.loc[hit, "member_fold"] = st.ABSENT
    prov.loc[hit, "member_train_end"] = pd.NaT
    forged = dataclasses.replace(level2, provenance=prov)
    with pytest.raises(st.InvalidProvenance):
        st.check_level2(forged, min_seasons=0.0)


# ------------------------------------------------------------------------------------------------
# D9's window


def _first_present_day(starts: dict[str, date]) -> date:
    return min(
        FRAME.loc[FRAME["race_date"] >= pd.Timestamp(s), "race_date"].min().date()
        for s in starts.values()
    )


@pytest.mark.parametrize(
    ("starts", "eligible"),
    [
        # every member absent from 2010; both present from 2015: about three seasons
        ({"a": date(2015, 1, 1), "b": date(2015, 1, 1)}, [False, False]),
        ({"a": date(2015, 7, 1), "b": date(2015, 7, 1)}, [False, False]),
        # present from 2012: about six seasons
        ({"a": date(2012, 1, 1), "b": date(2012, 1, 1)}, [True, True]),
        # one member present is enough: a from 2012, b only from 2015
        ({"a": date(2012, 1, 1), "b": date(2015, 1, 1)}, [True, True]),
        ({"a": date(2016, 3, 1), "b": date(2015, 2, 1)}, [False, False]),
        # 2013-01-05 to the end of 2017 is just under five seasons; to mid-2018 just over
        ({"a": date(2013, 1, 1), "b": date(2014, 1, 1)}, [False, True]),
    ],
)
def test_d9_window_counts_only_rows_with_a_member_present(
    starts: dict[str, date], eligible: list[bool]
) -> None:
    preds = predictions(starts)
    level2 = st.join_members(FRAME, FOLDS, preds, members=MEMBERS, absent="zero")
    # the races no member covers are kept (every member 0.0), from the store's first day
    assert sorted(level2.frame.index) == sorted(FRAME.index)
    early = level2.frame.loc[level2.frame["race_date"] < pd.Timestamp(min(starts.values()))]
    assert len(early) and (early[MEMBERS].to_numpy(dtype=float) == 0.0).all()
    assert early["race_date"].min().date() == FIRST_DAY

    first = _first_present_day(starts)
    windows = st.fold_windows(level2)
    assert len(windows) == len(FOLDS)
    for fold, w in zip(FOLDS, windows, strict=True):
        train = FRAME.iloc[fold.train_idx]
        last = train["race_date"].max().date()
        assert pd.Timestamp(w.train_from).date() == first, (starts, fold.test_start)
        assert pd.Timestamp(w.train_to).date() == last
        years = ((last - first).days + 1) / 365.25
        assert w.years == pytest.approx(years, abs=0.01)
        assert bool(w.eligible) == (years >= st.D9_MIN_SEASONS)
    assert [bool(w.eligible) for w in windows] == eligible, [w.years for w in windows]

    # the same window refuses the run when a fold is short, and never on provenance
    if all(eligible):
        assert st.check_level2(level2) == windows
    else:
        with pytest.raises(st.IneligibleFold):
            st.check_level2(level2)
        st.check_level2(level2, min_seasons=0.0)
