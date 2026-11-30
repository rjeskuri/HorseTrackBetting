"""Ticket #894: `mask_at` and `decision_times` over a loaded master frame.

Contract pinned here (the coder follows it):

- `frame.mask.mask_at(frame, t, *, fill=None, keep_labels=True, blocks=None)` returns a copy and
  leaves `frame` as it was. `blocks`, when given, is the whole block set (name -> `spec.Block`,
  the spine included) in place of `registry()`; these tests pass `load_synth.BLOCKS`. A block is
  present when any of its non-key columns is in the frame; blocks absent from the frame are
  ignored. The spine's columns are never masked.
- Per present block, by its rule: `avail`: in each row where `<block>_avail_utc` is null or after
  that row's t, the block's `feature` columns become null (or `fill`, for a numeric feature) and
  `has_<block>` 0; a row whose avail equals t is known. `pending`: masked in every row, whatever
  its avail holds. `static` and `label`: unchanged. `avail` columns are always kept.
  `keep_labels=False` nulls every `y_` column (a label block's `y_has_` flag included).
- t is an aware datetime (any zone), or a Series of aware UTC timestamps on the frame's index, one
  per row. A naive datetime, Timestamp or Series is a TypeError.
- A column no block declares, other than the spine's, is `frame.mask.UnknownFrameColumn`, a
  KeyError naming it.
- `frame.mask.decision_times(frame, minutes_before_post)` is `post_utc - minutes` per row, a UTC
  Series on the frame's index.

Every frame is built in memory from the synthetic rows (`load_synth.frame_of`); the expected
masks are worked out here from each row's avail and t.
"""

from __future__ import annotations

import copy
from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import pytest

# isort: split
# (its own block: the module this ticket creates)
from horsetrack.countries.japan.frame.mask import UnknownFrameColumn, decision_times, mask_at

# isort: split
# (its own block: the sibling helper module)
import load_synth as ls

utc = ls.utc
SPINE_COLUMNS = list(ls.SPINE_COLUMNS)
FEATURES = {
    "card": ["card_weight", "card_sex"],
    "odds": ["odds_win"],
    "horse": ["horse_sire", "horse_birth_year"],
    "extra": ["extra_x"],
}
NUMERIC = {"card_weight", "odds_win", "horse_birth_year", "extra_x"}


def rows_2003(*, days: tuple[str, ...] = ("2003-10-04", "2003-10-05")) -> list[dict]:
    """The 2003 frame rows of `days` with a post time (every block's columns)."""
    return [
        r
        for r in ls.frame_rows([2003], list(ls.RUNNER_BLOCKS))
        if r["race_date"].isoformat() in days and r["post_utc"] is not None
    ]


def masked(
    rows: list[dict],
    names: list[str],
    t_of,
    *,
    fill: float | None = None,
    keep_labels: bool = True,
) -> list[dict]:
    """The rows as the ticket's rules mask them: `t_of(row)` is the row's t."""
    out = []
    for r in rows:
        row = dict(r)
        for name in names:
            rule = ls.BLOCKS[name].rule
            if rule == "avail":
                avail = r[f"{name}_avail_utc"]
                known = avail is not None and avail <= t_of(r)
            else:
                known = rule != "pending"
            if not known:
                for column in FEATURES[name]:
                    row[column] = fill if fill is not None and column in NUMERIC else None
                row[f"has_{name}"] = 0
        if not keep_labels:
            for column in row:
                if column.startswith("y_"):
                    row[column] = None
        out.append(row)
    return ls.plain_rows(out, ls.columns_of(names))


def assert_unchanged(before: pd.DataFrame, snapshot: list[dict]) -> None:
    assert ls.plain(before) == snapshot, "mask_at changed the frame it was given"


# ---------------------------------------------------------------------------------------------
# DoD: mask_at masks by each row's own t and by block rule
# ---------------------------------------------------------------------------------------------


def test_a_block_not_available_at_t_is_nulled_and_its_flag_zeroed() -> None:
    day = rows_2003(days=("2003-10-04",))
    assert {r["card_avail_utc"] for r in day} - {None} == {utc("2003-10-03T15:00:00Z")}
    frame = ls.frame_of(day, ["card"])
    snapshot = ls.plain(frame)

    early = mask_at(frame, utc("2003-10-03T14:59:00Z"), blocks=ls.BLOCKS)
    assert early["card_weight"].isna().all() and early["card_sex"].isna().all()
    assert (early["has_card"] == 0).all()
    assert early["has_card"].dtype == np.int8
    assert early["card_weight"].dtype == np.float64
    assert ls.plain(early[SPINE_COLUMNS]) == ls.plain(frame[SPINE_COLUMNS])
    assert ls.plain(early[["card_avail_utc"]]) == ls.plain(frame[["card_avail_utc"]])
    assert ls.plain(early) == masked(day, ["card"], lambda r: utc("2003-10-03T14:59:00Z"))
    assert_unchanged(frame, snapshot)

    # known at its avail time itself, and at T-6 of the 15:40 JST race
    for t in ("2003-10-03T15:00:00Z", "2003-10-04T06:34:00Z"):
        assert ls.plain(mask_at(frame, utc(t), blocks=ls.BLOCKS)) == snapshot, t
    # an aware t in another zone is the same instant
    jst = datetime(2003, 10, 3, 23, 59, tzinfo=ZoneInfo("Asia/Tokyo"))
    assert ls.plain(mask_at(frame, jst, blocks=ls.BLOCKS)) == ls.plain(early)

    # two days: each row by its own avail
    both = rows_2003()
    two = ls.frame_of(both, ["card", "odds"])
    for t in ("2003-10-03T23:45:00Z", "2003-10-04T06:34:00Z", "2003-10-04T15:00:00Z"):
        got = mask_at(two, utc(t), blocks=ls.BLOCKS)
        assert ls.plain(got) == masked(both, ["card", "odds"], lambda r, t=t: utc(t)), t
    split = ls.plain(mask_at(two, utc("2003-10-04T06:34:00Z"), blocks=ls.BLOCKS))
    assert {r["has_card"] for r in split if r["race_date"].day == 5} == {0}
    assert {r["has_card"] for r in split if r["race_date"].day == 4} == {0, 1}

    # a frame holding only some of a block's columns is masked the same way
    part = frame[[*SPINE_COLUMNS, "card_weight", "card_avail_utc", "has_card"]]
    got = mask_at(part, utc("2003-10-03T14:59:00Z"), blocks=ls.BLOCKS)
    assert list(got.columns) == list(part.columns)
    assert got["card_weight"].isna().all() and (got["has_card"] == 0).all()


def test_t_may_be_a_series_one_time_per_row() -> None:
    rows = rows_2003()
    for r in rows:  # odd horse_nos are on the board 10 minutes before post, even ones 3
        r["odds_avail_utc"] = r["post_utc"] - timedelta(minutes=10 if r["horse_no"] % 2 else 3)
    frame = ls.frame_of(rows, ["card", "odds"])
    assert len({r["post_utc"] for r in rows}) >= 3

    for minutes in (2, 6, 11):
        t = decision_times(frame, minutes)
        assert isinstance(t, pd.Series), type(t)
        assert list(t.index) == list(frame.index)
        assert isinstance(t.dtype, pd.DatetimeTZDtype) and str(t.dtype.tz) == "UTC", t.dtype
        want_t = [r["post_utc"] - timedelta(minutes=minutes) for r in rows]
        assert [ls.plain_value("t", v) for v in t] == want_t, minutes

        got = mask_at(frame, t, blocks=ls.BLOCKS)
        want = masked(
            rows, ["card", "odds"], lambda r, m=minutes: r["post_utc"] - timedelta(minutes=m)
        )
        assert ls.plain(got) == want, minutes
        has_odds = [r["has_odds"] for r in want]
        if minutes == 2:
            assert set(has_odds) == {1}
        elif minutes == 6:
            assert set(has_odds) == {0, 1}
        else:
            assert set(has_odds) == {0}

    # a Series built by hand is the same as decision_times'
    by_hand = pd.Series(
        pd.to_datetime([r["post_utc"] - timedelta(minutes=6) for r in rows], utc=True),
        index=frame.index,
    )
    assert ls.plain(mask_at(frame, by_hand, blocks=ls.BLOCKS)) == ls.plain(
        mask_at(frame, decision_times(frame, 6), blocks=ls.BLOCKS)
    )


def test_a_null_avail_is_never_available() -> None:
    rows = rows_2003()
    gap = [r for r in rows if r["horse_id"] in ls.CARD_GAP]
    assert gap and all(r["card_avail_utc"] is None for r in gap)
    for r in gap:  # values present, yet no avail
        r.update(card_weight=99.5, card_sex="M", has_card=1)
    frame = ls.frame_of(rows, ["card"])

    for t in ("2003-10-04T06:34:00Z", "2100-01-01T00:00:00Z"):
        got = ls.plain(mask_at(frame, utc(t), blocks=ls.BLOCKS))
        assert got == masked(rows, ["card"], lambda r, t=t: utc(t)), t
        for row in got:
            if row["horse_id"] in ls.CARD_GAP:
                assert row["card_weight"] is None and row["card_sex"] is None, t
                assert row["has_card"] == 0, t
    late = ls.plain(mask_at(frame, utc("2100-01-01T00:00:00Z"), blocks=ls.BLOCKS))
    assert all(r["has_card"] == 1 for r in late if r["horse_id"] not in ls.CARD_GAP)


def test_static_blocks_are_never_masked_and_pending_blocks_always_are() -> None:
    rows = rows_2003()
    rows[0]["extra_avail_utc"] = utc("2000-01-01T00:00:00Z")  # pending, whatever its avail says
    names = ["horse", "extra"]
    frame = ls.frame_of(rows, names)
    assert frame["has_horse"].isna().any() and (frame["has_extra"] == 1).any()

    for t in ("1990-01-01T00:00:00Z", "2003-10-04T06:34:00Z", "2100-01-01T00:00:00Z"):
        got = mask_at(frame, utc(t), blocks=ls.BLOCKS)
        assert ls.plain(got) == masked(rows, names, lambda r, t=t: utc(t)), t
        keep = [*SPINE_COLUMNS, "horse_sire", "horse_birth_year", "has_horse", "extra_avail_utc"]
        assert ls.plain(got[keep]) == ls.plain(frame[keep]), t
        assert got["extra_x"].isna().all() and (got["has_extra"] == 0).all(), t


# ---------------------------------------------------------------------------------------------
# DoD: mask_at leaves labels alone unless asked
# ---------------------------------------------------------------------------------------------


def test_labels_are_kept_unless_keep_labels_is_false() -> None:
    rows = rows_2003()
    names = ["card", "result"]
    frame = ls.frame_of(rows, names)
    labels = ["y_finish", "y_has_result"]
    assert frame["y_finish"].notna().any()

    early = mask_at(frame, utc("2003-10-01T00:00:00Z"), blocks=ls.BLOCKS)
    assert ls.plain(early[labels]) == ls.plain(frame[labels])
    assert (early["has_card"] == 0).all()
    late = mask_at(frame, utc("2100-01-01T00:00:00Z"), blocks=ls.BLOCKS, keep_labels=True)
    assert ls.plain(late) == ls.plain(frame)

    for t in ("2003-10-01T00:00:00Z", "2100-01-01T00:00:00Z"):
        dropped = mask_at(frame, utc(t), blocks=ls.BLOCKS, keep_labels=False)
        assert dropped["y_finish"].isna().all() and dropped["y_has_result"].isna().all(), t
        assert ls.plain(dropped) == masked(rows, names, lambda r, t=t: utc(t), keep_labels=False)
    dropped = mask_at(frame, utc("2100-01-01T00:00:00Z"), blocks=ls.BLOCKS, keep_labels=False)
    unlabelled = [c for c in frame.columns if not c.startswith("y_")]
    assert ls.plain(dropped[unlabelled]) == ls.plain(frame[unlabelled])


def test_masked_cells_take_fill_when_given() -> None:
    rows = rows_2003()
    names = ["card", "odds", "extra"]
    frame = ls.frame_of(rows, names)
    t = utc("2003-10-04T06:34:00Z")  # 10-04 known, 10-05 not; extra (pending) never
    unfilled = ls.plain(mask_at(frame, t, blocks=ls.BLOCKS))

    for fill in (-1, -9):
        got = mask_at(frame, t, fill=fill, blocks=ls.BLOCKS)
        assert got["card_weight"].dtype == np.float64 and got["odds_win"].dtype == np.float64
        plain = ls.plain(got)
        n_masked = 0
        for row, before, original in zip(plain, unfilled, rows, strict=True):
            for name, numeric in (
                ("card", "card_weight"),
                ("odds", "odds_win"),
                ("extra", "extra_x"),
            ):
                avail = original.get(f"{name}_avail_utc")
                known = name != "extra" and avail is not None and avail <= t
                if known:
                    assert row[f"has_{name}"] == before[f"has_{name}"], (fill, row["horse_id"])
                    if original[numeric] is not None:
                        assert row[numeric] == original[numeric], (fill, row["horse_id"])
                else:
                    n_masked += 1
                    assert row[numeric] == fill, (fill, name, row["horse_id"])
                    assert row[f"has_{name}"] == 0, (fill, name, row["horse_id"])
                assert row[f"{name}_avail_utc"] == ls.plain_value("t", avail)
            assert {c: row[c] for c in SPINE_COLUMNS} == {c: before[c] for c in SPINE_COLUMNS}
        assert n_masked >= len(rows) + 4, "the fixture masks too little"


# ---------------------------------------------------------------------------------------------
# t is aware; every column belongs to a block
# ---------------------------------------------------------------------------------------------


def test_a_naive_t_is_a_type_error() -> None:
    rows = rows_2003()
    frame = ls.frame_of(rows, ["card"])
    naive = [
        datetime(2003, 10, 4, 6, 34),
        pd.Timestamp("2003-10-04 06:34"),
        pd.Series(pd.to_datetime([r["post_utc"].replace(tzinfo=None) for r in rows])),
    ]
    for t in naive:
        with pytest.raises(TypeError):
            mask_at(frame, t, blocks=ls.BLOCKS)
    # aware ones are accepted
    aware = [
        datetime(2003, 10, 4, 6, 34, tzinfo=timezone.utc),
        pd.Timestamp("2003-10-04 06:34", tz="UTC"),
        decision_times(frame, 6),
    ]
    for t in aware:
        mask_at(frame, t, blocks=ls.BLOCKS)


def test_a_column_of_no_block_is_refused() -> None:
    assert issubclass(UnknownFrameColumn, KeyError)
    rows = rows_2003()
    frame = ls.frame_of(rows, ["card"])
    t = utc("2003-10-04T06:34:00Z")
    for name in ("mystery", "y_mystery", "has_mystery", "mystery_avail_utc"):
        with pytest.raises(UnknownFrameColumn) as caught:
            mask_at(frame.assign(**{name: 1.0}), t, blocks=ls.BLOCKS)
        assert name in str(caught.value), (name, str(caught.value))
    # the spine's columns alone, and blocks absent from the frame, are fine
    spine = frame[SPINE_COLUMNS]
    snapshot = copy.deepcopy(ls.plain(spine))
    assert ls.plain(mask_at(spine, t, blocks=ls.BLOCKS)) == snapshot
