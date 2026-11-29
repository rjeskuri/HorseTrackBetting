"""Ticket #798: #713's races read from a JRA-VAN day file at the honest checkpoints T-11 and T-6.

Contract pinned here for `horsetrack.countries.japan.research.predicted_final_inputs` (new):

- `race_inputs(day_file, *, lag, checkpoints=(11, 6)) -> Iterator[predicted_final.RaceInput]`
  over one JRA-VAN day file, `$HORSETRACK_DATA_DIR/processed/jravan/odds_timeseries/
  <YYYY-MM-DD>.parquet` (`logger.compact.SCHEMA`: fetched_utc null, every row with its race's
  post_utc, the last capture `is_final_capture`). One RaceInput per race of the file:
  - race_id, race_date (the file's day), meeting_id (one per meeting: shared by the races of a
    day and venue, another for another venue), race_class and surface from the jravan store's
    `processed/jravan/races.parquet`;
  - boards[k] for each k of `checkpoints`, the board named T-k by its stamp
    (`board.snapshot.history_checkpoint` under `lag`): the latest capture stamped at or before
    post - k minutes and at least `lag.post_close_min` minutes before the post, available at its
    stamp + lag_s, so its at_utc is post - k + lag_s and its capture_utc its stamp + lag_s. With
    no such capture the board is absent (or None). A capture stamped inside post_close_min, or
    after the post (the final capture), is never a checkpoint board (owner decision 3a);
  - final: the race's final board (its last capture), WIN and PLACE;
  - paid: the race's rows of `processed/jravan/dividends.parquet`, every pool (the exotic pools
    included: the day file carries only the pools it prices), as (race_id, pool, combination,
    dividend, is_refund).
- A holdout day's file (`is_holdout_day` on the file name), JRA-VAN or our own logged one, yields
  no race and is never opened (D14).
- Fed to `predicted_final.run_study` with the v2 keywords and `FoldNowcasts.nowcast_for`, the
  races of a day outside every scored fold (before 2020-Q1, the embargo week included) are not
  scored.

Every row is synthetic and written here under tmp_path; each WIN price names its capture
(`odds_at`), so a board's stamp is read back from its prices. The expected boards come from the
rule above, written out, never from the module.
"""

from __future__ import annotations

import importlib
import itertools
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import predicted_final_v2_support as S
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from horsetrack.core import paths
from horsetrack.core.eval.holdout import is_holdout_day
from horsetrack.core.store.build import arrow_schema
from horsetrack.countries.japan.board.snapshot import BoardLag
from horsetrack.countries.japan.logger.compact import SCHEMA
from horsetrack.countries.japan.research import predicted_final as pf

UTC = timezone.utc
JST = timezone(timedelta(hours=9))
RUNNERS = (1, 2, 3, 4, 5)
FINAL_MIN = -1.0  # the final capture, a minute after the post
POOL_ROW = "__pool__"
LAG = BoardLag(lag_s=75, post_close_min=2)
DAY = date(2020, 2, 15)  # inside the scored fold 2020-Q1
MODULE = "horsetrack.countries.japan.research.predicted_final_inputs"


@pytest.fixture(autouse=True)
def data_dir(tmp_path, monkeypatch) -> Path:
    d = tmp_path / "data"
    d.mkdir()
    monkeypatch.setenv(paths.DATA_DIR_VAR, str(d))
    return d


@pytest.fixture
def pfi():
    """The module under test (new in #798)."""
    return importlib.import_module(MODULE)


# --------------------------------------------------------------------------- synthetic days


def odds_at(runner: int, minutes: float) -> float:
    """The WIN price of `runner` on the capture stamped `minutes` before the post."""
    return round(1.5 * runner + minutes / 20.0, 4)


def place_at(runner: int, minutes: float) -> tuple[float, float]:
    lo = round(1.0 + (odds_at(runner, minutes) - 1.0) / 4.0, 4)
    return lo, round(lo * 1.5, 4)


def post_of(day: date, race_no: int) -> datetime:
    return datetime(day.year, day.month, day.day, 1, 0, tzinfo=UTC) + timedelta(
        minutes=35 * race_no
    )


def rid(day: date, venue: str, race_no: int) -> str:
    return f"jra:{day.isoformat()}:{venue}:{race_no:02d}"


def paid_rows(finish: tuple[int, int, int], scale: float) -> list[tuple[str, str, float]]:
    """A race's paying rows; `scale` makes each race pay its own amounts."""
    w1, w2, w3 = finish

    def yen(x: float) -> float:
        return float(10 * round(x * scale))

    return [
        ("WIN", str(w1), yen(21)),
        *(("PLACE", str(h), yen(11 + 2 * i)) for i, h in enumerate(finish)),
        ("QUINELLA", ",".join(map(str, sorted((w1, w2)))), yen(64)),
        ("FORECAST", f"{w1},{w2}", yen(121)),
        *(
            ("QUINELLA_PLACE", f"{a},{b}", yen(23 + a + b))
            for a, b in itertools.combinations(sorted(finish), 2)
        ),
        ("TRIO", ",".join(map(str, sorted(finish))), yen(350)),
        ("TIERCE", f"{w1},{w2},{w3}", yen(1990)),
    ]


class Store:
    """The day files and the jravan store tables (races, dividends) of one test."""

    def __init__(self) -> None:
        self.races: list[dict] = []
        self.paid: list[tuple[str, str, str, float, bool]] = []

    def day(self, day: date, races: list[dict]) -> Path:
        """Write one day file; each race: venue, race_no, stamps, finish, scale, class, surface."""
        rows = []
        for race in races:
            race_id = rid(day, race["venue"], race["race_no"])
            post = post_of(day, race["race_no"])
            paid = paid_rows(race["finish"], race["scale"])
            self.paid += [(race_id, p, c, d, False) for p, c, d in paid]
            self.races.append(
                {
                    "race_id": race_id,
                    "meeting_id": f"jra:{day.isoformat()}:{race['venue']}",
                    "race_date": day,
                    "venue": race["venue"],
                    "race_no": race["race_no"],
                    "season": str(day.year),
                    "race_class": race["class"],
                    "surface": race["surface"],
                    "post_time_local": post.astimezone(JST).isoformat(),
                    "field_size": len(RUNNERS),
                    "status": "run",
                }
            )
            rows += day_rows(race_id, race["venue"], race["race_no"], post, race["stamps"], paid)
        path = paths.processed_dir("jravan") / "odds_timeseries" / f"{day.isoformat()}.parquet"
        path.parent.mkdir(parents=True, exist_ok=True)
        pq.write_table(pa.Table.from_pylist(rows, schema=SCHEMA), path)
        self._write_tables()
        return path

    def _write_tables(self) -> None:
        base = paths.processed_dir("jravan")
        races = arrow_schema("races")
        n = len(self.races)
        columns = [
            pa.array([r[f.name] for r in self.races], f.type)
            if f.name in self.races[0]
            else pa.nulls(n, f.type)
            for f in races
        ]
        columns[races.get_field_index("jurisdiction")] = pa.array(["jra"] * n, pa.string())
        pq.write_table(pa.table(columns, schema=races), base / "races.parquet")
        paid = arrow_schema("dividends")
        given = {
            "jurisdiction": ["jra"] * len(self.paid),
            "race_id": [p[0] for p in self.paid],
            "pool": [p[1] for p in self.paid],
            "combination": [p[2] for p in self.paid],
            "dividend": [p[3] for p in self.paid],
            "is_refund": [p[4] for p in self.paid],
        }
        columns = [
            pa.array(given[f.name], f.type) if f.name in given else pa.nulls(len(self.paid), f.type)
            for f in paid
        ]
        pq.write_table(pa.table(columns, schema=paid), base / "dividends.parquet")


def day_rows(race_id, venue, race_no, post, stamps, paid) -> list[dict]:
    """The race's JRA-VAN rows: per stamp (minutes before the post) a WIN and PLACE row per
    runner, the WIN pool total and a QUINELLA row; the capture at FINAL_MIN is the final one. The
    store joins each priced row's dividend, as `jravan/timeseries.py` does."""
    pays = {(p, c): d for p, c, d in paid}
    rows = []
    for m in sorted({*stamps, FINAL_MIN}, reverse=True):
        base = {
            "race_id": race_id,
            "venue": venue,
            "race_no": race_no,
            "snapshot_utc": post - timedelta(minutes=m),
            "fetched_utc": None,
            "post_utc": post,
            "minutes_to_post": float(m),
            "odds": None,
            "odds_hi": None,
            "investment": None,
            "status_raw": None,
            "is_final_capture": m == FINAL_MIN,
            "dividend": None,
            "is_refund": None,
        }

        def priced(pool, combination, odds, hi=None, base=base):
            dividend = pays.get((pool, combination))
            return base | {
                "pool": pool,
                "combination": combination,
                "odds": odds,
                "odds_hi": hi,
                "dividend": dividend,
                "is_refund": None if dividend is None else False,
            }

        for r in RUNNERS:
            rows.append(priced("WIN", str(r), odds_at(r, m)))
            rows.append(priced("PLACE", str(r), *place_at(r, m)))
        rows.append(base | {"pool": "WIN", "combination": POOL_ROW, "investment": 1e6 + 1e4 * m})
        rows.append(priced("QUINELLA", "1,2", 9.9))
    return rows


def race(venue, race_no, stamps, *, finish=(1, 2, 3), scale=1.0, cls="MAIDEN", surface="turf"):
    return {
        "venue": venue,
        "race_no": race_no,
        "stamps": tuple(stamps),
        "finish": finish,
        "scale": scale,
        "class": cls,
        "surface": surface,
    }


def rule_stamp(stamps, k: int, post_close_min: int) -> float | None:
    """Decision 3a, written here: the latest stamp at or before post - k that is at least
    post_close_min before the post; None when there is none."""
    kept = [s for s in stamps if s >= k and s >= post_close_min]
    return min(kept, default=None)


def board_of(race_input, k: int):
    return race_input.boards.get(k)


def by_id(races) -> dict:
    out = {}
    for r in races:
        assert isinstance(r, pf.RaceInput)
        assert r.race_id not in out, f"{r.race_id} is two races"
        out[r.race_id] = r
    return out


# --------------------------------------------------------------------------- the boards


def test_race_inputs_read_boards_at_stamp_plus_lag(pfi):
    store = Store()
    # NAK 1 has captures stamped exactly T-11 and T-6 (each opens lag_s later and keeps its
    # name); NAK 2 and TOK 1 have none, so their checkpoint boards are the captures before.
    nak2 = (13, 10.5, 9, 7, 6.5, 4, 1.0)
    card = {
        ("NAK", 1): race("NAK", 1, (14, 12, 11, 10, 8, 6, 5, 3, 1.5), finish=(1, 2, 3)),
        ("NAK", 2): race("NAK", 2, nak2, finish=(2, 1, 3), scale=1.3, cls="C1", surface="dirt"),
        ("TOK", 1): race("TOK", 1, (16, 11.5, 6.2, 2.5), finish=(3, 1, 2), scale=1.7, cls="C2"),
    }
    path = store.day(DAY, list(card.values()))
    ids = {key: rid(DAY, *key) for key in card}

    for lag in (LAG, BoardLag(lag_s=150, post_close_min=2), BoardLag(lag_s=20, post_close_min=7)):
        got = by_id(pfi.race_inputs(path, lag=lag))
        assert set(got) == set(ids.values()), lag
        shift = timedelta(seconds=lag.lag_s)
        for key, spec in card.items():
            r = got[ids[key]]
            post = post_of(DAY, key[1])
            assert r.race_date == DAY
            assert (r.race_class, r.surface) == (spec["class"], spec["surface"])
            for k in (11, 6):
                want = rule_stamp(spec["stamps"], k, lag.post_close_min)
                board = board_of(r, k)
                assert board is not None, (key, k, lag)
                assert board.win == {h: odds_at(h, want) for h in RUNNERS}, (key, k, lag, want)
                assert board.place == {h: place_at(h, want) for h in RUNNERS}, (key, k, lag)
                assert board.at_utc == post - timedelta(minutes=k) + shift, (key, k, lag)
                assert board.capture_utc == post - timedelta(minutes=want) + shift, (key, k)
            assert r.final is not None
            assert r.final.win == {h: odds_at(h, FINAL_MIN) for h in RUNNERS}, key
            assert {h: f[0] for h, f in r.final.place.items()} == {
                h: place_at(h, FINAL_MIN)[0] for h in RUNNERS
            }, key
            own = r.paid.loc[r.paid["race_id"].astype(str).to_numpy() == ids[key]]
            paid = {
                (str(p), str(c), float(d), bool(f))
                for p, c, d, f in zip(
                    own["pool"], own["combination"], own["dividend"], own["is_refund"], strict=True
                )
            }
            want_paid = {(p, c, d, False) for p, c, d in paid_rows(spec["finish"], spec["scale"])}
            assert paid == want_paid, key
        # one meeting per day and venue
        nak1, nak2, tok1 = (got[ids[k]].meeting_id for k in (("NAK", 1), ("NAK", 2), ("TOK", 1)))
        assert nak1 == nak2 != tok1

    # the checkpoints asked for, only
    only6 = by_id(pfi.race_inputs(path, lag=LAG, checkpoints=(6,)))
    for key, spec in card.items():
        r = only6[ids[key]]
        assert board_of(r, 11) is None, key
        assert board_of(r, 6).win == {
            h: odds_at(h, rule_stamp(spec["stamps"], 6, 2)) for h in RUNNERS
        }


def test_a_post_close_board_is_never_a_checkpoint_board(pfi):
    dense = tuple(x / 2 for x in range(28, 0, -1))  # every 30 s from T-14 to T-0.5
    card = {
        1: race("NAK", 1, dense),
        2: race("NAK", 2, (1.5, 1.0, 0.5), finish=(2, 3, 1)),  # only post-close captures
        3: race("NAK", 3, (5.0, 4.0, 3.0), finish=(3, 2, 1)),  # nothing by T-6
        4: race("NAK", 4, (13.0, 9.5, 6.0, 2.0, 1.0), finish=(4, 1, 2)),
    }
    path = Store().day(DAY, list(card.values()))
    every = {m for spec in card.values() for m in (*spec["stamps"], FINAL_MIN)}
    win_stamp = {(h, odds_at(h, m)): m for m in every for h in RUNNERS}
    place_stamp = {(h, place_at(h, m)): m for m in every for h in RUNNERS}
    seen_boards = 0
    for post_close_min in (2, 5, 7, 9, 12, 15):
        for lag_s in (20, 75, 400):
            lag = BoardLag(lag_s=lag_s, post_close_min=post_close_min)
            got = by_id(pfi.race_inputs(path, lag=lag))
            for no, spec in card.items():
                r = got.get(rid(DAY, "NAK", no))
                for k in (11, 6):
                    board = None if r is None else board_of(r, k)
                    want = rule_stamp(spec["stamps"], k, post_close_min)
                    if want is None:
                        assert board is None, (no, k, lag)
                        continue
                    assert r is not None and board is not None, (no, k, lag)
                    seen_boards += 1
                    stamps = {win_stamp[(h, o)] for h, o in board.win.items()}
                    stamps |= {place_stamp[(h, f)] for h, f in board.place.items()}
                    assert stamps == {want}, (no, k, lag, sorted(stamps))
                    assert all(m >= post_close_min and m >= k for m in stamps), (no, k, lag)
                    assert FINAL_MIN not in stamps, "the final capture is a checkpoint board"
                    post = post_of(DAY, no)
                    closes = post - timedelta(minutes=post_close_min)
                    assert board.capture_utc - timedelta(seconds=lag_s) <= closes, (no, k, lag)
    assert seen_boards > 20


# --------------------------------------------------------------------------- scored folds


def test_a_race_outside_the_scored_folds_is_not_scored(pfi, tmp_path):
    """2019-12-14 lies before 2020-Q1 and 2019-12-28 in its embargo week: in no test window. Their
    favourites win and pay 99,990 yen, so scoring either moves the favourite rule's totals."""
    store = Store()
    stamps = (14, 11, 9, 6, 4, 1.5)
    pre = {date(2019, 12, 14): "TOK", date(2019, 12, 28): "NAK"}
    files = [
        store.day(day, [race(venue, 1, stamps, finish=(1, 2, 3), scale=99_990 / 210)])
        for day, venue in pre.items()
    ]
    files.append(
        store.day(DAY, [race("NAK", 1, stamps, scale=1.0), race("NAK", 2, stamps, scale=23 / 21)])
    )
    races = [r for f in files for r in pfi.race_inputs(f, lag=LAG)]
    assert {r.race_date for r in races} <= {*pre, DAY}

    folds = S.fold_nowcasts()
    for day in pre:
        with pytest.raises(KeyError):
            folds.nowcast_for(day)
    registry = S.temp_registry(tmp_path / "reg")
    for family_id, spec in pf.family_specs(**S.V2).items():
        registry.freeze_family(family_id, spec)
    result = pf.run_study(
        races=races,
        nowcast_for=folds.nowcast_for,
        registry=registry,
        out_dir=tmp_path / "data" / "reports",
        seed=S.SEED,
        n_boot=S.N_BOOT,
        **S.V2,
    )

    # by the fold's fit the favourite at T-11 and T-6 is runner 1, the winner, in both 2020 races
    for k, minutes in ((11, 11), (6, 6)):
        projected = {h: S.ref_project("2020Q1", "WIN", odds_at(h, minutes), k) for h in RUNNERS}
        assert min(projected, key=lambda h: (projected[h], h)) == 1, k
    rows = {(r["rule_id"], int(r["checkpoint_min"])): r for r in result.rows}
    for k in (11, 6):
        row = rows[(S.FAV, k)]
        assert row["n_bets"] == 2, (k, row["n_bets"])
        assert row["n_meetings"] == 1
        assert row["staked_yen"] == pytest.approx(200.0)
        assert row["returned_yen"] == pytest.approx(210.0 + 230.0), k
    win = [r for r in result.accuracy.to_dict("records") if r["pool"] == "WIN"]
    assert sum(int(r["n"]) for r in win) == 2 * len(RUNNERS) * 2, "only the 2020 races"


# --------------------------------------------------------------------------- the holdout


def test_a_holdout_day_file_yields_no_race_and_is_never_opened(pfi):
    held = next(
        date(2026, 11, 28) + timedelta(days=i)
        for i in range(30)
        if is_holdout_day("japan", date(2026, 11, 28) + timedelta(days=i))
    )
    for source in ("jravan", "jra"):  # the JRA-VAN export and our own logged days
        path = paths.processed_dir(source) / "odds_timeseries" / f"{held.isoformat()}.parquet"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"not a parquet file: a holdout day is never opened")
        assert list(pfi.race_inputs(path, lag=LAG)) == [], source
