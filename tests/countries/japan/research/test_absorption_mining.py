"""Ticket #829: day-of announcement absorption and race-day scratch times, the board member
`board_absorption_v1` (epic #790, owner's decision 4).

Contract pinned here (the coder implements what these tests call), in the new module
``horsetrack.countries.japan.research.absorption_mining``:

The input ``panel`` is the capture panel in the shape ``frame.blocks.captures.load_captures``
returns (#899), as #810's tests build it: one row per (race_id, horse_no, stamp_utc) with
horse_id, kind ('eve', 'morning' or 'window'), avail_utc, min_to_post (a race's post is
stamp_utc + min_to_post), win_odds (NaN when unpriced), place_lo, place_hi, scratched (the WIN or
PLACE row's status text is 'SCR') and the four pool totals. Rows come in any order.

``scratch_times(panel) -> pd.DataFrame``

- One row per (race_id, horse_no) whose Win price turns null with scratch status text on a board:
  the first capture of the race (by stamp) on which the runner's win_odds is null AND scratched is
  true, after a capture on which it was priced. Columns include race_id, horse_no, horse_id,
  ``scratch_utc`` (that capture's stamp_utc) and ``scratch_min_to_post`` (its min_to_post).
- Not dated: a null price without scratch text; scratch text with a (stale) price, until the
  price turns null; a runner null and scratched on its race's first capture (its scratch precedes
  every board we hold).

``write_scratch_times(times, *, year) -> Path``: writes `times` privately to
``$HORSETRACK_DATA_DIR/features/japan/scratch_times/<year>.parquet`` and returns that path.

``absorption_features(panel, scratch_times, *, checkpoint) -> pd.DataFrame``

- Readable at checkpoint k (as #810's ``flow_features``): the captures stamped at or before
  post - k min (min_to_post >= k); a scratch is known at k when its ``scratch_min_to_post >= k``.
  ``scratch_times`` may come from the whole day's panel: a scratch dated after post - k min, and
  every capture stamped after it, never changes the features at k.
- One row per (race_id, horse_no) not scratched on the race's board now (the latest readable
  capture), columns ``KEYS`` (checkpoint = k) and every name of ``FEATURES``, among them:
  * ``late_scratch``: 1.0 when a scratch of the race known at k is dated after post - 60 min
    (``scratch_min_to_post < 60``), else 0.0;
  * ``win_scratch_absorbed``: for that late scratch of horse x, the runner's Win share s =
    (1/O) / sum(1/O) over the runners priced and not scratched on a board, on the scratch's
    capture minus on the capture just before it (the race's latest capture stamped before the
    scratch's), over x's share on the capture before: the part of x's money this runner took.
    Over a race's remaining runners it sums to 1. NaN without a late scratch known at k;
  * ``win_weight_move``: around the body-weight announcement (about post - 65 min), ln O on the
    latest capture stamped at or before post - 50 min minus ln O on the latest capture stamped at
    or before post - 70 min (on the frame's panel that base is the morning capture); NaN without
    either capture;
  * ``field_8_to_7``: 1.0 when the race's field (runners not scratched) was 8 or more on its first
    capture and is 7 or fewer on the board now: Place pays two places instead of three; else 0.0;
  * a going-change feature (its name holds ``going``; its input is not pinned here).

The mining family (``research/mining.py``, #807/#808), as #810's and #828's:

- ``FAMILY == "japan-mining-absorption-v1"``, ``MEMBER == "board_absorption_v1"``;
  ``mining_spec(**overrides) -> MiningSpec``: family_id FAMILY, ticket 829, features FEATURES,
  checkpoints (11, 6), discovery_end 2019-12-31, member MEMBER; overrides replace fields.
- ``confirm(frame, spec, discovery, *, registry, out_dir, n_boot=1000) -> mining.Confirmation``:
  ``mining.confirm`` on that spec, members ``board_absorption_v1-t<k>`` and
  ``board_absorption_v1-placebo-t<k>``, their files under ``features/japan/members/``.
- ``horsetrack japan mining absorption discover|freeze|confirm``.

Every value is made up (D21); every date is before the holdout start; the data directory is a temp
directory. Expected values come from the tests' own tuples (`ref_shares`, `ref_absorbed`), never
from the code under test.
"""

from __future__ import annotations  # noqa: I001 (mining_confirm_support sorts as third-party)

import math
from dataclasses import dataclass, field
from datetime import date

import numpy as np
import pandas as pd
import pytest

import mining_confirm_support as C
from horsetrack.core import paths
from horsetrack.core.eval import holdout as holdout_module
from horsetrack.core.eval.folds import load_country_scheme, walk_forward
from horsetrack.core.eval.registry import Registry
from horsetrack.countries.japan.models import stacking
from horsetrack.countries.japan.research import mining

# isort: split
# (its own block: the module this ticket creates)
from horsetrack.countries.japan.research import absorption_mining as am

FAMILY = "japan-mining-absorption-v1"
MEMBER = "board_absorption_v1"
KEYS = ("race_id", "horse_no", "horse_id", "checkpoint")
NAMED = ("late_scratch", "win_scratch_absorbed", "win_weight_move", "field_8_to_7")
MEMBERS = {
    ("real", 11): "board_absorption_v1-t11",
    ("real", 6): "board_absorption_v1-t6",
    ("placebo", 11): "board_absorption_v1-placebo-t11",
    ("placebo", 6): "board_absorption_v1-placebo-t6",
}
PANEL_COLUMNS = (
    "race_id",
    "horse_no",
    "stamp_utc",
    "horse_id",
    "kind",
    "avail_utc",
    "min_to_post",
    "win_odds",
    "place_lo",
    "place_hi",
    "scratched",
    "win_pool_yen",
    "place_pool_yen",
    "bracket_pool_yen",
    "quinella_pool_yen",
)
POST = pd.Timestamp("2019-06-01 06:40", tz="UTC")  # 15:40 JST
EVE_MIN = 1180.0  # 20:00 JST the evening before
MORNING_MIN = 490.0  # 07:30 JST on the race day
LAG_S = 45
UTC = "datetime64[us, UTC]"


# --------------------------------------------------------------------------- synthetic panel


@dataclass(frozen=True)
class Snap:
    """One capture: `minutes` before the post, Win prices by horse (None: null) and the horses
    with scratch status text on it."""

    minutes: float
    win: dict
    scratched: frozenset = frozenset()
    pool: float = 5_000_000.0
    kind: str | None = None

    def kind_of(self) -> str:
        if self.kind is not None:
            return self.kind
        if self.minutes >= EVE_MIN:
            return "eve"
        return "morning" if self.minutes == MORNING_MIN else "window"


@dataclass(frozen=True)
class Race:
    race_id: str
    snaps: tuple
    post: pd.Timestamp = POST
    horse_ids: dict = field(default_factory=dict)

    def horse_id(self, h: int) -> str:
        return self.horse_ids.get(h, f"{self.race_id}-H{h}")


def rid(n: int) -> str:
    return f"jra:2019-06-01:TOK:{n:02d}"


def panel(*races: Race, seed: int | None = None) -> pd.DataFrame:
    """The races' captures in the capture panel's columns and dtypes; rows shuffled with `seed`."""
    rows = []
    for race in races:
        for snap in race.snaps:
            stamp = race.post - pd.Timedelta(minutes=snap.minutes)
            for h, o in snap.win.items():
                lo = None if o is None else 1.0 + (o - 1.0) * 0.25
                rows.append(
                    {
                        "race_id": race.race_id,
                        "horse_no": h,
                        "stamp_utc": stamp,
                        "horse_id": race.horse_id(h),
                        "kind": snap.kind_of(),
                        "avail_utc": stamp + pd.Timedelta(seconds=LAG_S),
                        "min_to_post": float(snap.minutes),
                        "win_odds": np.nan if o is None else o,
                        "place_lo": np.nan if lo is None else lo,
                        "place_hi": np.nan if lo is None else lo * 1.6,
                        "scratched": h in snap.scratched,
                        "win_pool_yen": snap.pool,
                        "place_pool_yen": 0.45 * snap.pool,
                        "bracket_pool_yen": 0.3 * snap.pool,
                        "quinella_pool_yen": 1.7 * snap.pool,
                    }
                )
    out = pd.DataFrame(rows, columns=list(PANEL_COLUMNS))
    out = out.astype(
        {
            "horse_no": "int64",
            "stamp_utc": UTC,
            "avail_utc": UTC,
            "min_to_post": "float64",
            "win_odds": "float32",
            "place_lo": "float32",
            "place_hi": "float32",
            "scratched": "bool",
            "win_pool_yen": "float64",
            "place_pool_yen": "float64",
            "bracket_pool_yen": "float64",
            "quinella_pool_yen": "float64",
        }
    )
    if seed is not None:
        out = out.sample(frac=1.0, random_state=seed).reset_index(drop=True)
    return out


def dated(frame: pd.DataFrame) -> dict[tuple[str, int], pd.Series]:
    """`scratch_times` keyed by (race_id, horse_no), one row each."""
    for c in ("race_id", "horse_no", "horse_id", "scratch_utc", "scratch_min_to_post"):
        assert c in frame.columns, f"scratch_times lacks {c}"
    keys = list(zip(frame["race_id"].astype(str), frame["horse_no"].astype(int), strict=True))
    assert len(set(keys)) == len(keys), "one row per scratched runner"
    return {k: row for k, (_, row) in zip(keys, frame.iterrows(), strict=True)}


def features(frame: pd.DataFrame, k: int, times: pd.DataFrame | None = None) -> pd.DataFrame:
    """`absorption_features` at T-k (scratch times from the same panel unless given), keyed by
    (race_id, horse_no)."""
    times = am.scratch_times(frame) if times is None else times
    out = am.absorption_features(frame, times, checkpoint=k)
    assert isinstance(out, pd.DataFrame)
    assert set(NAMED) <= set(am.FEATURES), "the tested features are in FEATURES"
    missing = [c for c in (*KEYS, *am.FEATURES) if c not in out.columns]
    assert not missing, f"absorption_features lacks {missing}"
    assert (out["checkpoint"].astype(int) == k).all()
    keyed = out.assign(race_id=out["race_id"].astype(str), horse_no=out["horse_no"].astype(int))
    assert not keyed.duplicated(["race_id", "horse_no"]).any(), "one row per (race, horse)"
    return keyed.set_index(["race_id", "horse_no"]).sort_index()


def value(frame: pd.DataFrame, race: str, horse: int, column: str) -> float:
    return float(frame.loc[(race, horse), column])


def f32(x: float) -> float:
    return float(np.float32(x))


def ref_shares(snap: Snap) -> dict:
    """Win shares over the runners priced and not scratched on `snap`."""
    inv = {
        h: 1.0 / f32(o) for h, o in snap.win.items() if o is not None and h not in snap.scratched
    }
    total = sum(inv.values())
    return {h: v / total for h, v in inv.items()}


def ref_absorbed(before: Snap, at: Snap, x: int) -> dict:
    """{runner: the part of x's share it took} from `before` to the scratch's capture `at`."""
    s0, s1 = ref_shares(before), ref_shares(at)
    return {h: (s1[h] - s0[h]) / s0[x] for h in s1}


def runners(n: int, rng: np.random.Generator) -> dict:
    return {h: float(np.round(rng.uniform(1.6, 40.0), 1)) for h in range(1, n + 1)}


# --------------------------------------------------------------------------- DoD 1: scratch dating


def _dating_races() -> tuple[tuple[Race, ...], dict, set]:
    """Races whose scratches the test dates by hand: (races, {(race, horse): minutes}, undated)."""
    rng = np.random.default_rng(3)
    b = runners(6, rng)

    def snap(m, *, null=(), scr=(), stale=()):
        win = {h: (None if h in null else (3.0 if h in stale else o)) for h, o in b.items()}
        return Snap(m, win, scratched=frozenset(scr))

    # R1: horse 3 shows scratch text with a stale price at T-20, its price turns null at T-16;
    # horse 5's price is null from T-20 without scratch text (unpriced, not scratched).
    r1 = Race(
        rid(1),
        (
            snap(MORNING_MIN),
            snap(30),
            snap(20, scr={3}, stale={3}, null={5}),
            snap(16, scr={3}, null={3, 5}),
            snap(11, scr={3}, null={3, 5}),
            snap(6, scr={3}, null={3, 5}),
        ),
    )
    # R2 (its own post): horse 2 priced on the eve board, null and scratched from the morning;
    # horse 4 null and scratched from the race's first capture: no board shows it turn.
    post2 = POST + pd.Timedelta(minutes=35)
    r2 = Race(
        rid(2),
        (
            snap(EVE_MIN, scr={4}, null={4}),
            snap(MORNING_MIN, scr={2, 4}, null={2, 4}),
            snap(45, scr={2, 4}, null={2, 4}),
            snap(11, scr={2, 4}, null={2, 4}),
        ),
        post=post2,
    )
    # R3: horse 1 turns null and scratched on the race's last capture, T-6.
    post3 = POST + pd.Timedelta(minutes=70)
    r3 = Race(rid(3), (snap(MORNING_MIN), snap(40), snap(11), snap(6, scr={1}, null={1})), post3)
    # R4: horse 6 turns at T-37 (a capture between T-60 and T-11), horse 2 at T-9.
    r4 = Race(
        rid(4),
        (
            snap(MORNING_MIN),
            snap(52),
            snap(37, scr={6}, null={6}),
            snap(23, scr={6}, null={6}),
            snap(9, scr={2, 6}, null={2, 6}),
            snap(6, scr={2, 6}, null={2, 6}),
        ),
    )
    expected = {
        (rid(1), 3): 16.0,
        (rid(2), 2): MORNING_MIN,
        (rid(3), 1): 6.0,
        (rid(4), 6): 37.0,
        (rid(4), 2): 9.0,
    }
    undated = {(rid(1), 5), (rid(2), 4)}
    return (r1, r2, r3, r4), expected, undated


def test_a_scratch_is_dated_at_its_first_null_board():
    races, expected, undated = _dating_races()
    post = {r.race_id: r.post for r in races}
    for seed in (None, 1, 2):
        got = dated(am.scratch_times(panel(*races, seed=seed)))
        assert set(got) == set(expected), (seed, sorted(got))
        assert not set(got) & undated
        for (race, h), minutes in expected.items():
            row = got[(race, h)]
            assert float(row["scratch_min_to_post"]) == pytest.approx(minutes), (race, h)
            assert pd.Timestamp(row["scratch_utc"]) == post[race] - pd.Timedelta(minutes=minutes)
            assert str(row["horse_id"]) == f"{race}-H{h}"

    # A race without a scratch dates nothing; each race is dated on its own boards.
    one = dated(am.scratch_times(panel(races[3])))
    assert set(one) == {(rid(4), 6), (rid(4), 2)}
    clean = Race(rid(9), (Snap(MORNING_MIN, {1: 2.0, 2: 3.0}), Snap(11, {1: 2.1, 2: 2.9})))
    assert len(am.scratch_times(panel(clean))) == 0


def test_scratch_times_are_written_privately_by_year(tmp_path, monkeypatch):
    data_dir = tmp_path / "data"
    monkeypatch.setenv(paths.DATA_DIR_VAR, str(data_dir))
    races, expected, _ = _dating_races()
    times = am.scratch_times(panel(*races, seed=4))
    path = am.write_scratch_times(times, year=2019)
    want = data_dir / "features" / "japan" / "scratch_times" / "2019.parquet"
    assert path == want and want.is_file()
    back = dated(pd.read_parquet(want))
    assert set(back) == set(expected)
    for key, minutes in expected.items():
        assert float(back[key]["scratch_min_to_post"]) == pytest.approx(minutes)


# --------------------------------------------------------------------------- DoD 2: no look-ahead


def _lookahead_races() -> tuple[Race, ...]:
    rng = np.random.default_rng(11)
    out = []
    # A: late scratch of horse 2 at T-25; B: horse 4 at T-8 (known at T-6 only); C: eight runners,
    # horse 8 out at T-11 exactly (the checkpoint's own board); D: a weight-move race, no scratch.
    plans = {1: (7, 2, 25.0), 2: (8, 4, 8.0), 3: (8, 8, 11.0), 4: (9, None, None)}
    for n, (size, x, at) in plans.items():
        b = runners(size, rng)
        snaps = []
        for m in (MORNING_MIN, 60, 55, 50, 40, 25, 18, 11, 8, 6):
            win = {h: round(o * (1.0 + 0.01 * ((h + int(m)) % 7)), 2) for h, o in b.items()}
            out_now = x is not None and m <= at
            if out_now:
                win[x] = None
            snaps.append(Snap(m, win, scratched=frozenset({x}) if out_now else frozenset()))
        out.append(Race(rid(10 + n), tuple(snaps)))
    return tuple(out)


def _with_late_changes(race: Race, k: int) -> Race:
    """`race` with every capture stamped after post - k min repriced, and two new captures after
    it on which another horse turns null and scratched."""
    kept = [s for s in race.snaps if s.minutes >= k]
    late = []
    for s in race.snaps:
        if s.minutes >= k:
            continue
        win = {
            h: None if o is None else round(o * (2.5 if h % 2 else 0.5), 1)
            for h, o in s.win.items()
        }
        late.append(Snap(s.minutes, win, scratched=s.scratched, pool=s.pool * 2))
    now = kept[-1]
    victim = max(h for h, o in now.win.items() if o is not None and h not in now.scratched)
    flipped = {
        h: None if o is None else round(o * (0.4 if h % 2 else 1.9), 1) for h, o in now.win.items()
    }
    late.append(Snap(k - 0.5, flipped, scratched=now.scratched, pool=now.pool * 3))
    gone = {**flipped, victim: None}
    late.append(Snap(k - 0.02, gone, scratched=now.scratched | {victim}, pool=now.pool * 4))
    return Race(race.race_id, (*kept, *late), post=race.post)


def test_features_read_only_the_boards_available_by_the_checkpoint():
    races = _lookahead_races()
    a, b, c, d = (r.race_id for r in races)
    for k in (11, 6):
        base = features(panel(*races), k)
        changed = tuple(_with_late_changes(r, k) for r in races)
        whole = panel(*changed, seed=k)
        # scratch times dated on the whole day's boards, later scratches included
        after = features(whole, k, times=am.scratch_times(whole))
        assert list(after.index) == list(base.index), k
        cols = list(am.FEATURES)
        pd.testing.assert_frame_equal(
            base[cols].astype(float), after[cols].astype(float), check_exact=False, rtol=1e-12
        )

    at11, at6 = features(panel(*races), 11), features(panel(*races), 6)
    # A's scratch at T-25 is known at both checkpoints; horse 2 has no row.
    for got in (at11, at6):
        assert 2 not in set(got.loc[a].index)
        assert (got.loc[a, "late_scratch"] == 1.0).all()
    # B's scratch at T-8: at T-11 horse 4 still runs and nothing is late; at T-6 it is out.
    assert 4 in set(at11.loc[b].index)
    assert (at11.loc[b, "late_scratch"] == 0.0).all()
    assert at11.loc[b, "win_scratch_absorbed"].isna().all()
    assert 4 not in set(at6.loc[b].index)
    assert (at6.loc[b, "late_scratch"] == 1.0).all()
    # C's scratch is on the board stamped at post - 11 min: read at T-11, the field is down to 7.
    assert 8 not in set(at11.loc[c].index)
    assert (at11.loc[c, "late_scratch"] == 1.0).all()
    assert (at11.loc[c, "field_8_to_7"] == 1.0).all()
    # D has no scratch.
    assert (at11.loc[d, "late_scratch"] == 0.0).all()
    assert at11.loc[d, "win_scratch_absorbed"].isna().all()


# --------------------------------------------------------------------------- DoD 2: the features


def _hand_race() -> Race:
    """Five runners; on the T-40 board shares .4 .2 .2 .1 .1 (prices x 0.8, a takeout the shares
    remove), horse 2 turns null and scratched at T-25 and the other four then hold .5 .25 .125
    .125. The morning board differs, so a base read there gives other values."""
    t = 0.8
    return Race(
        rid(21),
        (
            Snap(MORNING_MIN, {1: 3.0, 2: 3.0, 3: 6.0, 4: 9.0, 5: 12.0}),
            Snap(40, {1: 2.5 * t, 2: 5.0 * t, 3: 5.0 * t, 4: 10.0 * t, 5: 10.0 * t}),
            Snap(25, {1: 2.0 * t, 2: None, 3: 4.0 * t, 4: 8.0 * t, 5: 8.0 * t}, frozenset({2})),
            Snap(11, {1: 1.9 * t, 2: None, 3: 4.2 * t, 4: 8.0 * t, 5: 8.4 * t}, frozenset({2})),
            Snap(6, {1: 1.8 * t, 2: None, 3: 4.4 * t, 4: 7.6 * t, 5: 9.0 * t}, frozenset({2})),
        ),
    )


def _random_scratch_race(n: int, seed: int) -> tuple[Race, Snap, Snap, int]:
    """A race of 6 to 10 runners, one of them scratched from its first capture (already out), and
    one late scratch on a random window capture in (T-58, T-12); returns the race, the capture
    before the scratch, the scratch's capture and the horse."""
    rng = np.random.default_rng(seed)
    size = int(rng.integers(6, 11))
    gone_early = int(rng.integers(1, size + 1))
    x = int(rng.choice([h for h in range(1, size + 1) if h != gone_early]))
    minutes = sorted(
        {float(m) for m in rng.choice(np.arange(13, 58), size=5, replace=False)}, reverse=True
    )
    at = minutes[int(rng.integers(1, len(minutes)))]
    snaps = []
    for m in (MORNING_MIN, *minutes, 11.0, 6.0):
        win = runners(size, rng)
        win[gone_early] = None
        out = {gone_early}
        if m <= at:
            win[x] = None
            out.add(x)
        snaps.append(Snap(m, win, scratched=frozenset(out), pool=1e6 * (60 - min(m, 59))))
    i = next(j for j, s in enumerate(snaps) if s.minutes == at)
    return Race(rid(n), tuple(snaps)), snaps[i - 1], snaps[i], x


def test_late_scratch_money_redistribution():
    hand = _hand_race()
    want = {1: 0.5, 3: 0.25, 4: 0.125, 5: 0.125}
    for k in (11, 6):
        got = features(panel(hand, seed=k), k)
        assert set(got.loc[hand.race_id].index) == set(want)
        for h, share in want.items():
            assert value(got, hand.race_id, h, "late_scratch") == 1.0
            assert value(got, hand.race_id, h, "win_scratch_absorbed") == pytest.approx(
                share, rel=1e-5
            ), (k, h)

    # Random races: the capture just before the scratch and the scratch's own, never now's.
    drawn = [_random_scratch_race(30 + i, seed=100 + i) for i in range(6)]
    races = [r for r, *_ in drawn]
    for k in (11, 6):
        got = features(panel(*races, seed=k), k)
        for race, before, at, x in drawn:
            ref = ref_absorbed(before, at, x)
            rows = got.loc[race.race_id]
            assert set(rows.index) == set(ref), race.race_id
            assert rows["win_scratch_absorbed"].sum() == pytest.approx(1.0, abs=1e-6)
            assert (rows["late_scratch"] == 1.0).all()
            for h, v in ref.items():
                assert float(rows.loc[h, "win_scratch_absorbed"]) == pytest.approx(
                    v, rel=1e-5, abs=1e-7
                ), (race.race_id, k, h)

    # A scratch dated on the morning board is not late: no absorption measured.
    rng = np.random.default_rng(5)
    b = runners(6, rng)
    morning_scr = Race(
        rid(40),
        (
            Snap(EVE_MIN, dict(b)),
            Snap(MORNING_MIN, {**b, 3: None}, frozenset({3})),
            Snap(30, {**b, 3: None}, frozenset({3})),
            Snap(11, {**b, 3: None}, frozenset({3})),
            Snap(6, {**b, 3: None}, frozenset({3})),
        ),
    )
    assert dated(am.scratch_times(panel(morning_scr)))  # premise: it is dated
    for k in (11, 6):
        got = features(panel(morning_scr), k)
        assert (got.loc[morning_scr.race_id, "late_scratch"] == 0.0).all()
        assert got.loc[morning_scr.race_id, "win_scratch_absorbed"].isna().all()

    # A scratch dated at T-8 is measured at T-6 from the T-11 board to the T-8 board.
    rng = np.random.default_rng(6)
    snaps = []
    for m in (MORNING_MIN, 30.0, 11.0, 8.0, 6.0):
        win = runners(7, rng)
        out = frozenset({5}) if m <= 8 else frozenset()
        if out:
            win[5] = None
        snaps.append(Snap(m, win, scratched=out))
    late8 = Race(rid(41), tuple(snaps))
    got = features(panel(late8), 6)
    for h, v in ref_absorbed(snaps[2], snaps[3], 5).items():
        assert value(got, late8.race_id, h, "win_scratch_absorbed") == pytest.approx(v, rel=1e-5)


def _weight_race(n: int, minutes, seed: int) -> Race:
    rng = np.random.default_rng(seed)
    return Race(rid(n), tuple(Snap(m, runners(7, rng)) for m in minutes))


def test_weight_announcement_move_spans_t70_to_t50():
    # W1: the frame's panel (no capture between the morning and T-60): base the morning, end T-50.
    w1 = _weight_race(50, (MORNING_MIN, 60, 55, 50, 45, 30, 11, 6), seed=1)
    # W2: captures at T-75 and T-52 bracket the announcement: base T-75 (not T-65), end T-52.
    w2 = _weight_race(51, (MORNING_MIN, 75, 65, 52, 48, 11, 6), seed=2)
    # W3: no capture at or before T-70: no move.
    w3 = _weight_race(52, (60, 30, 11, 6), seed=3)
    cases = {w1.race_id: (w1, MORNING_MIN, 50), w2.race_id: (w2, 75, 52)}
    for k in (11, 6):
        got = features(panel(w1, w2, w3, seed=k), k)
        for race_id, (race, base_m, end_m) in cases.items():
            base = next(s for s in race.snaps if s.minutes == base_m)
            end = next(s for s in race.snaps if s.minutes == end_m)
            for h in race.snaps[-1].win:
                want = math.log(f32(end.win[h]) / f32(base.win[h]))
                assert value(got, race_id, h, "win_weight_move") == pytest.approx(
                    want, rel=1e-5, abs=1e-7
                ), (race_id, k, h)
        assert got.loc[w3.race_id, "win_weight_move"].isna().all()


# --------------------------------------------------------------------------- the Place rule


def _field_race(n: int, size: int, steps: dict, *, gone_first=(), eve: bool = False) -> Race:
    """`size` runners on boards at the morning, T-30, T-20, T-16, T-11, T-8 and T-6 (the eve
    first, with `eve`); `steps` maps a horse to the minutes from which it is null and scratched;
    `gone_first` are out from the first capture on."""
    rng = np.random.default_rng(n)
    base = runners(size, rng)
    snaps = []
    boards = (MORNING_MIN, 30.0, 20.0, 16.0, 11.0, 8.0, 6.0)
    for m in (EVE_MIN, *boards) if eve else boards:
        out = set(gone_first) | {h for h, at in steps.items() if m <= at}
        win = {h: (None if h in out else o) for h, o in base.items()}
        snaps.append(Snap(m, win, scratched=frozenset(out)))
    return Race(rid(n), tuple(snaps))


def test_eight_to_seven_runner_crossing_flag():
    cases = [
        # (race, flag at T-11, flag at T-6)
        (_field_race(60, 8, {3: 20}), 1.0, 1.0),  # 8 -> 7 at T-20
        (_field_race(61, 9, {2: 20}), 0.0, 0.0),  # 9 -> 8: three places still
        (_field_race(62, 8, {}), 0.0, 0.0),  # 8 throughout
        (_field_race(63, 8, {5: 8}), 0.0, 1.0),  # 8 -> 7 at T-8: after T-11
        (_field_race(64, 9, {1: 30, 7: 16}), 1.0, 1.0),  # 9 -> 8 -> 7
        (_field_race(65, 7, {4: 20}), 0.0, 0.0),  # 7 -> 6: two places already
        (_field_race(66, 9, {2: 20}, gone_first=(9,)), 1.0, 1.0),  # 9 listed, 8 ran, then 7
        (_field_race(67, 8, {}, gone_first=(1,)), 0.0, 0.0),  # 8 listed, 7 from the first board
        (_field_race(68, 10, {2: 30, 6: 11}), 0.0, 0.0),  # 10 -> 9 -> 8
        # 8 on the eve board, 7 from the morning: a scratch before T-60 still crosses
        (_field_race(69, 8, {6: MORNING_MIN}, eve=True), 1.0, 1.0),
    ]
    races = [r for r, *_ in cases]
    for k, col in ((11, 1), (6, 2)):
        got = features(panel(*races, seed=k), k)
        for case in cases:
            race, flag = case[0], case[col]
            flags = got.loc[race.race_id, "field_8_to_7"]
            assert len(flags) > 0 and (flags == flag).all(), (race.race_id, k, flags.tolist())


# --------------------------------------------------------------------------- DoD 3, 4: the member


def _forbid_holdout(mp: pytest.MonkeyPatch) -> None:
    def never(*args, **kwargs):
        raise AssertionError("LockedHoldout.open was called")

    mp.setattr(holdout_module.LockedHoldout, "open", never)


def test_member_export_joins_in_stacking(tmp_path, monkeypatch):
    """The family's spec, and its confirmation members board_absorption_v1-t<k> and
    board_absorption_v1-placebo-t<k> written under the members folder in the harness's format,
    joining through stacking.join_members on every scored row."""
    spec = am.mining_spec()
    assert spec.family_id == FAMILY and spec.ticket == 829 and spec.member == MEMBER
    assert tuple(spec.features) == tuple(am.FEATURES)
    assert set(NAMED) <= set(spec.features)
    assert any("going" in name for name in spec.features), "a going-change feature"
    assert tuple(spec.checkpoints) == (11, 6) and spec.discovery_end == date(2019, 12, 31)
    assert am.FAMILY == FAMILY and am.MEMBER == MEMBER

    data_dir = tmp_path / "data"
    monkeypatch.setenv(paths.DATA_DIR_VAR, str(data_dir))
    _forbid_holdout(monkeypatch)
    frame = C.make_frame()  # #808's synthetic harness frame, its planted features
    spec = am.mining_spec(features=C.NAMES, seed=11)
    assert spec.family_id == FAMILY and spec.features == C.NAMES and spec.seed == 11
    registry = Registry(tmp_path / "registry.jsonl", holdout_log=tmp_path / "holdout.jsonl")
    discovery = mining.discover(
        C.early(frame), spec, registry=registry, out_dir=data_dir / "reports"
    )
    assert C.survivor_set(discovery) == C.SURVIVORS  # premise
    registry.freeze_family(
        f"{FAMILY}-confirmation", mining.confirmation_spec(spec, discovery, n_boot=200)
    )

    result = am.confirm(
        frame,
        spec,
        discovery,
        registry=registry,
        out_dir=data_dir / "reports" / "mining",
        n_boot=200,
    )
    assert isinstance(result, mining.Confirmation)
    named = {
        (str(r), int(cp)): str(m)
        for r, cp, m in result.table[["run", "checkpoint", "member"]].itertuples(index=False)
    }
    assert named == MEMBERS
    records = [r for r in registry.records() if r.family_id == f"{FAMILY}-confirmation"]
    assert {(r.params["run"], r.params["checkpoint"], r.params["member"]) for r in records} == {
        (run, cp, m) for (run, cp), m in MEMBERS.items()
    }
    members_dir = data_dir / "features" / "japan" / "members"
    assert sorted(result.members) == sorted(MEMBERS.values()), "rows and placebo exported"
    for name, path in result.members.items():
        assert path.parent == members_dir and path.is_file(), name
    assert all(p.stem.startswith(MEMBER) for p in members_dir.glob("*.parquet"))

    exports = []
    for name, path in result.members.items():
        preds = pd.read_parquet(path)
        assert len(preds) > 0, name
        assert set(C.STACKING_COLUMNS) <= set(preds.columns), name
        assert set(preds["member"].astype(str)) == {name}
        exports.append(preds[list(C.STACKING_COLUMNS)].astype({"race_id": str, "horse_id": str}))
    predictions = pd.concat(exports, ignore_index=True)

    late = np.array([d > C.DISCOVERY_END for d in frame["race_date"]])
    scored = frame.loc[late]
    keys = set(zip(scored["race_id"].astype(str), scored["horse_id"].astype(str), strict=True))
    rows = frame[["race_id", "horse_id", "race_date"]].drop_duplicates(["race_id", "horse_id"])
    rows = rows.astype({"race_id": str, "horse_id": str}).reset_index(drop=True)
    folds = [
        f
        for f in walk_forward(rows["race_date"], scheme=load_country_scheme("japan"))
        if f.test_start > C.DISCOVERY_END
    ]
    assert [f.test_start for f in folds] == list(C.QUARTERS)
    names = sorted(MEMBERS.values())
    level2 = stacking.join_members(rows, folds, predictions, members=names)
    assert len(level2.frame) == len(keys), "every scored row joins with every member"
    assert len(level2.provenance) == len(keys) * len(names)
    assert all(len(f.test_idx) for f in level2.folds)
    # D9's five seasons cannot hold on three synthetic quarters; the provenance is the check.
    assert len(stacking.check_level2(level2, min_seasons=0)) == len(folds)


def test_the_absorption_command_has_discover_freeze_and_confirm():
    from typer.testing import CliRunner

    from horsetrack.cli import app

    runner = CliRunner()
    group = ["japan", "mining", "absorption"]
    assert runner.invoke(app, [*group, "--help"]).exit_code == 0
    for sub in ("discover", "freeze", "confirm"):
        result = runner.invoke(app, [*group, sub, "--help"])
        assert result.exit_code == 0, (sub, result.output)
    assert runner.invoke(app, [*group, "no-such-stage"]).exit_code != 0
