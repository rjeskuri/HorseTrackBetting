"""Ticket #810: money flow against the stock, the board member `board_flow_v1` (epic #790).

Contract pinned here (the coder implements what these tests call), in
``horsetrack.countries.japan.research.money_flow``:

``flow_features(panel: pd.DataFrame, *, checkpoint: int) -> pd.DataFrame``

- ``panel`` is the capture panel in the shape ``frame.blocks.captures.load_captures`` returns
  (#899): one row per (race_id, horse_no, stamp_utc) with horse_id, kind ('eve', 'morning' or
  'window'), avail_utc (stamp_utc + the board lag), min_to_post, win_odds, place_lo, place_hi,
  scratched and the four pool totals (win_pool_yen, place_pool_yen, bracket_pool_yen,
  quinella_pool_yen). A race's post is stamp_utc + min_to_post. Rows come in any order.
- Readable at checkpoint k: the captures stamped at or before post - k min (min_to_post >= k), the
  board ``board.snapshot.history_checkpoint`` names T-k (seen at post - k min + lag_s, so a
  capture's avail_utc may be after post - k min); a capture stamped later is never read. "Now" is
  the latest readable capture of the race.
- Output: one row per (race_id, horse_no) that is not scratched on the board now, for every race
  with a readable capture; columns ``KEYS`` (checkpoint = k) and ``FEATURE_COLUMNS`` below. For
  each pool p in (win, place), O the horse's price (Win: win_odds; Place: place_lo) and P the
  pool total (win_pool_yen; place_pool_yen), the share is s = (1/O) / sum(1/O) over the race's
  runners not scratched on the board now:
  - ``p_yen``: P_now x s_now (so it sums to P_now over the race);
  - ``p_flow_share_w``, ``p_flow_stock_w`` (w in 5, 15, 60): base = the latest capture stamped at
    or before post - k - w min; new money N = P_now - P_base; flow share = (P_now s_now - P_base
    s_base) / N; flow/stock = flow share / s_base. NaN when there is no base, and when the base
    is the now capture itself (no new money in the window);
  - ``p_overnight_flow_share``, ``p_overnight_flow_stock``: the same from the 'eve' capture (the
    evening close) to the 'morning' capture (the first morning board); NaN without either;
  - ``p_slope_30``, ``p_curvature_30``: over the captures stamped in [post - k - 30, post - k],
    ends included, the least-squares slope of ln O on time in minutes, and the second derivative
    (2c) of the least-squares quadratic ln O = a + b t + c t^2;
  - ``p_shortenings``: the number of consecutive captures, ending now, whose O is below the
    capture's before (the tests never put a tie inside a counted run);
  - ``p_became_fav``, ``p_lost_fav``: 1.0 when the horse has the lowest O now and did not on the
    morning capture, resp. had it on the morning capture and does not now; else 0.0;
  - ``p_min_since_max_move``, ``p_max_move_per_new_money``: among the steps between consecutive
    captures both stamped in [post - k - 60, post - k], the one with the largest |delta ln O|:
    the minutes from its later stamp to post - k, and its signed delta ln O over the pool's
    growth on that step, (P_after - P_before) / P_before.

The mining family (``research/mining.py``, #807/#808):

- ``FAMILY == "japan-mining-money-flow-v1"``, ``MEMBER == "board_flow_v1"``;
  ``mining_spec(**overrides) -> MiningSpec``: family_id FAMILY, ticket 810, features every name
  of FEATURE_COLUMNS, checkpoints (11, 6), discovery_end 2019-12-31; overrides replace fields.
- ``confirm(frame, spec, discovery, *, registry, out_dir, n_boot=1000) -> mining.Confirmation``:
  ``mining.confirm`` on that spec (``<family_id>-confirmation`` frozen by the caller), its
  members named ``board_flow_v1-t<k>`` (real run) and ``board_flow_v1-placebo-t<k>`` (placebo)
  in the table, the registry records and the files ``features/japan/members/<member>.parquet``
  under the data directory, which hold only these members.
- ``horsetrack japan mining money-flow discover|freeze|confirm``.

The harness frame (outline step 2):

``harness_frame(features, *, boards, labels, nowcasts) -> pd.DataFrame``

- ``features``: ``flow_features`` rows of one or more checkpoints (KEYS and feature columns);
  ``boards``: race_id, horse_id, checkpoint, win_odds (the Win price on the T-k board, as the
  board_t11 / board_t6 blocks hold it); ``labels``: one row per runner, race_id, horse_id,
  race_date, meeting_id, won, y_final_win_odds, y_win_dividend (the y_price block's names; null
  for a scratched runner's odds and a loser's dividend); ``nowcasts``: anything with
  ``nowcast_for(race_date)`` (``FoldNowcasts``), returning a ``NowcastV0`` or raising KeyError.
- One row per (race_id, horse_id, checkpoint) of ``features``, with the columns ``mining.discover``
  and ``mining.confirm`` read: race_id, horse_id, race_date, meeting_id, checkpoint, won (bool),
  ln_q_final, ln_q_proj, win_dividend, era_pre_reform (bool) and every feature column unchanged.
- ln_q_final: ln of (1/O_final) normalised over the race's runners with a final Win price.
- ln_q_proj: the race's T-k Win board projected by its fold's nowcast, O_proj = max(1, exp(ln O_k
  + mu)), mu = ``cell("WIN", k, band_of(O_k, bands)).mu``, then ln of (1/O_proj) normalised over
  the race's runners on that board (rounding O_proj to two decimals, as the ladder's projector
  does, is within the tolerance); NaN for every row of a race whose date ``nowcast_for`` refuses.
- win_dividend: y_win_dividend; era_pre_reform: race_date before 2014-06-07 (D10).
- #1067: a ``features`` row is a decision row: a runner on the T-k board whose label has no final
  Win price (scratched after T-k) is kept, with ``starter`` False (bool; True for every runner
  with a final Win price), won False, ln_q_final and win_dividend NaN, and its ln_q_proj and
  features as known at T-k; ln_q_final is normalised over the race's starters only. Making only
  that change to a runner's label leaves every row's ln_q_proj and features unchanged. A race
  with no starter (no result in the store yet) has no outcome and no row.

Every value is made up (D21); the data directory is a temp directory.
"""

from __future__ import annotations  # noqa: I001 (mining_confirm_support sorts as third-party)

import math
from dataclasses import dataclass, field
from datetime import date

import numpy as np
import pandas as pd
import pytest

import mining_confirm_support as C
import mining_discovery_support as S
from horsetrack.core import paths
from horsetrack.core.eval import holdout as holdout_module
from horsetrack.core.eval.folds import load_country_scheme, walk_forward
from horsetrack.core.eval.registry import Registry
from horsetrack.countries.japan.frame.blocks.captures import load_captures
from horsetrack.countries.japan.board.snapshot import DecisionGrid
from horsetrack.countries.japan.models import stacking
from horsetrack.countries.japan.models.v0.nowcast import DriftCell, NowcastV0, band_of
from horsetrack.countries.japan.research import mining
from horsetrack.countries.japan.research import money_flow

KEYS = ("race_id", "horse_no", "horse_id", "checkpoint")
POOLS = ("win", "place")
WINDOWS = (5, 15, 60)
_PER_POOL = (
    "yen",
    *(f"flow_share_{w}" for w in WINDOWS),
    *(f"flow_stock_{w}" for w in WINDOWS),
    "overnight_flow_share",
    "overnight_flow_stock",
    "slope_30",
    "curvature_30",
    "shortenings",
    "became_fav",
    "lost_fav",
    "min_since_max_move",
    "max_move_per_new_money",
)
FEATURE_COLUMNS = tuple(f"{p}_{name}" for p in POOLS for name in _PER_POOL)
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
FAMILY = "japan-mining-money-flow-v1"
MEMBERS = {
    ("real", 11): "board_flow_v1-t11",
    ("real", 6): "board_flow_v1-t6",
    ("placebo", 11): "board_flow_v1-placebo-t11",
    ("placebo", 6): "board_flow_v1-placebo-t6",
}

POST = pd.Timestamp("2019-06-01 06:40", tz="UTC")  # 15:40 JST
EVE = pd.Timestamp("2019-05-31 11:00", tz="UTC")  # 20:00 JST the evening before
MORNING = pd.Timestamp("2019-05-31 22:30", tz="UTC")  # 07:30 JST on the race day
LAG_S = 45  # avail_utc = stamp_utc + 45 s: the T-11 board is seen after post - 11 min
UTC = "datetime64[us, UTC]"


# --------------------------------------------------------------------------- synthetic panel


def _place_lo(odds: float | None) -> float | None:
    return None if odds is None else 1.0 + (odds - 1.0) * 0.25


@dataclass(frozen=True)
class Snap:
    """One capture of a race: `minutes` before its post, Win prices by horse (None: unpriced),
    Place lows (None: derived from Win, monotone), the pools and the horses scratched on it."""

    minutes: float
    win: dict
    win_pool: float
    place: dict | None = None
    place_pool: float | None = None
    scratched: frozenset = frozenset()
    kind: str = "window"

    def odds(self, pool: str) -> dict:
        if pool == "win":
            return dict(self.win)
        if self.place is not None:
            return dict(self.place)
        return {h: _place_lo(o) for h, o in self.win.items()}

    def total(self, pool: str) -> float:
        if pool == "win":
            return float(self.win_pool)
        return float(self.place_pool if self.place_pool is not None else 0.45 * self.win_pool)


def eve(post: pd.Timestamp = POST) -> float:
    return (post - EVE).total_seconds() / 60


def morning(post: pd.Timestamp = POST) -> float:
    return (post - MORNING).total_seconds() / 60


@dataclass(frozen=True)
class Race:
    race_id: str
    snaps: tuple
    post: pd.Timestamp = POST
    horse_ids: dict = field(default_factory=dict)

    def horse_id(self, h: int) -> str:
        return self.horse_ids.get(h, f"{self.race_id}-H{h}")


def panel(*races: Race, seed: int | None = None) -> pd.DataFrame:
    """The races' captures in the capture panel's columns and dtypes; rows shuffled with `seed`."""
    rows = []
    for race in races:
        for snap in race.snaps:
            stamp = race.post - pd.Timedelta(minutes=snap.minutes)
            place = snap.odds("place")
            for h, o in snap.win.items():
                lo = place.get(h)
                rows.append(
                    {
                        "race_id": race.race_id,
                        "horse_no": h,
                        "stamp_utc": stamp,
                        "horse_id": race.horse_id(h),
                        "kind": snap.kind,
                        "avail_utc": stamp + pd.Timedelta(seconds=LAG_S),
                        "min_to_post": float(snap.minutes),
                        "win_odds": np.nan if o is None else o,
                        "place_lo": np.nan if lo is None else lo,
                        "place_hi": np.nan if lo is None else lo * 1.6,
                        "scratched": h in snap.scratched,
                        "win_pool_yen": snap.total("win"),
                        "place_pool_yen": snap.total("place"),
                        "bracket_pool_yen": 0.3 * snap.win_pool,
                        "quinella_pool_yen": 1.7 * snap.win_pool,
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


def features(frame: pd.DataFrame, k: int) -> pd.DataFrame:
    """`flow_features` at T-k, keyed by (race_id, horse_no)."""
    out = money_flow.flow_features(frame, checkpoint=k)
    assert isinstance(out, pd.DataFrame)
    missing = [c for c in (*KEYS, *FEATURE_COLUMNS) if c not in out.columns]
    assert not missing, f"flow_features lacks {missing}"
    keyed = out.assign(race_id=out["race_id"].astype(str), horse_no=out["horse_no"].astype(int))
    assert not keyed.duplicated(["race_id", "horse_no"]).any(), "one row per (race, horse)"
    return keyed.set_index(["race_id", "horse_no"]).sort_index()


def value(frame: pd.DataFrame, race: str, horse: int, column: str) -> float:
    return float(frame.loc[(race, horse), column])


def same(a: pd.DataFrame, b: pd.DataFrame) -> None:
    cols = list(FEATURE_COLUMNS)
    pd.testing.assert_frame_equal(
        a[cols].astype(float), b[cols].astype(float), check_exact=False, rtol=1e-12, atol=1e-12
    )


# --------------------------------------------------------------------------- reference maths


def f32(x: float) -> float:
    return float(np.float32(x))


def ref_shares(snap: Snap, pool: str, out: set) -> dict:
    inv = {h: 1.0 / f32(o) for h, o in snap.odds(pool).items() if h not in out and o is not None}
    total = sum(inv.values())
    return {h: v / total for h, v in inv.items()}


def ref_flow(base: Snap, now: Snap, pool: str, out: set = frozenset()) -> dict:
    """{horse: (flow share, flow/stock)} from `base` to `now`."""
    s0, s1 = ref_shares(base, pool, out), ref_shares(now, pool, out)
    p0, p1 = base.total(pool), now.total(pool)
    flows = {}
    for h in s1:
        share = (p1 * s1[h] - p0 * s0[h]) / (p1 - p0)
        flows[h] = (share, share / s0[h])
    return flows


def readable(race: Race, k: int) -> list[Snap]:
    """The captures readable at T-k, oldest first."""
    return sorted((s for s in race.snaps if s.minutes >= k), key=lambda s: -s.minutes)


def now_of(race: Race, k: int) -> Snap:
    """The board now at T-k: the latest readable capture."""
    return readable(race, k)[-1]


def base_of(race: Race, k: int, w: int) -> Snap | None:
    older = [s for s in readable(race, k) if s.minutes >= k + w]
    return older[-1] if older else None


def ref_trend(race: Race, k: int, pool: str, h: int) -> tuple[float, float]:
    snaps = [s for s in readable(race, k) if s.minutes <= k + 30]
    t = np.array([-s.minutes for s in snaps])
    y = np.log([f32(s.odds(pool)[h]) for s in snaps])
    return float(np.polyfit(t, y, 1)[0]), float(2.0 * np.polyfit(t, y, 2)[0])


def ref_max_move(race: Race, k: int, pool: str, h: int) -> tuple[float, float]:
    snaps = [s for s in readable(race, k) if s.minutes <= k + 60]
    steps = []
    for before, after in zip(snaps, snaps[1:], strict=False):
        move = math.log(f32(after.odds(pool)[h]) / f32(before.odds(pool)[h]))
        growth = (after.total(pool) - before.total(pool)) / before.total(pool)
        steps.append((abs(move), after.minutes - k, move / growth))
    steps.sort(reverse=True)
    assert steps[0][0] - steps[1][0] > 1e-4, "premise: one step is the largest move"
    return steps[0][1], steps[0][2]


# --------------------------------------------------------------------------- the races

# The ticket's race: Win 10M at T-16 with horse 1 at share 0.10, 14M at T-11 at share 0.12.
R1 = Race(
    "R1",
    (
        Snap(
            16,
            {1: 8.0, 2: 2.0, 3: 3.2, 4: 3.2},  # shares 0.10, 0.40, 0.25, 0.25
            10_000_000,
            place={1: 2.4, 2: 1.2, 3: 1.6, 4: 1.6},
            place_pool=4_000_000,
        ),
        Snap(
            11,
            {1: 6.0, 2: 1.44, 3: 0.72 / 0.23, 4: 4.8},  # shares 0.12, 0.50, 0.23, 0.15
            14_000_000,
            place={1: 2.0, 2: 1.1, 3: 1.7, 4: 1.9},
            place_pool=5_500_000,
        ),
    ),
)


def _random_race(race_id: str, post: pd.Timestamp, minutes, pools, *, seed: int) -> Race:
    rng = np.random.default_rng(seed)
    n = 5
    snaps = []
    for m, pool in zip(minutes, pools, strict=True):
        kind = "window" if m <= 60 else "morning"
        win = {h: float(np.round(rng.uniform(1.5, 30.0), 1)) for h in range(1, n + 1)}
        place = {h: float(np.round(rng.uniform(1.1, 6.0), 1)) for h in range(1, n + 1)}
        snaps.append(
            Snap(
                m, win, pool, place=place, place_pool=0.4 * pool * rng.uniform(0.9, 1.1), kind=kind
            )
        )
    return Race(race_id, tuple(snaps), post=post)


# A race with a capture behind every window: at T-11 the 5-minute base is T-16, the 15-minute
# base T-26 (not T-30 nor T-20), the 60-minute base the morning; T-8 is after T-11.
R2 = _random_race(
    "R2",
    POST,
    (morning(), 30, 26, 20, 16, 11, 8),
    (1_000_000, 5_000_000, 6_000_000, 8_000_000, 9_000_000, 12_000_000, 13_000_000),
    seed=1,
)
# Another race on the same day, its own post and pools: shares never mix across races.
R3 = _random_race(
    "R3",
    POST + pd.Timedelta(minutes=35),
    (morning(POST + pd.Timedelta(minutes=35)), 27, 17, 12, 6),
    (300_000, 2_500_000, 3_100_000, 3_600_000, 4_400_000),
    seed=2,
)


# --------------------------------------------------------------------------- DoD 1: hand values


def test_flow_share_and_flow_stock_ratio_match_hand_values(tmp_path, monkeypatch):
    # Premise: the synthetic panel is in the capture panel's shape (an empty data directory).
    monkeypatch.setenv(paths.DATA_DIR_VAR, str(tmp_path / "data"))
    assert tuple(load_captures().columns) == PANEL_COLUMNS

    got = features(panel(R1, R2, R3, seed=3), 11)

    # The ticket's hand values: new money 4M, horse 1's flow 1.68M - 1.0M = 0.68M.
    hand = {
        # horse: (yen now, flow share, flow / stock)
        1: (1_680_000, 0.17, 1.7),
        2: (7_000_000, 0.75, 1.875),
        3: (3_220_000, 0.18, 0.72),
        4: (2_100_000, -0.10, -0.4),
    }
    for h, (yen, share, ratio) in hand.items():
        assert value(got, "R1", h, "win_yen") == pytest.approx(yen, rel=1e-5), h
        assert value(got, "R1", h, "win_flow_share_5") == pytest.approx(share, rel=1e-5, abs=1e-6)
        assert value(got, "R1", h, "win_flow_stock_5") == pytest.approx(ratio, rel=1e-5, abs=1e-6)
        for w in (15, 60):  # no capture 15 or 60 minutes before T-11
            assert math.isnan(value(got, "R1", h, f"win_flow_share_{w}")), (h, w)
            assert math.isnan(value(got, "R1", h, f"win_flow_stock_{w}")), (h, w)

    # Every race, pool, window and checkpoint against the reference maths.
    checked = empty = 0
    for k in (11, 6):
        got = features(panel(R1, R2, R3, seed=4 + k), k)
        for race in (R1, R2, R3):
            now = now_of(race, k)
            for pool in POOLS:
                shares = ref_shares(now, pool, set())
                yen = got.loc[race.race_id, f"{pool}_yen"]
                assert yen.sum() == pytest.approx(now.total(pool), rel=1e-9), (race.race_id, pool)
                for h, s in shares.items():
                    assert float(yen.loc[h]) == pytest.approx(now.total(pool) * s, rel=1e-6)
                for w in WINDOWS:
                    base = base_of(race, k, w)
                    for h in shares:
                        share = value(got, race.race_id, h, f"{pool}_flow_share_{w}")
                        ratio = value(got, race.race_id, h, f"{pool}_flow_stock_{w}")
                        if base is None or base is now:  # no base, or no new money since it
                            assert math.isnan(share) and math.isnan(ratio), (race.race_id, w, h)
                            empty += 1
                            continue
                        want_share, want_ratio = ref_flow(base, now, pool)[h]
                        assert share == pytest.approx(want_share, rel=1e-6, abs=1e-9), (
                            race.race_id,
                            pool,
                            k,
                            w,
                            h,
                        )
                        assert ratio == pytest.approx(want_ratio, rel=1e-6, abs=1e-9), (
                            race.race_id,
                            pool,
                            k,
                            w,
                            h,
                        )
                        checked += 1
    # 2 checkpoints x 2 pools x 3 windows over R1's 4 and R2's and R3's 5 runners: 168 values,
    # 128 against the reference and 40 NaN (R1 has no 15- or 60-minute base at either
    # checkpoint, and at T-6 its 5-minute base is its now board, T-11).
    assert (checked, empty) == (128, 40)
    # Premise: the windows read different bases (the expected values change with w and k).
    assert base_of(R2, 11, 5).minutes == 16 and base_of(R2, 11, 15).minutes == 26
    assert base_of(R2, 11, 60).kind == "morning" and base_of(R2, 6, 5).minutes == 11


# --------------------------------------------------------------------------- DoD 1: no look-ahead


def _with_late_changes(race: Race, k: int) -> Race:
    """`race` with every capture stamped after post - k min repriced and repooled, plus two new
    captures inside the last minute before T-k's stamp is passed."""
    late = []
    for s in race.snaps:
        if s.minutes >= k:
            late.append(s)
            continue
        win = {h: round(o * (3.0 if h % 2 else 0.4), 1) for h, o in s.win.items()}
        late.append(Snap(s.minutes, win, s.win_pool * 2.5, place_pool=s.total("place") * 0.5))
    now = now_of(race, k)
    flipped = {h: round(o * (0.3 if h % 2 else 2.0), 1) for h, o in now.win.items()}
    late.append(Snap(k - 0.5, flipped, now.win_pool * 4.0))
    late.append(Snap(k - 0.02, flipped, now.win_pool * 5.0, scratched=frozenset({1})))
    return Race(race.race_id, tuple(late), post=race.post)


def test_only_boards_available_by_the_checkpoint_are_read():
    r4 = Race(
        "R4",
        (
            Snap(morning(), {1: 4.0, 2: 3.0, 3: 6.0, 4: 9.0}, 800_000, kind="morning"),
            Snap(30, {1: 4.2, 2: 2.8, 3: 6.5, 4: 8.0}, 5_000_000),
            Snap(20, {1: 3.9, 2: 2.9, 3: 6.6, 4: 8.5}, 7_000_000),
            Snap(16, {1: 3.6, 2: 3.1, 3: 6.4, 4: 8.8}, 9_000_000),
            Snap(11, {1: 3.4, 2: 3.3, 3: 6.0, 4: 9.5}, 11_000_000),
            Snap(8, {1: 3.0, 2: 3.6, 3: 5.0, 4: 9.9}, 12_500_000),
            Snap(6, {1: 2.7, 2: 3.9, 3: 4.4, 4: 11.0}, 14_000_000),
            Snap(3, {1: 2.5, 2: 4.2, 3: 4.0, 4: 12.0}, 15_000_000),
        ),
    )
    # A race whose captures all come after T-11: nothing of it is readable at T-11.
    late_only = Race(
        "R9",
        (
            Snap(6, {1: 2.0, 2: 3.0, 3: 5.0}, 3_000_000),
            Snap(3, {1: 1.9, 2: 3.1, 3: 5.2}, 3_400_000),
        ),
    )
    races = (r4, R2, R3)
    for k in (11, 6):
        base = features(panel(*races, late_only), k)
        changed = tuple(_with_late_changes(r, k) for r in races)
        after = features(panel(*changed, late_only, seed=k), k)
        assert list(after.index) == list(base.index), k
        same(base, after)
        # The checkpoint's own board (stamped at post - k min, seen lag_s later) is read: changing
        # it changes the features.
        moved = []
        for r in races:
            snaps = tuple(
                Snap(
                    s.minutes,
                    {h: o * 1.5 if h == 2 else o for h, o in s.win.items()},
                    s.win_pool * 1.2,
                    place=s.place,
                    place_pool=s.place_pool,
                    kind=s.kind,
                )
                if s.minutes == now_of(r, k).minutes
                else s
                for s in r.snaps
            )
            moved.append(Race(r.race_id, snaps, post=r.post))
        other = features(panel(*moved, late_only), k)
        diff = (other["win_yen"] - base["win_yen"]).abs()
        diff = diff.loc[diff.index.get_level_values("race_id").isin([r.race_id for r in races])]
        assert len(diff) > 0 and (diff > 1.0).all(), (
            f"T-{k}: the board stamped at post - {k} min was not read"
        )

    at_11, at_6 = features(panel(late_only), 11), features(panel(late_only), 6)
    assert "R9" not in set(at_11.index.get_level_values("race_id"))
    assert set(at_6.loc["R9"].index) == {1, 2, 3}
    assert value(at_6, "R9", 1, "win_yen") == pytest.approx(
        3_000_000 * ref_shares(late_only.snaps[0], "win", set())[1], rel=1e-6
    )

    # T-6 reads what T-11 cannot: the same race, two checkpoints, other features.
    at = {k: features(panel(r4), k) for k in (11, 6)}
    assert not np.allclose(at[11]["win_yen"], at[6]["win_yen"])


# --------------------------------------------------------------------------- DoD 1: overnight


def test_overnight_flow_uses_the_evening_close_and_the_first_morning_board():
    # Eve: Win 2M, horse 1 at 0.25 (0.5M); morning: 3M at 0.30 (0.9M): new money 1M, its flow
    # 0.4M, flow share 0.40 and flow / stock 1.6.
    eve_win = {1: 3.2, 2: 1.6, 3: 0.8 / 0.15, 4: 8.0}  # shares 0.25, 0.50, 0.15, 0.10
    morning_win = {1: 0.8 / 0.30, 2: 0.8 / 0.45, 3: 0.8 / 0.15, 4: 8.0}  # 0.30, 0.45, 0.15, 0.10
    snaps = (
        Snap(
            eve(),
            eve_win,
            2_000_000,
            place={1: 1.5, 2: 1.2, 3: 2.2, 4: 3.0},
            place_pool=900_000,
            kind="eve",
        ),
        Snap(
            morning(),
            morning_win,
            3_000_000,
            place={1: 1.4, 2: 1.3, 3: 2.4, 4: 2.6},
            place_pool=1_500_000,
            kind="morning",
        ),
        Snap(30, {1: 2.2, 2: 2.0, 3: 5.0, 4: 9.0}, 9_000_000),
        Snap(11, {1: 2.0, 2: 2.3, 3: 4.5, 4: 10.0}, 14_000_000),
        Snap(6, {1: 1.8, 2: 2.5, 3: 4.6, 4: 11.0}, 16_000_000),
    )
    r5 = Race("R5", snaps)
    # The same race without an evening capture: no overnight flow, the rest still there.
    r6 = Race("R6", snaps[1:])
    hand = {1: (0.40, 1.6), 2: (0.35, 0.7), 3: (0.15, 1.0), 4: (0.10, 1.0)}

    got = {k: features(panel(r5, r6, seed=k), k) for k in (11, 6)}
    for k in (11, 6):
        for h, (share, ratio) in hand.items():
            assert value(got[k], "R5", h, "win_overnight_flow_share") == pytest.approx(
                share, rel=1e-5
            )
            assert value(got[k], "R5", h, "win_overnight_flow_stock") == pytest.approx(
                ratio, rel=1e-5
            )
        for pool in POOLS:
            want = ref_flow(snaps[0], snaps[1], pool)
            for h, (share, ratio) in want.items():
                assert value(got[k], "R5", h, f"{pool}_overnight_flow_share") == pytest.approx(
                    share, rel=1e-6
                )
                assert value(got[k], "R5", h, f"{pool}_overnight_flow_stock") == pytest.approx(
                    ratio, rel=1e-6
                )
            for h in hand:
                assert math.isnan(value(got[k], "R6", h, f"{pool}_overnight_flow_share")), (
                    k,
                    pool,
                    h,
                )
                assert math.isnan(value(got[k], "R6", h, f"{pool}_overnight_flow_stock")), (
                    k,
                    pool,
                    h,
                )
                assert value(got[k], "R6", h, f"{pool}_yen") > 0, (k, pool, h)

    # The window's boards never enter it; the evening close does.
    rewindowed = Race(
        "R5", (*snaps[:2], Snap(30, {1: 9.0, 2: 1.5, 3: 3.0, 4: 4.0}, 20_000_000), *snaps[3:])
    )
    reeve = Race(
        "R5", (Snap(eve(), {1: 5.0, 2: 1.6, 3: 4.0, 4: 6.0}, 1_200_000, kind="eve"), *snaps[1:])
    )
    cols = [f"{p}_overnight_flow_{m}" for p in POOLS for m in ("share", "stock")]
    base = features(panel(r5), 11)[cols]
    pd.testing.assert_frame_equal(features(panel(rewindowed), 11)[cols], base, rtol=1e-12)
    moved = features(panel(reeve), 11)[cols]
    assert (
        np.abs(moved["win_overnight_flow_share"] - base["win_overnight_flow_share"]) > 1e-3
    ).all()


# --------------------------------------------------------------------------- DoD 1: events

R7 = Race(
    "R7",
    (
        Snap(morning(), {1: 5.0, 2: 2.0, 3: 4.0, 4: 9.0}, 900_000, kind="morning"),
        Snap(40, {1: 6.0, 2: 2.2, 3: 4.0, 4: 8.0}, 4_000_000),
        Snap(30, {1: 5.5, 2: 2.3, 3: 4.2, 4: 7.0}, 6_000_000),
        Snap(25, {1: 5.8, 2: 2.3, 3: 4.4, 4: 6.0}, 7_000_000),
        Snap(20, {1: 4.0, 2: 2.4, 3: 4.6, 4: 6.5}, 8_000_000),
        Snap(16, {1: 2.4, 2: 2.5, 3: 4.8, 4: 7.0}, 9_500_000),  # horse 1 takes the favourite
        Snap(11, {1: 1.9, 2: 2.6, 3: 5.0, 4: 7.5}, 11_000_000),
        Snap(6, {1: 2.2, 2: 2.0, 3: 5.2, 4: 7.0}, 13_000_000),  # horse 2 takes it back
    ),
)
EVENTS = {
    # checkpoint: {horse: (shortenings, became favourite, lost favourite)}; the morning
    # favourite is horse 2. Place lows are monotone in the Win prices: the same events.
    11: {1: (3, 1, 0), 2: (0, 0, 1), 3: (0, 0, 0), 4: (0, 0, 0)},
    6: {1: (0, 0, 0), 2: (1, 0, 0), 3: (0, 0, 0), 4: (1, 0, 0)},
}


def test_became_favourite_and_consecutive_shortenings():
    for k, want in EVENTS.items():
        got = features(panel(R7, R2, seed=k), k)
        for pool in POOLS:
            for h, (short, became, lost) in want.items():
                where = (k, pool, h)
                assert value(got, "R7", h, f"{pool}_shortenings") == short, where
                assert value(got, "R7", h, f"{pool}_became_fav") == became, where
                assert value(got, "R7", h, f"{pool}_lost_fav") == lost, where
        # Exactly one favourite now in every race: at most one horse became it.
        for race_id in ("R7", "R2"):
            assert got.loc[race_id, "win_became_fav"].isin([0.0, 1.0]).all()
            assert got.loc[race_id, "win_became_fav"].sum() <= 1


# --------------------------------------------------------------------------- trend and moves

_T = (46, 41, 36, 31, 26, 21, 16, 11)
_H4 = (10.0, 9.5, 9.7, 8.0, 8.3, 8.1, 7.9, 7.0)
_POOLS7 = (8e6, 9e6, 9.5e6, 10e6, 11e6, 12e6, 14e6, 15e6)


def _trend_odds(m: float, i: int) -> dict:
    t = 11 - m  # minutes relative to T-11
    return {
        1: 20.0 if m == 46 else 4.0 * math.exp(0.02 * t),  # linear in ln O inside 30 min
        2: 3.0 * math.exp(0.01 * t + 0.001 * t * t),  # quadratic: curvature 0.002
        3: 4.0 if m > 16 else 2.0,  # one halving, landing at T-16
        4: _H4[i],
    }


R8 = Race(
    "R8",
    (
        Snap(morning(), {1: 6.0, 2: 3.0, 3: 4.0, 4: 12.0}, 700_000, kind="morning"),
        *(Snap(m, _trend_odds(m, i), _POOLS7[i]) for i, m in enumerate(_T)),
        Snap(6, {1: 3.0, 2: 3.3, 3: 1.8, 4: 6.5}, 17e6),
    ),
)


def test_ln_odds_slope_curvature_and_the_largest_move():
    got = {k: features(panel(R8, R1, seed=k), k) for k in (11, 6)}
    at = got[11]
    # Hand values at T-11.
    assert value(at, "R8", 1, "win_slope_30") == pytest.approx(0.02, abs=1e-5)
    assert value(at, "R8", 1, "win_curvature_30") == pytest.approx(0.0, abs=1e-5)
    assert value(at, "R8", 2, "win_curvature_30") == pytest.approx(0.002, abs=1e-5)
    assert value(at, "R8", 1, "win_min_since_max_move") == pytest.approx(30.0)  # T-46 -> T-41
    assert value(at, "R8", 3, "win_min_since_max_move") == pytest.approx(5.0)  # T-21 -> T-16
    assert value(at, "R8", 3, "win_max_move_per_new_money") == pytest.approx(
        math.log(0.5) / (2e6 / 12e6), rel=1e-5
    )
    assert value(at, "R8", 4, "win_min_since_max_move") == pytest.approx(20.0)  # T-36 -> T-31

    for k in (11, 6):
        for pool in POOLS:
            for h in (1, 2, 3, 4):
                slope, curve = ref_trend(R8, k, pool, h)
                since, scaled = ref_max_move(R8, k, pool, h)
                where = (k, pool, h)
                assert value(got[k], "R8", h, f"{pool}_slope_30") == pytest.approx(
                    slope, abs=1e-5
                ), where
                assert value(got[k], "R8", h, f"{pool}_curvature_30") == pytest.approx(
                    curve, abs=1e-5
                ), where
                assert value(got[k], "R8", h, f"{pool}_min_since_max_move") == pytest.approx(
                    since
                ), where
                assert value(got[k], "R8", h, f"{pool}_max_move_per_new_money") == pytest.approx(
                    scaled, rel=1e-5
                ), where
    # Premise: the window moves with the checkpoint (horse 1's T-6 price bends its fit).
    assert abs(ref_trend(R8, 6, "win", 1)[0] - 0.02) > 1e-3


# --------------------------------------------------------------------------- DoD 1: scratches


def _scratch_race(race_id: str, *, scratched_from: float | None, stale: bool) -> Race:
    """Five runners; horse 3 is scratched on every capture stamped at or after `scratched_from`
    minutes before the post (None: never), its price then None or a stale 3.0."""
    rng = np.random.default_rng(7)
    snaps = []
    for m, pool in ((morning(), 600_000), (26, 4e6), (16, 6e6), (11, 8e6), (6, 9.5e6)):
        win = {h: float(np.round(rng.uniform(1.8, 25.0), 1)) for h in range(1, 6)}
        out = scratched_from is not None and m <= scratched_from
        if out:
            win[3] = 3.0 if stale else None
        kind = "morning" if m > 60 else "window"
        snaps.append(
            Snap(m, win, pool, scratched=frozenset({3}) if out else frozenset(), kind=kind)
        )
    return Race(race_id, tuple(snaps))


def _without(race: Race, horse: int) -> Race:
    snaps = tuple(
        Snap(s.minutes, {h: o for h, o in s.win.items() if h != horse}, s.win_pool, kind=s.kind)
        for s in race.snaps
    )
    return Race(race.race_id, snaps, post=race.post)


def test_a_scratched_runner_has_no_features_and_the_shares_renormalise():
    for stale in (False, True):
        race = _scratch_race("R10", scratched_from=morning(), stale=stale)  # out on every board
        for k in (11, 6):
            got = features(panel(race, R1, seed=k), k)
            assert set(got.loc["R10"].index) == {1, 2, 4, 5}, (stale, k)
            now = now_of(race, k)
            for pool in POOLS:
                yen = got.loc["R10", f"{pool}_yen"]
                assert yen.sum() == pytest.approx(now.total(pool), rel=1e-9), (stale, k, pool)
                for h, s in ref_shares(now, pool, {3}).items():
                    assert float(yen.loc[h]) == pytest.approx(now.total(pool) * s, rel=1e-6)
            # As if it had never run: every feature of the others is the four-runner race's.
            never = features(panel(_without(race, 3), R1), k)
            same(got.loc[["R10"]], never.loc[["R10"]])

    # Scratched by T-11: no row there, the rest renormalised over four.
    race = _scratch_race("R11", scratched_from=11, stale=True)
    got = features(panel(race), 11)
    assert set(got.loc["R11"].index) == {1, 2, 4, 5}
    assert got.loc["R11", "win_yen"].sum() == pytest.approx(8e6, rel=1e-9)

    # Scratched only after T-11: at T-11 it runs, exactly as if never scratched; at T-6 it is out.
    race = _scratch_race("R12", scratched_from=6, stale=True)
    clean = _scratch_race("R12", scratched_from=None, stale=True)
    got = features(panel(race), 11)
    assert set(got.loc["R12"].index) == {1, 2, 3, 4, 5}
    same(got, features(panel(clean), 11))
    assert set(features(panel(race), 6).loc["R12"].index) == {1, 2, 4, 5}


# --------------------------------------------------------------------------- the output shape


def test_one_row_per_runner_and_the_family_spec_names_every_feature():
    got = money_flow.flow_features(panel(R1, R2, R3, R7, seed=9), checkpoint=11)
    assert set(zip(got["race_id"].astype(str), got["horse_no"].astype(int), strict=True)) == {
        (r.race_id, h) for r in (R1, R2, R3, R7) for h in r.snaps[-1].win
    }
    assert (got["checkpoint"].astype(int) == 11).all()
    ids = {(r.race_id, h): r.horse_id(h) for r in (R1, R2, R3, R7) for h in r.snaps[-1].win}
    for row in got[["race_id", "horse_no", "horse_id"]].itertuples(index=False):
        assert row.horse_id == ids[(str(row.race_id), int(row.horse_no))]

    spec = money_flow.mining_spec()
    assert isinstance(spec, mining.MiningSpec)
    assert spec.family_id == FAMILY == money_flow.FAMILY
    assert money_flow.MEMBER == "board_flow_v1"
    assert spec.ticket == 810
    assert spec.discovery_end == date(2019, 12, 31)
    assert tuple(spec.checkpoints) == (11, 6)
    assert sorted(spec.features) == sorted(FEATURE_COLUMNS)
    other = money_flow.mining_spec(features=("a", "b"), seed=5)
    assert other.features == ("a", "b") and other.seed == 5 and other.family_id == FAMILY


# --------------------------------------------------------------------------- DoD 3: stacking


def _forbid_holdout(mp: pytest.MonkeyPatch) -> None:
    def never(*args, **kwargs):
        raise AssertionError("LockedHoldout.open was called")

    mp.setattr(holdout_module.LockedHoldout, "open", never)


def test_the_member_export_joins_in_stacking(tmp_path, monkeypatch):
    data_dir = tmp_path / "data"
    monkeypatch.setenv(paths.DATA_DIR_VAR, str(data_dir))
    _forbid_holdout(monkeypatch)
    frame = C.make_frame()  # #808's synthetic harness frame, its planted features
    spec = money_flow.mining_spec(features=C.NAMES, seed=11)
    registry = Registry(tmp_path / "registry.jsonl", holdout_log=tmp_path / "holdout.jsonl")
    discovery = mining.discover(
        C.early(frame), spec, registry=registry, out_dir=data_dir / "reports"
    )
    assert C.survivor_set(discovery) == C.SURVIVORS  # premise
    registry.freeze_family(
        f"{FAMILY}-confirmation", mining.confirmation_spec(spec, discovery, n_boot=200)
    )

    result = money_flow.confirm(
        frame,
        spec,
        discovery,
        registry=registry,
        out_dir=data_dir / "reports" / "mining",
        n_boot=200,
    )
    assert isinstance(result, mining.Confirmation)
    table = result.table
    named = {
        (str(r), int(cp)): str(m)
        for r, cp, m in table[["run", "checkpoint", "member"]].itertuples(index=False)
    }
    assert named == MEMBERS
    members_dir = data_dir / "features" / "japan" / "members"
    files = sorted(members_dir.glob("*.parquet"))
    assert sorted(p.stem for p in files) == sorted(MEMBERS.values()), "only board_flow_v1's members"
    records = [r for r in registry.records() if r.family_id == f"{FAMILY}-confirmation"]
    assert {(r.params["run"], r.params["checkpoint"], r.params["member"]) for r in records} == {
        (run, cp, m) for (run, cp), m in MEMBERS.items()
    }

    exports = []
    for path in files:
        preds = pd.read_parquet(path)
        assert set(C.STACKING_COLUMNS) <= set(preds.columns), path.name
        assert set(preds["member"].astype(str)) == {path.stem}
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


# --------------------------------------------------------------------------- the harness frame

REFORM_DAY = date(2014, 6, 7)  # D10: the first race day under the reformed takeout


def _nowcast(mu: dict) -> NowcastV0:
    """A NowcastV0 with WIN cells `mu[(k, band)]` and PLACE cells far from them (a projection
    that read PLACE would miss by much more than the tolerance)."""
    cells = {}
    for (k, band), m in mu.items():
        cells[("WIN", k, band)] = DriftCell("WIN", k, band, 50, m, 0.2)
        cells[("PLACE", k, band)] = DriftCell("PLACE", k, band, 50, -m - 0.5, 0.2)
    sigma0 = {(pool, k): 0.2 for pool in ("WIN", "PLACE") for k in (11, 6)}
    return NowcastV0((2.0, 5.0), DecisionGrid((11, 6), 11), 0.0, (), sigma0, cells)


M1 = _nowcast({(11, 0): -0.4, (11, 1): 0.1, (11, 2): 0.3, (6, 0): -0.2, (6, 1): 0.05, (6, 2): 0.15})
M2 = _nowcast({(11, 0): 0.2, (11, 1): -0.3, (11, 2): -0.1, (6, 0): 0.1, (6, 1): -0.15, (6, 2): 0.0})


class Folds:
    """`FoldNowcasts`' interface: the fit of the fold holding the day, KeyError outside them."""

    spans = ((date(2020, 1, 1), date(2020, 3, 31), M1), (date(2020, 4, 1), date(2020, 6, 30), M2))

    def nowcast_for(self, race_date) -> NowcastV0:
        day = pd.Timestamp(race_date).date()
        for start, end, model in self.spans:
            if start <= day <= end:
                return model
        raise KeyError(f"{day} is in no scored fold")


HARNESS_RACES = {
    # race: (race day, meeting, {horse: (final Win odds, T-11 odds, T-6 odds)}, winner, dividend)
    "RA": (
        date(2014, 6, 1),
        "M-A",
        {1: (2.1, 2.4, 2.2), 2: (3.5, 3.2, 3.4), 3: (6.8, 7.5, 7.0), 4: (12.0, 10.5, 11.0)},
        2,
        350.0,
    ),
    "RB": (
        date(2014, 6, 7),
        "M-B",
        {1: (1.9, 2.3, 2.1), 2: (4.4, 4.1, 4.3), 3: (5.6, 6.0, 5.8)},
        1,
        190.0,
    ),
    "RC": (
        date(2020, 2, 2),
        "M-C",
        {
            1: (1.4, 1.3, 1.35),  # band 0 at both checkpoints: T-11 projects under 1.0, floored
            2: (4.2, 3.8, 4.0),
            3: (5.5, 6.2, 5.9),
            4: (9.0, 8.5, 8.8),
            5: (None, None, None),  # scratched: a label row, no board, no features
        },
        3,
        550.0,
    ),
    "RD": (
        date(2020, 5, 10),
        "M-D",
        {1: (3.1, 2.9, 3.0), 2: (2.6, 2.7, 2.6), 3: (7.7, 8.1, 7.9), 4: (15.0, 13.0, 14.0)},
        4,
        1890.0,
    ),
}
CP_COLUMN = {11: 1, 6: 2}  # the index of each checkpoint's price in the tuples above


def _harness_inputs() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(810)
    labels, boards, feats = [], [], []
    for race, (day, meeting, horses, winner, dividend) in HARNESS_RACES.items():
        for h, prices in horses.items():
            hid = f"{race}-H{h}"
            labels.append(
                {
                    "race_id": race,
                    "horse_id": hid,
                    "race_date": day,
                    "meeting_id": meeting,
                    "won": h == winner,
                    "y_final_win_odds": np.nan if prices[0] is None else prices[0],
                    "y_win_dividend": dividend if h == winner else np.nan,
                }
            )
            if prices[0] is None:
                continue
            for k, i in CP_COLUMN.items():
                boards.append(
                    {"race_id": race, "horse_id": hid, "checkpoint": k, "win_odds": prices[i]}
                )
                row = {"race_id": race, "horse_no": h, "horse_id": hid, "checkpoint": k}
                row.update({c: rng.normal() for c in FEATURE_COLUMNS})
                feats.append(row)
    features_frame = pd.DataFrame(feats).astype({"horse_no": "int64", "checkpoint": "int64"})
    features_frame = features_frame.astype(dict.fromkeys(FEATURE_COLUMNS, "float32"))
    boards_frame = pd.DataFrame(boards).astype({"checkpoint": "int64", "win_odds": "float32"})
    labels_frame = pd.DataFrame(labels).astype(
        {"won": "bool", "y_final_win_odds": "float64", "y_win_dividend": "float64"}
    )
    return features_frame, boards_frame, labels_frame


def _ln_normalised(odds: dict) -> dict:
    inv = {h: 1.0 / o for h, o in odds.items()}
    total = sum(inv.values())
    return {h: math.log(v / total) for h, v in inv.items()}


def _ref_proj(model: NowcastV0, k: int, odds: dict, *, floor: bool = True) -> dict:
    proj = {}
    for h, o in odds.items():
        o = f32(o)
        moved = math.exp(math.log(o) + model.cell("WIN", k, band_of(o, model.bands)).mu)
        proj[h] = max(1.0, moved) if floor else moved
    return _ln_normalised(proj)


def test_the_harness_frame_has_the_mining_columns_and_the_projected_and_final_prices():
    features_frame, boards_frame, labels_frame = _harness_inputs()
    got = money_flow.harness_frame(
        features_frame.sample(frac=1.0, random_state=1).reset_index(drop=True),
        boards=boards_frame,
        labels=labels_frame,
        nowcasts=Folds(),
    )
    assert isinstance(got, pd.DataFrame)

    # The columns discover and confirm read: #807's synthetic frame's, its features aside.
    shape = S.make_frame(seed=1, days=[date(2015, 1, 4)], features=(S.Feature("x"),))
    needed = [c for c in shape.columns if c != "x"]
    missing = [c for c in (*needed, *FEATURE_COLUMNS) if c not in got.columns]
    assert not missing, f"the harness frame lacks {missing}"
    assert got["won"].dtype == bool and got["era_pre_reform"].dtype == bool
    keys = list(zip(got["race_id"], got["horse_id"], got["checkpoint"].astype(int), strict=True))
    assert len(keys) == len(set(keys))
    want_keys = set(
        zip(
            features_frame["race_id"],
            features_frame["horse_id"],
            features_frame["checkpoint"],
            strict=True,
        )
    )
    assert set(keys) == want_keys, "one row per features row; the scratched runner has none"

    rows = got.assign(checkpoint=got["checkpoint"].astype(int)).set_index(
        ["race_id", "horse_id", "checkpoint"]
    )
    feats = features_frame.set_index(["race_id", "horse_id", "checkpoint"])
    folds = Folds()
    for race, (day, meeting, horses, winner, dividend) in HARNESS_RACES.items():
        priced = {h: p for h, p in horses.items() if p[0] is not None}
        final = _ln_normalised({h: p[0] for h, p in priced.items()})
        for k, i in CP_COLUMN.items():
            try:
                proj = _ref_proj(folds.nowcast_for(day), k, {h: p[i] for h, p in priced.items()})
            except KeyError:
                proj = None
            for h in priced:
                key = (race, f"{race}-H{h}", k)
                row = rows.loc[key]
                assert pd.Timestamp(row["race_date"]).date() == day, key
                assert row["meeting_id"] == meeting, key
                assert bool(row["won"]) is (h == winner), key
                assert bool(row["era_pre_reform"]) is (day < REFORM_DAY), key
                if h == winner:
                    assert float(row["win_dividend"]) == pytest.approx(dividend), key
                else:
                    assert math.isnan(float(row["win_dividend"])), key
                assert float(row["ln_q_final"]) == pytest.approx(final[h], abs=1e-9), key
                if proj is None:
                    assert math.isnan(float(row["ln_q_proj"])), key
                else:
                    assert float(row["ln_q_proj"]) == pytest.approx(proj[h], abs=5e-3), key
                for c in FEATURE_COLUMNS:
                    assert float(row[c]) == pytest.approx(float(feats.loc[key, c]), rel=1e-6), c

    # Premise: the tolerance tells the fold's own fit, the floor and the price itself apart.
    rc = {h: p[1] for h, p in HARNESS_RACES["RC"][2].items() if p[0] is not None}
    want = _ref_proj(M1, 11, rc)
    for other in (
        _ref_proj(M2, 11, rc),
        _ref_proj(M1, 11, rc, floor=False),
        _ln_normalised({h: f32(o) for h, o in rc.items()}),
    ):
        assert max(abs(want[h] - other[h]) for h in rc) > 0.02


# --------------------------------------------------------------------------- #1067: late scratches

LATE_RACES = {
    # race: (race day, meeting, {horse: (final Win odds if it starts, T-11 odds, T-6 odds)},
    #        winner, dividend, the last checkpoint whose board still prices horse 1)
    "RS": (
        date(2020, 2, 2),
        "M-S",
        {1: (2.0, 1.9, 2.0), 2: (4.2, 3.8, 4.0), 3: (5.5, 6.2, 5.9), 4: (9.0, 8.5, 8.8),
         5: (12.0, 13.0, 12.5)},
        3,
        550.0,
        6,  # the favourite scratches after T-6: on both boards
    ),
    "RT": (
        date(2020, 5, 10),
        "M-T",
        {1: (2.2, 2.1, 2.15), 2: (3.1, 2.9, 3.0), 3: (2.6, 2.7, 2.6), 4: (15.0, 13.0, 14.0)},
        4,
        1500.0,
        11,  # the favourite scratches between T-11 and T-6: on the T-11 board only
    ),
}  # fmt: skip


def _late_inputs(*, scratched: bool) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """(features, boards, labels) of LATE_RACES. With `scratched`, horse 1 of each race has no
    final Win price and is off the boards (and has no features row) after its last checkpoint;
    without, it starts and loses. Every other value is the same in both."""
    rng = np.random.default_rng(1067)
    values = {
        (race, h, k): rng.normal(size=len(FEATURE_COLUMNS))
        for race, spec in LATE_RACES.items()
        for h in spec[2]
        for k in CP_COLUMN
    }
    labels, boards, feats = [], [], []
    for race, (day, meeting, horses, winner, dividend, last) in LATE_RACES.items():
        for h, prices in horses.items():
            hid = f"{race}-H{h}"
            gone = scratched and h == 1
            labels.append(
                {
                    "race_id": race,
                    "horse_id": hid,
                    "race_date": day,
                    "meeting_id": meeting,
                    "won": h == winner,
                    "y_final_win_odds": np.nan if gone else prices[0],
                    "y_win_dividend": dividend if h == winner else np.nan,
                }
            )
            for k, i in CP_COLUMN.items():
                on_board = not (gone and k < last)
                odds = prices[i] if on_board else np.nan
                boards.append({"race_id": race, "horse_id": hid, "checkpoint": k, "win_odds": odds})
                if on_board:
                    row = {"race_id": race, "horse_no": h, "horse_id": hid, "checkpoint": k}
                    row.update(zip(FEATURE_COLUMNS, values[(race, h, k)], strict=True))
                    feats.append(row)
    features_frame = pd.DataFrame(feats).astype({"horse_no": "int64", "checkpoint": "int64"})
    features_frame = features_frame.astype(dict.fromkeys(FEATURE_COLUMNS, "float32"))
    boards_frame = pd.DataFrame(boards).astype({"checkpoint": "int64", "win_odds": "float32"})
    labels_frame = pd.DataFrame(labels).astype(
        {"won": "bool", "y_final_win_odds": "float64", "y_win_dividend": "float64"}
    )
    return features_frame, boards_frame, labels_frame


def _late_frame(*, scratched: bool) -> pd.DataFrame:
    features_frame, boards_frame, labels_frame = _late_inputs(scratched=scratched)
    got = money_flow.harness_frame(
        features_frame.sample(frac=1.0, random_state=2).reset_index(drop=True),
        boards=boards_frame,
        labels=labels_frame,
        nowcasts=Folds(),
    )
    return got.assign(checkpoint=got["checkpoint"].astype(int)).set_index(
        ["race_id", "horse_id", "checkpoint"]
    )


def test_harness_frame_keeps_runners_scratched_after_t6():
    """A runner on the T-k board scratched after T-k is a decision row at T-k: kept, starter
    False, won False, no final chance and no dividend, its ln_q_proj its share of the T-k board
    (projected by the fold's nowcast) beside the others', its features unchanged. The starters'
    ln_q_final is their final chance among the starters."""
    features_frame, _, _ = _late_inputs(scratched=True)
    got = _late_frame(scratched=True)
    want_keys = {
        (race, f"{race}-H{h}", k)
        for race, (_, _, horses, _, _, last) in LATE_RACES.items()
        for h in horses
        for k in CP_COLUMN
        if not (h == 1 and k < last)
    }
    assert set(got.index) == want_keys, "every decision row once, the late scratches included"
    assert "starter" in got.columns and got["starter"].dtype == bool
    feats = features_frame.set_index(["race_id", "horse_id", "checkpoint"])
    folds = Folds()
    for race, (day, _, horses, winner, dividend, last) in LATE_RACES.items():
        starters = {h: p for h, p in horses.items() if h != 1}
        final = _ln_normalised({h: p[0] for h, p in starters.items()})
        for k, i in CP_COLUMN.items():
            field = {h: p[i] for h, p in horses.items() if not (h == 1 and k < last)}
            proj = _ref_proj(folds.nowcast_for(day), k, field)
            for h in field:
                key = (race, f"{race}-H{h}", k)
                row = got.loc[key]
                assert float(row["ln_q_proj"]) == pytest.approx(proj[h], abs=5e-3), key
                for c in FEATURE_COLUMNS:
                    assert float(row[c]) == pytest.approx(float(feats.loc[key, c]), rel=1e-6), c
                if h == 1:
                    assert not bool(row["starter"]), key
                    assert not bool(row["won"]), key
                    assert math.isnan(float(row["ln_q_final"])), key
                    assert math.isnan(float(row["win_dividend"])), key
                    continue
                assert bool(row["starter"]), key
                assert bool(row["won"]) is (h == winner), key
                assert float(row["ln_q_final"]) == pytest.approx(final[h], abs=1e-9), key
                if h == winner:
                    assert float(row["win_dividend"]) == pytest.approx(dividend), key

    # premise: the late scratch is a large share of its board, so leaving it out would show
    rs = {h: p[1] for h, p in LATE_RACES["RS"][2].items()}
    with_fav, without = _ref_proj(M1, 11, rs), _ref_proj(M1, 11, {h: rs[h] for h in rs if h != 1})
    assert abs(with_fav[2] - without[2]) > 0.2


def test_a_scratch_after_t_k_changes_no_decision_time_value_of_the_harness_frame():
    """The same races where horse 1 starts (and loses) instead: at every checkpoint T-k before
    its scratch (RS at both, RT at T-11), every row has the same ln_q_proj and features; only the
    outcome columns move (ln_q_final among the starters). Every runner with a final price is a
    starter. (RT's T-6 board lacks horse 1 when it scratched before T-6: another board.)"""
    scratched, started = _late_frame(scratched=True), _late_frame(scratched=False)
    off_board = {
        (race, f"{race}-H1", k)
        for race, spec in LATE_RACES.items()
        for k in CP_COLUMN
        if k < spec[5]
    }
    assert set(scratched.index) == set(started.index) - off_board, "the T-k rows are the same"
    assert "starter" in started.columns and started["starter"].astype(bool).all()
    same = sorted(key for key in scratched.index if key[2] >= LATE_RACES[key[0]][5])
    assert {(race, k) for race, _, k in same} == {("RS", 11), ("RS", 6), ("RT", 11)}
    a, b = scratched.loc[same], started.loc[same]
    np.testing.assert_allclose(
        a["ln_q_proj"].to_numpy(float), b["ln_q_proj"].to_numpy(float), rtol=0, atol=1e-12
    )
    for c in FEATURE_COLUMNS:
        np.testing.assert_array_equal(a[c].to_numpy(), b[c].to_numpy(), err_msg=c)
    for c in ("race_date", "meeting_id", "era_pre_reform", "horse_no"):
        assert list(a[c]) == list(b[c]), c
    # the outcome does move: horse 1 is no longer in the starters' final prices
    moved = np.abs(a["ln_q_final"].to_numpy(float) - b["ln_q_final"].to_numpy(float))
    assert np.nanmin(moved) > 0.05


UNSETTLED_RACE = (
    # a later race of RS's day on its T-11 and T-6 boards, with features rows and a label row per
    # runner, but no result yet: no final Win price, no winner, no dividend
    "RU",
    date(2020, 2, 2),
    "M-S",
    {1: (None, 2.4, 2.3), 2: (None, 3.0, 3.1), 3: (None, 5.0, 4.8), 4: (None, 11.0, 12.0)},
)


def _unsettled_inputs() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """(features, boards, labels) of UNSETTLED_RACE, in `_late_inputs`' shape."""
    race, day, meeting, horses = UNSETTLED_RACE
    rng = np.random.default_rng(10670)
    labels, boards, feats = [], [], []
    for h, prices in horses.items():
        hid = f"{race}-H{h}"
        labels.append(
            {
                "race_id": race,
                "horse_id": hid,
                "race_date": day,
                "meeting_id": meeting,
                "won": False,
                "y_final_win_odds": np.nan,
                "y_win_dividend": np.nan,
            }
        )
        for k, i in CP_COLUMN.items():
            boards.append(
                {"race_id": race, "horse_id": hid, "checkpoint": k, "win_odds": prices[i]}
            )
            row = {"race_id": race, "horse_no": h, "horse_id": hid, "checkpoint": k}
            row.update(zip(FEATURE_COLUMNS, rng.normal(size=len(FEATURE_COLUMNS)), strict=True))
            feats.append(row)
    features_frame = pd.DataFrame(feats).astype({"horse_no": "int64", "checkpoint": "int64"})
    features_frame = features_frame.astype(dict.fromkeys(FEATURE_COLUMNS, "float32"))
    boards_frame = pd.DataFrame(boards).astype({"checkpoint": "int64", "win_odds": "float32"})
    labels_frame = pd.DataFrame(labels).astype(
        {"won": "bool", "y_final_win_odds": "float64", "y_win_dividend": "float64"}
    )
    return features_frame, boards_frame, labels_frame


def test_a_race_with_no_result_yet_has_no_rows_in_the_harness_frame():
    """A race on its T-k boards, with features and label rows but no final Win price for any
    runner (no result in the store yet), has no outcome and no row at any checkpoint. The settled
    races beside it keep every decision row, their late scratches (starter False) included, with
    the values they have without it."""
    settled, unsettled = _late_inputs(scratched=True), _unsettled_inputs()
    features_frame, boards_frame, labels_frame = (
        pd.concat([a, b], ignore_index=True) for a, b in zip(settled, unsettled, strict=True)
    )
    got = money_flow.harness_frame(
        features_frame.sample(frac=1.0, random_state=3).reset_index(drop=True),
        boards=boards_frame,
        labels=labels_frame,
        nowcasts=Folds(),
    )
    got = got.assign(checkpoint=got["checkpoint"].astype(int)).set_index(
        ["race_id", "horse_id", "checkpoint"]
    )
    late = sorted(
        (race, f"{race}-H1", k)
        for race, spec in LATE_RACES.items()
        for k in CP_COLUMN
        if k >= spec[5]
    )
    assert set(late) <= set(got.index), "the settled races' late scratches are decision rows"
    assert not got.loc[late, "starter"].astype(bool).any()
    assert UNSETTLED_RACE[0] not in set(got.index.get_level_values("race_id")), "no result: no row"

    base = _late_frame(scratched=True)
    assert set(got.index) == set(base.index)
    keys = sorted(base.index)
    for c in ("starter", "won", "ln_q_final", "ln_q_proj", "win_dividend", *FEATURE_COLUMNS):
        np.testing.assert_allclose(
            got.loc[keys, c].to_numpy(float), base.loc[keys, c].to_numpy(float), atol=1e-12
        )


# --------------------------------------------------------------------------- the command


def test_the_money_flow_command_has_discover_freeze_and_confirm():
    from typer.testing import CliRunner

    from horsetrack.cli import app

    runner = CliRunner()
    group = ["japan", "mining", "money-flow"]
    assert runner.invoke(app, [*group, "--help"]).exit_code == 0
    for sub in ("discover", "freeze", "confirm"):
        result = runner.invoke(app, [*group, sub, "--help"])
        assert result.exit_code == 0, (sub, result.output)
    assert runner.invoke(app, [*group, "no-such-stage"]).exit_code != 0
