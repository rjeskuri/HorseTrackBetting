"""Ticket #1071: whether Place, Quinella or bracket money leads Win, controlled for board
freshness (epic #1022, Astra's test 4).

Contract pinned here (the coder implements what these tests call), in the new module
``horsetrack.countries.japan.research.cross_pool_lead``:

Constants
- ``PACKS``: the four packs, as a set {"place", "quinella", "bracket", "consensus"} (the combined
  consensus the fourth).
- ``PACK_COLUMNS``: a mapping pack -> tuple of the feature columns that pack adds (names the coder
  picks), with at least ``place_minus_win`` in "place"; ``qn_minus_win``, ``qn_lead_gap`` and
  ``qn_lead_unpriced`` in "quinella"; ``bq_minus_win`` in "bracket"; "consensus" non-empty.
- ``POOLS == ("win", "place", "quinella", "bracket")``; for each pool the feature table carries
  ``<pool>_board_age_s`` (seconds from that pool's board's stamp_utc to the Win decision, NaN when
  no board of the pool was available) and ``<pool>_board_utc`` (the board's stamp_utc, its update
  time; NaT when none).
- ``FamilyNotFrozen``, an exception class.

``lead_features(panel, pairs, *, checkpoint) -> DataFrame``
- ``panel`` the capture panel (``load_captures``'s columns, as in test_cross_pool_mining) and
  ``pairs`` the pair panel (``load_pairs``'s ``pairs_board`` columns). The Win decision at T-k is
  at d = post - k min (post = a capture's stamp_utc + min_to_post minutes).
- Availability (the ticket's rule): every pool's board is the latest one (by stamp_utc) whose
  avail_utc is strictly before d: the Win and Place boards on the captures, the Quinella and
  bracket boards on the pair panel, whatever a board's checkpoint label. A board available at or
  after d is never read; a pool with no available board contributes nothing (its features NaN, its
  age NaN and update time NaT). No y_ label is read.
- One row per runner (race_id, horse_no) of every race with an available capture: ``race_id``,
  ``horse_no``, ``horse_id``, ``checkpoint`` (= k), every column of ``PACK_COLUMNS`` and the
  ``<pool>_board_age_s`` / ``<pool>_board_utc`` columns. ``place_minus_win`` and ``qn_minus_win``
  are as in cross_pool_mining (Harville-implied share minus the Win share w), each read from its
  own available board, w from the available Win board.

``freshness_matched(pack_bets, incumbent_bets, races, *, age_bands) -> DataFrame``
- ``races``: the common eligible race set, one row per race with race_id and win_board_age_s (the
  Win board's age at the decision). ``pack_bets`` and ``incumbent_bets``: one row per Win bet with
  race_id, stake and payout (yen). ``age_bands``: ascending edges in seconds, starting at 0; band
  i holds edges[i] <= age < edges[i+1], the last band every age >= edges[-1].
- One row per band (every band, in order, an empty one with zeros): ``band`` (0-based index),
  ``n_races`` (the eligible races in the band), ``pack_stake``, ``pack_payout``,
  ``incumbent_stake``, ``incumbent_payout`` (sums over the bets on the band's races only; a bet on
  a race outside ``races`` counts on neither side).

``placebo_permute(rows, *, columns, age_bands, odds_bands, seed) -> DataFrame``
- ``rows``: runner rows with win_board_age_s, win_odds and the cross-pool ``columns``. Returns the
  same rows (same index, keys and every other column unchanged) with the tuple of ``columns``
  permuted among the rows of the same comparable board state: the same age band of
  win_board_age_s and the same odds band of win_odds (bands as in ``freshness_matched``; the odds
  edges start at 1.0). Seeded and deterministic.

The spec and the run
- ``lead_spec(**overrides) -> LeadSpec`` (a frozen dataclass) with at least ``family_id``,
  ``packs`` (default every pack of PACKS), ``age_bands``, ``odds_bands``, ``lag_interval`` (the
  fixed lag interval), ``seed`` and ``n_boot``.
- ``variant_count(spec) == 2 * len(spec.packs) + 3`` (N packs, N placebos, the incumbent, one
  nested selector, one combined C4 evaluation); 11 by default.
- ``family_spec(spec) -> dict``: plain JSON frozen before any scored read, holding
  ``"age_bands"``, ``"odds_bands"``, ``"lag_interval"`` (the spec's values) and
  ``"variants": {"run": variant_count(spec), ...}``. ``freeze(registry, spec)`` freezes it on
  ``spec.family_id``.
- ``run(rows, *, spec, registry, out_dir)``: ``rows`` one row per race x horse x checkpoint (11
  and 6) with race_id, horse_id, horse_no, meeting_id, race_date, venue, race_no, post_utc,
  member_fold, member_train_end, checkpoint, p (the stack's out-of-fold p), ln_q_proj, won,
  win_dividend, starter, win_odds, every PACK_COLUMNS column and the pool age / update columns.
  Refuses with ``FamilyNotFrozen`` before it touches ``rows``, with nothing recorded or written,
  unless ``spec.family_id`` is frozen with exactly ``family_spec(spec)``. Otherwise appends one
  record per variant to ``spec.family_id``: params "kind" one of "pack", "placebo", "incumbent",
  "selector", "c4"; "pack" the pack's name on the pack and placebo records; every pack record's
  params "matched" the freshness-matched comparison of that pack against the incumbent (Win-only
  history) on the common eligible race set at the T-6 decision: one mapping per age band of
  ``spec.age_bands``, in order, with the keys of ``freshness_matched``'s rows. Writes the private
  report under ``out_dir`` and returns a result whose ``report`` is its path.

Every value is made up (D21); registries are temp files and the data directory a temp directory.
"""

from __future__ import annotations

import itertools
import json
import math
from collections import Counter
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from horsetrack.core import paths
from horsetrack.core.eval import holdout as holdout_module
from horsetrack.core.eval.holdout import is_holdout_day
from horsetrack.core.eval.registry import Registry

POST = pd.Timestamp("2019-06-01 06:40", tz="UTC")
UTC = "datetime64[us, UTC]"
LAG = pd.Timedelta(seconds=45)
QN, BQ = "QUINELLA", "BRACKET_QUINELLA"
TOL = 1e-4  # exact prices: the Harville fits recover the planted strengths
POOLS = ("win", "place", "quinella", "bracket")
TICKET_COLUMNS = {
    "place": ("place_minus_win",),
    "quinella": ("qn_minus_win", "qn_lead_gap", "qn_lead_unpriced"),
    "bracket": ("bq_minus_win",),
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
PAIR_COLUMNS = (
    "race_id",
    "pool",
    "pair",
    "checkpoint",
    "stamp_utc",
    "avail_utc",
    "age_s",
    "odds",
    "pool_yen",
    "y_final_odds",
    "y_final_votes",
    "y_dividend",
    "y_refund",
)


def lead():
    # imported here so each test fails on its own while the module does not exist
    from horsetrack.countries.japan.research import cross_pool_lead as module

    return module


def m(minutes: float, seconds: float = 0.0) -> pd.Timedelta:
    return pd.Timedelta(minutes=minutes, seconds=seconds)


# --------------------------------------------------------------------------- reference maths


def f32(x: float) -> float:
    return float(np.float32(x))


def draw(n: int) -> dict[int, int]:
    """JRA's draw of horses 1..n into the 8 brackets."""
    if n <= 8:
        return {h: h for h in range(1, n + 1)}
    base, extra = divmod(n, 8)
    out, horse = {}, 1
    for bracket in range(1, 9):
        for _ in range(base + (bracket > 8 - extra)):
            out[horse] = bracket
            horse += 1
    return out


def harville_pairs(s: dict[int, float]) -> dict[tuple[int, int], float]:
    out = {}
    for a, b in itertools.combinations(sorted(s), 2):
        sa, sb = s[a], s[b]
        out[(a, b)] = sa * sb / (1 - sa) + sb * sa / (1 - sb)
    return out


def harville_top(s: dict[int, float], k: int) -> dict[int, float]:
    out = dict.fromkeys(s, 0.0)
    for order in itertools.permutations(s, k):
        p, rest = 1.0, 1.0
        for h in order:
            p *= s[h] / rest
            rest -= s[h]
        for h in order:
            out[h] += p
    return out


def strengths(rng: np.random.Generator, n: int) -> dict[int, float]:
    v = rng.dirichlet(np.full(n, 1.5)) * 0.95 + 0.05 / n
    return {h: float(x) for h, x in zip(range(1, n + 1), v, strict=True)}


def max_gap(a: dict, b: dict) -> float:
    return max(abs(a[h] - b[h]) for h in a)


# --------------------------------------------------------------------------- synthetic boards


class Capture:
    """One capture of a race: planted Win shares (priced 0.8 / share) and Place strengths (place_lo
    0.85 / Harville top-3 chance), stamped `stamp` and available at `avail`."""

    def __init__(self, n: int, stamp: pd.Timestamp, avail: pd.Timestamp, seed: int) -> None:
        rng = np.random.default_rng(seed)
        self.n, self.stamp, self.avail = n, stamp, avail
        self.win_share = strengths(rng, n)
        self.place = strengths(rng, n)
        self.pools = {
            "win": float(rng.uniform(5e6, 4e7)),
            "place": float(rng.uniform(2e6, 2e7)),
            "quinella": float(rng.uniform(1e7, 9e7)),
            "bracket": float(rng.uniform(1e6, 1e7)),
        }

    def odds(self) -> dict[int, float]:
        return {h: 0.8 / s for h, s in self.win_share.items()}

    def w(self) -> dict[int, float]:
        """The Win shares the panel's float32 prices give."""
        inv = {h: 1.0 / f32(o) for h, o in self.odds().items()}
        total = sum(inv.values())
        return {h: v / total for h, v in inv.items()}

    def place_lo(self) -> dict[int, float]:
        top = harville_top(self.place, 3 if self.n >= 8 else 2)
        return {h: 0.85 / top[h] for h in self.place}


class PairBoard:
    """One pair board (Quinella or bracket) of a race from planted horse strengths."""

    def __init__(
        self,
        pool: str,
        label: str,
        n: int,
        stamp: pd.Timestamp,
        avail: pd.Timestamp,
        seed: int,
    ) -> None:
        self.pool, self.label, self.n, self.stamp, self.avail = pool, label, n, stamp, avail
        self.strengths = strengths(np.random.default_rng(seed), n)

    def priced(self) -> dict[str, float]:
        chances = harville_pairs(self.strengths)
        if self.pool == QN:
            return {f"{a},{b}": 0.775 / c for (a, b), c in chances.items()}
        brackets = draw(self.n)
        by_bracket: dict[tuple[int, int], float] = {}
        for (a, b), c in chances.items():
            key = tuple(sorted((brackets[a], brackets[b])))
            by_bracket[key] = by_bracket.get(key, 0.0) + c
        out = {}
        for x, y in itertools.combinations_with_replacement(range(1, 9), 2):
            c = by_bracket.get((x, y), 0.0)
            out[f"{x},{y}"] = 0.775 / c if c > 0 else math.nan
        return out


class Race:
    def __init__(self, race_id: str, n: int, post: pd.Timestamp, captures, boards) -> None:
        self.race_id, self.n, self.post = race_id, n, post
        self.captures = tuple(captures)
        self.boards = tuple(boards)

    def decision(self, k: int) -> pd.Timestamp:
        return self.post - m(k)

    def horse_id(self, h: int) -> str:
        return f"{self.race_id}-H{h:02d}"


def panel(*races: Race, seed: int = 0) -> pd.DataFrame:
    rows = []
    for race in races:
        for cap in race.captures:
            lo, odds = cap.place_lo(), cap.odds()
            for h in range(1, race.n + 1):
                rows.append(
                    {
                        "race_id": race.race_id,
                        "horse_no": h,
                        "stamp_utc": cap.stamp,
                        "horse_id": race.horse_id(h),
                        "kind": "window",
                        "avail_utc": cap.avail,
                        "min_to_post": (race.post - cap.stamp) / pd.Timedelta(minutes=1),
                        "win_odds": odds[h],
                        "place_lo": lo[h],
                        "place_hi": lo[h] * 1.6,
                        "scratched": False,
                        "win_pool_yen": cap.pools["win"],
                        "place_pool_yen": cap.pools["place"],
                        "bracket_pool_yen": cap.pools["bracket"],
                        "quinella_pool_yen": cap.pools["quinella"],
                    }
                )
    out = pd.DataFrame(rows, columns=list(PANEL_COLUMNS)).astype(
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
    return out.sample(frac=1.0, random_state=seed).reset_index(drop=True)


def pairs(*races: Race, seed: int = 0) -> pd.DataFrame:
    rows = []
    for race in races:
        for board in race.boards:
            for pair, odds in board.priced().items():
                rows.append(
                    {
                        "race_id": race.race_id,
                        "pool": board.pool,
                        "pair": pair,
                        "checkpoint": board.label,
                        "stamp_utc": board.stamp,
                        "avail_utc": board.avail,
                        "age_s": 0.0,
                        "odds": odds,
                        "pool_yen": 5e7,
                        "y_final_odds": 1.3 * odds if np.isfinite(odds) else 50.0,
                        "y_final_votes": 1000,
                        "y_dividend": math.nan,
                        "y_refund": False,
                    }
                )
    out = pd.DataFrame(rows, columns=list(PAIR_COLUMNS)).astype(
        {
            "stamp_utc": UTC,
            "avail_utc": UTC,
            "age_s": "float64",
            "odds": "float64",
            "pool_yen": "float64",
            "y_final_odds": "float64",
            "y_final_votes": "Int64",
            "y_dividend": "float64",
            "y_refund": "boolean",
        }
    )
    return out.sample(frac=1.0, random_state=seed).reset_index(drop=True)


def features(frame: pd.DataFrame, pair_frame: pd.DataFrame, k: int) -> pd.DataFrame:
    module = lead()
    out = module.lead_features(frame, pair_frame, checkpoint=k)
    assert isinstance(out, pd.DataFrame)
    needed = ["race_id", "horse_no", "horse_id", "checkpoint"]
    needed += [c for cols in module.PACK_COLUMNS.values() for c in cols]
    needed += [f"{p}_board_{s}" for p in POOLS for s in ("age_s", "utc")]
    missing = [c for c in needed if c not in out.columns]
    assert not missing, f"lead_features lacks {missing}"
    assert (out["checkpoint"].astype(int) == k).all()
    keyed = out.assign(race_id=out["race_id"].astype(str), horse_no=out["horse_no"].astype(int))
    assert not keyed.duplicated(["race_id", "horse_no"]).any(), "one row per (race, horse)"
    return keyed.set_index(["race_id", "horse_no"]).sort_index()


def column(got: pd.DataFrame, race: Race, name: str) -> dict[int, float]:
    part = got.loc[race.race_id, name]
    return {int(h): float(v) for h, v in part.items()}


def stamps(got: pd.DataFrame, race: Race, pool: str) -> set:
    values = pd.to_datetime(got.loc[race.race_id, f"{pool}_board_utc"], utc=True)
    return {None if pd.isna(v) else pd.Timestamp(v) for v in values}


def ages(got: pd.DataFrame, race: Race, pool: str) -> set:
    values = got.loc[race.race_id, f"{pool}_board_age_s"].astype(float)
    return {None if math.isnan(v) else round(v, 6) for v in values}


def approx(have: dict, want: dict, what: str) -> None:
    assert set(have) == set(want), what
    for h in want:
        assert have[h] == pytest.approx(want[h], abs=TOL), (what, h, have[h], want[h])


# --------------------------------------------------------------------------- the spec


def test_the_spec_fixes_the_packs_the_variant_count_and_the_lag_interval():
    """2N + 3 variants for N packs (11 for the four), the four packs and their ticket columns,
    and the lag interval and freshness bands fixed on the frozen spec."""
    module = lead()
    assert set(module.PACKS) == {"place", "quinella", "bracket", "consensus"}
    assert len(module.PACKS) == 4
    assert tuple(module.POOLS) == POOLS
    assert set(module.PACK_COLUMNS) == set(module.PACKS)
    for pack, needed in TICKET_COLUMNS.items():
        assert set(needed) <= set(module.PACK_COLUMNS[pack]), (pack, module.PACK_COLUMNS[pack])
    assert len(module.PACK_COLUMNS["consensus"]) >= 1

    spec = module.lead_spec()
    assert set(spec.packs) == set(module.PACKS)
    assert module.variant_count(spec) == 11
    for packs in (("place",), ("place", "bracket"), ("quinella", "bracket", "consensus")):
        smaller = module.lead_spec(packs=packs)
        assert module.variant_count(smaller) == 2 * len(packs) + 3, packs
        assert module.family_spec(smaller)["variants"]["run"] == 2 * len(packs) + 3, packs

    body = module.family_spec(spec)
    assert json.loads(json.dumps(body)) == body, "the frozen spec is plain JSON"
    assert body["variants"]["run"] == 11
    assert body["lag_interval"] is not None
    assert body["lag_interval"] == json.loads(json.dumps(spec.lag_interval))
    assert module.family_spec(module.lead_spec()) == body, "the spec is fixed, not data-driven"
    for name in ("age_bands", "odds_bands"):
        edges = [float(x) for x in getattr(spec, name)]
        assert len(edges) >= 2, name
        assert all(a < b for a, b in itertools.pairwise(edges)), name
        assert [float(x) for x in body[name]] == edges, name
    assert float(spec.age_bands[0]) == 0.0
    assert float(spec.odds_bands[0]) == 1.0
    other = module.lead_spec(age_bands=(0.0, 45.0, 900.0))
    assert module.family_spec(other) != body, "the bands are part of the frozen spec"


# --------------------------------------------------------------------------- availability


def _availability_races(*, alt: int = 0) -> tuple[Race, Race, Race]:
    """Three 10-runner races decided at T-6 (d = post - 6 min). `alt` re-plants every capture
    and pair board that is not available before d (stamped after d, or stamped before d and
    available at or after it), leaving the available ones as they are."""
    k = 6
    n = 10

    def s(base: int) -> int:
        return base + 1000 * alt

    # A: Win/Place now = the capture stamped post - 8 (the one stamped post - 6:30 is available
    # only after d); Quinella = the t11 board (the t6 board is available exactly at d); bracket the
    # t11 board.
    post = POST
    d = post - m(k)
    a = Race(
        "A10",
        n,
        post,
        captures=(
            Capture(n, post - m(20), post - m(20) + LAG, seed=11),
            Capture(n, post - m(8), post - m(8) + LAG, seed=12),
            Capture(n, post - m(6, 30), post - m(6, 30) + LAG, seed=s(13)),
            Capture(n, post - m(3), post - m(3) + LAG, seed=s(14)),
        ),
        boards=(
            PairBoard(QN, "t20", n, post - m(20), post - m(20) + LAG, seed=15),
            PairBoard(QN, "t11", n, post - m(11), post - m(11) + LAG, seed=16),
            PairBoard(QN, "t6", n, post - m(6, 45), d, seed=s(17)),
            PairBoard(BQ, "t11", n, post - m(11), post - m(11) + LAG, seed=18),
            PairBoard(BQ, "t6", n, post - m(6, 45), d, seed=s(19)),
        ),
    )
    # B: Win/Place now stamped post - 7; Quinella = the t6 board available one second before d
    # (read: availability, not its label); no bracket board available (its only one is after d).
    post = POST + m(30)
    d = post - m(k)
    b = Race(
        "B10",
        n,
        post,
        captures=(
            Capture(n, post - m(20), post - m(20) + LAG, seed=21),
            Capture(n, post - m(7), post - m(7) + LAG, seed=22),
            Capture(n, post - m(2), post - m(2) + LAG, seed=s(23)),
        ),
        boards=(
            PairBoard(QN, "t11", n, post - m(11), post - m(11) + LAG, seed=24),
            PairBoard(QN, "t6", n, post - m(6, 46), d - pd.Timedelta(seconds=1), seed=25),
            PairBoard(BQ, "t6", n, post - m(6, 40), d + pd.Timedelta(seconds=5), seed=s(26)),
        ),
    )
    # C: no Quinella board available before d: a t11 board published late (available after d)
    # and a t6 board available exactly at d; the bracket t11 board is available.
    post = POST + m(60)
    d = post - m(k)
    c = Race(
        "C10",
        n,
        post,
        captures=(
            Capture(n, post - m(9), post - m(9) + LAG, seed=31),
            Capture(n, post - m(1), post - m(1) + LAG, seed=s(32)),
        ),
        boards=(
            PairBoard(QN, "t11", n, post - m(11), d + m(1), seed=s(33)),
            PairBoard(QN, "t6", n, post - m(6, 30), d, seed=s(34)),
            PairBoard(BQ, "t11", n, post - m(11), post - m(11) + LAG, seed=35),
        ),
    )
    return a, b, c


def _relabel(frame: pd.DataFrame) -> pd.DataFrame:
    return frame.assign(
        y_final_odds=frame["y_final_odds"] * 7.0 + 3.0,
        y_final_votes=(frame["y_final_votes"] * 9 + 1).astype("Int64"),
        y_dividend=pd.Series(np.arange(len(frame)) * 10.0 + 120.0, index=frame.index),
        y_refund=pd.Series(np.arange(len(frame)) % 2 == 0, index=frame.index).astype("boolean"),
    )


def test_a_pool_counts_only_when_available_before_the_win_decision():
    """Each pool's board is the latest available strictly before the Win decision d (post - 6
    min): a board available at or after d, or stamped before d but published after it, is never
    read, whatever its label; a pool with none contributes nothing. Ages and update times are the
    read board's."""
    k = 6
    a, b, c = _availability_races()
    got = features(panel(a, b, c, seed=1), pairs(a, b, c, seed=2), k)
    assert set(got.index) == {(r.race_id, h) for r in (a, b, c) for h in range(1, 11)}
    for race in (a, b, c):
        ids = got.loc[race.race_id, "horse_id"].astype(str)
        assert {int(h): v for h, v in ids.items()} == {h: race.horse_id(h) for h in range(1, 11)}

    # which board each pool read: (race, pool) -> the board's stamp, or None for no board
    expected = {
        (a, "win"): a.post - m(8),
        (a, "place"): a.post - m(8),
        (a, "quinella"): a.post - m(11),
        (a, "bracket"): a.post - m(11),
        (b, "win"): b.post - m(7),
        (b, "place"): b.post - m(7),
        (b, "quinella"): b.post - m(6, 46),
        (b, "bracket"): None,
        (c, "win"): c.post - m(9),
        (c, "place"): c.post - m(9),
        (c, "quinella"): None,
        (c, "bracket"): c.post - m(11),
    }
    for (race, pool), stamp in expected.items():
        assert stamps(got, race, pool) == {stamp}, (race.race_id, pool)
        want = None if stamp is None else round((race.decision(k) - stamp).total_seconds(), 6)
        assert ages(got, race, pool) == {want}, (race.race_id, pool)

    # the values come from the available boards, never the later ones (premise: they differ)
    a_now, a_unseen = a.captures[1], a.captures[2]
    a_qn, a_qn_at_d = a.boards[1], a.boards[2]
    assert max_gap(a_now.place, a_unseen.place) > 0.02
    assert max_gap(a_qn.strengths, a_qn_at_d.strengths) > 0.02
    w = a_now.w()
    approx(column(got, a, "place_minus_win"), {h: a_now.place[h] - w[h] for h in w}, "A place")
    approx(column(got, a, "qn_minus_win"), {h: a_qn.strengths[h] - w[h] for h in w}, "A qn")
    assert all(math.isfinite(v) for v in column(got, a, "bq_minus_win").values())

    b_now, b_qn = b.captures[1], b.boards[1]
    w = b_now.w()
    assert max_gap(b_qn.strengths, b.boards[0].strengths) > 0.02
    approx(column(got, b, "qn_minus_win"), {h: b_qn.strengths[h] - w[h] for h in w}, "B qn")
    assert all(math.isnan(v) for v in column(got, b, "bq_minus_win").values()), "no bracket"

    c_now = c.captures[0]
    w = c_now.w()
    approx(column(got, c, "place_minus_win"), {h: c_now.place[h] - w[h] for h in w}, "C place")
    for name in TICKET_COLUMNS["quinella"]:
        assert all(math.isnan(v) for v in column(got, c, name).values()), f"C {name}: no board"
    assert all(math.isfinite(v) for v in column(got, c, "bq_minus_win").values())

    # Re-planting every board not available before d (and every y_ label) changes nothing.
    a2, b2, c2 = _availability_races(alt=1)
    assert max_gap(a2.captures[2].place, a.captures[2].place) > 0.02, "premise: re-planted"
    after = features(panel(a2, b2, c2, seed=3), _relabel(pairs(a2, b2, c2, seed=4)), k)
    assert list(after.index) == list(got.index)
    numeric = [
        col for col in got.columns if col not in ("horse_id",) and not col.endswith("_board_utc")
    ]
    pd.testing.assert_frame_equal(
        after[numeric].astype(float), got[numeric].astype(float), rtol=0, atol=1e-6
    )
    for pool in POOLS:
        col = f"{pool}_board_utc"
        before_t = pd.to_datetime(got[col], utc=True)
        after_t = pd.to_datetime(after[col], utc=True)
        assert before_t.isna().equals(after_t.isna()), col
        assert (before_t.dropna() == after_t.dropna()).all(), col


# --------------------------------------------------------------------------- freshness


def _stale_pair() -> tuple[Race, Race]:
    """Two 10-runner races decided at T-6 whose Quinella boards are equally fresh (stamped
    post - 7, 60 s old at d): FRESH's Win board is too, STALE's last available Win board is the
    post - 20 capture (840 s old) — its later capture is available only after d."""
    n = 10
    fresh_post, stale_post = POST, POST + m(45)
    fresh = Race(
        "FRESH",
        n,
        fresh_post,
        captures=(
            Capture(n, fresh_post - m(20), fresh_post - m(20) + LAG, seed=41),
            Capture(n, fresh_post - m(7), fresh_post - m(7) + LAG, seed=42),
        ),
        boards=(PairBoard(QN, "t6", n, fresh_post - m(7), fresh_post - m(7) + LAG, seed=43),),
    )
    stale = Race(
        "STALE",
        n,
        stale_post,
        captures=(
            Capture(n, stale_post - m(20), stale_post - m(20) + LAG, seed=51),
            Capture(n, stale_post - m(3), stale_post - m(3) + LAG, seed=52),
        ),
        boards=(PairBoard(QN, "t6", n, stale_post - m(7), stale_post - m(7) + LAG, seed=53),),
    )
    return fresh, stale


def _band(age: float, edges) -> int:
    return int(np.searchsorted(np.asarray(edges, dtype=float), age, side="right") - 1)


def _own_matched(pack_bets, incumbent_bets, races, edges) -> list[dict]:
    band_of = {
        r: _band(a, edges) for r, a in zip(races["race_id"], races["win_board_age_s"], strict=True)
    }
    out = []
    for i in range(len(edges)):
        row = {"band": i, "n_races": sum(1 for v in band_of.values() if v == i)}
        for side, bets in (("pack", pack_bets), ("incumbent", incumbent_bets)):
            hit = [band_of.get(r) == i for r in bets["race_id"]]
            row[f"{side}_stake"] = float(bets.loc[hit, "stake"].sum())
            row[f"{side}_payout"] = float(bets.loc[hit, "payout"].sum())
        out.append(row)
    return out


def _random_bets(rng, race_ids, share: float) -> pd.DataFrame:
    rows = []
    for race in race_ids:
        if rng.random() < share:
            for horse in rng.choice(8, size=int(rng.integers(1, 3)), replace=False):
                won = rng.random() < 0.2
                rows.append(
                    {
                        "race_id": race,
                        "horse_id": f"{race}-H{int(horse) + 1:02d}",
                        "stake": 100.0,
                        "payout": float(rng.integers(2, 60) * 50) if won else 0.0,
                    }
                )
    return pd.DataFrame(rows, columns=["race_id", "horse_id", "stake", "payout"])


def test_stale_win_board_is_matched_not_counted_as_a_lead():
    """A cross-pool difference that is only the Win board not having updated is compared within
    its Win-age band (pack vs Win-only on the same races there), never credited to a fresher band;
    the placebo moves cross-pool information only within the same age band x odds band."""
    module = lead()
    k = 6
    fresh, stale = _stale_pair()
    got = features(panel(fresh, stale, seed=5), pairs(fresh, stale, seed=6), k)

    # the features: both Quinella boards 60 s old; the Win boards 60 s and 840 s
    for race, win_age in ((fresh, 60.0), (stale, 840.0)):
        assert ages(got, race, "quinella") == {60.0}, race.race_id
        assert ages(got, race, "win") == {win_age}, race.race_id
    stale_w = stale.captures[0].w()
    qn = stale.boards[0].strengths
    approx(
        column(got, stale, "qn_minus_win"),
        {h: qn[h] - stale_w[h] for h in stale_w},
        "STALE qn_minus_win is the fresh Quinella less the stale Win board",
    )

    # the matched comparison: STALE's (winning) pack bet lands in the stale band only
    edges = (0.0, 120.0, 600.0)
    rng = np.random.default_rng(1071)
    extra = [f"R{i:03d}" for i in range(60)]
    extra_ages = rng.choice([0.0, 30.0, 119.0, 120.0, 200.0, 599.0, 600.0, 2000.0], size=60)
    by_race = got.reset_index().groupby("race_id")["win_board_age_s"].first()
    races = pd.DataFrame(
        {
            "race_id": [*by_race.index.astype(str), *extra],
            "win_board_age_s": [*by_race.to_numpy(dtype=float), *extra_ages],
        }
    )
    pack_bets = pd.concat(
        [
            pd.DataFrame(
                {
                    "race_id": ["STALE", "OUTSIDE"],
                    "horse_id": [stale.horse_id(int(max(qn, key=qn.get))), "OUTSIDE-H01"],
                    "stake": [100.0, 100.0],
                    "payout": [1500.0, 9900.0],  # a bet off the eligible set counts nowhere
                }
            ),
            _random_bets(rng, extra, 0.6),
        ],
        ignore_index=True,
    )
    incumbent_bets = pd.concat(
        [
            pd.DataFrame(
                {
                    "race_id": ["FRESH", "OUTSIDE"],
                    "horse_id": [fresh.horse_id(3), "OUTSIDE-H02"],
                    "stake": [100.0, 100.0],
                    "payout": [0.0, 7700.0],
                }
            ),
            _random_bets(rng, extra, 0.6),
        ],
        ignore_index=True,
    )
    out = module.freshness_matched(pack_bets, incumbent_bets, races, age_bands=edges)
    assert list(out["band"].astype(int)) == [0, 1, 2]
    own = _own_matched(pack_bets, incumbent_bets, races, edges)
    for have, want in zip(out.to_dict("records"), own, strict=True):
        for key, value in want.items():
            assert float(have[key]) == pytest.approx(value), (want["band"], key)
    assert _band(840.0, edges) == 2 and _band(60.0, edges) == 0
    stale_band = out.loc[out["band"].astype(int) == 2].iloc[0]
    fresh_band = out.loc[out["band"].astype(int) == 0].iloc[0]
    extra_fresh = pack_bets.loc[
        pack_bets["race_id"].isin(races.loc[races["win_board_age_s"] < 120, "race_id"])
        & (pack_bets["race_id"] != "STALE"),
        "payout",
    ].sum()
    assert float(fresh_band["pack_payout"]) == pytest.approx(float(extra_fresh))
    assert float(stale_band["pack_payout"]) >= 1500.0

    # the placebo: cross-pool columns permuted only within (age band x odds band)
    cols = ["qn_minus_win", "place_minus_win", "bq_minus_win"]
    odds_edges = (1.0, 4.0, 15.0)
    n_rows = 240
    rows = pd.DataFrame(
        {
            "race_id": [f"P{i // 8:03d}" for i in range(n_rows)],
            "horse_id": [f"P{i // 8:03d}-H{i % 8 + 1:02d}" for i in range(n_rows)],
            "win_board_age_s": rng.choice([10.0, 60.0, 130.0, 400.0, 900.0], size=n_rows),
            "win_odds": rng.choice([1.5, 3.0, 5.0, 9.0, 30.0, 80.0], size=n_rows),
            "p": rng.uniform(0.01, 0.5, size=n_rows),
            **{c: rng.normal(0.0, 0.05, size=n_rows) for c in cols},
        },
        index=pd.RangeIndex(1000, 1000 + n_rows),
    )
    stratum = [
        (_band(a, edges), _band(o, odds_edges))
        for a, o in zip(rows["win_board_age_s"], rows["win_odds"], strict=True)
    ]
    shuffled = module.placebo_permute(
        rows, columns=cols, age_bands=edges, odds_bands=odds_edges, seed=7
    )
    again = module.placebo_permute(
        rows, columns=cols, age_bands=edges, odds_bands=odds_edges, seed=7
    )
    other = module.placebo_permute(
        rows, columns=cols, age_bands=edges, odds_bands=odds_edges, seed=8
    )
    pd.testing.assert_frame_equal(shuffled, again)
    assert list(shuffled.index) == list(rows.index)
    keep = [c for c in rows.columns if c not in cols]
    pd.testing.assert_frame_equal(shuffled[keep], rows[keep])
    moved = 0
    for key in set(stratum):
        mask = np.array([s == key for s in stratum])
        before = Counter(map(tuple, rows.loc[mask, cols].to_numpy().round(12)))
        after = Counter(map(tuple, shuffled.loc[mask, cols].to_numpy().round(12)))
        assert before == after, f"stratum {key}: information crossed a board state"
        moved += int((rows.loc[mask, cols].to_numpy() != shuffled.loc[mask, cols].to_numpy()).any())
    assert moved >= len(set(stratum)) - 1, "the placebo permutes within (nearly) every stratum"
    assert not np.allclose(shuffled[cols].to_numpy(), other[cols].to_numpy()), "seeded"


# --------------------------------------------------------------------------- the run

FOLDS = ("2019-01-05", "2019-04-06", "2019-07-06", "2019-10-05", "2020-01-04", "2020-04-04")
RUN_AGES = (20.0, 60.0, 150.0, 240.0, 450.0, 1200.0)
RUN_BANDS = (0.0, 90.0, 300.0)
RUN_ODDS = (1.0, 5.0, 20.0)


def _normalise(x: np.ndarray) -> np.ndarray:
    return x / x.sum()


def study_rows(module, *, seed: int = 1071) -> pd.DataFrame:
    """Six quarterly folds x 2 days x 2 meetings x 4 races x 8 runners, at T-11 and T-6, with a
    planted Quinella lead (the true chance leaks into qn_minus_win) and random board ages."""
    rng = np.random.default_rng(seed)
    pack_cols = sorted({c for cols in module.PACK_COLUMNS.values() for c in cols})
    rows = []
    for start in FOLDS:
        first = date.fromisoformat(start)
        train_end = (first - timedelta(days=8)).isoformat()
        for day in range(2):
            race_date = first + timedelta(days=day)
            for venue in ("05", "06"):
                meeting = f"{race_date:%Y%m%d}{venue}"
                for race_no in range(1, 5):
                    race_id = f"{meeting}{race_no:02d}"
                    post = pd.Timestamp(race_date, tz="UTC") + pd.Timedelta(
                        hours=1 + race_no, minutes=10 * int(venue)
                    )
                    n = 8
                    true = rng.dirichlet(np.full(n, 2.0))
                    q11 = _normalise(true * np.exp(rng.normal(0.0, 0.35, n)))
                    q6 = _normalise(q11 * np.exp(0.3 * np.log(true / q11) + rng.normal(0, 0.1, n)))
                    winner = int(rng.choice(n, p=true))
                    for cp, q in ((11, q11), (6, q6)):
                        p = _normalise(q * np.exp(0.5 * np.log(true / q) + rng.normal(0, 0.1, n)))
                        win_age = float(rng.choice(RUN_AGES))
                        board = {}
                        for pool in POOLS:
                            age = (
                                win_age if pool in ("win", "place") else float(rng.choice(RUN_AGES))
                            )
                            board[f"{pool}_board_age_s"] = age
                            board[f"{pool}_board_utc"] = post - m(cp) - pd.Timedelta(seconds=age)
                        for i in range(n):
                            lead_cols = {c: float(rng.normal(0.0, 0.02)) for c in pack_cols}
                            lead_cols["qn_minus_win"] = float(
                                0.5 * (true[i] - q[i]) + rng.normal(0.0, 0.01)
                            )
                            rows.append(
                                {
                                    "race_id": race_id,
                                    "horse_id": f"{race_id}-H{i + 1:02d}",
                                    "horse_no": i + 1,
                                    "meeting_id": meeting,
                                    "race_date": race_date,
                                    "venue": venue,
                                    "race_no": race_no,
                                    "post_utc": post,
                                    "member_fold": start,
                                    "member_train_end": train_end,
                                    "checkpoint": cp,
                                    "p": float(p[i]),
                                    "ln_q_proj": float(np.log(q[i])),
                                    "won": i == winner,
                                    "win_dividend": (
                                        float(max(110.0, round(80.0 / q6[i], -1)))
                                        if i == winner
                                        else math.nan
                                    ),
                                    "starter": True,
                                    "win_odds": float(0.8 / q[i]),
                                    **lead_cols,
                                    **board,
                                }
                            )
    out = pd.DataFrame(rows)
    return out.astype(
        {"horse_no": "int64", "race_no": "int64", "checkpoint": "int64", "won": "bool"}
    )


def run_spec(module, **overrides):
    fields = dict(age_bands=RUN_BANDS, odds_bands=RUN_ODDS, n_boot=50, seed=1071)
    return module.lead_spec(**(fields | overrides))


def new_registry(root: Path) -> Registry:
    path = root / "registry" / "japan.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    return Registry(path, holdout_log=root / "holdout.jsonl")


def _forbid_holdout(mp: pytest.MonkeyPatch) -> None:
    def never(*args, **kwargs):
        raise AssertionError("LockedHoldout.open was called: the study never opens it")

    mp.setattr(holdout_module.LockedHoldout, "open", never)


def test_every_pack_placebo_incumbent_selector_and_c4_is_a_record(tmp_path):
    """DoD: one record per variant (4 packs, 4 placebos, the incumbent, the nested selector, the
    combined C4 evaluation), each pack's record carrying its freshness-matched comparison per Win
    age band on the common eligible race set."""
    module = lead()
    rows = study_rows(module)
    assert not any(is_holdout_day("japan", d) for d in set(rows["race_date"])), "premise"
    spec = run_spec(module)
    registry = new_registry(tmp_path)
    data_dir = tmp_path / "data"
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv(paths.DATA_DIR_VAR, str(data_dir))
        _forbid_holdout(mp)
        module.freeze(registry, spec)
        result = module.run(rows, spec=spec, registry=registry, out_dir=data_dir / "reports")

    records = registry.records(spec.family_id)
    assert len(records) == module.variant_count(spec) == 11
    assert len({r.variant for r in records}) == 11, "one record per variant"
    kinds = Counter(r.params.get("kind") for r in records)
    assert kinds == {"pack": 4, "placebo": 4, "incumbent": 1, "selector": 1, "c4": 1}, kinds
    for kind in ("pack", "placebo"):
        named = {r.params.get("pack") for r in records if r.params.get("kind") == kind}
        assert named == set(module.PACKS), (kind, named)

    # the T-6 decision's eligible races by Win board age band, counted here
    t6 = rows.loc[rows["checkpoint"] == 6].drop_duplicates("race_id")
    available = Counter(_band(a, RUN_BANDS) for a in t6["win_board_age_s"])
    keys = ("band", "n_races", "pack_stake", "pack_payout", "incumbent_stake", "incumbent_payout")
    matched = {}
    for record in records:
        if record.params.get("kind") != "pack":
            continue
        table = record.params.get("matched")
        assert isinstance(table, list) and len(table) == len(RUN_BANDS), record.variant
        for i, entry in enumerate(table):
            assert set(keys) <= set(entry), (record.variant, entry)
            assert int(entry["band"]) == i
            assert 0 <= int(entry["n_races"]) <= available[i], (record.variant, entry)
            for side in ("pack", "incumbent"):
                stake = float(entry[f"{side}_stake"])
                assert stake >= 0 and stake % 100 == 0, (record.variant, entry)
                assert float(entry[f"{side}_payout"]) >= 0
        matched[record.params["pack"]] = table
    assert sum(int(e["n_races"]) for e in matched["quinella"]) > 0
    # the common eligible race set and the Win-only history are the same for every pack
    for pack, table in matched.items():
        for mine, ref in zip(table, matched["quinella"], strict=True):
            for key in ("n_races", "incumbent_stake", "incumbent_payout"):
                assert float(mine[key]) == pytest.approx(float(ref[key])), (pack, key)

    report = Path(result.report)
    assert report.is_file() and report.is_relative_to(data_dir / "reports")


# --------------------------------------------------------------------------- pre-registration


class _Untouchable:
    """Rows a refused run must not touch."""

    def __getattr__(self, name):
        raise AssertionError(f"the run read rows.{name} before checking the frozen spec")

    def __getitem__(self, key):
        raise AssertionError("the run read rows[...] before checking the frozen spec")

    def __len__(self):
        raise AssertionError("the run read len(rows) before checking the frozen spec")

    def __iter__(self):
        raise AssertionError("the run iterated rows before checking the frozen spec")


REFUSALS = ("never frozen", "frozen with another spec", "rows untouched before the check")


@pytest.mark.parametrize("case", REFUSALS)
def test_run_refuses_before_the_family_is_frozen(case, tmp_path):
    """Pre-registration: `run` raises FamilyNotFrozen unless the family is frozen with exactly
    this spec, before it touches the rows, with no record appended and no file written."""
    module = lead()
    spec = run_spec(module)
    registry = new_registry(tmp_path)
    rows = study_rows(module)
    if case == "frozen with another spec":
        registry.freeze_family(spec.family_id, module.family_spec(run_spec(module, seed=7)))
    if case == "rows untouched before the check":
        rows = _Untouchable()
    data_dir = tmp_path / "data"
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv(paths.DATA_DIR_VAR, str(data_dir))
        _forbid_holdout(mp)
        with pytest.raises(module.FamilyNotFrozen):
            module.run(rows, spec=spec, registry=registry, out_dir=data_dir / "reports")
    assert registry.records() == [], "a refused run appended a record"
    written = [p for p in data_dir.rglob("*") if p.is_file()] if data_dir.exists() else []
    assert written == [], f"a refused run wrote {written}"
