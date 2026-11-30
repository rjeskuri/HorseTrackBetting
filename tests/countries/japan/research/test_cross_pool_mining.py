"""Ticket #821: cross-pool disagreement and lead-lag, the board member `board_crosspool_v1`
(epic #790).

Contract pinned here (the coder implements what these tests call), in the new module
``horsetrack.countries.japan.research.cross_pool_mining``:

``cross_pool_features(panel: pd.DataFrame, pairs: pd.DataFrame, *, checkpoint: int)
-> pd.DataFrame``

- ``panel`` is the capture panel as ``frame.blocks.captures.load_captures`` returns it (#899): one
  row per (race_id, horse_no, stamp_utc) with horse_id, kind, avail_utc, min_to_post, win_odds,
  place_lo, place_hi, scratched and the pool totals win_pool_yen, place_pool_yen,
  bracket_pool_yen, quinella_pool_yen. As in ``money_flow.flow_features``: readable at checkpoint
  k are the captures with min_to_post >= k; "now" is a race's latest readable capture; the
  runners are the horses not scratched on the board now.
- ``pairs`` is the pair panel as ``frame.load.load_pairs`` returns it (the ``pairs_board`` block,
  #901, and ``log_pairs``, #902): one row per (race_id, pool, pair, checkpoint), pool 'QUINELLA'
  ('a,b', a < b) or 'BRACKET_QUINELLA' ('x,y', x <= y), checkpoint one of 'eve', 'morning',
  't60', 't30', 't20', 't11', 't6', 't3', 't2', with stamp_utc, avail_utc, age_s, odds (null where
  unpriced, and for a Quinella pair naming a scratched runner), pool_yen and the labels
  y_final_odds, y_final_votes, y_dividend, y_refund (never read).
- At checkpoint k the pair board read is the rows with checkpoint 't<k>' (the board
  ``history_checkpoint`` names T-k, read even though its avail_utc is lag_s after post - k min);
  the lead board is 't<LEAD[k]>', LEAD = {6: 11, 11: 20}. No other pair board, and no label, is
  read; no capture stamped after post - k min is read.
- Output: one row per runner (race_id, horse_no) of every race with a readable capture, columns
  ``KEYS`` (checkpoint = k) and ``FEATURE_COLUMNS`` below. Rows come in any order.

Shares (each sums to 1 over the race's runners):

- Win share w: (1/win_odds) normalised over the runners on the board now.
- ``qn_implied``: Harville strengths s fitted so that the Harville Quinella chances
  q_ij = s_i s_j / (1 - s_i) + s_j s_i / (1 - s_j) match the board's pair chances
  (1/odds normalised over the priced pairs), over the runners in a priced pair.
- ``place_implied``: Harville strengths fitted so that each runner's Harville chance of
  finishing in the first m matches the Place board's m (1/place_lo) / sum(1/place_lo) over the
  runners; m = 3 with 8 or more runners, 2 with 5 to 7 (JRA's places); NaN with 4 or fewer.
- ``bq_implied``: the bracket board split by Win share. The brackets are JRA's draw of the
  race's drawn horses (every horse_no on its readable captures, scratched ones included) in number
  order: N // 8 horses a bracket and one more in the last N % 8 brackets (9 drawn: bracket 8 holds
  horses 8 and 9; 18 drawn: brackets 7 and 8 hold three). Bracket strengths B (summing to 1 over
  the brackets holding a runner) are fitted so that the chances of the priced bracket pairs
  (1/odds normalised over them) match those of the horse-level Harville model with
  s_h = B_b w_h / W_b (W_b the bracket's Win share): an 'x,y' pair is the sum of q_ij over i in x,
  j in y, a same-bracket 'x,x' pair the sum over its horses' pairs. bq_implied_h = B_b w_h / W_b.
  NaN where the board has no priced bracket pair (JRA sells none with 8 or fewer drawn).
- ``qn_minus_win``, ``place_minus_win``, ``bq_minus_win``: each implied share minus w.
- ``consensus``: sum over the boards b in (Win, Place, Quinella, bracket) whose share is defined
  of P_b x_b, over the sum of those P_b; P the pool totals on the capture now (win_pool_yen,
  place_pool_yen, quinella_pool_yen, bracket_pool_yen; the pair board's pool_yen is the same
  total). ``consensus_minus_win``: consensus - w.
- Lead-lag, from the lead board L = LEAD[k]: ``qn_lead``, the Quinella-implied share on the 't<L>'
  board; ``qn_lead_gap``, qn_lead minus the Win share on the latest capture stamped at or before
  post - L min; ``qn_lead_unpriced``, qn_lead minus w now (the part of the T-L Quinella lead the
  Win pool has not followed by T-k). The T-k-to-close move is a target, never a feature.
- ``place_range_width``: ln(place_hi / place_lo) on the board now (NaN where either is missing).

The mining family (``research/mining.py``, #807/#808), as ``money_flow`` (#810):

- ``FAMILY == "japan-mining-cross-pool-v1"``, ``MEMBER == "board_crosspool_v1"``;
  ``mining_spec(**overrides) -> MiningSpec``: family_id FAMILY, ticket 821, features every name
  of FEATURE_COLUMNS, checkpoints (11, 6), discovery_end 2019-12-31; overrides replace fields.
- ``confirm(frame, spec, discovery, *, registry, out_dir, n_boot=1000) -> mining.Confirmation``:
  ``mining.confirm`` with the members named ``board_crosspool_v1-t<k>`` (real) and
  ``board_crosspool_v1-placebo-t<k>`` (placebo), written to ``features/japan/members/`` under the
  data directory; ``<family_id>-confirmation`` is frozen by the caller.

Every value is made up (D21); the data directory is a temp directory.
"""

from __future__ import annotations  # noqa: I001 (mining_confirm_support sorts as third-party)

import itertools
import math
from dataclasses import dataclass, replace
from datetime import date

import numpy as np
import pandas as pd
import pytest

import mining_confirm_support as C
from horsetrack.core import paths
from horsetrack.core.eval import holdout as holdout_module
from horsetrack.core.eval.folds import load_country_scheme, walk_forward
from horsetrack.core.eval.registry import Registry
from horsetrack.countries.japan.frame.blocks import pairs as pairs_blocks
from horsetrack.countries.japan.frame.blocks.captures import load_captures
from horsetrack.countries.japan.models import stacking
from horsetrack.countries.japan.research import cross_pool_mining, leaderboard_backfill, mining

KEYS = ("race_id", "horse_no", "horse_id", "checkpoint")
FEATURE_COLUMNS = (
    "qn_implied",
    "place_implied",
    "bq_implied",
    "qn_minus_win",
    "place_minus_win",
    "bq_minus_win",
    "consensus",
    "consensus_minus_win",
    "qn_lead",
    "qn_lead_gap",
    "qn_lead_unpriced",
    "place_range_width",
)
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
FAMILY = "japan-mining-cross-pool-v1"
MEMBERS = {
    ("real", 11): "board_crosspool_v1-t11",
    ("real", 6): "board_crosspool_v1-t6",
    ("placebo", 11): "board_crosspool_v1-placebo-t11",
    ("placebo", 6): "board_crosspool_v1-placebo-t6",
}
LEAD = {6: 11, 11: 20}

POST = pd.Timestamp("2019-06-01 06:40", tz="UTC")  # 15:40 JST
LAG_S = 45
UTC = "datetime64[us, UTC]"
QN, BQ = "QUINELLA", "BRACKET_QUINELLA"
TOL = 1e-4  # exact (unrounded) prices: the fit recovers the planted shares
TOL_ROUNDED = 3e-3  # prices rounded to 0.1 as JRA shows them


# --------------------------------------------------------------------------- reference maths


def f32(x: float) -> float:
    return float(np.float32(x))


def draw(n: int) -> dict[int, int]:
    """JRA's draw of horses 1..n into the 8 brackets (horse h in bracket h with 8 or fewer)."""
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
    """Harville's Quinella chance of every pair (a < b) of the horses in `s`."""
    out = {}
    for a, b in itertools.combinations(sorted(s), 2):
        sa, sb = s[a], s[b]
        out[(a, b)] = 0.0 if sa == 0 or sb == 0 else sa * sb / (1 - sa) + sb * sa / (1 - sb)
    return out


def harville_top(s: dict[int, float], m: int) -> dict[int, float]:
    """Harville's chance of each horse of `s` finishing in the first m."""
    live = [h for h in s if s[h] > 0]
    out = dict.fromkeys(s, 0.0)
    for order in itertools.permutations(live, m):
        p, rest = 1.0, 1.0
        for h in order:
            p *= s[h] / rest
            rest -= s[h]
        for h in order:
            out[h] += p
    return out


def places(runners: int) -> int:
    return 3 if runners >= 8 else 2


# --------------------------------------------------------------------------- synthetic boards


@dataclass(frozen=True)
class Board:
    """One capture of a race (and its pair board, `name`), `minutes` before post. The planted
    values: Win odds by horse (NaN: scratched), the Quinella and Place strengths and the bracket
    strengths (by bracket) over the runners, the pool totals and place_hi / place_lo."""

    minutes: float
    kind: str
    name: str | None
    win: dict
    qn: dict
    place: dict
    bq: dict
    pools: dict
    ratio: dict
    scratched: frozenset
    rounded: bool = False
    has_qn: bool = True
    has_bq: bool = True

    def w(self) -> dict:
        """The Win shares the board's prices give (from the float32 prices the panel holds)."""
        inv = {h: 1.0 / f32(o) for h, o in self.win.items() if h not in self.scratched}
        total = sum(inv.values())
        return {h: v / total for h, v in inv.items()}

    def place_lo(self) -> dict:
        top = harville_top(self.place, places(len(self.place)))
        return {h: 0.85 / top[h] for h in self.place}

    def bq_horses(self, n: int) -> dict:
        """The planted bracket split, B_b w_h / W_b, by runner."""
        w, brackets = self.w(), draw(n)
        totals: dict[int, float] = {}
        for h, v in w.items():
            totals[brackets[h]] = totals.get(brackets[h], 0.0) + v
        return {h: self.bq[brackets[h]] * v / totals[brackets[h]] for h, v in w.items()}


def _price(chance: float, rounded: bool) -> float:
    odds = 0.775 / chance
    return max(1.0, round(odds, 1)) if rounded else odds


def make_board(
    n: int,
    minutes: float,
    *,
    seed: int,
    name: str | None,
    kind: str = "window",
    scratched: frozenset = frozenset(),
    rounded: bool = False,
    has_bq: bool | None = None,
) -> Board:
    rng = np.random.default_rng(seed)
    runners = [h for h in range(1, n + 1) if h not in scratched]

    def strengths() -> dict:
        v = rng.dirichlet(np.full(len(runners), 1.5)) * 0.97 + 0.03 / len(runners)
        return dict(zip(runners, (float(x) for x in v), strict=True))

    planted_w = strengths()
    win = {}
    for h in range(1, n + 1):
        if h in scratched:
            win[h] = math.nan
        else:
            odds = 0.8 / planted_w[h]
            win[h] = max(1.1, round(odds, 1)) if rounded else odds
    brackets = sorted({draw(n)[h] for h in runners})
    b = rng.dirichlet(np.full(len(brackets), 1.5)) * 0.96 + 0.04 / len(brackets)
    pools = {
        "win": float(rng.uniform(5e6, 4e7)),
        "place": float(rng.uniform(2e6, 2e7)),
        "quinella": float(rng.uniform(1e7, 9e7)),
        "bracket": float(rng.uniform(1e6, 1e7)),
    }
    return Board(
        minutes=float(minutes),
        kind=kind,
        name=name,
        win=win,
        qn=strengths(),
        place=strengths(),
        bq=dict(zip(brackets, (float(x) for x in b), strict=True)),
        pools=pools,
        ratio={h: float(rng.uniform(1.15, 2.6)) for h in range(1, n + 1)},
        scratched=frozenset(scratched),
        rounded=rounded,
        has_bq=n >= 9 if has_bq is None else has_bq,
    )


@dataclass(frozen=True)
class Race:
    race_id: str
    n: int
    boards: tuple
    post: pd.Timestamp = POST

    def horse_id(self, h: int) -> str:
        return f"{self.race_id}-H{h:02d}"

    def at(self, minutes: float) -> Board:
        return next(b for b in self.boards if b.minutes == minutes)

    def named(self, name: str) -> Board:
        return next(b for b in self.boards if b.name == name)

    def now(self, k: int) -> Board:
        return min((b for b in self.boards if b.minutes >= k), key=lambda b: b.minutes)

    def runners(self, k: int) -> list[int]:
        return sorted(h for h in range(1, self.n + 1) if h not in self.now(k).scratched)


def panel(*races: Race, seed: int | None = None) -> pd.DataFrame:
    """The races' captures in the capture panel's columns and dtypes; rows shuffled with `seed`."""
    rows = []
    for race in races:
        for board in race.boards:
            stamp = race.post - pd.Timedelta(minutes=board.minutes)
            lo = board.place_lo()
            for h in range(1, race.n + 1):
                gone = h in board.scratched
                place_lo = math.nan if gone else lo[h]
                rows.append(
                    {
                        "race_id": race.race_id,
                        "horse_no": h,
                        "stamp_utc": stamp,
                        "horse_id": race.horse_id(h),
                        "kind": board.kind,
                        "avail_utc": stamp + pd.Timedelta(seconds=LAG_S),
                        "min_to_post": board.minutes,
                        "win_odds": board.win[h],
                        "place_lo": place_lo,
                        "place_hi": place_lo * board.ratio[h],
                        "scratched": gone,
                        "win_pool_yen": board.pools["win"],
                        "place_pool_yen": board.pools["place"],
                        "bracket_pool_yen": board.pools["bracket"],
                        "quinella_pool_yen": board.pools["quinella"],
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


def pairs(*races: Race, seed: int | None = None) -> pd.DataFrame:
    """The races' named pair boards in the pair panel's columns and dtypes (Quinella pairs from the
    planted Quinella strengths, bracket pairs from the horse-level split), labels made up."""
    rows = []
    for race in races:
        brackets = draw(race.n)
        for board in race.boards:
            if board.name is None:
                continue
            stamp = race.post - pd.Timedelta(minutes=board.minutes)
            minutes = board.name[1:] if board.name.startswith("t") else None
            age = 0.0 if minutes else math.nan

            def row(pool, pair, odds, total, race=race, board=board, stamp=stamp, age=age):
                return {
                    "race_id": race.race_id,
                    "pool": pool,
                    "pair": pair,
                    "checkpoint": board.name,
                    "stamp_utc": stamp,
                    "avail_utc": stamp + pd.Timedelta(seconds=LAG_S),
                    "age_s": age,
                    "odds": odds,
                    "pool_yen": total,
                    "y_final_odds": 1.3 * odds if np.isfinite(odds) else 50.0,
                    "y_final_votes": 1000,
                    "y_dividend": math.nan,
                    "y_refund": False,
                }

            if board.has_qn:
                full = {h: board.qn.get(h, 0.0) for h in range(1, race.n + 1)}
                for (a, b), chance in harville_pairs(full).items():
                    odds = _price(chance, board.rounded) if chance > 0 else math.nan
                    rows.append(row(QN, f"{a},{b}", odds, board.pools["quinella"]))
            if board.has_bq:
                split = board.bq_horses(race.n)
                full = {h: split.get(h, 0.0) for h in range(1, race.n + 1)}
                chances: dict[tuple[int, int], float] = {}
                for (a, b), chance in harville_pairs(full).items():
                    key = tuple(sorted((brackets[a], brackets[b])))
                    chances[key] = chances.get(key, 0.0) + chance
                for x, y in itertools.combinations_with_replacement(range(1, 9), 2):
                    chance = chances.get((x, y), 0.0)
                    odds = _price(chance, board.rounded) if chance > 0 else math.nan
                    rows.append(row(BQ, f"{x},{y}", odds, board.pools["bracket"]))
    out = pd.DataFrame(rows, columns=list(PAIR_COLUMNS))
    out = out.astype(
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
    if seed is not None:
        out = out.sample(frac=1.0, random_state=seed).reset_index(drop=True)
    return out


def features(frame: pd.DataFrame, pair_frame: pd.DataFrame, k: int) -> pd.DataFrame:
    """`cross_pool_features` at T-k, keyed by (race_id, horse_no)."""
    out = cross_pool_mining.cross_pool_features(frame, pair_frame, checkpoint=k)
    assert isinstance(out, pd.DataFrame)
    missing = [c for c in (*KEYS, *FEATURE_COLUMNS) if c not in out.columns]
    assert not missing, f"cross_pool_features lacks {missing}"
    assert (out["checkpoint"].astype(int) == k).all()
    keyed = out.assign(race_id=out["race_id"].astype(str), horse_no=out["horse_no"].astype(int))
    assert not keyed.duplicated(["race_id", "horse_no"]).any(), "one row per (race, horse)"
    return keyed.set_index(["race_id", "horse_no"]).sort_index()


def value(frame: pd.DataFrame, race: str, horse: int, column: str) -> float:
    return float(frame.loc[(race, horse), column])


def check(got: pd.DataFrame, race: Race, column: str, expected: dict, tol: float) -> None:
    for h, want in expected.items():
        have = value(got, race.race_id, h, column)
        if math.isnan(want):
            assert math.isnan(have), (race.race_id, h, column, have)
        else:
            assert have == pytest.approx(want, abs=tol), (race.race_id, h, column, have, want)


def minus(a: dict, b: dict) -> dict:
    return {h: a[h] - b[h] for h in a}


# --------------------------------------------------------------------------- DoD 1: recovery

# (race_id, drawn, scratched, rounded): 6 runners (two places, no bracket board), 10 and 14 drawn
# (three places, a bracket board; one scratched on the 14), prices rounded to 0.1 on the 12.
RECOVERY = (
    ("Q06", 6, frozenset(), False),
    ("Q10", 10, frozenset(), False),
    ("Q14", 14, frozenset({5}), False),
    ("Q12", 12, frozenset(), True),
)


def _recovery_races() -> list[Race]:
    races = []
    for i, (race_id, n, out, rounded) in enumerate(RECOVERY):
        # an earlier morning board (other strengths) is readable but is not the board now
        morning = make_board(n, 420, seed=100 + i, name="morning", kind="morning", scratched=out)
        now = make_board(n, 11, seed=200 + i, name="t11", scratched=out, rounded=rounded)
        races.append(Race(race_id, n, (morning, now), post=POST + pd.Timedelta(minutes=30 * i)))
    return races


def test_quinella_implied_shares_recover_planted_strengths(tmp_path, monkeypatch):
    # Premise: the synthetic inputs are in the capture panel's and the pair panel's shapes.
    monkeypatch.setenv(paths.DATA_DIR_VAR, str(tmp_path / "data"))
    assert tuple(load_captures().columns) == PANEL_COLUMNS
    block = next(b for b in pairs_blocks.BLOCKS if b.name == pairs_blocks.PAIRS)
    assert tuple(c.name for c in block.columns()) == PAIR_COLUMNS

    races = _recovery_races()
    got = features(panel(*races, seed=1), pairs(*races, seed=2), 11)
    assert set(got.index) == {(r.race_id, h) for r in races for h in r.runners(11)}, (
        "one row per runner not scratched now"
    )
    for race in races:
        board = race.now(11)
        tol = TOL_ROUNDED if board.rounded else TOL
        w = board.w()
        assert max(abs(board.qn[h] - w[h]) for h in w) > 0.02, "premise: Quinella != Win"
        assert max(abs(board.place[h] - w[h]) for h in w) > 0.02, "premise: Place != Win"
        horses = pd.Index(race.runners(11))
        ids = got.loc[race.race_id].loc[horses, "horse_id"].astype(str)
        assert list(ids) == [race.horse_id(h) for h in horses]

        check(got, race, "qn_implied", board.qn, tol)
        check(got, race, "qn_minus_win", minus(board.qn, w), tol)
        check(got, race, "place_implied", board.place, tol)
        check(got, race, "place_minus_win", minus(board.place, w), tol)
        if board.has_bq:
            bq = board.bq_horses(race.n)
            check(got, race, "bq_implied", bq, tol)
            check(got, race, "bq_minus_win", minus(bq, w), tol)
        else:
            bq = None
            check(got, race, "bq_implied", dict.fromkeys(w, math.nan), tol)
        shares = [("win", w), ("place", board.place), ("quinella", board.qn)]
        if bq is not None:
            shares.append(("bracket", bq))
        weight = sum(board.pools[p] for p, _ in shares)
        consensus = {h: sum(board.pools[p] * x[h] for p, x in shares) / weight for h in w}
        check(got, race, "consensus", consensus, tol)
        check(got, race, "consensus_minus_win", minus(consensus, w), tol)
        for column in ("qn_implied", "place_implied"):
            total = got.loc[race.race_id, column].sum()
            assert total == pytest.approx(1.0, abs=tol * 5), (race.race_id, column)


# --------------------------------------------------------------------------- DoD 1: brackets

# 9 drawn (bracket 8 holds two), 12 (brackets 5-8 two), 16 (two each), 18 (7 and 8 three).
BRACKET_RACES = (("B09", 9), ("B12", 12), ("B16", 16), ("B18", 18))


def test_bracket_implied_share_splits_a_bracket_by_win_share():
    races = [
        Race(
            race_id,
            n,
            (make_board(n, 11, seed=300 + n, name="t11"),),
            post=POST + pd.Timedelta(minutes=n),
        )
        for race_id, n in BRACKET_RACES
    ]
    got = features(panel(*races, seed=4), pairs(*races, seed=5), 11)
    for race in races:
        board = race.now(11)
        w, brackets = board.w(), draw(race.n)
        totals: dict[int, float] = {}
        for h, v in w.items():
            totals[brackets[h]] = totals.get(brackets[h], 0.0) + v
        # premise: the bracket board disagrees with the Win board's bracket totals
        assert max(abs(board.bq[b] - totals[b]) for b in totals) > 0.02, race.race_id
        expected = board.bq_horses(race.n)
        check(got, race, "bq_implied", expected, TOL)
        check(got, race, "bq_minus_win", minus(expected, w), TOL)
        # within a bracket the split follows the Win shares; a bracket sums to its strength
        for b in sorted(set(brackets.values())):
            members = [h for h in w if brackets[h] == b]
            got_b = sum(value(got, race.race_id, h, "bq_implied") for h in members)
            assert got_b == pytest.approx(board.bq[b], abs=TOL), (race.race_id, b)
            for g, h in itertools.combinations(members, 2):
                ratio = value(got, race.race_id, g, "bq_implied") / value(
                    got, race.race_id, h, "bq_implied"
                )
                assert ratio == pytest.approx(w[g] / w[h], rel=1e-3), (race.race_id, g, h)


# --------------------------------------------------------------------------- DoD 2: no look-ahead


def _lead_race(race_id: str, n: int, seed: int, post: pd.Timestamp) -> Race:
    plan = (
        (420, "morning", "morning"),
        (20, "t20", "window"),
        (11, "t11", "window"),
        (6, "t6", "window"),
        (3, "t3", "window"),  # post-close boards: the logged T-3 and T-2 pair boards (#902)
        (2, "t2", "window"),
    )
    boards = tuple(
        make_board(n, m, seed=seed + i, name=name, kind=kind)
        for i, (m, name, kind) in enumerate(plan)
    )
    return Race(race_id, n, boards, post=post)


def _late_changed(race: Race, k: int, seed: int) -> Race:
    """`race` with every board stamped after post - k min replaced by other strengths, prices,
    pools and a scratch of horse 1 (the same horses drawn)."""
    boards = tuple(
        b
        if b.minutes >= k
        else make_board(
            race.n,
            b.minutes,
            seed=seed + int(b.minutes),
            name=b.name,
            kind=b.kind,
            scratched=frozenset({1}),
        )
        for b in race.boards
    )
    return replace(race, boards=boards)


def _relabelled(frame: pd.DataFrame) -> pd.DataFrame:
    """Every label of the pair panel changed: the final odds, votes, dividends and refunds."""
    return frame.assign(
        y_final_odds=frame["y_final_odds"] * 7.0 + 3.0,
        y_final_votes=(frame["y_final_votes"] * 9 + 1).astype("Int64"),
        y_dividend=pd.Series(np.arange(len(frame)) * 10.0 + 120.0, index=frame.index),
        y_refund=pd.Series(np.arange(len(frame)) % 2 == 0, index=frame.index).astype("boolean"),
    )


def test_lead_lag_reads_t11_for_t6():
    races = [
        _lead_race("L10", 10, 400, POST),
        _lead_race("L12", 12, 500, POST + pd.Timedelta(minutes=35)),
    ]
    # A race whose captures and pair boards all come after T-11: nothing of it is read at T-11.
    late_only = Race(
        "L99",
        9,
        (make_board(9, 6, seed=600, name="t6"), make_board(9, 3, seed=601, name="t3")),
        post=POST + pd.Timedelta(minutes=70),
    )
    for k in (6, 11):
        lead = LEAD[k]
        got = features(panel(*races, late_only, seed=k), pairs(*races, late_only, seed=k), k)
        for race in races:
            board, at_lead = race.now(k), race.named(f"t{lead}")
            assert board.name == f"t{k}"
            w = board.w()
            lead_qn = at_lead.qn
            assert max(abs(lead_qn[h] - board.qn[h]) for h in w) > 0.02, "premise: boards differ"
            check(got, race, "qn_implied", board.qn, TOL)
            check(got, race, "qn_lead", lead_qn, TOL)
            check(got, race, "qn_lead_gap", minus(lead_qn, race.at(lead).w()), TOL)
            check(got, race, "qn_lead_unpriced", minus(lead_qn, w), TOL)
        ids = set(got.index.get_level_values("race_id"))
        assert ("L99" in ids) == (k == 6), "a race is read only from its captures by T-k"

        # Nothing stamped after post - k min, and no label, is read: changing them all (the later
        # captures, the later pair boards, T-3 and T-2 included, a late scratch, every y_ label)
        # leaves every feature as it was.
        changed = [_late_changed(r, k, seed=700 + 10 * k) for r in races]
        late = _late_changed(late_only, k, seed=800 + 10 * k)
        after = features(
            panel(*changed, late, seed=k + 1), _relabelled(pairs(*changed, late, seed=k + 1)), k
        )
        assert list(after.index) == list(got.index), k
        pd.testing.assert_frame_equal(
            after[list(FEATURE_COLUMNS)].astype(float),
            got[list(FEATURE_COLUMNS)].astype(float),
            check_exact=False,  # the rows come in another order: a fit's last digits may move
            rtol=0,
            atol=1e-6,
        )


# --------------------------------------------------------------------------- DoD 1: Place range


def test_place_range_width():
    n = 8
    boards = (
        make_board(n, 30, seed=900, name=None),
        make_board(n, 11, seed=901, name=None, scratched=frozenset({3})),
        make_board(n, 6, seed=902, name=None, scratched=frozenset({3})),
        make_board(n, 2, seed=903, name=None, scratched=frozenset({3})),
    )
    race = Race("P08", n, boards)
    frame = panel(race, seed=6)
    # horse 7's place_hi is missing on the T-6 board: no width there
    gap = (frame["horse_no"] == 7) & (frame["min_to_post"] == 6.0)
    frame.loc[gap, "place_hi"] = np.float32(np.nan)
    empty = pairs()  # no pair board at all: the Place range is still measured
    for k in (11, 6):
        got = features(frame, empty, k)
        board = race.now(k)
        assert set(got.loc["P08"].index) == set(race.runners(k)), "scratched horse 3 has no row"
        lo = board.place_lo()
        expected = {}
        for h in race.runners(k):
            low = f32(lo[h])
            high = f32(low * board.ratio[h])
            expected[h] = math.log(high / low)
        if k == 6:
            expected[7] = math.nan
        assert len({round(v, 6) for v in expected.values() if not math.isnan(v)}) > 3
        check(got, race, "place_range_width", expected, 1e-5)
        check(got, race, "qn_implied", dict.fromkeys(race.runners(k), math.nan), TOL)


# --------------------------------------------------------------------------- DoD 3, 4: export


def _forbid_holdout(mp: pytest.MonkeyPatch) -> None:
    def never(*args, **kwargs):
        raise AssertionError("LockedHoldout.open was called")

    mp.setattr(holdout_module.LockedHoldout, "open", never)


def test_member_export_joins_in_stacking(tmp_path, monkeypatch):
    # The family's pre-registered spec.
    spec = cross_pool_mining.mining_spec()
    assert isinstance(spec, mining.MiningSpec)
    assert spec.family_id == FAMILY == cross_pool_mining.FAMILY
    assert cross_pool_mining.MEMBER == "board_crosspool_v1"
    assert spec.ticket == 821
    assert spec.discovery_end == date(2019, 12, 31)
    assert tuple(spec.checkpoints) == (11, 6)
    assert sorted(spec.features) == sorted(FEATURE_COLUMNS)
    other = cross_pool_mining.mining_spec(features=("a", "b"), seed=5)
    assert other.features == ("a", "b") and other.seed == 5 and other.family_id == FAMILY

    # The family end to end on #808's synthetic harness frame (its planted features).
    data_dir = tmp_path / "data"
    monkeypatch.setenv(paths.DATA_DIR_VAR, str(data_dir))
    _forbid_holdout(monkeypatch)
    frame = C.make_frame()
    spec = cross_pool_mining.mining_spec(features=C.NAMES, seed=11)
    registry = Registry(tmp_path / "registry.jsonl", holdout_log=tmp_path / "holdout.jsonl")
    discovery = mining.discover(
        C.early(frame), spec, registry=registry, out_dir=data_dir / "reports"
    )
    assert C.survivor_set(discovery) == C.SURVIVORS  # premise
    registry.freeze_family(
        f"{FAMILY}-confirmation", mining.confirmation_spec(spec, discovery, n_boot=200)
    )
    result = cross_pool_mining.confirm(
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
    members_dir = data_dir / "features" / "japan" / "members"
    files = sorted(members_dir.glob("*.parquet"))
    assert sorted(p.stem for p in files) == sorted(MEMBERS.values()), "board_crosspool_v1 only"

    # The rows: one confirmation record per (run, checkpoint, k), read as leaderboard rows.
    records = [r for r in registry.records() if r.family_id == f"{FAMILY}-confirmation"]
    assert {(r.params["run"], r.params["checkpoint"], r.params["member"]) for r in records} == {
        (run, cp, m) for (run, cp), m in MEMBERS.items()
    }
    rows = [
        r
        for r in leaderboard_backfill.legacy_rows(registry)
        if r.family_id == f"{FAMILY}-confirmation"
    ]
    kinds = {r.kind for r in rows}
    assert kinds == {"member", "comparator"}, kinds
    assert len(rows) == len(records)

    # The C4 feed: every member's out-of-fold rows join through stacking.join_members.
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
    base = frame[["race_id", "horse_id", "race_date"]].drop_duplicates(["race_id", "horse_id"])
    base = base.astype({"race_id": str, "horse_id": str}).reset_index(drop=True)
    folds = [
        f
        for f in walk_forward(base["race_date"], scheme=load_country_scheme("japan"))
        if f.test_start > C.DISCOVERY_END
    ]
    assert [f.test_start for f in folds] == list(C.QUARTERS)
    names = sorted(MEMBERS.values())
    level2 = stacking.join_members(base, folds, predictions, members=names)
    assert len(level2.frame) == len(keys), "every scored row joins with every member"
    assert len(level2.provenance) == len(keys) * len(names)
    assert all(len(f.test_idx) for f in level2.folds)
    # D9's five seasons cannot hold on three synthetic quarters; the provenance is the check.
    assert len(stacking.check_level2(level2, min_seasons=0)) == len(folds)
