"""JRDB 10am-board proxies for the floor and co-placer rules (#84, epic #72; 08 §5.4 step 2, §4
E14, E15).

08 §5.4 step 2: select on the board at t. History holds no logged board at t, so JRDB's fixed-time
TYB board (`tyb_win_odds` taken at `tyb_odds_time`, about 10:00 JST of the race day: the "10am
board") stands in for it, a weaker proxy than a logged board, which is why this run is kept apart
from #82 and #83. Two hypotheses, each its own family with its own frozen spec:

- E14, heavy-favourite Place: one 100-yen Place ticket on the board's unique favourite when it is
  at #82's floor (`avoidance_price.at_floor`: WIN odds at or below 1.1) and the board prices five
  or more runners (Place sold, jra.yaml). Selected on the 10am board at t, and, as its look-ahead
  comparator on the same races, on the final Win price.
- E15 step 2: #83's step-2 rule on the 10am board at t: five or more runners priced, a unique
  favourite at or under `coplacer.STEP2_FAV_MAX` (1.5), one Place ticket on each runner ranked 2
  or 3 by WIN odds (`avoidance_price.win_ranks`: 1 + the runners priced strictly shorter).

The board (`board_10am`) is #103's `board_vs_final.jrdb_board`: rows of the store table
`jrdb_pre_race` read through `core.store.asof.read_asof` under a column rule on their release time,
the odds time plus a lag, at each race's decision time t (races.post_utc minus D2's primary
minutes). availability.yaml has no release-time rule for TYB (its `tyb_` columns are labels), so
each lag of config/jrdb_board.yaml is a counted variant (owner amendment on #84, 2026-11-27). The
board is never filled from another price, and the selection (`select_10am`, `e14_selection`,
`e15_selection` on `race_view`'s `avoidance.RaceView`) reads the board alone: never the final odds
or the dividends. Each pick is settled at the final PLACE dividend.

Every output is JRDB-derived (D21): the registry records carry the source `jrdb`, the report and
the private leaderboard go through `write_report` outside the repository, and the committed
registry summary withholds their values.

Order (`run_study`): refuse an output directory inside the repository (`LicensedOutputInRepo`) or
outside $HORSETRACK_DATA_DIR, freeze both families' specs before any store row is read, read the
development store (holdout days dropped; the holdout is never opened), select and settle per lag,
append one registry record per variant (failures included), write the private report and
leaderboard, and update the two families' committed summary files. CLI: `python -m
horsetrack.countries.japan.studies.jrdb_board (--freeze | --run) [--out DIR]`, DIR under
$HORSETRACK_DATA_DIR (default its reports directory).
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import math
import sys
from collections.abc import Callable, Mapping, Sequence
from datetime import date, datetime, timezone
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.dataset as ds

from horsetrack.core import paths
from horsetrack.core.config import load_country_yaml, load_source
from horsetrack.core.eval.bootstrap import paired_bootstrap
from horsetrack.core.eval.holdout import _git_sha, split_off
from horsetrack.core.eval.leaderboard import (
    LeaderboardRow,
    render_markdown,
    rows_from_registry,
    to_json,
)
from horsetrack.core.eval.registry import (
    FoldMetric,
    Registry,
    RunRecord,
    _canonical,
    _record_data,
    _sha256,
    default_registry,
    summary_dir,
)
from horsetrack.core.eval.reports import write_report
from horsetrack.core.pricing import _EPS, clean_odds
from horsetrack.countries.japan.board import snapshot
from horsetrack.countries.japan.models.v0.store import PRICE_ERA_START, read_store_table
from horsetrack.countries.japan.research.leaderboard_backfill import payout_rate
from horsetrack.countries.japan.research.pool_depth import update_summary
from horsetrack.countries.japan.studies.avoidance import LOOK_AHEAD, RaceView
from horsetrack.countries.japan.studies.avoidance_price import _win_prices, at_floor, win_ranks
from horsetrack.countries.japan.studies.board_vs_final import (
    RACE_COLUMNS,
    OutsideDataDir,
    _arrow,
    _build,
    _guarded,
    jrdb_board,
    post_times,
    release_lags,
)
from horsetrack.countries.japan.studies.calibration import _markdown_table
from horsetrack.countries.japan.studies.coplacer import STEP2_FAV_MAX, _place_pool

__all__ = [
    "board_10am",
    "build_specs",
    "e14_selection",
    "e15_selection",
    "race_view",
    "run_study",
    "select_10am",
]

COUNTRY = "japan"
TICKET = 84
CONFIG = load_country_yaml(COUNTRY, "jrdb_board")
FAMILIES = {h: CONFIG["families"][h] for h in ("E14", "E15")}
SOURCES = ("netkeiba", "jrdb")
POOL = "PLACE"
FOLD = "development"
SCHEME = "descriptive:development"  # nothing is fitted: every development race once
TEN_AM = "JRDB TYB board at t (10am proxy)"  # a RaceView's selection label
STEP2_RANKS = (2, 3)
MIN_PRICED = 5  # jra.yaml's smallest field that sells Place (`places_for`), checked by build_specs
BOARD_OUT = ["race_id", "horse_no", "horse_id", "odds", "available_utc"]
PICK_COLUMNS = ["hypothesis_id", "race_id", "horse_no"]
RUNNER_COLUMNS = ["race_id", "race_date", "horse_no", "win_odds", "is_scratched"]
JRDB_COLUMNS = ["race_id", "race_date", "horse_no", "horse_id", "tyb_win_odds", "tyb_odds_time"]
DIVIDEND_COLUMNS = ["race_id", "combination", "dividend", "is_refund"]
CLUSTER_COLUMNS = {"meeting": "meeting_id"}  # D7's unit, venue x day
COUNTS = ("n_meetings", "races_with_board", "races_selected", "bets")
COUNTS += ("bets_without_paid_record", "bets_refunded")
_IDS = "__jrdb_board_ids"


class NoBet(ValueError):
    """A variant with no settled bet: nothing to measure."""


# --------------------------------------------------------------------------- the board


def _empty_board() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "race_id": pd.Series(dtype=object),
            "horse_no": pd.Series(dtype="int64"),
            "horse_id": pd.Series(dtype=object),
            "odds": pd.Series(dtype=float),
            "available_utc": pd.Series(dtype="datetime64[ns, UTC]"),
        }
    )


def _horse_ids(con, race_ids: Sequence[str]) -> pd.DataFrame:
    """jrdb_pre_race's horse_id per (race_id, horse_no) of `race_ids`: key columns only."""
    con.register(_IDS, pd.DataFrame({"race_id": pd.Series(list(race_ids), dtype=object)}))
    try:
        keys = con.execute(
            "SELECT race_id, horse_no, any_value(horse_id) AS horse_id FROM jrdb_pre_race "
            f'WHERE race_id IN (SELECT race_id FROM "{_IDS}") GROUP BY race_id, horse_no'
        ).df()
    finally:
        con.unregister(_IDS)
    return keys.astype({"race_id": object, "horse_no": "int64", "horse_id": object})


def board_10am(
    con,
    race_ids: Sequence[str],
    *,
    rules: Mapping,
    decision_utc: pd.Series | None = None,
) -> pd.DataFrame:
    """JRDB's 10am board of `race_ids` from the store table `jrdb_pre_race` in `con`: race_id,
    horse_no, horse_id, odds (TYB's `tyb_win_odds`) and available_utc (its release time, UTC), at
    most one row per runner, sorted by race and horse number.

    #103's `board_vs_final.jrdb_board` reads it: `rules` is its rule (`tz`, default Asia/Tokyo,
    and `release_lag_min`, required: a row is released at race_date, tyb_odds_time on the `tz`
    clock, plus the lag; a missing or malformed odds time is never released), through `read_asof`
    under a column rule on that release time, at `decision_utc` (a Series of timezone-aware
    decision times indexed by race_id: a runner counts only once released by its own race's t; a
    race without one has no board) or, without it, now. Nothing is filled from another price: a
    runner without TYB odds reads null."""
    board = jrdb_board(con, race_ids, rules=rules, decision_utc=decision_utc)
    if board.empty:
        return _empty_board()
    board = board.astype({"race_id": object, "horse_no": "int64"})
    keys = _horse_ids(con, board["race_id"].unique().tolist())
    board = board.merge(keys, on=["race_id", "horse_no"], how="left", validate="one_to_one")
    board = board.rename(columns={"tyb_win_odds": "odds", "release_utc": "available_utc"})
    board["odds"] = board["odds"].astype(float)
    board["available_utc"] = pd.to_datetime(board["available_utc"], utc=True)
    board = board[BOARD_OUT].sort_values(["race_id", "horse_no"], kind="stable")
    return board.reset_index(drop=True)


# --------------------------------------------------------------------------- the selection


def _view(race_id: str, horses: np.ndarray, odds: np.ndarray, selection: str) -> RaceView:
    """The WIN board of one race as an `avoidance.RaceView`, its unpriced runners left out."""
    prices = clean_odds(np.asarray(odds, dtype=float))
    keep = ~np.isnan(prices)
    board = pd.DataFrame(
        {
            "pool": "WIN",
            "combination": [str(int(h)) for h in np.asarray(horses)[keep]],
            "odds": prices[keep],
        }
    )
    return RaceView(str(race_id), board, selection)


def race_view(board: pd.DataFrame, race_id: str, *, selection: str = TEN_AM) -> RaceView:
    """`board`'s runners of `race_id` (`board_10am`'s columns, or any frame with race_id, horse_no
    and odds) as an `avoidance.RaceView` of the WIN pool: combination the horse number, odds its
    price; runners without a price are not on it."""
    rows = board.loc[board["race_id"].to_numpy(dtype=object) == race_id]
    odds = rows["odds"].to_numpy(dtype=float, na_value=np.nan)
    return _view(race_id, rows["horse_no"].to_numpy(), odds, selection)


def _qualifying(view: RaceView) -> tuple[dict[int, float], dict[int, int], int | None]:
    """The view's WIN prices, their ranks and its favourite: None unless Place is sold on the
    runners priced (jra.yaml) and the favourite is unique (#83's step-2 race)."""
    prices, ranks = _win_prices(view), win_ranks(view)
    favourites = [h for h, rank in ranks.items() if rank == 1]
    if _place_pool().places_for(len(prices)) == 0 or len(favourites) != 1:
        return prices, ranks, None
    return prices, ranks, favourites[0]


def e14_selection(view: RaceView) -> list[int]:
    """E14: the view's unique favourite when its WIN price is at #82's floor (`at_floor`: at or
    below 1.1) and Place is sold on the runners priced; otherwise no pick."""
    prices, _, favourite = _qualifying(view)
    if favourite is None or not bool(at_floor(pd.Series([prices[favourite]])).iloc[0]):
        return []
    return [favourite]


def e15_selection(view: RaceView) -> list[int]:
    """E15 step 2 (#83): behind a unique favourite at or under STEP2_FAV_MAX (within 1e-9), with
    Place sold on the runners priced, the runners ranked 2 and 3 by WIN odds, in rank order."""
    prices, ranks, favourite = _qualifying(view)
    if favourite is None or prices[favourite] > STEP2_FAV_MAX + _EPS:
        return []
    return sorted((h for h, r in ranks.items() if r in STEP2_RANKS), key=lambda h: (ranks[h], h))


RULES: dict[str, Callable[[RaceView], list[int]]] = {"E14": e14_selection, "E15": e15_selection}


def picks(
    board: pd.DataFrame,
    *,
    rules: Mapping[str, Callable[[RaceView], list[int]]] = RULES,
    selection: str = TEN_AM,
) -> pd.DataFrame:
    """One row per pick of each rule on each race of `board` (race_id, horse_no, odds): its
    hypothesis_id, race_id and horse_no, by race then rule."""
    rows = []
    priced = board.loc[board["odds"].notna()]
    races = priced["race_id"].to_numpy(dtype=object)
    for race_id, part in priced.groupby(races, sort=True):
        odds = part["odds"].to_numpy(dtype=float, na_value=np.nan)
        view = _view(race_id, part["horse_no"].to_numpy(), odds, selection)
        for hypothesis, choose in rules.items():
            rows += [(hypothesis, race_id, int(h)) for h in choose(view)]
    frame = pd.DataFrame(rows, columns=PICK_COLUMNS)
    return frame.astype({"hypothesis_id": object, "race_id": object, "horse_no": "int64"})


def select_10am(
    con,
    race_ids: Sequence[str],
    *,
    rules: Mapping,
    decision_utc: pd.Series | None = None,
) -> pd.DataFrame:
    """E14's and E15's picks on `board_10am`'s board (same arguments): one row per selected
    runner, hypothesis_id, race_id, horse_no, horse_id and its board odds. Reads `jrdb_pre_race`
    only."""
    board = board_10am(con, race_ids, rules=rules, decision_utc=decision_utc)
    chosen = picks(board)
    return chosen.merge(
        board[["race_id", "horse_no", "horse_id", "odds"]],
        on=["race_id", "horse_no"],
        how="left",
        validate="many_to_one",
    )


# --------------------------------------------------------------------------- settlement


def final_board(runners: pd.DataFrame, race_ids) -> pd.DataFrame:
    """The final Win price of the starters (not scratched, cleaned odds) of `race_ids`: race_id,
    horse_no, odds; E14's look-ahead board."""
    rows = runners.loc[runners["race_id"].isin(list(race_ids))]
    scratched = rows["is_scratched"].astype("boolean").fillna(False).to_numpy(dtype=bool)
    odds = clean_odds(rows["win_odds"].to_numpy(dtype=float, na_value=np.nan))
    return pd.DataFrame(
        {
            "race_id": rows["race_id"].astype(object).to_numpy(),
            "horse_no": rows["horse_no"].astype("int64").to_numpy(),
            "odds": np.where(scratched, np.nan, odds),
        }
    )


def settle_place(chosen: pd.DataFrame, runners: pd.DataFrame, paid: pd.DataFrame) -> pd.DataFrame:
    """`chosen` (race_id, horse_no) with `return_per_100`, one 100-yen Place ticket each at the
    final PLACE dividend (`paid`: the PLACE rows of the dividends table, yen per unit stake): the
    dividend when its horse paid, 0 when unplaced, the stake back (100) on a refund row or a
    runner the store marks scratched; NaN (not scored) in a race with no PLACE row (no paid
    record). `refunded` marks the stake-back tickets. A (race, horse) paid twice is a ValueError."""
    unit = float(load_source(COUNTRY, "jra").unit_stake)
    keys = chosen[["race_id", "horse_no"]].astype({"race_id": object, "horse_no": "int64"})
    horse = pd.to_numeric(paid["combination"], errors="coerce")
    rows = pd.DataFrame(
        {
            "race_id": paid["race_id"].astype(object).to_numpy(),
            "horse_no": horse.to_numpy(dtype=float, na_value=np.nan),
            "dividend": paid["dividend"].to_numpy(dtype=float, na_value=np.nan),
            "is_refund": paid["is_refund"].astype("boolean").fillna(False).to_numpy(dtype=bool),
        }
    )
    rows = rows.loc[~np.isnan(rows["horse_no"].to_numpy())].astype({"horse_no": "int64"})
    if rows.duplicated(["race_id", "horse_no"]).any():
        raise ValueError("a PLACE dividend row repeats a (race, horse)")
    merged = keys.merge(rows, on=["race_id", "horse_no"], how="left", validate="many_to_one")
    flagged = runners["is_scratched"].astype("boolean").fillna(False).to_numpy(dtype=bool)
    gone = set(
        zip(
            runners["race_id"].astype(object).to_numpy()[flagged],
            runners["horse_no"].astype("int64").to_numpy()[flagged],
            strict=True,
        )
    )
    pairs = zip(merged["race_id"], merged["horse_no"], strict=True)
    scratched = np.array([(r, int(h)) in gone for r, h in pairs], dtype=bool)
    refunded = scratched | merged["is_refund"].astype("boolean").fillna(False).to_numpy(dtype=bool)
    recorded = merged["race_id"].isin(rows["race_id"].unique()).to_numpy(dtype=bool)
    paid_out = np.nan_to_num(merged["dividend"].to_numpy(dtype=float, na_value=np.nan)) * 100 / unit
    value = np.where(refunded, 100.0, paid_out)
    out = chosen.reset_index(drop=True).copy()
    out["return_per_100"] = np.where(recorded, value, np.nan)
    out["refunded"] = refunded & recorded
    return out


# --------------------------------------------------------------------------- the specs


def bootstrap_settings() -> dict:
    """D7's bootstrap: scoring.yaml's level and replicates, this study's cluster unit and seed."""
    boot = load_country_yaml(COUNTRY, "scoring")["bootstrap"]
    if boot["sided"] != "one-sided" or boot["cluster_unit"] != CONFIG["cluster_unit"]:
        raise ValueError(f"jrdb_board.yaml's cluster unit against scoring.yaml's: {boot}")
    return {
        "cluster_unit": CONFIG["cluster_unit"],
        "sided": "one-sided",
        "level": float(boot["level"]),
        "n_boot": int(boot["n_boot"]),
        "seed": int(CONFIG["bootstrap_seed"]),
    }


@dataclasses.dataclass(frozen=True)
class Variant:
    """One registry record's identity: hypothesis, selection board ('10am' or 'final') and lag."""

    hypothesis_id: str
    board: str
    lag: float

    @property
    def family_id(self) -> str:
        return FAMILIES[self.hypothesis_id]

    @property
    def name(self) -> str:
        rule = "heavy_favourite" if self.hypothesis_id == "E14" else "ranks_2_3"
        where = "board_10am" if self.board == "10am" else "final_look_ahead"
        return f"place:{rule}:{where}:lag={self.lag:g}"


def variants(lags: Sequence[float]) -> list[Variant]:
    """Per lag: E14 on the 10am board, E14 on the final price (look-ahead), E15 at 10am."""
    return [
        Variant(h, board, lag)
        for lag in lags
        for h, board in (("E14", "10am"), ("E14", "final"), ("E15", "10am"))
    ]


def _rule_text(v: Variant, minutes: int) -> str:
    board = (
        f"JRDB's 10am (TYB) board at t = post - {minutes} min, released {v.lag:g} min after its "
        "odds time"
        if v.board == "10am"
        else "the final Win price (look-ahead), on the races of the 10am variant at the same lag "
        f"({v.lag:g} min)"
    )
    if v.hypothesis_id == "E14":
        return (
            "E14: one ¥100 Place ticket on the unique favourite at #82's floor (WIN odds at or "
            f"below 1.1), five or more runners priced, on {board}"
        )
    return (
        "E15 step 2 (#83): one ¥100 Place ticket on each runner ranked 2 or 3 behind a unique "
        f"favourite at or under {STEP2_FAV_MAX:g}, five or more runners priced, on {board}"
    )


def _block(v: Variant, minutes: int, level: float) -> dict:
    """The record's params['leaderboard'] (docs/specs/leaderboard.md's convention)."""
    return {
        "kind": "rule" if v.board == "10am" else "comparator",
        "pool": POOL,
        "rule": _rule_text(v, minutes),
        "selection": "decision_time" if v.board == "10am" else "look_ahead",
        "payout_rate": payout_rate(POOL),
        "ci_level": level,
        "n_unit": "bets",
    }


def _components(v: Variant, minutes: int) -> dict[str, str]:
    return {
        "pool": POOL,
        "board": "jrdb_tyb_10am" if v.board == "10am" else "final_win_odds",
        "release_lag_min": f"{v.lag:g}",
        "decision_time_min": str(minutes),
    }


def _params(v: Variant, minutes: int, level: float) -> dict:
    rule = (
        {"floor": "avoidance_price.at_floor (WIN odds <= 1.1)"}
        if v.hypothesis_id == "E14"
        else {"fav_max": STEP2_FAV_MAX, "ranks": list(STEP2_RANKS)}
    )
    return {"leaderboard": _block(v, minutes, level), "min_priced": MIN_PRICED, **rule}


def build_specs(grid: snapshot.DecisionGrid, boot: dict) -> dict[str, dict]:
    """Both families' pre-registered specs, by family id, frozen before any store row is read."""
    if _place_pool().places_for(MIN_PRICED) == 0 or _place_pool().places_for(MIN_PRICED - 1):
        raise ValueError(f"jra.yaml no longer sells Place from {MIN_PRICED} starters")
    board = CONFIG["board"]
    lags = release_lags(board)
    common = {
        "ticket": TICKET,
        "sources": list(SOURCES),
        "board": {
            "table": "jrdb_pre_race (JRDB TYB): tyb_win_odds taken at tyb_odds_time, HHMM on the "
            f"{board['tz']} clock of race_date (about 10:00, the 10am board)",
            "reader": "board_vs_final.jrdb_board (#103): core.store.asof.read_asof under a column "
            "rule on the release time, at each race's own t; a runner released after t is not on "
            "the board",
            "release": "odds time + release_lag_min. availability.yaml has no release-time rule "
            "for TYB (its tyb_ columns are labels), so each lag is a counted variant (owner "
            "amendment on #84, 2026-11-27): every rule runs once per lag",
            "release_lags_min": list(lags),
            "tz": board["tz"],
            "never": "filled from runners.win_odds, a final-odds table or kyi_base_odds; a missing "
            "or malformed odds time, or missing TYB odds, puts the runner on no board",
            "proxy": "08 §5.4 step 2: the 10am board is a weaker proxy for the board at t than a "
            "logged board; this family is kept apart from #82 and #83",
        },
        "decision_time": {
            "minutes_before_post": grid.primary,
            "rule": "t = races.post_utc (availability.yaml's derived post) minus D2's primary "
            "minutes (config/decision.yaml); a race without a post time has no t and no board",
        },
        "races": "development days only (read_store_table drops holdout days in the scan, then "
        f"split_off) from {PRICE_ERA_START.isoformat()} (D10); races with status 'run'; a race "
        "is in a lag's universe when its 10am board at t prices at least one runner",
        "place_sold": f"{MIN_PRICED} or more runners priced on the board read (jra.yaml's "
        "smallest field that sells Place, places_for > 0)",
        "selection_reads": "the board alone: never the final odds, the dividends or the results",
        "settlement": "one 100-yen PLACE ticket per pick at the final PLACE dividend (the "
        "dividends table's row of its horse number, yen per 100); 0 when unplaced; the stake "
        "back (100) on a refund row or a runner the store marks scratched; a pick in a race with "
        "no PLACE dividend row (no paid record) is not scored and is counted",
        "metric": "return_per_100: the mean return per ¥100 staked over the scored bets, with "
        "D7's one-sided bounds (a bootstrap over meetings of the bets; scoring.yaml's level and "
        "replicates); n in bets; n_meetings; the counts of races and bets beside it",
        "bootstrap": boot,
        "cluster_unit": CONFIG["cluster_unit"],
        "fold_scheme": f"{SCHEME}: nothing is fitted; every development race once",
        "leaderboard": "each variant a withheld PLACE row of the private leaderboard through the "
        "registry convention (docs/specs/leaderboard.md), ranked with every other option; "
        "nothing is adopted (D16, D19)",
        "records": "one per variant (hypothesis x selection board x lag), failures included "
        "(status failed, the reason in notes)",
        "holdout": "never read and never opened (D11-D15)",
        "d21": "every output is JRDB-derived: written through write_report outside the "
        "repository; registry values withheld in the committed summary",
    }
    e14 = {
        "family_id": FAMILIES["E14"],
        "hypothesis": "E14: heavy-favourite Place selected on the 10am board at t, beside the "
        "same rule selected at the final price (look-ahead) on the same races, each its return "
        "per ¥100 at the final Place dividend. The null is the starting point: no edge over the "
        "market (a return at or below the Place payout rate) and no gain from selecting at 10am "
        "over selecting at the final; the two are read side by side on the leaderboard, not "
        "tested against each other here",
        "rule": "the board's unique favourite (WIN rank 1 by avoidance_price.win_ranks, no tie) "
        "at #82's floor: avoidance_price.at_floor, WIN odds at or below 1.1 within 1e-9; Place "
        f"sold ({MIN_PRICED}+ priced); one pick per race at most",
        "comparator": "look-ahead: the same rule on the final runners.win_odds (netkeiba, cleaned "
        "by core.pricing.clean_odds) of the starters (not scratched), on the same races (the "
        "10am variant's universe at the same lag); a leaderboard comparator row, not a bet "
        "placeable at t",
        "variants": [v.name for v in variants(lags) if v.hypothesis_id == "E14"],
        **common,
    }
    e15 = {
        "family_id": FAMILIES["E15"],
        "hypothesis": "E15 step 2: ranks 2-3 Place behind a favourite at or under 1.5, selected "
        "on the 10am board at t: its return per ¥100 at the final Place dividend. The null is "
        "the starting point: no edge over the market (a return at or below the Place payout "
        "rate). #83's odds-matched expectation is not computed here: the row ranks by its "
        "return per ¥100 (owner reframe 2026-11-27)",
        "rule": f"#83's step 2 (coplacer.STEP2_FAV_MAX = {STEP2_FAV_MAX:g}): {MIN_PRICED}+ "
        "runners priced on the board, a unique favourite at or under 1.5 within 1e-9, a pick on "
        "each runner ranked 2 or 3 (1 + the runners priced strictly shorter; ties share a rank)",
        "comparator": "none here: the request measures E15 step 2 at 10am only; #83's family "
        "japan-coplacer-place-e15 holds its final-price reconciliation",
        "variants": [v.name for v in variants(lags) if v.hypothesis_id == "E15"],
        **common,
    }
    return {FAMILIES["E14"]: e14, FAMILIES["E15"]: e15}


def freeze() -> tuple[Registry, dict, snapshot.DecisionGrid, dict[str, str]]:
    """Both families frozen in the japan registry; their spec hashes by family."""
    grid, boot = snapshot.load_decision_grid(), bootstrap_settings()
    specs = build_specs(grid, boot)
    registry = default_registry(COUNTRY)
    hashes = {family: registry.freeze_family(family, spec) for family, spec in specs.items()}
    return registry, boot, grid, hashes


# --------------------------------------------------------------------------- reading and scoring


def read_development() -> dict[str, pd.DataFrame]:
    """Development rows of the price era, column- and date-scoped (holdout days dropped in the
    scan, then `split_off`). The dividends table has no date column: its PLACE rows are read
    column-scoped, of the development races only (filtered in the scan)."""
    out = {}
    for name, columns in (
        ("runners", RUNNER_COLUMNS),
        ("races", RACE_COLUMNS),
        ("jrdb_pre_race", JRDB_COLUMNS),
    ):
        table = read_store_table(
            name, columns=columns, start=PRICE_ERA_START, end=date.max, touches_price=True
        )
        out[name], _ = split_off(table.to_pandas(date_as_object=False), "race_date", COUNTRY)
    races = pa.array(out["races"]["race_id"].astype(str).unique())
    dataset = ds.dataset(paths.processed_dir("jra") / "dividends.parquet", format="parquet")
    out["dividends"] = dataset.to_table(
        columns=DIVIDEND_COLUMNS,
        filter=(ds.field("pool") == pa.scalar(POOL)) & ds.field("race_id").isin(races),
    ).to_pandas()
    return out


def decision_times(races: pd.DataFrame, minutes: float) -> pd.Series:
    """Each run race's t, its post (`post_times`) minus `minutes`, by race_id; races without a
    post time left out."""
    run = races.loc[races["status"].eq("run").to_numpy(dtype=bool, na_value=False)]
    posts = pd.to_datetime(post_times(run), utc=True)
    t = (posts - pd.Timedelta(minutes=float(minutes))).dropna()
    t.index = t.index.astype(object)
    return t


def _metrics(settled: pd.DataFrame, meeting_of: pd.Series, boot: dict, counts: dict) -> tuple:
    """The development metrics of one variant's settled picks (NoBet without a scored bet)."""
    scored = settled.loc[settled["return_per_100"].notna()]
    if scored.empty:
        raise NoBet("no settled bet: nothing to measure")
    index = pd.RangeIndex(len(scored))
    clusters = scored["race_id"].map(meeting_of).to_numpy(dtype=object)
    iv = paired_bootstrap(
        pd.Series(scored["return_per_100"].to_numpy(dtype=float), index=index),
        pd.Series(clusters, index=index),
        n_boot=boot["n_boot"],
        level=boot["level"],
        seed=boot["seed"],
    )
    if not all(math.isfinite(v) for v in (iv.mean, iv.lo, iv.hi)):
        raise ValueError("the return or its bounds are not finite")
    metrics = [
        FoldMetric(FOLD, "return_per_100", iv.mean, iv.lo, iv.hi, len(scored)),
        FoldMetric(FOLD, "n_meetings", float(iv.n_clusters), None, None, iv.n_clusters),
    ]
    metrics += [FoldMetric(FOLD, k, float(v), None, None, int(v)) for k, v in counts.items()]
    return tuple(metrics)


def score_lag(data: Mapping[str, pd.DataFrame], t: pd.Series, lag: float, boot: dict, tz: str):
    """Per variant of `lag`: its metrics, or the exception that stopped it."""
    con = duckdb.connect(":memory:")
    try:
        con.register("jrdb_pre_race", _arrow(data["jrdb_pre_race"]))
        rules = {"tz": tz, "release_lag_min": lag}
        board = board_10am(con, list(t.index), rules=rules, decision_utc=t)
    finally:
        con.close()
    board = board.loc[board["odds"].notna().to_numpy(dtype=bool)]
    universe = board["race_id"].unique()
    races = data["races"]
    meeting_of = pd.Series(
        races[CLUSTER_COLUMNS[CONFIG["cluster_unit"]]].astype(object).to_numpy(),
        index=races["race_id"].astype(object).to_numpy(),
    )
    chosen = {
        "10am": picks(board),
        "final": picks(
            final_board(data["runners"], universe),
            rules={"E14": e14_selection},
            selection=LOOK_AHEAD,
        ),
    }
    out = {}
    for v in variants([lag]):
        try:
            mine = chosen[v.board]
            mine = mine.loc[mine["hypothesis_id"].eq(v.hypothesis_id).to_numpy(dtype=bool)]
            settled = settle_place(mine, data["runners"], data["dividends"])
            counts = {
                "races_with_board": len(universe),
                "races_selected": int(mine["race_id"].nunique()),
                "bets": len(mine),
                "bets_without_paid_record": int(settled["return_per_100"].isna().sum()),
                "bets_refunded": int(settled["refunded"].sum()),
            }
            out[v] = _metrics(settled, meeting_of, boot, counts)
        except Exception as exc:  # a failed variant is a registry record, never dropped
            out[v] = exc
    return out


# --------------------------------------------------------------------------- records and outputs


def _record(
    v: Variant, result, *, grid, boot: dict, git_sha: str, builds: dict[str, str]
) -> RunRecord:
    failed = isinstance(result, BaseException)
    return RunRecord(
        hypothesis_id=v.hypothesis_id,
        family_id=v.family_id,
        variant=v.name,
        ticket=TICKET,
        git_sha=git_sha,
        data_builds=dict(builds),
        sources=SOURCES,
        fold_scheme=SCHEME,
        components=_components(v, grid.primary),
        params=_params(v, grid.primary, boot["level"]),
        metrics=() if failed else tuple(result),
        status="failed" if failed else "scored",
        notes={"reason": f"{type(result).__name__}: {result}"} if failed else None,
    )


def _append_new(registry: Registry, records: list[RunRecord]) -> tuple[dict, int]:
    """Append the records the families do not already hold (one equal to a held record but for
    its git commit is the same run reproduced); the run ids by family and variant, a held
    record's own id for one not appended."""

    def same(r: RunRecord) -> str:
        return json.dumps(dataclasses.asdict(dataclasses.replace(r, git_sha="")), sort_keys=True)

    held = {
        same(r): _sha256(_canonical(_record_data(r)))
        for r in registry.records()
        if r.family_id in FAMILIES.values()
    }
    ids, appended = {}, 0
    for record in records:
        key = f"{record.family_id}/{record.variant}"
        if same(record) in held:
            ids[key] = held[same(record)]
            continue
        ids[key] = registry.append(record)
        appended += 1
    return ids, appended


class _Records:
    """The two families' records, for `rows_from_registry` (it reads `records()` only)."""

    def __init__(self, registry: Registry) -> None:
        self._records = [r for r in registry.records() if r.family_id in FAMILIES.values()]

    def records(self, family_id: str | None = None) -> list[RunRecord]:
        return [r for r in self._records if family_id is None or r.family_id == family_id]


def _figure(value: float | None) -> str:
    return "" if value is None else f"{value:.6g}"


def render_report(records: Sequence[RunRecord], about: Mapping[str, str]) -> str:
    """The private report: per variant its status, return per ¥100 with D7's bounds and counts,
    or why it failed. Aggregates only, never a race or runner row."""
    lines = [f"# JRDB 10am-board proxies for E14 and E15 step 2 ({COUNTRY}, #{TICKET})", ""]
    lines += [*(f"- {k}: {v}" for k, v in about.items())]
    lines += ["- built on JRDB (D21): private, never published", ""]
    lines += [
        "Each scored row: one ¥100 Place ticket per pick at the final PLACE dividend; return per "
        "¥100 staked, the mean over the scored bets, with D7's one-sided bounds [lo, hi] (a "
        "bootstrap over meetings). 'board_10am' rows select on JRDB's TYB board at t; "
        "'final_look_ahead' rows select on the final Win price of the same races (E14's "
        "comparator, not placeable at t). Every rule runs once per release lag (minutes from "
        "the board's odds time to its release), each lag a counted variant.",
        "",
    ]
    rows = []
    for r in records:
        found = {m.metric: m for m in r.metrics}
        row = {"E": r.hypothesis_id, "family": r.family_id, "variant": r.variant}
        row["status"] = r.status
        ret = found.get("return_per_100")
        row["return per ¥100"] = "" if ret is None else _figure(ret.value)
        row["lo"] = "" if ret is None else _figure(ret.lo)
        row["hi"] = "" if ret is None else _figure(ret.hi)
        row["bets scored"] = "" if ret is None else ret.n
        for name in COUNTS:
            row[name] = found[name].n if name in found else ""
        row["note"] = (r.notes or {}).get("reason", "")
        rows.append(row)
    lines += ["## Variants (one registry record each)", "", _markdown_table(rows), ""]
    return "\n".join(lines)


def write_outputs(
    out_dir: Path, records: Sequence[RunRecord], rows: list[LeaderboardRow], about: Mapping
) -> dict[str, Path]:
    """The report and the families' private leaderboard (Markdown and JSON) under `out_dir`,
    each through `write_report` with the sources netkeiba and jrdb."""
    stem = f"jrdb-10am-board-{COUNTRY}"
    title = f"{', '.join(FAMILIES.values())} (private)"
    return {
        "report": write_report(
            out_dir / f"{stem}.md", render_report(records, about), sources=SOURCES
        ),
        "leaderboard": write_report(
            out_dir / f"{stem}-leaderboard.md",
            render_markdown(rows, title=title, public=False),
            sources=SOURCES,
        ),
        "leaderboard_json": write_report(
            out_dir / f"{stem}-leaderboard.json", to_json(rows), sources=SOURCES
        ),
    }


def run_study(out_dir: Path | str | None = None) -> dict:
    """Freeze both families, then run them on Japan's development data and write the private
    outputs. A failed read fails every variant, a failed lag its variants: each a failed record
    (the reason in its notes); the result's `failed` lists them."""
    target = paths.reports_dir() if out_dir is None else out_dir
    out_dir = _guarded(target)  # LicensedOutputInRepo, OutsideDataDir: before anything is written
    registry, boot, grid, hashes = freeze()  # before any store row is read
    builds = {
        **{f"jra_{name}": _build(name) for name in ("runners", "races")},
        **{name: _build(name) for name in ("dividends", "jrdb_pre_race")},
    }
    board = CONFIG["board"]
    lags = release_lags(board)
    results: dict[Variant, object] = {}
    try:
        data = read_development()
        t = decision_times(data["races"], grid.primary)
        for lag in lags:
            try:
                results |= score_lag(data, t, lag, boot, board["tz"])
            except Exception as exc:  # a failed lag fails its variants
                results |= dict.fromkeys(variants([lag]), exc)
    except Exception as exc:  # a failed read fails every variant
        results = dict.fromkeys(variants(lags), exc)
    git_sha = _git_sha()
    ordered = sorted(variants(lags), key=lambda v: (v.hypothesis_id, v.board, v.lag))
    records = [
        _record(v, results[v], grid=grid, boot=boot, git_sha=git_sha, builds=builds)
        for v in ordered
    ]
    ids, appended = _append_new(registry, records)
    rows = rows_from_registry(_Records(registry))
    about = {
        "families": ", ".join(f"`{f}` (spec sha256 `{h}`)" for f, h in hashes.items()),
        "git": git_sha,
        "builds": ", ".join(builds.values()),
        "records": f"{appended} appended; run ids by variant: {json.dumps(ids)}",
        "written (UTC)": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    written = write_outputs(out_dir, records, rows, about)
    update_summary(registry, list(FAMILIES.values()), summary_dir(COUNTRY))
    failed = [f"{r.family_id}/{r.variant}" for r in records if r.status == "failed"]
    return {
        "families": dict(hashes),
        "registry_path": str(registry.path),
        "record_ids": ids,
        "records_appended": appended,
        "outputs": {k: str(v) for k, v in written.items()},
        "failed": failed,
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m horsetrack.countries.japan.studies.jrdb_board")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--freeze", action="store_true", help="freeze both families' specs only")
    mode.add_argument("--run", action="store_true", help="freeze, then run both families")
    parser.add_argument(
        "--out", type=Path, default=None, help="output directory, under $HORSETRACK_DATA_DIR"
    )
    args = parser.parse_args(argv)
    if args.freeze:
        _, _, _, hashes = freeze()
        print(json.dumps({"families": hashes}, indent=2))
        return 0
    try:
        result = run_study(args.out)
    except (OutsideDataDir, paths.DataDirInsideRepo) as exc:  # refused, nothing written
        print(f"error: {exc}", file=sys.stderr)
        return 2
    # The run ids hash JRDB-derived metrics (D21): they stay in the private report.
    shown = {k: v for k, v in result.items() if k != "record_ids"}
    print(json.dumps(shown, indent=2))
    if result["failed"]:
        print(f"error: variants not scored: {result['failed']}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
