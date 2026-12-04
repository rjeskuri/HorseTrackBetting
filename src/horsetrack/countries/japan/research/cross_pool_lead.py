"""Whether Place, Quinella or bracket money leads Win, controlled for board freshness (#1071;
epic #1022, Astra's test 4): the family `japan-cross-pool-lead-v1`, pre-registered.

`lead_features(panel, pairs, *, checkpoint, lag_interval)` reads the capture panel
(`load_captures`) and the pair panel (`load_pairs`' `pairs_board`) at the Win decision at T-k,
d = post - k min (post = a race's earliest capture's stamp_utc + min_to_post). Every pool's board is
the latest one (by stamp_utc) whose avail_utc is strictly before d, whatever its checkpoint label:
Win and Place on the captures, Quinella and bracket on the pair panel (a pair board, one race x
pool x checkpoint, stamped and available at its rows' latest); a pool with none adds NaN. The
runners are the horses not scratched on the Win board read. The shares are
`cross_pool_mining`'s Harville fits (#821), each on its own available board:

- `place_minus_win`, `qn_minus_win`, `bq_minus_win`, `consensus_minus_win`: each implied share (the
  consensus the pool-weighted mean of the defined shares) less the Win share w;
- `<feature>_change`: the feature on each pool's latest available board less the same feature on
  each pool's board before it (the change between available boards);
- `qn_lead_gap`, `qn_lead_unpriced`: the lead board is the latest available Quinella board stamped
  `lag_interval` = (lo, hi) seconds before d (lo <= d - stamp <= hi); its implied share less the
  Win share on the latest available capture stamped at or before it, and less w now;
- `<pool>_board_age_s` (d - the board's stamp, seconds) and `<pool>_board_utc` (its stamp) per pool.

The study reads rows (one per race x horse x checkpoint, 11 and 6) with the frozen incumbent's
out-of-fold stack p (#1045's watch and confirm at ridge 100, no quadratic: the flat member
`stack_c4_v2_flat_r100q0-t<k>`, #1065, as #1068 reads it) and these columns at T-6. The incumbent
is #1045's watch and confirm: watched at T-11 at ratio p / q_proj >= k_w (k_w per fold by
`watch_confirm.walk_forward_k`, objective mean), bet Win at T-6 when the projected move
m > `move_c`. Each pack (Place, Quinella, bracket, the consensus) replaces that confirmation
by an offset conditional logit (`models.meta`, offset ln q_proj at T-6) on
r11 = ln(p11 / q_proj11), m, the pack's columns and each column x r11 and x m, fitted per stack
fold on the earlier folds' days up to that fold's member_train_end (the fold's embargo): a
watched runner is bet when ln(p_pack / q6) > move_c. Each pack's placebo permutes its columns as
one tuple within (Win board age band x Win odds band) strata (`placebo_permute`); C4 fits every
pack's columns together; the selector picks per fold, among the incumbent and the packs, the best
return per ¥100 on the earlier folds' bets with at least n_min of them (else the incumbent).
Every variant bets the common eligible race set (the races on both boards with a Win board at
T-6), Win ¥100 at the final dividend after the ¥30,000 day cap (`betting.day_cap`).
`freshness_matched` compares each pack's kept bets with the incumbent's per Win-board age band.

`run(rows, *, spec, registry, out_dir)` refuses (`FamilyNotFrozen`) before it touches the rows
unless `spec.family_id` is frozen with exactly `family_spec(spec)`; drops holdout days (never
opens the holdout); appends one licensed record per variant (2N + 3); writes the private report
through `write_report`. `horsetrack japan cross-pool-lead freeze|run`. Nothing here places or sizes
a bet.
"""

from __future__ import annotations

import hashlib
import itertools
import math
from dataclasses import dataclass, field
from datetime import date, datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import typer

from horsetrack.core import env, paths
from horsetrack.core.eval.registry import FoldMetric, Registry, RunRecord, _spec_hash
from horsetrack.core.eval.reports import LicensedOutputInRepo, is_inside, write_report
from horsetrack.countries.japan.betting import day_cap
from horsetrack.countries.japan.models.meta import MetaSpec, fit_meta
from horsetrack.countries.japan.research import cross_pool_mining as xp
from horsetrack.countries.japan.research import ensemble, mining
from horsetrack.countries.japan.research import watch_confirm as wc

COUNTRY = "japan"
TICKET = 1071
FAMILY = "japan-cross-pool-lead-v1"
WATCH, CONFIRM = wc.WATCH, wc.CONFIRM
CHECKPOINTS = (WATCH, CONFIRM)
POOLS = ("win", "place", "quinella", "bracket")
PACKS = ("place", "quinella", "bracket", "consensus")
PACK_COLUMNS = {
    "place": ("place_minus_win", "place_minus_win_change"),
    "quinella": ("qn_minus_win", "qn_minus_win_change", "qn_lead_gap", "qn_lead_unpriced"),
    "bracket": ("bq_minus_win", "bq_minus_win_change"),
    "consensus": ("consensus_minus_win", "consensus_minus_win_change"),
}
FEATURE_COLUMNS = tuple(c for pack in PACKS for c in PACK_COLUMNS[pack])
AGE_BANDS = (0.0, 60.0, 180.0, 600.0)  # seconds: the Win board's age at the decision
ODDS_BANDS = (1.0, 3.0, 7.0, 15.0, 40.0)  # the Win odds on that board
LAG_INTERVAL = (240.0, 900.0)  # seconds before d within which the lead Quinella board falls
MOVE_C = 0.02
INCUMBENT = "stack_c4_v2_flat_r100q0"  # #1045's flat grid member at ridge 100, no quadratic
RIDGE = 10.0
FOLD = mining.WALK_FORWARD
FOLD_SCHEME = "walk_forward:member_fold"
SELECTION = f"predicted_final@T-{CONFIRM}"
SOURCES = mining.SOURCES
# the pair boards the command reads; availability, not the label, picks the one used
PAIR_BOARDS = ("t30", "t20", "t11", "t6")
PANEL_COLUMNS = (*xp.PANEL_COLUMNS, "avail_utc")
PAIR_COLUMNS = ("race_id", "pool", "pair", "checkpoint", "stamp_utc", "avail_utc", "odds")
KEYS = ("race_id", "horse_no", "horse_id", "checkpoint")
HYPOTHESIS = (
    "Place, Quinella or bracket money reaches the Win price with a delay, most on the stack's "
    "watched runners: a pack's out-of-fold confirmation returns more per 100 yen than the Win-only "
    "watch and confirm on the same races within the same Win board age band, and more than its "
    "placebo; the null, the starting point: no pack beats the incumbent once the Win board's "
    "freshness is matched, or the lead is already on the available Win board"
)
_S = 1_000_000_000  # nanoseconds a second
_NAT = np.iinfo(np.int64).min
_BOARD = "board"


class FamilyNotFrozen(ValueError):
    """The family is not frozen with exactly `family_spec(spec)`: nothing was read."""


# --------------------------------------------------------------------------- the features


def _ns(values: pd.Series) -> np.ndarray:
    naive = pd.to_datetime(values, utc=True).dt.tz_convert(None).astype("datetime64[ns]")
    return naive.to_numpy().view("int64")


def _utc(ns: np.ndarray) -> pd.Series:
    return pd.Series(np.asarray(ns, dtype="int64").view("datetime64[ns]")).dt.tz_localize("UTC")


def _empty() -> pd.DataFrame:
    out = pd.DataFrame(
        {
            "race_id": pd.Series(dtype=object),
            "horse_no": pd.Series(dtype="int64"),
            "horse_id": pd.Series(dtype=object),
            "checkpoint": pd.Series(dtype="int64"),
            "win_odds": pd.Series(dtype="float64"),
        }
    )
    for name in FEATURE_COLUMNS:
        out[name] = pd.Series(dtype="float64")
    for pool in POOLS:
        out[f"{pool}_board_age_s"] = pd.Series(dtype="float64")
        out[f"{pool}_board_utc"] = pd.Series(dtype="datetime64[ns, UTC]")
    return out


def _boards(table: pd.DataFrame, keys: list[str]) -> tuple[pd.Series, pd.Series]:
    """Per key, the latest board's stamp and the stamp of the board before it (Int64)."""
    stamps = table[[*keys, "_stamp"]].drop_duplicates()
    now = stamps.groupby(keys, sort=False)["_stamp"].max().rename("_now")
    stamps = stamps.join(now, on=keys)
    earlier = stamps.loc[stamps["_stamp"].to_numpy() < stamps["_now"].to_numpy()]
    prev = earlier.groupby(keys, sort=False)["_stamp"].max()
    return now.astype("Int64"), prev.astype("Int64")


def _at(table: pd.DataFrame, keys: list[str], stamps: pd.Series) -> pd.DataFrame:
    """The rows of `table` on the board stamped `stamps` (indexed by `keys`) of each key."""
    stamps = stamps.dropna()
    if stamps.empty or table.empty:
        return table.iloc[0:0]
    chosen = stamps.astype("int64").rename("_stamp").reset_index()
    return table.merge(chosen, on=[*keys, "_stamp"], how="inner")


def _of_pool(stamps: pd.Series, pool: str) -> pd.Series:
    """The (race_id, pool)-indexed `stamps` of one pool, indexed by race_id."""
    if stamps.empty:
        return pd.Series(dtype="Int64", index=pd.Index([], dtype=object, name="race_id"))
    return stamps.loc[stamps.index.get_level_values("pool") == pool].droplevel("pool")


@dataclass(frozen=True, eq=False)
class _Field:
    """The runners now and their slots: one race a row of an (R, W) grid."""

    keys: pd.DataFrame  # race_id, horse_no in grid order
    races: pd.Index
    r: np.ndarray
    i: np.ndarray
    slot: pd.DataFrame
    bslot: pd.DataFrame
    member: np.ndarray
    n_runners: np.ndarray

    @property
    def shape(self) -> tuple[int, int]:
        return len(self.races), int(self.i.max()) + 1

    def grid(self, values) -> np.ndarray:
        return xp._grid(np.asarray(values, dtype=float), self.r, self.i, self.shape)

    def align(self, rows: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
        one = rows.drop_duplicates(["race_id", "horse_no"], keep="last")
        return self.keys.merge(one[["race_id", "horse_no", *columns]], how="left")


def _field(runners: pd.DataFrame, caps: pd.DataFrame) -> _Field:
    drawn = caps[["race_id", "horse_no"]].drop_duplicates().sort_values(["race_id", "horse_no"])
    rank = drawn.groupby("race_id", sort=False).cumcount().to_numpy() + 1
    count = drawn.groupby("race_id", sort=False)["horse_no"].transform("size").to_numpy()
    drawn = drawn.assign(bracket=xp._bracket_of(rank, count))
    runners = runners.sort_values(["race_id", "horse_no"], kind="mergesort")
    runners = runners.merge(drawn, on=["race_id", "horse_no"], how="left").reset_index(drop=True)
    races = pd.Index(sorted(runners["race_id"].unique()))
    r = races.get_indexer(runners["race_id"])
    i = runners.groupby("race_id", sort=False).cumcount().to_numpy()
    width = int(i.max()) + 1
    slot = pd.DataFrame(
        {"race_id": runners["race_id"].to_numpy(), "number": runners["horse_no"].to_numpy()}
    ).assign(r=r, i=i)
    member = np.zeros((len(races), width, xp.BRACKETS))
    member[r, i, runners["bracket"].to_numpy(dtype="int64") - 1] = 1.0
    bslot = runners[["race_id", "bracket"]].drop_duplicates().rename(columns={"bracket": "number"})
    bslot = bslot.assign(
        r=races.get_indexer(bslot["race_id"]), i=bslot["number"].to_numpy(dtype="int64") - 1
    )
    return _Field(
        keys=runners[["race_id", "horse_no"]].astype({"horse_no": "int64"}),
        races=races,
        r=r,
        i=i,
        slot=slot,
        bslot=bslot,
        member=member,
        n_runners=np.bincount(r, minlength=len(races)),
    )


def _win(f: _Field, cap: pd.DataFrame) -> np.ndarray:
    if cap.empty:
        return np.full(f.shape, np.nan)
    cap = cap.reset_index(drop=True)
    return f.grid(f.align(cap.assign(w=xp._win_share(cap)), ["w"])["w"])


def _chances(f: _Field, rows: pd.DataFrame, pool: str, slot: pd.DataFrame, width: int):
    board = rows.assign(checkpoint=_BOARD)
    return xp._pair_chances(board, _BOARD, pool, slot, len(f.races), width)


def _shares(f: _Field, cap: pd.DataFrame, qn: pd.DataFrame, bq: pd.DataFrame) -> dict:
    """w and the Place, Quinella, bracket and consensus shares on the given boards."""
    n_races, width = f.shape
    w = _win(f, cap)
    got = f.align(cap, ["place_lo", *xp.POOL_OF.values()])
    lo = got["place_lo"].to_numpy(dtype=float)
    priced = np.isfinite(lo) & (lo > 0)
    inv = f.grid(np.where(priced, 1.0 / np.where(priced, lo, 1.0), np.nan))
    m = np.where(f.n_runners >= 8, 3.0, np.where(f.n_runners >= 5, 2.0, np.nan))
    total = np.nansum(inv, axis=1, keepdims=True)
    with np.errstate(invalid="ignore", divide="ignore"):
        target = m[:, None] * inv / total
    target[~(np.isfinite(m) & (total[:, 0] > 0))] = np.nan
    place = xp._fit_places(target, f.n_runners >= 8)
    qn_s = xp._fit_pairs(_chances(f, qn, xp.QN, f.slot, width))
    bq_s = xp._fit_brackets(w, f.member, _chances(f, bq, xp.BQ, f.bslot, xp.BRACKETS))[1]
    pools = got.groupby("race_id", sort=False)[list(xp.POOL_OF.values())].max()
    pools = pools.reindex(f.races).to_numpy(dtype=float)
    weighted, weight = np.zeros((n_races, width)), np.zeros((n_races, width))
    for col, share in enumerate((w, place, qn_s, bq_s)):
        p = pools[:, col][:, None]
        ok = np.isfinite(share) & np.isfinite(p) & (p > 0)
        weighted += np.where(ok, p * np.where(ok, share, 0.0), 0.0)
        weight += np.where(ok, p, 0.0)
    with np.errstate(invalid="ignore", divide="ignore"):
        consensus = np.where(weight > 0, weighted / weight, np.nan)
    return {"w": w, "place": place, "qn": qn_s, "bq": bq_s, "consensus": consensus}


def _differences(s: dict) -> dict:
    return {
        "place_minus_win": s["place"] - s["w"],
        "qn_minus_win": s["qn"] - s["w"],
        "bq_minus_win": s["bq"] - s["w"],
        "consensus_minus_win": s["consensus"] - s["w"],
    }


def lead_features(
    panel: pd.DataFrame,
    pairs: pd.DataFrame,
    *,
    checkpoint: int,
    lag_interval: tuple[float, float] = LAG_INTERVAL,
) -> pd.DataFrame:
    """One row per runner of every race with a capture available before d (module docstring):
    KEYS, win_odds, FEATURE_COLUMNS and each pool's board age and update time."""
    k = int(checkpoint)
    caps = panel.loc[:, list(PANEL_COLUMNS)]
    caps = caps.loc[caps[["stamp_utc", "avail_utc", "min_to_post"]].notna().all(axis=1)]
    if caps.empty:
        return _empty()
    caps = caps.assign(
        race_id=caps["race_id"].astype(str),
        horse_no=caps["horse_no"].astype("int64"),
        _stamp=_ns(caps["stamp_utc"]),
        _avail=_ns(caps["avail_utc"]),
    )
    post = caps["_stamp"].to_numpy() + np.rint(
        caps["min_to_post"].to_numpy(dtype=float) * 60 * _S
    ).astype("int64")
    post = (post + _S // 2) // _S * _S  # to the second
    first = caps.assign(_post=post).sort_values(["race_id", "_stamp"], kind="mergesort")
    first = first.drop_duplicates("race_id")
    decision = pd.Series(
        first["_post"].to_numpy() - k * 60 * _S, index=first["race_id"].to_numpy(), name="_d"
    )
    caps = caps.join(decision, on="race_id")
    caps = caps.loc[caps["_avail"].to_numpy() < caps["_d"].to_numpy()]
    caps = caps.sort_values(["race_id", "_stamp", "horse_no"], kind="mergesort")
    caps = caps.drop_duplicates(["race_id", "_stamp", "horse_no"], keep="last")
    if caps.empty:
        return _empty()

    board = pairs.loc[:, list(PAIR_COLUMNS)]
    board = board.loc[board[["stamp_utc", "avail_utc"]].notna().all(axis=1)]
    board = board.assign(race_id=board["race_id"].astype(str))
    board = board.loc[board["race_id"].isin(decision.index) & board["pool"].isin((xp.QN, xp.BQ))]
    board = board.assign(_stamp=_ns(board["stamp_utc"]), _avail=_ns(board["avail_utc"]))
    # a pair board is one (race, pool, checkpoint) panel: its stamp and availability its rows'
    # latest, so a board some of whose pairs are published at or after d is never read
    group = board.groupby(["race_id", "pool", "checkpoint"], sort=False)
    board = board.assign(
        _stamp=group["_stamp"].transform("max").to_numpy(dtype="int64"),
        _avail=group["_avail"].transform("max").to_numpy(dtype="int64"),
    )
    board = board.join(decision, on="race_id")
    board = board.loc[board["_avail"].to_numpy() < board["_d"].to_numpy()]
    board = board.sort_values(["race_id", "pool", "pair", "_stamp", "checkpoint"])
    board = board.drop_duplicates(["race_id", "pool", "pair", "_stamp"], keep="last")

    cap_now, cap_prev = _boards(caps, ["race_id"])
    now_rows = _at(caps, ["race_id"], cap_now)
    runners = now_rows.loc[~now_rows["scratched"].to_numpy(dtype=bool)]
    if runners.empty:
        return _empty()
    f = _field(runners, caps)
    pair_now, pair_prev = _boards(board, ["race_id", "pool"])

    def pool_rows(stamps: pd.Series, pool: str) -> pd.DataFrame:
        return _at(board.loc[board["pool"] == pool], ["race_id"], _of_pool(stamps, pool))

    now = _shares(f, now_rows, pool_rows(pair_now, xp.QN), pool_rows(pair_now, xp.BQ))
    prev_rows = _at(caps, ["race_id"], cap_prev)
    prev = _shares(f, prev_rows, pool_rows(pair_prev, xp.QN), pool_rows(pair_prev, xp.BQ))

    # the lead Quinella board: the latest available stamped lag_interval seconds before d
    lo_s, hi_s = (float(x) for x in lag_interval)
    qn = board.loc[board["pool"] == xp.QN]
    age = qn["_d"].to_numpy() - qn["_stamp"].to_numpy()
    window = qn.loc[(age >= round(lo_s * _S)) & (age <= round(hi_s * _S))]
    lead_stamp = window.groupby("race_id", sort=False)["_stamp"].max().astype("Int64")
    lead_q = xp._fit_pairs(
        _chances(f, _at(window, ["race_id"], lead_stamp), xp.QN, f.slot, f.shape[1])
    )
    early = caps.join(lead_stamp.rename("_lead"), on="race_id")
    early = early.loc[early["_lead"].notna()]
    early = early.loc[early["_stamp"].to_numpy() <= early["_lead"].to_numpy(dtype="int64")]
    w_lead = _win(f, _at(early, ["race_id"], _boards(early, ["race_id"])[0]))

    diff_now, diff_prev = _differences(now), _differences(prev)
    features = dict(diff_now)
    features |= {f"{name}_change": diff_now[name] - diff_prev[name] for name in diff_now}
    features["qn_lead_gap"] = lead_q - w_lead
    features["qn_lead_unpriced"] = lead_q - now["w"]

    race = f.keys["race_id"].to_numpy(dtype=object)
    out = pd.DataFrame(
        {
            "race_id": race,
            "horse_no": f.keys["horse_no"].to_numpy(dtype="int64"),
            "horse_id": f.align(now_rows, ["horse_id"])["horse_id"].to_numpy(dtype=object),
            "checkpoint": np.full(len(race), k, dtype="int64"),
            "win_odds": f.align(now_rows, ["win_odds"])["win_odds"].to_numpy(dtype=float),
            **{name: features[name][f.r, f.i] for name in FEATURE_COLUMNS},
        }
    )
    d = decision.reindex(race).to_numpy(dtype="int64")
    by_pool = {
        "win": cap_now,
        "place": cap_now,
        "quinella": _of_pool(pair_now, xp.QN),
        "bracket": _of_pool(pair_now, xp.BQ),
    }
    for pool in POOLS:
        found = by_pool[pool].reindex(race)
        ok = found.notna().to_numpy()
        ns = found.to_numpy(dtype="int64", na_value=0)
        out[f"{pool}_board_age_s"] = np.where(ok, (d - ns) / _S, np.nan)
        out[f"{pool}_board_utc"] = _utc(np.where(ok, ns, _NAT))
    return out


# --------------------------------------------------------------------------- freshness and placebo


def _bands(values, edges) -> np.ndarray:
    """Each value's band (edges[i] <= v < edges[i + 1], the last open); -1 below or NaN."""
    v = np.asarray(values, dtype=float)
    band = np.searchsorted(np.asarray(edges, dtype=float), v, side="right") - 1
    return np.where(np.isfinite(v), band, -1)


def freshness_matched(
    pack_bets: pd.DataFrame, incumbent_bets: pd.DataFrame, races: pd.DataFrame, *, age_bands
) -> pd.DataFrame:
    """Per Win board age band (every band, in order): the eligible races in it and each side's
    stake and payout on those races only (a bet off `races` counts on neither side)."""
    races = races.assign(race_id=races["race_id"].astype(str)).drop_duplicates("race_id")
    band_of = pd.Series(
        _bands(races["win_board_age_s"], age_bands), index=races["race_id"].to_numpy()
    )
    n_bands = len(age_bands)
    out = {
        "band": np.arange(n_bands, dtype="int64"),
        "n_races": np.bincount(band_of[band_of >= 0].to_numpy(), minlength=n_bands),
    }
    for side, bets in (("pack", pack_bets), ("incumbent", incumbent_bets)):
        band = band_of.reindex(bets["race_id"].astype(str).to_numpy()).fillna(-1).to_numpy()
        band = band.astype("int64")
        ok = band >= 0
        for col in ("stake", "payout"):
            values = bets[col].to_numpy(dtype=float)[ok]
            out[f"{side}_{col}"] = np.bincount(band[ok], weights=values, minlength=n_bands)
    return pd.DataFrame(out)


def placebo_permute(
    rows: pd.DataFrame, *, columns, age_bands, odds_bands, seed: int
) -> pd.DataFrame:
    """`rows` with the tuple of `columns` permuted among the rows of each (Win board age band x
    Win odds band) stratum (a NaN its own band), numpy default_rng(seed) over the strata in order
    and their rows by (race_id, horse_id) when present; every other value unchanged."""
    columns = list(columns)
    n = len(rows)
    age = _bands(rows["win_board_age_s"], age_bands)
    odds = _bands(rows["win_odds"], odds_bands)
    if {"race_id", "horse_id"} <= set(rows.columns):
        canon = np.lexsort(
            (
                rows["horse_id"].astype(str).to_numpy(dtype=object),
                rows["race_id"].astype(str).to_numpy(dtype=object),
            )
        )
    else:
        canon = np.arange(n)
    key = (age[canon] + 1) * (len(odds_bands) + 1) + (odds[canon] + 1)
    labels, stratum = np.unique(key, return_inverse=True)
    rng = np.random.default_rng(seed)
    source = np.arange(n)
    for s in range(len(labels)):
        at = canon[stratum == s]
        source[at] = at[rng.permutation(len(at))]
    out = rows.copy()
    for col in columns:
        out[col] = rows[col].to_numpy()[source]
    return out


# --------------------------------------------------------------------------- the spec


def _floats(values) -> tuple[float, ...]:
    return tuple(float(v) for v in values)


@dataclass(frozen=True, kw_only=True)
class LeadSpec:
    """The family's pre-registered spec."""

    family_id: str = FAMILY
    ticket: int = TICKET
    packs: tuple[str, ...] = PACKS
    age_bands: tuple[float, ...] = AGE_BANDS
    odds_bands: tuple[float, ...] = ODDS_BANDS
    lag_interval: tuple[float, float] = LAG_INTERVAL
    k_grid: tuple[float, ...] = wc.K_GRID
    n_min: int = wc.N_MIN
    move_c: float = MOVE_C
    ridge: float = RIDGE
    seed: int = TICKET
    n_boot: int = 1000
    stack: str = field(default=INCUMBENT)

    def __post_init__(self) -> None:
        packs = tuple(str(p) for p in self.packs)
        if not packs or len(set(packs)) != len(packs) or not set(packs) <= set(PACKS):
            raise ValueError(f"packs must be distinct packs of {PACKS}, got {self.packs}")
        object.__setattr__(self, "packs", tuple(p for p in PACKS if p in packs))
        for name, start in (("age_bands", 0.0), ("odds_bands", 1.0)):
            edges = _floats(getattr(self, name))
            if (
                len(edges) < 2
                or edges[0] != start
                or any(a >= b for a, b in itertools.pairwise(edges))
            ):
                raise ValueError(f"{name} must rise from {start}, at least two edges: {edges}")
            object.__setattr__(self, name, edges)
        lag = _floats(self.lag_interval)
        if len(lag) != 2 or not 0 <= lag[0] < lag[1]:
            raise ValueError(f"lag_interval must be (lo, hi) seconds, 0 <= lo < hi: {lag}")
        object.__setattr__(self, "lag_interval", lag)
        object.__setattr__(self, "k_grid", _floats(self.k_grid))
        for name in ("n_min", "n_boot"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"{name} must be a positive integer, got {value!r}")


def lead_spec(**overrides) -> LeadSpec:
    """The family's default spec; `overrides` replace its fields."""
    return LeadSpec(**overrides)


def variant_count(spec: LeadSpec) -> int:
    """N packs, N placebos, the incumbent, one nested selector and one combined C4 evaluation."""
    return 2 * len(spec.packs) + 3


def family_spec(spec: LeadSpec) -> dict:
    """The plain-JSON spec frozen on `spec.family_id` before any scored read."""
    run = variant_count(spec)
    return {
        "family_id": spec.family_id,
        "ticket": spec.ticket,
        "hypothesis": HYPOTHESIS,
        "rows": f"flat races only (#1065), #1067's decision-time rows, the out-of-fold p of "
        f"{spec.stack} at T-11 and T-6, its member_fold and member_train_end",
        "incumbent_member": f"features/japan/members/{spec.stack}-t<k>.parquet (#1045's "
        "watch and confirm at ridge 100, no quadratic, flat only, #1065)",
        "availability": "every pool's board, Win included, is the latest by stamp_utc whose "
        "avail_utc is strictly before d = post - k min (a pair board, one race x pool x "
        "checkpoint, stamped and available at its rows' latest); <pool>_board_age_s = d - stamp, "
        "<pool>_board_utc = stamp; a pool without one adds NaN (0 in a fit)",
        "packs": {p: list(PACK_COLUMNS[p]) for p in spec.packs},
        "changes": "<feature>_change: the feature on each pool's latest available board less on "
        "the board before it",
        "lag_interval": list(spec.lag_interval),
        "lead": "the latest available Quinella board with lag_interval[0] <= d - stamp <= "
        "lag_interval[1] seconds; qn_lead_gap its share less the Win share on the latest "
        "available capture stamped at or before it, qn_lead_unpriced less w now",
        "incumbent": "#1045's watch and confirm: watch at T-11 at p / q_proj >= k_w, k_w per fold "
        "by watch_confirm.walk_forward_k (objective mean) over k_grid, n_min; Win at T-6 when "
        "m = ln_q_proj(T-6) - ln_q_proj(T-11) > move_c",
        "pack": "the watched runners with ln(p_pack / q6) > move_c, p_pack the out-of-fold offset "
        "conditional logit (models.meta.fit_meta, form offset, ln q_proj at T-6, ridge) on r11 = "
        "ln(p11 / q_proj11), m, the pack's columns and each column x r11 and x m, standardised "
        "on the training rows; per stack fold trained on the earlier folds' starters up to the "
        "fold's member_train_end, races with one winner",
        "placebo": "the pack with its columns permuted as one tuple within each Win board age "
        "band x Win odds band stratum at T-6 (placebo_permute, seed)",
        "selector": "per fold the incumbent or a pack, the best return per 100 yen over the "
        "earlier folds' uncapped bets among those with at least n_min, else the incumbent",
        "c4": "every pack's columns in one offset conditional logit, as a pack",
        "eligible": "the races with runners on both boards and a Win board at T-6",
        "freshness": "per pack, its kept bets and the incumbent's per Win board age band on the "
        "eligible races (freshness_matched), on the pack, placebo and c4 records",
        "age_bands": list(spec.age_bands),
        "odds_bands": list(spec.odds_bands),
        "k_grid": list(spec.k_grid),
        "n_min": spec.n_min,
        "move_c": spec.move_c,
        "ridge": spec.ridge,
        "bets": f"Win {int(mining.STAKE)} yen at win_dividend, the {day_cap.CAP_YEN} yen race-day "
        "cap first (betting.day_cap, decided at post - 6, a race's tickets by the variant's own "
        "score); a runner scratched after T-6 a refund",
        "bootstrap": {
            "unit": "meeting",
            "level": mining._ci_level(),
            "sided": "one-sided",
            "n_boot": spec.n_boot,
            "seed": spec.seed,
        },
        "report": "stability by stack fold and by year, payout concentration (top 1 and top 5 "
        "payouts' share), the freshness-matched table per pack",
        "selection": SELECTION,
        "holdout": "is_holdout_day days are dropped before any read; LockedHoldout never opened",
        "variants": {"run": run, "exploratory": 0, "searched": run},
        "verdicts": "none: every variant is a ranked row (owner reframe, 2026-11-27)",
    }


def freeze(registry: Registry, spec: LeadSpec) -> str:
    """Freeze `family_spec(spec)` on `spec.family_id`; returns the spec hash."""
    return registry.freeze_family(spec.family_id, family_spec(spec))


def _check_frozen(registry: Registry, spec: LeadSpec) -> str:
    held = registry.frozen_spec_hash(spec.family_id)
    if held is None or held != _spec_hash(family_spec(spec)):
        raise FamilyNotFrozen(
            f"{spec.family_id} is not frozen with this spec: run `horsetrack japan "
            "cross-pool-lead freeze` first; nothing was read"
        )
    return held


# --------------------------------------------------------------------------- the variants


@dataclass
class _Variant:
    name: str
    kind: str
    description: str
    bets: pd.DataFrame
    pack: str | None = None
    columns: tuple[str, ...] = ()
    failed_folds: list[str] = field(default_factory=list)
    extra: dict = field(default_factory=dict)
    error: str = ""
    kept: pd.DataFrame | None = None
    summary: dict | None = None


def _bets(both: pd.DataFrame, mask: np.ndarray, order: np.ndarray) -> pd.DataFrame:
    bets = wc._bets(both.loc[mask])
    return bets.assign(_order=np.asarray(order, dtype=float)[mask])


def _design(both: pd.DataFrame, columns) -> pd.DataFrame:
    r11 = np.log(both["ratio_11"].to_numpy(dtype=float))
    m = both["m"].to_numpy(dtype=float)
    out = {"r11": r11, "m": m}
    for c in columns:
        x = both[c].to_numpy(dtype=float)
        out[c], out[f"{c}*r11"], out[f"{c}*m"] = x, x * r11, x * m
    table = pd.DataFrame(out, index=both.index)
    return table.where(np.isfinite(table.to_numpy()), 0.0)


def _ln_norm(ln_q: np.ndarray, race: np.ndarray) -> np.ndarray:
    top = pd.Series(ln_q).groupby(race).transform("max").to_numpy()
    total = pd.Series(np.exp(ln_q - top)).groupby(race).transform("sum").to_numpy()
    return ln_q - top - np.log(total)


def _oof_edge(both: pd.DataFrame, columns, spec: LeadSpec) -> tuple[np.ndarray, list[str]]:
    """Each row's out-of-fold ln(p_pack / q6) (NaN without a fit) and the folds whose fit
    failed."""
    X = _design(both, columns)
    names = list(X.columns)
    fold = both["member_fold"].astype(str).to_numpy(dtype=object)
    folds = sorted(set(fold))
    day = pd.to_datetime(pd.Series(both["race_date"]).astype(str)).to_numpy()
    end = pd.to_datetime(pd.Series(both["member_train_end"]).astype(str)).to_numpy()
    race = both["race_id"].astype(str).to_numpy(dtype=object)
    ln_q = both["ln_q6"].to_numpy(dtype=float)
    won = both["won"].to_numpy(dtype=bool)
    starter = mining.starters(both)
    finite = np.isfinite(ln_q)
    edge, failed = np.full(len(both), np.nan), []
    meta = MetaSpec(
        members=names, quadratic=False, segment_cols=[], form="offset", ridge=spec.ridge
    )
    for f in folds:
        test = (fold == f) & finite
        if not test.any():
            continue
        cut = end[fold == f].min()
        train = (fold < f) & (day <= cut) & starter & finite
        winners = pd.Series(won[train]).groupby(race[train]).transform("sum").to_numpy()
        train[np.flatnonzero(train)[winners != 1]] = False
        if not won[train].any():
            continue
        x = X.to_numpy(dtype=float)
        mu, sd = x[train].mean(axis=0), x[train].std(axis=0)
        sd = np.where(sd > 0, sd, 1.0)
        z = pd.DataFrame((x - mu) / sd, columns=names)
        frame = z.assign(race_id=race, won=won, ln_q_final=ln_q)
        try:
            fit = fit_meta(frame.loc[train].reset_index(drop=True), meta)
            part = frame.loc[test].reset_index(drop=True)
            p = fit.predict(part, np.exp(ln_q[test]))
        except (ValueError, RuntimeError, np.linalg.LinAlgError):
            failed.append(f)
            continue
        edge[test] = np.log(p) - _ln_norm(ln_q[test], race[test])
    return edge, failed


def _selector(candidates: list[_Variant], fold: pd.Series, n_min: int):
    """Per fold the candidate with the best return per 100 yen on the earlier folds' uncapped
    bets (at least n_min of them), else the first; its bets in that fold, and the picks."""
    folds = sorted(set(fold.astype(str)))
    picks, parts = {}, []
    for i, f in enumerate(folds):
        best, score = candidates[0], -math.inf
        for c in candidates:
            earlier = c.bets.loc[c.bets["member_fold"].astype(str).isin(folds[:i])]
            if len(earlier) >= n_min:
                value = mining.per_100(earlier)
                if value > score:
                    best, score = c, value
        picks[f] = best.name
        parts.append(best.bets.loc[best.bets["member_fold"].astype(str) == f])
    bets = pd.concat(parts, ignore_index=True) if parts else candidates[0].bets.iloc[0:0]
    return bets, picks


def _settle(v: _Variant, spec: LeadSpec, level: float) -> None:
    bets = v.bets
    capped = day_cap.cap_bets(
        bets,
        checkpoint=CONFIRM,
        ratio=bets["_order"].to_numpy(dtype=float),
        cap_yen=day_cap.CAP_YEN,
    )
    v.kept = capped.bets.reset_index(drop=True)
    v.summary = wc._settle(v.kept, n_boot=spec.n_boot, level=level, seed=spec.seed)
    v.summary |= mining.cap_figures(bets, capped)


def _per_100(bets: pd.DataFrame) -> float | None:
    value = mining.per_100(bets)
    return None if not math.isfinite(value) else value


def _stability(kept: pd.DataFrame) -> dict:
    year = pd.to_datetime(pd.Series(kept["race_date"]).astype(str)).dt.year.astype(str)
    out = {}
    for name, key in (("by_fold", kept["member_fold"].astype(str)), ("by_year", year)):
        out[name] = {
            str(k): {"n_bets": len(part), "return_per_100": _per_100(part)}
            for k, part in kept.groupby(key.to_numpy(), sort=True)
        }
    paid = np.sort(kept["payout"].to_numpy(dtype=float))[::-1]
    total = float(paid.sum())
    out["concentration"] = {
        "top1_share": float(paid[:1].sum()) / total if total > 0 else None,
        "top5_share": float(paid[:5].sum()) / total if total > 0 else None,
    }
    return out


def _matched(v: _Variant, incumbent: _Variant, races: pd.DataFrame, spec: LeadSpec) -> list:
    table = freshness_matched(v.kept, incumbent.kept, races, age_bands=spec.age_bands)
    return [
        {
            "band": int(r.band),
            "n_races": int(r.n_races),
            "pack_stake": float(r.pack_stake),
            "pack_payout": float(r.pack_payout),
            "incumbent_stake": float(r.incumbent_stake),
            "incumbent_payout": float(r.incumbent_payout),
        }
        for r in table.itertuples(index=False)
    ]


# --------------------------------------------------------------------------- the run


@dataclass(frozen=True)
class LeadResult:
    """One row per variant (`table`), the freshness-matched tables per pack, the report and the
    run's counts."""

    table: pd.DataFrame
    matched: dict[str, list]
    report: Path
    counts: dict[str, int]


def _inputs(rows: pd.DataFrame, spec: LeadSpec):
    """The paired runners on the eligible races, with T-6's ln q_proj, Win odds, board ages and
    pack columns; the eligible races with their T-6 Win board age."""
    both = wc._paired(rows)
    t6 = rows.loc[rows["checkpoint"].to_numpy() == CONFIRM]
    columns = sorted({c for p in spec.packs for c in PACK_COLUMNS[p]})
    extra = pd.DataFrame(
        {
            "race_id": t6["race_id"].astype(str).to_numpy(dtype=object),
            "horse_id": t6["horse_id"].astype(str).to_numpy(dtype=object),
            "ln_q6": t6["ln_q_proj"].to_numpy(dtype=float),
            "win_odds": t6["win_odds"].to_numpy(dtype=float),
            "win_board_age_s": t6["win_board_age_s"].to_numpy(dtype=float),
            "member_train_end": t6["member_train_end"].to_numpy(),
            **{c: t6[c].to_numpy(dtype=float) for c in columns},
        }
    )
    both = both.merge(extra, on=["race_id", "horse_id"], how="inner", validate="one_to_one")
    age = both.groupby("race_id", sort=False)["win_board_age_s"].transform("first")
    both = both.loc[np.isfinite(age.to_numpy(dtype=float))].reset_index(drop=True)
    races = both.groupby("race_id", sort=True)["win_board_age_s"].first().reset_index()
    return both, races


def _variants(both: pd.DataFrame, rows: pd.DataFrame, spec: LeadSpec):
    t11 = rows.loc[
        (rows["checkpoint"].to_numpy() == WATCH)
        & rows["race_id"].astype(str).isin(set(both["race_id"])).to_numpy()
    ]
    picks = wc.walk_forward_k(
        t11, ks=spec.k_grid, n_min=spec.n_min, objective="mean", n_boot=spec.n_boot, seed=spec.seed
    )
    k_w = wc._fold_k(both["member_fold"], picks)
    watched = wc._confirmed(both, k_w, None, False)
    m = both["m"].to_numpy(dtype=float)
    watch = "watched at T-11 at p / q_proj >= the fold's walk-forward k_w"
    incumbent = _Variant(
        "incumbent",
        "incumbent",
        f"{spec.stack}: Win ¥100 on the runners {watch} whose ln q_proj rose by more than "
        f"{spec.move_c:g} from T-11 to T-6 (Win-only history)",
        _bets(both, watched & (m > spec.move_c), both["ratio_6"].to_numpy(dtype=float)),
    )
    models: list[_Variant] = []

    def model(name, kind, pack, columns, data, text):
        edge, failed = _oof_edge(data, columns, spec)
        bets = _bets(both, watched & (np.nan_to_num(edge, nan=-np.inf) > spec.move_c), edge)
        description = (
            f"{spec.stack}: Win ¥100 on the runners {watch} whose out-of-fold {text} predicts "
            f"ln(p / q_proj) > {spec.move_c:g} at T-6"
        )
        return _Variant(name, kind, description, bets, pack, tuple(columns), failed)

    for pack in spec.packs:
        columns = PACK_COLUMNS[pack]
        models.append(model(f"pack:{pack}", "pack", pack, columns, both, f"{pack} pack model"))
    for pack in spec.packs:
        columns = PACK_COLUMNS[pack]
        fake = placebo_permute(
            both,
            columns=columns,
            age_bands=spec.age_bands,
            odds_bands=spec.odds_bands,
            seed=spec.seed,
        )
        text = f"{pack} pack model on placebo columns (permuted within Win age x odds band)"
        models.append(model(f"placebo:{pack}", "placebo", pack, columns, fake, text))
    union = tuple(dict.fromkeys(c for p in spec.packs for c in PACK_COLUMNS[p]))
    models.append(model("c4", "c4", None, union, both, "C4 model on every pack's columns"))
    packs = [v for v in models if v.kind == "pack"]
    chosen, selector_picks = _selector([incumbent, *packs], both["member_fold"], spec.n_min)
    selector = _Variant(
        "selector",
        "selector",
        "per fold the incumbent or a pack with the best return per ¥100 on the earlier folds' "
        f"bets (at least {spec.n_min}), else the incumbent",
        chosen,
        extra={"selector_picks": selector_picks},
    )
    return incumbent, models, selector, wc._picks_param(picks)


def _record(v: _Variant, spec, spec_hash, sources, sha, level, common: dict) -> RunRecord:
    s, n = v.summary, int(v.summary["n_bets"])
    metrics = [FoldMetric(FOLD, "n_bets", float(n), None, None, n)]
    if n > 0:
        ret = float(s["return_per_100"])
        metrics += [
            FoldMetric(FOLD, "return_per_100", ret, float(s["ci_lo"]), float(s["ci_hi"]), n),
            FoldMetric(FOLD, "n_meetings", float(s["n_meetings"]), None, None, n),
            FoldMetric(FOLD, "n_refunds", float(s["n_refunds"]), None, None, n),
        ]
    params = {
        "kind": v.kind,
        "description": v.description,
        "selection": SELECTION,
        "checkpoint": CONFIRM,
        "pool": mining.POOL,
        "stake_yen": int(mining.STAKE),
        "ci_level": level,
        "spec_hash": spec_hash,
        "exploratory_variants": 0,
        "stack": spec.stack,
        **common,
        **v.extra,
        **_stability(v.kept),
        **mining.cap_params(s, cap_yen=day_cap.CAP_YEN),
    }
    if v.pack is not None:
        params["pack"] = v.pack
    if v.columns:
        params["columns"] = list(v.columns)
        params["failed_folds"] = list(v.failed_folds)
    return RunRecord(
        hypothesis_id=f"P{spec.ticket}",
        family_id=spec.family_id,
        variant=v.name,
        ticket=spec.ticket,
        git_sha=sha,
        data_builds=dict(mining.DECISION_ROWS_BUILD),
        sources=tuple(sources),
        fold_scheme=FOLD_SCHEME,
        components={
            "harness": "research/cross_pool_lead.py",
            "features": "research/cross_pool_mining.py",
            "model": "models/meta.py",
        },
        params=params,
        metrics=tuple(metrics),
        status="failed" if v.error else "scored",
        notes={"error": v.error} if v.error else None,
    )


def _failed(registry: Registry, spec: LeadSpec, spec_hash: str, sources, error: str) -> None:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    registry.append(
        RunRecord(
            hypothesis_id=f"P{spec.ticket}",
            family_id=spec.family_id,
            variant="run",
            ticket=spec.ticket,
            git_sha=mining._commit(),
            data_builds=dict(mining.DECISION_ROWS_BUILD),
            sources=tuple(sources),
            fold_scheme=FOLD_SCHEME,
            components={"harness": "research/cross_pool_lead.py"},
            params={"kind": "run", "spec_hash": spec_hash},
            metrics=(),
            status="failed",
            notes={"error": error, "run_utc": stamp},
        )
    )


def run(
    rows: pd.DataFrame,
    *,
    spec: LeadSpec,
    registry: Registry,
    out_dir: Path | str,
    sources: tuple[str, ...] = SOURCES,
    n_jumps: int | None = None,
) -> LeadResult:
    """The family's run (module docstring); `n_jumps` the jump races the rows left out."""
    out_dir = Path(out_dir)
    spec_hash = _check_frozen(registry, spec)
    if is_inside(out_dir, env.repo_root()):
        raise LicensedOutputInRepo(f"{out_dir} is inside the repository (D21)")
    try:
        return _run(rows, spec, registry, out_dir, spec_hash, tuple(sources), n_jumps)
    except Exception as exc:
        _failed(registry, spec, spec_hash, sources, f"{type(exc).__name__}: {exc}")
        raise


def _run(rows, spec, registry, out_dir, spec_hash, sources, n_jumps) -> LeadResult:
    rows, held = wc._development(rows)
    rows = rows.loc[np.isin(rows["checkpoint"].to_numpy(), CHECKPOINTS)].reset_index(drop=True)
    both, races = _inputs(rows, spec)
    level = mining._ci_level()
    incumbent, models, selector, picks = _variants(both, rows, spec)
    variants = [incumbent, *models, selector]
    for v in variants:
        try:
            _settle(v, spec, level)
        except Exception as exc:  # a variant that cannot be settled is a failed record
            v.error = f"{type(exc).__name__}: {exc}"
            v.kept = v.bets.iloc[0:0]
            v.summary = dict(mining._NO_BET) | mining.NO_CAP
    matched = {}
    for v in models:
        v.extra["matched"] = _matched(v, incumbent, races, spec)
        if v.kind == "pack":
            matched[v.pack] = v.extra["matched"]
    sha = mining._commit()
    common = {"k_w_picks": picks}
    records = [_record(v, spec, spec_hash, sources, sha, level, common) for v in variants]
    ids = mining._append_all(registry, ensemble.noting_jumps(records, n_jumps))
    table = pd.DataFrame(
        [
            {"variant": v.name, "kind": v.kind, "status": "failed" if v.error else "scored"}
            | v.summary
            | {"error": v.error}
            for v in variants
        ]
    )
    counts = {
        "holdout days dropped": held,
        **({} if n_jumps is None else {"jump races dropped (flat only)": n_jumps}),
        "eligible races": len(races),
        "paired runners": len(both),
        "variants": len(variants),
        "variants failed": int((table["status"] == "failed").sum()),
        "records": len(ids),
    }
    stamp = hashlib.sha256("".join(ids).encode("ascii")).hexdigest()[:16]
    report = write_report(
        out_dir / f"{spec.family_id}-{stamp}.md",
        _report(spec, spec_hash, variants, table, matched, counts, picks),
        sources=sources,
    )
    return LeadResult(table, matched, report, counts)


# --------------------------------------------------------------------------- the report

_fmt = mining._fmt


def _ret(stake: float, payout: float) -> str:
    return _fmt(100.0 * payout / stake) if stake > 0 else "-"


def _report(spec, spec_hash, variants, table, matched, counts, picks) -> str:
    lines = [
        f"# Cross-pool lead, freshness matched: {spec.family_id} (#{spec.ticket})",
        "",
        "Private: built on licensed sources (D21). Never commit this file.",
        "",
        f"- spec hash: {spec_hash}; seed {spec.seed}; n_boot {spec.n_boot}",
        f"- lag interval {list(spec.lag_interval)} s; age bands {list(spec.age_bands)} s; odds "
        f"bands {list(spec.odds_bands)}",
        *(f"- {name}: {value}" for name, value in counts.items()),
        f"- incumbent k_w per fold: {picks}",
        "",
        "## Every variant",
        "",
        f"Return per ¥100 at win_dividend on the bets kept by the {day_cap.CAP_YEN} yen race-day "
        "cap, one-sided meeting-bootstrap bounds; the uncapped return descriptive.",
        "",
        "| variant | kind | status | bets | meetings | return | lo | hi | uncapped | top-1 share |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for v, r in zip(variants, table.itertuples(index=False), strict=True):
        top = _stability(v.kept)["concentration"]["top1_share"]
        lines.append(
            f"| {r.variant} | {r.kind} | {r.status} | {int(r.n_bets)} | {int(r.n_meetings)} | "
            f"{_fmt(r.return_per_100)} | {_fmt(r.ci_lo)} | {_fmt(r.ci_hi)} | "
            f"{_fmt(r.return_per_100_uncapped)} | {_fmt(top)} |"
        )
    lines += ["", "## Freshness matched (pack vs incumbent, by Win board age band)", ""]
    for pack, bands in matched.items():
        lines += [
            f"### {pack}",
            "",
            "| band | from s | races | pack stake | pack return | incumbent stake | "
            "incumbent return |",
            "|---|---|---|---|---|---|---|",
        ]
        for b in bands:
            lines.append(
                f"| {b['band']} | {spec.age_bands[b['band']]:g} | {b['n_races']} | "
                f"{b['pack_stake']:.0f} | {_ret(b['pack_stake'], b['pack_payout'])} | "
                f"{b['incumbent_stake']:.0f} | "
                f"{_ret(b['incumbent_stake'], b['incumbent_payout'])} |"
            )
        lines.append("")
    lines += ["## Stability by stack fold (bets, return per ¥100)", ""]
    for v in variants:
        folds = _stability(v.kept)["by_fold"]
        text = ", ".join(
            f"{f}: {d['n_bets']} / {_fmt(d['return_per_100'])}" for f, d in folds.items()
        )
        lines.append(f"- {v.name}: {text or 'no bet'}")
    selector = variants[-1].extra.get("selector_picks", {})
    lines += ["", f"Selector picks: {selector}", ""]
    failed = [v for v in variants if v.error or v.failed_folds]
    if failed:
        lines += ["## Failures", ""]
        lines += [f"- {v.name}: {v.error or 'failed folds ' + str(v.failed_folds)}" for v in failed]
    return "\n".join(lines) + "\n"


# --------------------------------------------------------------------------- the real rows

_BASE = (
    "race_id",
    "horse_id",
    "horse_no",
    "meeting_id",
    "race_date",
    "venue",
    "race_no",
    "post_utc",
    "checkpoint",
    "ln_q_proj",
    "won",
    "win_dividend",
    mining.STARTER,
)


def real_rows(end: date | None, *, spec: LeadSpec, echo=print):
    """The study's rows from the local store: the v2 stack's frame, flat races only, without the
    holdout days, joined to `spec.stack`'s (the incumbent's flat member) out-of-fold p at T-11
    and T-6 and to `lead_features` built a year at a time (column-scoped captures and pair
    boards). Returns the rows, the jump races left out and the sources."""
    from horsetrack.countries.japan.frame.blocks import pairs as pairs_blocks
    from horsetrack.countries.japan.frame.blocks.captures import load_captures
    from horsetrack.countries.japan.frame.load import load_pairs

    frame, _, stack = ensemble._real_inputs(end, v2=True)
    frame, n_jumps = ensemble._flat(frame, True)
    frame, _ = wc._development(frame)
    base = frame.loc[
        np.isin(frame["checkpoint"].to_numpy(), CHECKPOINTS), [c for c in _BASE if c in frame]
    ]
    del frame
    base = base.assign(race_id=base["race_id"].astype(str), horse_id=base["horse_id"].astype(str))
    stack_p = pd.concat(
        [
            pd.read_parquet(
                ensemble._members_dir() / f"{spec.stack}-t{k}.parquet",
                columns=["race_id", "horse_id", "p", "member_fold", "member_train_end"],
            ).assign(checkpoint=np.int64(k))
            for k in CHECKPOINTS
        ],
        ignore_index=True,
    )
    stack_p = stack_p.assign(
        race_id=stack_p["race_id"].astype(str), horse_id=stack_p["horse_id"].astype(str)
    )
    base = base.merge(stack_p, on=["race_id", "horse_id", "checkpoint"], how="inner")
    block = next(b for b in pairs_blocks.BLOCKS if b.name == pairs_blocks.PAIRS)
    years = sorted({mining._as_day(v).year for v in pd.unique(base["race_date"])})
    parts = []
    for year in years:
        panel = load_captures([year], columns=list(PANEL_COLUMNS))
        pairs = load_pairs(
            [year],
            pools=[xp.QN, xp.BQ],
            checkpoints=list(PAIR_BOARDS),
            columns=["stamp_utc", "avail_utc", "odds"],
            blocks={block.name: block},
        )
        for k in CHECKPOINTS:
            feats = lead_features(panel, pairs, checkpoint=k, lag_interval=spec.lag_interval)
            parts.append(feats.drop(columns=["horse_no"]))
        echo(f"{year}: {len(panel)} capture rows, {len(pairs)} pair rows")
        del panel, pairs
    feats = pd.concat(parts, ignore_index=True)
    feats = feats.assign(horse_id=feats["horse_id"].astype(str))
    rows = base.merge(feats, on=["race_id", "horse_id", "checkpoint"], how="left")
    return rows, n_jumps, wc._sources(stack)


# --------------------------------------------------------------------------- the command

cross_pool_lead_app = typer.Typer(
    no_args_is_help=True,
    help="#1071: whether Place, Quinella or bracket money leads Win, freshness matched.",
)


@cross_pool_lead_app.command("freeze")
def freeze_command() -> None:
    """Freeze the family's spec in the japan registry (irreversible; again is a no-op)."""
    from horsetrack.core.eval.registry import default_registry

    spec = lead_spec()
    typer.echo(f"frozen {spec.family_id} {freeze(default_registry(COUNTRY), spec)}")


@cross_pool_lead_app.command("run")
def run_command(
    end: str = typer.Option("", help="Last race day of the stack's frame (YYYY-MM-DD)."),
) -> None:
    """Build the rows from the local store, score every pack, placebo, the incumbent, the
    selector and C4, record one run per variant and write the private report; `freeze` first."""
    from horsetrack.core.eval.registry import default_registry

    registry = default_registry(COUNTRY)
    spec = lead_spec()
    try:
        _check_frozen(registry, spec)
    except FamilyNotFrozen as exc:
        typer.echo(f"stopped: {exc}", err=True)
        raise typer.Exit(1) from None
    rows, n_jumps, sources = real_rows(
        date.fromisoformat(end) if end else None, spec=spec, echo=typer.echo
    )
    result = run(
        rows,
        spec=spec,
        registry=registry,
        out_dir=paths.reports_dir() / "cross-pool-lead",
        sources=sources,
        n_jumps=n_jumps,
    )
    for name, value in result.counts.items():
        typer.echo(f"{name}: {value}")
    typer.echo(f"report {result.report}")
