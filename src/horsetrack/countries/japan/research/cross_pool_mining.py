"""Cross-pool disagreement and lead-lag, the board member `board_crosspool_v1` (#821; epic #790):
a mining family run through `research/mining.py` (#807, #808) as `money_flow` (#810).

`cross_pool_features(panel, pairs, *, checkpoint)` reads the capture panel (`load_captures`,
#899) and the pair panel (`load_pairs`, the `pairs_board` block, #901) as known at T-k: the
captures with min_to_post >= k (the latest a race's "now", its runners the horses not scratched
on it), and of the pair panel only the boards with checkpoint 't<k>' and 't<LEAD[k]>' (never a
label, never a later board). Per runner, every share summing to 1 over the race's runners:

- the Win share w, (1/win_odds) normalised over the runners priced now;
- `qn_implied`: Harville strengths s fitted so that the Harville Quinella chances
  q_ij = s_i s_j / (1 - s_i) + s_j s_i / (1 - s_j) match the 't<k>' board's (1/odds normalised
  over the priced pairs of runners), over the runners in such a pair;
- `place_implied`: Harville strengths fitted so that each runner's chance of finishing in the
  first m matches m (1/place_lo) / sum(1/place_lo) over the runners priced now; m = 3 with 8 or
  more runners, 2 with 5 to 7, NaN with 4 or fewer;
- `bq_implied`: the bracket board split by Win share, B_b w_h / W_b, the bracket strengths B
  fitted so that the horse-level Harville model with s_h = B_b w_h / W_b matches the priced
  bracket pairs; the brackets are JRA's draw of the race's drawn horses (every horse_no on its
  readable captures) in number order (N // 8 a bracket, one more in the last N % 8);
- `qn_minus_win`, `place_minus_win`, `bq_minus_win`: each minus w;
- `consensus`: the pool-weighted mean of the defined shares (Win, Place, Quinella, bracket; the
  pool totals on the capture now), and `consensus_minus_win`;
- `qn_lead`, the Quinella-implied share on the 't<LEAD[k]>' board; `qn_lead_gap`, qn_lead minus
  the Win share on the latest capture stamped at or before post - LEAD[k] min; `qn_lead_unpriced`,
  qn_lead minus w now;
- `place_range_width`: ln(place_hi / place_lo) now.

Every fit matches each horse's (or bracket's) model marginal over the priced pairs (or places) to
the board's by a multiplicative fixed-point update, all of a checkpoint's races at once; at the
board's own Harville strengths the update is at rest, so exact prices give the planted strengths
back. The T-k-to-close move is a target, never a feature; nothing here places or sizes a bet.
`harness_frame` is `money_flow`'s; `mining_spec`, `FAMILY`, `MEMBER` and `confirm` pin the family;
the command `horsetrack japan mining cross-pool discover|freeze|confirm` runs it on the real frame
a year at a time.
"""

from __future__ import annotations

import dataclasses
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

from horsetrack.core.eval.registry import Registry
from horsetrack.countries.japan.research import mining
from horsetrack.countries.japan.research.money_flow import harness_frame

__all__ = [
    "CHECKPOINTS",
    "FAMILY",
    "FEATURE_COLUMNS",
    "KEYS",
    "LEAD",
    "MEMBER",
    "confirm",
    "cross_pool_features",
    "harness_frame",
    "mining_spec",
]

FAMILY = "japan-mining-cross-pool-v1"
MEMBER = "board_crosspool_v1"
TICKET = 821
CHECKPOINTS = (11, 6)
LEAD = {6: 11, 11: 20}  # the lead board (minutes before post) read at each checkpoint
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
PAIR_COLUMNS = ("race_id", "pool", "pair", "checkpoint", "odds")
QN, BQ = "QUINELLA", "BRACKET_QUINELLA"
BRACKETS = 8
# the consensus's boards and the pool total of each on the capture now
POOL_OF = {
    "win": "win_pool_yen",
    "place": "place_pool_yen",
    "quinella": "quinella_pool_yen",
    "bracket": "bracket_pool_yen",
}
_EPS = 1e-9  # minutes: a capture stamped exactly at post - k is readable at T-k
_TOL = 1e-12  # a fit stops when no strength moves by more than this
_MAX_ITER = 20000


# --------------------------------------------------------------------------- Harville maths


def _odds_ratio(s: np.ndarray) -> np.ndarray:
    """s / (1 - s), 0 where s is 0 (padding)."""
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(s > 0, s / (1.0 - s), 0.0)


def _quinella(s: np.ndarray) -> np.ndarray:
    """Harville's Quinella chance of every pair, (R, N, N) symmetric with a zero diagonal."""
    a = _odds_ratio(s)
    q = s[:, :, None] * a[:, None, :] + a[:, :, None] * s[:, None, :]
    i = np.arange(s.shape[1])
    q[:, i, i] = 0.0
    return q


def _top(s: np.ndarray, three: np.ndarray) -> np.ndarray:
    """Harville's chance of each horse finishing in the first 3 (rows where `three`) or 2."""
    a = _odds_ratio(s)
    top2 = s * (1.0 + a.sum(axis=1, keepdims=True) - a)
    if not three.any():
        return top2
    first2 = a[:, :, None] * s[:, None, :]  # j first, k second
    i = np.arange(s.shape[1])
    first2[:, i, i] = 0.0
    with np.errstate(divide="ignore", invalid="ignore"):
        rest = 1.0 - s[:, :, None] - s[:, None, :]
        third = np.where(first2 > 0, first2 / rest, 0.0)
    total = third.sum(axis=(1, 2))[:, None]
    top3 = top2 + s * (total - third.sum(axis=2) - third.sum(axis=1))
    return np.where(three[:, None], top3, top2)


def _normalised(s: np.ndarray) -> np.ndarray:
    with np.errstate(divide="ignore", invalid="ignore"):
        return s / s.sum(axis=1, keepdims=True)


def _solve(start: np.ndarray, live: np.ndarray, step) -> np.ndarray:
    """Iterate s <- normalise(s x step(s, rows)) on the live entries of each row until no strength
    moves by more than _TOL (rows that have stopped are left out of later steps); NaN off `live`
    and on a row whose fit leaves the finite numbers."""
    s = np.where(live, start, 0.0)
    s = _normalised(s)
    active = np.flatnonzero(live.any(axis=1))
    for _ in range(_MAX_ITER):
        if not len(active):
            break
        cur = s[active]
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            new = _normalised(np.where(live[active], cur * step(cur, active), 0.0))
        bad = ~np.isfinite(new).all(axis=1)
        new[bad] = np.nan
        s[active] = new
        moving = ~bad & (np.abs(new - cur).max(axis=1) > _TOL)
        active = active[moving]
    return np.where(live & np.isfinite(s), s, np.nan)


def _fit_pairs(chances: np.ndarray) -> np.ndarray:
    """Harville strengths (R, N) whose Quinella chances match `chances` (R, N, N symmetric, each
    priced pair's chance on both sides, 0 unpriced), over the horses in a priced pair."""
    priced = chances > 0
    live = priced.any(axis=2)
    observed = chances.sum(axis=2)

    def step(s, rows):
        q = _quinella(s) * priced[rows]
        model = q.sum(axis=2) / (q.sum(axis=(1, 2))[:, None] / 2.0)
        return observed[rows] / model

    return _solve(observed, live, step)


def _fit_places(target: np.ndarray, three: np.ndarray) -> np.ndarray:
    """Harville strengths whose chances of the first 3 (rows where `three`) or 2 match `target`
    (NaN off the horses fitted)."""
    live = np.isfinite(target)
    goal = np.where(live, target, 0.0)

    def step(s, rows):
        return goal[rows] / _top(s, three[rows])

    return _solve(goal, live, step)


def _fit_brackets(
    w: np.ndarray, member: np.ndarray, chances: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Bracket strengths B (R, 8) and the horse split B_b w_h / W_b (R, N): `member` (R, N, 8) the
    runners' one-hot brackets, `chances` (R, 8, 8) the priced bracket pairs' chances (a pair x < y
    on both sides, a same-bracket pair twice on the diagonal)."""
    share = np.where(np.isfinite(w), w, 0.0)
    totals = np.einsum("rnb,rn->rb", member, share)
    priced = chances > 0
    live = priced.any(axis=2) & (totals > 0)
    observed = chances.sum(axis=2)
    with np.errstate(divide="ignore", invalid="ignore"):
        within = np.where(share > 0, share / np.einsum("rnb,rb->rn", member, totals), 0.0)

    def horses(b, rows):
        return np.einsum("rnb,rb->rn", member[rows], b) * within[rows]

    def step(b, rows):
        q = _quinella(horses(np.nan_to_num(b), rows))
        c = np.einsum("rix,rij,rjy->rxy", member[rows], q, member[rows]) * priced[rows]
        model = c.sum(axis=2) / (c.sum(axis=(1, 2))[:, None] / 2.0)
        return observed[rows] / model

    strengths = _solve(totals, live, step)
    split = horses(np.nan_to_num(strengths), np.arange(len(w)))
    fitted = np.einsum("rnb,rb->rn", member, live.astype(float)) > 0
    return strengths, np.where(fitted & (share > 0) & np.isfinite(split), split, np.nan)


def _bracket_of(rank: np.ndarray, drawn: np.ndarray) -> np.ndarray:
    """JRA's bracket (1 to 8) of the rank-th (1-based) of `drawn` horses: horse h in bracket h with
    8 or fewer; else N // 8 a bracket and one more in the last N % 8 brackets."""
    base, extra = np.divmod(drawn, BRACKETS)
    cut = (BRACKETS - extra) * base
    with np.errstate(divide="ignore", invalid="ignore"):
        early = np.ceil(rank / np.maximum(base, 1))
        late = BRACKETS - extra + np.ceil((rank - cut) / (base + 1))
    out = np.where(rank <= cut, early, late)
    return np.where(drawn <= BRACKETS, rank, out).astype("int64")


# --------------------------------------------------------------------------- features


def _empty_features(k: int) -> pd.DataFrame:
    out = pd.DataFrame({c: pd.Series(dtype="float64") for c in (*KEYS, *FEATURE_COLUMNS)})
    return out.astype({"race_id": object, "horse_no": "int64", "horse_id": object}).assign(
        checkpoint=pd.Series(dtype="int64")
    )


def _latest(rows: pd.DataFrame) -> pd.DataFrame:
    """Each race's rows on its latest capture."""
    last = rows.groupby("race_id", sort=False)["stamp_utc"].transform("max")
    return rows.loc[rows["stamp_utc"].to_numpy() == last.to_numpy()]


def _win_share(board: pd.DataFrame) -> pd.Series:
    """(1/win_odds) normalised over a capture's horses not scratched and priced; NaN elsewhere."""
    odds = board["win_odds"].to_numpy(dtype=float)
    ok = ~board["scratched"].to_numpy(dtype=bool) & np.isfinite(odds) & (odds > 0)
    inv = pd.Series(np.where(ok, 1.0 / np.where(ok, odds, 1.0), np.nan), index=board.index)
    total = inv.groupby(board["race_id"].to_numpy(), sort=False).transform("sum")
    return inv / total


def _pair_chances(
    pairs: pd.DataFrame, board: str, pool: str, slot: pd.DataFrame, n_races: int, width: int
) -> np.ndarray:
    """The `board` checkpoint's priced `pool` pairs as an (R, width, width) chance matrix (each
    pair's (1/odds) normalised over the kept pairs, on both sides; a same-slot pair twice on the
    diagonal): `slot` maps (race_id, number) to (r, i); pairs naming an unmapped number are
    dropped."""
    out = np.zeros((n_races, width, width))
    rows = pairs.loc[(pairs["checkpoint"] == board) & (pairs["pool"] == pool)]
    odds = rows["odds"].to_numpy(dtype=float)
    rows = rows.loc[np.isfinite(odds) & (odds > 0)]
    if rows.empty:
        return out
    ends = rows["pair"].astype(str).str.split(",", n=1, expand=True)
    found = pd.DataFrame(
        {
            "race_id": rows["race_id"].astype(str).to_numpy(),
            "a": pd.to_numeric(ends[0], errors="coerce").to_numpy(),
            "b": pd.to_numeric(ends[1], errors="coerce").to_numpy(),
            "inv": 1.0 / rows["odds"].to_numpy(dtype=float),
        }
    ).dropna(subset=["a", "b"])
    found = found.astype({"a": "int64", "b": "int64"})
    slot = slot.astype({"number": "int64"})
    for end in ("a", "b"):
        found = found.merge(
            slot.rename(columns={"number": end, "r": f"r_{end}", "i": f"i_{end}"}),
            on=["race_id", end],
            how="inner",
        )
    if found.empty:
        return out
    r, i, j = (found[c].to_numpy(dtype="int64") for c in ("r_a", "i_a", "i_b"))
    inv = found["inv"].to_numpy(dtype=float)
    np.add.at(out, (r, i, j), inv)
    np.add.at(out, (r, j, i), inv)
    total = out.sum(axis=(1, 2)) / 2.0
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(total[:, None, None] > 0, out / total[:, None, None], 0.0)


def _grid(values: np.ndarray, r: np.ndarray, i: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    out = np.full(shape, np.nan)
    out[r, i] = values
    return out


def cross_pool_features(
    panel: pd.DataFrame, pairs: pd.DataFrame, *, checkpoint: int
) -> pd.DataFrame:
    """One row per (race_id, horse_no) not scratched on its race's board at T-`checkpoint` (see
    the module docstring): KEYS and FEATURE_COLUMNS, from the captures readable then and the
    't<k>' and 't<LEAD[k]>' pair boards only."""
    k = int(checkpoint)
    lead = LEAD.get(k)
    readable = panel["min_to_post"].to_numpy(dtype=float) >= k - _EPS
    rows = panel.loc[readable, list(PANEL_COLUMNS)]
    if rows.empty:
        return _empty_features(k)
    rows = rows.assign(race_id=rows["race_id"].astype(str)).sort_values(
        ["race_id", "stamp_utc", "horse_no"], kind="mergesort"
    )

    # the drawn horses (every horse_no read) and their brackets
    drawn = rows[["race_id", "horse_no"]].drop_duplicates().sort_values(["race_id", "horse_no"])
    rank = drawn.groupby("race_id", sort=False).cumcount().to_numpy() + 1
    count = drawn.groupby("race_id", sort=False)["horse_no"].transform("size").to_numpy()
    drawn = drawn.assign(bracket=_bracket_of(rank, count))

    now = _latest(rows)
    now = now.assign(w=_win_share(now))
    runners = now.loc[~now["scratched"].to_numpy(dtype=bool)].copy()
    if runners.empty:
        return _empty_features(k)
    runners = runners.merge(drawn, on=["race_id", "horse_no"], how="left")
    races = pd.Index(sorted(runners["race_id"].unique()))
    r = races.get_indexer(runners["race_id"])
    i = runners.groupby("race_id", sort=False).cumcount().to_numpy()
    n_races, width = len(races), int(i.max()) + 1
    shape = (n_races, width)
    slot = pd.DataFrame(
        {"race_id": runners["race_id"].to_numpy(), "number": runners["horse_no"].to_numpy()}
    ).assign(r=r, i=i)

    w = _grid(runners["w"].to_numpy(dtype=float), r, i, shape)
    n_runners = np.bincount(r, minlength=n_races)

    # Quinella: the 't<k>' board and the lead board, over the runners now
    qn = _fit_pairs(_pair_chances(pairs, f"t{k}", QN, slot, n_races, width))
    if lead is None:
        qn_lead = np.full(shape, np.nan)
    else:
        qn_lead = _fit_pairs(_pair_chances(pairs, f"t{lead}", QN, slot, n_races, width))

    # Place: Harville top-m on the runners priced now
    lo = runners["place_lo"].to_numpy(dtype=float)
    hi = runners["place_hi"].to_numpy(dtype=float)
    priced = np.isfinite(lo) & (lo > 0)
    inv = _grid(np.where(priced, 1.0 / np.where(priced, lo, 1.0), np.nan), r, i, shape)
    m = np.where(n_runners >= 8, 3.0, np.where(n_runners >= 5, 2.0, np.nan))
    with np.errstate(invalid="ignore", divide="ignore"):
        target = m[:, None] * inv / np.nansum(inv, axis=1, keepdims=True)
    target[~np.isfinite(m)] = np.nan
    place = _fit_places(target, n_runners >= 8)
    with np.errstate(invalid="ignore", divide="ignore"):
        width_now = np.where(priced & np.isfinite(hi) & (hi > 0), np.log(hi / lo), np.nan)

    # brackets: the bracket board split by Win share
    brackets = runners["bracket"].to_numpy(dtype="int64")
    member = np.zeros((n_races, width, BRACKETS))
    member[r, i, brackets - 1] = 1.0
    bslot = runners[["race_id", "bracket"]].drop_duplicates().rename(columns={"bracket": "number"})
    bslot = bslot.assign(
        r=races.get_indexer(bslot["race_id"]), i=bslot["number"].to_numpy(dtype="int64") - 1
    )
    _, bq = _fit_brackets(w, member, _pair_chances(pairs, f"t{k}", BQ, bslot, n_races, BRACKETS))

    # the pool-weighted consensus of the defined shares
    pools = now.groupby("race_id", sort=False)[list(POOL_OF.values())].max()
    pools = pools.reindex(races).to_numpy(dtype=float)
    weighted = np.zeros(shape)
    weight = np.zeros(shape)
    for col, share in enumerate((w, place, qn, bq)):
        p = pools[:, col][:, None]
        ok = np.isfinite(share) & np.isfinite(p) & (p > 0)
        weighted += np.where(ok, p * np.where(ok, share, 0.0), 0.0)
        weight += np.where(ok, p, 0.0)
    with np.errstate(invalid="ignore", divide="ignore"):
        consensus = np.where(weight > 0, weighted / weight, np.nan)

    # the Win share on the latest capture at or before post - LEAD[k] min
    if lead is None:
        w_lead = np.full(shape, np.nan)
    else:
        early = rows.loc[rows["min_to_post"].to_numpy(dtype=float) >= lead - _EPS]
        at = _latest(early)
        at = at.assign(w_lead=_win_share(at))[["race_id", "horse_no", "w_lead"]]
        got = runners[["race_id", "horse_no"]].merge(at, on=["race_id", "horse_no"], how="left")
        w_lead = _grid(got["w_lead"].to_numpy(dtype=float), r, i, shape)

    features = {
        "qn_implied": qn,
        "place_implied": place,
        "bq_implied": bq,
        "qn_minus_win": qn - w,
        "place_minus_win": place - w,
        "bq_minus_win": bq - w,
        "consensus": consensus,
        "consensus_minus_win": consensus - w,
        "qn_lead": qn_lead,
        "qn_lead_gap": qn_lead - w_lead,
        "qn_lead_unpriced": qn_lead - w,
        "place_range_width": _grid(width_now, r, i, shape),
    }
    out = pd.DataFrame(
        {
            "race_id": runners["race_id"].to_numpy(dtype=object),
            "horse_no": runners["horse_no"].to_numpy(dtype="int64"),
            "horse_id": runners["horse_id"].to_numpy(dtype=object),
            "checkpoint": np.full(len(runners), k, dtype="int64"),
            **{name: values[r, i] for name, values in features.items()},
        }
    )
    return out.loc[:, [*KEYS, *FEATURE_COLUMNS]]


# --------------------------------------------------------------------------- the family


def mining_spec(**overrides) -> mining.MiningSpec:
    """The family's pre-registered mining spec; `overrides` replace its fields."""
    fields = {
        "family_id": FAMILY,
        "ticket": TICKET,
        "features": FEATURE_COLUMNS,
        "checkpoints": CHECKPOINTS,
        "discovery_end": date(2019, 12, 31),
        "seed": TICKET,
        "member": MEMBER,
    }
    return mining.MiningSpec(**(fields | overrides))


def confirm(
    frame: pd.DataFrame,
    spec: mining.MiningSpec,
    discovery: mining.Discovery,
    *,
    registry: Registry,
    out_dir: Path | str,
    n_boot: int = 1000,
) -> mining.Confirmation:
    """`mining.confirm` of `spec` with its members named `board_crosspool_v1-t<k>` and
    `board_crosspool_v1-placebo-t<k>`; the caller freezes `<family_id>-confirmation` first."""
    if spec.member != MEMBER:
        spec = dataclasses.replace(spec, member=MEMBER)
    return mining.confirm(frame, spec, discovery, registry=registry, out_dir=out_dir, n_boot=n_boot)
