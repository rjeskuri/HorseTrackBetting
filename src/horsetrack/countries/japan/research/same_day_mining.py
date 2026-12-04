"""Same-day crowd state, the same-day member `same_day_v1` (#824; epic #790, owner's decisions 2
and 4): a mining family run through `research/mining.py` (#807, #808).

`same_day_features(day_results, card, *, race_id, t, board=None)` reads the race day's results
as known at t. `card` is the day's card (race_id, race_date, venue, surface, distance_m, race_no,
post_utc, horse_no, horse_id, jockey_id, draw, is_scratched; optionally `style`, the runner's
expected running style, one of `handicap.factors.STYLES`). `day_results` holds the store's result
columns of the day's races (race_id, horse_no, finish_pos, win_odds, win_fav_rank,
running_positions, result_published_utc), possibly of races not yet published at t. A race is
readable at t when its availability time is at or before t: its logged result_published_utc
where one is logged, else its post_utc + 30 min (config/availability.yaml); the target race is
never read, nor any row of a race not readable at t. A readable race also needs a winner and a
priced favourite (win_fav_rank 1, else the lowest final Win price). With q = (1/O) / sum(1/O)
over a race's priced runners (O the final Win price), per runner of the target race:

- `same_day_races_n`: the day's readable races, every venue (an output column, not a feature);
- `fav_wins_today`, `fav_win_rate_today`, `fav_ae_today`: the readable races won by their
  favourite, that over the races, and over the sum of the favourites' q;
- `fav_ae_x_ln_q`: ln((fav wins + 1) / (sum q_fav + 1)) x ln q_t, q_t the runner's chance on
  `board` (the target's Win board at t: horse_no, win_odds); the crowd's favourite-longshot
  slope on a day favourites over- or under-deliver;
- `fav_q_shift`: the crowd's response: for the board's favourite at t (ties to the lower horse
  number) its q_t less the mean q of today's readable favourites, 0 for the other runners;
- `jockey_wins_today`, `jockey_rides_today`, `jockey_ae_today`: the readable races won by the
  runner's jockey (the card's jockey_id), its readable rides, and (wins + 1) / (sum q + 1) over
  them;
- `draw_bias_today`, `style_bias_today`: at the target's venue and surface, the readable
  finishers' score (nf - pos) / (nf - 1) - 0.5 (#138's track_bias score) at the runner's draw
  third (#129's thirds over the race's declared runners as known at t, #1067: a runner priced
  on the T-k board counts though the card flags it scratched later), or at its expected style
  (the card's `style`; the readable finishers' style from their first-corner position,
  `_style_code`'s rule), summed over (count + BIAS_PRIOR): a mean shrunk toward no bias;
- `style_ae_today`: the market's calibration error by running style earlier on the card: at the
  venue and surface, (wins + 1) / (sum q + 1) of the readable starters of the runner's style.

A runner off the board, or without a jockey, draw or style, has that feature NaN. On a day with
no readable race `same_day_races_n` is 0 and every feature is NaN: no zeros are invented.

`day_features(day_results, card, *, checkpoints, boards)` evaluates every race of a day at
post - k min with the same code. `mining_spec`, `FAMILY`, `MEMBER` and `confirm` pin the family;
`frame_spec()` pre-registers the frame's construction (frozen on `<FAMILY>-frame` before the
real frame is read); `real_frame` builds the harness frame a year at a time (the jravan runners
and races through `read_store_table`, the card, labels and T-k boards through `load_frame`, the
harness columns through `money_flow.harness_frame`); the command
`horsetrack japan mining same-day discover|freeze|confirm` runs it. Nothing here places or sizes
a bet.
"""

from __future__ import annotations

import dataclasses
import json
import math
from collections.abc import Iterable, Mapping, Sequence
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import typer

from horsetrack.core import paths
from horsetrack.core.eval.registry import Registry, default_registry
from horsetrack.core.eval.reports import write_report
from horsetrack.countries.japan.handicap.factors import STYLES
from horsetrack.countries.japan.research import mining
from horsetrack.countries.japan.research import money_flow as mf

FAMILY = "japan-mining-same-day-v1"
FRAME_FAMILY = f"{FAMILY}-frame"
MEMBER = "same_day_v1"
TICKET = 824
CHECKPOINTS = (11, 6)
RESULT_LAG = pd.Timedelta(minutes=30)  # config/availability.yaml: results at post + 30 min
BIAS_PRIOR = 5.0  # pseudo-observations at no bias in the draw and style means
AE_PRIOR = 1.0  # expected wins added to both sides of the shrunk A/E ratios
STYLE_RUNS = 5  # a runner's expected style: the most frequent of its latest runs
STYLE_DAYS = 730  # ... within this many days before the race day
KEYS = mf.KEYS
FEATURE_COLUMNS = (
    "fav_wins_today",
    "fav_win_rate_today",
    "fav_ae_today",
    "fav_ae_x_ln_q",
    "fav_q_shift",
    "jockey_wins_today",
    "jockey_rides_today",
    "jockey_ae_today",
    "draw_bias_today",
    "style_bias_today",
    "style_ae_today",
)
OUTPUT_COLUMNS = ("race_id", "horse_no", "horse_id", "same_day_races_n", *FEATURE_COLUMNS)


# --------------------------------------------------------------------------- the day's state


def _ns(values) -> np.ndarray:
    """Tz-aware UTC instants as int64 ns; NaT as the int64 minimum."""
    index = pd.DatetimeIndex(pd.to_datetime(pd.Series(values, dtype=object), utc=True))
    out = index.as_unit("ns").asi8.copy()
    out[index.isna()] = np.iinfo(np.int64).min
    return out


def _draw_third(draw: np.ndarray, n: np.ndarray) -> np.ndarray:
    """#129's draw third (0 inner, 1 middle, 2 outer) of `draw` among n declared runners."""
    out = np.where(3 * (draw - 1) <= n - 1, 0.0, np.where(3 * (draw - 1) <= 2 * (n - 1), 1.0, 2.0))
    return np.where(np.isfinite(draw) & np.isfinite(n), out, np.nan)


def _style_code(first: np.ndarray, n: np.ndarray) -> np.ndarray:
    """`handicap.factors._style_code`: 0 front .. 3 closer from the first-corner position."""
    out = np.where(
        first == 1,
        0.0,
        np.where(3 * (first - 1) <= n - 1, 1.0, np.where(3 * (first - 1) <= 2 * (n - 1), 2.0, 3.0)),
    )
    return np.where(np.isfinite(first) & np.isfinite(n), out, np.nan)


def _first(value) -> float:
    if value is None or isinstance(value, float):
        return math.nan
    try:
        return float(value[0]) if len(value) else math.nan
    except (TypeError, IndexError):
        return math.nan


def _num(values) -> np.ndarray:
    return pd.to_numeric(pd.Series(values), errors="coerce").to_numpy(dtype=float, copy=True)


@dataclasses.dataclass(frozen=True)
class _Day:
    """The day's candidate races (a winner and a priced favourite) and their runners."""

    race_id: np.ndarray  # object
    avail: np.ndarray  # int64 ns, the int64 maximum when never readable
    fav_won: np.ndarray  # float 0/1
    q_fav: np.ndarray
    vs: np.ndarray  # object: "venue|surface"
    r_race: np.ndarray  # runner -> index of its race
    r_jockey: np.ndarray  # object, None when unknown
    r_won: np.ndarray  # bool
    r_q: np.ndarray  # NaN for an unpriced runner
    r_y: np.ndarray  # the finish score, NaN for a non-finisher
    r_draw3: np.ndarray
    r_style: np.ndarray


def _race_table(card: pd.DataFrame) -> pd.DataFrame:
    """Per race on the card: post (ns), venue|surface and its declared runners."""
    declared = ~card["is_scratched"].astype("boolean").fillna(False).to_numpy(dtype=bool)
    frame = pd.DataFrame(
        {
            "race_id": card["race_id"].astype(str).to_numpy(),
            "post": _ns(card["post_utc"]),
            "vs": card["venue"].astype(str).to_numpy()
            + "|"
            + card["surface"].astype(str).to_numpy(),
            "declared": declared.astype("int64"),
        }
    )
    return frame.groupby("race_id", sort=False).agg(
        post=("post", "first"), vs=("vs", "first"), n=("declared", "sum")
    )


def _prepare(day_results: pd.DataFrame, card: pd.DataFrame, races: pd.DataFrame) -> _Day:
    res = day_results.reset_index(drop=True)
    rid = res["race_id"].astype(str).to_numpy(dtype=object)
    horse = _num(res["horse_no"])
    keep = np.isfinite(horse)
    res, rid, horse = res.loc[keep].reset_index(drop=True), rid[keep], horse[keep].astype("int64")
    pos = _num(res["finish_pos"])
    odds = _num(res["win_odds"])
    odds[~(odds > 0)] = np.nan
    rank = _num(res["win_fav_rank"]) if "win_fav_rank" in res else np.full(len(res), np.nan)
    logged = (
        _ns(res["result_published_utc"])
        if "result_published_utc" in res
        else np.full(len(res), np.iinfo(np.int64).min)
    )
    firsts = (
        np.array([_first(v) for v in res["running_positions"]], dtype=float)
        if "running_positions" in res
        else np.full(len(res), np.nan)
    )

    codes, uniques = pd.factorize(pd.Series(rid, dtype=object))
    n_r = len(uniques)
    none, never = np.iinfo(np.int64).min, np.iinfo(np.int64).max
    first_logged = np.full(n_r, never)
    np.minimum.at(first_logged, codes, np.where(logged == none, never, logged))
    at = pd.Index(uniques, dtype=object)
    info = races.reindex(at)
    post = races["post"].reindex(at, fill_value=none).to_numpy().astype("int64")
    by_post = np.where(post != none, post + RESULT_LAG.value, never)  # off the card: never
    avail_ns = np.where(first_logged != never, first_logged, by_post)
    declared = info["n"].to_numpy(dtype=float)
    n_rows = np.bincount(codes, minlength=n_r).astype(float)
    n_field = np.where(np.isfinite(declared) & (declared > 0), declared, n_rows)

    # crowd chances and the favourite
    inv = np.where(np.isfinite(odds), 1.0 / np.where(np.isfinite(odds), odds, 1.0), 0.0)
    total = np.bincount(codes, weights=inv, minlength=n_r)
    with np.errstate(divide="ignore", invalid="ignore"):
        q = np.where(np.isfinite(odds), inv / total[codes], np.nan)
    has_rank = np.bincount(codes, weights=(rank == 1).astype(float), minlength=n_r) > 0
    min_odds = np.full(n_r, np.inf)
    np.minimum.at(min_odds, codes, np.where(np.isfinite(odds), odds, np.inf))
    is_fav = np.where(has_rank[codes], rank == 1, np.isfinite(odds) & (odds == min_odds[codes]))
    q_fav = np.full(n_r, np.nan)
    np.fmax.at(q_fav, codes, np.where(is_fav, q, np.nan))
    won = pos == 1
    fav_won = np.bincount(codes, weights=(won & is_fav).astype(float), minlength=n_r) > 0
    has_winner = np.bincount(codes, weights=won.astype(float), minlength=n_r) > 0
    valid = has_winner & np.isfinite(q_fav)

    # finish scores, draw thirds and first-corner styles
    finishers = np.bincount(codes, weights=np.isfinite(pos).astype(float), minlength=n_r)[codes]
    with np.errstate(divide="ignore", invalid="ignore"):
        y = np.where(finishers >= 2, (finishers - pos) / (finishers - 1) - 0.5, np.nan)
    on_card = card.assign(
        race_id=card["race_id"].astype(str), horse_no=_num(card["horse_no"])
    ).drop_duplicates(["race_id", "horse_no"])
    on_card = on_card.set_index(["race_id", "horse_no"])
    index = pd.MultiIndex.from_arrays([rid, horse.astype(float)])
    draw = _num(on_card["draw"].reindex(index))
    jockeys = on_card["jockey_id"].reindex(index).to_numpy(dtype=object)
    jockeys = np.array([None if pd.isna(j) else str(j) for j in jockeys], dtype=object)

    races_kept = np.flatnonzero(valid)
    new_code = np.full(n_r, -1)
    new_code[races_kept] = np.arange(len(races_kept))
    rows = valid[codes]
    vs = info["vs"].to_numpy(dtype=object)
    return _Day(
        race_id=np.asarray(uniques, dtype=object)[races_kept],
        avail=avail_ns[races_kept],
        fav_won=fav_won[races_kept].astype(float),
        q_fav=q_fav[races_kept],
        vs=vs[races_kept],
        r_race=new_code[codes[rows]],
        r_jockey=jockeys[rows],
        r_won=won[rows],
        r_q=q[rows],
        r_y=y[rows],
        r_draw3=_draw_third(draw, n_field[codes])[rows],
        r_style=_style_code(firsts, n_field[codes])[rows],
    )


def _styles(card: pd.DataFrame) -> np.ndarray:
    if "style" not in card:
        return np.full(len(card), np.nan)
    lookup = {name: float(i) for i, name in enumerate(STYLES)}
    return np.array(
        [lookup.get(s, np.nan) if isinstance(s, str) else np.nan for s in card["style"]]
    )


def _board_q(runners: pd.DataFrame, board: pd.DataFrame | None) -> tuple[np.ndarray, np.ndarray]:
    """(q_t per runner, whether it is the board's favourite); NaN off the board or without one."""
    n = len(runners)
    if board is None or board.empty:
        return np.full(n, np.nan), np.zeros(n, dtype=bool)
    b = pd.DataFrame({"horse_no": _num(board["horse_no"]), "odds": _num(board["win_odds"])})
    b = b.loc[np.isfinite(b["horse_no"]) & (b["odds"] > 0)].drop_duplicates("horse_no")
    if b.empty:
        return np.full(n, np.nan), np.zeros(n, dtype=bool)
    inv = 1.0 / b["odds"].to_numpy()
    q = pd.Series(inv / inv.sum(), index=b["horse_no"].to_numpy())
    fav = b.sort_values(["odds", "horse_no"], kind="mergesort")["horse_no"].iloc[0]
    horse = _num(runners["horse_no"])
    return q.reindex(horse).to_numpy(dtype=float), horse == fav


def _declared_at(runners: pd.DataFrame, board: pd.DataFrame | None, card_n: float) -> float:
    """The race's declared runners as known at t (#1067): the card's `is_scratched` is the final
    state, so a runner priced on the T-k board counts (it is scratched after t, if at all) and
    one flagged and off the board does not; without a board, the card's count `card_n`."""
    if board is None or board.empty or "is_scratched" not in runners:
        return card_n
    horse, odds = _num(board["horse_no"]), _num(board["win_odds"])
    priced = horse[np.isfinite(horse) & (odds > 0)]
    on_board = np.isin(_num(runners["horse_no"]), priced)
    scratched = runners["is_scratched"].astype("boolean").fillna(False).to_numpy(dtype=bool)
    return float((~scratched | on_board).sum())


def _evaluate(
    day: _Day, runners: pd.DataFrame, races: pd.DataFrame, race_id: str, t_ns: int, board
) -> dict[str, np.ndarray]:
    """The output columns for the card rows `runners` of `race_id` at t."""
    n = len(runners)
    out: dict[str, np.ndarray] = {
        "race_id": runners["race_id"].to_numpy(dtype=object),
        "horse_no": _num(runners["horse_no"]).astype("int64"),
        "horse_id": runners["horse_id"].to_numpy(dtype=object),
    }
    ok = (day.avail <= t_ns) & (day.race_id != race_id)
    count = int(ok.sum())
    out["same_day_races_n"] = np.full(n, count, dtype="int64")
    if count == 0:
        for name in FEATURE_COLUMNS:
            out[name] = np.full(n, np.nan)
        return out
    wins = float(day.fav_won[ok].sum())
    q_sum = float(day.q_fav[ok].sum())
    for name, value in (
        ("fav_wins_today", wins),
        ("fav_win_rate_today", wins / count),
        ("fav_ae_today", wins / q_sum if q_sum > 0 else math.nan),
    ):
        out[name] = np.full(n, value)
    q_t, is_fav = _board_q(runners, board)
    with np.errstate(divide="ignore", invalid="ignore"):
        out["fav_ae_x_ln_q"] = math.log((wins + AE_PRIOR) / (q_sum + AE_PRIOR)) * np.log(q_t)
    out["fav_q_shift"] = np.where(is_fav, q_t - float(day.q_fav[ok].mean()), 0.0)
    out["fav_q_shift"] = np.where(np.isfinite(q_t), out["fav_q_shift"], np.nan)

    rr = ok[day.r_race]
    starter = rr & np.isfinite(day.r_q)
    jockey = runners["jockey_id"].to_numpy(dtype=object)
    j_wins, j_rides, j_ae = np.full(n, np.nan), np.full(n, np.nan), np.full(n, np.nan)
    for i, j in enumerate(jockey):
        if j is None or pd.isna(j):
            continue
        mine = day.r_jockey == str(j)
        j_wins[i] = float((rr & mine & day.r_won).sum())
        j_rides[i] = float((starter & mine).sum())
        j_ae[i] = (j_wins[i] + AE_PRIOR) / (float(day.r_q[starter & mine].sum()) + AE_PRIOR)
    out["jockey_wins_today"], out["jockey_rides_today"], out["jockey_ae_today"] = (
        j_wins,
        j_rides,
        j_ae,
    )

    here = rr & (day.vs[day.r_race] == races.at[race_id, "vs"])
    scored = here & np.isfinite(day.r_y)
    declared = _declared_at(runners, board, float(races.at[race_id, "n"]))
    draw3 = _draw_third(_num(runners["draw"]), np.full(n, declared))
    style = _styles(runners)
    draw_bias, style_bias, style_ae = np.full(n, np.nan), np.full(n, np.nan), np.full(n, np.nan)
    for i in range(n):
        if np.isfinite(draw3[i]):
            at = scored & (day.r_draw3 == draw3[i])
            draw_bias[i] = float(day.r_y[at].sum()) / (float(at.sum()) + BIAS_PRIOR)
        if np.isfinite(style[i]):
            at = scored & (day.r_style == style[i])
            style_bias[i] = float(day.r_y[at].sum()) / (float(at.sum()) + BIAS_PRIOR)
            at = here & np.isfinite(day.r_q) & (day.r_style == style[i])
            style_ae[i] = (float(day.r_won[at].sum()) + AE_PRIOR) / (
                float(day.r_q[at].sum()) + AE_PRIOR
            )
    out["draw_bias_today"], out["style_bias_today"], out["style_ae_today"] = (
        draw_bias,
        style_bias,
        style_ae,
    )
    return out


def _target_rows(card: pd.DataFrame, race_id: str) -> pd.DataFrame:
    rows = card.loc[card["race_id"].astype(str) == str(race_id)]
    if rows.empty:
        raise ValueError(f"race {race_id!r} is not on the card")
    return rows.reset_index(drop=True)


def _frame(parts: Sequence[dict[str, np.ndarray]]) -> pd.DataFrame:
    if not parts:
        out = pd.DataFrame({c: pd.Series(dtype="float64") for c in OUTPUT_COLUMNS})
        return out.astype(
            {
                "race_id": object,
                "horse_id": object,
                "horse_no": "int64",
                "same_day_races_n": "int64",
            }
        )
    out = pd.DataFrame({c: np.concatenate([p[c] for p in parts]) for c in OUTPUT_COLUMNS})
    return out.astype({"horse_no": "int64", "same_day_races_n": "int64"})


def same_day_features(
    day_results: pd.DataFrame,
    card: pd.DataFrame,
    *,
    race_id: str,
    t: pd.Timestamp,
    board: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """One row per card runner of `race_id`: OUTPUT_COLUMNS from the results readable at `t`
    (see the module docstring); `board` is the target's Win board at t (horse_no, win_odds)."""
    races = _race_table(card)
    day = _prepare(day_results, card, races)
    runners = _target_rows(card, race_id)
    t_ns = pd.Timestamp(t).as_unit("ns").value
    return _frame([_evaluate(day, runners, races, str(race_id), t_ns, board)])


def day_features(
    day_results: pd.DataFrame,
    card: pd.DataFrame,
    *,
    checkpoints: Sequence[int] = CHECKPOINTS,
    boards: Mapping[int, pd.DataFrame] | None = None,
) -> pd.DataFrame:
    """`same_day_features` of every race on a day's card at t = post - k min for each k in
    `checkpoints`, with KEYS' `checkpoint`; `boards[k]` holds the day's T-k Win boards (race_id,
    horse_no, win_odds)."""
    races = _race_table(card)
    day = _prepare(day_results, card, races)
    card = card.assign(race_id=card["race_id"].astype(str))
    by_race = dict(tuple(card.groupby("race_id", sort=True)))
    parts = []
    for k in checkpoints:
        board_k = None if boards is None else boards.get(k)
        board_by = {} if board_k is None else dict(tuple(board_k.groupby("race_id", sort=False)))
        for race_id, rows in by_race.items():
            post = races.at[race_id, "post"]
            if post == np.iinfo(np.int64).min:  # no post time: no decision time
                continue
            t_ns = int(post) - int(k) * 60 * 10**9
            got = _evaluate(
                day, rows.reset_index(drop=True), races, race_id, t_ns, board_by.get(race_id)
            )
            got["checkpoint"] = np.full(len(rows), int(k), dtype="int64")
            parts.append(got)
    if not parts:
        return _frame([]).assign(checkpoint=pd.Series(dtype="int64"))
    out = _frame(parts)
    out["checkpoint"] = np.concatenate([p["checkpoint"] for p in parts])
    return out


def expected_styles(runs: pd.DataFrame) -> pd.DataFrame:
    """Each run's expected running style (one of STYLES, None without one): the most frequent
    first-corner style (`_style_code` over the race's declared runners) of the horse's latest
    STYLE_RUNS runs within STYLE_DAYS days before the race day, ties to the more forward style.
    `runs`: race_id, horse_id, horse_no, race_date, running_positions, is_scratched."""
    declared = ~runs["is_scratched"].astype("boolean").fillna(False).to_numpy(dtype=bool)
    n = pd.Series(declared.astype(float)).groupby(runs["race_id"].to_numpy()).transform("sum")
    code = _style_code(
        np.array([_first(v) for v in runs["running_positions"]], dtype=float), n.to_numpy()
    )
    frame = pd.DataFrame(
        {
            "race_id": runs["race_id"].astype(str).to_numpy(),
            "horse_id": runs["horse_id"].astype(str).to_numpy(),
            "horse_no": _num(runs["horse_no"]),
            "day": pd.to_datetime(runs["race_date"]).to_numpy().astype("datetime64[D]"),
            "code": np.where(declared, code, np.nan),
        }
    ).sort_values(["horse_id", "day"], kind="mergesort")
    groups = frame.groupby("horse_id", sort=False)
    counts = np.zeros((len(frame), len(STYLES)))
    day = frame["day"].to_numpy()
    for lag in range(1, STYLE_RUNS + 1):
        before = groups["code"].shift(lag).to_numpy(dtype=float)
        then = groups["day"].shift(lag).to_numpy()
        gap = (day - then).astype("timedelta64[D]").astype(float)
        ok = np.isfinite(before) & np.isfinite(gap) & (gap > 0) & (gap <= STYLE_DAYS)
        rows = np.flatnonzero(ok)
        np.add.at(counts, (rows, before[ok].astype(int)), 1.0)
    best = counts.max(axis=1)
    names = np.array(STYLES, dtype=object)[counts.argmax(axis=1)]
    return pd.DataFrame(
        {
            "race_id": frame["race_id"].to_numpy(),
            "horse_no": frame["horse_no"].to_numpy(),
            "style": np.where(best > 0, names, None),
        }
    )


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
    """`mining.confirm` of `spec` with its members named `same_day_v1-t<k>` and
    `same_day_v1-placebo-t<k>`; the caller freezes `<family_id>-confirmation` first."""
    if spec.member != MEMBER:
        spec = dataclasses.replace(spec, member=MEMBER)
    return mining.confirm(frame, spec, discovery, registry=registry, out_dir=out_dir, n_boot=n_boot)


def frame_spec() -> dict:
    """The real frame's pre-registered construction (frozen on FRAME_FAMILY before any read)."""
    return {
        "ticket": TICKET,
        "family": FAMILY,
        "member": MEMBER,
        "features": list(FEATURE_COLUMNS),
        "checkpoints": list(CHECKPOINTS),
        "as_of": "a race's results are read at t once its logged result_published_utc, else its "
        "post_utc + 30 min, is at or before t = post - k min; the target race is never read",
        "readable_race": "a winner (finish_pos 1) and a priced favourite (win_fav_rank 1, else "
        "the lowest final Win price)",
        "today": "favourite and jockey features over every JRA venue of the day; draw, style "
        "and style A/E at the target's venue and surface",
        "q": "(1/O) / sum(1/O) over the race's runners with a final Win price O",
        "fav_ae_x_ln_q": "ln((fav wins + 1) / (sum q_fav + 1)) x ln q_t, q_t from board_t<k>",
        "fav_q_shift": "the board_t<k> favourite's q_t less the mean q_fav of the readable "
        "races; 0 for the other runners on the board",
        "jockey_ae_today": f"(wins + {AE_PRIOR}) / (sum q over the readable rides + {AE_PRIOR})",
        "bias": f"score (nf - pos) / (nf - 1) - 0.5 summed over (count + {BIAS_PRIOR}) at the "
        "runner's draw third (#129's thirds over the declared runners) or expected style",
        "style_ae_today": f"(wins + {AE_PRIOR}) / (sum q + {AE_PRIOR}) of the readable starters "
        "of the runner's expected style at the venue and surface",
        "expected_style": f"the most frequent first-corner style of the horse's latest "
        f"{STYLE_RUNS} jravan runs within {STYLE_DAYS} days before the race day, ties forward",
        "rain": "left out: venue-level rain is constant within a race (no within-race fit)",
        "results": "jravan runners and races (read_store_table, source jravan, full_era)",
        "card_labels_boards": "load_frame: spine, card, y_price, y_result, board_t11, board_t6",
        "harness": "money_flow.harness_frame (ln_q_final, ln_q_proj from the full-era nowcast)",
        "nowcast_variant": mf.NOWCAST_VARIANT,
    }


# --------------------------------------------------------------------------- the real frame

SOURCES = mining.SOURCES
_FRAME_COLUMNS = (
    "surface",
    "distance_m",
    "draw",
    "jockey_code",
    "is_scratched",
    "y_final_win_odds",
    "y_win_dividend",
    "y_finish_pos",
    *(f"board_t{k}_win_odds" for k in CHECKPOINTS),
)
_RESULT_COLUMNS = ["race_id", "horse_id", "horse_no", "race_date", "finish_pos", "win_odds"]
_RESULT_COLUMNS += ["win_fav_rank", "running_positions", "is_scratched"]


def _out_dir() -> Path:
    return paths.reports_dir() / "mining"


def _discovery_path() -> Path:
    return _out_dir() / f"{FAMILY}-discovery.json"


def _results(year: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(the year's jravan result rows with result_published_utc, the expected styles of the
    year's runs from the runs of the two years before it and the year itself)."""
    from horsetrack.countries.japan.models.v0.store import read_store_table

    scope = {"source": "jravan", "full_era": True}
    runs = read_store_table(
        "runners",
        columns=_RESULT_COLUMNS,
        start=date(year - 2, 1, 1),
        end=date(year, 12, 31),
        touches_price=True,
        **scope,
    ).to_pandas()
    races = read_store_table(
        "races",
        columns=["race_id", "result_published_utc"],
        start=date(year, 1, 1),
        end=date(year, 12, 31),
        touches_price=False,
        **scope,
    ).to_pandas()
    styles = expected_styles(runs)
    this = pd.to_datetime(runs["race_date"]).dt.year.to_numpy() == year
    res = runs.loc[this].reset_index(drop=True)
    res = res.merge(races.drop_duplicates("race_id"), on="race_id", how="left")
    styles = styles.loc[styles["race_id"].isin(set(res["race_id"]))]
    return res.assign(race_id=res["race_id"].astype(str)), styles


def real_frame(
    years: Iterable[int], *, nowcasts, echo=print, keep: Sequence[str] | None = None
) -> pd.DataFrame:
    """The harness frame of the real days, a year at a time (module docstring): features cast
    to float32 (only `keep` of them, if given)."""
    from horsetrack.countries.japan.frame.load import load_frame

    parts = []
    for year in years:
        rows = load_frame([year], columns=list(_FRAME_COLUMNS))
        results, styles = _results(year)
        rows = rows.assign(
            race_id=rows["race_id"].astype(str), horse_id=rows["horse_id"].astype(str)
        )
        card = pd.DataFrame(
            {
                "race_id": rows["race_id"],
                "race_date": pd.to_datetime(rows["race_date"]).dt.date,
                "venue": rows["venue"].astype(str),
                "surface": rows["surface"].astype(str),
                "distance_m": pd.to_numeric(rows["distance_m"], errors="coerce"),
                "race_no": pd.to_numeric(rows["race_no"], errors="coerce"),
                "post_utc": rows["post_utc"],
                "horse_no": pd.to_numeric(rows["horse_no"], errors="coerce"),
                "horse_id": rows["horse_id"],
                "jockey_id": rows["jockey_code"].astype(object),
                "draw": pd.to_numeric(rows["draw"], errors="coerce"),
                "is_scratched": rows["is_scratched"].astype("boolean").fillna(False),
            }
        )
        card = card.loc[card["horse_no"].notna()]
        styles = styles.assign(horse_no=styles["horse_no"].astype(float))
        card = card.assign(horse_no=card["horse_no"].astype(float)).merge(
            styles.drop_duplicates(["race_id", "horse_no"]), on=["race_id", "horse_no"], how="left"
        )
        boards = {
            k: pd.DataFrame(
                {
                    "race_id": rows["race_id"],
                    "horse_no": pd.to_numeric(rows["horse_no"], errors="coerce"),
                    "win_odds": pd.to_numeric(rows[f"board_t{k}_win_odds"], errors="coerce"),
                    "day": card["race_date"].reindex(rows.index),
                }
            )
            for k in CHECKPOINTS
        }
        res_day = pd.to_datetime(results["race_date"]).dt.date
        res_by = dict(tuple(results.groupby(res_day.to_numpy(), sort=False)))
        boards_by = {k: dict(tuple(b.groupby("day", sort=False))) for k, b in boards.items()}
        empty = results.iloc[0:0]
        feats = []
        for day, day_card in card.groupby("race_date", sort=True):
            feats.append(
                day_features(
                    res_by.get(day, empty),
                    day_card,
                    checkpoints=CHECKPOINTS,
                    boards={k: boards_by[k].get(day) for k in CHECKPOINTS},
                )
            )
        feats = pd.concat(feats, ignore_index=True)
        names = list(FEATURE_COLUMNS) if keep is None else list(dict.fromkeys(keep))
        feats = feats.loc[:, [*KEYS, *names]].astype(dict.fromkeys(names, "float32"))
        labels = pd.DataFrame(
            {
                "race_id": rows["race_id"],
                "horse_id": rows["horse_id"],
                "race_date": pd.to_datetime(rows["race_date"]).dt.date,
                "meeting_id": rows["race_date"].astype(str) + ":" + rows["venue"].astype(str),
                "won": pd.to_numeric(rows["y_finish_pos"], errors="coerce").eq(1).to_numpy(bool),
                "y_final_win_odds": pd.to_numeric(rows["y_final_win_odds"]).astype("float64"),
                "y_win_dividend": pd.to_numeric(rows["y_win_dividend"]).astype("float64"),
            }
        )
        board_rows = pd.concat(
            [
                pd.DataFrame(
                    {
                        "race_id": labels["race_id"],
                        "horse_id": labels["horse_id"],
                        "checkpoint": np.int64(k),
                        "win_odds": boards[k]["win_odds"].astype("float64"),
                    }
                )
                for k in CHECKPOINTS
            ],
            ignore_index=True,
        )
        del rows, results, card, boards, res_by, boards_by
        part = mf.harness_frame(feats, boards=board_rows, labels=labels, nowcasts=nowcasts)
        echo(f"{year}: {len(part)} rows, {part['race_id'].nunique()} races")
        parts.append(part)
    if not parts:
        raise ValueError("no year to build")
    return pd.concat(parts, ignore_index=True)


def _save_discovery(discovery: mining.Discovery) -> Path:
    body = {
        "family_id": FAMILY,
        "survivors": [dataclasses.asdict(s) for s in discovery.survivors],
        "tested": int(discovery.tested),
        "placebo_survivors": int(discovery.placebo_survivors),
        "table": json.loads(discovery.table.to_json(orient="records")),
    }
    return write_report(_discovery_path(), json.dumps(body, indent=2) + "\n", sources=SOURCES)


def load_discovery(path: Path | None = None) -> mining.Discovery:
    """The discovery `discover` saved (private, under the reports directory)."""
    return mf.load_discovery(path or _discovery_path())


# --------------------------------------------------------------------------- the command

same_day_app = typer.Typer(
    no_args_is_help=True, help="#824: same-day crowd state, the member same_day_v1."
)


@same_day_app.command("discover")
def discover_command(
    first_year: int = typer.Option(2003, "--first-year", help="The first race year read."),
) -> None:
    """Freeze the frame spec, then discovery on the development days to 2019-12-31 (registry
    records, private report)."""
    registry = default_registry("japan")
    registry.freeze_family(FRAME_FAMILY, frame_spec())
    spec = mining_spec()
    frame = real_frame(
        mf._years(first_year, spec.discovery_end.year), nowcasts=mf._nowcasts(), echo=typer.echo
    )
    frame = frame.loc[pd.to_datetime(frame["race_date"].astype(str)).dt.date <= spec.discovery_end]
    discovery = mining.discover(
        frame.reset_index(drop=True), spec, registry=registry, out_dir=_out_dir()
    )
    path = _save_discovery(discovery)
    typer.echo(
        f"tested {discovery.tested}, survivors {len(discovery.survivors)}, placebo survivors "
        f"{discovery.placebo_survivors}; discovery saved to {path}"
    )


@same_day_app.command("freeze")
def freeze_command(
    n_boot: int = typer.Option(1000, "--n-boot", help="Bootstrap replicates of the confirmation."),
) -> None:
    """Freeze `<family>-confirmation` on the saved discovery (irreversible; again is a no-op)."""
    body = mining.confirmation_spec(mining_spec(), load_discovery(), n_boot=n_boot)
    family = f"{FAMILY}-{mining.CONFIRMATION}"
    typer.echo(f"frozen {family} {default_registry('japan').freeze_family(family, body)}")


@same_day_app.command("confirm")
def confirm_command(
    first_year: int = typer.Option(2003, "--first-year", help="The first race year read."),
    last_year: int = typer.Option(..., "--last-year", help="The last race year read."),
    n_boot: int = typer.Option(1000, "--n-boot", help="Bootstrap replicates (as frozen)."),
) -> None:
    """Confirmation walk-forward from 2020-Q1 on the frozen spec; writes the member files and the
    private experiment report."""
    spec, discovery = mining_spec(), load_discovery()
    keep = [s.feature for s in discovery.survivors]
    frame = real_frame(
        mf._years(first_year, last_year), nowcasts=mf._nowcasts(), echo=typer.echo, keep=keep
    )
    result = confirm(
        frame,
        spec,
        discovery,
        registry=default_registry("japan"),
        out_dir=_out_dir(),
        n_boot=n_boot,
    )
    for name, path in result.members.items():
        typer.echo(f"member {name}: {path}")
    report = write_report(
        _out_dir() / f"{FAMILY}-experiment.md",
        experiment_report(spec, discovery, result),
        sources=SOURCES,
    )
    typer.echo(f"{len(result.table)} rows; report {result.report}; experiment report {report}")


# --------------------------------------------------------------------------- the report


def experiment_report(
    spec: mining.MiningSpec, discovery: mining.Discovery, result: mining.Confirmation
) -> str:
    """The private experiment report (docs/experiment-report.md's headings) of a confirmation; it
    holds JRA-VAN figures, so it goes through `write_report` only (D21)."""
    table = result.table
    real = discovery.table[discovery.table["run"] == "real"]
    lines = [
        f"# Experiment report: {FAMILY}, member {MEMBER} (#{TICKET})",
        "",
        "Private (D21): built on JRA-VAN results and boards; never committed.",
        "",
        "## Hypothesis",
        "",
        "The day's results so far (favourites' record against their crowd chance, the crowd's "
        "backing of this race's favourite against today's, the jockey's wins and A/E today, the "
        "draw and running-style bias and the market's calibration by style at the venue and "
        "surface) carry information on the winner beyond the final price. Null: no feature "
        f"survives BH at q {spec.fdr_q} on discovery (to {spec.discovery_end}) more often than "
        "the within-race placebo, and the confirmed member's Win bets at p / q_proj >= k return "
        "no more than the crowd's price pays walk-forward from 2020-Q1.",
        "",
        "## Variants tried",
        "",
        f"Discovery: {discovery.tested} (feature, checkpoint) tested, "
        f"{int((real['status'] == 'failed').sum())} failed fits, {len(discovery.survivors)} "
        f"survivors; the placebo kept {discovery.placebo_survivors}. The race-level features "
        "(fav_wins_today, fav_win_rate_today, fav_ae_today) are constant within a race, so the "
        "conditional logit cannot identify them: the harness records them as failed fits. The "
        "first discovery run (before that check) recorded degenerate scored fits for them, "
        "superseded by the second run's failed records.",
        "",
    ]
    lines += [
        f"- survivor {s.feature} at T-{s.checkpoint}, sign {'+' if s.sign > 0 else '-'}"
        for s in discovery.survivors
    ] or ["- no survivor"]
    lines += [
        "",
        "Confirmation (walk-forward folds after discovery_end, meeting bootstrap, one-sided):",
        "",
        "| run | T-k | k | member | status | bets | meetings | return per ¥100 | lo | hi | "
        "LL gain |",
        "|" + "---|" * 11,
    ]
    for r in table.itertuples(index=False):
        lines.append(
            f"| {r.run} | {int(r.checkpoint)} | {float(r.k):g} | {r.member} | {r.status} | "
            f"{mf._num(r.n_bets)} | {mf._num(r.n_meetings)} | {mf._num(r.return_per_100)} | "
            f"{mf._num(r.ci_lo)} | {mf._num(r.ci_hi)} | {mf._num(r.log_loss_gain)} |"
        )
    scored = table[table["status"] == "scored"]
    above = scored[scored["ci_lo"] > 100.0]
    below = scored[scored["ci_hi"] < 100.0]
    lines += [
        "",
        "## Alternatives rejected and why",
        "",
        "- #224's fitted track-bias prior (`handicap/track_bias.py`): it needs a per-cell history "
        "fit before every fold; the shrunk within-day mean is the same score without a fit.",
        "- JMA rain: venue-level, so constant within a race; a going or weather family takes it.",
        "",
        "## What this rules out",
        "",
        f"- {len(above)} of {len(scored)} scored (run, T-k, k) rows have the lower bound above "
        f"¥100 per ¥100; {len(below)} have the upper bound below it.",
        "- A measurement, not a verdict: every row ranks on the private leaderboard (D19).",
        "",
        "## Leaderboard rows",
        "",
    ]
    lines += [
        f"- {spec.family_id}-{mining.CONFIRMATION}/{mining._variant(r)} ({r.run}, {r.status})"
        for r in table.itertuples(index=False)
    ]
    lines += ["", "## Follow-ups filed", "", "- None."]
    return "\n".join(lines) + "\n"
