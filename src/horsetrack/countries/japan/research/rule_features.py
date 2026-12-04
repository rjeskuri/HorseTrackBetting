"""The rule findings and the late price path as runner inputs for gradient boosting v2 (#1025;
epic #1022). A race-level indicator cancels in a within-race softmax, so these enter
`research/ensemble_gbm.py`'s trees, which can cross them with each runner's price.

`rule_indicators(boards, *, checkpoint, captures)`: one row per (race_id, horse_id, checkpoint) of
every runner priced on the observed T-k Win board (`boards`: race_id, horse_id, horse_no,
checkpoint, win_odds, ln_q_proj; only checkpoint == k is read), with O its Win odds and
q = (1/O) / sum(1/O) over the race's priced runners:

- `win_rank` (1 the shortest O, ties to the lower horse number), `fav_odds` (the rank-1 O) and
  `fav_q` (its q);
- `e15_coplacer`: 1 for ranks 2 and 3 when fav_odds <= 1.5 and at least three runners are priced
  (E15);
- `flat_quintile`: `studies.avoidance_price.entropy_quintile` of `studies.calibration.
  normalised_entropy` with config/avoidance_price.yaml's `l7_entropy_cut_points`, and `flattest`
  (quintile 5; L7);
- `tail_51`, `tail_101`: O strictly above L3's cut-offs (`l3_tail_odds`);
- `late_change_5`: ln O at T-k less ln O on the race's latest capture stamped at or before
  post - k - 5 min (`frame.blocks.captures.load_captures`' panel); NaN without such a capture or a
  price on it (#102's late path at the history's grain);
- `c1_drift`: ln_q_proj less ln q (C1's projection).

On the capture panel as known at T-k (captures stamped at or before post - k, the stamp deciding as
the board_t11 / board_t6 checkpoints decide, #900 and #1103; post = stamp_utc + min_to_post; the
latest of them the race's "now" board), on board stamps,
never fetch times, s = (1/O) / sum(1/O) over a capture's priced runners, each window [post - k - w,
post - k] based on the earliest capture stamped inside it before now (none: NaN, never a zero move):

- `trajectory_features`: the owner's trajectory pack (2026-12-01), `TRAJECTORY_COLUMNS`: velocity
  (the change of ln s per minute over the 1-, 3- and 6-minute windows, and since the latest capture
  stamped at or before post - 11), acceleration (velocity_1 less velocity_3, velocity_3 less
  velocity_6), minutes since the runner's last price change, the velocity_6 and acceleration_3
  ranks in the race (1 the fastest rise), velocity_6 less the race's mean; per race over the
  6-minute window, the change of the board's normalised entropy, the Herfindahl of the positive
  share changes, the shares of that inflow on the favourite and on runners above 20/1 (O > 21)
  and the runners whose share rose; the Win pool's ln growth per minute and velocity_6 times it;
- `sales_features`: the sales pack (Win and Place pool totals, the history's `__pool__`
  investments), `SALES_COLUMNS`: ln pool at now, the Win pool's ln growth since the latest capture
  at or before post - 11 and post - 6, over the 5-minute window, and the runner's share of that
  new money, (P_now s_now - P_base s_base) / (P_now - P_base);
- `timing_features`: the timing pack's board columns, `TIMING_COLUMNS`: each pool's board age
  (post - k less the latest capture carrying that pool), minutes since the Win board last changed,
  its changes in (post - 11, post - 6] (NaN before T-6), the post's JST hour and the race's number
  on the card (from the spine's `post_utc` and `race_no` when given, else NaN).

Nothing here reads an outcome; every value is the board's as at T-k.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from horsetrack.core.config import load_country_yaml
from horsetrack.countries.japan.studies.avoidance_price import entropy_quintile
from horsetrack.countries.japan.studies.calibration import normalised_entropy

COUNTRY = "japan"
E15_FAV_MAX = 1.5
E15_MIN_PRICED = 3
LATE_WINDOW_MIN = 5
WINDOWS = (1, 3, 6)
LONGSHOT_ODDS = 21.0  # 20/1 in decimal odds
_EPS = 1e-6  # minutes: a capture stamped exactly at a window's edge is in it
RULE_COLUMNS = (
    "win_rank",
    "fav_odds",
    "fav_q",
    "e15_coplacer",
    "flat_quintile",
    "flattest",
    "tail_51",
    "tail_101",
    "late_change_5",
    "c1_drift",
)
TRAJECTORY_COLUMNS = (
    "velocity_1",
    "velocity_3",
    "velocity_6",
    "velocity_t11",
    "acceleration_1",
    "acceleration_3",
    "minutes_since_change",
    "velocity_rank",
    "acceleration_rank",
    "velocity_rel_6",
    "entropy_change_6",
    "inflow_herfindahl_6",
    "inflow_fav_share_6",
    "inflow_longshot_share_6",
    "n_rising_6",
    "pool_velocity_6",
    "velocity_x_pool_6",
)
SALES_COLUMNS = (
    "ln_win_pool",
    "ln_place_pool",
    "win_pool_growth_t11",
    "win_pool_growth_t6",
    "win_pool_growth_5",
    "new_money_share_5",
)
TIMING_COLUMNS = (
    "win_board_age",
    "place_board_age",
    "quinella_board_age",
    "bracket_board_age",
    "minutes_since_win_update",
    "win_updates_t11_t6",
    "post_hour",
    "card_position",
)
# a column measured since the latest capture at or before post - cp has no window at T-k for
# cp <= k (its base would be the now board itself, or later: NaN, never a zero move)
SINCE_COLUMNS = {"velocity_t11": 11, "win_pool_growth_t11": 11, "win_pool_growth_t6": 6}
T6_ONLY_COLUMNS = ("win_updates_t11_t6",)  # counted over (post - 11, post - 6]: NaN before T-6


def nan_by_design(checkpoint: int) -> tuple[str, ...]:
    """The columns this module leaves NaN on every row at T-`checkpoint`, by design."""
    k = int(checkpoint)
    since = tuple(name for name, cp in SINCE_COLUMNS.items() if cp <= k)
    return since + (T6_ONLY_COLUMNS if k > 6 else ())


_POOL_AGES = {
    "win_board_age": "win_odds",
    "place_board_age": "place_lo",
    "quinella_board_age": "quinella_pool_yen",
    "bracket_board_age": "bracket_pool_yen",
}


def _cut_points() -> tuple[tuple[float, ...], tuple[float, float]]:
    config = load_country_yaml(COUNTRY, "avoidance_price")
    entropy = tuple(float(c) for c in config["l7_entropy_cut_points"])
    tails = tuple(float(c) for c in config["l3_tail_odds"])
    if len(tails) != 2:
        raise ValueError(f"l3_tail_odds must hold two cut-offs, got {tails}")
    return entropy, tails


def _plain(frame: pd.DataFrame) -> pd.DataFrame:
    """race_id and horse_id as object strings (pandas 3's Arrow strings merge unevenly)."""
    out = frame.assign(race_id=frame["race_id"].astype(str).astype(object))
    if "horse_id" in out:
        ids = out["horse_id"]
        out["horse_id"] = (
            ids.astype(object).where(ids.notna(), None).map(lambda v: v if v is None else str(v))
        )
    return out


# --------------------------------------------------------------------------- the capture panel


def _readable(captures: pd.DataFrame, k: int) -> pd.DataFrame:
    """The captures readable at T-k with `t` (minutes from post - k, <= 0), `now` (the race's
    latest t) and `ln_s` (ln share on its capture, NaN unpriced)."""
    c = _plain(captures)
    c = c.assign(horse_no=c["horse_no"].astype("int64"))
    stamp = pd.to_datetime(c["stamp_utc"], utc=True)
    post = stamp + pd.to_timedelta(c["min_to_post"].astype(float), unit="min")
    decision = post - pd.Timedelta(minutes=k)
    t = (stamp - decision).dt.total_seconds().to_numpy() / 60.0
    keep = t <= _EPS  # stamps decide, as the board_t11 / board_t6 checkpoints do (#900, #1103)
    c = c.assign(t=t, post_utc=post).loc[keep].reset_index(drop=True)
    odds = c["win_odds"].to_numpy(dtype=float)
    ok = np.isfinite(odds) & (odds > 0)
    if "scratched" in c:
        ok &= ~c["scratched"].fillna(False).to_numpy(dtype=bool)
    inv = pd.Series(np.where(ok, 1.0 / np.where(ok, odds, 1.0), np.nan))
    total = inv.groupby([c["race_id"], c["t"]], sort=False).transform("sum")
    with np.errstate(divide="ignore", invalid="ignore"):
        c["ln_s"] = np.log(inv / total).to_numpy()
    c["win_odds"] = np.where(ok, odds, np.nan)
    c["now"] = c.groupby("race_id", sort=False)["t"].transform("max")
    return c


def _pick(c: pd.DataFrame, t: pd.Series) -> pd.DataFrame:
    """The rows of each race's capture at the race's selected `t` (a Series by race_id)."""
    chosen = c["race_id"].map(t)
    return c.loc[np.isclose(c["t"].to_numpy(), chosen.to_numpy(dtype=float), atol=1e-9)]


def _earliest_in(c: pd.DataFrame, w: float) -> pd.Series:
    """Each race's earliest t inside the window [-w, 0] stamped before its now."""
    inside = c.loc[(c["t"] >= -w - _EPS) & (c["t"] < c["now"] - 1e-9)]
    return inside.groupby("race_id", sort=False)["t"].min()


def _latest_by(c: pd.DataFrame, t_max: float, *, before_now: bool = True) -> pd.Series:
    """Each race's latest t at or before `t_max` (stamped before its now, if `before_now`)."""
    keep = c["t"] <= t_max + _EPS
    if before_now:
        keep &= c["t"] < c["now"] - 1e-9
    before = c.loc[keep]
    return before.groupby("race_id", sort=False)["t"].max()


def _since(c: pd.DataFrame, k: int, cp: int) -> pd.Series:
    """Each race's latest t at or before post - cp, dropped where that is its now capture (no
    window: NaN, never a zero move)."""
    t = _latest_by(c, float(k - cp), before_now=False)
    now = c.drop_duplicates("race_id").set_index("race_id")["now"]
    return t.loc[t < now.reindex(t.index) - 1e-9]


def _now(c: pd.DataFrame, k: int) -> pd.DataFrame:
    """One row per runner priced on its race's now capture, keyed for the joins."""
    now = c.loc[np.isclose(c["t"], c["now"]) & np.isfinite(c["ln_s"])]
    return now.drop_duplicates(["race_id", "horse_no"]).reset_index(drop=True).assign(checkpoint=k)


def _on(now: pd.DataFrame, base: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    """`base`'s `columns` and t for each of `now`'s runners (NaN where the race has no base)."""
    right = base.loc[:, ["race_id", "horse_no", "t", *columns]]
    right = right.drop_duplicates(["race_id", "horse_no"])
    return now[["race_id", "horse_no"]].merge(right, on=["race_id", "horse_no"], how="left")


def _empty(columns) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "race_id": [],
            "horse_id": [],
            "horse_no": [],
            "checkpoint": [],
            **{c: [] for c in columns},
        }
    )


# --------------------------------------------------------------------------- the rule indicators


def rule_indicators(
    boards: pd.DataFrame, *, checkpoint: int, captures: pd.DataFrame
) -> pd.DataFrame:
    """The rule and late-path columns of every runner priced on the T-k board (module docstring)."""
    k = int(checkpoint)
    cuts, (tail_lo, tail_hi) = _cut_points()
    at = boards.loc[boards["checkpoint"].astype("int64").to_numpy() == k]
    at = _plain(at.loc[:, ["race_id", "horse_id", "horse_no", "win_odds", "ln_q_proj"]])
    odds = at["win_odds"].to_numpy(dtype=float)
    at = at.loc[np.isfinite(odds) & (odds > 0)]
    if at.empty:
        return _empty(RULE_COLUMNS)
    at = at.astype({"horse_no": "int64", "win_odds": "float64", "ln_q_proj": "float64"})
    at = at.sort_values(["race_id", "win_odds", "horse_no"], kind="stable").reset_index(drop=True)
    race = at["race_id"]
    by_race = at.groupby("race_id", sort=False)
    rank = by_race.cumcount().to_numpy() + 1
    fav = by_race["win_odds"].transform("first").to_numpy()
    n = by_race["win_odds"].transform("size").to_numpy()
    inv = 1.0 / at["win_odds"]
    ln_q = np.log((inv / inv.groupby(race).transform("sum")).to_numpy())
    entropy = normalised_entropy(at["win_odds"], race)
    quintiles = {r: entropy_quintile(float(e), cuts) for r, e in entropy.items() if np.isfinite(e)}
    quintile = race.map(quintiles).to_numpy(dtype=float)
    out = at.assign(
        checkpoint=np.int64(k),
        win_rank=rank.astype(float),
        fav_odds=fav,
        fav_q=(1.0 / fav) / inv.groupby(race).transform("sum").to_numpy(),
        e15_coplacer=((fav <= E15_FAV_MAX) & (n >= E15_MIN_PRICED) & np.isin(rank, (2, 3))) * 1.0,
        flat_quintile=quintile,
        flattest=np.where(np.isnan(quintile), np.nan, (quintile == 5) * 1.0),
        tail_51=(at["win_odds"].to_numpy() > tail_lo) * 1.0,
        tail_101=(at["win_odds"].to_numpy() > tail_hi) * 1.0,
        c1_drift=at["ln_q_proj"].to_numpy() - ln_q,
    )
    c = _readable(captures, k)
    base = _pick(c, _latest_by(c, -float(LATE_WINDOW_MIN), before_now=False))
    prior = _on(out, base, ["win_odds"])["win_odds"].to_numpy(dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        out["late_change_5"] = np.log(out["win_odds"].to_numpy()) - np.log(prior)
    out = out.sort_values(["race_id", "horse_no"], kind="stable").reset_index(drop=True)
    return out.loc[:, ["race_id", "horse_id", "horse_no", "checkpoint", *RULE_COLUMNS]]


# --------------------------------------------------------------------------- the trajectory pack


def _shares(rows: pd.DataFrame) -> np.ndarray:
    return np.exp(rows["ln_s"].to_numpy(dtype=float))


def _velocity(now: pd.DataFrame, c: pd.DataFrame, t: pd.Series) -> np.ndarray:
    base = _on(now, _pick(c, t), ["ln_s"])
    elapsed = now["t"].to_numpy() - base["t"].to_numpy(dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        return (now["ln_s"].to_numpy() - base["ln_s"].to_numpy(dtype=float)) / elapsed


def _last_change(c: pd.DataFrame) -> pd.DataFrame:
    """Per (race_id, horse_no), the latest t at which its Win price differed from the capture
    before it (both priced)."""
    s = c.sort_values(["race_id", "horse_no", "t"], kind="stable")
    prev = s.groupby(["race_id", "horse_no"], sort=False)["win_odds"].shift()
    moved = s.loc[np.isfinite(prev) & np.isfinite(s["win_odds"]) & (s["win_odds"] != prev)]
    return moved.groupby(["race_id", "horse_no"], sort=False)["t"].max().rename("t_change")


def _race_entropy(rows: pd.DataFrame) -> pd.Series:
    priced = rows.loc[np.isfinite(rows["win_odds"])].reset_index(drop=True)
    return normalised_entropy(priced["win_odds"], priced["race_id"])


def trajectory_features(captures: pd.DataFrame, *, checkpoint: int) -> pd.DataFrame:
    """The trajectory pack of every runner priced on its race's now board (module docstring)."""
    k = int(checkpoint)
    c = _readable(captures, k)
    now = _now(c, k)
    if now.empty:
        return _empty(TRAJECTORY_COLUMNS)
    out = now[["race_id", "horse_id", "horse_no", "checkpoint"]].copy()
    for w in WINDOWS:
        out[f"velocity_{w}"] = _velocity(now, c, _earliest_in(c, float(w)))
    out["velocity_t11"] = _velocity(now, c, _since(c, k, SINCE_COLUMNS["velocity_t11"]))
    out["acceleration_1"] = out["velocity_1"] - out["velocity_3"]
    out["acceleration_3"] = out["velocity_3"] - out["velocity_6"]
    changed = now[["race_id", "horse_no"]].merge(
        _last_change(c).reset_index(), on=["race_id", "horse_no"], how="left"
    )
    out["minutes_since_change"] = 0.0 - changed["t_change"].to_numpy(dtype=float)
    by_race = out.groupby("race_id", sort=False)
    out["velocity_rank"] = by_race["velocity_6"].rank(ascending=False, method="min")
    out["acceleration_rank"] = by_race["acceleration_3"].rank(ascending=False, method="min")
    out["velocity_rel_6"] = out["velocity_6"] - by_race["velocity_6"].transform("mean")

    # per race over the 6-minute window
    base_t = _earliest_in(c, float(WINDOWS[-1]))
    base_rows = _pick(c, base_t)
    base = _on(now, base_rows, ["ln_s"])
    has_base = out["race_id"].isin(base_t.index).to_numpy()
    delta = _shares(now) - np.exp(base["ln_s"].to_numpy(dtype=float))
    rising = np.where(np.isfinite(delta), delta > 0, False)
    pos = pd.Series(np.where(rising, delta, 0.0))
    race = out["race_id"]
    inflow = pos.groupby(race).transform("sum").to_numpy()
    with np.errstate(divide="ignore", invalid="ignore"):
        part = np.where(inflow > 0, pos.to_numpy() / inflow, np.nan)
    order = now.assign(_i=np.arange(len(now))).sort_values(
        ["race_id", "win_odds", "horse_no"], kind="stable"
    )
    fav = np.zeros(len(now), dtype=bool)
    fav[order.groupby("race_id", sort=False)["_i"].first().to_numpy()] = True
    longshot = now["win_odds"].to_numpy() > LONGSHOT_ODDS
    keyed = pd.DataFrame({"race_id": race, "h": part**2, "f": part * fav, "l": part * longshot})
    sums = keyed.groupby("race_id", sort=False)[["h", "f", "l"]].transform("sum")
    entropy_now, entropy_base = _race_entropy(now), _race_entropy(base_rows)
    out["entropy_change_6"] = race.map(entropy_now - entropy_base).to_numpy(dtype=float)
    out["inflow_herfindahl_6"] = np.where(inflow > 0, sums["h"], np.nan)
    out["inflow_fav_share_6"] = np.where(inflow > 0, sums["f"], np.nan)
    out["inflow_longshot_share_6"] = np.where(inflow > 0, sums["l"], np.nan)
    n_rising = pd.Series(rising * 1.0).groupby(race).transform("sum").to_numpy()
    out["n_rising_6"] = np.where(has_base, n_rising, np.nan)
    if "win_pool_yen" in c:
        pools = _on(now, base_rows, ["win_pool_yen"])
        with np.errstate(divide="ignore", invalid="ignore"):
            growth = np.log(now["win_pool_yen"].to_numpy(dtype=float)) - np.log(
                pools["win_pool_yen"].to_numpy(dtype=float)
            )
            out["pool_velocity_6"] = growth / (now["t"].to_numpy() - pools["t"].to_numpy(float))
    else:
        out["pool_velocity_6"] = np.nan
    out["velocity_x_pool_6"] = out["velocity_6"] * out["pool_velocity_6"]
    out = out.sort_values(["race_id", "horse_no"], kind="stable").reset_index(drop=True)
    return out.loc[:, ["race_id", "horse_id", "horse_no", "checkpoint", *TRAJECTORY_COLUMNS]]


# --------------------------------------------------------------------------- sales and timing


def _pool_growth(now: pd.DataFrame, c: pd.DataFrame, t: pd.Series, pool: str) -> pd.DataFrame:
    base = _on(now, _pick(c, t), [pool, "ln_s"])
    with np.errstate(divide="ignore", invalid="ignore"):
        growth = np.log(now[pool].to_numpy(dtype=float)) - np.log(base[pool].to_numpy(float))
    return base.assign(growth=growth)


def sales_features(captures: pd.DataFrame, *, checkpoint: int) -> pd.DataFrame:
    """The sales pack of every runner priced on its race's now board (module docstring)."""
    k = int(checkpoint)
    c = _readable(captures, k)
    now = _now(c, k)
    if now.empty:
        return _empty(SALES_COLUMNS)
    out = now[["race_id", "horse_id", "horse_no", "checkpoint"]].copy()
    with np.errstate(divide="ignore", invalid="ignore"):
        for name, pool in (("ln_win_pool", "win_pool_yen"), ("ln_place_pool", "place_pool_yen")):
            values = now[pool].to_numpy(dtype=float) if pool in now else np.full(len(now), np.nan)
            out[name] = np.log(np.where(values > 0, values, np.nan))
    if "win_pool_yen" not in now:
        out[list(SALES_COLUMNS[2:])] = np.nan
    else:
        for name in ("win_pool_growth_t11", "win_pool_growth_t6"):
            since = _since(c, k, SINCE_COLUMNS[name])
            out[name] = _pool_growth(now, c, since, "win_pool_yen")["growth"]
        recent = _pool_growth(now, c, _earliest_in(c, float(LATE_WINDOW_MIN)), "win_pool_yen")
        out["win_pool_growth_5"] = recent["growth"].to_numpy()
        p_now, p_base = now["win_pool_yen"].to_numpy(float), recent["win_pool_yen"].to_numpy(float)
        new = p_now - p_base
        stake = p_now * _shares(now) - p_base * np.exp(recent["ln_s"].to_numpy(dtype=float))
        with np.errstate(divide="ignore", invalid="ignore"):
            out["new_money_share_5"] = np.where(new > 0, stake / new, np.nan)
    out = out.sort_values(["race_id", "horse_no"], kind="stable").reset_index(drop=True)
    return out.loc[:, ["race_id", "horse_id", "horse_no", "checkpoint", *SALES_COLUMNS]]


def timing_features(
    captures: pd.DataFrame, *, checkpoint: int, races: pd.DataFrame | None = None
) -> pd.DataFrame:
    """The timing pack's board columns of every runner priced on its race's now board; `races`
    (race_id, post_utc, race_no; the spine's) gives the post hour and card position."""
    k = int(checkpoint)
    c = _readable(captures, k)
    now = _now(c, k)
    if now.empty:
        return _empty(TIMING_COLUMNS)
    out = now[["race_id", "horse_id", "horse_no", "checkpoint"]].copy()
    race = out["race_id"]
    for name, column in _POOL_AGES.items():
        if column not in c:
            out[name] = np.nan
            continue
        carried = c.loc[np.isfinite(c[column].to_numpy(dtype=float))]
        out[name] = 0.0 - race.map(carried.groupby("race_id", sort=False)["t"].max()).to_numpy(
            float
        )
    # a Win update: a capture on which some runner's price differs from its previous capture's
    s = c.sort_values(["race_id", "horse_no", "t"], kind="stable")
    prev = s.groupby(["race_id", "horse_no"], sort=False)["win_odds"].shift()
    moved = np.isfinite(prev) & np.isfinite(s["win_odds"]) & (s["win_odds"] != prev)
    changes = s.loc[moved, ["race_id", "t"]].drop_duplicates()
    out["minutes_since_win_update"] = 0.0 - race.map(
        changes.groupby("race_id", sort=False)["t"].max()
    ).to_numpy(float)
    if k <= 6:
        span = changes.loc[(changes["t"] > k - 11 + _EPS) & (changes["t"] <= k - 6 + _EPS)]
        counted = race.map(span.groupby("race_id", sort=False).size()).fillna(0.0)
        out["win_updates_t11_t6"] = counted.to_numpy(dtype=float)
    else:
        out["win_updates_t11_t6"] = np.nan
    if races is not None and len(races):
        info = _plain(races.loc[:, ["race_id", "post_utc", "race_no"]]).drop_duplicates("race_id")
        post = pd.to_datetime(info["post_utc"], utc=True).dt.tz_convert("Asia/Tokyo")
        info = info.assign(post_hour=post.dt.hour + post.dt.minute / 60.0)
        info = info.set_index("race_id")
        out["post_hour"] = race.map(info["post_hour"]).to_numpy(dtype=float)
        out["card_position"] = race.map(pd.to_numeric(info["race_no"])).to_numpy(dtype=float)
    else:
        out["post_hour"] = np.nan
        out["card_position"] = np.nan
    out = out.sort_values(["race_id", "horse_no"], kind="stable").reset_index(drop=True)
    return out.loc[:, ["race_id", "horse_id", "horse_no", "checkpoint", *TIMING_COLUMNS]]
