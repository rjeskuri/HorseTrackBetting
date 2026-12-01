"""Synthetic races, members and reference maths for #812's tests (test_ensemble.py and the
ensemble pointer test in tests/countries/japan/models/test_v0_loader.py).

The frame is the mining harness's (`research/mining.py`'s CONFIRM_REQUIRED columns, no features):
one row per race x horse x checkpoint (T-11, T-6) with race_id, horse_id, race_date, meeting_id,
checkpoint, won, ln_q_final, ln_q_proj, win_dividend (per 100 yen, NaN when the horse lost),
era_pre_reform and starter (#1067: True, every runner of these worlds started). One meeting
every 28 days from 2014-06-08 (the first Sunday after the takeout reform, so every row is
post-reform, as the real members' rows are) to 2021-06-27, six races a meeting, 8 to 10 runners a
race.

With config/folds.yaml (quarters, expanding, min_train 22, a 1-week embargo) the walk-forward folds
of these days test 2020-Q1 to 2021-Q2, the first training on 2014-06-08 to 2019-12 (over 5.5
seasons, D9 met); `SCORED_FROM` is the first scored day.

Each race's winner is drawn from softmax(ln q_final + beta_board * z_board + beta_form * z_form):
two planted signals, one per member. The members are written in the harness's member format
(`models.stacking.join_members`'s long format: race_id, horse_id, member, logp, p, member_fold,
member_train_end), as the real exports are named: `board_flow_v1-t11.parquet` and
`board_flow_v1-t6.parquet` (#810's per-checkpoint files) and one `form_ae_v1.parquet` holding
`form_ae_v1-t11` and `form_ae_v1-t6` (#811's). A member's p at T-k is the softmax of its own
signal z (plus a little per-checkpoint noise), without the crowd, so a member whose planted beta
is 0 is pure noise to the stack and one with beta > 0 is worth about beta to it. Its provenance
is out of fold: `member_fold` the race's quarter, and `member_train_end` 30 days before that
quarter starts (before every race day of it, and before the train_end of any quarterly fold that
tests it).

`settle` and `mean_gain` are the tests' own settlement and log-loss gain (from
`core.eval.scoring`, not the code under test). Every value is made up (D21).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from horsetrack.core.eval import scoring

FAMILY = "japan-ensemble-c4-v1"
STACK = "stack_c4_v1"
BOARD, FORM = "board_flow_v1", "form_ae_v1"
MEMBERS = (BOARD, FORM)
CHECKPOINTS = (11, 6)
FIRST_DAY = date(2014, 6, 8)
LAST_DAY = date(2021, 6, 30)
SCORED_FROM = date(2020, 1, 1)
RACES_PER_MEETING = 6
EXPORT = ("race_id", "horse_id", "member", "logp", "p", "member_fold", "member_train_end")


def race_days(first: date = FIRST_DAY, last: date = LAST_DAY) -> list[date]:
    out, day = [], first
    while day <= last:
        out.append(day)
        day += timedelta(days=28)
    return out


def quarter_start(day: date) -> date:
    return date(day.year, 3 * ((day.month - 1) // 3) + 1, 1)


@dataclass(frozen=True)
class World:
    frame: pd.DataFrame  # one row per race x horse x checkpoint
    members: pd.DataFrame  # long, one row per race x horse x member name, with race_date


def make_world(
    *,
    seed: int,
    beta_board: float,
    beta_form: float,
    days: list[date] | None = None,
    races_per_meeting: int = RACES_PER_MEETING,
) -> World:
    rng = np.random.default_rng(seed)
    frames, members = [], []
    for m, day in enumerate(days or race_days()):
        meeting = f"M{m:03d}-{day.isoformat()}"
        q_start = quarter_start(day)
        train_end = pd.Timestamp(q_start - timedelta(days=30))
        for r in range(races_per_meeting):
            race = f"{meeting}-R{r:02d}"
            n = int(rng.integers(8, 11))
            logits = rng.normal(0.0, 1.0, n)
            ln_q = logits - np.log(np.exp(logits).sum())
            z_board = rng.normal(0.0, 1.0, n)
            z_form = rng.normal(0.0, 1.0, n)
            u = ln_q + beta_board * z_board + beta_form * z_form
            p_true = np.exp(u - u.max())
            p_true = p_true / p_true.sum()
            winner = int(rng.choice(n, p=p_true))
            won = np.arange(n) == winner
            dividend = np.where(won, np.floor(80.0 / np.exp(ln_q) / 10.0) * 10.0, np.nan)
            horses = [f"{race}-H{i:02d}" for i in range(n)]
            for cp in CHECKPOINTS:
                proj = ln_q + rng.normal(0.0, 0.15, n)
                proj = proj - np.log(np.exp(proj).sum())
                frames.append(
                    pd.DataFrame(
                        {
                            "race_id": [race] * n,
                            "horse_id": horses,
                            "race_date": [day] * n,
                            "meeting_id": [meeting] * n,
                            "checkpoint": np.full(n, cp, dtype=np.int64),
                            "won": won,
                            "ln_q_final": ln_q,
                            "ln_q_proj": proj,
                            "win_dividend": dividend,
                            "era_pre_reform": np.zeros(n, dtype=bool),
                            "starter": np.ones(n, dtype=bool),  # #1067: every runner started
                        }
                    )
                )
                for stem, z in ((BOARD, z_board), (FORM, z_form)):
                    v = z + rng.normal(0.0, 0.05, n)  # the member's own tilt, not the crowd
                    logp = v - v.max() - np.log(np.exp(v - v.max()).sum())
                    members.append(
                        pd.DataFrame(
                            {
                                "race_id": [race] * n,
                                "horse_id": horses,
                                "member": f"{stem}-t{cp}",
                                "logp": logp,
                                "p": np.exp(logp),
                                "member_fold": q_start.isoformat(),
                                "member_train_end": [train_end] * n,
                                "race_date": [day] * n,
                            }
                        )
                    )
    frame = pd.concat(frames, ignore_index=True)
    long = pd.concat(members, ignore_index=True)
    long["member_train_end"] = pd.to_datetime(long["member_train_end"]).astype("datetime64[ns]")
    return World(frame=frame, members=long)


def write_members(members: pd.DataFrame, folder: Path) -> list[Path]:
    """The members as the real exports are filed: board_flow_v1-t11/-t6 and one form_ae_v1."""
    folder.mkdir(parents=True, exist_ok=True)
    rows = members[list(EXPORT)]
    paths = []
    for cp in CHECKPOINTS:
        path = folder / f"{BOARD}-t{cp}.parquet"
        rows.loc[rows["member"] == f"{BOARD}-t{cp}"].reset_index(drop=True).to_parquet(
            path, index=False
        )
        paths.append(path)
    path = folder / f"{FORM}.parquet"
    rows.loc[rows["member"].str.startswith(f"{FORM}-")].reset_index(drop=True).to_parquet(
        path, index=False
    )
    paths.append(path)
    return paths


def read_export(members_dir: Path, name: str) -> pd.DataFrame:
    """Every row of member `name` in the parquet files under `members_dir`."""
    parts = []
    for path in sorted(members_dir.rglob("*.parquet")):
        table = pd.read_parquet(path)
        if "member" in table.columns:
            parts.append(table.loc[table["member"].astype(str) == name])
    if not parts:
        return pd.DataFrame(columns=list(EXPORT))
    return pd.concat(parts, ignore_index=True)


def at_checkpoint(frame: pd.DataFrame, checkpoint: int, preds: pd.DataFrame) -> pd.DataFrame:
    """The frame's rows at `checkpoint` that `preds` (race_id, horse_id, p) covers, with p."""
    rows = frame.loc[frame["checkpoint"].to_numpy() == checkpoint]
    rows = rows.assign(race_id=rows["race_id"].astype(str), horse_id=rows["horse_id"].astype(str))
    keyed = preds[["race_id", "horse_id", "p"]].astype({"race_id": str, "horse_id": str})
    return rows.merge(keyed, on=["race_id", "horse_id"], how="inner", validate="one_to_one")


def settle(rows: pd.DataFrame, k: float) -> tuple[int, float]:
    """Win 100 yen on every horse with p / exp(ln_q_proj) >= k at win_dividend: (bets, return
    per 100 yen, NaN without a bet)."""
    ratio = rows["p"].to_numpy(dtype=float) / np.exp(rows["ln_q_proj"].to_numpy(dtype=float))
    bet = ratio >= k
    n = int(bet.sum())
    if n == 0:
        return 0, math.nan
    won = rows["won"].to_numpy(dtype=bool) & bet
    returned = float(np.nansum(rows["win_dividend"].to_numpy(dtype=float)[won]))
    return n, 100.0 * returned / (100.0 * n)


def closest_ratio_gap(rows: pd.DataFrame, k: float) -> float:
    ratio = rows["p"].to_numpy(dtype=float) / np.exp(rows["ln_q_proj"].to_numpy(dtype=float))
    return float(np.min(np.abs(ratio - k)))


def mean_gain(rows: pd.DataFrame) -> float:
    """The mean per-race log-loss gain of p over the final price exp(ln_q_final) (D6)."""
    none = pd.Series(False, index=rows.index)
    race = rows["race_id"]
    member = scoring.per_race_log_loss(rows["p"].astype(float), rows["won"], race, none)
    final = scoring.per_race_log_loss(
        pd.Series(np.exp(rows["ln_q_final"].to_numpy(dtype=float)), index=rows.index),
        rows["won"],
        race,
        none,
    )
    return float(scoring.gain(member.per_race, final.per_race).per_race.mean())
