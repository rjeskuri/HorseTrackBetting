"""Tickets #1066 and #1162: the race-day cap in the research policies that bet, here
`research/mining.py`'s confirmation Win bets. #1227 archives the other policies #1066 capped
(watch_confirm, plans_run, hedge_run) with their cases; the contract below still names them as
#1066 wrote it.

#1162 (the owner, 2026-12-05, amending D19): research scoring has no race-day cap; a family frozen
at a cap keeps it. Contract pinned here (day_cap_support.py, beside test_day_cap.py):

- A family's cap is its frozen spec body's ``research_day_cap_yen``: a body frozen by the default
  path records betting.yaml's (committed null: no cap); one frozen with whole yen is capped at
  them; one without the key was frozen before #1162, passes the run's frozen check as built then
  and is capped at 30,000 yen. The run reads the frozen body: betting.yaml changed after the freeze
  moves no family.
- The protocol-2 families are outside this (#1148 scores them): their bodies and runs are as
  before #1162, whatever ``research_day_cap_yen`` says (the run in test_eval_protocol_v2.py).
- A capped policy's tickets are capped per race day over every venue before they are settled or
  written to a ledger: in the day's order of decision time (the race's post time less the
  checkpoint's k minutes), then venue and race number, then the higher ratio and the lower horse
  number, the tickets are kept while the day's stake stays within the cap. An uncapped policy
  keeps them all.
- The harness frames (watch_confirm's and mining's: one row per race x horse x checkpoint) carry
  the spine's ``post_utc`` (tz-aware UTC), ``venue``, ``race_no`` and ``horse_no``; plans_run's
  races carry the post time on their boards (``RaceBoard.post_utc``).
- The scored figures are the kept bets': n_bets, the return per 100 yen and its bounds, the
  record's ``return_per_100`` metric and so the leaderboard row, the ledger's bets.
- The uncapped figure stays a descriptive one, and each variant reports where the cap bound:
  ``return_per_100_uncapped`` (None or NaN without a bet), ``cap_days_bound`` (the race days
  where a ticket was dropped; 0 without a cap) and ``cap_tickets_dropped``, as columns of the
  run's table (watch_confirm's ``WatchResult.table``, mining's ``Confirmation.table``) or keys of
  the run's row dicts (plans_run's ``StudyResult.rows``), and on each variant's record, in its
  params or as a metric of that name.
- Every record of a run carries ``params["day_cap"]``, the cap used (None without one).

The existing synthetic worlds never reach 300 bets on a day. Each test here adds one heavy race
day of two (watch_confirm, mining) or four (plans_run) venues whose posts interleave, so the day's
decision order is neither the venue order nor the race-id order. Every value is synthetic (D21).
"""

from __future__ import annotations  # noqa: I001 (the support modules sort as third-party)

import contextlib
import math
from dataclasses import dataclass
from datetime import date, datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import mining_confirm_support as C
import mining_discovery_support as D
from day_cap_support import KEY, legacy_body, research_config
from horsetrack.core import paths
from horsetrack.core.eval import holdout as holdout_module
from horsetrack.core.eval.registry import Registry

UTC = timezone.utc
CAP_YEN = 30000
STAKE = 100.0
HEAVY_DAY = date(2020, 5, 10)  # 2020-Q2: a scored fold of both synthetic worlds
HEAVY_VENUES = {"HA": "06", "HB": "09"}  # meeting tag -> venue code; "09" posts first
MINING_HEAVY_RACES = 70  # mining: ten runners a race, so fewer races reach the cap
BASE_VENUE = "05"
DESCRIPTIVE = ("return_per_100_uncapped", "cap_days_bound", "cap_tickets_dropped")
MOVED = 5000  # a research cap written into betting.yaml after a family was frozen


def _forbid_holdout(mp: pytest.MonkeyPatch) -> None:
    def never(*args, **kwargs):
        raise AssertionError("LockedHoldout.open was called")

    mp.setattr(holdout_module.LockedHoldout, "open", never)


def new_registry(root: Path) -> Registry:
    path = root / "registry" / "japan.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    return Registry(path, holdout_log=root / "holdout.jsonl")


def members_dir(data_dir: Path) -> Path:
    return data_dir / "features" / "japan" / "members"


# --------------------------------------------------------------------------- how a family is frozen


@dataclass(frozen=True)
class Mode:
    """How a family was frozen and what its run must cap at."""

    name: str
    cap: int | None  # yen a race day; None: no cap
    frozen_under: int | None = None  # betting.yaml's research cap at the freeze, None: committed
    run_under: int | None = None  # ... at the run


def modes(own: int) -> list:
    """The default freeze (no cap), the same with betting.yaml capped afterwards, a body frozen
    before #1162 (30,000) and a family frozen at `own` yen."""
    table = (
        Mode("new", None),
        Mode("new-config-moved", None, run_under=MOVED),
        Mode("legacy", CAP_YEN, run_under=MOVED),
        Mode("frozen-with-a-cap", own, frozen_under=own),
    )
    return [pytest.param(m, id=m.name) for m in table]


def configured(root: Path, value: int | None):
    return contextlib.nullcontext() if value is None else research_config(root, value)


def freeze_body(registry: Registry, family: str, mode: Mode, root: Path, build, old=None):
    """Freeze `family` as `mode` says: `build()`'s body under the mode's betting.yaml, which it
    must record, or the body from before #1162 (`old(build())`, default `legacy_body`)."""
    with configured(root / f"freeze-{family}", mode.frozen_under):
        body = build()
        if mode.name == "legacy":
            body = (old or legacy_body)(body)
        else:
            assert KEY in body, f"a family frozen from now on records {KEY}"
            assert body[KEY] == mode.frozen_under, (mode.name, body[KEY])
        registry.freeze_family(family, body)


# --------------------------------------------------------------------------- the heavy day


def relabel(table: pd.DataFrame, tag: str) -> pd.DataFrame:
    """A one-day synthetic table's ids ("M000-<day>...") renamed to the meeting tag."""
    out = table.copy()
    for column in ("race_id", "horse_id", "meeting_id"):
        if column in out.columns:
            out[column] = out[column].astype(str).str.replace("M000-", f"{tag}-", regex=False)
    return out


def with_spine(frame: pd.DataFrame) -> pd.DataFrame:
    """The spine's venue, race_no, horse_no and post_utc on a synthetic harness frame. A base
    meeting is venue "05" with a post every 30 minutes; on the heavy day the two meetings post
    every 6 minutes, "09" at :00 and "06" three minutes later, so they interleave."""
    meeting = frame["meeting_id"].astype(str)
    tag = meeting.str.split("-").str[0]
    venue = tag.map(HEAVY_VENUES).fillna(BASE_VENUE)
    race_no = frame["race_id"].astype(str).str.rsplit("-R", n=1).str[1].astype(int) + 1
    horse_no = frame["horse_id"].astype(str).str.rsplit("-H", n=1).str[1].astype(int) + 1
    start = pd.to_datetime(
        [datetime(d.year, d.month, d.day, 0, 50, tzinfo=UTC) for d in frame["race_date"]],
        utc=True,
    )
    heavy = tag.isin(list(HEAVY_VENUES)).to_numpy()
    step = np.where(heavy, 6, 30)
    offset = np.where(venue.to_numpy() == "06", 3, 0)
    minutes = (race_no.to_numpy() - 1) * step + offset
    post = start + pd.to_timedelta(minutes, unit="min")
    return frame.assign(
        venue=venue.to_numpy(),
        race_no=race_no.to_numpy(dtype=np.int64),
        horse_no=horse_no.to_numpy(dtype=np.int64),
        post_utc=post,
    )


def own_cap(
    rows: pd.DataFrame, *, checkpoint: int, ratio: np.ndarray, bet: np.ndarray, cap: int | None
) -> np.ndarray:
    """The kept mask of the 100-yen tickets `bet` on `rows`, from first principles: per race day,
    in the order of post_utc - checkpoint minutes, venue, race_no, the higher ratio, the lower
    horse_no, while the day's stake stays within `cap` yen (None: every ticket)."""
    keyed = pd.DataFrame(
        {
            "day": [str(d) for d in rows["race_date"]],
            "decision": (
                pd.to_datetime(rows["post_utc"], utc=True) - pd.Timedelta(minutes=int(checkpoint))
            ).reset_index(drop=True),
            "venue": rows["venue"].astype(str).to_numpy(),
            "race_no": rows["race_no"].to_numpy(dtype=np.int64),
            "neg_ratio": -np.asarray(ratio, dtype=float),
            "horse_no": rows["horse_no"].to_numpy(dtype=np.int64),
            "at": np.arange(len(rows)),
        }
    )
    keyed = keyed.loc[np.asarray(bet, dtype=bool)]
    ordered = keyed.sort_values(["day", "decision", "venue", "race_no", "neg_ratio", "horse_no"])
    rank = ordered.groupby("day").cumcount().to_numpy()
    kept = np.zeros(len(rows), dtype=bool)
    kept[ordered["at"].to_numpy()] = True if cap is None else rank < cap // int(STAKE)
    return kept


def own_summary(rows: pd.DataFrame, bet: np.ndarray, kept: np.ndarray) -> dict:
    """Capped and uncapped figures of 100-yen Win bets `bet` (kept: `kept`) at win_dividend."""
    won = rows["won"].to_numpy(dtype=bool)
    dividend = np.nan_to_num(rows["win_dividend"].to_numpy(dtype=float))
    paid = np.where(won, dividend, 0.0)

    def per_100(mask: np.ndarray) -> float:
        n = int(mask.sum())
        return math.nan if n == 0 else 100.0 * float(paid[mask].sum()) / (100.0 * n)

    keep = bet & kept
    dropped = bet & ~kept
    days = {str(d) for d in np.asarray(rows["race_date"], dtype=object)[dropped]}
    return {
        "n_bets": int(keep.sum()),
        "return_per_100": per_100(keep),
        "return_per_100_uncapped": per_100(bet),
        "cap_days_bound": len(days),
        "cap_tickets_dropped": int(dropped.sum()),
        "paid": float(paid[keep].sum()),
    }


def record_field(record, name: str):
    """A descriptive figure of a record: its params entry, else the metric of that name."""
    if name in record.params:
        return record.params[name]
    for metric in record.metrics:
        if metric.metric == name:
            return metric.value
    raise AssertionError(f"{record.variant}: no {name} in its params or metrics")


def metric(record, name: str):
    found = [m for m in record.metrics if m.metric == name]
    return found[0] if found else None


def per_day_most(rows: pd.DataFrame, bet: np.ndarray) -> int:
    """The most tickets `bet` places on one race day."""
    if not bet.any():
        return 0
    return int(pd.Series(rows["race_date"].astype(str).to_numpy()[bet]).value_counts().max())


def same(a, b, rel: float = 1e-9) -> bool:
    if a is None or (isinstance(a, float) and math.isnan(a)):
        return b is None or (isinstance(b, float) and math.isnan(b))
    return (
        b is not None
        and not (isinstance(b, float) and math.isnan(b))
        and math.isclose(float(a), float(b), rel_tol=rel, abs_tol=1e-9)
    )


# --------------------------------------------------------------------------- mining


def mining_frame() -> pd.DataFrame:
    parts = [C.make_frame()]
    for tag, seed in (("HA", 20661), ("HB", 20662)):
        one = D.make_frame(
            seed=seed,
            days=[HEAVY_DAY],
            features=C.FEATURES,
            checkpoints=C.CHECKPOINTS,
            races_per_meeting=MINING_HEAVY_RACES,
        )
        parts.append(relabel(one, tag))
    return with_spine(pd.concat(parts, ignore_index=True))


@pytest.mark.parametrize("mode", modes(own=20_000))
def test_mining_confirmation_scores_at_its_frozen_cap(mode, tmp_path):
    from horsetrack.countries.japan.research import mining

    frame = mining_frame()
    spec = C.spec("japan-mining-1066-cap")
    registry = new_registry(tmp_path)
    data_dir = tmp_path / "data"
    family = f"{spec.family_id}-confirmation"
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv(paths.DATA_DIR_VAR, str(data_dir))
        _forbid_holdout(mp)
        discovery = mining.discover(
            C.early(frame), spec, registry=registry, out_dir=data_dir / "reports"
        )
        assert C.survivor_set(discovery) == C.SURVIVORS  # the premise: the planted features
        freeze_body(
            registry, family, mode, tmp_path,
            lambda: mining.confirmation_spec(spec, discovery, n_boot=40),
        )  # fmt: skip
        with configured(tmp_path / "cfg-run", mode.run_under):
            result = mining.confirm(
                frame, spec, discovery, registry=registry, out_dir=data_dir / "reports", n_boot=40
            )

    table = result.table
    for column in DESCRIPTIVE:
        assert column in table.columns, f"the confirmation table has no {column}"
    records = {
        (str(r.params["run"]), int(r.params["checkpoint"]), float(r.params["k"])): r
        for r in registry.records()
        if r.family_id == family
    }
    bound, unbound, heavy = 0, 0, 0
    for row in table.itertuples(index=False):
        if row.status != "scored":
            continue
        cp, k = int(row.checkpoint), float(row.k)
        preds = pd.read_parquet(members_dir(data_dir) / f"{row.member}.parquet")
        rows = C.at_checkpoint(frame, cp, preds)
        ratio = rows["p"].to_numpy(dtype=float) / np.exp(rows["ln_q_proj"].to_numpy(dtype=float))
        assert C.closest_ratio_gap(rows, k) > 1e-7, "premise: no ratio sits on k"
        bet = ratio >= k
        kept = own_cap(rows, checkpoint=cp, ratio=ratio, bet=bet, cap=mode.cap)
        want = own_summary(rows, bet, kept)
        heavy += per_day_most(rows, bet) > CAP_YEN // int(STAKE)
        key = (str(row.run), cp, k)
        if want["cap_tickets_dropped"]:
            bound += 1
            assert want["return_per_100"] != pytest.approx(want["return_per_100_uncapped"])
        elif want["n_bets"]:
            unbound += 1

        assert int(row.n_bets) == want["n_bets"], key
        assert same(row.return_per_100, want["return_per_100"]), key
        for name in DESCRIPTIVE:
            assert same(getattr(row, name), want[name]), (key, name)

        record = records[key]
        assert "day_cap" in record.params and record.params["day_cap"] == mode.cap, key
        if want["n_bets"]:
            got = metric(record, "return_per_100")
            assert got is not None and same(got.value, want["return_per_100"]), key
            assert got.lo <= got.value <= got.hi, key
            assert int(metric(record, "n_bets").value) == want["n_bets"], key
        for name in DESCRIPTIVE:
            assert same(record_field(record, name), want[name]), (key, name)
    assert heavy >= 1, "premise: the heavy day stakes past 30,000 yen at some k"
    if mode.cap is None:
        assert bound == 0
    else:
        assert bound >= 1 and unbound >= 1, "premise: the heavy day binds some ks and not others"
