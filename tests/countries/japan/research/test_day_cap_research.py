"""Tickets #1066 and #1162: the race-day cap in the research policies that bet:
`research/watch_confirm.py` (its placebo too), `research/mining.py`'s confirmation Win bets,
`research/plans_run.py` and, in test_hedge_run.py, `research/hedge_run.py`.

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
import itertools
import math
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import ensemble_support as S
import mining_confirm_support as C
import mining_discovery_support as D
import plans_run_support as P
import watch_confirm_support as W
from day_cap_support import KEY, legacy_body, legacy_placebo_body, research_config
from horsetrack.core import paths
from horsetrack.core.eval import holdout as holdout_module
from horsetrack.core.eval.registry import Registry
from horsetrack.countries.japan.research import ensemble as E
from horsetrack.countries.japan.research.leaderboard_backfill import legacy_rows

UTC = timezone.utc
CAP_YEN = 30000
STAKE = 100.0
HEAVY_DAY = date(2020, 5, 10)  # 2020-Q2: a scored fold of both synthetic worlds
HEAVY_VENUES = {"HA": "06", "HB": "09"}  # meeting tag -> venue code; "09" posts first
HEAVY_RACES = 90  # watch_confirm: a race a meeting every 6 minutes
MINING_HEAVY_RACES = 70  # mining: ten runners a race, so fewer races reach the cap
WATCH_K_GRID = (1.0, 1.25, 2.0, 3.0)  # the heavy day binds the low ks only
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


# --------------------------------------------------------------------------- watch_confirm


def watch_world() -> S.World:
    base = W.make_world(seed=1066, late=False)
    frames, members = [base.frame], [base.members]
    for tag, seed in (("HA", 10661), ("HB", 10662)):
        one = S.make_world(
            seed=seed,
            beta_board=1.2,
            beta_form=0.6,
            days=[HEAVY_DAY],
            races_per_meeting=HEAVY_RACES,
        )
        frames.append(relabel(one.frame, tag))
        members.append(relabel(one.members, tag))
    frame = with_spine(pd.concat(frames, ignore_index=True))
    return S.World(frame=frame, members=pd.concat(members, ignore_index=True))


def own_watch_spec(wc):
    return wc.watch_spec(
        stack=E.ensemble_spec(**{**E.V2, "members": (S.BOARD, S.FORM)}),
        points=((1.0, False),),
        k_grid=WATCH_K_GRID,
        n_min=10,
        watch_k=(1.05,),
        move_c=(0.0,),
        n_boot=30,
        seed=1066,
    )


@pytest.mark.parametrize("mode", modes(own=20_000))
def test_watch_confirm_scores_at_its_frozen_cap(mode, tmp_path):
    from horsetrack.countries.japan.research import watch_confirm as wc

    world = watch_world()
    data_dir = tmp_path / "data"
    files = S.write_members(world.members, tmp_path / "inputs")
    registry = new_registry(tmp_path)
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv(paths.DATA_DIR_VAR, str(data_dir))
        _forbid_holdout(mp)
        with configured(tmp_path / "cfg-freeze", mode.frozen_under):
            spec = own_watch_spec(wc)
            body = wc.family_spec(spec)
            placebo = wc.placebo_family_spec(spec)
            if mode.name == "legacy":
                registry.freeze_family(spec.family_id, legacy_body(body))
                registry.freeze_family(placebo["family_id"], legacy_placebo_body(placebo, body))
            else:
                for frozen in (body, placebo):
                    assert KEY in frozen, f"a family frozen from now on records {KEY}"
                    assert frozen[KEY] == mode.frozen_under, (mode.name, frozen[KEY])
                wc.freeze(registry, spec)  # the default freeze paths
                wc.freeze_placebo(registry, spec)
        with configured(tmp_path / "cfg-run", mode.run_under):
            spec = own_watch_spec(wc)  # built again, as the command builds it at the run
            result = wc.run(
                files, frame=world.frame, spec=spec, registry=registry,
                out_dir=data_dir / "reports",
            )  # fmt: skip
            placebo_result = wc.run_placebo(
                files, frame=world.frame, spec=spec, registry=registry,
                out_dir=data_dir / "reports",
            )  # fmt: skip

    records = [r for r in registry.records() if r.family_id == spec.family_id]
    scored = [r for r in records if r.status == "scored"]
    assert scored
    for r in scored:
        assert "day_cap" in r.params and r.params["day_cap"] == mode.cap, r.variant
    table = result.table.set_index("variant")
    for column in DESCRIPTIVE:
        assert column in table.columns, f"the run's table has no {column}"
    board = {row.option_id: row for row in legacy_rows(registry) if row.family_id == spec.family_id}
    ledger = pd.read_parquet(result.ledger)
    options = ledger["option_id"].astype(str).to_numpy()

    bound, unbound, heavy = 0, 0, 0
    for r in (r for r in scored if r.params.get("rule") == "fixed_k"):
        cp, k = int(r.params["checkpoint"]), float(r.params["k"])
        export = S.read_export(members_dir(data_dir), str(r.params["member"]))
        rows = S.at_checkpoint(world.frame, cp, export)
        ratio = W.ratio(rows)
        assert S.closest_ratio_gap(rows, k) > 1e-9, "premise: no ratio sits on k"
        bet = ratio >= k
        kept = own_cap(rows, checkpoint=cp, ratio=ratio, bet=bet, cap=mode.cap)
        want = own_summary(rows, bet, kept)
        heavy += per_day_most(rows, bet) > CAP_YEN // int(STAKE)
        if want["cap_tickets_dropped"]:
            bound += 1
            assert want["return_per_100"] != pytest.approx(want["return_per_100_uncapped"])
        elif want["n_bets"]:
            unbound += 1

        n = metric(r, "n_bets")
        assert n is not None and int(n.value) == want["n_bets"], r.variant
        if want["n_bets"]:
            got = metric(r, "return_per_100")
            assert got is not None and same(got.value, want["return_per_100"]), r.variant
            assert got.lo <= got.value <= got.hi, r.variant
            assert same(board[f"{r.family_id}/{r.variant}"].return_per_100, want["return_per_100"])
            assert board[f"{r.family_id}/{r.variant}"].n == want["n_bets"], r.variant
        for name in DESCRIPTIVE:
            assert same(record_field(r, name), want[name]), (r.variant, name)
            assert same(table.at[r.variant, name], want[name]), (r.variant, name)
        assert int(table.at[r.variant, "n_bets"]) == want["n_bets"], r.variant

        sub = ledger.loc[options == f"{r.family_id}/{r.variant}"]
        assert len(sub) == want["n_bets"], r.variant
        assert float(sub["paid"].sum()) == pytest.approx(want["paid"]), r.variant
    assert heavy >= 2, "premise: the heavy day stakes past 30,000 yen at some ks"
    if mode.cap is None:
        assert bound == 0
    else:
        assert bound >= 2 and unbound >= 1, "premise: the heavy day binds some ks and not others"

    # a T-6 rule without a model (every runner whose share rose) is capped on the same day:
    # its bets are each day's first cap / 100 at most, whichever of a race's runners the cut keeps
    move = next(r for r in scored if r.params.get("rule") == "crowd_move")
    point = next(r for r in scored if r.params.get("rule") == "fixed_k")
    member = str(point.params["member"]).replace("-t11", "-t{}").replace("-t6", "-t{}")
    at = {
        cp: S.at_checkpoint(
            world.frame, cp, S.read_export(members_dir(data_dir), member.format(cp))
        )
        for cp in (11, 6)
    }
    both = at[11].merge(
        at[6][["race_id", "horse_id", "ln_q_proj"]], on=["race_id", "horse_id"], suffixes=("", "_6")
    )
    rose = (both["ln_q_proj_6"] - both["ln_q_proj"]).to_numpy() > float(move.params["c"])
    per_day = pd.Series(rose).groupby(both["race_date"].astype(str).to_numpy()).sum()
    assert per_day.max() > 300, "premise: the crowd's move bets past 30,000 yen on the heavy day"
    limit = len(rose) if mode.cap is None else mode.cap // int(STAKE)
    capped = int(np.minimum(per_day.to_numpy(), limit).sum())
    assert int(metric(move, "n_bets").value) == capped
    assert int(record_field(move, "cap_tickets_dropped")) == int(rose.sum()) - capped
    assert int(record_field(move, "cap_days_bound")) == int((per_day > limit).sum())

    # #1064's placebo family, a family of its own with the same rule for its cap
    fakes = [r for r in registry.records() if r.family_id == placebo["family_id"]]
    assert fakes and all(r.status == "scored" for r in fakes)
    bets = pd.read_parquet(placebo_result.ledger)
    most = bets.groupby([bets["option_id"].astype(str), bets["race_date"].astype(str)]).size()
    dropped = 0
    for r in fakes:
        assert "day_cap" in r.params and r.params["day_cap"] == mode.cap, r.variant
        dropped += int(record_field(r, "cap_tickets_dropped"))
        n = int(metric(r, "n_bets").value)
        assert len(bets.loc[bets["option_id"].astype(str) == f"{r.family_id}/{r.variant}"]) == n
    if mode.cap is None:
        assert dropped == 0
        assert most.max() > CAP_YEN // int(STAKE), "premise: a placebo day stakes past 30,000"
    else:
        assert dropped > 0 and most.max() == mode.cap // int(STAKE)


@pytest.mark.parametrize("flat", [False, True], ids=["all-races", "flat"])
def test_a_protocol_2_watch_body_takes_no_research_cap(flat, tmp_path):
    from horsetrack.countries.japan.research import watch_confirm as wc

    def bodies() -> tuple[dict, dict]:
        spec = wc.flat_watch_spec(protocol=2) if flat else wc.watch_spec(protocol=2)
        return wc.family_spec(spec), wc.placebo_family_spec(spec)

    committed = bodies()
    for body in committed:
        assert KEY not in body, body["family_id"]
        assert body["day_cap_yen"] == CAP_YEN, body["family_id"]  # betting.yaml's day_cap_yen
    for value in (MOVED, 45_000):
        with research_config(tmp_path / f"research-{value}", value):
            assert bodies() == committed, value


def test_a_protocol_2_watch_run_refuses_a_day_cap_it_was_not_frozen_with(tmp_path, monkeypatch):
    from horsetrack.countries.japan.research import watch_confirm as wc

    monkeypatch.setenv(paths.DATA_DIR_VAR, str(tmp_path / "data"))
    _forbid_holdout(monkeypatch)
    registry = new_registry(tmp_path)
    wc.freeze(registry, wc.watch_spec(protocol=2))
    with pytest.raises(wc.FamilyNotFrozen):
        wc.run(
            {}, frame=pd.DataFrame(), spec=wc.watch_spec(protocol=2, day_cap_yen=12_000),
            registry=registry, out_dir=tmp_path / "data" / "reports",
        )  # fmt: skip
    assert not list(registry.records())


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


# --------------------------------------------------------------------------- plans_run

# One designed field, every race the same boards (so every race buys the same tickets): the
# model's p and the Win odds of test_plans_run's settlement race, no scratch.
ODDS = {1: 6.2, 2: 9.5, 3: 12.0, 4: 2.8, 5: 15.0, 6: 30.0, 7: 7.4, 8: 25.0, 9: 48.0, 10: 60.0}
MODEL_P = {1: 0.15, 2: 0.12, 3: 0.06, 4: 0.30, 5: 0.03, 6: 0.046, 7: 0.22, 8: 0.02, 9: 0.044}
MODEL_P[10] = 0.01
BRACKETS = P.jra_draw(10)  # 7 and 8 share bracket 7, 9 and 10 bracket 8
# a "hit" race finishes 7-4-1, a "miss" race 10-8-5
HIT = [
    ("WIN", "7", 740.0, False),
    ("PLACE", "7", 210.0, False),
    ("PLACE", "4", 130.0, False),
    ("PLACE", "1", 190.0, False),
    ("QUINELLA", "4,7", 1250.0, False),
    ("BRACKET_QUINELLA", "4,7", 1180.0, False),
]
MISS = [
    ("WIN", "10", 6000.0, False),
    ("PLACE", "10", 1200.0, False),
    ("PLACE", "8", 600.0, False),
    ("PLACE", "5", 400.0, False),
    ("QUINELLA", "8,10", 20000.0, False),
    ("BRACKET_QUINELLA", "7,8", 9000.0, False),
]
BUSY_DAY, QUIET_DAY = date(2020, 2, 15), date(2020, 2, 22)  # 2020-Q1
PLAN_VENUES = ("HAN", "KYO", "NAK", "TOK")
RACES_PER_VENUE = 20
HIT_FROM_SLOT = 50  # on the busy day, the races posting 51st and later are hits


def plan_world() -> P.World:
    horses = tuple(sorted(ODDS))
    pairs = {c: 40.0 + 3 * c[0] + c[1] for c in itertools.combinations(horses, 2)}
    brackets = {}
    for a, b in itertools.combinations(horses, 2):
        key = tuple(sorted((BRACKETS[a], BRACKETS[b])))
        brackets[key] = 30.0 + 2 * key[0] + key[1]
    return P.World(
        horses=horses,
        brackets=dict(BRACKETS),
        win={ck: dict(ODDS) for ck in P.CHECKPOINTS},
        quinella={ck: dict(pairs) for ck in P.CHECKPOINTS},
        bracket={ck: dict(brackets) for ck in P.CHECKPOINTS},
        stack={ck: dict(MODEL_P) for ck in P.CHECKPOINTS},
        decoy={ck: dict(MODEL_P) for ck in P.CHECKPOINTS},
        finish=(7, 4, 1),
    )


def plan_card() -> list[tuple[str, date, str, datetime, bool]]:
    """(race_id, day, meeting_id, post, hit) in race-id order: the busy day's 80 races post in a
    shuffled order across the four venues, the quiet day's 10 races are misses."""
    slots = np.random.default_rng(1066).permutation(len(PLAN_VENUES) * RACES_PER_VENUE)
    card = []
    for i, (venue, no) in enumerate(itertools.product(PLAN_VENUES, range(1, RACES_PER_VENUE + 1))):
        slot = int(slots[i])
        post = datetime(2020, 2, 15, 0, 40, tzinfo=UTC) + timedelta(minutes=4 * slot)
        rid = f"jra:{BUSY_DAY.isoformat()}:{venue}:{no:02d}"
        card.append(
            (rid, BUSY_DAY, f"jra:{BUSY_DAY.isoformat()}:{venue}", post, slot >= HIT_FROM_SLOT)
        )
    for no in range(1, 11):
        post = datetime(2020, 2, 22, 1, 0, tzinfo=UTC) + timedelta(minutes=30 * no)
        rid = f"jra:{QUIET_DAY.isoformat()}:NAK:{no:02d}"
        card.append((rid, QUIET_DAY, f"jra:{QUIET_DAY.isoformat()}:NAK", post, False))
    return card


def plan_races(world: P.World, card) -> list:
    from horsetrack.countries.japan.research import predicted_final as pf

    races = []
    for rid, day, meeting, post, hit in card:
        races.append(
            pf.RaceInput(
                race_id=rid,
                race_date=day,
                meeting_id=meeting,
                race_class="MAIDEN",
                surface="turf",
                boards={ck: P.make_board(rid, post, ck, world, ck) for ck in P.CHECKPOINTS},
                final=P.make_board(rid, post, 0, world, 6, final=True),
                paid=P.paid_frame(rid, HIT if hit else MISS),
                brackets=dict(BRACKETS),
            )
        )
    return races


def plan_oof(card) -> pd.DataFrame:
    rows = [
        {
            "race_id": rid,
            "horse_id": f"{rid}-H{h:02d}",
            "horse_no": h,
            "member": f"{P.STACK}-t{ck}",
            "logp": math.log(p),
            "p": p,
            "member_fold": "2020-01-01",
            "member_train_end": pd.Timestamp("2019-12-02"),
        }
        for rid, *_ in card
        for ck in P.CHECKPOINTS
        for h, p in MODEL_P.items()
    ]
    frame = pd.DataFrame(rows)
    frame["horse_no"] = frame["horse_no"].astype("int64")
    frame["member_train_end"] = frame["member_train_end"].astype("datetime64[ns]")
    return frame


def hand_tickets() -> dict[tuple, set]:
    """The tickets every race buys under a few plans, from first principles: the cover is the
    model's top n by p, a Win upside every horse with p / q >= k (q the normalised 1 / odds)."""
    total = sum(1.0 / o for o in ODDS.values())
    q = {h: (1.0 / o) / total for h, o in ODDS.items()}
    upside = {h for h in MODEL_P if MODEL_P[h] / q[h] >= 1.1}
    assert upside == {2, 6, 7, 9}, "premise: the Win upside at k 1.1"
    assert min(abs(MODEL_P[h] / q[h] / 1.1 - 1.0) for h in MODEL_P) > 0.03
    ranked = sorted(MODEL_P, key=lambda h: -MODEL_P[h])
    top = {n: ranked[:n] for n in (1, 2, 4)}
    assert top[4] == [4, 7, 1, 2]
    return {
        ("WIN", 2, None): {(h,) for h in top[2]},  # 2 a race: 180 in all, never bound
        ("WIN", None, 1.1): {(h,) for h in upside},  # 4 a race: 320 on the busy day
        ("WIN", 1, 1.1): {(h,) for h in top[1]} | {(h,) for h in upside},  # 5 a race: 400
        ("PLACE", 2, None): {(h,) for h in top[2]},
        ("QUINELLA", 4, None): set(itertools.combinations(sorted(top[4]), 2)),  # 6: 480
        ("BRACKET_QUINELLA", 4, None): {
            tuple(sorted((BRACKETS[a], BRACKETS[b]))) for a, b in itertools.combinations(top[4], 2)
        },
    }


def hand_paid(pool: str, combo: tuple, hit: bool) -> float:
    text = ",".join(str(h) for h in sorted(combo))
    for p, c, dividend, _ in HIT if hit else MISS:
        if p == pool and c == text:
            return dividend
    return 0.0


@pytest.mark.parametrize("mode", modes(own=24_000))
def test_plans_run_scores_at_its_frozen_cap(mode, tmp_path, monkeypatch):
    from horsetrack.countries.japan.research import plans_run

    monkeypatch.setenv(P.DATA_VAR, str(tmp_path / "data"))
    _forbid_holdout(monkeypatch)
    world, card = plan_world(), plan_card()
    registry = P.temp_registry(tmp_path)
    freeze_body(registry, plans_run.FAMILY, mode, tmp_path, plans_run.family_spec)
    flat = P.make_nowcast(0.0, "synthetic-flat")  # mu = 0 everywhere: projected = observed
    fit = P.ordering_fit("2020Q1")
    handed: list[pd.DataFrame] = []
    with configured(tmp_path / "cfg-run", mode.run_under):
        result = plans_run.run_study(
            races=plan_races(world, card),
            oof_p=plan_oof(card),
            nowcast_for=lambda day: flat,
            ordering_for=lambda day: fit,
            registry=registry,
            out_dir=tmp_path / "data" / "reports",
            seed=P.SEED,
            n_boot=P.N_BOOT,
            ledger=handed.append,
        )
    rows = {
        (
            r["pool"],
            r["cover_n"],
            None if r["k"] is None else float(r["k"]),
            int(r["checkpoint_min"]),
        ): r
        for r in result.rows
        if not r["placebo"]
    }
    ledger = pd.concat(handed, ignore_index=True)
    records = {r.variant: r for r in registry.records() if r.family_id == plans_run.FAMILY}
    assert records
    for r in records.values():
        assert "day_cap" in r.params and r.params["day_cap"] == mode.cap, r.variant

    by_post = sorted(card, key=lambda race: (race[1], race[3]))  # each day by its posts
    limit = math.inf if mode.cap is None else mode.cap // int(STAKE)
    busy = sum(race[1] == BUSY_DAY for race in card)
    bound, heavy = 0, 0
    for (pool, cover_n, k), tickets in hand_tickets().items():
        per_race = len(tickets)
        heavy += per_race * busy > CAP_YEN // int(STAKE)
        kept_races, dropped, days_bound = [], 0, set()
        spent: dict[date, int] = {}
        for _, day, _, _, hit in by_post:
            if spent.get(day, 0) + per_race <= limit:
                spent[day] = spent.get(day, 0) + per_race
                kept_races.append(hit)
            else:  # the day is full: every later race of it is dropped whole
                assert spent.get(day, 0) == limit, "premise: cut on a race edge"
                dropped += per_race
                days_bound.add(day)
        each = {hit: sum(hand_paid(pool, c, hit) for c in tickets) for hit in (True, False)}
        all_hits = [race[4] for race in card]
        n_tickets = per_race * len(kept_races)
        returned = sum(each[h] for h in kept_races)
        uncapped = 100.0 * sum(each[h] for h in all_hits) / (100.0 * per_race * len(card))
        bound += dropped > 0
        for ck in P.CHECKPOINTS:
            row = rows[(pool, cover_n, k, ck)]
            where = (pool, cover_n, k, ck)
            assert row["n_tickets"] == n_tickets, where
            assert row["n_bets"] == len(kept_races), where
            assert row["staked_yen"] == pytest.approx(STAKE * n_tickets), where
            assert row["returned_yen"] == pytest.approx(returned), where
            assert row["return_per_100"] == pytest.approx(100.0 * returned / (STAKE * n_tickets))
            assert same(row["return_per_100_uncapped"], uncapped), where
            assert row["cap_tickets_dropped"] == dropped, where
            assert row["cap_days_bound"] == len(days_bound), where
            record = records[row["variant"]]
            assert same(metric(record, "return_per_100").value, row["return_per_100"]), where
            for name in DESCRIPTIVE:
                assert same(record_field(record, name), row[name]), (where, name)
            sub = ledger.loc[
                ledger["option_id"].astype(str) == f"{plans_run.FAMILY}/{row['variant']}"
            ]
            assert len(sub) == n_tickets, where
            assert float(sub["paid"].sum()) == pytest.approx(returned), where
            assert set(sub["race_date"].map(str)) <= {str(BUSY_DAY), str(QUIET_DAY)}
    assert heavy >= 3, "premise: several plans stake past 30,000 yen on the busy day"
    assert bound == 0 if mode.cap is None else bound >= 3, bound
