"""Ticket #816 (fix round): the plan family scored on history from the local store,
`horsetrack japan plans-run run`.

Contract pinned here, in ``horsetrack.countries.japan.research.plans_run``:

- ``race_inputs(day_file, *, lag) -> Iterator[predicted_final.RaceInput]``: #798's day-file reader
  (``predicted_final_inputs.race_inputs``: the boards named T-11 and T-6 under ``lag``, a holdout
  day never opened, the card, dividends and brackets from the day file's store) with the plan's
  pair pools read too: each checkpoint board carries the Quinella and bracket-quinella prices
  (``RaceBoard.quinella``, ``RaceBoard.bracket``) of the capture #798's rule picks, and its Win and
  Place prices, ``at_utc`` and ``capture_utc`` are the ones #798's reader gives.
- ``horsetrack japan plans-run run`` (no options needed): refuses (non-zero exit, no record of the
  family, no report) before ``FAMILY`` is frozen with ``family_spec()``. Once frozen it reads,
  under ``$HORSETRACK_DATA_DIR``:
  - the JRA-VAN day files (``processed/jravan/odds_timeseries/<day>.parquet``) from the first
    nowcast fold's test start, holdout days left out by name and never opened, through
    ``race_inputs`` under the lag file ``reports/jravan-board-lag.json``, with the store's
    ``races``, ``dividends`` and ``runners`` tables;
  - the per-fold nowcasts of ``predicted_final.V2_NOWCAST_VARIANT``
    (``models/japan/v0/folds/full-era/``, as ``nowcast_folds.load_folds`` reads them);
  - the per-fold ordering fits #797 wrote (``models/japan/v0/manifest-ordering_folds-<id>.json``,
    ``ordering.run_folds``' format): a race reads the fit of the fold whose test window holds its
    day, a failed fold scores no race, and the in-sample fit (``ordering-<id>.json`` behind
    ``current.json``, fitted on the race days themselves) is never read;
  - the stack's export (``features/japan/members/stack_c4_v1-t<k>.parquet``, ``ensemble.stack``'s
    format: race_id, horse_id, member, logp, p, member_fold, member_train_end, no horse_no), each
    row's horse_no that of the store's runner of the same race with the same horse_id
    (``processed/jravan/runners.parquet``; a horse_id recurs across races under other numbers);
  and scores them with ``run_study``: one record per variant x checkpoint (placebo twins
  included) in the japan registry, the pairings on them, every one a leaderboard row, and the
  private report written under the data directory.
- With the family frozen, a run whose input is missing (the stack's export, the ordering folds or
  the nowcast folds) exits non-zero and leaves at least one record of ``FAMILY``, every one
  failed, as #798's run records a run that breaks after it started.

Every price, dividend, fit and prediction is synthetic (D21): the races, boards and folds are
``plans_run_support``'s, written to disk here in the formats the store, #794/#795, #797 and #812
write. The expected totals are that module's first-principles reference (``P.RIGHT``,
``P.RIGHT_PAIRS``), never the module under test. The Japan holdout is never opened.
"""

from __future__ import annotations

import json
import math
from collections import defaultdict
from dataclasses import dataclass
from datetime import date, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import plans_run_support as P
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from typer.testing import CliRunner

from horsetrack.core import paths
from horsetrack.core.eval import holdout
from horsetrack.core.eval.holdout import is_holdout_day
from horsetrack.core.eval.registry import default_registry, is_licensed_record
from horsetrack.core.store.build import arrow_schema
from horsetrack.countries.japan.betting import plans
from horsetrack.countries.japan.betting.plans import PLAN_GRID
from horsetrack.countries.japan.board.snapshot import BoardLag
from horsetrack.countries.japan.logger.compact import SCHEMA
from horsetrack.countries.japan.models.v0.ordering import OrderingFit
from horsetrack.countries.japan.research import predicted_final as pf
from horsetrack.countries.japan.research import predicted_final_inputs as pfi
from horsetrack.countries.japan.research.leaderboard_backfill import legacy_rows

JST = timezone(timedelta(hours=9))
LAG = BoardLag(lag_s=75, post_close_min=2)
FINAL_MIN = -1.0  # the final capture, a minute after the post
STUDY_STAMPS = (13, 11, 9, 6, 3)  # T-11 and T-6 read the captures stamped 11 and 6 under LAG
# #1065: P.FAMILY (v1) is the historical path, named by `--no-flat-only`; the flag-less
# default is the flat-only family (test_plans_run.py)
RUN = ["japan", "plans-run", "run", "--no-flat-only"]
FREEZE = ["japan", "plans-run", "freeze", "--no-flat-only"]
IN_SAMPLE = "synthetic-ordering-in-sample"  # fitted on every day: never a race's ordering
STACK_FILES = "stack_c4_v1-t*.parquet"
N_RECORDS = 2 * len(PLAN_GRID) * len(P.CHECKPOINTS)  # every variant x checkpoint, placebo too


def plans_run():
    from horsetrack.countries.japan.research import plans_run as module

    return module


class Forbidden(AssertionError):
    pass


# --------------------------------------------------------------------------- synthetic disk

# Each race's horse_id: ten digits, larger horse numbers sorting first within a race, and three
# horses running in two races under other numbers, so neither the id's order nor the id alone
# gives a horse's number.
SHARED = {("A2", 7): ("A1", 3), ("C1", 2): ("B1", 9), ("B2", 4): ("A2", 10)}


def _horse_ids() -> dict[tuple[str, int], str]:
    out = {}
    for i, name in enumerate(P.CARD):
        for h in P.WORLDS[name].horses:
            out[(name, h)] = f"20{i:02d}{99 - h:03d}{i:03d}"
    for mine, theirs in SHARED.items():
        out[mine] = out[theirs]
    return out


HORSE_ID = _horse_ids()


def prices_at(name: str, m: float) -> tuple[dict, dict, dict]:
    """(Win, Quinella, bracket) prices of the race's capture stamped m minutes before the post:
    the world's own boards at 11 and 6, a price of its own at any other stamp."""
    w = P.WORLDS[name]
    if m in (11, 6):
        ck = int(m)
        return dict(w.win[ck]), dict(w.quinella[ck]), dict(w.bracket[ck])
    shift = 0.037 * (m + 20)
    return (
        {h: round(o + shift + 0.001 * h, 3) for h, o in w.win[6].items()},
        {c: round(o + 1.3 * shift, 3) for c, o in w.quinella[6].items()},
        {c: round(o + 1.7 * shift, 3) for c, o in w.bracket[6].items()},
    )


def place_of(win_odds: float) -> tuple[float, float]:
    lo = round(1.0 + (win_odds - 1.0) / 4.0, 3)
    return lo, round(lo * 1.5, 3)


def day_rows(name: str, stamps) -> list[dict]:
    """The race's JRA-VAN rows (`logger.compact.SCHEMA`): per capture a WIN and PLACE row per
    runner, a QUINELLA row per pair and a BRACKET_QUINELLA row per bracket pair; the capture at
    FINAL_MIN is the final one."""
    _, venue, no, _, _ = P.CARD[name]
    rid, post = P.race_id(name), P.post_of(name)
    rows = []
    for m in sorted({*stamps, FINAL_MIN}, reverse=True):
        win, quinella, bracket = prices_at(name, m)
        base = {
            "race_id": rid,
            "venue": venue,
            "race_no": no,
            "snapshot_utc": post - timedelta(minutes=m),
            "fetched_utc": None,
            "post_utc": post,
            "minutes_to_post": float(m),
            "odds_hi": None,
            "investment": None,
            "status_raw": None,
            "is_final_capture": m == FINAL_MIN,
            "dividend": None,
            "is_refund": None,
        }
        for h, o in win.items():
            lo, hi = place_of(o)
            rows.append(base | {"pool": "WIN", "combination": str(h), "odds": o})
            rows.append(base | {"pool": "PLACE", "combination": str(h), "odds": lo, "odds_hi": hi})
        for pool, prices in ((P.QUINELLA, quinella), (P.BRACKET, bracket)):
            for (a, b), o in prices.items():
                rows.append(base | {"pool": pool, "combination": f"{a},{b}", "odds": o})
    return rows


def _table(schema: pa.Schema, rows: list[dict]) -> pa.Table:
    n = len(rows)
    columns = [
        pa.array([r.get(f.name) for r in rows], f.type)
        if f.name in rows[0]
        else pa.nulls(n, f.type)
        for f in schema
    ]
    return pa.table(columns, schema=schema)


def write_store(names, stamps_of) -> dict[date, Path]:
    """The races' day files and the jravan store's races, dividends and runners tables; a holdout
    day's file is bytes no reader can open."""
    store = paths.processed_dir("jravan")
    (store / "odds_timeseries").mkdir(parents=True, exist_ok=True)
    by_day: dict[date, list[str]] = defaultdict(list)
    races, paid, runners = [], [], []
    for name in names:
        day, venue, no, n, _ = P.CARD[name]
        by_day[day].append(name)
        rid, w = P.race_id(name), P.WORLDS[name]
        races.append(
            {
                "jurisdiction": "jra",
                "race_id": rid,
                "meeting_id": P.meeting_id(name),
                "race_date": day,
                "venue": venue,
                "race_no": no,
                "season": str(day.year),
                "race_class": "MAIDEN",
                "surface": "turf",
                "post_time_local": P.post_of(name).astimezone(JST).isoformat(),
                "field_size": n,
                "status": "run",
            }
        )
        for pool, combination, dividend, refund in P.paid_rows(name):
            paid.append(
                {
                    "jurisdiction": "jra",
                    "race_id": rid,
                    "pool": pool,
                    "combination": combination,
                    "dividend": dividend,
                    "is_refund": refund,
                }
            )
        for h in w.horses:
            runners.append(
                {
                    "jurisdiction": "jra",
                    "race_id": rid,
                    "meeting_id": P.meeting_id(name),
                    "race_date": day,
                    "venue": venue,
                    "race_no": no,
                    "season": str(day.year),
                    "horse_id": HORSE_ID[(name, h)],
                    "horse_no": h,
                    "bracket": w.brackets[h],
                    "is_scratched": False,
                }
            )
    pq.write_table(_table(arrow_schema("races"), races), store / "races.parquet")
    pq.write_table(_table(arrow_schema("dividends"), paid), store / "dividends.parquet")
    pq.write_table(_table(arrow_schema("runners"), runners), store / "runners.parquet")
    files = {}
    for day, group in by_day.items():
        path = store / "odds_timeseries" / f"{day.isoformat()}.parquet"
        if is_holdout_day("japan", day):
            path.write_bytes(b"not a parquet file: a holdout day is never opened")
        else:
            rows = [r for name in group for r in day_rows(name, stamps_of(name))]
            pq.write_table(pa.Table.from_pylist(rows, schema=SCHEMA), path)
        files[day] = path
    return files


def models_dir() -> Path:
    return paths.data_dir() / "models" / "japan" / "v0"


def write_nowcast_folds() -> None:
    """#794/#795's per-fold nowcasts as `fit_folds` writes them: 2021Q1's fit failed."""
    folder = models_dir() / "folds" / pf.V2_NOWCAST_VARIANT
    folder.mkdir(parents=True, exist_ok=True)
    entries = []
    for fold, (start, end, train_end) in P.FOLD_WINDOWS.items():
        entry = {
            "fold": fold,
            "test_start": start.isoformat(),
            "test_end": end.isoformat(),
            "train_end": train_end.isoformat(),
            "days": [],
            "test_days": [],
            "fit_id": None,
            "fit_path": None,
            "status": "failed",
            "era_offsets": [],
        }
        if fold in P.FOLD_SIGN:
            model = P.make_nowcast(P.FOLD_SIGN[fold], P.nowcast_fit_id(fold))
            path = folder / f"nowcast-{model.fit_id}.json"
            path.write_text(model.to_json(), encoding="utf-8")
            entry.update(fit_id=model.fit_id, fit_path=str(path), status="scored")
        else:
            entry["error"] = "ValueError: synthetic fold without a fit"
        entries.append(entry)
    manifest = {"variant": pf.V2_NOWCAST_VARIANT, "family_id": "synthetic", "folds": entries}
    (folder / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")


def write_ordering_folds() -> None:
    """#797's per-fold ordering fits as `ordering.run_folds` writes them (2020Q3 failed), and the
    in-sample fit `run_fit` writes, behind current.json."""
    folder = models_dir()
    folder.mkdir(parents=True, exist_ok=True)
    run_id = "synthetic816"
    entries, oof = [], []
    for fold, (start, end, train_end) in P.FOLD_WINDOWS.items():
        entry = {
            "fold": start.isoformat(),
            "train_end": train_end.isoformat(),
            "test_start": start.isoformat(),
            "test_end": end.isoformat(),
        }
        if fold in P.LAMBDAS:
            fit = P.ordering_fit(fold)
            entry.update(status="scored", fit=json.loads(fit.to_json()), run_id=f"run-{fold}")
            for name, (day, *_) in P.CARD.items():
                if start <= day <= end:
                    oof.append((P.race_id(name), start.isoformat(), fit.fit_id, train_end))
        else:
            entry.update(status="failed", error="no clean race to fit on")
        entries.append(entry)
    oof_path = folder / f"ordering_folds_oof-{run_id}.parquet"
    manifest_path = folder / f"manifest-ordering_folds-{run_id}.json"
    schema = pa.schema(
        [
            ("race_id", pa.string()),
            ("fold", pa.string()),
            ("fit_id", pa.string()),
            ("train_end", pa.date32()),
        ]
    )
    columns = [pa.array([row[i] for row in oof], f.type) for i, f in enumerate(schema)]
    pq.write_table(pa.table(columns, schema=schema), oof_path)
    manifest = {
        "id": run_id,
        "family": "discounted_harville",
        "registry_family": "japan-v0-ordering-folds-v1",
        "n_folds": len(entries),
        "n_scored_folds": sum(e["status"] == "scored" for e in entries),
        "n_oof_races": len(oof),
        "folds": entries,
        "created_utc": "2026-11-29T12:00:00+00:00",
        "oof_path": str(oof_path),
        "manifest_path": str(manifest_path),
    }
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    # the in-sample fit: 2020Q4's discounts under its own id, so reading it for every race is
    # the shared-ordering reading the support module proves gives another table
    fit = OrderingFit("discounted_harville", P.LAMBDAS["2020Q4"], IN_SAMPLE, 9_000)
    (folder / f"ordering-{IN_SAMPLE}.json").write_text(fit.to_json(), encoding="utf-8")
    (folder / f"manifest-ordering-{IN_SAMPLE}.json").write_text(
        json.dumps({"fit_id": IN_SAMPLE, "family": fit.family, "lambdas": list(fit.lambdas)}),
        encoding="utf-8",
    )
    (folder / "current.json").write_text(
        json.dumps({"ordering": f"ordering-{IN_SAMPLE}.json"}), encoding="utf-8"
    )


def write_members() -> None:
    """The stack's export (#812's format: no horse_no) and another member's, one file per
    checkpoint each, rows in no particular order; the stack has no T-11 p for B2."""
    folder = paths.data_dir() / "features" / "japan" / "members"
    folder.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(816)
    for stem in (P.STACK, P.DECOY):
        for ck in P.CHECKPOINTS:
            rows = []
            for name, (day, *_) in P.CARD.items():
                if stem == P.STACK and (name, ck) in P.NO_STACK_P:
                    continue
                w = P.WORLDS[name]
                start = P.quarter_start(day)
                for h, p in (w.stack if stem == P.STACK else w.decoy)[ck].items():
                    rows.append(
                        {
                            "race_id": P.race_id(name),
                            "horse_id": HORSE_ID[(name, h)],
                            "member": f"{stem}-t{ck}",
                            "logp": math.log(p),
                            "p": float(p),
                            "member_fold": start.isoformat(),
                            "member_train_end": pd.Timestamp(start - timedelta(days=30)),
                        }
                    )
            frame = pd.DataFrame([rows[i] for i in rng.permutation(len(rows))])
            frame["member_train_end"] = frame["member_train_end"].astype("datetime64[ns]")
            frame.to_parquet(folder / f"{stem}-t{ck}.parquet", index=False)


def write_history() -> None:
    """Every input of the history run under the data directory set in the environment."""
    reports = paths.reports_dir()
    reports.mkdir(parents=True, exist_ok=True)
    lag = {"lag_s": LAG.lag_s, "post_close_min": LAG.post_close_min}
    (reports / "jravan-board-lag.json").write_text(json.dumps(lag), encoding="utf-8")
    write_store(tuple(P.CARD), lambda name: STUDY_STAMPS)
    write_nowcast_folds()
    write_ordering_folds()
    write_members()


def markdown_under(folder: Path) -> list[Path]:
    return sorted(folder.rglob("*.md"))


def invoke(args):
    from horsetrack.cli import app

    return CliRunner().invoke(app, args)


def why(result) -> str:
    return f"exit {result.exit_code}\n{result.output}\n{result.exception!r}"


# --------------------------------------------------------------------------- reference helpers


def rule_stamp(stamps, k: int, post_close_min: int) -> float | None:
    """#798's rule, written out: the latest stamp at or before post - k that is at least
    post_close_min before the post."""
    return min((s for s in stamps if s >= k and s >= post_close_min), default=None)


def ref_table_with(p_of) -> dict[tuple, tuple]:
    """P.ref_table's totals with the model p of each (race, checkpoint) given by `p_of`."""
    acc: dict[tuple, list] = {}
    for (name, ck), (nowcast, ordering, _) in P.reading().items():
        w = P.WORLDS[name]
        fit = P.ordering_fit(ordering)
        board = P.ref_board(name, ck, nowcast)
        p = p_of(name, ck)
        model = {
            pool: plans.model_chances(pool, p, fit, starters=len(w.horses), brackets=w.brackets)
            for pool in P.PLAN_POOLS
        }
        crowd = {pool: plans.crowd_chances(pool, board, fit) for pool in P.PLAN_POOLS}
        for spec in PLAN_GRID:
            got = plans.build_plan(
                spec, model=model, crowd=crowd, starters=w.horses, brackets=w.brackets
            )
            combos = () if got is None else [tuple(int(h) for h in c) for c in got.combinations]
            if not combos:
                continue
            staked, returned = P.ref_settle(P.paid_rows(name), spec.pool, combos)
            a = acc.setdefault(P.key_of(spec, ck), [0, 0, set(), 0.0, 0.0])
            a[0], a[1] = a[0] + 1, a[1] + len(combos)
            a[2].add(P.meeting_id(name))
            a[3], a[4] = a[3] + staked, a[4] + returned
    out = {}
    for spec in PLAN_GRID:
        for ck in P.CHECKPOINTS:
            a = acc.get(P.key_of(spec, ck), [0, 0, set(), 0.0, 0.0])
            out[P.key_of(spec, ck)] = (a[0], a[1], len(a[2]), a[3], a[4])
    return out


def k_of(value) -> float | None:
    return None if value is None else float(value)


def record_key(record) -> tuple:
    p = record.params
    return (p["pool"], p["cover_n"], k_of(p["k"]), int(p["checkpoint_min"]), bool(p["placebo"]))


def on_record(record) -> str:
    return json.dumps(
        {"c": record.components, "p": record.params, "b": record.data_builds, "n": record.notes},
        default=str,
        sort_keys=True,
    )


# --------------------------------------------------------------------------- the reader


def test_the_plan_reader_gives_each_checkpoint_board_its_quinella_and_bracket_prices(
    tmp_path, monkeypatch
):
    """B1 (9 runners) and B2 (10: brackets 7 and 8 doubled) share a day file; B2 has no capture
    stamped at T-11 or T-6, and every capture prices every pool its own way, so a board's stamp is
    read back from its prices."""
    monkeypatch.setenv(paths.DATA_DIR_VAR, str(tmp_path))
    stamps = {"B1": (14, 11, 9, 6, 4, 1.5), "B2": (12.5, 10, 7.5, 6.5, 2.5)}
    files = write_store(("B1", "B2"), stamps.__getitem__)
    path = files[P.CARD["B1"][0]]
    seen = 0
    for lag in (LAG, BoardLag(lag_s=150, post_close_min=2), BoardLag(lag_s=20, post_close_min=7)):
        got = {}
        for race in plans_run().race_inputs(path, lag=lag):
            assert isinstance(race, pf.RaceInput)
            assert race.race_id not in got, f"{race.race_id} is two races"
            got[race.race_id] = race
        theirs = {race.race_id: race for race in pfi.race_inputs(path, lag=lag)}
        assert set(got) == {P.race_id("B1"), P.race_id("B2")}, lag
        for name in ("B1", "B2"):
            race, base = got[P.race_id(name)], theirs[P.race_id(name)]
            assert dict(race.brackets) == P.WORLDS[name].brackets, name
            assert race.meeting_id == P.meeting_id(name)
            for k in P.CHECKPOINTS:
                want = rule_stamp(stamps[name], k, lag.post_close_min)
                win, quinella, bracket = prices_at(name, want)
                board = race.boards.get(k)
                assert board is not None, (name, k, lag)
                assert board.win == win, (name, k, lag, want)
                assert board.quinella == quinella, (name, k, lag, want)
                assert board.bracket == bracket, (name, k, lag, want)
                # #798's reading of the same board is unchanged by the pair pools
                mine = (board.win, board.place, board.at_utc, board.capture_utc)
                old = base.boards[k]
                assert mine == (old.win, old.place, old.at_utc, old.capture_utc), (name, k, lag)
                seen += 1
    assert seen == 3 * 2 * 2


# --------------------------------------------------------------------------- the history run


@dataclass
class History:
    data: Path
    before: object  # the run before the freeze
    before_records: list
    before_reports: list[Path]
    after: object  # the run once frozen
    records: list
    board: list  # the family's leaderboard rows
    reports: list[Path]
    opened: list


@pytest.fixture(scope="module")
def history(tmp_path_factory) -> History:
    root = tmp_path_factory.mktemp("plans-history").resolve()
    data = root / "data"
    data.mkdir()
    opened: list = []

    def no_open(*args, **kwargs):
        opened.append(args)
        raise Forbidden("LockedHoldout.open was called: the run reads development days only")

    with pytest.MonkeyPatch.context() as mp:
        mp.setenv(P.DATA_VAR, str(data))
        mp.setattr(holdout.LockedHoldout, "open", no_open)
        write_history()
        before = invoke(RUN)
        before_records = default_registry("japan").records(P.FAMILY)
        before_reports = markdown_under(data)
        frozen = invoke(FREEZE)
        assert frozen.exit_code == 0, why(frozen)
        after = invoke(RUN)
        registry = default_registry("japan")
        records = registry.records(P.FAMILY)
        board = [r for r in legacy_rows(registry) if r.family_id == P.FAMILY]
        reports = markdown_under(data)
    return History(
        data, before, before_records, before_reports, after, records, board, reports, opened
    )


def test_run_refuses_before_the_family_is_frozen(history):
    assert history.before.exit_code != 0, "the run went ahead before the family was frozen"
    assert history.before_records == [], "a record was appended before the freeze"
    assert history.before_reports == [], "a report was written before the freeze"
    # the same inputs, once frozen, run: the refusal was the freeze
    assert history.after.exit_code == 0, why(history.after)


def test_run_scores_each_race_on_its_folds_with_the_stack_p_by_horse_number(history):
    """Every plan x checkpoint is the reference where each race reads its own fold's nowcast and
    ordering and the stack's p of its own runners at that checkpoint (P.RIGHT). The support module
    proves a shared or swapped nowcast or ordering (the in-sample fit carries 2020Q4's discounts),
    the other checkpoint's p, another member's p and any unscored race each give another table;
    here, a p put on the horse numbers in horse_id order gives another table too."""
    assert history.after.exit_code == 0, why(history.after)

    def true_p(name, ck):
        return dict(P.WORLDS[name].stack[ck])

    def by_id_order(name, ck):
        horses = P.WORLDS[name].horses
        ranked = sorted(horses, key=lambda h: HORSE_ID[(name, h)])
        return {no: P.WORLDS[name].stack[ck][h] for no, h in zip(horses, ranked, strict=True)}

    assert P.same_table(ref_table_with(true_p), P.RIGHT), "the local reference is not P's"
    assert not P.same_table(ref_table_with(by_id_order), P.RIGHT)

    rows = {}
    plain = {r.option_id: r for r in history.board if not r.descriptive}
    for record in history.records:
        rows[record_key(record)] = plain[f"{P.FAMILY}/{record.variant}"]
    checked = 0
    for spec in PLAN_GRID:
        for ck in P.CHECKPOINTS:
            key = P.key_of(spec, ck)
            row = rows[(*key, False)]
            n_bets, _, n_meetings, staked, returned = P.RIGHT[key]
            if n_bets == 0:
                assert row.return_per_100 is None, (key, row.return_per_100)
                continue
            assert row.return_per_100 == pytest.approx(100.0 * returned / staked), key
            assert row.n == n_bets, (key, row.n, n_bets)
            assert row.n_meetings == n_meetings, (key, row.n_meetings, n_meetings)
            checked += 1
    assert checked >= 0.9 * len(P.RIGHT)

    for record in history.records:
        text = on_record(record)
        for fold in P.SCORED_FOLDS:
            assert P.nowcast_fit_id(fold) in text, f"{fold}'s nowcast is not on {record.variant}"
            assert P.ordering_fit_id(fold) in text, f"{fold}'s ordering is not on {record.variant}"
        assert IN_SAMPLE not in text, "the in-sample ordering fit was read"


def test_run_records_every_variant_pairing_and_placebo_as_rows(history):
    assert history.after.exit_code == 0, why(history.after)
    records = history.records
    keys = [record_key(r) for r in records]
    expected = {
        (*P.key_of(spec, ck), placebo)
        for spec in PLAN_GRID
        for ck in P.CHECKPOINTS
        for placebo in (False, True)
    }
    assert len(keys) == len(set(keys)) == N_RECORDS, "one record per variant x checkpoint"
    assert set(keys) == expected
    for r in records:
        assert r.ticket == P.TICKET
        assert r.params["selection"] == P.label(int(r.params["checkpoint_min"]))
        assert is_licensed_record(r), "built on JRA-VAN boards: licensed (D21)"
        assert r.holdout_open is None

    plain = {r.option_id: r for r in history.board if not r.descriptive}
    paired = {r.option_id: r for r in history.board if r.descriptive}
    assert {f"{P.FAMILY}/{r.variant}" for r in records} == set(plain), "a record is not a row"
    assert all(row.withheld for row in history.board), "every row is withheld (D21)"
    measured = 0
    for r in records:
        pool, n, k, ck, placebo = record_key(r)
        option = f"{P.FAMILY}/{r.variant}"
        pairs = [o for o in paired if o.startswith(option + "/")]
        if placebo or n is None or k is None:
            assert pairs == [], f"{option} is no pairing's variant"
            continue
        assert len(pairs) == 1, f"{option}: {len(pairs)} pairing rows"
        n_races, gain = P.RIGHT_PAIRS[(pool, n, k, ck)]
        got = paired[pairs[0]].return_per_100
        if gain is None:
            assert got is None, option
        else:
            assert got == pytest.approx(gain, abs=1e-9), (option, got, gain)
            measured += 1
    assert measured >= 20

    new = [p for p in history.reports if p not in history.before_reports]
    assert new, "no private report under the data directory"
    assert all(p.resolve().is_relative_to(history.data) for p in new)


def test_run_drops_holdout_days(history):
    """HELD is a holdout day inside folds with a nowcast and an ordering fit, with the stack's p,
    paying 99,990 yen on every combination; its day file is bytes no reader can open."""
    assert history.after.exit_code == 0, why(history.after)
    assert history.opened == [], "LockedHoldout.open was called"
    held = P.race_id("HELD")
    assert is_holdout_day("japan", P.CARD["HELD"][0])
    for r in history.records:
        text = on_record(r)
        assert held not in text
        assert P.nowcast_fit_id("2026Q4") not in text, "the holdout race was projected"
        assert P.ordering_fit_id("2026Q4") not in text, "the holdout race was ordered"
    for path in history.reports:
        assert held not in path.read_text(encoding="utf-8"), path


# --------------------------------------------------------------------------- failed runs


def _remove(pattern: str) -> int:
    found = list(paths.data_dir().glob(pattern))
    for path in found:
        path.unlink()
    return len(found)


MISSING = {
    "stack export": f"features/japan/members/{STACK_FILES}",
    "ordering folds": "models/japan/v0/*ordering_folds*",
    "nowcast folds": f"models/japan/v0/folds/{pf.V2_NOWCAST_VARIANT}/manifest.json",
}


@pytest.mark.parametrize("missing", list(MISSING))
def test_a_run_missing_an_input_records_a_failed_run(tmp_path, monkeypatch, missing):
    data = tmp_path / "data"
    data.mkdir()
    monkeypatch.setenv(P.DATA_VAR, str(data))
    write_history()
    assert _remove(MISSING[missing]) >= 1
    frozen = invoke(FREEZE)
    assert frozen.exit_code == 0, why(frozen)

    result = invoke(RUN)

    assert result.exit_code != 0, f"the run without its {missing} succeeded: {why(result)}"
    records = default_registry("japan").records(P.FAMILY)
    assert records, f"the run without its {missing} left no record"
    assert all(r.status == "failed" for r in records), sorted({r.status for r in records})
