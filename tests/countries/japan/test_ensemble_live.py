"""The ensemble's member inputs live on race day (ticket #814; epic #790).

Contract pinned here, in the new module `horsetrack.countries.japan.board.ensemble_live` and one
new keyword of `board.shadow_feed.build_shadow`:

- `member_inputs_live(race_date, venue, race_no, *, now, checkpoint) -> pd.DataFrame`: one row per
  runner not scratched on the race's board at T-`checkpoint` (11 or 6), with `horse_no` (int),
  `checkpoint` (= checkpoint) and every column of `money_flow.FEATURE_COLUMNS` (the board member's)
  and `market_form.FEATURES` (the form member's). It reads only what could be known at `now`:
  - the board features are `money_flow.flow_features` on the race's capture panel built from the
    day's odds log (`odds_snapshots/jra/<date>/<VENUE>.jsonl.gz`, rows fetched by `now`, post
    times from the `<VENUE>.races.json` sidecar, pool totals from the `__pool__` rows) under the
    frame's kept-capture rule (`frame.checkpoints.kept_captures`: the eve's latest capture before
    00:00 JST, the first at or after 07:00 JST, the window from post - 60 min), so they equal the
    history features of the same captures;
  - the form features are `market_form.form_features` (prior `market_form_run.PRIOR`, as the
    frame's) of the race's runners on the day's card log (`<VENUE>.cards.jsonl.gz`, its latest
    `racecard_runners` row per horse fetched by `now`: horse_id, jockey_code, trainer_code,
    actual_wt_kg) over the jravan store's runs up to the day before (`market_form.load_runs`,
    from `market_form_run.RUNS_START`).
- `ensemble_p(inputs, fit, *, q_proj) -> dict[int, float]`: the stack's P(win) over the runners of
  `q_proj` ({horse: projected Win chance}), `fit` the live fit's JSON (`EnsembleEntry.fit`), the
  checkpoint the inputs' own; the maths in ensemble_live_fakes.py (the member fits'
  shape there). A horse of the inputs not in q_proj (scratched) has no key.
- `build_shadow(..., ensemble_inputs=None)`: `ensemble_inputs(race_id) -> DataFrame | None`, the
  race's member inputs (the server wraps `member_inputs_live`). When `models.ensemble` is set every
  race carries `p_ensemble` ({str(horse): p} over the runners on its board, summing to 1, or None)
  and `ensemble` {"fit": the fit's fit_id, "provisional", "members", "status"}: status None with a
  figure, a text without one (no inputs, a member input missing, no member fit). Display only
  (test_shadow_feed.py::test_p_ensemble_is_display_only).

Every row is synthetic under tmp_path (HORSETRACK_DATA_DIR); expected values come from the
history path (`flow_features`, `form_features`) on the same captures and card, or from
ensemble_live_fakes.reference_p, never from the code under test.
"""

# Ruff reads the module under test as third-party until it exists, then as first-party; the
# block is written in its final order and I001 is waived so lint passes before and after.
from __future__ import annotations  # noqa: I001

import dataclasses
import json
import math
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from horsetrack.core import paths
from horsetrack.core.eval.holdout import is_holdout_day
from horsetrack.core.store.build import arrow_schema
from horsetrack.countries.japan import odds_log
from horsetrack.countries.japan.board.ensemble_live import ensemble_p, member_inputs_live
from horsetrack.countries.japan.board.flags import FlagRules
from horsetrack.countries.japan.board.shadow_feed import build_shadow
from horsetrack.countries.japan.board.snapshot import BoardLag
from horsetrack.countries.japan.frame.checkpoints import kept_captures
from horsetrack.countries.japan.models.v0.loader import EnsembleEntry
from horsetrack.countries.japan.research import market_form_run
from horsetrack.countries.japan.research.market_form import FEATURES as FORM_COLUMNS
from horsetrack.countries.japan.research.market_form import form_features, load_runs
from horsetrack.countries.japan.research.money_flow import FEATURE_COLUMNS as BOARD_COLUMNS
from horsetrack.countries.japan.research.money_flow import PANEL_COLUMNS, flow_features

# isort: split
import ensemble_live_fakes as elf
from shadow_fakes import fake_models

UTC = timezone.utc
DAY = date(2026, 11, 21)
LAG = BoardLag(lag_s=30, post_close_min=2)
RULES = FlagRules(floor_max_odds=1.3, tail_min_odds=50.0, tail_rank=6, stale_s=40.0)
WIN, PLACE = "WIN", "PLACE"
SCR = "SCR"
TOL = dict(rel_tol=1e-4, abs_tol=1e-6)


def utc(h: int, m: int = 0, s: int = 0, day: date = DAY) -> datetime:
    return datetime(day.year, day.month, day.day, h, m, s, tzinfo=UTC)


# Post times (UTC; 12:00-12:04 in Tokyo). The feed is built at NOW: TOK 1 and KYO 1 are past T-6,
# TOK 2 past T-11 only.
POSTS = {("TOK", 1): utc(3, 0), ("TOK", 2): utc(3, 4), ("KYO", 1): utc(3, 2)}
NOW = utc(2, 57)
SCRATCHED = {("TOK", 1): 4}  # SCR from the 10:00 JST capture on
FIELD = {("TOK", 1): 10, ("TOK", 2): 8, ("KYO", 1): 9}

# Capture offsets before the post and their kind under the frame's rule (None: not kept).
# whole minutes: a logged page's clock is HH時MM分, and #1103 reads a page's stamp floored to the
# minute (the 9.5 of #814's version moved to 10)
WINDOW = (58, 52, 45, 38, 31, 27, 22, 17, 13, 11, 10, 7, 6, 4, 3)
OFFSETS: list[tuple[timedelta, str | None]] = [
    (timedelta(hours=18), None),  # an earlier evening capture: not the eve's latest
    (timedelta(hours=16), "eve"),  # 20:00 JST the evening before
    (timedelta(hours=9), None),  # 03:00 JST: after midnight, before 07:00
    (timedelta(hours=4, minutes=30), "morning"),  # 07:30 JST, the first at or after 07:00
    (timedelta(hours=4), None),  # a later morning capture
    (timedelta(hours=2), None),  # 10:00 JST: before the window opens
    *[(timedelta(minutes=m), "window") for m in WINDOW],
    (timedelta(minutes=1), None),  # post-close: fewer than post_close_min before the post
]
SCRATCH_FROM = timedelta(hours=2)


def race_id(venue: str, no: int) -> str:
    return f"jra:{DAY.isoformat()}:{venue}:{no:02d}"


def runners_of(key) -> list[int]:
    return [h for h in range(1, FIELD[key] + 1) if h != SCRATCHED.get(key)]


# ---------------------------------------------------------------- the synthetic captures


@dataclass
class Capture:
    stamp: datetime
    kind: str | None
    win: dict[int, float | None]  # None: SCR
    place: dict[int, tuple[float, float] | None]
    win_pool: float
    place_pool: float


@dataclass
class Day:
    captures: dict[tuple[str, int], list[Capture]] = field(default_factory=dict)
    horse_ids: dict[tuple[str, int], dict[int, str]] = field(default_factory=dict)
    cards: dict[str, list[dict]] = field(default_factory=dict)  # venue -> card rows written


def make_captures(key, seed: int) -> list[Capture]:
    rng = np.random.default_rng(seed)
    n, post = FIELD[key], POSTS[key]
    strength = rng.normal(0.0, 0.8, n)
    walk = np.zeros(n)
    out = []
    pool = 2.0e5 * rng.uniform(1.0, 1.5)
    for i, (before, kind) in enumerate(OFFSETS):
        walk = walk + rng.normal(0.0, 0.12, n)
        u = strength + walk
        q = np.exp(u) / np.exp(u).sum()
        stamp = post - before
        out_now = key in SCRATCHED and before <= SCRATCH_FROM
        win, place = {}, {}
        for h in range(1, n + 1):
            if out_now and h == SCRATCHED[key]:
                win[h] = place[h] = None
                continue
            odds = round(max(1.1, 0.8 / q[h - 1]), 1)
            lo = round(1.0 + (odds - 1.0) * 0.2, 1)
            win[h], place[h] = odds, (lo, round(lo * 1.6, 1))
        pool *= 1.0 + rng.uniform(0.08, 0.6)  # new money on every capture
        out.append(
            Capture(stamp, kind, win, place, round(pool), round(pool * rng.uniform(0.3, 0.5)))
        )
        assert i == len(out) - 1
    return out


def log_rows(rid: str, c: Capture) -> list[dict]:
    snap = c.stamp.isoformat()
    fetched = (c.stamp + timedelta(seconds=2)).isoformat()

    def row(pool: str, combination: str, odds, hi=None, status="10時00分現在", **extra) -> dict:
        out = {
            "snapshot_utc": snap,
            "fetched_utc": fetched,
            "race_id": rid,
            "pool": pool,
            "combination": combination,
            "odds": odds,
            "status_raw": status,
            "page_state": None,
            "source_update_utc": snap,  # the page clock is the stamp
        }
        if hi is not None:
            out["odds_hi"] = hi
        out.update(extra)
        return out

    rows = []
    for h, odds in c.win.items():
        rows.append(row(WIN, str(h), None, status=SCR) if odds is None else row(WIN, str(h), odds))
    for h, rng_ in c.place.items():
        rows.append(
            row(PLACE, str(h), None, status=SCR)
            if rng_ is None
            else row(PLACE, str(h), rng_[0], rng_[1])
        )
    rows.append(row(WIN, odds_log.POOL_TOTAL, None, status=None, investment=c.win_pool))
    rows.append(row(PLACE, odds_log.POOL_TOTAL, None, status=None, investment=c.place_pool))
    return rows


def log_path(venue: str) -> Path:
    return paths.odds_snapshot_path("jra", DAY.isoformat(), venue)


# ---------------------------------------------------------------- the card log

JOCKEYS = [f"01{n:03d}" for n in range(1, 9)]
TRAINERS = [f"02{n:03d}" for n in range(1, 6)]
WEIGHTS = {3: 55.0, 6: 54.0}  # apprentices; everyone else 57.0, the race's standard


def horse_trainer(horse: str) -> str:
    return TRAINERS[sum(map(ord, horse)) % len(TRAINERS)]


def card_jockeys(key) -> dict[int, str]:
    rng = np.random.default_rng(FIELD[key] * 7 + key[1])
    return {h: JOCKEYS[int(rng.integers(len(JOCKEYS)))] for h in range(1, FIELD[key] + 1)}


def card_rows(key, ids: dict[int, str], at: datetime, version: int) -> list[dict]:
    """Card capture `version` (1, 2, 3) of a race: 1 has other jockeys on horses 2 and 3 than 2
    has; 3, logged after every now, changes horse 5's jockey and horse 7's trainer."""
    rid = race_id(*key)
    jockeys, stamp = card_jockeys(key), at.isoformat()
    common = {
        "race_id": rid,
        "snapshot_utc": stamp,
        "fetched_utc": (at + timedelta(seconds=3)).isoformat(),
    }
    rows = [{**common, "table": "races", "race_no": key[1], "race_class": "C1", "surface": "turf"}]
    for h in range(1, FIELD[key] + 1):
        jockey, trainer = jockeys[h], horse_trainer(ids[h])
        if ids[h] == "TOK2-H8":
            trainer = TRAINERS[(TRAINERS.index(trainer) + 1) % len(TRAINERS)]  # a new trainer
        if version == 1 and h in (2, 3):
            jockey = JOCKEYS[(JOCKEYS.index(jockey) + 3) % len(JOCKEYS)]  # changed by version 2
        if version == 3 and h == 5:
            jockey = JOCKEYS[(JOCKEYS.index(jockey) + 5) % len(JOCKEYS)]
        if version == 3 and h == 7:
            trainer = TRAINERS[(TRAINERS.index(trainer) + 2) % len(TRAINERS)]
        rows.append(
            {
                **common,
                "table": "racecard_runners",
                "horse_no": h,
                "horse_id": ids[h],
                "horse_name": f"Horse {ids[h]}",
                "jockey_code": jockey,
                "trainer_code": trainer,
                "actual_wt_kg": WEIGHTS.get(h, 57.0),
            }
        )
    return rows


CARD_AT = {1: utc(21, 0, day=DAY - timedelta(days=1)), 2: utc(1, 30), 3: utc(3, 3, 30)}


def card_frame(key, version: int = 2, *, ids: dict[int, str]) -> pd.DataFrame:
    """The race's card as the history's form features read it: its starters (not scratched)."""
    rows = [r for r in card_rows(key, ids, CARD_AT[version], version) if r["table"] != "races"]
    keep = set(runners_of(key))
    return pd.DataFrame(
        [
            {
                "race_id": r["race_id"],
                "horse_id": r["horse_id"],
                "horse_no": r["horse_no"],
                "jockey_code": r["jockey_code"],
                "trainer_code": r["trainer_code"],
                "actual_wt_kg": r["actual_wt_kg"],
            }
            for r in rows
            if r["horse_no"] in keep
        ]
    )


# ---------------------------------------------------------------- the jravan store


def _store_row(schema: pa.Schema, **values) -> dict:
    row = dict.fromkeys(schema.names)
    row.update(values)
    return row


def write_store(ids: dict[tuple[str, int], dict[int, str]]) -> None:
    """Past runs of the card horses (and fillers) on weekly development days to the day before.
    TOK1-H9's only run is 450 days back with another jockey (its last run of any age); TOK1-H10
    debuts; TOK2-H8 has run for one trainer only and changes trainer today."""
    rng = np.random.default_rng(814)
    regulars = [h for key in (("TOK", 1), ("TOK", 2)) for h in ids[key].values()]
    regulars = [h for h in regulars if h not in ("TOK1-H9", "TOK1-H10")]
    fillers = [f"F{n:03d}" for n in range(40)]
    races, runners = [], []
    day = DAY - timedelta(days=490)
    days = []
    while day < DAY:
        if not is_holdout_day("japan", day):
            days.append(day)
        day += timedelta(days=7)
    assert days[-1] < DAY

    def add(day: date, no: int, field_: list[tuple[str, str]]) -> None:
        rid = f"jra:{day.isoformat()}:NAK:{no:02d}"
        races.append(
            dict(jurisdiction="jra", race_id=rid, race_date=day, venue="NAK", race_no=no,
                 race_class="C1", surface="turf", distance_m=1600, status="result")
        )  # fmt: skip
        odds = np.round(rng.uniform(1.8, 40.0, len(field_)), 1)
        winner = int(rng.integers(len(field_)))
        for i, (horse, jockey) in enumerate(field_):
            runners.append(
                dict(jurisdiction="jra", race_id=rid, race_date=day, venue="NAK", race_no=no,
                     horse_id=horse, horse_no=i + 1, jockey_code=jockey,
                     trainer_code=horse_trainer(horse), actual_wt_kg=57.0,
                     win_odds=float(odds[i]), finish_pos=1 if i == winner else i + 2,
                     is_scratched=False)
            )  # fmt: skip

    for day in days:
        for no in (1, 2, 3):
            horses = rng.choice(regulars + fillers, size=8, replace=False)
            add(day, no, [(str(h), JOCKEYS[int(rng.integers(len(JOCKEYS)))]) for h in horses])
    nine = card_jockeys(("TOK", 1))[9]
    other = JOCKEYS[(JOCKEYS.index(nine) + 1) % len(JOCKEYS)]
    old = DAY - timedelta(days=450)
    assert not is_holdout_day("japan", old)
    add(old, 9, [("TOK1-H9", other), ("F900", JOCKEYS[0]), ("F901", JOCKEYS[1])])

    root = paths.data_dir() / "processed" / "jravan"
    root.mkdir(parents=True, exist_ok=True)
    for name, rows in (("races", races), ("runners", runners)):
        schema = arrow_schema(name)
        table = pa.Table.from_pylist([_store_row(schema, **r) for r in rows], schema=schema)
        table = table.sort_by([("race_date", "ascending"), ("race_id", "ascending")])
        pq.write_table(table, root / f"{name}.parquet")


# ---------------------------------------------------------------- the day


@pytest.fixture(autouse=True)
def data_dir(tmp_path, monkeypatch) -> Path:
    d = (tmp_path / "data").resolve()
    d.mkdir()
    monkeypatch.setenv(paths.DATA_DIR_VAR, str(d))
    lag = paths.reports_dir() / "jravan-board-lag.json"
    lag.parent.mkdir(parents=True, exist_ok=True)
    lag.write_text(json.dumps({"lag_s": LAG.lag_s, "post_close_min": LAG.post_close_min}))
    return d


def setup_day() -> Day:
    day = Day()
    for venue in ("TOK", "KYO"):
        posts = {no: post for (v, no), post in POSTS.items() if v == venue}
        sidecar = log_path(venue).with_name(f"{venue}.races.json")
        odds_log.write_post_times(sidecar, posts, utc(0, 0) - timedelta(days=1))
    for seed, key in enumerate(sorted(POSTS), start=31):
        prefix = f"{key[0]}{key[1]}"
        day.horse_ids[key] = {h: f"{prefix}-H{h}" for h in range(1, FIELD[key] + 1)}
        day.captures[key] = make_captures(key, seed)
    # the logs, one gzip member per capture, in capture order across the venue's races
    for venue in ("TOK", "KYO"):
        members = sorted(
            (c.stamp, key) for key, caps in day.captures.items() if key[0] == venue for c in caps
        )
        for stamp, key in members:
            c = next(c for c in day.captures[key] if c.stamp == stamp)
            odds_log.append_capture(log_path(venue), log_rows(race_id(*key), c))
    # the card log: TOK only (KYO's card was never captured)
    cards = log_path("TOK").with_name("TOK.cards.jsonl.gz")
    for version in (1, 2, 3):
        rows = []
        for key in (("TOK", 1), ("TOK", 2)):
            rows += card_rows(key, day.horse_ids[key], CARD_AT[version], version)
        odds_log.append_capture(cards, rows)
    write_store(day.horse_ids)
    return day


# ---------------------------------------------------------------- the history path


def history_panel(day: Day, key, *, kept_only: bool = True) -> pd.DataFrame:
    """The race's capture panel as the frame builds it (`PANEL_COLUMNS`), from the same captures."""
    post, ids, rid = POSTS[key], day.horse_ids[key], race_id(*key)
    rows = []
    for c in day.captures[key]:
        if kept_only and c.kind is None:
            continue
        for h in range(1, FIELD[key] + 1):
            scr = c.win[h] is None
            rows.append(
                {
                    "race_id": rid,
                    "horse_no": h,
                    "stamp_utc": pd.Timestamp(c.stamp),
                    "horse_id": ids[h],
                    "kind": c.kind or "window",
                    "min_to_post": (post - c.stamp) / timedelta(minutes=1),
                    "win_odds": math.nan if scr else float(c.win[h]),
                    "place_lo": math.nan if scr else float(c.place[h][0]),
                    "scratched": scr,
                    "win_pool_yen": float(c.win_pool),
                    "place_pool_yen": float(c.place_pool),
                }
            )
    return pd.DataFrame(rows).loc[:, list(PANEL_COLUMNS)]


def history_board(day: Day, key, k: int, **kw) -> pd.DataFrame:
    return flow_features(history_panel(day, key, **kw), checkpoint=k).set_index("horse_no")


def history_form(day: Day, key, *, version: int = 2) -> pd.DataFrame:
    card = card_frame(key, version, ids=day.horse_ids[key])
    runs = load_runs(market_form_run.RUNS_START, DAY - timedelta(days=1))
    got = form_features(card, runs, race_date=DAY, prior=market_form_run.PRIOR)
    number = dict(zip(card["horse_id"], card["horse_no"], strict=True))
    return got.assign(horse_no=got["horse_id"].map(number)).set_index("horse_no")


def same(a: float, b: float) -> bool:
    a, b = float(a), float(b)
    if math.isnan(a) or math.isnan(b):
        return math.isnan(a) and math.isnan(b)
    return math.isclose(a, b, **TOL)


def frames_differ(a: pd.DataFrame, b: pd.DataFrame, columns) -> bool:
    return any(not same(a.at[h, c], b.at[h, c]) for h in a.index for c in columns)


def live(key, k: int, now: datetime | None = None) -> pd.DataFrame:
    now = POSTS[key] - timedelta(minutes=3) if now is None else now
    return member_inputs_live(DAY, key[0], key[1], now=now, checkpoint=k)


# ---------------------------------------------------------------- the feed


def entry(fit: dict) -> EnsembleEntry:
    return EnsembleEntry(members=tuple(fit["members"]), provisional=fit["provisional"], fit=fit)


def checkpoint_at(key, now: datetime) -> int:
    return 6 if now >= POSTS[key] - timedelta(minutes=6) else 11


def provider(now: datetime = NOW):
    def inputs(rid: str):
        _, _, venue, no = rid.split(":")
        key = (venue, int(no))
        return member_inputs_live(DAY, venue, int(no), now=now, checkpoint=checkpoint_at(key, now))

    return inputs


def feed(fit: dict | None, **options) -> dict[str, dict]:
    models = fake_models()
    if fit is not None:
        models = dataclasses.replace(models, ensemble=entry(fit))
    built = build_shadow(
        DAY, now=lambda: NOW, models=models, flag_rules=RULES, n_draws=8, seed=3, **options
    )
    return {r["race_id"]: r for r in built["races"]}


def check_figure(race: dict, key, fit: dict) -> None:
    where = race_id(*key)
    p = race.get("p_ensemble")
    assert isinstance(p, dict), (where, p)
    assert set(p) == {str(h) for h in runners_of(key)}, (where, sorted(p))
    values = np.array([p[h] for h in p], dtype=float)
    assert np.isfinite(values).all() and ((values > 0) & (values < 1)).all(), (where, p)
    assert math.isclose(math.fsum(values), 1.0, rel_tol=1e-9), (where, math.fsum(values))
    assert max(values) - min(values) > 1e-3, (where, p)  # not a flat 1/n
    head = race.get("ensemble")
    assert isinstance(head, dict), (where, head)
    assert head["status"] is None, (where, head)
    check_head(head, fit, where)


def check_head(head: dict, fit: dict, where) -> None:
    assert head["fit"] == fit["fit_id"], (where, head)
    assert head["provisional"] is fit["provisional"], (where, head)
    assert list(head["members"]) == list(fit["members"]), (where, head)


def check_status(race: dict, fit: dict, where) -> None:
    assert "p_ensemble" in race and race["p_ensemble"] is None, (where, race.get("p_ensemble"))
    head = race.get("ensemble")
    assert isinstance(head, dict), (where, head)
    assert isinstance(head["status"], str) and head["status"].strip(), (where, head)
    check_head(head, fit, where)


# ---------------------------------------------------------------- the fixture's premises


def _premises(day: Day) -> None:
    """The kept-capture rule, the card versions and the old run each change some feature."""
    for key in (("TOK", 1), ("TOK", 2)):
        post = POSTS[key]
        rows = [r for c in day.captures[key] for r in log_rows(race_id(*key), c)]
        frame = pd.DataFrame(
            {
                "race_id": [r["race_id"] for r in rows],
                "pool": [r["pool"] for r in rows],
                "combination": [r["combination"] for r in rows],
                "snapshot_utc": pd.to_datetime([r["snapshot_utc"] for r in rows], utc=True),
                "post_utc": pd.to_datetime([post] * len(rows), utc=True),
                "odds": [r["odds"] for r in rows],
                "odds_hi": [r.get("odds_hi") for r in rows],
                "investment": [r.get("investment") for r in rows],
                "status_raw": [r["status_raw"] for r in rows],
            }
        )
        kept = kept_captures(frame, lag=LAG)
        kinds = {
            pd.Timestamp(s): k for s, k in zip(kept["snapshot_utc"], kept["kind"], strict=True)
        }
        assert kinds == {pd.Timestamp(c.stamp): c.kind for c in day.captures[key] if c.kind}, key
        for k in (11, 6):
            assert frames_differ(
                history_board(day, key, k),
                history_board(day, key, k, kept_only=False),
                BOARD_COLUMNS,
            ), (key, k)
        assert frames_differ(
            history_form(day, key), history_form(day, key, version=1), FORM_COLUMNS
        )
        assert frames_differ(
            history_form(day, key), history_form(day, key, version=3), FORM_COLUMNS
        )
    tok1, tok2 = history_form(day, ("TOK", 1)), history_form(day, ("TOK", 2))
    assert tok1.at[9, "jockey_changed"] == 1.0  # its last run, 450 days back, had another jockey
    assert tok2.at[8, "new_trainer"] == 1.0
    assert tok1["jockey_ae_90"].nunique() > 2 and tok2["trainer_ae_90"].nunique() > 1


# ---------------------------------------------------------------- tests


def test_live_features_equal_the_history_features_on_the_same_board():
    day = setup_day()
    _premises(day)

    for key in (("TOK", 1), ("TOK", 2)):
        form = history_form(day, key)
        for k in (11, 6):
            got = live(key, k)
            where = (key, k)
            assert isinstance(got, pd.DataFrame), where
            missing = [c for c in ("horse_no", "checkpoint", *BOARD_COLUMNS, *FORM_COLUMNS)
                       if c not in got.columns]  # fmt: skip
            assert not missing, (where, missing)
            assert sorted(got["horse_no"].astype(int)) == runners_of(key), where
            assert set(got["checkpoint"].astype(int)) == {k}, where
            got = got.assign(horse_no=got["horse_no"].astype(int)).set_index("horse_no")
            board = history_board(day, key, k)
            assert sorted(board.index) == runners_of(key), where
            for h in runners_of(key):
                for c in BOARD_COLUMNS:
                    assert same(got.at[h, c], board.at[h, c]), (
                        where,
                        h,
                        c,
                        got.at[h, c],
                        board.at[h, c],
                    )
                for c in FORM_COLUMNS:
                    assert same(got.at[h, c], form.at[h, c]), (
                        where,
                        h,
                        c,
                        got.at[h, c],
                        form.at[h, c],
                    )


CASES = [  # (seed, quadratic, era segment, checkpoint, runners)
    (1, False, True, 11, 8),
    (2, True, True, 6, 12),
    (3, False, False, 6, 5),
    (4, True, False, 11, 16),
    (5, True, True, 11, 18),
    (6, False, True, 6, 2),
]


def test_p_ensemble_sums_to_one_over_the_board_runners():
    # ensemble_p against the reference maths, over fits, checkpoints and fields
    for seed, quadratic, era, k, n in CASES:
        fit = elf.live_fit(seed, quadratic=quadratic, era=era)
        horses = list(range(1, n + 1))
        inputs = elf.synthetic_inputs(horses, k, seed=seed + 40)
        rng = np.random.default_rng(seed)
        q_proj = {h: float(v) for h, v in zip(horses, rng.dirichlet(np.ones(n)) * 0.8, strict=True)}
        got = ensemble_p(inputs, fit, q_proj=q_proj)
        want = elf.reference_p(inputs, fit, q_proj)
        where = (seed, quadratic, era, k, n)
        assert set(got) == set(horses) and all(isinstance(h, int) for h in got), (where, got)
        values = np.array([got[h] for h in horses], dtype=float)
        assert np.isfinite(values).all() and ((values > 0) & (values < 1)).all(), where
        assert math.isclose(math.fsum(values), 1.0, rel_tol=1e-9), where
        for h in horses:
            assert math.isclose(got[h], want[h], rel_tol=1e-7, abs_tol=1e-12), (where, h)
        # each dimension moves the answer: the checkpoint's fit, the crowd, the inputs
        other = inputs.assign(checkpoint=17 - k)
        assert max(abs(elf.reference_p(other, fit, q_proj)[h] - want[h]) for h in horses) > 1e-4
        moved = ensemble_p(other, fit, q_proj=q_proj)
        for h in horses:
            assert math.isclose(moved[h], elf.reference_p(other, fit, q_proj)[h], rel_tol=1e-7), (
                where
            )
        flat = dict.fromkeys(horses, 1.0)
        flat_want = elf.reference_p(inputs, fit, flat)
        flat_got = ensemble_p(inputs, fit, q_proj=flat)
        for h in horses:
            assert math.isclose(flat_got[h], flat_want[h], rel_tol=1e-7), (where, "flat q", h)

    # the feed: over the runners on each race's board, from the live inputs
    setup_day()
    fit = elf.live_fit(7)
    races = feed(fit, ensemble_inputs=provider())
    for key in (("TOK", 1), ("TOK", 2)):
        check_figure(races[race_id(*key)], key, fit)


def test_a_race_without_a_card_log_has_status_and_no_figure():
    setup_day()
    fit = elf.live_fit(8)
    kyo, tok1, tok2 = race_id("KYO", 1), race_id("TOK", 1), race_id("TOK", 2)

    races = feed(fit, ensemble_inputs=provider())

    assert set(races) == {kyo, tok1, tok2}
    check_status(races[kyo], fit, "no card log")
    check_figure(races[tok1], ("TOK", 1), fit)  # the fixture: the other races have figures
    check_figure(races[tok2], ("TOK", 2), fit)

    # no inputs at all, and today's live fit (every member fit null): a status everywhere
    for label, fit_, options in (
        ("no inputs", fit, {}),
        ("no member fit", elf.live_fit(8, member_fits=False), {"ensemble_inputs": provider()}),
    ):
        got = feed(fit_, **options)
        for rid in (kyo, tok1, tok2):
            check_status(got[rid], fit_, (label, rid))


def test_a_scratched_runner_has_no_key():
    day = setup_day()
    key, out = ("TOK", 1), SCRATCHED[("TOK", 1)]

    # the live inputs have no row for it
    for k in (11, 6):
        got = live(key, k)
        assert out not in set(got["horse_no"].astype(int)), k
        assert sorted(got["horse_no"].astype(int)) == runners_of(key), k

    # ensemble_p over the board's runners: inputs naming the scratched horse give it no key
    fit = elf.live_fit(9)
    inputs = elf.synthetic_inputs(range(1, FIELD[key] + 1), 6, seed=99)
    q_proj = {h: 1.0 / day.captures[key][-2].win[h] for h in runners_of(key)}
    got = ensemble_p(inputs, fit, q_proj=q_proj)
    want = elf.reference_p(inputs, fit, q_proj)
    assert out not in got and set(got) == set(runners_of(key)), sorted(got)
    assert math.isclose(math.fsum(got.values()), 1.0, rel_tol=1e-9)
    for h in runners_of(key):
        assert math.isclose(got[h], want[h], rel_tol=1e-7), h

    # the feed
    races = feed(fit, ensemble_inputs=provider())
    race = races[race_id(*key)]
    assert str(out) not in (race["p_ensemble"] or {}), race["p_ensemble"]
    check_figure(race, key, fit)


# --------------------------------------------------------------------------- flat only (#1051)

FLAT_ONLY = "ensemble: flat only"


def rewrite_cards(surfaces: dict[tuple[str, int], str]) -> None:
    """TOK's card log again, every card capture of a race naming that race's surface on its
    `races` row (the card log is where the feed reads a race's surface)."""
    cards = log_path("TOK").with_name("TOK.cards.jsonl.gz")
    cards.unlink()
    ids = {key: {h: f"{key[0]}{key[1]}-H{h}" for h in range(1, FIELD[key] + 1)} for key in surfaces}
    for version in (1, 2, 3):
        rows = []
        for key, surface in surfaces.items():
            for row in card_rows(key, ids[key], CARD_AT[version], version):
                rows.append({**row, "surface": surface} if row["table"] == "races" else row)
        odds_log.append_capture(cards, rows)


def test_jump_races_get_no_p_ensemble():
    """Owner 2026-12-01, "get jumps out of the ensemble": a race whose card surface is a jump has
    no p_ensemble on the feed and the status "ensemble: flat only", though its inputs and the live
    fit would give it a figure; the fit's head (fit id, provisional, members) is still there. A
    race on turf or dirt in the same build is exactly as without the rule, whichever race number
    the jump is, and a race with no card log keeps its own status (the rule is the surface's)."""
    setup_day()
    fit = elf.live_fit(11)
    tok1, tok2, kyo = (("TOK", 1), ("TOK", 2), ("KYO", 1))
    base = feed(fit, ensemble_inputs=provider())
    check_figure(base[race_id(*tok1)], tok1, fit)  # premises: with no jump both have figures
    check_figure(base[race_id(*tok2)], tok2, fit)
    assert base[race_id(*tok1)]["p_ensemble"] != base[race_id(*tok2)]["p_ensemble"]

    for surfaces, jump, flat in (
        ({tok1: "dirt", tok2: "jump"}, tok2, tok1),
        ({tok1: "jump", tok2: "turf"}, tok1, tok2),
    ):
        rewrite_cards(surfaces)
        races = feed(fit, ensemble_inputs=provider())
        where = (surfaces, jump)
        gone = races[race_id(*jump)]
        assert "p_ensemble" in gone and gone["p_ensemble"] is None, (where, gone.get("p_ensemble"))
        assert gone["ensemble"]["status"] == FLAT_ONLY, (where, gone["ensemble"])
        check_head(gone["ensemble"], fit, where)
        kept = races[race_id(*flat)]
        check_figure(kept, flat, fit)
        assert kept["p_ensemble"] == base[race_id(*flat)]["p_ensemble"], where
        assert kept["ensemble"] == base[race_id(*flat)]["ensemble"], where
        # KYO has no card log: its status is the no-inputs one, not flat-only
        assert races[race_id(*kyo)]["ensemble"] == base[race_id(*kyo)]["ensemble"], where
        assert races[race_id(*kyo)]["ensemble"]["status"] != FLAT_ONLY, where
