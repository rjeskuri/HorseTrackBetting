"""Live T-11 and T-6 boards taken by their stamp, as the history checkpoints are (ticket #1103).

Contract pinned here (the coder implements what these tests call):

`horsetrack.countries.japan.board.snapshot.live_checkpoint_by_stamp(rows, race_id, *, post_utc, k,
now) -> RaceBoard | None`
- A logged row's stamp is its page clock, `source_update_utc`, floored to the minute (a clock of
  14:55:37 is the board stamped 14:55). The stamped board of T-k is the board stamped at
  floor(post - k min), the history checkpoint's definition (`history_checkpoint`: the board stamped
  at or before post - k).
- Only the race's rows fetched (`fetched_utc`) at or before `now` count. #1141 (one availability
  rule, `board.availability.board_available` at decision `now`, cutoff floor(post - k)): the T-k
  board is the latest board stamped at or before floor(post - k) whose WIN page has been fetched by
  `now`. Until the page stamped floor(post - k) is fetched that is the latest older board fetched,
  and a race whose stamped board never appears (the page went from the minute before straight to
  a later one) keeps the board of the minute before (or older); None only while no page stamped at
  or before floor(post - k) has been fetched.
- The board is that stamped board: per price the latest row by fetch time among the rows stamped
  at or before its stamp; a row stamped after floor(post - k) is never on the board, however long
  it has been fetched. Win, Place and the other fields read as on every other board.
- The board carries `stamp_utc` (aware UTC: the stamp of the board used, floor(post - k) when
  that page is in), `ready_utc` (aware UTC: the first fetch time of a WIN row with that stamp, the
  moment the decision can be made) and `age_s` (#1141: floor(post - k) less `stamp_utc`, in
  seconds); all `RaceBoard` fields defaulting to None so every existing board is unchanged.
- `live_checkpoint` (the page-clock rule the late-window studies read) is kept as it is: among the
  rows fetched by now, the latest whose unfloored page clock is at or before post - k.

`horsetrack.countries.japan.board.feed.build_board`: a line's `t11_odds` / `t6_odds` are its price
(the low figure of a ranged pool) on the race's T-11 / T-6 board as above, a row being
available at its `fetched_utc`, else its `snapshot_utc` (a row without a fetch time is HKTrack's,
captured at its snapshot): from the wall clock post - k, the board stamped floor(post - k) once
captured, an older board's price meanwhile or when it never appears (#1141), never a price
stamped after post - k. `t20_odds` and `tfinal_odds` keep
#819's page-clock rule (test_board_feed.py).

The DoD's replay: on a synthetic day logged both as JRA-VAN history rows (stamped, no fetch time,
read through `history_checkpoint` under a `BoardLag`) and as our own page logs (the same boards,
page clock = stamp, fetched 45 to 110 s after it, the finding's publication lag), the live T-11 and
T-6 boards carry the history boards' stamp minute and odds. The board available at the wall clock
post - k (what the live path read before) carries an older stamp.

Every row is synthetic and built here; HORSETRACK_DATA_DIR points at tmp_path. Expected prices come
from `prices()` at the stamp minute, never from the code under test.
"""

from __future__ import annotations

import socket
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone

import pytest

from horsetrack.core import paths
from horsetrack.countries.japan import odds_log
from horsetrack.countries.japan.board import snapshot

UTC = timezone.utc
JST = timezone(timedelta(hours=9))
DAY = date(2026, 11, 28)
WIN, PLACE = "WIN", "PLACE"
RUNNERS = (1, 2, 3, 4, 5, 6)
# publication lags (s after the stamp, the finding's 45-110 s), consecutive ones under 60 s apart
# so the pages are fetched in stamp order
LAGS = (79, 95, 110, 62, 45, 70, 88, 51)
FIRST_MIN, LAST_MIN = 15, 1  # stamps from post - 15 to post - 1, one a minute


# ---------------------------------------------------------------- the synthetic day


def jst(hh: int, mm: int, ss: int = 0) -> datetime:
    return datetime(DAY.year, DAY.month, DAY.day, hh, mm, ss, tzinfo=JST).astimezone(UTC)


def rid(venue: str, no: int) -> str:
    return f"jra:{DAY.isoformat()}:{venue}:{no:02d}"


def iso(t: datetime) -> str:
    return t.astimezone(UTC).isoformat()


def win_of(seed: int, stamp: datetime) -> dict[int, float]:
    """The Win board stamped `stamp`: every runner's price moves every minute (0.7 or -1.6)."""
    i = int(stamp.timestamp() // 60)
    return {h: round(1.5 + 1.7 * h + 0.1 * ((7 * i + 3 * h + seed) % 23), 1) for h in RUNNERS}


def place_of(seed: int, stamp: datetime) -> dict[int, tuple[float, float]]:
    out = {}
    for h, odds in win_of(seed, stamp).items():
        lo = round(1.0 + (odds - 1.0) * 0.25, 1)
        out[h] = (lo, round(lo * 1.6, 1))
    return out


@dataclass(frozen=True)
class Race:
    venue: str
    no: int
    post: datetime  # aware UTC, a whole minute
    seed: int
    clock_s: int = 0  # seconds the logged page clock shows past its stamp minute (floored away)
    skip: tuple[int, ...] = ()  # minutes before the post whose stamped board never appeared
    lag0: int = 0  # where the race starts in LAGS
    repeat: tuple[int, ...] = ()  # minutes before the post whose stamped page is fetched twice

    @property
    def race_id(self) -> str:
        return rid(self.venue, self.no)

    def stamp(self, k: int) -> datetime:
        return self.post - timedelta(minutes=k)

    def captures(self) -> list[tuple[datetime, datetime]]:
        """(stamp, fetched) of every logged page of the race, in fetch order."""
        out = []
        for i, m in enumerate(range(FIRST_MIN, LAST_MIN - 1, -1)):
            if m in self.skip:
                continue
            stamp = self.stamp(m)
            lag = max(LAGS[(i + self.lag0) % len(LAGS)], self.clock_s + 1)
            out.append((stamp, stamp + timedelta(seconds=lag)))
            if m in self.repeat:
                out.append((stamp, stamp + timedelta(seconds=lag + 15)))
        return sorted(out, key=lambda c: c[1])

    def ready(self, k: int) -> datetime | None:
        """When the board stamped post - k was first fetched; None when it never was."""
        fetched = [f for s, f in self.captures() if s == self.stamp(k)]
        return min(fetched) if fetched else None


def logged_rows(race: Race, stamp: datetime, fetched: datetime) -> list[dict]:
    """One logged page of the race (Win and Place on one page, as JRA prints them): the page's
    clock is the stamp plus the race's clock_s, the capture and the fetch at `fetched`."""
    clock = stamp + timedelta(seconds=race.clock_s)
    local = clock.astimezone(JST)

    def row(pool: str, h: int, odds: float, hi: float | None = None) -> dict:
        out = {
            "snapshot_utc": iso(fetched),
            "fetched_utc": iso(fetched),
            "race_id": race.race_id,
            "pool": pool,
            "combination": str(h),
            "odds": odds,
            "status_raw": f"{local.hour:02d}時{local.minute:02d}分現在",
            "page_state": None,
            "source_update_utc": iso(clock),
        }
        if hi is not None:
            out["odds_hi"] = hi
        return out

    rows = [row(WIN, h, o) for h, o in win_of(race.seed, stamp).items()]
    rows += [row(PLACE, h, lo, hi) for h, (lo, hi) in place_of(race.seed, stamp).items()]
    return rows


def history_rows(race: Race) -> list[dict]:
    """The same boards as JRA-VAN history rows: stamped, no fetch time, no page clock."""
    out = []
    for m in range(FIRST_MIN, LAST_MIN - 1, -1):
        if m in race.skip:
            continue
        stamp = race.stamp(m)
        base = {"race_id": race.race_id, "snapshot_utc": stamp, "fetched_utc": None,
                "post_utc": race.post, "status_raw": None, "source_update_utc": None}  # fmt: skip
        for h, o in win_of(race.seed, stamp).items():
            out.append({**base, "pool": WIN, "combination": str(h), "odds": o})
        for h, (lo, hi) in place_of(race.seed, stamp).items():
            out.append({**base, "pool": PLACE, "combination": str(h), "odds": lo, "odds_hi": hi})
    return out


def all_logged(races: list[Race]) -> list[dict]:
    rows = []
    for race in races:
        for stamp, fetched in race.captures():
            rows += logged_rows(race, stamp, fetched)
    return rows


def write_day(races: list[Race]) -> list[dict]:
    """Each venue's odds log (one gzip member per page, in fetch order across its races) and its
    post-time sidecar; returns every row written."""
    rows = []
    for venue in sorted({r.venue for r in races}):
        mine = [r for r in races if r.venue == venue]
        pages = sorted(
            ((fetched, stamp, race) for race in mine for stamp, fetched in race.captures()),
            key=lambda p: (p[0], p[2].no),
        )
        log = paths.odds_snapshot_path("jra", DAY.isoformat(), venue)
        for fetched, stamp, race in pages:
            page = logged_rows(race, stamp, fetched)
            odds_log.append_capture(log, page)
            rows += page
        posts = {r.no: r.post for r in mine}
        odds_log.write_post_times(
            log.with_name(f"{venue}.races.json"), posts, min(posts.values()) - timedelta(hours=3)
        )
    return rows


# Posts are whole minutes; each race has its own lags, prices and page-clock seconds.
RACES = [
    Race("TOK", 9, jst(14, 1), seed=1),
    Race("TOK", 10, jst(14, 36), seed=5, clock_s=37, lag0=3, repeat=(6, 11)),
    Race("KYO", 11, jst(15, 26), seed=11, clock_s=59, lag0=6),
    Race("HAN", 3, jst(11, 12), seed=17, lag0=1, repeat=(6,)),
]
# a race whose pages stamped post - 11 and post - 6 never appeared
SKIPPED = Race("NII", 7, jst(15, 1), seed=23, lag0=2, skip=(11, 6))


@pytest.fixture(autouse=True)
def data_dir(tmp_path, monkeypatch):
    d = tmp_path / "data"
    d.mkdir()
    monkeypatch.setenv(paths.DATA_DIR_VAR, str(d))
    return d


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    def refuse(*args, **kwargs):
        raise AssertionError("the live boards read the logs only: no network")

    monkeypatch.setattr(socket.socket, "connect", refuse)
    monkeypatch.setattr(socket, "create_connection", refuse)


# ---------------------------------------------------------------- reading the results


def by_stamp(rows, race: Race, k: int, now: datetime):
    return snapshot.live_checkpoint_by_stamp(rows, race.race_id, post_utc=race.post, k=k, now=now)


def feed_race(now: datetime, race: Race) -> dict:
    from horsetrack.countries.japan.board import feed

    board = feed.build_board(DAY, now=lambda: now)
    venues = [v for v in board["venues"] if v["venue"] == race.venue]
    assert len(venues) == 1, (race.venue, [v["venue"] for v in board["venues"]])
    found = [r for r in venues[0]["races"] if r["race_no"] == race.no]
    assert len(found) == 1, (race.race_id, [r["race_no"] for r in venues[0]["races"]])
    return found[0]


def feed_refs(race_feed: dict, field: str) -> dict[tuple[str, int], float | None]:
    """(pool, runner) -> the line's `field` over the race's Win and Place lines."""
    out = {}
    for pool in (WIN, PLACE):
        for line in race_feed["pools"][pool]["rows"]:
            out[(pool, int(line["combination"]))] = line[field]
    return out


def want_refs(race: Race, stamp: datetime) -> dict[tuple[str, int], float]:
    out = {(WIN, h): o for h, o in win_of(race.seed, stamp).items()}
    out.update({(PLACE, h): lo for h, (lo, _) in place_of(race.seed, stamp).items()})
    return out


def check_stamped(board, race: Race, k: int, where) -> None:
    """`board` is the race's board stamped post - k, ready at its first fetch."""
    stamp = race.stamp(k)
    assert board is not None, f"{where}: no T-{k} board once the page stamped {stamp} was fetched"
    assert board.race_id == race.race_id, where
    assert board.win == win_of(race.seed, stamp), (where, board.win, win_of(race.seed, stamp))
    assert board.place == place_of(race.seed, stamp), where
    assert board.stamp_utc == stamp, (where, board.stamp_utc, stamp)
    assert board.ready_utc == race.ready(k), (where, board.ready_utc, race.ready(k))
    assert board.age_s == pytest.approx(0.0), (where, board.age_s)  # #1141


def fetched_before(race: Race, k: int, now: datetime, caps=None) -> tuple[datetime, datetime]:
    """(stamp, first fetch) of the latest page stamped at or before post - k fetched by now."""
    caps = race.captures() if caps is None else caps
    seen = [(s, f) for s, f in caps if s <= race.stamp(k) and f <= now]
    assert seen, f"{race.race_id} T-{k} at {now}: premise, a page was fetched"
    stamp = max(s for s, _ in seen)
    return stamp, min(f for s, f in seen if s == stamp)


def check_older(board, race: Race, k: int, stamp: datetime, ready: datetime, where) -> None:
    """#1141: `board` is the race's older board stamped `stamp` (before post - k), its age the
    minutes between."""
    assert stamp < race.stamp(k), f"{where}: premise, an older board"
    assert board is not None, f"{where}: no T-{k} board though the page stamped {stamp} was fetched"
    assert board.race_id == race.race_id, where
    assert board.win == win_of(race.seed, stamp), (where, board.win, win_of(race.seed, stamp))
    assert board.place == place_of(race.seed, stamp), where
    assert board.stamp_utc == stamp, (where, board.stamp_utc, stamp)
    assert board.ready_utc == ready, (where, board.ready_utc, ready)
    age = (race.stamp(k) - stamp).total_seconds()
    assert board.age_s == pytest.approx(age), (where, board.age_s, age)


def _premises() -> None:
    for race in [*RACES, SKIPPED]:
        caps = race.captures()
        assert [f for _, f in caps] == sorted(f for _, f in caps), race  # fetched in stamp order
        for k in (11, 6):
            prev, nxt = race.stamp(k + 1), race.stamp(k - 1)
            # neighbouring stamps have other prices: a wrong minute cannot pass
            assert (
                win_of(race.seed, prev)
                != win_of(race.seed, race.stamp(k))
                != win_of(race.seed, nxt)
            ), (race, k)
            if race in RACES:
                ready = race.ready(k)
                assert ready is not None and timedelta(seconds=45) <= ready - race.stamp(k)
                assert ready - race.stamp(k) <= timedelta(seconds=110 + race.clock_s), (race, k)


_premises()


# ---------------------------------------------------------------- the stamped board


def test_live_t6_is_the_board_stamped_at_or_before_post_minus_6():
    """The live T-6 board is the board stamped post - 6 (page clock floored to the minute), from
    its first fetch on, never a board stamped later however long it has been fetched; the feed's
    t6_odds of every Win and Place line are its prices."""
    rows = write_day(RACES)
    for race in RACES:
        ready = race.ready(6)
        for now in (ready, ready + timedelta(seconds=1), race.post - timedelta(minutes=2),
                    race.post, race.post + timedelta(minutes=3)):  # fmt: skip
            where = f"{race.race_id} T-6 at {now.astimezone(JST):%H:%M:%S}"
            check_stamped(by_stamp(rows, race, 6, now), race, 6, where)
            # later stamps were fetched by then: they are not the T-6 board
            later = [s for s, f in race.captures() if s > race.stamp(6) and f <= now]
            assert later or now == ready or now == ready + timedelta(seconds=1), where
        for now in (ready, race.post - timedelta(minutes=2), race.post):
            got = feed_refs(feed_race(now, race), "t6_odds")
            assert got == want_refs(race, race.stamp(6)), (race.race_id, now, got)


def test_live_t11_is_the_board_stamped_at_or_before_post_minus_11():
    rows = write_day(RACES)
    for race in RACES:
        ready = race.ready(11)
        for now in (ready, race.post - timedelta(minutes=6), race.post):
            where = f"{race.race_id} T-11 at {now.astimezone(JST):%H:%M:%S}"
            check_stamped(by_stamp(rows, race, 11, now), race, 11, where)
            got = feed_refs(feed_race(now, race), "t11_odds")
            assert got == want_refs(race, race.stamp(11)), (where, got)


def test_the_page_clock_is_floored_to_the_minute():
    """A page clock of hh:mm:37 or hh:mm:59 is the board stamped hh:mm: on the stamped rule it is
    the T-k board, where the unfloored page-clock rule (`live_checkpoint`, kept for the
    late-window studies) still reads the minute before."""
    rows = write_day(RACES)
    for race in (r for r in RACES if r.clock_s):
        for k in (11, 6):
            check_stamped(by_stamp(rows, race, k, race.post), race, k, (race.race_id, k))
            old = snapshot.live_checkpoint(
                rows, race.race_id, post_utc=race.post, k=k, now=race.post
            )
            assert old is not None and old.win == win_of(race.seed, race.stamp(k + 1)), (
                race.race_id,
                k,
                "live_checkpoint must keep its page-clock rule",
            )


# ---------------------------------------------------------------- the board of the minute before


def test_until_the_stamped_board_is_fetched_the_t_k_board_is_the_latest_fetched_before_it():
    """#1141 (replacing #1103's no-fallback rule): from the wall clock post - k until the page
    stamped post - k is fetched, the T-k board is the latest page stamped before it that was
    fetched by now, with that page's stamp, first fetch and age; a race whose stamped page never
    appears keeps the board of the minute before, at any time, the post included. The feed's
    reference is that board's price."""
    rows = write_day([*RACES, SKIPPED])
    for race in RACES:
        for k, field in ((6, "t6_odds"), (11, "t11_odds")):
            ready = race.ready(k)
            for now in (race.stamp(k), race.stamp(k) + timedelta(seconds=30),
                        ready - timedelta(seconds=1)):  # fmt: skip
                where = f"{race.race_id} T-{k} at {now.astimezone(JST):%H:%M:%S}"
                stamp, first = fetched_before(race, k, now)
                check_older(by_stamp(rows, race, k, now), race, k, stamp, first, where)
                refs = feed_refs(feed_race(now, race), field)
                assert refs == want_refs(race, stamp), (where, refs)
    # the stamped pages never appeared: the board of the minute before, as the page-clock rule of
    # `live_checkpoint` (unchanged) reads it
    for k, field in ((6, "t6_odds"), (11, "t11_odds")):
        for now in (SKIPPED.stamp(k) + timedelta(minutes=3), SKIPPED.post - timedelta(minutes=2),
                    SKIPPED.post, SKIPPED.post + timedelta(minutes=5)):  # fmt: skip
            where = f"{SKIPPED.race_id} T-{k} at {now.astimezone(JST):%H:%M:%S}"
            stamp, first = fetched_before(SKIPPED, k, now)
            assert stamp == SKIPPED.stamp(k + 1), where  # premise
            check_older(by_stamp(rows, SKIPPED, k, now), SKIPPED, k, stamp, first, where)
            later = [f for s, f in SKIPPED.captures() if s > SKIPPED.stamp(k) and f <= now]
            assert later, f"{where}: premise, later boards were fetched"
            old = snapshot.live_checkpoint(
                rows, SKIPPED.race_id, post_utc=SKIPPED.post, k=k, now=now
            )
            assert old is not None and old.win == win_of(SKIPPED.seed, SKIPPED.stamp(k + 1)), where
            refs = feed_refs(feed_race(now, SKIPPED), field)
            assert refs == want_refs(SKIPPED, stamp), (where, refs)


def test_rows_fetched_after_now_are_never_read():
    """The board at now reads only what was fetched by now: the same rows with the stamped page
    fetched a minute later give the older board until then (#1141), the stamped one from then."""
    race = RACES[0]
    rows = write_day([race])
    ready = race.ready(6)
    moved = ready + timedelta(minutes=1)
    shifted = [
        {**r, "fetched_utc": iso(moved), "snapshot_utc": iso(moved)}
        if snapshot._instant(r["fetched_utc"]) == ready else r
        for r in rows
    ]  # fmt: skip
    caps = [(s, moved if f == ready else f) for s, f in race.captures()]
    now = ready + timedelta(seconds=30)
    stamp, first = fetched_before(race, 6, now, caps)
    check_older(by_stamp(shifted, race, 6, now), race, 6, stamp, first, "moved, at ready + 30 s")
    late = by_stamp(shifted, race, 6, moved)
    assert late is not None and late.win == win_of(race.seed, race.stamp(6))
    assert late.ready_utc == moved
    assert late.age_s == pytest.approx(0.0)


# ---------------------------------------------------------------- history and live agree


def test_live_and_history_checkpoints_share_a_definition():
    """Replayed on a day logged both ways, the live T-11 and T-6 boards (our page logs, read at
    the post) carry the JRA-VAN history checkpoints' stamp minute and odds; the board available at
    the wall clock post - k, what the live path read before, carries an older stamp."""
    lag = snapshot.BoardLag(lag_s=79, post_close_min=1)
    logged = write_day(RACES)
    for race in RACES:
        history = history_rows(race)
        for k, field in ((11, "t11_odds"), (6, "t6_odds")):
            where = f"{race.race_id} T-{k}"
            hist = snapshot.history_checkpoint(history, race.race_id, post_utc=race.post, k=k,
                                               lag=lag)  # fmt: skip
            assert hist is not None, where
            hist_stamp = hist.capture_utc - timedelta(seconds=lag.lag_s)
            assert hist_stamp == race.stamp(k), (where, hist_stamp)  # premise: the history rule
            live = by_stamp(logged, race, k, race.post)
            assert live is not None, where
            assert live.stamp_utc == hist_stamp, (where, live.stamp_utc, hist_stamp)
            assert live.win == hist.win, (where, live.win, hist.win)
            assert live.place == hist.place, (where, live.place, hist.place)
            refs = feed_refs(feed_race(race.post, race), field)
            assert refs[(WIN, 1)] == hist.win[1], where
            assert {h: refs[(WIN, h)] for h in RUNNERS} == hist.win, where
            # the wall-clock board at post - k is an older stamp: the gap the ticket closes
            wall = snapshot.board_at(logged, race.race_id, race.stamp(k), post_utc=race.post)
            assert wall is not None and wall.win != hist.win, where
            assert wall.win in [win_of(race.seed, race.stamp(k + d)) for d in (1, 2)], where
