"""Synthetic leaderboard rows, a hand-set nowcast and a two-venue day for the best bets (#714).

Nothing here imports the module under test: the expected best bets are worked out by hand.

The nowcast's drift is the same at every grid tau (so a projection does not depend on which tau,
1 min or more, the implementation reads it at) and moves WIN prices by band only: band 1 (2-5)
lengthens by exp(0.30), band 2 (5-10) shortens by exp(-0.25), every other band and every PLACE
and Wide price stays put. The projection therefore reorders the Win favourites, so a rule read on
the plain board buys other tickets than the same rule read on the predicted final board.

Boards (WIN odds of horses 1-8; SyntheticDay derives Place and Wide from them):
- A: raw ranks 4,1,2,3,...; projected {1: 5.4, 2: 4.28, 3: 4.67, 4: 4.86, 7: 7.01, ...}, ranks
  2,3,4,1,7,5,6,8.
- B: horse 1 at 2.4, projected 3.24: ranks 1,2,3,4,7,5,6,8.
- C: horse 3 at 2.2 as well, projected 2.97: ranks 3,1,2,4,... (only ever captured after post - 2,
  so a frozen best-bets list never reads it).

`TICKETS[board][rule]` lists, by hand, each rule's tickets on that projected board; `SHRUNK[k]`
is each rule's shrunk return per ¥100 at checkpoint T-k (distinct within a checkpoint).
`expected(board, k)` is the reference: every ticket once, its best row first and the others
under it by shrunk descending, the tickets by shrunk descending.

Checkpoints (#818, owner decision 3a): the rows read are the history checkpoints' T-11 and T-6
(`CHECKPOINTS`), whose leaderboard rows are #798's v2 families (`japan-713-predicted-final-v2-<x>`,
the same rule ids as v1: `v2_family`). The final checkpoint (decision.yaml's primary_min, 2 here)
reads the T-6 rows (`measured`). v1's rows (T-10, T-5, T-2, v1 families) stay on the leaderboard
with returns above every v2 row (`v1_rows`), so a page that matched them would rank them first.
`write_live_manifest` writes the live nowcast fit's manifest beside current.json as
`nowcast_folds.fit_live` does (`manifest-nowcast-live-<fit_id>.json`, its `cell_sources` naming
the logged cells "logged: <n> days").
"""

from __future__ import annotations

import json
import math
from bisect import bisect_right
from collections import defaultdict
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

from horsetrack.core import paths
from horsetrack.core.eval.leaderboard import LeaderboardRow
from horsetrack.countries.japan import odds_log
from horsetrack.countries.japan.board.snapshot import DecisionGrid
from horsetrack.countries.japan.models.v0.nowcast import DriftCell, NowcastV0
from horsetrack.countries.japan.models.v0.shadow_values import ShadowModels
from horsetrack.countries.japan.research import predicted_final as pf

# isort: split
from shadow_fakes import FakeOrdering, FakeWin, Race, SyntheticDay, capture_rows, log_path

UTC = timezone.utc
JST = timezone(timedelta(hours=9))
DAY = date(2025, 11, 29)
WIN, PLACE, WIDE = "WIN", "PLACE", "QUINELLA_PLACE"
CHECKPOINTS = (11, 6)  # the checkpoints whose rows are read (owner decision 3a)
FINAL_MIN = 2  # the shipped decision.yaml's primary_min: the final checkpoint
V1_CHECKPOINTS = (10, 5, 2)  # #713's in-sample checkpoints: their rows are never matched
FIT_ID = "synthetic-nowcast-714"

# --------------------------------------------------------------------------- the nowcast

GRID = DecisionGrid(minutes=(60, 30, 16, 10, 5, 2, 1), primary=2)
BANDS = (2.0, 5.0, 10.0, 20.0, 50.0, 100.0)
MU = {
    WIN: (0.0, 0.30, -0.25, 0.0, 0.0, 0.0, 0.0),
    PLACE: (0.0,) * 7,
    WIDE: (0.0,) * 7,
}


def make_nowcast() -> NowcastV0:
    cells = {
        (pool, tau, band): DriftCell(pool, tau, band, 40, MU[pool][band], 0.3)
        for pool in MU
        for tau in GRID.minutes
        for band in range(len(BANDS) + 1)
    }
    sigma0 = {(pool, tau): 0.3 for pool in MU for tau in GRID.minutes}
    return NowcastV0(BANDS, GRID, 50.0, ("2025-05-31",), sigma0, cells, FIT_ID)


def make_models() -> ShadowModels:
    ids = {"win": "win-a1", "ordering": "ord-b2", "nowcast": FIT_ID}
    return ShadowModels(win=FakeWin(), ordering=FakeOrdering(), nowcast=make_nowcast(), ids=ids)


def ref_project(odds: float) -> float:
    """The WIN projection by hand: round(max(1, O exp(mu(band(O)))), 2)."""
    return round(max(1.0, math.exp(math.log(odds) + MU[WIN][bisect_right(BANDS, odds)])), 2)


# --------------------------------------------------------------------------- the boards

BASES = {
    "A": (4.0, 5.5, 6.0, 3.6, 12.0, 25.0, 9.0, 60.0),
    "B": (2.4, 5.5, 6.0, 3.6, 12.0, 25.0, 9.0, 60.0),
    "C": (2.4, 5.5, 2.2, 3.6, 12.0, 25.0, 9.0, 60.0),
}
PROJECTED = {  # by hand from MU; checked against ref_project below
    "A": {1: 5.4, 2: 4.28, 3: 4.67, 4: 4.86, 5: 12.0, 6: 25.0, 7: 7.01, 8: 60.0},
    "B": {1: 3.24, 2: 4.28, 3: 4.67, 4: 4.86, 5: 12.0, 6: 25.0, 7: 7.01, 8: 60.0},
    "C": {1: 3.24, 2: 4.28, 3: 2.97, 4: 4.86, 5: 12.0, 6: 25.0, 7: 7.01, 8: 60.0},
}

TOP1 = "x435:offset:normalised:WIN:top1"
BAND35 = "n1:WIN:band:3-5"
WIDE12 = "n8:wide:1/2-3"
TRIO_MKT = "l4:TRIO:market-order-trio"
TRIO_BOX = "n8:trio:box1-4"
TIERCE_MKT = "l4:TIERCE:market-order-trifecta"
EXACTA12 = "n8:exacta:1/2-3"
QUIN12 = "n8:quinella:1/2-3"
E15 = "e15:PLACE:ranks2-3:fav-le1.5"  # a favourite at or under 1.5: never here, so no ticket

TICKETS: dict[str, dict[str, list[tuple[str, str]]]] = {
    "A": {  # projected ranks 2, 3, 4, 1, 7, 5, 6, 8
        TOP1: [(WIN, "2")],
        BAND35: [(WIN, "2"), (WIN, "3"), (WIN, "4")],
        WIDE12: [(WIDE, "2,3"), (WIDE, "2,4")],
        TRIO_MKT: [("TRIO", "2,3,4")],
        TRIO_BOX: [("TRIO", "1,2,3"), ("TRIO", "1,2,4"), ("TRIO", "1,3,4"), ("TRIO", "2,3,4")],
        TIERCE_MKT: [("TIERCE", "2,3,4")],
        EXACTA12: [("FORECAST", "2,3"), ("FORECAST", "2,4")],
        QUIN12: [("QUINELLA", "2,3"), ("QUINELLA", "2,4")],
        E15: [],
    },
    "B": {  # projected ranks 1, 2, 3, 4, 7, 5, 6, 8
        TOP1: [(WIN, "1")],
        BAND35: [(WIN, "1"), (WIN, "2"), (WIN, "3"), (WIN, "4")],
        WIDE12: [(WIDE, "1,2"), (WIDE, "1,3")],
        TRIO_MKT: [("TRIO", "1,2,3")],
        TRIO_BOX: [("TRIO", "1,2,3"), ("TRIO", "1,2,4"), ("TRIO", "1,3,4"), ("TRIO", "2,3,4")],
        TIERCE_MKT: [("TIERCE", "1,2,3")],
        EXACTA12: [("FORECAST", "1,2"), ("FORECAST", "1,3")],
        QUIN12: [("QUINELLA", "1,2"), ("QUINELLA", "1,3")],
        E15: [],
    },
}

SHRUNK: dict[int, dict[str, float]] = {
    11: {
        TOP1: 131.0,
        BAND35: 95.0,
        WIDE12: 100.0,  # exactly 100: the strong colour
        TRIO_MKT: 97.0,
        TRIO_BOX: 98.5,
        TIERCE_MKT: 92.0,
        EXACTA12: 85.0,
        QUIN12: 60.0,  # raw 180: ranked by the shrunk value, not the raw one
        E15: 150.0,
    },
    6: {
        TOP1: 88.0,
        BAND35: 99.5,
        WIDE12: 79.0,
        TRIO_MKT: 104.0,
        TRIO_BOX: 70.0,
        TIERCE_MKT: 120.0,
        EXACTA12: 99.99,  # just under 100: the muted colour
        QUIN12: 99.0,
        E15: 150.0,
    },
}
RAW = {QUIN12: 180.0}  # every other rule's raw return is its shrunk value + 7


def _check_tables() -> None:
    for name, base in BASES.items():
        assert PROJECTED[name] == {h: ref_project(o) for h, o in enumerate(base, 1)}, name
    raw_a = sorted(range(1, 9), key=lambda h: (BASES["A"][h - 1], h))
    projected_a = sorted(PROJECTED["A"], key=lambda h: (PROJECTED["A"][h], h))
    assert raw_a[:4] == [4, 1, 2, 3] and projected_a[:4] == [2, 3, 4, 1]  # the projection matters
    for k, table in SHRUNK.items():
        assert len(set(table.values())) == len(table), k
        assert set(table) == set(TICKETS["A"]) == set(TICKETS["B"])
    for rule in SHRUNK[11]:
        assert rule in pf.RULES and pf.RULES[rule].unmeasured is None, rule


# --------------------------------------------------------------------------- leaderboard rows


def v2_family(v1_family: str) -> str:
    """#798's re-run family of a v1 #713 family: `japan-713-predicted-final-v2-<x>`."""
    assert v1_family.startswith(pf.FAMILY_PREFIX + "-"), v1_family
    return pf.V2_FAMILY_PREFIX + v1_family[len(pf.FAMILY_PREFIX) :]


def family_at(rule: str, k: int | None) -> str:
    """The family of `rule`'s row at T-k: v2's at T-11 and T-6, v1's otherwise."""
    known = pf.RULES.get(rule)
    v1 = known.family_id if known else pf.FAMILY_N8
    return v2_family(v1) if k in CHECKPOINTS else v1


def measured(checkpoint: int) -> int:
    """The checkpoint whose rows are read at `checkpoint`: itself at T-11 and T-6, T-6 at the
    final checkpoint."""
    return checkpoint if checkpoint in CHECKPOINTS else 6


def option_id(rule: str, k: int, family: str | None = None) -> str:
    family = family or family_at(rule, k)
    return f"{family}/{rule}@T-{k}"


def row(
    rule: str,
    shrunk: float | None,
    *,
    k: int | None = 11,
    family: str | None = None,
    pool: str | None = None,
    selection: str | None = None,
    raw: float | None = None,
    n: int | None = 150,
    meetings: int | None = 30,
    licensed: bool = False,
    oid: str | None = None,
) -> LeaderboardRow:
    known = pf.RULES.get(rule)
    family = family or family_at(rule, k)
    pool = pool or (known.pool if known else WIN)
    selection = selection or f"predicted_final@T-{k}"
    if raw is None and shrunk is not None:
        raw = RAW.get(rule, shrunk + 7.0)
    measured = raw is not None
    return LeaderboardRow(
        option_id=oid or option_id(rule, k, family),
        family_id=family,
        ticket=713,
        kind="rule",
        pool=pool,
        segment="all",
        rule=rule,
        selection=selection,
        sources=("jravan", "jra"),
        variants_searched=len(pf.FAMILIES.get(family, ())) or 12,
        status="ok",
        return_per_100=raw,
        ci_lo=None if not measured else raw - 31.5,
        ci_hi=None if not measured else raw + 29.25,
        ci_level=None if not measured else 0.95,
        n=n if measured else None,
        n_unit="races" if measured else None,
        n_meetings=meetings if measured else None,
        payout_rate=0.8,
        shrunk_per_100=shrunk,
        licensed=licensed,
        note=None if measured else "no bet on the projected boards",
    )


UNKNOWN_RULE = "n8:retired:1/2"  # a #713-family row whose rule no longer exists
UNMEASURED_RULE = next(r for r, rule in pf.RULES.items() if rule.unmeasured)  # select raises
DECISION_FAMILY = "japan-82-family-l"  # a decision-time family with no matcher
DECISION_OID = f"{DECISION_FAMILY}/L1:TRIO:threshold_3.0"


def scored_rows(k: int) -> list[LeaderboardRow]:
    """The rules of TICKETS at T-k; TOP1 licensed (licensed rows are eligible), WIDE12 exactly at
    the thresholds (100 races, 20 meetings)."""
    out = []
    for rule, shrunk in SHRUNK[k].items():
        extra = {}
        if rule == TOP1:
            extra["licensed"] = True
        if rule == WIDE12:
            extra.update(n=100, meetings=20)
        out.append(row(rule, shrunk, k=k, **extra))
    return out


def unmatched_rows(k: int) -> list[LeaderboardRow]:
    """Eligible rows at T-k with no matcher: an unknown #713 rule and an unmeasured rule."""
    return [row(UNKNOWN_RULE, 105.0, k=k), row(UNMEASURED_RULE, 101.0, k=k)]


DECISION_ROW = row(
    "L1:TRIO:threshold_3.0",
    110.0,
    family=DECISION_FAMILY,
    pool="TRIO",
    selection="decision_time",
    n=400,
    meetings=40,
    oid=DECISION_OID,
)


def leak_rows(k: int) -> list[LeaderboardRow]:
    """Rows at T-k that are never eligible; each would buy a ticket of its own on A and B."""
    return [
        row("n1:WIN:band:5-10", 250.0, k=k, n=99),  # WIN 1 and 7 on A, WIN 7 on B
        row("n1:WIN:band:10-20", 240.0, k=k, meetings=19),  # WIN 5
        row("n1:WIN:band:20-50", 230.0, k=k, meetings=None),  # WIN 6
        row("n1:WIN:band:ge50", 260.0, k=k, n=None),  # WIN 8
        row("n8:wide:box1-4", None, k=k, raw=300.0),  # measured but no shrunk value
        row("n8:exacta:2-3/1", None, k=k),  # unmeasured
    ]


OTHER_SELECTIONS = [
    row("E2 ceiling", 300.0, family="japan-431-exacta-ceiling", pool="FORECAST",
        selection="look_ahead", n=500, meetings=50, oid="japan-431-exacta-ceiling/ceiling"),
    row("card rule", 290.0, family="japan-90-card", pool=WIN, selection="card_only", n=500,
        meetings=50, oid="japan-90-card/rule"),
    row("old rule", 280.0, family="japan-60-old", pool=WIN, selection="unknown", n=500,
        meetings=50, oid="japan-60-old/rule"),
]  # fmt: skip


def all_rows() -> list[LeaderboardRow]:
    out: list[LeaderboardRow] = []
    for k in CHECKPOINTS:
        out += scored_rows(k) + unmatched_rows(k) + leak_rows(k)
    return out + v1_rows() + [DECISION_ROW] + OTHER_SELECTIONS


def v1_rows() -> list[LeaderboardRow]:
    """#713's v1 rows at T-10, T-5 and T-2 (v1 families, in-sample): every rule of TICKETS with a
    shrunk return above any v2 row's and over the thresholds, and v1's unmatched rows. None is
    ever eligible, matched or listed (owner decision 3a)."""
    out = []
    for k in V1_CHECKPOINTS:
        for i, rule in enumerate(SHRUNK[11]):
            v1 = pf.RULES[rule].family_id
            out.append(row(rule, 300.0 + 10 * i + k, k=k, family=v1, n=900, meetings=90))
        out.append(row(UNKNOWN_RULE, 280.0 + k, k=k, family=pf.FAMILY_N8))
        out.append(row(UNMEASURED_RULE, 270.0 + k, k=k, family=pf.RULES[UNMEASURED_RULE].family_id))
    return out


def v1_ids() -> set[str]:
    return {r.option_id for r in v1_rows()}


def eligible_ids(k: int) -> set[str]:
    return {r.option_id for r in scored_rows(k) + unmatched_rows(k)} | {DECISION_OID}


def unmatched_ids(k: int) -> set[str]:
    return {r.option_id for r in unmatched_rows(k)} | {DECISION_OID}


def check_unmatched(got: list[dict], checkpoint: int, where: str = "") -> None:
    """The unmatched rows at `checkpoint`: those of the rows read there (T-6's at the final
    checkpoint). Whether a decision_time row stays eligible at the final checkpoint is not pinned
    (#818's outline names only the T-6 rows there)."""
    ids = {u["option_id"] for u in got}
    want = unmatched_ids(measured(checkpoint))
    if checkpoint in CHECKPOINTS:
        assert ids == want, (where, ids, want)
    else:
        assert ids - {DECISION_OID} == want - {DECISION_OID}, (where, ids, want)


# --------------------------------------------------------------------------- the reference


def expected(board: str, k: int) -> list[dict]:
    buyers: dict[tuple[str, str], list[str]] = defaultdict(list)
    for rule, tickets in TICKETS[board].items():
        for ticket in tickets:
            buyers[ticket].append(rule)
    out = []
    for (pool, combination), rules in buyers.items():
        rules.sort(key=lambda r: -SHRUNK[k][r])
        out.append(
            {
                "pool": pool,
                "combination": combination,
                "rule": rules[0],
                "option_id": option_id(rules[0], k),
                "duplicates": [option_id(r, k) for r in rules[1:]],
                "shrunk": SHRUNK[k][rules[0]],
            }
        )
    out.sort(key=lambda e: -e["shrunk"])
    return out


def check_bets(got: list[dict], board: str | None, k: int, where: str = "") -> None:
    """`got` (the best_bets list) against `expected(board, k)`: the same tickets once each, ranks
    1..n in order of shrunk return (a tie compared as a set), each ticket's best row with its
    figures, its duplicates under it and its highlight. Board None (no page stamped by post - k
    fetched yet, #1141): no bet at all."""
    if board is None:
        assert got == [], f"{where}: bets without the stamped board: {got[:2]}"
        return
    want = expected(board, k)
    rows = {r.option_id: r for r in scored_rows(k)}
    keys = [(e["pool"], e["combination"]) for e in got]
    assert len(keys) == len(set(keys)), f"{where}: a ticket appears twice: {keys}"
    wanted = [(w["pool"], w["combination"]) for w in want]
    assert len(got) == len(want), f"{where}: {keys} != {wanted}"
    assert [e["rank"] for e in got] == list(range(1, len(got) + 1)), where
    i = 0
    while i < len(want):
        j = i
        while j < len(want) and want[j]["shrunk"] == want[i]["shrunk"]:
            j += 1
        tie = {(w["pool"], w["combination"]) for w in want[i:j]}
        assert set(keys[i:j]) == tie, f"{where}: ranks {i + 1}-{j}: {keys[i:j]} != {tie}"
        i = j
    by_key = {(e["pool"], e["combination"]): e for e in got}
    for w in want:
        e = by_key[(w["pool"], w["combination"])]
        at = f"{where} {w['pool']} {w['combination']}"
        r = rows[w["option_id"]]
        assert e["option_id"] == w["option_id"], at
        assert e["rule"] == w["rule"], at
        assert e["family_id"] == r.family_id, at
        assert e["description"] == pf.RULES[w["rule"]].description, at
        assert math.isclose(e["shrunk_per_100"], w["shrunk"]), at
        assert math.isclose(e["return_per_100"], r.return_per_100), at
        assert math.isclose(e["ci_lo"], r.ci_lo) and math.isclose(e["ci_hi"], r.ci_hi), at
        assert (e["n"], e["n_meetings"]) == (r.n, r.n_meetings), at
        assert e["variants_searched"] == r.variants_searched, at
        assert e["highlight"] == ("strong" if w["shrunk"] >= 100 else "muted"), at
        dups = [d["option_id"] for d in e["duplicates"]]
        assert dups == w["duplicates"], f"{at}: duplicates {dups} != {w['duplicates']}"


# --------------------------------------------------------------------------- the day


def jst(hh: int, mm: int, ss: int = 0) -> datetime:
    return datetime(DAY.year, DAY.month, DAY.day, hh, mm, ss, tzinfo=JST)


def rid(venue: str, no: int) -> str:
    return f"jra:{DAY.isoformat()}:{venue}:{no:02d}"


POSTS = {("TOK", 1): jst(10, 5), ("TOK", 2): jst(10, 40), ("KYO", 3): jst(10, 20),
         ("KYO", 4): jst(10, 55)}  # fmt: skip
# #1103: the pages stamped at a T-11 or T-6 minute (page clock = the stamp, a whole minute),
# fetched 45 s after it: (venue, race no, board, stamp JST). Each is the board that was already
# showing then, so the final checkpoint's boards are as before; KYO 3's 10:19 and 10:24 pages are
# its delayed post's T-11 and T-6 (DELAYED_TIMELINE).
STAMP_LAG = timedelta(seconds=45)
STAMPED = [
    ("TOK", 1, "A", jst(9, 54)),  # T-11, ready 9:54:45
    ("TOK", 1, "A", jst(9, 59)),  # T-6, ready 9:59:45
    ("KYO", 3, "A", jst(10, 9)),  # T-11, ready 10:09:45
    ("KYO", 3, "B", jst(10, 14)),  # T-6, ready 10:14:45
    ("KYO", 3, "B", jst(10, 19)),  # the delayed post's T-11
    ("KYO", 3, "B", jst(10, 24)),  # the delayed post's T-6
]
# (venue, race no, board, capture time JST)
CAPTURES = [
    ("TOK", 1, "A", jst(9, 25)),
    ("TOK", 1, "B", jst(10, 1, 30)),  # post - 3.5
    ("TOK", 1, "C", jst(10, 3, 30)),  # post - 1.5: after the freeze
    ("TOK", 2, "A", jst(10, 0)),
    ("KYO", 3, "A", jst(9, 40)),
    ("KYO", 3, "B", jst(10, 12)),  # post - 8
    ("KYO", 4, "A", jst(10, 15)),
]


def races() -> dict[tuple[str, int], Race]:
    return {
        key: Race(DAY, key[0], key[1], post.astimezone(UTC), BASES["A"])
        for key, post in POSTS.items()
    }


def write_day(logged_days: int = 5) -> SyntheticDay:
    """The odds logs and post-time sidecars of the two-venue day under the data dir, and the live
    nowcast's manifest (`write_live_manifest(logged_days)`). Every capture's page clock
    (source_update_utc) is 10 s before its fetch; the STAMPED pages' is their stamp, fetched
    STAMP_LAG after it (#1103)."""
    known = races()
    day = SyntheticDay(DAY, list(known.values()))
    pages = [(at, venue, no, board, None) for venue, no, board, at in CAPTURES]
    pages += [(stamp + STAMP_LAG, venue, no, board, stamp) for venue, no, board, stamp in STAMPED]
    for at, venue, no, board, stamp in sorted(pages, key=lambda c: c[0]):
        race = Race(DAY, venue, no, known[(venue, no)].post, BASES[board])
        if stamp is None:
            day.capture(race, at.astimezone(UTC), 1.0)
            continue
        rows = capture_rows(race, at.astimezone(UTC), 1.0)
        for r in rows:
            r["source_update_utc"] = stamp.astimezone(UTC).isoformat()
        odds_log.append_capture(log_path(DAY, venue), rows)
        day.rows.extend(rows)
    write_live_manifest(logged_days)
    return day


# (venue, now JST, race no or None, checkpoint, frozen, board). #1141 (one availability rule): at
# T-11 and T-6 the board is decided from the wall clock post - k on (before it None: awaited, no
# bet), the latest page stamped at or before post - k fetched by now: the page stamped post - k
# from its fetch on (STAMPED), an older page before it; at the final checkpoint the latest capture
# whose page clock is at or before post - k among those fetched by now (#818).
TIMELINE = [
    ("TOK", jst(9, 54), 1, 11, False, "A"),  # post - 11: 9:54's page not in; the 9:25 capture
    ("TOK", jst(9, 58, 59), 1, 11, False, "A"),  # post - 6:01: the page stamped 9:54
    ("TOK", jst(9, 59), 1, 6, False, "A"),  # post - 6: 9:59's page not in; the page stamped 9:54
    ("TOK", jst(10, 0), 1, 6, False, "A"),  # the page stamped 9:59, fetched 9:59:45
    ("TOK", jst(10, 2), 1, 6, False, "A"),  # B (stamped 10:01) is after post - 6
    ("TOK", jst(10, 3), 1, 2, True, "B"),  # post - 2 exactly: the final checkpoint, frozen
    ("TOK", jst(10, 4), 1, 2, True, "B"),  # C (page clock post - 1:40) does not count
    ("TOK", jst(10, 4, 59), 1, 2, True, "B"),
    ("TOK", jst(10, 5), 2, 11, False, None),  # TOK 1's post: the tab moves on; post - 35: awaited
    ("KYO", jst(9, 54), 3, 11, False, None),  # post - 26: before post - 11, never its 9:40 capture
    ("KYO", jst(10, 13), 3, 11, False, "A"),  # B (page clock post - 8:10) is after post - 11
    ("KYO", jst(10, 16), 3, 6, False, "B"),
    ("KYO", jst(10, 19, 59), 3, 2, True, "B"),
    ("KYO", jst(10, 20), 4, 11, False, None),  # KYO 3's post; KYO 4 at post - 35: awaited
]
DELAYED_KYO3 = jst(10, 30)  # KYO 3 delayed by ten minutes
DELAYED_TIMELINE = [
    ("KYO", jst(10, 20), 3, 11, False, "B"),  # the old post: still KYO 3; the page stamped 10:19
    ("KYO", jst(10, 27), 3, 6, False, "B"),  # the page stamped 10:24
    ("KYO", jst(10, 28), 3, 2, True, "B"),  # the delayed post - 2: frozen
    ("KYO", jst(10, 30), 4, 11, False, None),  # the delayed post: KYO 4 at post - 25, awaited
    ("TOK", jst(10, 20), 2, 11, False, None),  # the other venue is not moved: post - 20, awaited
]


# --------------------------------------------------------------------------- the live manifest

LIVE_FAMILY = "japan-v0-nowcast-live-v1"
LOGGED_POOLS = (WIN, PLACE, "QUINELLA", WIDE, "BRACKET_QUINELLA")
HISTORY_DAYS = 4321  # JRA-VAN history days: never the logged count


def manifest_path(fit_id: str = FIT_ID) -> Path:
    """Where `nowcast_folds.fit_live` writes the live fit's manifest: beside current.json."""
    return paths.data_dir() / "models" / "japan" / "v0" / f"manifest-nowcast-live-{fit_id}.json"


def write_live_manifest(logged_days: int, fit_id: str = FIT_ID) -> Path:
    """The live fit's manifest as `fit_live` writes it: WIN and PLACE at 11 and 6 from the JRA-VAN
    history, every logged pool at the logged ages (3, 2) and the pools the history lacks at 11 and
    6 from `logged_days` logged meetings, one per day."""
    days = [(DAY - timedelta(days=7 * (i + 1))).isoformat() for i in range(logged_days)]
    meetings = [f"{d}:TOK" for d in sorted(days)]
    logged = f"logged: {logged_days} day{'' if logged_days == 1 else 's'}"
    sources = {}
    for pool in LOGGED_POOLS:
        for age in (11, 6):
            history = pool in (WIN, PLACE)
            sources[f"{pool}:{age}"] = f"jravan: {HISTORY_DAYS} days" if history else logged
        for age in (3, 2):
            sources[f"{pool}:{age}"] = logged
    history_days = [(date(2010, 1, 2) + timedelta(days=i)).isoformat() for i in range(40)]
    manifest = {
        "fit_id": fit_id,
        "family_id": LIVE_FAMILY,
        "ticket": 796,
        "fit_path": str(manifest_path(fit_id).with_name(f"nowcast-{fit_id}.json")),
        "cell_sources": sources,
        "days": sorted(history_days + days),
        "logged_meetings": meetings,
        "jravan_day_files": HISTORY_DAYS,
        "holdout_days_skipped": {"jravan": 0, "logged": 0},
        "grid": [11, 6, 3, 2],
        "config": {"bands": list(BANDS), "prior_n": 50.0},
        "lag": {"lag_s": 60, "post_close_min": 1},
        "max_board_age_s_applied": False,
    }
    path = manifest_path(fit_id)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return path


# --------------------------------------------------------------------------- the page clock (#818)
#
# HAN 1 (post 11:00 JST): captures whose page clock (source_update_utc) lags their fetch by up to
# 50 s, so the latest capture by page clock at or before post - k differs from the latest fetched
# by post - k and from the board as of now. #1141: at T-11 and T-6 the board is the latest page
# stamped (page clock floored to the minute) at or before post - k fetched by now: no page is
# stamped 10:49 (T-11), so T-11 reads page 2's 10:48 board once fetched; page 5 (10:54:20) is the
# page stamped 10:54 (T-6), from its fetch at 10:55:00. (board, fetched, page clock), in fetch
# order:
PAGE_POST = jst(11, 0)
PAGE_CAPTURES = [
    ("A", jst(10, 47, 0), jst(10, 46, 50)),  # 1
    ("B", jst(10, 49, 30), jst(10, 48, 45)),  # 2: page clock before post - 11, fetched after
    ("A", jst(10, 52, 0), jst(10, 51, 50)),  # 3
    ("B", jst(10, 54, 30), jst(10, 53, 40)),  # 4: page clock before post - 6, fetched after
    ("A", jst(10, 55, 0), jst(10, 54, 20)),  # 5: page clock after post - 6
    ("B", jst(10, 58, 40), jst(10, 57, 50)),  # 6: page clock before post - 2, fetched after
    ("A", jst(10, 58, 50), jst(10, 58, 30)),  # 7: page clock after post - 2
]
# (now, checkpoint, frozen, board); the comments name what #818's page-clock rule showed
PAGE_TIMELINE = [
    (jst(10, 49, 15), 11, False, "A"),  # page 1, stamped 10:46; nothing is stamped 10:49
    (jst(10, 53, 0), 11, False, "B"),  # page 2, stamped 10:48: the latest by post - 11
    (jst(10, 54, 10), 6, False, "A"),  # page 3, stamped 10:51; 4 and 5 not fetched yet
    (jst(10, 54, 59), 6, False, "B"),  # page 4, stamped 10:53; 5 fetched at 10:55:00
    (jst(10, 55, 0), 6, False, "A"),  # 5, stamped 10:54, at its fetch
    (jst(10, 56, 0), 6, False, "A"),  # page clock: 4 (B)
    (jst(10, 58, 30), 2, True, "A"),  # 6 not fetched yet: 5
    (jst(10, 59, 0), 2, True, "B"),  # by fetch time: 5 (A); as of now: 7 (A)
]
PAGE_VENUE, PAGE_RACE = "HAN", 1


def write_page_clock_day(logged_days: int = 5) -> None:
    """HAN 1's odds log (PAGE_CAPTURES, in fetch order) and post-time sidecar under the data dir,
    and the live fit's manifest."""
    post = PAGE_POST.astimezone(UTC)
    SyntheticDay(DAY, [Race(DAY, PAGE_VENUE, PAGE_RACE, post, BASES["A"])])
    for board, fetched, clock in PAGE_CAPTURES:
        race = Race(DAY, PAGE_VENUE, PAGE_RACE, post, BASES[board])
        rows = capture_rows(race, fetched.astimezone(UTC), 1.0)
        for r in rows:
            r["source_update_utc"] = clock.astimezone(UTC).isoformat()
        odds_log.append_capture(log_path(DAY, PAGE_VENUE), rows)
    write_live_manifest(logged_days)


_check_tables()


# --------------------------------------------------------------------------- plans (#820)
#
# The plan family's leaderboard rows as `leaderboard_backfill._plans_rows` writes them (#816):
# option '<family>/<variant>', variant '<pool>|cover<n>|k<k>@T-<k>' ('-' for no cover or no
# upside, 'placebo:' before a placebo twin, kind 'comparator'), and each cover + upside variant's
# descriptive '<option>/vs-upside-only' row (kind 'other', never ranked).
#
# The live ensemble is steered so its P(win) is known by hand: the board member reads one feature
# (BOARD_FEATURES[0], mean 0, std 1, beta 2), the form member one (FORM_FEATURES[0], beta 0), and
# the stack's member coefficients are +0.5 and -0.5, so with x_h the board feature of horse h
#   p_h = q_h exp(x_h) / sum_j q_j exp(x_j),   p_h / q_h = exp(x_h) / sum_j q_j exp(x_j)
# (q the projected Win chance; every live day post-reform, the era term times 0). The tests read
# p through `ensemble_live_fakes.reference_p`, never through the code under test.
#
# `ref_tickets` is the tests' own reading of #815's plans (betting/plans.py's docstring): the cover
# is the top `cover_n` starters by p (ties to the lower number), as singles (Win), their pairs
# (Quinella) or the brackets of their pairs (Bracket quinella); the upside is every combination
# whose model chance is at least k x the crowd's. The crowd's chance is the pool's 1/odds on the
# board normalised to 1; the model's Quinella and bracket chances are plain Harville on p (the
# ordering fit HARVILLE, lambdas 1 and 1): P(a then b) = p_a p_b / (1 - p_a).

import itertools  # noqa: E402

import ensemble_live_fakes as elf  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from horsetrack.countries.japan.models.v0.loader import EnsembleEntry  # noqa: E402
from horsetrack.countries.japan.models.v0.ordering import OrderingFit  # noqa: E402

PLANS_FAMILY = "japan-plans-v1-provisional"
QUINELLA, BRACKET_Q = "QUINELLA", "BRACKET_QUINELLA"
HARVILLE = OrderingFit("discounted_harville", (1.0, 1.0), "plans-live-harville", 1000)
PLAN_VARIANTS = 344  # the family's variants (172 plans x 2 checkpoints), placebo twins aside


def plan_variant(pool: str, cover_n: int | None, k: float | None, checkpoint: int) -> str:
    n = "-" if cover_n is None else str(cover_n)
    x = "-" if k is None else f"{k:g}"
    return f"{pool}|cover{n}|k{x}@T-{checkpoint}"


def plan_option(pool: str, cover_n: int | None, k: float | None, checkpoint: int) -> str:
    return f"{PLANS_FAMILY}/{plan_variant(pool, cover_n, k, checkpoint)}"


def plan_row(
    pool: str,
    cover_n: int | None,
    k: float | None,
    shrunk: float | None,
    *,
    checkpoint: int = 11,
    n: int | None = 150,
    meetings: int | None = 30,
    raw: float | None = None,
    variants: int = PLAN_VARIANTS,
    placebo: bool = False,
) -> LeaderboardRow:
    """One plan row; raw defaults to shrunk + 9.5, the CI to raw - 40.25 .. raw + 38.5."""
    variant = plan_variant(pool, cover_n, k, checkpoint)
    if placebo:
        variant = f"placebo:{variant}"
    if raw is None and shrunk is not None:
        raw = shrunk + 9.5
    measured = raw is not None
    return LeaderboardRow(
        option_id=f"{PLANS_FAMILY}/{variant}",
        family_id=PLANS_FAMILY,
        ticket=816,
        kind="comparator" if placebo else "rule",
        pool=pool,
        segment="all",
        rule=f"{pool}: cover {cover_n}, upside k {k}; 100 yen a ticket",
        selection=f"predicted_final@T-{checkpoint}",
        sources=("jravan", "jra"),
        variants_searched=variants,
        status="scored" if measured else "failed",
        return_per_100=raw,
        ci_lo=raw - 40.25 if measured else None,
        ci_hi=raw + 38.5 if measured else None,
        ci_level=0.95 if measured else None,
        n=n if measured else None,
        n_unit="races" if measured else None,
        n_meetings=meetings if measured else None,
        payout_rate=0.8,
        shrunk_per_100=shrunk,
        licensed=True,
        note="provisional: board and form members",
    )


def pairing_row(pool: str, cover_n: int, k: float, value: float, *, checkpoint: int = 11):
    """The descriptive gain row of a cover + upside variant over upside only (never ranked)."""
    option = plan_option(pool, cover_n, k, checkpoint)
    return LeaderboardRow(
        option_id=f"{option}/vs-upside-only",
        family_id=PLANS_FAMILY,
        ticket=816,
        kind="other",
        pool=pool,
        segment="all",
        rule="the gain over upside only",
        selection=f"predicted_final@T-{checkpoint}",
        sources=("jravan", "jra"),
        variants_searched=PLAN_VARIANTS,
        status="scored",
        return_per_100=value,
        ci_lo=value - 20.0,
        ci_hi=value + 20.0,
        ci_level=0.95,
        n=900,
        n_unit="races",
        n_meetings=90,
        shrunk_per_100=value,
        licensed=True,
        descriptive=True,
    )


def plan_distractors(checkpoint: int) -> list[LeaderboardRow]:
    """Rows that are never a plan at T-`checkpoint`, each ranked above every real candidate and
    each buying something on any board if it were read: a placebo twin, a descriptive pairing
    row, rows under the thresholds, an unmeasured row, a #713 best-bet row and plan rows of the
    other checkpoint."""
    other = 6 if checkpoint == 11 else 11
    return [
        plan_row("WIN", 1, 1.1, 400.0, checkpoint=checkpoint, placebo=True),
        pairing_row("WIN", 1, 1.1, 390.0, checkpoint=checkpoint),
        plan_row("WIN", 1, None, 380.0, checkpoint=checkpoint, n=99),
        plan_row("WIN", 2, None, 370.0, checkpoint=checkpoint, meetings=19),
        plan_row("QUINELLA", 2, None, 360.0, checkpoint=checkpoint, n=None),
        plan_row("QUINELLA", 3, None, None, checkpoint=checkpoint, raw=500.0),
        row(TOP1, 350.0, k=checkpoint),
        plan_row("WIN", 1, None, 340.0, checkpoint=other),
        plan_row("QUINELLA", 3, None, 330.0, checkpoint=other),
    ]


# ------------------------------------------------------------- the steered ensemble

BOARD_FEATURE = elf.BOARD_FEATURES[0]
FORM_FEATURE = elf.FORM_FEATURES[0]


def steered_fit(fit_id: str = "steered-820") -> dict:
    """A live fit whose P(win) is q exp(x) normalised (module section note)."""
    fit = elf.live_fit(7, quadratic=False, era=True, fit_id=fit_id)
    for k in elf.CHECKPOINTS:
        fit["member_fits"][elf.BOARD][str(k)] = {
            "features": [BOARD_FEATURE], "mean": [0.0], "std": [1.0], "beta": [2.0], "era": 0.4,
        }  # fmt: skip
        fit["member_fits"][elf.FORM][str(k)] = {
            "features": [FORM_FEATURE], "mean": [0.0], "std": [1.0], "beta": [0.0], "era": -0.3,
        }  # fmt: skip
        coef = fit["checkpoints"][str(k)]["coef"]
        coef[elf.BOARD], coef[elf.FORM] = 0.5, -0.5
    return fit


def ensemble_entry(*, provisional: bool = True, fit: dict | None = None) -> EnsembleEntry:
    fit = steered_fit() if fit is None else fit
    return EnsembleEntry(members=tuple(elf.MEMBERS), provisional=provisional, fit=fit)


def steered_inputs(horses, checkpoint: int, boost: dict[int, float]) -> pd.DataFrame:
    """Member inputs with every column 0 but the board feature, x_h = boost.get(h, 0)."""
    horses = sorted(int(h) for h in horses)
    out = pd.DataFrame(
        {
            "horse_no": np.asarray(horses, dtype="int64"),
            "checkpoint": np.full(len(horses), int(checkpoint), dtype="int64"),
        }
    )
    values = {c: np.zeros(len(horses)) for c in elf.INPUT_COLUMNS}
    values[BOARD_FEATURE] = np.array([float(boost.get(h, 0.0)) for h in horses])
    return pd.concat([out, pd.DataFrame(values)], axis=1)


def normalised_inverse(odds: dict) -> dict:
    total = math.fsum(1.0 / o for o in odds.values())
    return {c: (1.0 / o) / total for c, o in odds.items()}


def reference_p(inputs: pd.DataFrame, fit: dict, win_odds: dict[int, float]) -> dict[int, float]:
    """The ensemble's P(win) at q = the board's normalised 1/Win odds (elf.reference_p)."""
    return elf.reference_p(inputs, fit, {h: 1.0 / o for h, o in win_odds.items()})


# ------------------------------------------------------------- the reference plan


def harville_pairs(p: dict[int, float]) -> dict[tuple[int, int], float]:
    """P({first two} = {a, b}), a < b, plain Harville on p normalised."""
    total = math.fsum(p.values())
    q = {h: v / total for h, v in p.items()}
    return {
        (a, b): q[a] * q[b] / (1.0 - q[a]) + q[b] * q[a] / (1.0 - q[b])
        for a, b in itertools.combinations(sorted(q), 2)
    }


def bracket_pairs(p: dict[int, float], brackets: dict[int, int]) -> dict[tuple[int, int], float]:
    """P({bracket of the first, bracket of the second} = {x, y}), x <= y, plain Harville."""
    out: dict[tuple[int, int], float] = defaultdict(float)
    for (a, b), v in harville_pairs(p).items():
        x, y = sorted((brackets[a], brackets[b]))
        out[(x, y)] += v
    return dict(out)


def _text(combo) -> str:
    return ",".join(str(h) for h in combo)


def ref_tickets(
    pool: str,
    cover_n: int | None,
    k: float | None,
    p: dict[int, float],
    *,
    win: dict[int, float],
    quinella: dict | None = None,
    bracket: dict | None = None,
    brackets: dict[int, int] | None = None,
) -> set[tuple[str, str]]:
    """The plan's tickets as (pool, combination text), by hand (module section note). `win`,
    `quinella`, `bracket`: the board's odds; the starters are the horses of `win`."""
    brackets = brackets or {}
    starters = sorted(win)
    chosen: set[tuple[int, ...]] = set()
    if cover_n is not None:
        top = sorted(starters, key=lambda h: (-p[h], h))[:cover_n]
        if pool in ("WIN", "PLACE"):
            chosen |= {(h,) for h in top}
        elif pool == QUINELLA:
            chosen |= set(itertools.combinations(sorted(top), 2))
        else:
            chosen |= {
                tuple(sorted((brackets[a], brackets[b]))) for a, b in itertools.combinations(top, 2)
            }
    if k is not None:
        if pool == "WIN":
            model = {(h,): v for h, v in p.items()}
            crowd = {(h,): v for h, v in normalised_inverse(win).items()}
        elif pool == QUINELLA:
            model = harville_pairs(p)
            crowd = normalised_inverse(quinella) if quinella else {}
        elif pool == BRACKET_Q:
            model = bracket_pairs(p, brackets)
            crowd = normalised_inverse(bracket) if bracket else {}
        else:
            raise ValueError(f"no reference for {pool} upside")
        chosen |= {c for c, v in model.items() if c in crowd and v >= k * crowd[c]}
    runners: dict[int, int] = defaultdict(int)
    for h in starters:
        if h in brackets:
            runners[brackets[h]] += 1
    if pool == BRACKET_Q:
        chosen = {
            (x, y) for x, y in chosen if runners[x] >= (2 if x == y else 1) and runners[y] >= 1
        }
    return {(pool, _text(c)) for c in chosen}


def upside_ratios(
    pool: str, p: dict[int, float], *, win: dict, quinella=None, bracket=None, brackets=None
) -> dict[tuple[int, ...], float]:
    """Model chance / crowd chance of each combination the crowd prices (a test's premise)."""
    if pool == "WIN":
        crowd = normalised_inverse(win)
        return {(h,): p[h] / crowd[h] for h in win}
    if pool == QUINELLA:
        model, crowd = harville_pairs(p), normalised_inverse(quinella)
    else:
        model, crowd = bracket_pairs(p, brackets), normalised_inverse(bracket)
    return {c: model[c] / v for c, v in crowd.items() if c in model}


def flat_stake_shipped() -> int | None:
    """betting.yaml's flat stake (or None when scaling), read from the shipped file itself."""
    import yaml

    from horsetrack.core import config as core_config

    path = Path(core_config._COUNTRIES) / "japan" / "config" / "betting.yaml"
    val = yaml.safe_load(path.read_text(encoding="utf-8")).get("flat_stake_yen")
    return None if val is None else int(val)
