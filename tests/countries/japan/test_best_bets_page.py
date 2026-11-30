"""Ticket #714: the shadow page's best-bets tab per venue and the top-3 highlights on the race page.

Driven from node as in test_shadow_page.py (its harness and readers are reused). Contract pinned
here (the coder implements against it), on top of test_shadow_page.py's and
test_shadow_page_pools.py's:

- `renderBestBets(best, feed, shadowFeed, {now}) -> string` (exported by shadow.js): the venue's
  best-bets tab for `best`, one `/best-bets?venue=` payload (test_best_bets.py), drawn on its own
  page, `/best` (owner, race day 2026-11-29). An element `data-best-venue="<venue>"` holds it, with
  `data-best-race="<race_id>"` naming the payload's race (none when `race` is null, and then no bet
  is drawn). The payload lists each ticket once under its best row, the other rows buying it as
  its `duplicates`; the tab regroups it ONE ENTRY PER RULE (leaderboard row, by option_id), every
  ticket that row buys on the board, since a spread or box is bought together. Rows whose ticket
  sets are identical collapse into one entry under the best-ranked of them, the others named in it
  (their option ids in its text) and given no entry of their own. Entries run by the row's
  shrunk_per_100 descending, ties by option_id, and the first 15 are drawn. Each is an element
  `data-best-group="<option_id>"` holding:
  - one element per ticket carrying `data-best-pool` and `data-best-combination`, with the ticket's
    horse numbers, its odds now (the plain feed's current odds of that (race, pool, combination)
    with one decimal, its first figure; exactly `-` when the plain feed has no row) and its Model p
    (the shadow race's `p_model[pool][combination]` as a percent with one decimal, `12.3%`; exactly
    `-` without one; Model % is shown, it never selects), each in a cell of its own;
  - the row's figures (`data-col`): `shrunk` and `raw`: shrunk_per_100 and return_per_100 (per
    ¥100; any rounding to 0.5 or finer); `ci`: ci_lo and ci_hi; `bets`: n; `meetings`:
    n_meetings; `variants`: variants_searched; `rule`: the row's `description` (the rule in plain
    English), escaped like every feed text;
  - its rank (1 first) in an element `data-highlight`, "strong" at shrunk_per_100 >= 100 and
    "muted" below.
  An element `data-best-shown` states the number of entries drawn (and of entries in all when
  more than 15). The unmatched rows are a count only, in an element `data-unmatched-count`: no
  list, no option id of theirs on the tab.
- `renderShadow(feed, shadowFeed, {now, venue, race, bestBets})`: when `bestBets` is the payload of
  the race drawn (same race_id), each of its first three bets whose (pool, combination) has a row
  on the race page gets one badge inside that row, an element `data-best-rank="<rank>"` whose text
  holds the rank, `data-highlight="strong"` when its shrunk_per_100 is 100 or more and
  `"muted"` below; the strong badges share one class list, the muted ones another, and the two
  differ; no inline style. No other row gets a badge: not rank 4 on, not from a payload of another
  race, not without a payload. A page with badges has an element `data-best-rule` stating the
  selection rule (wording left to the reviewer).
- `poll()` also GETs `best-bets?venue=<the selected venue>` (relative or rooted), and the page
  draws the badges of the race drawn from it.
- No stake words and no inputs in either rendering (test_shadow_page.py's rule).
- The checkpoint (#818, owner decision 3a): the tab has one element `data-best-checkpoint` naming
  the payload's checkpoint as `T-<checkpoint_min>` (T-11, T-6, or the final minute decision.yaml
  names) and no other `T-<n>`. When the payload's `measured_at` is not that checkpoint (the final
  checkpoint reads the T-6 rows) one element `data-best-measured` states it and the payload's
  `cells` text ("logged: <n> days") as given. Nothing on the tab names #713's T-10 or T-5, and the
  final minute is the payload's, never a fixed T-2.

Every payload and feed is a synthetic object built here.
"""

from __future__ import annotations

import copy
import random
import re
from datetime import timedelta
from pathlib import Path

import pytest
import test_shadow_page as sp

needs_node = sp.needs_node
NOW = sp.NOW
KYO3 = sp.rid("KYO", 3)
KYO10 = sp.rid("KYO", 10)


# ---------------------------------------------------------------- the synthetic payloads


def bet(rank, pool, combination, shrunk, raw, *, lo, hi, n, meetings, variants, dups=()) -> dict:
    return {
        "rank": rank,
        "pool": pool,
        "combination": combination,
        "option_id": f"japan-713-predicted-final-v2-n8/rule-{rank}-{pool}@T-6",
        "family_id": "japan-713-predicted-final-v2-n8",
        "rule": f"rule-{rank}",
        "description": f"plain rule {rank}: {pool} on {combination} of the projected board",
        "shrunk_per_100": shrunk,
        "return_per_100": raw,
        "ci_lo": lo,
        "ci_hi": hi,
        "ci_level": 0.95,
        "n": n,
        "n_unit": "races",
        "n_meetings": meetings,
        "variants_searched": variants,
        "highlight": "strong" if shrunk >= 100 else "muted",
        "duplicates": [
            {"option_id": d, "rule": d.split("/")[-1], "shrunk_per_100": shrunk - 3 - i}
            for i, d in enumerate(dups)
        ],
    }


def payload(race_id: str | None, bets: list[dict], unmatched=(), venue="KYO") -> dict:
    no = None if race_id is None else int(race_id.rsplit(":", 1)[1])
    return {
        "race_date": sp.DAY,
        "generated_utc": sp.utc_text(NOW),
        "venue": venue,
        "race": None
        if race_id is None
        else {"race_id": race_id, "race_no": no, "post_utc": sp.utc_text(sp.jst(10, 10))},
        "checkpoint_min": 6,
        "frozen": False,
        "best_bets": bets,
        "unmatched": [{"option_id": o, "family_id": o.split("/")[0]} for o in unmatched],
    }


BEST_1 = payload(
    KYO3,
    [
        bet(1, "WIN", "1", 131.4, 140.2, lo=101.5, hi=171.0, n=412, meetings=57, variants=176,
            dups=("japan-713-predicted-final-v2-n1/n1:WIN:band:lt2@T-6",
                  "japan-713-predicted-final-v2-x435/x435:offset:normalised:WIN:top1@T-6")),
        bet(2, "QUINELLA_PLACE", "1,2", 100.0, 104.0, lo=71.0, hi=139.5, n=100, meetings=20,
            variants=27),
        bet(3, "PLACE", "10", 99.6, 120.3, lo=88.25, hi=152.75, n=233, meetings=41, variants=53),
        bet(4, "WIN", "2", 97.0, 111.0, lo=60.0, hi=160.0, n=180, meetings=33, variants=53),
        bet(5, "TRIO", "1,2,10", 90.0, 95.5, lo=40.0, hi=150.0, n=150, meetings=25, variants=9),
    ],
    unmatched=("japan-82-family-l/L1:TRIO:threshold_3.0",
               "japan-713-predicted-final-v2-n8/gone@T-6"),
)  # fmt: skip
BEST_2 = payload(
    KYO3,
    [
        bet(1, "WIN", "5", 118.0, 164.0, lo=90.0, hi=230.0, n=301, meetings=62, variants=176),
        bet(2, "WIN", "2", 99.99, 102.5, lo=70.0, hi=135.0, n=510, meetings=88, variants=176,
            dups=("japan-713-predicted-final-v2-n8/n8:wide:1/2-3@T-6",)),
        bet(3, "QUINELLA_PLACE", "2,10", 64.0, 77.0, lo=30.0, hi=120.0, n=120, meetings=22,
            variants=27),
        bet(4, "PLACE", "1", 50.0, 52.0, lo=40.0, hi=64.0, n=900, meetings=120, variants=53),
    ],
)  # fmt: skip
PAYLOADS = {"one": BEST_1, "two": BEST_2}


def shadow_with_p_model() -> dict:
    shadow = copy.deepcopy(sp.SHADOW)
    race = next(r for r in shadow["races"] if r["race_id"] == KYO3)
    race["p_model"] = {
        "WIN": {"1": 0.412, "2": 0.274, "10": 0.061, "5": 0.023},
        "PLACE": {"1": 0.81, "2": 0.66, "10": 0.287, "5": 0.12},
        "QUINELLA_PLACE": {"1,2": 0.333, "1,10": 0.151, "2,10": 0.0849},
    }  # no TRIO: the tab shows '-'
    return shadow


SHADOW = shadow_with_p_model()


def plain_odds(race_id: str) -> dict[tuple[str, str], float | None]:
    race = next(r for v in sp.FEED["venues"] for r in v["races"] if r["race_id"] == race_id)
    return {
        (code, ln["combination"]): ln["odds"]
        for code, body in race["pools"].items()
        for ln in body["rows"]
    }


def p_model_of(pool: str, combination: str) -> float | None:
    race = next(r for r in SHADOW["races"] if r["race_id"] == KYO3)
    return race.get("p_model", {}).get(pool, {}).get(combination)


def numbers(text: str) -> list[float]:
    return [float(x) for x in re.findall(r"-?\d+(?:\.\d+)?", text)]


def near(text: str, value: float, tol: float = 0.5) -> bool:
    return any(abs(x - value) <= tol + 1e-9 for x in numbers(text))


# ---------------------------------------------------------------- the rules and their tickets

N8 = "japan-713-predicted-final-v2-n8"


def rule_row(
    name: str, shrunk: float, *, raw=None, lo=None, hi=None, n=150, meetings=30, variants=40
) -> dict:
    """One leaderboard row's figures as the payload carries them (best_bets._figures)."""
    raw = shrunk + 7.5 if raw is None else raw
    return {
        "option_id": f"{N8}/{name}@T-6",
        "family_id": N8,
        "rule": name,
        "selection": "predicted_final@T-6",
        "description": f"plain rule {name}: the projected board's pick",
        "shrunk_per_100": shrunk,
        "return_per_100": raw,
        "ci_lo": raw - 31.5 if lo is None else lo,
        "ci_hi": raw + 44.0 if hi is None else hi,
        "ci_level": 0.95,
        "n": n,
        "n_unit": "races",
        "n_meetings": meetings,
        "variants_searched": variants,
        "licensed": False,
    }  # fmt: skip


def payload_of(race_id, buys: list[tuple[dict, list[tuple[str, str]]]], unmatched=()) -> dict:
    """The /best-bets payload of rules `buys` (row, its tickets) as best_bets.match lays it out:
    each ticket once under its best row, the other rows buying it as duplicates, tickets by that
    row's shrunk return."""
    buyers: dict[tuple[str, str], list[dict]] = {}
    for row, tickets in buys:
        for t in tickets:
            buyers.setdefault(t, []).append(row)
    key = lambda r: (-r["shrunk_per_100"], r["option_id"])  # noqa: E731
    entries = sorted(buyers.items(), key=lambda e: (key(min(e[1], key=key)), e[0]))
    bets = []
    for i, ((pool, combination), found) in enumerate(entries, 1):
        found = sorted(found, key=key)
        top = found[0]
        bets.append({
            "rank": i, "pool": pool, "combination": combination, "horses": None, **top,
            "highlight": "strong" if top["shrunk_per_100"] >= 100 else "muted",
            "duplicates": [dict(r) for r in found[1:]],
        })  # fmt: skip
    return payload(race_id, bets, unmatched=unmatched)


def expected_groups(buys) -> list[tuple[dict, set, list[str]]]:
    """(row, its ticket set, the option ids collapsed under it), from the rules themselves: one
    entry per distinct ticket set under its best row, by shrunk descending then option id."""
    ordered = sorted(buys, key=lambda b: (-b[0]["shrunk_per_100"], b[0]["option_id"]))
    out, seen = [], {}
    for row, tickets in ordered:
        key = frozenset(tickets)
        if key in seen:
            seen[key][2].append(row["option_id"])
            continue
        seen[key] = (row, set(tickets), [])
        out.append(seen[key])
    return out


def groups_of_payload(best: dict) -> list[tuple[dict, set, list[str]]]:
    """expected_groups of the rules behind a hand-written payload (each ticket under one entry,
    its duplicates' rows buying it too)."""
    rows: dict[str, dict] = {}
    tickets: dict[str, list] = {}
    for b in best["best_bets"]:
        for r in [b, *b["duplicates"]]:
            rows.setdefault(r["option_id"], r)
            tickets.setdefault(r["option_id"], []).append((b["pool"], b["combination"]))
    return expected_groups([(rows[o], tickets[o]) for o in rows])


# A spread whose tickets sit under three different top rows, its copy buying the same set, a
# single that ties another on shrunk, and a ticket of one rule only.
ROW_A = rule_row("a-quinella-12", 130.0, n=410, meetings=61, variants=12)
ROW_B = rule_row("b-quinella-13", 120.25, raw=118.0, lo=90.5, hi=150.0, n=222, meetings=35)
ROW_BOX = rule_row("box-123", 105.0, raw=99.0, lo=70.0, hi=133.0, n=300, meetings=48, variants=9)
ROW_COPY = rule_row("box-123-copy", 101.5, n=101, meetings=21)
ROW_PLACE = rule_row("place-10", 95.0, raw=97.5, n=640, meetings=90, variants=53)
ROW_WIN = rule_row("win-1", 95.0, raw=111.0, n=180, meetings=33, variants=53)
BOX = [("QUINELLA_PLACE", "1,2"), ("QUINELLA_PLACE", "1,10"), ("QUINELLA_PLACE", "2,10")]
SPREAD_BUYS = [
    (ROW_A, [("QUINELLA_PLACE", "1,2")]),
    (ROW_B, [("QUINELLA_PLACE", "1,10")]),
    (ROW_BOX, BOX),
    (ROW_COPY, list(reversed(BOX))),
    (ROW_PLACE, [("PLACE", "10")]),
    (ROW_WIN, [("WIN", "1")]),
]
SPREAD = payload_of(KYO3, SPREAD_BUYS)


# ---------------------------------------------------------------- rendering


def render_tab(tmp_path: Path, *payloads: dict) -> list:
    steps = [sp.call("renderBestBets", p, sp.FEED, SHADOW, {"now": sp.ms(NOW)}) for p in payloads]
    return [sp.soup(html) for html in sp.results(steps, tmp_path)]


def render_race(tmp_path: Path, *payloads, race=KYO3) -> list:
    steps = []
    for p in payloads:
        opts = {"now": sp.ms(NOW), "venue": "KYO", "race": race}
        if p is not None:
            opts["bestBets"] = p
        steps.append(sp.call("renderShadow", sp.FEED, SHADOW, opts))
    return [sp.soup(html) for html in sp.results(steps, tmp_path)]


def badges_by_row(page, race_id: str) -> dict[tuple[str, str], list]:
    block = sp.race_block(page, race_id)
    out = {}
    for pool_el in block.select("[data-pool]"):
        for row_el in pool_el.select("[data-combination]"):
            found = row_el.select("[data-best-rank]")
            if found:
                out[(pool_el["data-pool"], row_el["data-combination"])] = found
    return out


def ticket_cells(row_el) -> tuple[str, str]:
    """The odds-now and Model-p cells of a ticket element: the cell holding a decimal figure
    (or the first '-') and the cell holding a percent (or the second '-')."""
    cells = [sp.text(c) for c in row_el.find_all(["td", "dd", "span"], recursive=True)
             if not c.find(["td", "dd", "span"])]  # fmt: skip
    pct = [c for c in cells if re.fullmatch(r"\d+\.\d\s*%", c)]
    odds = [c for c in cells if re.match(r"\d+\.\d(?:\D|$)", c) and not c.endswith("%")]
    dashes = [c for c in cells if c == "-"]
    shown_odds = odds[0] if odds else (dashes.pop(0) if dashes else None)
    shown_p = pct[0] if pct else (dashes.pop(0) if dashes else None)
    return shown_odds, shown_p


def check_group(
    group, row: dict, tickets: set, also: list[str], rank: int | None, odds, where
) -> None:  # rank None: not checked
    got = {(t["data-best-pool"], t["data-best-combination"])
           for t in group.select("[data-best-pool][data-best-combination]")}  # fmt: skip
    assert got == tickets, (where, got)
    for t in group.select("[data-best-pool][data-best-combination]"):
        pool, combination = t["data-best-pool"], t["data-best-combination"]
        here = f"{where} {pool} {combination}"
        horses = {int(h) for h in combination.split(",")}
        assert horses <= {int(x) for x in re.findall(r"\d+", sp.text(t))}, (here, sp.text(t))
        shown_odds, shown_p = ticket_cells(t)
        o = odds.get((pool, combination))
        if o is None:
            assert shown_odds == "-", (here, shown_odds)
        else:
            assert shown_odds and re.findall(r"\d+\.\d+", shown_odds)[:1] == [f"{o:.1f}"], (
                here, shown_odds)  # fmt: skip
        p = p_model_of(pool, combination)
        if p is None:
            assert shown_p == "-", (here, shown_p)
        else:
            m = re.fullmatch(r"(\d+\.\d)\s*%", shown_p or "")
            assert m and abs(float(m.group(1)) - p * 100) <= 0.05 + 1e-9, (here, shown_p)
    assert near(sp.text(sp.cell(group, "shrunk")), row["shrunk_per_100"]), where
    assert near(sp.text(sp.cell(group, "raw")), row["return_per_100"]), where
    ci = sp.text(sp.cell(group, "ci"))
    assert near(ci, row["ci_lo"]) and near(ci, row["ci_hi"]), (where, ci)
    assert row["n"] in numbers(sp.text(sp.cell(group, "bets"))), where
    assert row["n_meetings"] in numbers(sp.text(sp.cell(group, "meetings"))), where
    assert row["variants_searched"] in numbers(sp.text(sp.cell(group, "variants"))), where
    assert row["description"] in sp.text(sp.cell(group, "rule")), where
    marks = group.select("[data-highlight]")
    assert marks, where
    tone = "strong" if row["shrunk_per_100"] >= 100 else "muted"
    assert marks[0]["data-highlight"] == tone, (where, marks[0])
    assert rank is None or rank in numbers(sp.text(marks[0])), (where, sp.text(marks[0]))
    for other in also:
        assert other in sp.text(group), (where, other)


def check_tab(page, buys_or_groups, odds, venue="KYO") -> None:
    tabs = page.select(f'[data-best-venue="{venue}"]')
    assert len(tabs) == 1, page
    groups = tabs[0].select("[data-best-group]")
    expected = buys_or_groups[:15]
    assert [g["data-best-group"] for g in groups] == [row["option_id"] for row, _, _ in expected]
    for i, (group, (row, tickets, also)) in enumerate(zip(groups, expected, strict=True), 1):
        check_group(group, row, tickets, also, i, odds, f"group {i} {row['option_id']}")
    shown = tabs[0].select("[data-best-shown]")
    assert len(shown) == 1, tabs[0]
    assert len(expected) in numbers(sp.text(shown[0])), sp.text(shown[0])
    if len(buys_or_groups) > 15:
        assert len(buys_or_groups) in numbers(sp.text(shown[0])), sp.text(shown[0])


# ---------------------------------------------------------------- tests


@needs_node
def test_the_tab_lists_each_rule_with_its_tickets_and_figures(tmp_path):
    pages = render_tab(tmp_path, BEST_1, BEST_2)
    odds = plain_odds(KYO3)
    for page, best in zip(pages, (BEST_1, BEST_2), strict=True):
        assert {e["data-best-race"] for e in page.select("[data-best-race]")} == {KYO3}
        check_tab(page, groups_of_payload(best), odds)
        tab = page.select('[data-best-venue="KYO"]')[0]
        count = tab.select("[data-unmatched-count]")
        if best["unmatched"]:
            assert len(count) == 1 and len(best["unmatched"]) in numbers(sp.text(count[0]))
        else:
            assert all(0 in numbers(sp.text(c)) for c in count), count
        assert not tab.select("[data-unmatched]")
        html = str(page)
        assert not sp.stake_words_in(html), sorted(set(sp.stake_words_in(html)))
        assert not sp.AMOUNT_INPUTS.search(html)
    # BEST_1's rank 1 has two duplicate rows buying the same single ticket: one entry, not three
    first = pages[0].select("[data-best-group]")
    assert len(first) == len(BEST_1["best_bets"])
    assert first[0]["data-best-group"] == BEST_1["best_bets"][0]["option_id"]


@needs_node
def test_a_spread_is_one_entry_with_every_ticket_its_rule_buys(tmp_path):
    (page,) = render_tab(tmp_path, SPREAD)
    expected = expected_groups(SPREAD_BUYS)
    # worked by hand: A, B, the box (its copy collapsed under it), then the tie by option id
    assert [r["option_id"] for r, _, _ in expected] == [
        ROW_A["option_id"], ROW_B["option_id"], ROW_BOX["option_id"],
        ROW_PLACE["option_id"], ROW_WIN["option_id"],
    ]  # fmt: skip
    # the box's three tickets sit under three different top rows in the payload
    tops = {(b["pool"], b["combination"]): b["option_id"] for b in SPREAD["best_bets"]}
    assert {tops[t] for t in BOX} == {ROW_A["option_id"], ROW_B["option_id"], ROW_BOX["option_id"]}
    check_tab(page, expected, plain_odds(KYO3))
    box = page.select(f'[data-best-group="{ROW_BOX["option_id"]}"]')
    assert len(box) == 1
    assert len(box[0].select("[data-best-pool][data-best-combination]")) == len(BOX)
    assert ROW_COPY["option_id"] in sp.text(box[0])
    assert not page.select(f'[data-best-group="{ROW_COPY["option_id"]}"]')


@needs_node
def test_rules_with_identical_ticket_sets_collapse_under_the_best_row(tmp_path):
    """Three rows buy the same two tickets: one entry under the best, whatever the payload's
    ticket order; a fourth buying one of the two only keeps its own entry."""
    tickets = [("WIN", "2"), ("PLACE", "2")]
    best_row = rule_row("same-best", 112.0, n=260, meetings=44)
    buys = [
        (rule_row("same-mid", 108.0), list(reversed(tickets))),
        (best_row, tickets),
        (rule_row("same-low", 64.0), tickets),
        (rule_row("one-of-them", 90.0, n=130, meetings=27), [("WIN", "2")]),
    ]
    (page,) = render_tab(tmp_path, payload_of(KYO3, buys))
    expected = expected_groups(buys)
    assert [len(also) for _, _, also in expected] == [2, 0]
    check_tab(page, expected, plain_odds(KYO3))
    groups = page.select("[data-best-group]")
    assert [g["data-best-group"] for g in groups] == [
        best_row["option_id"],
        f"{N8}/one-of-them@T-6",
    ]


@needs_node
def test_more_than_fifteen_rules_draw_the_best_fifteen(tmp_path):
    rng = random.Random(20261129)
    values = rng.sample(range(5000, 15000), 19)
    horses = list(range(1, 19))
    buys = [
        (rule_row(f"r{i:02d}", v / 100, n=100 + i, meetings=20 + i, variants=i + 1),
         [("WIN" if i % 2 else "PLACE", str(horses[i]))])
        for i, v in enumerate(values[:18])
    ]  # fmt: skip
    spread = [("QUINELLA_PLACE", "1,2"), ("QUINELLA_PLACE", "1,10"), ("WIN", "5")]
    buys.append((rule_row("spread", values[18] / 100), spread))
    rng.shuffle(buys)
    best = payload_of(KYO3, buys)
    (page,) = render_tab(tmp_path, best)
    expected = expected_groups(buys)
    assert len(expected) == 19
    top = sorted(buys, key=lambda b: -b[0]["shrunk_per_100"])[:15]
    drawn = [g["data-best-group"] for g in page.select("[data-best-group]")]
    assert drawn == [r["option_id"] for r, _ in top]
    check_tab(page, expected, plain_odds(KYO3))
    left_out = {r["option_id"] for r, _ in buys} - set(drawn)
    assert len(left_out) == 4 and not left_out & set(drawn)


@needs_node
def test_unmatched_rows_are_a_count_and_no_list(tmp_path):
    ids = [f"japan-82-family-l/L{i}:TRIO:threshold_{i}.0" for i in range(1, 4)]
    with_three = payload_of(KYO3, SPREAD_BUYS, unmatched=ids)
    with_one = payload_of(KYO3, SPREAD_BUYS, unmatched=ids[:1])
    for page, n in zip(render_tab(tmp_path, with_three, with_one), (3, 1), strict=True):
        count = page.select("[data-unmatched-count]")
        assert len(count) == 1, page
        assert n in numbers(sp.text(count[0])), sp.text(count[0])
        assert not page.select("[data-unmatched]")
        for oid in ids:
            assert oid not in str(page), oid


@needs_node
def test_a_tab_without_a_next_race_draws_no_bet_and_feed_text_is_escaped(tmp_path):
    hostile = copy.deepcopy(BEST_2)
    said = '<script>alert("x")</script> & <marquee>loud</marquee>'
    hostile["best_bets"][0]["description"] = said
    empty = payload(None, [], venue="TOK")
    tab, gone = render_tab(tmp_path, hostile, empty)
    assert not tab.select("script") and not tab.select("marquee")
    first = tab.select("[data-best-group]")[0]
    assert first["data-best-group"] == hostile["best_bets"][0]["option_id"]
    assert said in sp.text(sp.cell(first, "rule"))
    assert len(gone.select('[data-best-venue="TOK"]')) == 1
    assert not gone.select("[data-best-group]") and not gone.select("[data-best-race]")
    assert not gone.select("[data-best-pool]")


@needs_node
@pytest.mark.parametrize("name", sorted(PAYLOADS))
def test_the_race_page_badges_the_top_three_in_two_colours(tmp_path, name):
    best = PAYLOADS[name]
    page, other_race, no_payload = render_race(
        tmp_path, best, payload(KYO10, best["best_bets"]), None
    )
    badges = badges_by_row(page, KYO3)
    top = best["best_bets"][:3]
    assert set(badges) == {(b["pool"], b["combination"]) for b in top}, badges
    tone_classes: dict[str, set] = {"strong": set(), "muted": set()}
    for b in top:
        found = badges[(b["pool"], b["combination"])]
        assert len(found) == 1, found
        badge = found[0]
        assert badge["data-best-rank"] == str(b["rank"])
        assert str(b["rank"]) in sp.text(badge)
        tone = "strong" if b["shrunk_per_100"] >= 100 else "muted"
        assert badge.get("data-highlight") == tone, (b, badge)
        assert not badge.get("style")
        tone_classes[tone].add(tuple(sorted(sp.classes(badge))))
    for tone, seen in tone_classes.items():
        assert len(seen) <= 1, (tone, seen)
    if tone_classes["strong"] and tone_classes["muted"]:
        assert tone_classes["strong"] != tone_classes["muted"]
    rules = page.select("[data-best-rule]")
    assert rules and sp.text(rules[0]), "the page states the selection rule beside the badges"
    assert not badges_by_row(other_race, KYO3), "a payload of another race badges nothing"
    assert not badges_by_row(no_payload, KYO3)
    html = str(page)
    assert not sp.stake_words_in(html), sorted(set(sp.stake_words_in(html)))


@needs_node
def test_strong_and_muted_badges_look_different(tmp_path):
    """BEST_1 has two strong (131.4, 100.0) and one muted (99.6); BEST_2 one strong, two muted."""
    pages = render_race(tmp_path, BEST_1, BEST_2)
    strong, muted = set(), set()
    for page in pages:
        for found in badges_by_row(page, KYO3).values():
            key = tuple(sorted(sp.classes(found[0])))
            (strong if found[0].get("data-highlight") == "strong" else muted).add(key)
    assert len(strong) == 1 and len(muted) == 1, (strong, muted)
    assert strong != muted


BEST_ROUTE_OLD = r'const key = /(^|\/)shadow-feed(\?|$)/.test(u) ? "shadow"'
BEST_ROUTE_NEW = (
    r'const key = /(^|\/)best-bets(\?|$)/.test(u) ? "best" : '
    r'/(^|\/)shadow-feed(\?|$)/.test(u) ? "shadow"'
)


@needs_node
def test_the_page_polls_the_selected_venues_best_bets_and_badges_its_race(tmp_path, monkeypatch):
    assert BEST_ROUTE_OLD in sp.HARNESS
    monkeypatch.setattr(sp, "HARNESS", sp.HARNESS.replace(BEST_ROUTE_OLD, BEST_ROUTE_NEW))
    servers = {
        "plain": {"feed": sp.FEED, "etag": '"p1"'},
        "shadow": {"feed": SHADOW, "etag": '"s1"'},
        "best": {"feed": BEST_1, "etag": '"b1"'},
    }
    out = sp.run_js([{"fire": 5000}, {"fire": 5000}], tmp_path, servers=servers, browser=True)
    urls = [r["url"] for step in out["results"] for r in step["requests"]]
    asked = [u for u in urls if re.search(r"(^|/)best-bets\?", u)]
    assert asked, urls
    assert any(re.search(r"[?&]venue=KYO(&|$)", u) for u in asked), asked
    page = sp.soup(out["results"][-1]["shadow"])
    badges = badges_by_row(page, KYO3)  # KYO 3 is KYO's next race at NOW, the default draw
    assert set(badges) == {(b["pool"], b["combination"]) for b in BEST_1["best_bets"][:3]}


# ---------------------------------------------------------------- by pool (#817)
#
# Contract pinned for #817: a payload with `by_pool` ([{"pool", "entries"}], test_best_bets.py)
# is drawn as one section per pool, in the payload's order, each an element carrying
# `data-best-pool="<pool>"` (and no `data-best-combination`: that is a ticket's). Each section
# holds its pool's entries as `data-best-group` elements with the figures, tickets and rule text
# of today's entries; the page draws every entry it is given (the payload cut each pool at 15).
# A pool with no entry has no section. The race page's badges still read the flat `best_bets`.


def pool_entry(name: str, shrunk: float, tickets: list[tuple[str, str]], also=(), **kw) -> dict:
    def ticket(pool: str, combination: str) -> dict:
        horses = [{"no": int(h), "name": None} for h in combination.split(",")]
        return {"pool": pool, "combination": combination, "horses": horses}

    return {
        **rule_row(name, shrunk, **kw),
        "highlight": "strong" if shrunk >= 100 else "muted",
        "tickets": [ticket(p, c) for p, c in tickets],
        "also": [{"option_id": o, "shrunk_per_100": shrunk - 5.5} for o in also],
    }


def pool_payload() -> tuple[dict, list[tuple[str, list[dict]]]]:
    horses = ["1", "2", "5", "10"]
    win = [
        pool_entry(f"win-{i:02d}", 141.0 - 4.25 * i, [("WIN", horses[i % 4])], n=120 + i)
        for i in range(15)
    ]
    pair = lambda i: f"{horses[i % 4]},{horses[(i + 1) % 4]}"  # noqa: E731
    exacta = [
        pool_entry(f"exacta-{i:02d}", 90.0 - 1.5 * i, [("FORECAST", pair(i))],
                   meetings=25 + i, variants=8 + i)
        for i in range(15)
    ]  # fmt: skip
    pools = [
        ("WIN", win),
        ("PLACE", [pool_entry("place-10", 97.5, [("PLACE", "10")], n=640, meetings=90)]),
        ("QUINELLA_PLACE", [
            pool_entry("box-123", 105.0, BOX, also=[ROW_COPY["option_id"]], n=300, meetings=48),
            pool_entry("wide-12", 62.0, [("QUINELLA_PLACE", "1,2")]),
        ]),
        ("FORECAST", exacta),
        ("Other", [pool_entry("unlabelled-win-5", 120.0, [("WIN", "5")], n=222, meetings=35)]),
    ]  # fmt: skip
    best = {
        **payload(KYO3, BEST_1["best_bets"]),
        "by_pool": [{"pool": p, "entries": e} for p, e in pools],
    }
    return best, pools


@needs_node
def test_the_page_draws_one_section_per_pool(tmp_path):
    best, pools = pool_payload()
    odds = plain_odds(KYO3)
    page = render_tab(tmp_path, best)[0]
    (tab,) = page.select('[data-best-venue="KYO"]')
    sections = tab.select("[data-best-pool]:not([data-best-combination])")
    # one section per pool with entries, in the payload's order; PLACE etc. with none are absent
    assert [s["data-best-pool"] for s in sections] == [p for p, _ in pools]
    absent = {"QUINELLA", "TRIO", "TIERCE", "BRACKET_QUINELLA"}
    assert not absent & {s["data-best-pool"] for s in sections}
    for section, (pool, entries) in zip(sections, pools, strict=True):
        groups = section.select("[data-best-group]")
        assert [g["data-best-group"] for g in groups] == [e["option_id"] for e in entries], pool
        for group, entry in zip(groups, entries, strict=True):
            tickets = {(t["pool"], t["combination"]) for t in entry["tickets"]}
            also = [a["option_id"] for a in entry["also"]]
            check_group(group, entry, tickets, also, None, odds, f"{pool} {entry['option_id']}")
    # every entry is in exactly one section, and none is drawn outside one: 15 + 1 + 2 + 15 + 1
    drawn = [g["data-best-group"] for g in tab.select("[data-best-group]")]
    assert len(drawn) == 34 == len(set(drawn))
    assert drawn == [g["data-best-group"] for s in sections for g in s.select("[data-best-group]")]
    # the tickets keep their own pool inside a section
    for section in sections[:4]:
        for t in section.select("[data-best-pool][data-best-combination]"):
            assert t["data-best-pool"] == section["data-best-pool"]
    html = str(page)
    assert not sp.stake_words_in(html), sorted(set(sp.stake_words_in(html)))
    assert not sp.AMOUNT_INPUTS.search(html)
    # the race page's badges are still the first three of the flat list
    (race_page,) = render_race(tmp_path, best)
    badges = badges_by_row(race_page, KYO3)
    assert set(badges) == {(b["pool"], b["combination"]) for b in best["best_bets"][:3]}
    # a payload with no entries in any pool has no section and no group
    empty = {**best, "by_pool": []}
    (bare,) = render_tab(tmp_path, empty)
    assert not bare.select("[data-best-pool]:not([data-best-combination])")


# ---------------------------------------------------------------- the checkpoint (#818)


def at_checkpoint(checkpoint: int, frozen: bool, measured: str, cells: str | None) -> dict:
    return {
        **copy.deepcopy(BEST_1),
        "checkpoint_min": checkpoint,
        "frozen": frozen,
        "measured_at": measured,
        "cells": cells,
    }


CHECKPOINT_PAYLOADS = [  # (payload, its checkpoint, the measured-at note's figures or None)
    (at_checkpoint(11, False, "T-11", None), 11, None),
    (at_checkpoint(6, False, "T-6", None), 6, None),
    (at_checkpoint(2, True, "T-6", "logged: 7 days"), 2, ("T-6", "logged: 7 days")),
    (at_checkpoint(3, True, "T-6", "logged: 12 days"), 3, ("T-6", "logged: 12 days")),  # T-3
]
T_TOKEN = re.compile(r"\bT-(\d+)\b")


@needs_node
def test_the_page_names_the_checkpoint_and_the_measured_at_note(tmp_path):
    pages = render_tab(tmp_path, *(p for p, _, _ in CHECKPOINT_PAYLOADS))
    for page, (best, checkpoint, note) in zip(pages, CHECKPOINT_PAYLOADS, strict=True):
        where = f"T-{checkpoint}"
        (tab,) = page.select('[data-best-venue="KYO"]')
        marks = tab.select("[data-best-checkpoint]")
        assert len(marks) == 1, (where, marks)
        assert set(T_TOKEN.findall(sp.text(marks[0]))) == {str(checkpoint)}, (
            where, sp.text(marks[0]))  # fmt: skip
        whole = sp.text(tab)
        assert not {"10", "5"} & set(T_TOKEN.findall(whole)), (where, whole)  # v1's checkpoints
        measured = tab.select("[data-best-measured]")
        if note is not None:
            assert len(measured) == 1, (where, measured)
            said = sp.text(measured[0])
            assert note[0] in said, (where, said)
            assert note[1] in said, (where, said)
        # the bets are drawn as before at every checkpoint
        check_tab(page, groups_of_payload(best), plain_odds(KYO3))
    # with the owner's T-3 the page never names a fixed T-2
    t3 = sp.text(pages[3].select('[data-best-venue="KYO"]')[0])
    assert "2" not in T_TOKEN.findall(t3), t3
    # the logged-days note follows the payload, not a fixed text
    notes = [sp.text(p.select("[data-best-measured]")[0]) for p in pages[2:]]
    assert "7 days" in notes[0] and "12 days" in notes[1] and "12 days" not in notes[0]


# ---------------------------------------------------------------- plans (#820)
#
# With `plans` in the payload (test_best_bets.py: one entry per upcoming race, ranked, each
# {"race_no", "race_id", "post_utc", "checkpoint_min", "plan", "reason"}), the tab draws ONE element
# `data-best-plans` before any pool section, holding one element `data-best-plan="<race_id>"` per
# entry in the payload's order (each race once). A plan's element holds:
# - one element per ticket, `data-plan-ticket` with `data-plan-pool` and `data-plan-combination`
#   (the ticket's numbers in its text); never `data-best-pool`, which marks the pool sections;
# - the cost, an element `data-plan-cost` whose text holds cost_yen (thousands separators allowed);
# - the plan row's shrunk return per 100 yen in a `data-col="shrunk"` cell;
# - when the plan's `provisional` is true, one element `data-plan-provisional` whose text says
#   "provisional"; none when it is false.
# An entry without a plan draws no ticket and shows its `reason` (escaped like every feed text).
# The plans section carries no inline style (no colour by value), and the tab keeps the stake-word
# and no-input rules. A payload without `plans` draws no plan element.


def plan_entry(no: int, shrunk: float | None, pool=None, tickets=(), *, cover_n=None, k=None,
               provisional=True, reason=None) -> dict:  # fmt: skip
    race_id = sp.rid("KYO", no)
    plan = None
    if shrunk is not None:
        bracket = pool == "BRACKET_QUINELLA"
        plan = {
            "pool": pool,
            "cover_n": cover_n,
            "k": k,
            "option_id": f"japan-plans-v1-provisional/{pool}|cover{cover_n}|k{k}@T-11",
            "shrunk_per_100": shrunk,
            "return_per_100": shrunk + 12.5,
            "ci_lo": shrunk - 30.0,
            "ci_hi": shrunk + 52.0,
            "ci_level": 0.95,
            "n": 310 + no,
            "n_meetings": 44 + no,
            "variants_searched": 344,
            "provisional": provisional,
            "tickets": [
                {
                    "pool": pool,
                    "combination": c,
                    "horses": None
                    if bracket
                    else [{"no": int(h), "name": f"Runner {h}"} for h in c.split(",")],
                }
                for c in tickets
            ],  # fmt: skip
            "cost_yen": 1000 * len(tickets),
        }
    return {
        "race_no": no,
        "race_id": race_id,
        "post_utc": sp.utc_text(sp.jst(10, 10) + timedelta(minutes=35 * (no - 3))),
        "checkpoint_min": 11,
        "plan": plan,
        "reason": reason,
    }


PLAN_ENTRIES = [
    plan_entry(5, 140.0, "WIN", ("7", "9"), k=2.0),
    plan_entry(3, 120.5, "QUINELLA", ("1,2", "1,10", "2,10"), cover_n=2, k=1.25),
    plan_entry(10, 101.0, "BRACKET_QUINELLA", ("3,8", "8,8"), cover_n=3, k=1.5,
               provisional=False),
    plan_entry(4, None, reason="no member inputs <b>for this race</b>"),
    plan_entry(7, None, reason="no board captured yet"),
]  # fmt: skip


def plans_payload(entries=PLAN_ENTRIES) -> dict:
    best, _ = pool_payload()
    return {**best, "plans": copy.deepcopy(entries)}


@needs_node
def test_the_page_draws_plans_before_the_pool_sections_with_the_provisional_label(tmp_path):
    best = plans_payload()
    shuffled = plans_payload([PLAN_ENTRIES[i] for i in (2, 0, 4, 1, 3)])  # the payload's order
    bare, _ = pool_payload()  # an older payload: no `plans` key
    page, other, without = render_tab(tmp_path, best, shuffled, bare)
    for got, entries in ((page, PLAN_ENTRIES), (other, shuffled["plans"])):
        (tab,) = got.select('[data-best-venue="KYO"]')
        sections = tab.select("[data-best-plans]")
        assert len(sections) == 1, sections
        plans = tab.select("[data-best-plan]")
        assert [p["data-best-plan"] for p in plans] == [e["race_id"] for e in entries]
        assert all(any(up is sections[0] for up in p.parents) for p in plans)
        # before every pool section: document order
        order = {id(el): i for i, el in enumerate(tab.find_all(True))}
        pools = tab.select("[data-best-pool]:not([data-best-combination])")
        assert pools, "the pool sections are still drawn"
        assert order[id(sections[0])] < min(order[id(s)] for s in pools)
        assert max(order[id(p)] for p in plans) < min(order[id(s)] for s in pools)
        for el, entry in zip(plans, entries, strict=True):
            where = entry["race_id"]
            plan = entry["plan"]
            tickets = el.select("[data-plan-ticket]")
            if plan is None:
                assert not tickets, where
                assert entry["reason"] in sp.text(el), (where, sp.text(el))
                assert not el.select("b"), where  # the reason is escaped text
                assert not el.select("[data-plan-provisional]"), where
                continue
            got_tickets = [(t["data-plan-pool"], t["data-plan-combination"]) for t in tickets]
            assert got_tickets and set(got_tickets) == {
                (plan["pool"], t["combination"]) for t in plan["tickets"]
            }, (where, got_tickets)
            assert len(got_tickets) == len(plan["tickets"]), where
            for t in tickets:
                numbers_shown = {int(x) for x in re.findall(r"\d+", sp.text(t))}
                assert {int(h) for h in t["data-plan-combination"].split(",")} <= numbers_shown
            (cost,) = el.select("[data-plan-cost]")
            assert plan["cost_yen"] in numbers(sp.text(cost).replace(",", "")), sp.text(cost)
            assert near(sp.text(sp.cell(el, "shrunk")), plan["shrunk_per_100"]), where
            marks = el.select("[data-plan-provisional]")
            if plan["provisional"]:
                assert len(marks) == 1, (where, marks)
                assert "provisional" in sp.text(marks[0]).lower(), (where, sp.text(marks[0]))
            else:
                assert not marks, (where, marks)
        assert "style=" not in str(sections[0]).lower()
        html = str(got)
        assert not sp.stake_words_in(html), sorted(set(sp.stake_words_in(html)))
        assert not sp.AMOUNT_INPUTS.search(html)
    # a payload without plans draws none, and its pool sections as before
    (tab,) = without.select('[data-best-venue="KYO"]')
    assert not tab.select("[data-best-plan]") and not tab.select("[data-best-plans]")
    assert tab.select("[data-best-pool]:not([data-best-combination])")
