"""The log-day health metric and health lines (ticket #25).

The gap metric is the #34 criterion: no gap over 2 minutes inside T-20. For a race, the window is
[post - within_min, post] (both ends closed), and its gap is the longest stretch inside it without
a capture: from the window start to the first capture, between captures, and from the last capture
to the post. A race with no capture inside its window has the whole window as its gap.

A health line: `<venue> snapshots=N rows=N failures=N wrong_meeting=N max_gap_t20_s=N
stopped=<reason>`, with `<date> ` in front when the date is given; max_gap_t20_s is in whole
seconds, `-` when the venue has no post time, from tier 1's rows only; with tier 2 on (ticket #130)
the line ends ` tier2_skipped=N`, the venue's tier-2 grid points not captured; with the source
given (ticket #38) it ends ` source=<key>` (`jra`, `nar`). Ticket #801 adds, after
tier2_skipped and before source=: given `pools`, ` pool_gap_t20_s=<POOL>:<s>,...` (each pool's
largest gap inside T-20 over the venue's races, whole seconds, by the metric above on that pool's
rows) and ` pool_totals=<n>/<m>` (m the venue's pool captures, distinct race, pool and snapshot
instant; n those with a pool-total row); with tier 2 on, ` tier2_t20=N` (its captures inside T-20:
distinct race and instant of its pools' rows); with cards on, ` cards=<captured>/<due>`
(VenueSummary's: the card points captured on time, of the races with a post time x the grid
values). A venue that logged 0 rows, stopped other than
'ended', or whose max_gap_t20_s is over 120, and every venue of a day with a block (#387: a
403/429 this run or in the block marker it resumed from; DaySummary.blocks), also gets
`ALERT [<date> ]<venue> [source=<key> ]<reasons>`.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from datetime import date, datetime, timedelta
from typing import Any

from horsetrack.countries.japan.jra.capture import TIER2_POOLS
from horsetrack.countries.japan.logger.schedule import DaySummary, VenueSummary
from horsetrack.countries.japan.odds_log import POOL_TOTAL, _instant

MAX_GAP_S = 120  # the #34 criterion: no gap over 2 minutes inside T-20
WITHIN_MIN = 20


def gaps_inside(
    rows: Iterable[Mapping[str, Any]],
    post_times: Mapping[str, datetime],
    within_min: int = WITHIN_MIN,
) -> dict[str, float]:
    """race_id -> the longest gap in seconds inside [post - within_min, post], for every race of
    `post_times`. Rows of a race without a post time, or without a readable snapshot_utc, do not
    count; neither do captures outside the race's window."""
    window = timedelta(minutes=within_min)
    seen: dict[str, set[datetime]] = {race_id: set() for race_id in post_times}
    for row in rows:
        race_id = row.get("race_id")
        if race_id not in seen:
            continue
        at = _instant(row.get("snapshot_utc"))
        if at is not None and post_times[race_id] - window <= at <= post_times[race_id]:
            seen[race_id].add(at)
    out = {}
    for race_id, times in seen.items():
        post = post_times[race_id]
        edges = [post - window, *sorted(times), post]
        out[race_id] = max((b - a).total_seconds() for a, b in zip(edges, edges[1:], strict=False))
    return out


def _venue_of(race_id: str) -> str | None:
    """The venue of a race_id jra:<YYYY-MM-DD>:<VENUE>:<NN>; None when it is not of that shape."""
    parts = str(race_id).split(":")
    return parts[2] if len(parts) == 4 else None


def _alert_reasons(
    v: VenueSummary, gap_s: int | None, blocks: list[int | None] | None = None
) -> list[str]:
    reasons = []
    if v.rows == 0:
        reasons.append("logged 0 rows")
    if v.stopped != "ended":
        reasons.append(f"stopped early: {v.stopped or 'no stop reason'}")
    if gap_s is not None and gap_s > MAX_GAP_S:
        reasons.append(f"max_gap_t20_s={gap_s} over {MAX_GAP_S}")
    if blocks:
        statuses = ",".join(str(s) for s in blocks if s is not None)
        reasons.append(f"blocked {len(blocks)}x" + (f" (HTTP {statuses})" if statuses else ""))
    return reasons


def _pool_fields(
    rows: list[Mapping[str, Any]],
    posts: Mapping[str, datetime],
    pools: Sequence[str],
    v: VenueSummary,
    within_min: int = WITHIN_MIN,
) -> str:
    """#801's tokens of a venue's line: with `pools`, each pool's largest gap inside T-20 and the
    pool-total rows per capture; with tier 2 on, its captures inside T-20; with cards on, the
    card points captured against those due."""
    out = []
    if pools:
        by_pool: dict[str, list[Mapping[str, Any]]] = {p: [] for p in pools}
        for row in rows:
            if row.get("pool") in by_pool:
                by_pool[row["pool"]].append(row)
        gaps = []
        for pool, mine in by_pool.items():
            worst = gaps_inside(mine, posts, within_min).values()
            gaps.append(f"{pool}:{round(max(worst)) if worst else '-'}")
        out.append(f" pool_gap_t20_s={','.join(gaps)}")
        captures, totals = set(), set()
        for pool, mine in by_pool.items():
            for row in mine:
                key = (row.get("race_id"), pool, _instant(row.get("snapshot_utc")))
                captures.add(key)
                if row.get("combination") == POOL_TOTAL:
                    totals.add(key)
        out.append(f" pool_totals={len(totals)}/{len(captures)}")
    if v.tier2_skipped is not None:
        window = timedelta(minutes=within_min)
        inside = set()
        for row in rows:
            post, at = posts.get(row.get("race_id")), _instant(row.get("snapshot_utc"))
            if row.get("pool") in TIER2_POOLS and post and at and post - window <= at <= post:
                inside.add((row["race_id"], at))
        out.append(f" tier2_t20={len(inside)}")
    if v.cards_due is not None:
        out.append(f" cards={v.cards_captured or 0}/{v.cards_due}")
    return "".join(out)


def health_lines(
    summary: DaySummary,
    rows_by_venue: Mapping[str, Iterable[Mapping[str, Any]]],
    post_times: Mapping[str, datetime],
    *,
    race_date: date | None = None,
    source: str | None = None,
    pools: Sequence[str] | None = None,
) -> list[str]:
    """One health line per venue of `summary`, each followed by its ALERT line when it has one.
    `post_times` is race_id -> aware UTC post, for any venue: each venue's races are picked out by
    the venue in their race_id. With `source`, every line names it. `rows_by_venue` may hold
    every pool's rows (#801): max_gap_t20_s is tier 1's, and `pools` names the pools whose gaps
    and pool totals the line gives."""
    head = f"{race_date.isoformat()} " if race_date is not None else ""
    tail = f" source={source}" if source is not None else ""
    lines = []
    for venue, v in summary.venues.items():
        posts = {rid: at for rid, at in post_times.items() if _venue_of(rid) == venue}
        rows = list(rows_by_venue.get(venue, ()))
        tier1 = [row for row in rows if row.get("pool") not in TIER2_POOLS]
        gaps = gaps_inside(tier1, posts)
        gap_s = round(max(gaps.values())) if gaps else None
        lines.append(
            f"{head}{venue} snapshots={v.snapshots} rows={v.rows} failures={v.failures}"
            f" wrong_meeting={v.wrong_meeting} max_gap_t20_s={'-' if gap_s is None else gap_s}"
            f" stopped={v.stopped or '-'}"
            + (f" tier2_skipped={v.tier2_skipped}" if v.tier2_skipped is not None else "")
            + _pool_fields(rows, posts, pools or (), v)
            + tail
        )
        reasons = _alert_reasons(v, gap_s, summary.blocks)
        if reasons:
            lines.append(f"ALERT {head}{venue}{tail} {'; '.join(reasons)}")
    return lines
