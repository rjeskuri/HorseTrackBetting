"""Compare two runs of the Win return study (#1294's protocol; #1328: v2 against v3).

Reads each run's exported tables (`<prefix>-{returns,log_loss,nulls,dropped,bets}.parquet`, the
prefix being the private report's path without `.md`) and writes a private report through
`write_report` (built on licensed sources: never inside the repository, D21): the headline returns,
the paired winner log loss, the matched nulls, the dropped races, and per variant the races whose
bet set changed, the paired return difference (new - old per ¥100, meeting-clustered bootstrap) and
the share of races whose board price at d moved, by year. Prints only the report's path.

Usage: uv run python scripts/compare_win_return.py <old-prefix> <new-prefix> <out.md>
"""

import sys

import numpy as np
import pandas as pd

from horsetrack.core.eval.reports import write_report

SOURCES = ("jravan", "jrdb", "teamnave")
KEY = ["model", "decision", "price"]
REPS = 2000
YEARS = range(2021, 2027)


def _read(prefix: str, name: str) -> pd.DataFrame:
    return pd.read_parquet(f"{prefix}-{name}.parquet")


def _pairs(table: pd.DataFrame, a: str, b: str) -> set:
    return set(zip(table[a], table[b], strict=True))


def _md(table: pd.DataFrame) -> str:
    """A Markdown table (no tabulate dependency)."""
    head = "| " + " | ".join(map(str, table.columns)) + " |"
    rule = "|" + "---|" * len(table.columns)
    body = ["| " + " | ".join(map(str, row)) + " |" for row in table.itertuples(index=False)]
    return "\n".join([head, rule, *body])


def _all(table: pd.DataFrame) -> pd.DataFrame:
    return table[table.period == "all"]


def _headline(old: str, new: str) -> list[str]:
    cols = ["n_bets", "n_races", "return_per_100", "lo", "hi"]
    r2, r3 = _read(old, "returns"), _read(new, "returns")
    m = _all(r2)[KEY + cols].merge(_all(r3)[KEY + cols], on=KEY, suffixes=("_old", "_new"))
    m["delta"] = m.return_per_100_new - m.return_per_100_old
    lk, lc = ["model", "decision", "baseline"], ["races", "gain", "lo", "hi"]
    l2, l3 = _read(old, "log_loss"), _read(new, "log_loss")
    ll = _all(l2)[lk + lc].merge(_all(l3)[lk + lc], on=lk, suffixes=("_old", "_new"))
    nk = ["null", "model", "decision", "price"]

    def nulls(prefix: str) -> pd.DataFrame:
        t = _all(_read(prefix, "nulls"))
        return t.groupby(nk, as_index=False)[["return_per_100", "n_bets"]].mean()

    nn = nulls(old).merge(nulls(new), on=nk, suffixes=("_old", "_new"))
    d2, d3 = _read(old, "dropped"), _read(new, "dropped")
    by = ["decision", "reason"]
    dc = (
        d2.groupby(by)
        .size()
        .rename("old")
        .to_frame()
        .join(d3.groupby(by).size().rename("new"), how="outer")
        .fillna(0)
        .astype(int)
        .reset_index()
    )
    s2, s3 = _pairs(d2, "decision", "race_id"), _pairs(d3, "decision", "race_id")
    return [
        "## Returns per ¥100, all quarters", "", _md(m.round(3)), "",
        "## Paired winner log-loss gain, all quarters", "", _md(ll.round(5)),
        "",
        "## Nulls, all quarters (mean over seeds)", "", _md(nn.round(3)), "",
        "## Dropped races", "", _md(dc), "",
        f"dropped in old only: {len(s2 - s3)}; in new only: {len(s3 - s2)}", "",
    ]  # fmt: skip


def _paired(g2: pd.DataFrame, g3: pd.DataFrame, rng: np.random.Generator) -> tuple:
    """New - old return per ¥100 over the races either run bet (a race not bet nets 0),
    meetings resampled together."""

    def net(g: pd.DataFrame) -> pd.DataFrame:
        return g.groupby("race_id").agg(st=("stake", "sum"), rc=("received", "sum"))

    j = (
        net(g2)
        .merge(net(g3), how="outer", left_index=True, right_index=True, suffixes=("2", "3"))
        .fillna(0.0)
    )
    meeting = pd.concat([g2, g3]).drop_duplicates("race_id").set_index("race_id").meeting_id
    j["meeting"] = meeting.reindex(j.index).to_numpy()
    per = j.groupby("meeting")[["st2", "rc2", "st3", "rc3"]].sum().to_numpy()

    def ret(s: np.ndarray) -> np.ndarray:
        return 100 * (s[..., 3] / s[..., 2] - s[..., 1] / s[..., 0])

    boot = ret(per[rng.integers(0, len(per), size=(REPS, len(per)))].sum(axis=1))
    lo, hi = np.quantile(boot, [0.025, 0.975])
    return round(float(ret(per.sum(axis=0))), 3), round(float(lo), 3), round(float(hi), 3)


def _bets(old: str, new: str) -> list[str]:
    rng = np.random.default_rng(1328)
    b2, b3 = _read(old, "bets"), _read(new, "bets")
    rows, moved_rows = [], []
    for key, g2 in b2.groupby(KEY):
        g3 = b3[(b3.model == key[0]) & (b3.decision == key[1]) & (b3.price == key[2])]
        s2, s3 = _pairs(g2, "race_id", "horse_id"), _pairs(g3, "race_id", "horse_id")
        races = set(g2.race_id) | set(g3.race_id)
        changed = {race for race, _ in s2 ^ s3}
        share = round(len(changed) / max(len(races), 1), 4)
        rows.append([*key, len(races), len(changed), share, len(s2 & s3), *_paired(g2, g3, rng)])
        if key[2] == "board_at_d":
            both = g2.merge(g3, on=["race_id", "horse_id", "quarter"], suffixes=("2", "3"))
            both["moved"] = ~np.isclose(both.odds2, both.odds3)
            both["year"] = both.quarter.str[:4]
            per_race = both.groupby(["year", "race_id"]).moved.any()
            by_year = per_race.groupby(level="year").mean()
            moved_rows.append([*key, *[round(by_year.get(str(y), np.nan), 4) for y in YEARS]])
    columns = [*KEY, "races_bet_either", "races_changed", "share_changed", "bets_in_both"]
    return [
        "## Bet sets and the paired return difference (new - old per ¥100, meeting bootstrap 95%)",
        "",
        _md(pd.DataFrame(rows, columns=[*columns, "delta_per_100", "lo", "hi"])),
        "",
        "## Share of races (bet in both, common runners) whose board price at d moved, by year",
        "",
        _md(pd.DataFrame(moved_rows, columns=[*KEY, *map(str, YEARS)])),
        "",
    ]


def main(old: str, new: str, out: str) -> None:
    head = ["# Win return: two runs compared, private", "", f"old `{old}`", f"new `{new}`", ""]
    text = "\n".join(head + _headline(old, new) + _bets(old, new))
    print(write_report(out, text, sources=SOURCES))


if __name__ == "__main__":
    main(*sys.argv[1:4])
