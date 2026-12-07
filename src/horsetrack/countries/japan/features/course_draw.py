"""The concept `course_draw` (#1275; docs/feature-spec.md 2.5 "Draw", 2.8 "field size x draw"):
the runner's draw relative to its field and the draw's record in the course cell, by third and by
the third crossed with the runner's running style.

The row's race: venue from the spine; surface, distance_m, course_config, rail_setting and draw
(the gate) from the runner's own `card` row, counted only where has_card is 1 and card_avail_utc is
at or before the decision time, post_utc minus 3 or 10 minutes (00:00 JST of the race day without a
post time). G, the gates on the card (owner 2026-12-07): the largest gate over the race's rows,
scratched runners included, a row's gate its card row's draw, else its spine horse_no (JRA gates
are numbered by saddle number); not field_size, the starters after scratches. `draw_rel` = draw / G
(in (0, 1]) and `draw_rel_x_field_size` = (draw_rel - 1/2) x G. The third of gate g on a card of G
gates: inside when 3g <= G, middle when 3g <= 2G, else outside.

A start is a non-scratched JRA row (jurisdiction "jra") of the frame's long block `runs`, counted
once its avail_utc (00:00 JST of the day after its race_date) is at or before the decision time;
holdout days' runs are dropped in the scan. So no race counts in its own cells and no result of
the row's day ever counts (leave-one-out). Its third comes from its runs row's draw and its
race's G (the largest draw, else horse_no, over the race's runs rows, scratched runners included,
read apart from `pedigree._read_runs`, which drops them); a win is finish_pos 1, a top 3
finish_pos <= 3, and q = (1 / win_odds) / (the sum of 1 / win_odds over its race's priced rows),
as in `pedigree`.

The course cell: the fine key (venue, surface, distance_m, course_config, rail_setting), the
coarse key the same without the rail; a past start's venue, surface, distance_m and course_config
from its runs row, its rail_setting from its race's `card` row (null without one); a null value is
a key value of its own. The level rule: a fine cell with fewer than THIN_RACES distinct races among
the counted starts reads the coarse cell instead, however thin. C is the counted starts of the cell
used.

The runner's style is form's `style_class` (form.STYLE_CUTS over the mean first-call position
(running_positions[0] - 1) / (field_size - 1) of the horse's last form.STYLE_RUNS counted runs with
corner positions, any jurisdiction); a past start's style is the same class from that horse's runs
before that start's race day (none: the start counts in no style table).

Tables over C (spec 1.5, the shape of `pedigree`): `draw_third` the starts of C in the runner's
third, `draw_style` those of them whose style is the runner's. A start weighs w = 0.5 ** (days from
its race date to the row's / HALF_LIFE_DAYS); with W, Y, T3 the weighted starts, wins and top 3s of
the table, Yp and Ep the weighted wins and q of its priced starts, K = PRIOR_STARTS and m_win,
m_top3 the weighted rates of the target population: every start of C when C holds THIN_RACES or
more distinct races, else (a thin coarse cell, owner 2026-12-07) every counted JRA start before the
decision time, any course (the global JRA rate: holdout days dropped, the same decay).
`<t>_win_rate` = (Y + K m_win) / (W + K), `<t>_top3_rate` = (T3 + K m_top3) / (W + K), `<t>_ae` =
(Yp + K m_win) / (Ep + K m_win) and `<t>_starts` = the table's count. C empty (a course never run
before): the rates NaN `history_absent`, the starts 0.0.

Every value is a float64; a missing one is NaN with its reason, the card's first (no card row, or
no gate on it, `not_published`; a card row stamped after the decision time
`not_yet_available`), then the style's for `draw_style_*` (a true debut `structurally_undefined`,
runs without corner positions `not_published`, an unset horse_id `history_absent`), then
`history_absent`.

History and live are one function: the history builder hands it the year's spine, the live builder
the day's card (`{"card": <the day's spine rows>}`); both read the runs files and the card files of
the spine years up to the rows' last year, column-scoped.
"""

from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd
import pyarrow.compute as pc
import pyarrow.dataset as ds

from horsetrack.countries.japan.features import form, pedigree
from horsetrack.countries.japan.features.registry import (
    REASON_SUFFIX,
    Concept,
    Feature,
    Fill,
    Reason,
)
from horsetrack.countries.japan.features.store import development_days, year_files
from horsetrack.countries.japan.frame.blocks.runs import BLOCKS as RUNS_BLOCKS
from horsetrack.countries.japan.frame.blocks.runs import RUNS_FIRST_YEAR, SCHEMA
from horsetrack.countries.japan.frame.spec import KEYS, block_file, frame_dir

NAME = "course_draw"
HALF_LIFE_DAYS = 730.0  # a start weighs 0.5 ** (days before the row's race date / this)
PRIOR_STARTS = 20.0  # K: the shrinkage prior's strength, in weighted starts
THIN_RACES = 20  # the level rule: a fine cell with fewer counted races reads the coarse cell
TABLES = ("draw_third", "draw_style")
STATS = pedigree.STATS
SCALARS = ("draw_rel", "draw_rel_x_field_size")
THIRDS = 3
STYLES = len(form.STYLE_CUTS) + 1
ROW_COLUMNS = (*KEYS, "race_date", "post_utc", "venue", "horse_no")
U, A = Reason.STRUCTURALLY_UNDEFINED, Reason.HISTORY_ABSENT
NP, NY = Reason.NOT_PUBLISHED, Reason.NOT_YET_AVAILABLE
_RUN_EXTRA = ("venue", "surface", "distance_m", "course_config", "field_size", "draw")
_CARD = (
    "surface", "distance_m", "course_config", "rail_setting", "draw", "card_avail_utc", "has_card",
)  # fmt: skip

# ---------------------------------------------------------------------------------------------
# Declarations
# ---------------------------------------------------------------------------------------------

_CARD_KNOWN = (
    "card: the runner's own card row (00:00 JST of race_date), counted only where has_card is 1 "
    "and card_avail_utc is at or before the decision time, post_utc minus 3 or 10 minutes"
)
_KNOWN = (
    f"{_CARD_KNOWN}; runs: a start counts once its avail_utc (horse_runs: 00:00 JST of the day "
    "after its race_date) is at or before the decision time, so no race of the row's day counts; "
    "holdout days' runs are dropped in the scan; a past start's rail from its race's card row"
)
_ERA = (
    "runs hold JRA starts from 1954 but rail_setting comes from the frame's card block, which "
    "starts in 2003: before 2003 every start's rail is null, so fine cells with a rail burn in "
    "over 2003 and the level rule reads the coarse cell there"
)
_CARD_MISSING = (
    "not_published without a card row (or without its gate), not_yet_available "
    "while the card row's stamp is after the decision time"
)
_STYLE_MISSING = (
    "then the runner's style: structurally_undefined for a true debut, not_published for runs "
    "without corner positions, history_absent for an unset horse_id"
)
_GATES = (
    "G, the gates on the card (owner 2026-12-07): the largest gate over the race's rows, scratched "
    "runners included, a row's gate its card row's draw, else its spine horse_no; not field_size"
)
_SCOPE = {
    "draw_third": (
        "the starts of C in the runner's third (inside 3g <= G, middle 3g <= 2G, else outside; "
        "each start's third from its own runs row's draw and its race's G, the gates on its card: "
        "the largest draw, else horse_no, over the race's runs rows, scratched runners included)"
    ),
    "draw_style": (
        "the starts of the runner's third whose style (form's style_class from that horse's runs "
        "before the start's race day) is the runner's style_class"
    ),
}
_CELL = (
    "C = the counted starts of the course cell (venue, surface, distance_m, course_config, "
    "rail_setting), the coarse cell without the rail when the fine cell holds fewer than "
    f"{THIN_RACES} (THIN_RACES) distinct counted races; a null rail or layout is a key value"
)


def _feature(
    name: str, formula: str, reasons: frozenset[Reason], inputs: tuple[str, ...], transform: str
) -> Feature:
    return Feature(
        name=name,
        concept=NAME,
        formula=formula,
        inputs=inputs,
        availability=_KNOWN if "frame:runs" in inputs else _CARD_KNOWN,
        reasons=reasons,
        transform=transform,
        era_note=_ERA if "frame:runs" in inputs else "the card block starts in 2003",
    )


def _declarations() -> tuple[Feature, ...]:
    card_in = ("frame:spine", "frame:card")
    table_in = ("frame:spine", "frame:runs", "frame:card")
    out = [
        _feature(
            "draw_rel",
            f"draw / G: the runner's card-row gate over {_GATES}; {_CARD_MISSING}",
            frozenset({NP, NY}),
            card_in,
            "none: a share in (0, 1], never above 1",
        ),
        _feature(
            "draw_rel_x_field_size",
            f"(draw_rel - 1/2) x G: the relative draw crossed with {_GATES} (gates from the middle "
            f"of the card); {_CARD_MISSING}",
            frozenset({NP, NY}),
            card_in,
            "none: gates from the middle of the card, 1 - G/2 to G/2 (about -8 to 9)",
        ),
    ]
    decay = (
        f"w = 0.5 ** (days before the race / {HALF_LIFE_DAYS:g}) (HALF_LIFE_DAYS), K = "
        f"{PRIOR_STARTS:g} (PRIOR_STARTS), m_win and m_top3 the weighted rates over every start "
        f"of C when C holds {THIN_RACES} (THIN_RACES) or more distinct races, else over every "
        "counted JRA start before the decision time, any course (the global JRA rate, holdout "
        "days dropped, the same decay; owner 2026-12-07)"
    )
    for table in TABLES:
        scope = f"S = {_SCOPE[table]}; {_CELL}"
        style = table == "draw_style"
        missing = f"{_CARD_MISSING}; {_STYLE_MISSING}" if style else _CARD_MISSING
        rates = frozenset({NP, NY, A, U}) if style else frozenset({NP, NY, A})
        exposure = rates if style else frozenset({NP, NY})  # never NaN for an empty C
        texts = {
            "win_rate": (
                f"(Y + K m_win) / (W + K) over {scope}; Y = sum w*win, W = sum w; {decay}; "
                f"{missing}; C empty: history_absent",
                "none: a shrunk rate, 0 to 1",
            ),
            "top3_rate": (
                f"(T3 + K m_top3) / (W + K) over {scope}; T3 = sum w*(finish_pos <= 3); {decay}; "
                f"{missing}; C empty: history_absent",
                "none: a shrunk rate, 0 to 1",
            ),
            "ae": (
                f"(Yp + K m_win) / (Ep + K m_win) over {scope}; Yp = sum w*win and Ep = sum w*q "
                "over S's priced starts, q = (1/win_odds) / the sum of 1/win_odds over the race's "
                f"priced runners: actual over market-expected wins, pulled to 1; {decay}; "
                f"{missing}; C empty: history_absent",
                "none: a ratio around 1 (ln in the model step where tested)",
            ),
            "starts": (
                f"the number of starts in {scope} (the exposure; 0.0 when C is empty); {missing}",
                "none: a raw count (log1p in the model step where tested)",
            ),
        }
        for stat in STATS:
            formula, transform = texts[stat]
            reasons = exposure if stat == "starts" else rates
            out.append(_feature(f"{table}_{stat}", formula, reasons, table_in, transform))
    return tuple(out)


FEATURES = _declarations()

# ---------------------------------------------------------------------------------------------
# The build
# ---------------------------------------------------------------------------------------------


def _third(gate: object, size: object) -> np.ndarray:
    """0 inside (3g <= G), 1 middle (3g <= 2G), 2 outside; -1 without a gate or G."""
    g, n = np.asarray(gate, dtype=float), np.asarray(size, dtype=float)
    ok = (g >= 1) & (n >= 1)
    third = np.where(3 * g <= n, 0, np.where(3 * g <= 2 * n, 1, 2))
    return np.where(ok, third, -1).astype(np.int64)


def _style(
    horse: np.ndarray, time: np.ndarray, early: np.ndarray, horse_q: np.ndarray, time_q: np.ndarray
) -> np.ndarray:
    """form's style_class per query: STYLE_CUTS over the mean `early` of the latest STYLE_RUNS
    runs of the query's horse with one, timed at or before its `time_q`; NaN without one."""
    ok = (horse >= 0) & np.isfinite(early)
    g, t, x = horse[ok].astype(np.int64), time[ok], early[ok]
    order = np.lexsort((t, g))
    g, t, x = g[order], t[order], x[order]
    times = np.unique(t)
    span = len(times) + 1
    key = g * span + np.searchsorted(times, t)
    asked = horse_q >= 0
    base = np.where(asked, horse_q, 0).astype(np.int64) * span
    lo = np.searchsorted(key, base, "left")
    hi = np.searchsorted(key, base + np.searchsorted(times, time_q, "right"), "left")
    seen = np.where(asked, np.minimum(hi - lo, form.STYLE_RUNS), 0)
    total = np.zeros(len(horse_q))
    for j in range(form.STYLE_RUNS):  # newest first, as form sums
        has = seen > j
        total[has] += x[hi[has] - 1 - j]
    with np.errstate(invalid="ignore", divide="ignore"):
        mean = np.where(seen > 0, total / seen, np.nan)
    cls = np.searchsorted(form.STYLE_CUTS, np.nan_to_num(mean), "left").astype(float)
    return np.where(np.isnan(mean), np.nan, cls)


def _rails(last_year: int) -> pd.Series:
    """Per race_id, the rail_setting of its card rows (development days of the spine years)."""
    found = pedigree._static_rows("card", ["rail_setting"], last_year)
    found = found.loc[found["rail_setting"].notna(), ["race_id", "rail_setting"]]
    found = found.astype({"race_id": str}).drop_duplicates("race_id")
    return found.set_index("race_id")["rail_setting"]


def _past_gates(last_year: int, races: pd.Index) -> np.ndarray:
    """Per race of `races`, G: the largest draw (else horse_no) over its runs rows on the
    development days, scratched runners included (`pedigree._read_runs` drops them); NaN without
    one. The files are the ones `pedigree._read_runs` records as inputs."""
    files = year_files(frame_dir() / block_file(RUNS_BLOCKS[0], 0).parent, last_year)
    if not files or not len(races):
        return np.full(len(races), np.nan)
    keep = development_days(date(RUNS_FIRST_YEAR, 1, 1), date(last_year, 12, 31))
    dataset = ds.dataset([str(p) for p in files], schema=SCHEMA, format="parquet")
    found = dataset.to_table(columns=["race_id", "draw", "horse_no"], filter=keep)
    gate = pc.max_element_wise(found["draw"], found["horse_no"])
    found = found.select(["race_id"]).append_column("gate", gate)
    gates = found.group_by("race_id").aggregate([("gate", "max")]).to_pandas()
    series = form._num(gates["gate_max"])
    return pd.Series(series, index=gates["race_id"].astype(str)).reindex(races).to_numpy(float)


def _cells(parts: list[tuple[object, object]], n_starts: int) -> tuple[np.ndarray, np.ndarray]:
    """One compact code per distinct tuple of `parts` (pairs of start and row values), a missing
    value a key value of its own; the starts' codes and the rows'."""
    combined: np.ndarray | None = None
    for starts, rows in parts:
        code = np.concatenate(pedigree._codes(starts, rows)) + 1  # missing: 0
        size = int(code.max(initial=0)) + 1
        combined = code if combined is None else combined * size + code
    compact, _ = pd.factorize(combined)
    return compact[:n_starts].astype(np.int64), compact[n_starts:].astype(np.int64)


def build(rows: pd.DataFrame, decision: str, last_year: int) -> pd.DataFrame:
    """The course_draw features of `rows` (keys, race_date, post_utc, venue) at `decision`."""
    missing = [c for c in ROW_COLUMNS if c not in rows.columns]
    if missing:
        raise ValueError(f"the course_draw rows need the columns {missing}")
    rows = rows.reset_index(drop=True)
    n = len(rows)
    horse_ids = rows["horse_id"].astype(str)
    names = [*SCALARS, *(f"{t}_{s}" for t in TABLES for s in STATS)]
    if n == 0:
        empty = {c: [] for name in names for c in (name, name + REASON_SUFFIX)}
        return pd.DataFrame({"race_id": [], "horse_id": [], **empty})
    at, today = pedigree._decision_ns(rows, decision)
    unset = pedigree._unset(horse_ids)
    years = form._year_of(rows["race_id"].to_numpy())
    card = form._block_rows("card", list(_CARD), rows, years, required=True)

    # the row's race, from its card row once known
    has_card = form._num(card["has_card"]) == 1
    card_late = has_card & (form._utc_ns(card["card_avail_utc"]) > at)
    draw = form._num(card["draw"])
    # G, the gates on the card: the race's largest gate, scratched runners included
    gate = pd.Series(np.fmax(draw, form._num(rows["horse_no"])))
    gates = gate.groupby(rows["race_id"].astype(str).to_numpy()).transform("max").to_numpy(float)
    third_r = _third(draw, gates)
    card_why = pedigree._first_reason(n, (~has_card, NP), (card_late, NY), (third_r < 0, NP))
    known_card = pd.isna(card_why)
    values: dict[str, np.ndarray] = {}
    reasons: dict[str, np.ndarray] = {}
    with np.errstate(invalid="ignore", divide="ignore"):
        rel = np.where(known_card, draw / gates, np.nan)
    values["draw_rel"], values["draw_rel_x_field_size"] = rel, (rel - 0.5) * gates
    reasons["draw_rel"] = reasons["draw_rel_x_field_size"] = card_why

    # every run (any jurisdiction) for the styles, the JRA starts for the tables
    runs = pedigree._read_runs(last_year, _RUN_EXTRA, first_call=True)
    frame = runs.frame
    horse = frame["horse"].to_numpy()
    horse = np.where(pedigree._unset(pd.Series(runs.horses, dtype=object))[horse], -1, horse)
    field = form._num(frame["field_size"])
    with np.errstate(invalid="ignore", divide="ignore"):
        early = np.where(field > 1, (frame["first_call"].to_numpy() - 1) / (field - 1), np.nan)
    day, avail_all = frame["day"].to_numpy(), frame["avail"].to_numpy()
    jra = (frame["jurisdiction"] == "jra").to_numpy(dtype=bool, na_value=False)
    starts = frame.loc[jra].reset_index(drop=True)
    style_s = _style(horse, day, early, horse[jra], starts["day"].to_numpy() - 1)
    h_r = np.where(unset, -1, runs.horses.get_indexer(horse_ids))
    style_r = _style(horse, avail_all, early, h_r, at)
    seen = pedigree._Prefix(horse, avail_all, np.empty((len(frame), 0))).at(h_r, at)[0]
    style_why = pedigree._first_reason(n, (unset, A), (seen == 0, U), (np.isnan(style_r), NP))

    # the course cells: fine (with the rail) and coarse
    race_s = starts["race"].to_numpy()
    rail_s = _rails(last_year).reindex(runs.races).to_numpy(dtype=object)[race_s]
    parts = [
        (starts["venue"], rows["venue"]),
        (starts["surface"], card["surface"]),
        (form._num(starts["distance_m"]), form._num(card["distance_m"])),
        (starts["course_config"], card["course_config"]),
    ]
    coarse_s, coarse_r = _cells(parts, len(starts))
    fine_s, fine_r = _cells([*parts, (rail_s, card["rail_setting"])], len(starts))
    fine_r, coarse_r = np.where(known_card, fine_r, -1), np.where(known_card, coarse_r, -1)

    # each start's quantities, relative to EPOCH_DAY
    avail = starts["avail"].to_numpy()
    w = pedigree._weights(starts["day"].to_numpy(), HALF_LIFE_DAYS)
    q = starts["q"].to_numpy()
    priced = np.isfinite(q)
    win, top3 = starts["win"].to_numpy(), starts["top3"].to_numpy()
    sums = np.column_stack([w, w * win, w * top3, w * win * priced, w * np.where(priced, q, 0)])
    third_s = _third(form._num(starts["draw"]), _past_gates(last_year, runs.races)[race_s])
    style_code_s = np.where(np.isnan(style_s), -1, style_s).astype(np.int64)
    style_code_r = np.where(pd.isna(style_why), np.nan_to_num(style_r), -1).astype(np.int64)
    third_code_r = np.where(known_card, third_r, -1)

    def table(group_s: np.ndarray, group_r: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        return pedigree._Prefix(group_s, avail, sums).at(group_r, at)

    def level(cell_s: np.ndarray, cell_r: np.ndarray) -> tuple:
        """The cell's population sums and its third and style tables (count, sums)."""
        in_third_s = pedigree._combine(cell_s, third_s, THIRDS)
        in_third_r = pedigree._combine(cell_r, third_code_r, THIRDS)
        styled = table(
            pedigree._combine(in_third_s, style_code_s, STYLES),
            pedigree._combine(in_third_r, style_code_r, STYLES),
        )
        return table(cell_s, cell_r)[1], table(in_third_s, in_third_r), styled

    _, first = np.unique(race_s, return_index=True)

    def races_in(cell_s: np.ndarray, cell_r: np.ndarray) -> np.ndarray:
        """Per row, the distinct counted races of its cell."""
        empty = np.empty((len(first), 0))
        return pedigree._Prefix(cell_s[first], avail[first], empty).at(cell_r, at)[0]

    fine_races, coarse_races = races_in(fine_s, fine_r), races_in(coarse_s, coarse_r)
    thin = fine_races < THIN_RACES
    fine, coarse = level(fine_s, fine_r), level(coarse_s, coarse_r)
    population = np.where(thin[:, None], coarse[0], fine[0])
    # the shrinkage target: C's own rates, the global JRA rates when C is a thin coarse cell
    everyone = pedigree._Prefix(np.zeros(len(starts), np.int64), avail, sums)
    global_sums = everyone.at(np.zeros(n, np.int64), at)[1]
    thin_target = np.where(thin, coarse_races, fine_races) < THIN_RACES
    target = np.where(thin_target[:, None], global_sums, population)
    c_empty = population[:, 0] == 0  # a course never run before: no rate
    scale = pedigree._scale(today, HALF_LIFE_DAYS)
    style_first = np.where(pd.notna(card_why), card_why, style_why)
    for j, (name, why) in enumerate((("draw_third", card_why), ("draw_style", style_first)), 1):
        count = np.where(thin, coarse[j][0], fine[j][0])
        found = np.where(thin[:, None], coarse[j][1], fine[j][1])
        stats = pedigree._rates(found, count, scale, target, k=PRIOR_STARTS)
        for stat in STATS:
            known = pd.isna(why) & (stat == "starts" or ~c_empty)
            values[f"{name}_{stat}"] = np.where(known, stats[stat], np.nan)
            reasons[f"{name}_{stat}"] = why
    return pd.DataFrame(
        {
            "race_id": rows["race_id"].astype(str),
            "horse_id": horse_ids,
            **pedigree._out_columns({k: values[k] for k in names}, {k: reasons[k] for k in names}),
        }
    )


def history(year: int, decision: str, spine: pd.DataFrame) -> pd.DataFrame:
    """The history builder: the year's spine (holdout days dropped) in, its rows out."""
    return build(spine, decision, year)


def live(inputs: dict, decision: str) -> pd.DataFrame:
    """The live builder: `{"card": <the day's runners in the spine's columns>}` in, the runs and
    card rows known at the decision time read from the frame."""
    card = inputs.get("card")
    if not isinstance(card, pd.DataFrame):
        raise ValueError("the course_draw live builder takes {'card': <the day's spine rows>}")
    last_year = int(pd.to_datetime(card["race_date"]).dt.year.max()) if len(card) else 0
    return build(card, decision, last_year)


# fill: the fold mean plus its flag from the start (owner 2026-12-07, wave 3)
CONCEPT = Concept(name=NAME, features=FEATURES, history=history, live=live, fill=Fill.FOLD_MEAN)
