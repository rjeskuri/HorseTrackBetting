"""Synthetic frame blocks for the pedigree and attributes tests (#1239).

Nothing here calls the code under test: every expected value in the tests is worked out from the
fixtures, by hand or from the contract in the test file's docstring. Files go where the frame keeps
them (`<data>/processed/japan/frame/<panel>/<block>/<YYYY>.parquet`), each block in the columns and
types the frame declares for it (`frame/blocks/static.py`, `sale.py`, `card.py`; `card` and
`runner_extra` through `form_synth`'s schemas):

- `Horse`: one horse as the frame's `pedigree`, `horse_static`, `sale` and `card` blocks carry it.
  `pedigree` / `static` False writes its rows of that block with `has_` 0 and every value null; a
  horse missing from the world's horse map (a filler) has neither row content. `sex` is the card's
  sex code (H, M or G: the race's printed sex), `static_sex` the produce table's (default: `sex`).
- `Sale`: the horse's latest sale (code, last day, price; `avail` by default 00:00 JST of the day
  after its last day). It is on every sale row of the horse whose race date it is known by (avail
  at or before 00:00 JST of the race date, the block's rule), or, with `force`, on every row whose
  race date is on or after its last day (a row the block's rule would not give, to test the
  feature's own gate).
- `Event`: one race (a `form_synth.Race`, its entries in finish order) with its post time (JST),
  the winner's prize (`runs.prize`), whether `card_going` publishes its going (`has_card_going` 0
  and every value null when not) and how many minutes before the post (`card_going_avail_utc`;
  default 60, the gate of the card_going block).
- `runners(horses, odds, ...)`: entries in finish order, each with its final win odds (None: no
  price) and its trainer code.
- `write_world(data, horses, events, owners=None)`: the long block `runs` (every entry, `prize` the
  event's) and, per JRA entry (scratched ones too: the spine holds every JRA runner), its spine row
  and its rows of `card`, `card_going`, `pedigree`, `horse_static` and `sale`; with `owners`
  ((race_id, horse_id) -> owner code) also `runner_extra`, `has_runner_extra` 0 with every value
  null for a key `owners` does not name.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta
from pathlib import Path

import feature_store_synth as syn
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
from form_synth import (
    CARD_SCHEMA,
    RUNNER_EXTRA_SCHEMA,
    Entry,
    Race,
    frame_path,
    jst,
    runs_rows,
    table,
    write_runners_block,
)

from horsetrack.countries.japan.frame.blocks import card as card_blocks
from horsetrack.countries.japan.frame.blocks import sale as sale_blocks
from horsetrack.countries.japan.frame.blocks import static as static_blocks
from horsetrack.countries.japan.frame.blocks.runs import SCHEMA as RUNS_SCHEMA

UNSET = "0000000000"  # JV-Data's unset horse_id
_ARROW = {
    "string": pa.string(),
    "date32": pa.date32(),
    "int64": pa.int64(),
    "int8": pa.int8(),
    "double": pa.float64(),
    "timestamp[us, UTC]": pa.timestamp("us", tz="UTC"),
}


def block_schema(name: str) -> pa.Schema:
    """The arrow schema of the frame block `name` from its own column declarations."""
    for module in (static_blocks, sale_blocks, card_blocks):
        for block in module.BLOCKS:
            if block.name == name:
                return pa.schema([(c.name, _ARROW[c.dtype]) for c in block.columns()])
    raise KeyError(f"no frame block {name!r} among static, sale and card")


@dataclass(frozen=True)
class Sale:
    code: str
    day: date  # the sale's last day (sale_end)
    price: int
    avail: datetime | None = None  # None: 00:00 JST of the day after `day`
    force: bool = False
    name: str = "synthetic sale"
    age: int = 1

    @property
    def avail_utc(self) -> datetime:
        return self.avail if self.avail is not None else jst(self.day + timedelta(days=1))

    def on_row(self, race_day: date) -> bool:
        """Whether a sale row of `race_day` carries this sale."""
        if self.force:
            return race_day >= self.day
        return self.avail_utc <= jst(race_day)


@dataclass(frozen=True)
class Horse:
    horse_id: str
    sire: str | None = None
    dam: str | None = None
    dam_sire: str | None = None
    sire_line: str | None = None  # ped_sire_lineage_id
    dam_sire_line: str | None = None  # ped_dam_sire_lineage_id
    born: date | None = None
    breeder: str | None = None
    sex: str = "H"  # the card's sex code
    static_sex: str | None = None  # produce's sex (None: `sex`)
    import_code: str | None = "0"
    sale: Sale | None = None
    pedigree: bool = True
    static: bool = True


@dataclass(frozen=True)
class Event:
    race: Race
    post: str = "12:00"
    prize: int | None = None
    going_published: bool = True
    going_lead_min: int = 60

    @property
    def race_id(self) -> str:
        return self.race.race_id

    @property
    def day(self) -> date:
        return self.race.day

    @property
    def jra(self) -> bool:
        return self.race.jurisdiction == "jra"

    @property
    def post_utc(self) -> datetime:
        return jst(self.day, self.post)

    @property
    def going_avail_utc(self) -> datetime:
        return self.post_utc - timedelta(minutes=self.going_lead_min)

    def starters(self) -> list[Entry]:
        return [e for e in self.race.entries if not e.scratched]


def runners(
    horses: Sequence[str],
    odds: Sequence[float | None],
    *,
    trainers: Sequence[str | None] | None = None,
    scratched: Iterable[str] = (),
) -> tuple[Entry, ...]:
    """Entries in finish order (each with a time, so with a finish position), `odds[i]` the i-th
    one's final win odds; a horse in `scratched` is a scratched entry (no finish, no price)."""
    out = []
    off = set(scratched)
    for k, horse in enumerate(horses):
        trainer = trainers[k] if trainers is not None else None
        if horse in off:
            out.append(Entry(horse, scratched=True, trainer=trainer))
        else:
            out.append(Entry(horse, time=95.0 + 0.2 * k, odds=odds[k], trainer=trainer))
    return tuple(out)


def _write_runs(data: Path, events: Sequence[Event]) -> None:
    rows = []
    for ev in events:
        for row in runs_rows([ev.race]):
            row["prize"] = ev.prize
            rows.append(row)
    years = sorted({r["race_date"].year for r in rows})
    folder = frame_path(data, "long", "runs")
    folder.mkdir(parents=True, exist_ok=True)
    for stale in folder.glob("*.parquet"):
        stale.unlink()
    for year in years:
        mine = sorted(
            (r for r in rows if r["race_date"].year == year),
            key=lambda r: (r["horse_id"], r["race_date"], r["race_id"]),
        )
        pq.write_table(table(mine, RUNS_SCHEMA), folder / f"{year}.parquet")


def _clear(data: Path, block: str) -> None:
    folder = frame_path(data, "runners", block)
    if folder.exists():
        for stale in folder.glob("*.parquet"):
            stale.unlink()


@dataclass
class _Rows:
    spine: list[syn.Starter] = field(default_factory=list)
    card: list[dict] = field(default_factory=list)
    going: list[dict] = field(default_factory=list)
    pedigree: list[dict] = field(default_factory=list)
    static: list[dict] = field(default_factory=list)
    sale: list[dict] = field(default_factory=list)
    extra: list[dict] = field(default_factory=list)


def write_world(
    data: Path,
    horses: Mapping[str, Horse],
    events: Sequence[Event],
    owners: Mapping[tuple[str, str], str] | None = None,
) -> None:
    """Every frame file the tests read, from the world's horses and events (see the docstring)."""
    ids = [ev.race_id for ev in events]
    assert len(ids) == len(set(ids)), "a race_id repeats in the world"
    _write_runs(data, events)
    rows = _Rows()
    for ev in events:
        if not ev.jra:
            continue
        r = ev.race
        size = len(ev.starters())
        for number, e in enumerate(r.entries, start=1):
            key = {"race_id": r.race_id, "horse_id": e.horse_id}
            h = horses.get(e.horse_id)
            rows.spine.append(syn.Starter(r.race_id, e.horse_id, number, ev.post))
            rows.card.append(
                {
                    **key,
                    "race_class": r.race_class,
                    "distance_m": r.distance,
                    "surface": r.surface,
                    "post_time_local": ev.post,
                    "field_size": size,
                    "bracket": number,
                    "draw": number,
                    "sex": h.sex if h is not None else "H",
                    "trainer_code": e.trainer,
                    "is_scratched": e.scratched,
                    "card_avail_utc": jst(r.day),
                    "has_card": 1,
                }
            )
            going = {**key, "has_card_going": 0}
            if ev.going_published:
                going.update(
                    going=r.going,
                    going_raw=r.going,
                    card_going_avail_utc=ev.going_avail_utc,
                    has_card_going=1,
                )
            rows.going.append(going)
            ped = {**key, "has_pedigree": 0}
            if h is not None and h.pedigree:
                ped.update(
                    ped_sire_id=h.sire,
                    ped_dam_id=h.dam,
                    ped_dam_sire_id=h.dam_sire,
                    ped_sire_lineage_id=h.sire_line,
                    ped_dam_sire_lineage_id=h.dam_sire_line,
                    has_pedigree=1,
                )
            rows.pedigree.append(ped)
            static = {**key, "has_horse_static": 0}
            if h is not None and h.static:
                static.update(
                    horse_birth_date=h.born,
                    horse_sex=h.static_sex or h.sex,
                    horse_import_type_code=h.import_code,
                    horse_breeder_code=h.breeder,
                    has_horse_static=1,
                )
            rows.static.append(static)
            sale = {**key, "sale_count_before": 0, "has_sale": 0}
            if h is not None and h.sale is not None and h.sale.on_row(r.day):
                s = h.sale
                sale.update(
                    sale_price_yen=s.price,
                    sale_date=s.day,
                    sale_name=s.name,
                    sale_code=s.code,
                    sale_age=s.age,
                    sale_count_before=1,
                    sale_avail_utc=s.avail_utc,
                    has_sale=1,
                )
            rows.sale.append(sale)
            if owners is not None:
                extra = {**key, "has_runner_extra": 0}
                if (r.race_id, e.horse_id) in owners:
                    extra.update(
                        runner_extra_owner_code=owners[(r.race_id, e.horse_id)],
                        runner_extra_trainer_code=e.trainer,
                        runner_extra_avail_utc=jst(r.day),
                        has_runner_extra=1,
                    )
                rows.extra.append(extra)
    spine_folder = frame_path(data, "runners", "spine")
    if spine_folder.exists():
        for stale in spine_folder.glob("*.parquet"):
            stale.unlink()
    for year in sorted({s.day.year for s in rows.spine}):
        syn.write_spine(data, year, rows.spine)
    blocks = [
        ("card", rows.card, CARD_SCHEMA),
        ("card_going", rows.going, block_schema("card_going")),
        ("pedigree", rows.pedigree, block_schema("pedigree")),
        ("horse_static", rows.static, block_schema("horse_static")),
        ("sale", rows.sale, block_schema("sale")),
    ]
    if owners is not None:
        blocks.append(("runner_extra", rows.extra, RUNNER_EXTRA_SCHEMA))
    for block, mine, schema in blocks:
        _clear(data, block)
        write_runners_block(data, block, mine, schema)


def day_rows(data: Path, day: date) -> pa.Table:
    """The spine rows of `day` (the live builder's card)."""
    path = frame_path(data, "runners", "spine", f"{day.year}.parquet")
    spine = pq.read_table(path)
    return spine.filter(pc.equal(spine["race_date"], pa.scalar(day, pa.date32())))
