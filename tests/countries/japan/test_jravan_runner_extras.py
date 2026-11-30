"""The SE items the jravan runners builder skips, as the jravan-only table `runner_extras`
(ticket #912).

Contract pinned here (the coder follows it), module
`horsetrack.countries.japan.jravan.runner_extras`:

- The committed mapping `runner_extras.yaml`, beside the module
  (`Path(runner_extras.__file__).with_name('runner_extras.yaml')`), loads (`yaml.safe_load`) to a
  mapping whose `items` maps each SE item, by its `records.decode` key (a group's sub-item is
  `group/sub`, e.g. `1着馬(相手馬)情報/血統登録番号`), to `{column: <name>, kind: card|result}`.
  Column names are ASCII snake case (`[a-z][a-z0-9_]*`), unique, and none of the key columns.
  Every decode key of the SE layout that `runners.ITEMS` does not hold (レコード種別ID, the
  constant record type, aside) is an entry, and every entry is a decode key of the layout, so
  runners and runner_extras together cover every SE item. The ticket's named items carry the
  ticket's kind (`se_synth.CARD_ITEMS`, `se_synth.RESULT_ITEMS`); the kind of the others is the
  coder's (an item filled only in result versions is a result).
- `build_runner_extras(*, years=None, raw=None, out=None) -> records.BuildReport`: reads
  `<raw>/stored/RACE/SE/<YYYY>.jvd` for `years` (default every year file) with
  `spec.record_spec('SE')`, keeps one version per runner as the runners builder does
  (`records.latest_versions` on the layout's key items; a deletion writes nothing) and the JRA
  venues (01-10) only, and writes `<out>/runner_extras.parquet` (defaults
  `paths.raw_dir('jravan')`, `paths.processed_dir('jravan')`): keyed and sorted by
  (race_id, horse_no, horse_id), with `race_id` (`keys.race_id`), `race_date` date32, `horse_no`
  int64 and `horse_id` (the top-level 血統登録番号) string, then one column per mapping entry
  (further columns are the coder's). One row group per race day, the same inputs giving the same
  bytes. It never touches `<out>/runners.parquet`.
- Values are each run's own record, never looked up from the masters: text and code items as
  printed (`records.text`: cp932, trimmed at both ends, blank null), so the owner, jockey and
  trainer codes keep their leading zeros and the names are the race's own. A numeric item may be
  its number (scaled by a power of ten, or a time in seconds); a repeated item (1着馬(相手馬)情報)
  is a list of its occurrences in order (a blank occurrence null or left out).
- `horsetrack japan jravan runner-extras`: `build_runner_extras()` with the defaults.

The SE section is `se_synth`'s: JV-Data's item names in JV-Data's order, invented widths and
values (D21); expected values are written out by hand.
"""

from __future__ import annotations

import re
from datetime import date
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import yaml
from typer.testing import CliRunner

from horsetrack.cli import app
from horsetrack.core import paths
from horsetrack.countries.japan.jravan import records, runners, spec

# isort: split
# (its own block: the sibling helper modules, then the module this ticket creates)
import jravan_workbook as wb
import se_synth as se

from horsetrack.countries.japan.jravan import runner_extras

KEY_COLUMNS = ("race_id", "race_date", "horse_no", "horse_id")
ASCII = re.compile(r"^[a-z][a-z0-9_]*$")
KINDS = {"card", "result"}
TOK = "jra:2024-06-08:TOK:11"


def mapping() -> dict[str, dict[str, Any]]:
    path = Path(runner_extras.__file__).with_name("runner_extras.yaml")
    loaded = yaml.safe_load(path.read_text(encoding="utf-8"))
    assert isinstance(loaded, dict) and isinstance(loaded.get("items"), dict), path
    return loaded["items"]


def column_of(item: str) -> str:
    return mapping()[item]["column"]


@pytest.fixture
def data(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A tmp data dir with the made-up workbook in place."""
    d = (tmp_path / "data").resolve()
    monkeypatch.setenv(paths.DATA_DIR_VAR, str(d))
    se.write_workbook(d / "specs" / "jravan" / wb.WORKBOOK_NAME)
    return d


def out_file(data: Path) -> Path:
    return data / "processed" / "jravan" / "runner_extras.parquet"


def rows_by_runner(path: Path) -> dict[tuple[str, int | None], dict[str, Any]]:
    out: dict[tuple[str, int | None], dict[str, Any]] = {}
    for row in pq.read_table(path).to_pylist():
        key = (row["race_id"], row["horse_no"])
        assert key not in out, f"{key} twice"
        out[key] = row
    return out


# ------------------------------------------------------------------------------------------------
# DoD: every SE item is a column of runners or of runner_extras


def digits(i: int, width: int) -> str:
    """A fill of `width` digits, never zero and never all nines, varied by `i`."""
    return "".join(str((i + j) % 8 + 1) for j in range(width))


def numbers_for(printed: str) -> list[float]:
    """The numbers a numeric item printed as `printed` may be stored as: its integer scaled by a
    power of ten, or read as a time (M SS S, M SS SS) in seconds."""
    n = int(printed)
    out = [n * 10.0**k for k in range(-3, 4)]
    for unit, tenths in ((1000, 10), (10000, 100)):
        minutes, rest = divmod(n, unit)
        out.append(minutes * 60 + rest / tenths)
    return out


def holds(value: Any, printed: str, label: str) -> None:
    """`value` is the item printed as `printed`: the text itself or, for a number, its number."""
    assert value is not None, f"{label}: null for {printed!r}"
    if isinstance(value, str):
        assert value == printed, (label, value, printed)
        return
    assert isinstance(value, (int, float)), (label, type(value), value)
    assert any(abs(float(value) - c) <= 1e-6 * max(1.0, abs(c)) for c in numbers_for(printed)), (
        label,
        value,
        printed,
    )


def test_every_se_item_runners_does_not_map_is_a_column(data: Path) -> None:
    layout = spec.record_spec("SE", data / "specs" / "jravan" / wb.WORKBOOK_NAME)
    axes = records.leaf_axes(layout)
    required = [k for k in axes if k not in runners.ITEMS and k != "レコード種別ID"]
    # the made-up layout carries JV-Data's names: these are among the items runners skips
    assert {"馬主コード", "服色標示", "入線順位", se.RIVAL_ID, "今回レース脚質判定"} <= set(
        required
    )

    items = mapping()
    missing = [k for k in required if k not in items]
    assert not missing, f"SE items in neither runners nor runner_extras: {missing}"
    assert set(items) <= set(axes), sorted(set(items) - set(axes))
    columns = [entry["column"] for entry in items.values()]
    assert all(isinstance(c, str) and ASCII.match(c) for c in columns), columns
    assert len(set(columns)) == len(columns), sorted(c for c in columns if columns.count(c) > 1)
    assert not set(columns) & set(KEY_COLUMNS), set(columns) & set(KEY_COLUMNS)
    assert {entry["kind"] for entry in items.values()} <= KINDS
    for item in se.CARD_ITEMS:
        assert items[item]["kind"] == "card", item
    for item in se.RESULT_ITEMS:
        assert items[item]["kind"] == "result", item

    # one runner with every item but its key filled, each with its own digits
    widths = {f.name: f.width for f in se.SE_LAYOUT}
    fill: dict[str, Any] = {}
    printed: dict[str, Any] = {}
    for i, f in enumerate(se.SE_LAYOUT):
        if f.name in (*se.KEY_ITEMS, "レコード種別ID", "レコード区切", "予備") or f.subs:
            continue
        fill[f.name] = printed[f.name] = digits(i, widths[f.name])
    rivals = [("2019109001", "相手馬一"), ("2019109002", "相手馬二"), ("2019109003", "相手馬三")]
    fill[se.GROUP] = rivals
    printed[se.RIVAL_ID] = [r[0] for r in rivals]
    printed[se.RIVAL_NAME] = [r[1] for r in rivals]
    se.write_se(data, 2024, [se.se(fill)])

    runner_extras.build_runner_extras()

    table = pq.read_table(out_file(data))
    names = table.schema.names
    assert set(KEY_COLUMNS) <= set(names), names
    assert set(columns) <= set(names), sorted(set(columns) - set(names))
    rows = table.to_pylist()
    assert len(rows) == 1, rows
    row = rows[0]
    assert {k: row[k] for k in KEY_COLUMNS} == {
        "race_id": TOK,
        "race_date": date(2024, 6, 8),
        "horse_no": 1,
        "horse_id": "2019100001",
    }
    for item, entry in items.items():
        if item not in printed:
            continue  # a key or version item the mapping also carries
        value = row[entry["column"]]
        if axes[item]:
            assert isinstance(value, list), (item, value)
            given = [v for v in value if v is not None]
            assert len(given) == len(printed[item]), (item, value)
            for k, (got, want) in enumerate(zip(given, printed[item], strict=True)):
                holds(got, want, f"{item}[{k}]")
        else:
            holds(value, printed[item], item)


@pytest.mark.local
def test_the_mapping_covers_the_real_se_layout() -> None:
    """The mapping against the owner's workbook: the made-up layout's names are the real ones."""
    _, workbook = wb.real_export_or_skip()
    axes = records.leaf_axes(spec.record_spec("SE", workbook))
    items = mapping()
    required = [k for k in axes if k not in runners.ITEMS and k != "レコード種別ID"]
    assert not [k for k in required if k not in items], [k for k in required if k not in items]
    assert set(items) <= set(axes), sorted(set(items) - set(axes))


# ------------------------------------------------------------------------------------------------
# Correction 2: owner code and name per race, side by side, as printed


def test_owner_code_and_name_are_kept_as_printed_per_race(data: Path) -> None:
    hsn = se.race("2024", "0622", "09", "11")
    recs = [
        # the same owner code printed under two names in one race, a jockey change on horse 1
        se.se({**se.race("2024", "0608", "05", "11"), "馬番": 1, "血統登録番号": "2019100001",
               se.OWNER: "000123", se.OWNER_NAME: "架空オーナーズ", se.JOCKEY: "01126",
               se.JOCKEY_NAME: "架空一郎", se.TRAINER: "01061", se.TRAINER_NAME: "架空調教",
               se.PREV_JOCKEY: "05339", se.PREV_JOCKEY_NAME: "架空次郎"}),
        se.se({**se.race("2024", "0608", "05", "11"), "馬番": 2, "血統登録番号": "2019100002",
               se.OWNER: "000123", se.OWNER_NAME: "　カクウオーナーズ　", se.JOCKEY: "05339",
               se.JOCKEY_NAME: "架空次郎", se.TRAINER: "00420", se.TRAINER_NAME: "架空師"}),
        # horse 2019100001 again, two weeks on: a new owner, its jockey and trainer abbreviated
        # otherwise, no jockey change
        se.se({**hsn, "馬番": 5, "血統登録番号": "2019100001", se.OWNER: "004567",
               se.OWNER_NAME: "架空ファーム　ホールディングス", se.JOCKEY: "01126",
               se.JOCKEY_NAME: "架空一", se.TRAINER: "01061", se.TRAINER_NAME: "架空調"}),
        # nothing printed for the owner
        se.se({**hsn, "馬番": 6, "血統登録番号": "2019100003", se.OWNER: None, se.OWNER_NAME: None,
               se.JOCKEY: "00666", se.JOCKEY_NAME: "架空三郎", se.TRAINER: "00420",
               se.TRAINER_NAME: "架空師"}),
    ]  # fmt: skip
    se.write_se(data, 2024, recs)

    runner_extras.build_runner_extras()

    path = out_file(data)
    names = pq.read_schema(path).names
    for code, name in ((se.OWNER, se.OWNER_NAME), (se.PREV_JOCKEY, se.PREV_JOCKEY_NAME)):
        at = names.index(column_of(code))
        assert names.index(column_of(name)) == at + 1, f"{name} is not beside {code}: {names}"
    rows = rows_by_runner(path)
    picked = {
        key: tuple(
            row[column_of(item)]
            for item in (
                se.OWNER,
                se.OWNER_NAME,
                se.JOCKEY_NAME,
                se.TRAINER_NAME,
                se.PREV_JOCKEY,
                se.PREV_JOCKEY_NAME,
            )
        )  # fmt: skip
        for key, row in rows.items()
    }
    hsn_id = "jra:2024-06-22:HSN:11"
    # By hand: each race's own printed values, leading zeros kept, blanks null
    assert picked == {
        (TOK, 1): ("000123", "架空オーナーズ", "架空一郎", "架空調教", "05339", "架空次郎"),
        (TOK, 2): ("000123", "カクウオーナーズ", "架空次郎", "架空師", None, None),
        (hsn_id, 5): ("004567", "架空ファーム　ホールディングス", "架空一", "架空調", None, None),
        (hsn_id, 6): (None, None, "架空三郎", "架空師", None, None),
    }
    assert rows[(TOK, 1)]["horse_id"] == rows[(hsn_id, 5)]["horse_id"] == "2019100001"


# ------------------------------------------------------------------------------------------------
# Point in time: apprentice status and affiliation are each run's own


def test_apprentice_and_affiliation_are_the_runs_own(data: Path) -> None:
    nak_mar = se.race(
        "2024", "0302", "06", "05", **{"開催回[第N回]": "02", "開催日目[N日目]": "01"}
    )
    nak_sep = se.race(
        "2024", "0914", "06", "05", **{"開催回[第N回]": "04", "開催日目[N日目]": "03"}
    )
    kyo_jan = se.race(
        "2025", "0105", "08", "01", **{"開催回[第N回]": "01", "開催日目[N日目]": "01"}
    )
    horse = {"血統登録番号": "2020100010", se.TRAINER: "01234"}
    recs_2024 = [
        # March: the card version, then the result version that supersedes it
        se.se({**nak_mar, **horse, "馬番": 3, "データ区分": "1", "データ作成年月日": "20240228",
               se.JOCKEY: "05339", se.APPRENTICE: "2", se.AFFILIATION: "1"}),
        se.se({**nak_mar, **horse, "馬番": 3, "データ区分": "7", "データ作成年月日": "20240304",
               se.JOCKEY: "05339", se.APPRENTICE: "3", se.AFFILIATION: "1"}),
        # September: the trainer has moved west; 05339 was replaced by 01126
        se.se({**nak_sep, **horse, "馬番": 8, "データ作成年月日": "20240916",
               se.JOCKEY: "01126", se.APPRENTICE: "0", se.PREV_JOCKEY: "05339",
               se.PREV_APPRENTICE: "1", se.AFFILIATION: "2"}),
        # a runner deleted after its card, and a NAR runner: no rows
        se.se({**nak_sep, "馬番": 9, "血統登録番号": "2020100011", "データ区分": "1",
               "データ作成年月日": "20240910", se.APPRENTICE: "1"}),
        se.se({**nak_sep, "馬番": 9, "血統登録番号": "2020100011", "データ区分": "0",
               "データ作成年月日": "20240913"}),
        se.se({**se.race("2024", "0914", "44", "05"), "馬番": 1, "血統登録番号": "2020100012",
               se.APPRENTICE: "3", se.AFFILIATION: "3"}),
    ]  # fmt: skip
    recs_2025 = [
        # January, the other year's file: 05339 rides with no allowance
        se.se({**kyo_jan, **horse, "馬番": 1, "データ作成年月日": "20250106", se.JOCKEY: "05339",
               se.APPRENTICE: "0", se.AFFILIATION: "2"}),
    ]  # fmt: skip
    se.write_se(data, 2024, recs_2024)
    se.write_se(data, 2025, recs_2025)

    runner_extras.build_runner_extras()

    rows = rows_by_runner(out_file(data))
    picked = {
        key: tuple(row[column_of(i)] for i in (se.APPRENTICE, se.PREV_APPRENTICE, se.AFFILIATION))
        for key, row in rows.items()
    }
    # By hand: the latest version of each JRA runner, each race's own codes as printed
    assert picked == {
        ("jra:2024-03-02:NAK:05", 3): ("3", None, "1"),
        ("jra:2024-09-14:NAK:05", 8): ("0", "1", "2"),
        ("jra:2025-01-05:KYO:01", 1): ("0", None, "2"),
    }
    assert {row["horse_id"] for row in rows.values()} == {"2020100010"}


# ------------------------------------------------------------------------------------------------
# Byte-stable, keyed, a row group per race day


def stable_records() -> tuple[list[bytes], list[bytes]]:
    days = (
        se.race("2024", "0608", "05", "11"),
        se.race("2024", "0608", "05", "02"),
        se.race("2024", "0609", "09", "11", **{"開催日目[N日目]": "03"}),
        se.race("2024", "1103", "08", "07", **{"開催回[第N回]": "05"}),
    )
    out = []
    for d, race in enumerate(days):
        for no in (3, 1, 2):
            out.append(
                se.se({**race, "馬番": no, "血統登録番号": f"20191{d:02d}{no:03d}",
                       se.OWNER: f"{d:03d}{no:03d}", "入線順位": no, "タイム差": f"+{no:03d}"})
            )  # fmt: skip
    year_2025 = [se.se({**se.race("2025", "0105", "06", "01"), "血統登録番号": "2021100001"})]
    return out, year_2025


def test_same_inputs_same_bytes(data: Path, tmp_path: Path) -> None:
    recs, recs_2025 = stable_records()
    se.write_se(data, 2024, recs)
    se.write_se(data, 2025, recs_2025)
    folder = data / "processed" / "jravan"
    folder.mkdir(parents=True)
    sentinel = folder / "runners.parquet"
    sentinel.write_bytes(b"not touched")

    result = CliRunner().invoke(app, ["japan", "jravan", "runner-extras"])
    assert result.exit_code == 0, result.output
    first = out_file(data).read_bytes()
    assert sentinel.read_bytes() == b"not touched"

    again = (tmp_path / "again").resolve()
    runner_extras.build_runner_extras(out=again)
    assert (again / "runner_extras.parquet").read_bytes() == first

    se.write_se(data, 2024, list(reversed(recs)))  # the same records in another order
    reordered = (tmp_path / "reordered").resolve()
    runner_extras.build_runner_extras(out=reordered)
    assert (reordered / "runner_extras.parquet").read_bytes() == first

    path = out_file(data)
    schema = pq.read_schema(path)
    assert schema.field("race_id").type == pa.string()
    assert schema.field("race_date").type == pa.date32()
    assert schema.field("horse_no").type == pa.int64()
    assert schema.field("horse_id").type == pa.string()
    table = pq.read_table(path)
    keys = list(zip(*(table[c].to_pylist() for c in ("race_id", "horse_no", "horse_id")),
                    strict=True))  # fmt: skip
    assert keys == sorted(keys) and len(set(keys)) == len(keys) == 13, keys
    assert {k[0] for k in keys} == {
        "jra:2024-06-08:TOK:11", "jra:2024-06-08:TOK:02", "jra:2024-06-09:HSN:11",
        "jra:2024-11-03:KYO:07", "jra:2025-01-05:NAK:01",
    }  # fmt: skip

    meta = pq.ParquetFile(path).metadata
    at = schema.names.index("race_date")
    days = []
    for g in range(meta.num_row_groups):
        stats = meta.row_group(g).column(at).statistics
        assert stats is not None and stats.has_min_max, g
        assert stats.min == stats.max, (g, stats.min, stats.max)
        days.append(stats.min)
    assert days == [date(2024, 6, 8), date(2024, 6, 9), date(2024, 11, 3), date(2025, 1, 5)]
