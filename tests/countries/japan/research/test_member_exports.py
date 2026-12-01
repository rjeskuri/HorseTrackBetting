"""The meld's level-1 members exported as C4 stack members at T-11 and T-6 (ticket #1024).

Contract pinned here (`horsetrack.countries.japan.research.member_exports`, `mx` below):

- `LEVEL1`: stem -> (export, column, transform, ticket) for exactly the stems `STEMS`: #91's
  `rating_v1` (logp, renormalised within the race), #92's `ability_v1` (ln p_ability,
  renormalised), `ix_<block>_v1` for #93's six blocks (u_<block>, log-softmax within the race),
  and `competition_v1`, `lineage_v1`, `p_speed_v1` from #751's, #752's and #753's exports.
- `to_member_rows(export, *, member, folds, checkpoints=(11, 6))`: `export` is the export as
  read (race_id, horse_id, race_date, oof_fold and the stem's column, extra columns allowed),
  `member` the stem, `folds` `core.eval.folds.Fold`s. Returns exactly `mining.EXPORT`'s columns:
  one row per kept export row and checkpoint, member `<stem>-t<k>`, logp the stem's transform
  (a distribution within the race), p = exp(logp), member_fold the row's oof_fold and
  member_train_end the train_end of the fold whose test_start.isoformat() is that oof_fold. A row
  with no oof_fold (null or blank), whose oof_fold names no fold, or whose oof_fold's fold is
  in-sample for it (train_end on or after its race day) is dropped.
- `export_level1(*, members_dir=None) -> dict`: reads the exports from
  `$HORSETRACK_DATA_DIR/features/japan/` (rating, ability, interactions at the file names of
  `studies.meld.MEMBER_FILES`), holdout days dropped at read (`split_off`), and writes each
  available stem as `<members_dir>/<stem>-t<k>.parquet` (default
  `$HORSETRACK_DATA_DIR/features/japan/members`) and `<members_dir>/level1-manifest.json`, the
  JSON of the returned dict. The member_train_end of a quarter is walk_forward's train_end for
  that quarter over the development race days of the exports (the embargo from the quarter's
  first race day, never past the day before the quarter), the export's own first quarter
  included. The manifest's `members` maps every LEVEL1 stem to an entry with `status`:
  "written" (with `file`, the source export's path; `sha256`, its hex digest; `rows_written`,
  the member rows written over the stem's files; `rows_dropped`, the export rows dropped, an int
  or a {reason: count} mapping; `first_race_day`, `last_race_day`, ISO dates of the rows
  written) or "missing" (with `reason`, a non-empty string, and no file). A rerun on unchanged
  exports writes byte-identical files; the source exports and other files are never rewritten.
- `horsetrack japan ensemble export-level1` runs `export_level1`.

Not pinned: row order, the wording of reasons, how #751's and #753's exports are located (none is
present here, so they are missing entries). Expected values are computed here with numpy and
`walk_forward` (library code not under test). Every value is synthetic, every path under
tmp_path (D21).
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from horsetrack.core.eval.folds import load_country_scheme, walk_forward
from horsetrack.core.eval.holdout import is_holdout_day
from horsetrack.countries.japan.models import stacking
from horsetrack.countries.japan.research import ensemble
from horsetrack.countries.japan.research.mining import EXPORT
from horsetrack.countries.japan.studies.meld import MEMBER_FILES

COUNTRY = "japan"
IX = (
    "base",
    "horse_x_jockey",
    "trainer_x_track",
    "horse_aptitude",
    "trainer_debut",
    "transfer_step",
)
IX_STEMS = tuple(f"ix_{b}_v1" for b in IX)
WRITABLE = ("rating_v1", "ability_v1", *IX_STEMS)  # the stems whose exports these tests write
STEMS = frozenset({*WRITABLE, "competition_v1", "lineage_v1", "p_speed_v1"})
COLUMN = {"rating_v1": "logp", "ability_v1": "p_ability"} | {f"ix_{b}_v1": f"u_{b}" for b in IX}
MINING = "board_flow_v1"


@pytest.fixture
def mx():
    from horsetrack.countries.japan.research import member_exports

    return member_exports


@pytest.fixture
def data_dir(tmp_path, monkeypatch) -> Path:
    root = tmp_path / "data"
    (root / "features" / COUNTRY).mkdir(parents=True)
    monkeypatch.setenv("HORSETRACK_DATA_DIR", str(root))
    return root


# --------------------------------------------------------------------------- synthetic exports


def quarter_label(day: date) -> str:
    return date(day.year, 3 * ((day.month - 1) // 3) + 1, 1).isoformat()


def scheme1():
    return dataclasses.replace(load_country_scheme(COUNTRY), min_train=1)


def expected_train_end(days) -> dict[str, date]:
    """walk_forward's train_end per quarter over `days`; an early dummy day gives every quarter
    of `days` (their first one included) a fold without changing any train_end."""
    dates = pd.to_datetime([date(2000, 1, 3), *days])
    return {f.test_start.isoformat(): f.train_end for f in walk_forward(dates, scheme=scheme1())}


def runners(days, *, seed: int, races_per_day: int = 2, labels: dict | None = None):
    """One row per runner: race_id `jra:<day>:<venue>:<NN>`, horse_id, race_date, oof_fold (the
    race day's quarter unless `labels` maps the race_id elsewhere) and every export column."""
    rng = np.random.default_rng(seed)
    labels = labels or {}
    parts = []
    for d, day in enumerate(days):
        for r in range(races_per_day):
            race = f"jra:{day.isoformat()}:{5 + d % 4:02d}:{r + 1:02d}"
            n = int(rng.integers(3, 7))
            horses = [f"{day.year}10{d:03d}{r:01d}{i:02d}" for i in range(n)]
            parts.append(
                pd.DataFrame(
                    {
                        "race_id": race,
                        "horse_id": horses,
                        "race_date": pd.Timestamp(day),
                        "oof_fold": labels.get(race, quarter_label(day)),
                        "logp": np.log(rng.uniform(0.02, 0.9, n)),  # not summing to 1
                        "sigma_before": rng.uniform(0.1, 0.5, n),
                        "p_ability": rng.uniform(0.01, 0.6, n),  # not summing to 1
                        "se_u": rng.uniform(0.1, 0.4, n),
                        **{f"u_{b}": rng.normal(0.0, 1.5, n) + k for k, b in enumerate(IX)},
                    }
                )
            )
    out = pd.concat(parts, ignore_index=True)
    out["race_date"] = pd.to_datetime(out["race_date"]).astype("datetime64[ns]")
    out["oof_fold"] = out["oof_fold"].astype("string")
    return out


def write_exports(
    data_dir: Path, rows: pd.DataFrame, exports=("rating", "ability", "interactions")
):
    """The meld's exports at their MEMBER_FILES names, each with its own columns."""
    columns = {
        "rating": ["logp", "sigma_before"],
        "ability": ["p_ability", "se_u"],
        "interactions": [f"u_{b}" for b in IX],
    }
    written = {}
    for export in exports:
        path = data_dir / "features" / COUNTRY / MEMBER_FILES[export][0]
        keys = ["race_id", "horse_id", "race_date", "oof_fold"]
        rows[keys + columns[export]].to_parquet(path, index=False)
        written[export] = path
    return written


def expected_logp(rows: pd.DataFrame, stem: str) -> np.ndarray:
    """The stem's member logp, from first principles: ln p renormalised, or log-softmax of u."""
    v = rows[COLUMN[stem]].to_numpy(dtype=float)
    v = np.log(v) if stem == "ability_v1" else v
    out = np.empty_like(v)
    for race in pd.unique(rows["race_id"]):
        at = (rows["race_id"] == race).to_numpy()
        top = v[at].max()
        out[at] = v[at] - top - np.log(np.exp(v[at] - top).sum())
    return out


def member_file(members_dir: Path, stem: str, cp: int) -> Path:
    return members_dir / f"{stem}-t{cp}.parquet"


def read_manifest(members_dir: Path) -> dict:
    return json.loads((members_dir / "level1-manifest.json").read_text())


def dropped_total(entry: dict) -> int:
    d = entry["rows_dropped"]
    return int(sum(d.values())) if isinstance(d, dict) else int(d)


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def day(s: str) -> date:
    return date.fromisoformat(s)


def as_day(value) -> date:
    return pd.Timestamp(value).date()


# A store calendar whose quarters start on varied days: each quarter's train_end differs
# (06-28, 09-30, 12-29, 03-27 below), so a constant or a quarter-start rule cannot pass.
STORE_DAYS = [
    day(s)
    for s in (
        "2019-01-06",
        "2019-05-12",
        "2019-10-06",
        "2020-01-12",
        "2020-04-05",
        "2020-07-05",
        "2020-08-23",
        "2020-10-11",
        "2020-11-22",
        "2021-01-05",
        "2021-02-14",
        "2021-04-03",
        "2021-06-13",
    )
]
EXPORT_DAYS = [d for d in STORE_DAYS if d >= date(2020, 7, 1)]


def store_folds():
    return walk_forward(pd.to_datetime(STORE_DAYS), scheme=scheme1())


# --------------------------------------------------------------------------- to_member_rows


@pytest.mark.parametrize("checkpoints", [None, (9, 4, 2)])
def test_each_export_row_becomes_one_member_row_per_checkpoint(mx, checkpoints):
    rows = runners(EXPORT_DAYS, seed=1)
    folds = store_folds()
    train_end = {f.test_start.isoformat(): f.train_end for f in folds}
    assert train_end["2021-01-01"] == date(2020, 12, 29)  # the fixture's premise
    kwargs = {} if checkpoints is None else {"checkpoints": checkpoints}
    cps = (11, 6) if checkpoints is None else checkpoints

    out = mx.to_member_rows(rows, member="ability_v1", folds=folds, **kwargs)

    assert set(out.columns) == set(EXPORT)
    assert len(out) == len(rows) * len(cps)
    assert set(out["member"].astype(str)) == {f"ability_v1-t{k}" for k in cps}
    assert not out.duplicated(["race_id", "horse_id", "member"]).any()
    keyed = rows[["race_id", "horse_id", "race_date", "oof_fold"]].astype(
        {"race_id": str, "horse_id": str, "oof_fold": str}
    )
    want = expected_logp(rows, "ability_v1")
    for k in cps:
        mine = out.loc[out["member"].astype(str) == f"ability_v1-t{k}"]
        got = mine.astype({"race_id": str, "horse_id": str}).merge(
            keyed.assign(want=want), on=["race_id", "horse_id"], how="inner", validate="1:1"
        )
        assert len(got) == len(rows)
        assert (got["member_fold"].astype(str) == got["oof_fold"]).all()
        ends = [as_day(v) for v in got["member_train_end"]]
        assert ends == [train_end[f] for f in got["oof_fold"]]
        assert all(e < as_day(r) for e, r in zip(ends, got["race_date"], strict=True))
        # a level-1 member uses only the card: the same logp at every checkpoint
        np.testing.assert_allclose(got["logp"].to_numpy(float), got["want"].to_numpy(), atol=1e-9)
        np.testing.assert_allclose(got["p"].to_numpy(float), np.exp(got["want"]), atol=1e-9)

    # the ticket's case: a 2021-Q1 row gives ability_v1-t11 and -t6, each with its quarter's end
    q1 = rows.loc[rows["oof_fold"] == "2021-01-01"].iloc[0]
    if checkpoints is None:
        hit = out.loc[
            (out["race_id"].astype(str) == q1["race_id"])
            & (out["horse_id"].astype(str) == q1["horse_id"])
        ]
        assert sorted(hit["member"].astype(str)) == ["ability_v1-t11", "ability_v1-t6"]
        assert set(hit["member_fold"].astype(str)) == {"2021-01-01"}
        assert {as_day(v) for v in hit["member_train_end"]} == {date(2020, 12, 29)}


def test_u_columns_are_log_softmaxed_within_race(mx):
    # the ticket's case: u {a: 0, b: ln 3} gives p {a: 0.25, b: 0.75}, in every block
    two = pd.DataFrame(
        {
            "race_id": "jra:2021-01-05:06:01",
            "horse_id": ["a", "b"],
            "race_date": pd.Timestamp("2021-01-05"),
            "oof_fold": pd.Series(["2021-01-01"] * 2, dtype="string"),
            **{f"u_{b}": [0.0 + k, np.log(3.0) + k] for k, b in enumerate(IX)},
        }
    )
    folds = store_folds()
    for stem in IX_STEMS:
        out = mx.to_member_rows(two, member=stem, folds=folds)
        for k in (11, 6):
            mine = out.loc[out["member"].astype(str) == f"{stem}-t{k}"].set_index("horse_id")
            np.testing.assert_allclose(
                mine.loc[["a", "b"], "p"].to_numpy(float), [0.25, 0.75], atol=1e-12
            )
            np.testing.assert_allclose(
                mine.loc[["a", "b"], "logp"].to_numpy(float), np.log([0.25, 0.75]), atol=1e-12
            )

    # varied races and blocks: each stem reads its own u column, normalised race by race
    rows = runners(EXPORT_DAYS, seed=2)
    for stem in IX_STEMS:
        out = mx.to_member_rows(rows, member=stem, folds=folds, checkpoints=(6,))
        got = out.astype({"race_id": str, "horse_id": str}).merge(
            rows[["race_id", "horse_id"]].assign(want=expected_logp(rows, stem)),
            on=["race_id", "horse_id"],
            validate="1:1",
        )
        assert len(got) == len(rows)
        np.testing.assert_allclose(got["logp"].to_numpy(float), got["want"].to_numpy(), atol=1e-9)
        sums = got.groupby("race_id")["p"].sum().to_numpy(float)
        np.testing.assert_allclose(sums, 1.0, atol=1e-9)


@pytest.mark.parametrize(
    ("stem", "column", "values"),
    [
        ("ability_v1", "p_ability", [0.1, 0.3]),
        ("ability_v1", "p_ability", [0.02, 0.06]),
        ("rating_v1", "logp", list(np.log([0.2, 0.6]))),
        ("rating_v1", "logp", list(np.log([0.5, 1.5]))),
    ],
)
def test_probability_columns_are_logged_and_renormalised_within_race(mx, stem, column, values):
    two = pd.DataFrame(
        {
            "race_id": "jra:2020-10-11:05:03",
            "horse_id": ["a", "b"],
            "race_date": pd.Timestamp("2020-10-11"),
            "oof_fold": pd.Series(["2020-10-01"] * 2, dtype="string"),
            "p_ability": [0.5, 0.5],
            "logp": [np.log(0.5)] * 2,
            "se_u": 0.2,
            "sigma_before": 0.3,
        }
    ).assign(**{column: values})
    out = mx.to_member_rows(two, member=stem, folds=store_folds())
    for k in (11, 6):
        mine = out.loc[out["member"].astype(str) == f"{stem}-t{k}"].set_index("horse_id")
        np.testing.assert_allclose(mine.loc[["a", "b"], "p"].to_numpy(float), [0.25, 0.75])
        np.testing.assert_allclose(
            mine.loc[["a", "b"], "logp"].to_numpy(float), np.log([0.25, 0.75])
        )

    # varied races: renormalised race by race, not over the file
    rows = runners(EXPORT_DAYS, seed=3)
    out = mx.to_member_rows(rows, member=stem, folds=store_folds(), checkpoints=(11,))
    got = out.astype({"race_id": str, "horse_id": str}).merge(
        rows[["race_id", "horse_id"]].assign(want=expected_logp(rows, stem)),
        on=["race_id", "horse_id"],
        validate="1:1",
    )
    assert len(got) == len(rows)
    np.testing.assert_allclose(got["logp"].to_numpy(float), got["want"].to_numpy(), atol=1e-9)


# --------------------------------------------------------------------------- dropped rows


def drop_cases():
    """Races whose oof_fold gives no out-of-fold quarter: null, blank, a quarter with no fold,
    and the label of a later quarter (whose fold trained on the race: in-sample)."""
    return {
        "jra:2020-08-23:06:01": pd.NA,
        "jra:2020-11-22:08:02": "",
        "jra:2021-02-14:06:02": "2018-04-01",
        "jra:2020-07-05:05:02": "2020-10-01",
    }


def test_rows_without_an_out_of_fold_quarter_are_dropped_and_counted(mx, data_dir):
    labels = drop_cases()
    rows = runners(EXPORT_DAYS, seed=4, labels=labels)
    bad = rows["race_id"].isin(list(labels)).to_numpy()
    assert 0 < bad.sum() < len(rows)
    folds = store_folds()
    train_end = {f.test_start.isoformat(): f.train_end for f in folds}

    out = mx.to_member_rows(rows, member="ability_v1", folds=folds)
    assert not out["race_id"].astype(str).isin(list(labels)).any()
    kept = rows.loc[~bad]
    assert len(out) == 2 * len(kept)
    got = out.astype({"race_id": str, "horse_id": str}).merge(
        rows[["race_id", "horse_id", "race_date"]], on=["race_id", "horse_id"]
    )
    # nothing in-sample: every row's member trained before its race day, to its own quarter's end
    for _, r in got.iterrows():
        assert as_day(r["member_train_end"]) < as_day(r["race_date"])
        assert r["member_fold"] == quarter_label(as_day(r["race_date"]))
        assert as_day(r["member_train_end"]) == train_end[r["member_fold"]]

    # counted in the manifest: export rows dropped, member rows written
    write_exports(data_dir, rows, exports=("ability",))
    manifest = mx.export_level1()
    entry = manifest["members"]["ability_v1"]
    assert entry["status"] == "written"
    assert dropped_total(entry) == int(bad.sum())
    assert entry["rows_written"] == 2 * len(kept)
    members_dir = data_dir / "features" / COUNTRY / "members"
    for cp in (11, 6):
        written = pd.read_parquet(member_file(members_dir, "ability_v1", cp))
        assert len(written) == len(kept)
        assert not written["race_id"].astype(str).isin(list(labels)).any()


# --------------------------------------------------------------------------- holdout


def first_day(start: date, holdout: bool) -> date:
    d = start
    while is_holdout_day(COUNTRY, d) != holdout:
        d += timedelta(days=1)
    return d


def test_holdout_days_are_never_read(mx, data_dir):
    # 2026-Q4: a development day before the holdout starts and one after it, and a holdout day;
    # 2027-Q1: a holdout day in the quarter's first week and a development day after it, so a
    # read holdout day would also move the quarter's train_end (to its day - 7).
    held_q4 = first_day(date(2026, 11, 28), True)
    dev_q4 = first_day(date(2026, 11, 28), False)
    held_q1 = first_day(date(2027, 1, 1), True)
    dev_q1 = first_day(held_q1 + timedelta(days=7), False)
    assert held_q1 <= date(2027, 1, 7) and held_q4 < date(2027, 1, 1)  # the fixture's premise
    days = sorted([date(2026, 10, 4), dev_q4, held_q4, held_q1, dev_q1])
    rows = runners(days, seed=5)
    held = {held_q4.isoformat(), held_q1.isoformat()}
    on_held = rows["race_date"].dt.date.astype(str).isin(held).to_numpy()
    assert on_held.any() and (~on_held).any()
    write_exports(data_dir, rows)
    dev_days = [d for d in days if d.isoformat() not in held]
    train_end = expected_train_end(dev_days)
    assert train_end["2027-01-01"] == date(2026, 12, 31)  # holdout read: held_q1 - 7 instead

    manifest = mx.export_level1()

    members_dir = data_dir / "features" / COUNTRY / "members"
    held_races = set(rows.loc[on_held, "race_id"])
    dev = rows.loc[~on_held]
    for stem in WRITABLE:
        entry = manifest["members"][stem]
        assert entry["status"] == "written", (stem, entry)
        assert entry["last_race_day"] == max(dev_days).isoformat()
        assert entry["first_race_day"] == min(dev_days).isoformat()
        for cp in (11, 6):
            written = pd.read_parquet(member_file(members_dir, stem, cp))
            assert not set(written["race_id"].astype(str)) & held_races
            assert set(written["race_id"].astype(str)) == set(dev["race_id"])
            got = written.astype({"race_id": str}).merge(
                dev[["race_id", "race_date"]].drop_duplicates(), on="race_id"
            )
            ends = [as_day(v) for v in got["member_train_end"]]
            assert ends == [train_end[quarter_label(as_day(d))] for d in got["race_date"]]


# --------------------------------------------------------------------------- the manifest


def test_a_missing_export_is_a_manifest_entry_with_its_reason(mx, data_dir, tmp_path):
    assert set(mx.LEVEL1) == STEMS
    assert all(len(v) == 4 for v in mx.LEVEL1.values())

    # only the ability and interactions exports, the latter without one block's column
    rows = runners(EXPORT_DAYS, seed=6)
    paths = write_exports(data_dir, rows, exports=("ability",))
    lacking = rows.drop(columns=["u_trainer_debut"])
    ix_path = data_dir / "features" / COUNTRY / MEMBER_FILES["interactions"][0]
    keys = ["race_id", "horse_id", "race_date", "oof_fold"]
    lacking[keys + [f"u_{b}" for b in IX if b != "trainer_debut"]].to_parquet(ix_path, index=False)

    out_dir = tmp_path / "elsewhere"
    manifest = mx.export_level1(members_dir=out_dir)

    assert read_manifest(out_dir) == json.loads(json.dumps(manifest, default=str))
    entries = manifest["members"]
    assert set(entries) == STEMS
    missing = {"rating_v1", "ix_trainer_debut_v1", "competition_v1", "lineage_v1", "p_speed_v1"}
    for stem in STEMS:
        entry = entries[stem]
        if stem in missing:
            assert entry["status"] == "missing", (stem, entry)
            assert isinstance(entry["reason"], str) and entry["reason"].strip(), (stem, entry)
            assert not list(out_dir.glob(f"{stem}-t*.parquet")), stem
        else:
            assert entry["status"] == "written", (stem, entry)
            source = paths["ability"] if stem == "ability_v1" else ix_path
            assert str(entry["file"]).endswith(source.name)
            assert entry["sha256"] == sha256(source)
            assert entry["rows_written"] == 2 * len(rows)
            assert dropped_total(entry) == 0
            for cp in (11, 6):
                assert member_file(out_dir, stem, cp).exists(), (stem, cp)
    # written under members_dir only
    assert not (data_dir / "features" / COUNTRY / "members").exists()


# --------------------------------------------------------------------------- the C4 feed


STACK_DAYS = [
    day(s)
    for s in (
        "2020-01-05",
        "2020-02-16",
        "2020-04-04",
        "2020-05-17",
        "2020-07-05",
        "2020-08-23",
        "2020-10-11",
        "2020-11-22",
        "2021-01-05",
        "2021-02-14",
        "2021-04-03",
        "2021-06-13",
    )
]


def harness_frame(rows: pd.DataFrame) -> pd.DataFrame:
    """The mining harness's level-1 rows (JRA-VAN side) of the same races at T-11 and T-6."""
    base = rows[["race_id", "horse_id", "race_date"]].assign(race_date=rows["race_date"].dt.date)
    return pd.concat([base.assign(checkpoint=cp) for cp in (11, 6)], ignore_index=True)


def mining_member(rows: pd.DataFrame, members_dir: Path) -> list[Path]:
    """board_flow_v1-t11 and -t6 in the harness's format, out of fold by quarter."""
    rng = np.random.default_rng(7)
    out = []
    for cp in (11, 6):
        v = rng.normal(0.0, 1.0, len(rows))
        logp = (
            v
            - pd.Series(v)
            .groupby(rows["race_id"].to_numpy())
            .transform(lambda s: np.log(np.exp(s).sum()))
            .to_numpy()
        )
        starts = [date.fromisoformat(quarter_label(d)) for d in rows["race_date"].dt.date]
        frame = pd.DataFrame(
            {
                "race_id": rows["race_id"].to_numpy(),
                "horse_id": rows["horse_id"].to_numpy(),
                "member": f"{MINING}-t{cp}",
                "logp": logp,
                "p": np.exp(logp),
                "member_fold": [s.isoformat() for s in starts],
                "member_train_end": pd.to_datetime([s - timedelta(days=30) for s in starts]),
            }
        )
        path = members_dir / f"{MINING}-t{cp}.parquet"
        members_dir.mkdir(parents=True, exist_ok=True)
        frame[list(EXPORT)].to_parquet(path, index=False)
        out.append(path)
    return out


def test_the_written_members_join_in_stacking_beside_a_mining_member(mx, data_dir):
    rows = runners(STACK_DAYS, seed=8)
    write_exports(data_dir, rows)
    members_dir = data_dir / "features" / COUNTRY / "members"
    mining_member(rows, members_dir)

    manifest = mx.export_level1()
    assert {s for s, e in manifest["members"].items() if e["status"] == "written"} == set(WRITABLE)

    frame = harness_frame(rows)
    files = sorted(members_dir.glob("*.parquet"))
    for cp in (11, 6):
        names = [f"{s}-t{cp}" for s in (*WRITABLE, MINING)]
        preds = ensemble.read_members(files, names)
        assert set(preds["member"]) == set(names)
        level1 = frame.loc[frame["checkpoint"] == cp].reset_index(drop=True)
        folds = walk_forward(level1["race_date"], scheme=scheme1())
        assert len(folds) == 4  # 2020-Q3 to 2021-Q2 scored, 2020-H1 trains only
        level2 = stacking.join_members(level1, folds, preds, members=names)
        assert len(level2.frame) == len(level1)  # every race kept: every member covers it
        windows = stacking.check_level2(level2, min_seasons=0.0)
        assert len(windows) == len(folds)
        assert set(level2.provenance["member"]) == set(names)


# --------------------------------------------------------------------------- reproducible


def test_a_rerun_writes_identical_files(mx, data_dir):
    rows = runners(EXPORT_DAYS, seed=9, labels={"jra:2020-08-23:06:01": pd.NA})
    sources = write_exports(data_dir, rows)
    members_dir = data_dir / "features" / COUNTRY / "members"
    other = mining_member(rows.loc[rows["oof_fold"].notna()], members_dir)
    before_sources = {k: sha256(p) for k, p in sources.items()}
    before_other = {p.name: sha256(p) for p in other}

    first = mx.export_level1()
    once = {p.name: p.read_bytes() for p in sorted(members_dir.iterdir()) if p.is_file()}
    second = mx.export_level1()
    twice = {p.name: p.read_bytes() for p in sorted(members_dir.iterdir()) if p.is_file()}

    assert json.loads(json.dumps(first, default=str)) == json.loads(json.dumps(second, default=str))
    assert "level1-manifest.json" in once
    assert {f"{s}-t{cp}.parquet" for s in WRITABLE for cp in (11, 6)} <= set(once)
    assert set(once) == set(twice)
    for name in once:
        assert once[name] == twice[name], name
    # the exports and the other members are read, never rewritten
    assert {k: sha256(p) for k, p in sources.items()} == before_sources
    assert {p.name: sha256(p) for p in other} == before_other


# --------------------------------------------------------------------------- the command


def test_the_export_level1_command_writes_the_members_and_manifest(data_dir):
    from typer.testing import CliRunner

    from horsetrack.cli import app

    rows = runners(EXPORT_DAYS, seed=10)
    write_exports(data_dir, rows, exports=("rating",))
    result = CliRunner().invoke(app, ["japan", "ensemble", "export-level1"])
    assert result.exit_code == 0, result.output
    members_dir = data_dir / "features" / COUNTRY / "members"
    manifest = read_manifest(members_dir)
    assert set(manifest["members"]) == STEMS
    assert manifest["members"]["rating_v1"]["status"] == "written"
    assert manifest["members"]["ability_v1"]["status"] == "missing"
    for cp in (11, 6):
        assert len(pd.read_parquet(member_file(members_dir, "rating_v1", cp))) == len(rows)
