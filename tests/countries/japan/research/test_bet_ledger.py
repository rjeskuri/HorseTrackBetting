"""Ticket #1023: private bet ledgers, `research/bet_ledger.py`.

Contract pinned here, in ``horsetrack.countries.japan.research.bet_ledger``:

- ``LEDGER_COLUMNS == ("family_id", "option_id", "race_id", "race_date", "meeting_id",
  "checkpoint", "pool", "combination", "stake", "paid", "placebo")``: one settled ticket a row,
  stake and paid in yen (a refund pays the stake back).
- ``write_ledger(bets, *, family_id, spec_hash, out_dir=None) -> Path`` writes
  ``<out_dir>/<family_id>-<spec_hash[:12]>.parquet``, ``out_dir`` by default
  ``$HORSETRACK_DATA_DIR/reports/ledgers``. Before it writes anything (no file, no folder) it
  refuses: a path inside the repository (``core.eval.reports.LicensedOutputInRepo``, D21: the
  ledgers are built on JRA-VAN boards and dividends), symlinks included; a row on a holdout day
  (``core.eval.holdout.is_holdout_day``, D14; a ValueError or RuntimeError), whether race_date
  holds dates, timestamps or ISO text; and a bets frame without one of the ledger columns (a
  KeyError or ValueError). Dropping ``family_id`` is not tested: the keyword may supply it.
- ``read_ledgers(paths, *, options=None) -> pd.DataFrame``: the ledgers' rows concatenated, only
  the ledger columns (in LEDGER_COLUMNS order; any other column of a file is never read), and
  only the rows whose option_id is in ``options`` when given.

Every bet is synthetic; the data directory is a temp directory.
"""

from __future__ import annotations

import shutil
import sys
from datetime import date, timedelta
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from horsetrack.core import paths
from horsetrack.core.eval.holdout import is_holdout_day
from horsetrack.core.eval.reports import LicensedOutputInRepo

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "frame"))
import load_synth  # noqa: E402  (poison_column: a column whose read fails)

REPO_ROOT = Path(__file__).resolve().parents[4]
COLUMNS = (
    "family_id",
    "option_id",
    "race_id",
    "race_date",
    "meeting_id",
    "checkpoint",
    "pool",
    "combination",
    "stake",
    "paid",
    "placebo",
)
FAMILY = "japan-synthetic-ledger-v1"
OTHER = "japan-synthetic-ledger-v2"
SPEC_HASH = "0f1e2d3c4b5a69788796a5b4c3d2e1f00f1e2d3c4b5a69788796a5b4c3d2e1f0"
OTHER_HASH = "a1b2c3d4e5f60718293a4b5c6d7e8f90a1b2c3d4e5f60718293a4b5c6d7e8f9"
_AFTER = [date(2026, 11, 28) + timedelta(days=i) for i in range(60)]
HELD_DAY = next(d for d in _AFTER if is_holdout_day("japan", d))
OPEN_DAY = next(d for d in _AFTER if not is_holdout_day("japan", d))  # after the start, development
DAYS = (date(2020, 2, 15), date(2021, 6, 5), OPEN_DAY)
WIN_OPTION = "WIN|cover1|k-@T-11"
QUINELLA_OPTION = "QUINELLA|cover-|k1.5@T-6"


def bet_ledger():
    # imported here so each test fails on its own while the module does not exist
    from horsetrack.countries.japan.research import bet_ledger as module

    return module


@pytest.fixture
def data(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    root = (tmp_path / "data").resolve()
    root.mkdir()
    monkeypatch.setenv(paths.DATA_DIR_VAR, str(root))
    return root


def bets(family: str = FAMILY, *, days=DAYS) -> pd.DataFrame:
    """Settled tickets of two options and a placebo on races of `days`: a winner, losers and a
    refund (paid == stake); one extra column a ledger does not keep."""
    rows = []
    for i, day in enumerate(days):
        meeting = f"jra:{day.isoformat()}:{('TOK', 'KYO', 'NAK')[i % 3]}"
        race = {
            "family_id": family,
            "race_id": f"{meeting}:{i + 3:02d}",
            "race_date": day,
            "meeting_id": meeting,
            "stake": 100.0,
            "note": "not a ledger column",
        }
        tickets = [
            (f"{family}/{WIN_OPTION}", 11, "WIN", "4", 280.0 + 10 * i, False),
            (f"{family}/{WIN_OPTION}", 11, "WIN", "7", 0.0, False),
            (f"{family}/{QUINELLA_OPTION}", 6, "QUINELLA", "1,4", 870.0, False),
            (f"{family}/{QUINELLA_OPTION}", 6, "QUINELLA", "4,7", 100.0, False),  # a refund
            (f"placebo:{family}/{WIN_OPTION}", 11, "WIN", "2", 0.0, True),
        ]
        for option, k, pool, combination, paid, placebo in tickets:
            rows.append(
                race
                | {
                    "option_id": option,
                    "checkpoint": k,
                    "pool": pool,
                    "combination": combination,
                    "paid": paid,
                    "placebo": placebo,
                }
            )
    return pd.DataFrame(rows)


def plain(frame: pd.DataFrame) -> list[tuple]:
    out = []
    for r in frame.to_dict("records"):
        out.append(
            (
                str(r["family_id"]),
                str(r["option_id"]),
                str(r["race_id"]),
                pd.Timestamp(r["race_date"]).date(),
                str(r["meeting_id"]),
                int(r["checkpoint"]),
                str(r["pool"]),
                str(r["combination"]),
                float(r["stake"]),
                float(r["paid"]),
                bool(r["placebo"]),
            )
        )
    return sorted(out)


def files_under(folder: Path) -> list[Path]:
    return sorted(p for p in folder.rglob("*") if p.is_file()) if folder.exists() else []


def test_a_ledger_round_trips_and_a_path_in_the_repository_is_refused(data, tmp_path):
    bl = bet_ledger()
    assert tuple(bl.LEDGER_COLUMNS) == COLUMNS
    written = bets()

    path = bl.write_ledger(written, family_id=FAMILY, spec_hash=SPEC_HASH)

    expected = data / "reports" / "ledgers" / f"{FAMILY}-{SPEC_HASH[:12]}.parquet"
    assert Path(path).resolve() == expected
    assert expected.is_file()
    back = bl.read_ledgers([path])
    assert list(back.columns) == list(COLUMNS)
    assert plain(back) == plain(written)

    # out_dir: the same name under it; two ledgers read together, kept to the given options
    other = bets(OTHER, days=(date(2019, 11, 2), date(2020, 8, 8)))
    out_dir = tmp_path / "elsewhere"
    other_path = bl.write_ledger(other, family_id=OTHER, spec_hash=OTHER_HASH, out_dir=out_dir)
    assert Path(other_path).resolve() == (out_dir / f"{OTHER}-{OTHER_HASH[:12]}.parquet").resolve()
    both = bl.read_ledgers([path, other_path])
    assert plain(both) == sorted(plain(written) + plain(other))
    keep = [f"{FAMILY}/{WIN_OPTION}", f"placebo:{OTHER}/{WIN_OPTION}"]
    kept = bl.read_ledgers([path, other_path], options=keep)
    union = pd.concat([written, other], ignore_index=True)
    assert len(kept) == 2 * len(DAYS) + 2
    assert plain(kept) == plain(union.loc[union["option_id"].isin(keep)])

    # D21: an out_dir inside the repository, as written or through a symlink, writes nothing
    targets = [
        REPO_ROOT / "reports" / "ledgers-must-not-exist",
        REPO_ROOT / "ledgers-must-not-exist",
    ]
    link = tmp_path / "into-repo"
    link.symlink_to(REPO_ROOT, target_is_directory=True)
    existed = {t: t.exists() for t in targets}
    try:
        for inside in (targets[0], link / "ledgers-must-not-exist"):
            with pytest.raises(LicensedOutputInRepo):
                bl.write_ledger(written, family_id=FAMILY, spec_hash=SPEC_HASH, out_dir=inside)
        for t in targets:
            assert not t.exists(), f"{t} was created inside the repository"
    finally:
        for t in targets:
            if t.exists() and not existed[t]:
                shutil.rmtree(t, ignore_errors=True)


def test_holdout_days_and_missing_columns_are_refused_before_writing(data, tmp_path):
    bl = bet_ledger()
    assert is_holdout_day("japan", HELD_DAY) and not is_holdout_day("japan", OPEN_DAY)
    default_dir = data / "reports" / "ledgers"

    # D14: one ticket on a holdout day refuses the whole ledger, before any file or folder; the
    # same column without that day is written, so the refusal is the holdout day's
    held_days = (date(2020, 2, 15), HELD_DAY, OPEN_DAY)
    as_given = {
        "date": lambda d: d,
        "timestamp": lambda d: pd.Timestamp(d),
        "text": lambda d: d.isoformat(),
    }
    for kind, convert in as_given.items():
        held = bets(days=held_days)
        held["race_date"] = [convert(d) for d in held["race_date"]]
        for out_dir in (None, tmp_path / f"held-{kind}"):
            with pytest.raises((ValueError, RuntimeError)):
                bl.write_ledger(held, family_id=FAMILY, spec_hash=SPEC_HASH, out_dir=out_dir)
        assert files_under(tmp_path / f"held-{kind}") == [], kind
        assert files_under(default_dir) == [], kind
        clean = bets()
        clean["race_date"] = [convert(d) for d in clean["race_date"]]
        path = bl.write_ledger(
            clean, family_id=FAMILY, spec_hash=SPEC_HASH, out_dir=tmp_path / f"ok-{kind}"
        )
        assert Path(path).is_file(), kind

    # the schema: each ledger column missing refuses, before any file
    for column in COLUMNS:
        if column == "family_id":
            continue
        partial = bets().drop(columns=[column])
        with pytest.raises((KeyError, ValueError)):
            bl.write_ledger(
                partial, family_id=FAMILY, spec_hash=SPEC_HASH, out_dir=tmp_path / column
            )
        assert files_under(tmp_path / column) == [], column
    assert files_under(default_dir) == []


def test_read_ledgers_reads_only_the_ledger_columns(data, tmp_path):
    """A ledger file with another column, poisoned so any read of it fails, still reads."""
    bl = bet_ledger()
    frame = bets().drop(columns=["note"])
    table = pa.Table.from_pandas(frame, preserve_index=False)
    table = table.append_column("extra_column", pa.array(["x" * 50] * len(frame), pa.string()))
    path = tmp_path / f"{FAMILY}-{SPEC_HASH[:12]}.parquet"
    pq.write_table(table, path, compression="none", use_dictionary=False)
    load_synth.poison_column(path, "extra_column")
    with pytest.raises((OSError, pa.ArrowException)):  # the poison holds
        pq.read_table(path, columns=["extra_column"])

    back = bl.read_ledgers([path], options=[f"{FAMILY}/{QUINELLA_OPTION}"])

    assert list(back.columns) == list(COLUMNS)
    assert len(back) == 2 * len(DAYS)
    assert plain(back) == plain(frame.loc[frame["option_id"] == f"{FAMILY}/{QUINELLA_OPTION}"])
