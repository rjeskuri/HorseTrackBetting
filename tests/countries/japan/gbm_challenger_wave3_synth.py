"""Synthetic pieces for the GBM challenger's wave 3 rerun (#1338), on top of `gbm_challenger_synth`.

Nothing here calls the code under test (`studies.gbm_challenger_wave3`). The world is
`gbm_challenger_synth.world()` with one more family, `ADDED` ("beta": two columns of seeded noise,
each missing at random), standing in for the families the rerun adds to the anchor's (wave 3's
course_draw, going and field_relative, and the rest of the 13-concept store). `ADDED_FILLS` gives
it a different declared fill per decision, so a fill hard-coded across decisions shows.

#1306's export (family `japan-gbm-challenger-v1`) is written by hand in its layout
(`gbm_challenger._export`): `<data>/features/japan/models/gbm_softmax/<decision>/
japan-gbm-challenger-v1-<v1 spec hash[:16]>/<quarter>/<member>-predictions.parquet` with race_id,
horse_id, p, f, u, one row per runner priced at d in a kept race of the quarter, for the one member
#1306's frozen rule chose (the export names no member anywhere else). `previous_p` is
softmax(0.85 ln q_d + 0.2 z), z seeded noise unlike the anchor's, so a comparison against the
wrong reference shows.

`write_previous(..., decoys=True)` also plants what a reader must not use: an unreadable
`<member>.json` (the fitted model) beside each quarter's predictions, another family version's
export (`japan-gbm-challenger-v1-0000000000000000`, uniform p) and a `2020Q4` folder (not a frozen
quarter) whose parquet is not a parquet file.
"""

from __future__ import annotations

from pathlib import Path

import gbm_challenger_synth as gs
import numpy as np
import pandas as pd

V1_FAMILY = "japan-gbm-challenger-v1"
V2_FAMILY = "japan-gbm-challenger-v2"
ANCHOR_FAMILY = "japan-win-return-v3"
ADDED = {"beta": ["beta_level", "beta_rate"]}
ADDED_FILLS = {"BET": {"beta": "fold_mean"}, "T-3": {"beta": "median"}}
OTHER_VERSION = "0" * 16


def with_added(frames: dict[str, pd.DataFrame], seed: int = gs.SEED + 38) -> dict:
    """`frames` with the ADDED family's columns: seeded noise, about 20% missing."""
    out = {}
    for k, (decision, frame) in enumerate(sorted(frames.items())):
        rng = np.random.default_rng(seed + k)
        n = len(frame)
        level = np.where(rng.random(n) < 0.2, np.nan, rng.normal(0.0, 1.0, n))
        rate = np.where(rng.random(n) < 0.2, np.nan, rng.uniform(0.0, 0.3, n))
        out[decision] = frame.assign(beta_level=level, beta_rate=rate)
    return out


def world() -> dict[str, pd.DataFrame]:
    return with_added(gs.world())


def previous_p(rows: pd.DataFrame) -> np.ndarray:
    z = np.random.default_rng(gs.SEED + 99).normal(0.0, 1.0, len(rows))
    return gs.race_softmax(0.85 * np.log(gs.market_q(rows)) + 0.2 * z, rows["race_id"].to_numpy())


def previous_root(data: Path, decision: str, spec_hash: str, family_id: str = V1_FAMILY) -> Path:
    base = data / "features" / "japan" / "models" / "gbm_softmax" / decision
    return base / f"{family_id}-{spec_hash[:16]}"


def _table(rows: pd.DataFrame, p: np.ndarray) -> pd.DataFrame:
    race = rows["race_id"].to_numpy()
    ln_p = np.log(p)
    f = ln_p - pd.Series(ln_p).groupby(race).transform("mean").to_numpy()
    ln_q = np.log(gs.market_q(rows))
    return pd.DataFrame(
        {"race_id": race, "horse_id": rows["horse_id"].to_numpy(), "p": p, "f": f, "u": ln_q + f}
    )


def write_previous(
    data: Path,
    spec: dict,
    spec_hash: str,
    frames: dict,
    member: str,
    make_p=previous_p,
    *,
    decoys: bool = True,
) -> pd.DataFrame:
    """#1306's export of its chosen `member`, per decision x quarter of the v1 `spec`; returns the
    p as written: decision, quarter, race_id, horse_id, p."""
    written = []
    for decision in spec["decisions"]:
        rows = gs.scored_rows(frames[decision], spec["quarters"])
        table = _table(rows, make_p(rows))
        label = rows["quarter"].to_numpy()
        root = previous_root(data, decision, spec_hash)
        other = previous_root(data, decision, OTHER_VERSION)
        for quarter in spec["quarters"]:
            sub = table[label == quarter].reset_index(drop=True)
            folder = root / quarter
            folder.mkdir(parents=True, exist_ok=True)
            sub.to_parquet(folder / f"{member}-predictions.parquet", index=False)
            written.append(
                sub[["race_id", "horse_id", "p"]].assign(decision=decision, quarter=quarter)
            )
            if decoys:
                (folder / f"{member}.json").write_text("{not a fitted model", "utf-8")
                size = sub.groupby("race_id")["p"].transform("size").to_numpy(dtype=float)
                (other / quarter).mkdir(parents=True, exist_ok=True)
                sub.assign(p=1.0 / size).to_parquet(
                    other / quarter / f"{member}-predictions.parquet", index=False
                )
        if decoys:
            stray = root / "2020Q4"
            stray.mkdir(parents=True, exist_ok=True)
            (stray / f"{member}-predictions.parquet").write_bytes(b"not a parquet file")
    return pd.concat(written, ignore_index=True)
