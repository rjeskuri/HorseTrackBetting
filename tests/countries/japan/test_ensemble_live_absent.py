"""Ticket #1026: the live stack and a member with no live input, `board/ensemble_live.py`.

Contract pinned here (the coder implements what these tests call):

- `ensemble_p(inputs, fit, *, q_proj)`: when the live fit was made with absent "zero" (the fit
  JSON's top-level key "absent" is "zero", as `research.ensemble.fit_live` writes it), a member
  with no live input for the race (its features missing for every runner: NaN, or the columns not
  in the inputs) contributes logp 0 to every runner, so the race's p is the stack's without that
  member's terms, as the history's `join_members(..., absent="zero")` row with that member 0.0
  gives it. A member with input for part of the race still raises `MissingInput` (the history
  drops that race).
- Without the key, or with "drop", a missing input raises `MissingInput` as before.

Every value is made up (`ensemble_live_fakes`).
"""

from __future__ import annotations

import copy
import math

import numpy as np
import pandas as pd
import pytest

from horsetrack.countries.japan.board.ensemble_live import MissingInput, ensemble_p
from horsetrack.countries.japan.models.meta import MetaFit, MetaSpec

# isort: split
import ensemble_live_fakes as elf

CASES = [
    # (seed, quadratic, era, checkpoint, runners, the member without input)
    (3, False, True, 11, 9, elf.FORM),
    (4, True, False, 6, 14, elf.FORM),
    (5, True, True, 11, 6, elf.BOARD),
    (6, False, False, 6, 12, elf.BOARD),
]


def q_of(horses: list[int], seed: int) -> dict[int, float]:
    rng = np.random.default_rng(seed)
    return {h: float(v) for h, v in zip(horses, rng.dirichlet(np.ones(len(horses))), strict=True)}


def member_columns(fit: dict, member: str, k: int) -> list[str]:
    return list(fit["member_fits"][member][str(k)]["features"])


def without_member(fit: dict, member: str) -> dict:
    """The same live fit with `member` and every term of it removed from each checkpoint."""
    out = copy.deepcopy(fit)
    for stack in out["checkpoints"].values():
        spec = stack["spec"]
        spec["members"] = [m for m in spec["members"] if m != member]
        terms = {name for name, _, _ in MetaSpec(**spec).terms()}
        stack["coef"] = {k: v for k, v in stack["coef"].items() if k in terms}
        stack["se"] = {k: v for k, v in stack["se"].items() if k in terms}
    out["member_fits"] = {m: f for m, f in out["member_fits"].items() if m != member}
    out["members"] = [m for m in out["members"] if m != member]
    return out


def history_p(inputs, fit: dict, member: str, q_proj: dict[int, float]) -> dict[int, float]:
    """The history's reading: the stack's MetaFit over the members' logp with `member` 0.0."""
    k = str(int(inputs["checkpoint"].iloc[0]))
    horses = sorted(q_proj)
    q = np.array([q_proj[h] for h in horses])
    ln_q = np.log(q / q.sum())
    rows = inputs.set_index("horse_no").loc[horses]
    stack = fit["checkpoints"][k]
    spec = MetaSpec(**stack["spec"])
    frame = pd.DataFrame({"race_id": ["R"] * len(horses), elf.ERA: 0.0})
    for name in spec.members:
        if name == member:
            frame[name] = 0.0
            continue
        m = fit["member_fits"][name][k]
        z = (rows[m["features"]].to_numpy(float) - np.asarray(m["mean"])) / np.asarray(m["std"])
        u = ln_q + z @ np.asarray(m["beta"])
        frame[name] = u - u.max() - np.log(np.exp(u - u.max()).sum())
    stacked = MetaFit(
        spec=spec,
        coef=pd.Series(stack["coef"], dtype=float),
        se=pd.Series(stack["se"], dtype=float),
        loglik=-1.0,
        n_races=1,
    )
    return dict(zip(horses, stacked.predict(frame, q).tolist(), strict=True))


def no_input(inputs: pd.DataFrame, columns: list[str], how: str) -> pd.DataFrame:
    if how == "nan":
        return inputs.assign(**dict.fromkeys(columns, np.nan))
    return inputs.drop(columns=columns)


@pytest.mark.parametrize("how", ["nan", "no columns"])
@pytest.mark.parametrize(("seed", "quadratic", "era", "k", "n", "member"), CASES)
def test_a_member_without_live_input_adds_nothing_for_an_absent_zero_stack(
    seed: int, quadratic: bool, era: bool, k: int, n: int, member: str, how: str
) -> None:
    horses = list(range(1, n + 1))
    q_proj = q_of(horses, seed + 7)
    fit = elf.live_fit(seed, quadratic=quadratic, era=era) | {"absent": "zero"}
    inputs = elf.synthetic_inputs(horses, k, seed=seed + 40)
    blank = no_input(inputs, member_columns(fit, member, k), how)

    got = ensemble_p(blank, fit, q_proj=q_proj)
    # the stack without the member's terms, by the tests' own reference maths
    want = elf.reference_p(inputs, without_member(fit, member), q_proj)
    history = history_p(inputs, fit, member, q_proj)
    assert set(got) == set(horses) and all(isinstance(h, int) for h in got)
    assert math.isclose(math.fsum(got.values()), 1.0, rel_tol=1e-9)
    for h in horses:
        assert math.isclose(got[h], want[h], rel_tol=1e-7, abs_tol=1e-12), (h, got[h], want[h])
        assert math.isclose(want[h], history[h], rel_tol=1e-9, abs_tol=1e-12), h

    # whatever the member's coefficients, the race is the same
    for scale in (-3.0, 0.25, 6.0):
        bent = copy.deepcopy(fit)
        coef = bent["checkpoints"][str(k)]["coef"]
        for name in list(coef):
            if name == member or name.startswith(f"{member}:"):
                coef[name] = coef[name] * scale + 0.5
        moved = ensemble_p(blank, bent, q_proj=q_proj)
        for h in horses:
            assert math.isclose(moved[h], got[h], rel_tol=1e-7, abs_tol=1e-12), (scale, h)

    # with its input the member counts: the full stack differs from the one without it
    full = ensemble_p(inputs, fit, q_proj=q_proj)
    reference = elf.reference_p(inputs, fit, q_proj)
    for h in horses:
        assert math.isclose(full[h], reference[h], rel_tol=1e-7, abs_tol=1e-12), h
    assert max(abs(full[h] - got[h]) for h in horses) > 1e-4

    # input for part of the race is not absence: the history drops that race, live refuses
    partial = inputs.copy()
    partial.loc[partial.index[1], member_columns(fit, member, k)[0]] = np.nan
    with pytest.raises(MissingInput):
        ensemble_p(partial, fit, q_proj=q_proj)


@pytest.mark.parametrize("how", ["nan", "no columns"])
@pytest.mark.parametrize("mode", ["unset", "drop"])
@pytest.mark.parametrize(("seed", "quadratic", "era", "k", "n", "member"), CASES[:2] + CASES[2:3])
def test_a_drop_stack_still_raises_missing_input(
    seed: int, quadratic: bool, era: bool, k: int, n: int, member: str, mode: str, how: str
) -> None:
    horses = list(range(1, n + 1))
    q_proj = q_of(horses, seed + 7)
    fit = elf.live_fit(seed, quadratic=quadratic, era=era)
    if mode == "drop":
        fit = fit | {"absent": "drop"}
    inputs = elf.synthetic_inputs(horses, k, seed=seed + 40)
    blank = no_input(inputs, member_columns(fit, member, k), how)
    with pytest.raises(MissingInput):
        ensemble_p(blank, fit, q_proj=q_proj)
    # the switch is the fit's absent mode: the same inputs under a zero stack give a p
    got = ensemble_p(blank, fit | {"absent": "zero"}, q_proj=q_proj)
    assert set(got) == set(horses)
    assert math.isclose(math.fsum(got.values()), 1.0, rel_tol=1e-9)
