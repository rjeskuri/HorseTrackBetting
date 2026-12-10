# Experiment report: Multi-pool combination and confidence-stacking router with exact intra-race covariance (Japan, #1360)

Ticket #1360 (epic #1185). Family `japan-combination-playbook-v1` (hypothesis `E1360`). Modules `studies/combination_playbook.py` and `studies/combination_playbook_run.py`, command `horsetrack japan combination-playbook`. **Nothing is adopted** (D16, D17, D19): every variant is a registry record, no holdout is opened and no stake follows automatically.

**Every figure is withheld (D21).** The study reads JRA-VAN runs and payout/pool-size labels, `#1359`'s post-calibrated `(EV_cal, SD_ticket, conf_dml)` candidate exports (built on JRA-VAN, JRDB and Team-Nave), and `#1307`'s Plackett-Luce finishing-order exports, so every return, bootstrap interval, intra-race correlation, combination-pattern share, class-tier regime table, SPA p-value, StepM superior set, settled paper-replay ledger, recommended router identity and resolved upstream ordering identity lives in the private report (`$HORSETRACK_DATA_DIR/reports/combination-playbook/japan-combination-playbook-v1-5d92e2307fee3045.md`), the private SPA/StepM JSON (`$HORSETRACK_DATA_DIR/reports/combination-playbook/japan-combination-playbook-v1-5d92e2307fee3045-spa-stepm.json`), the private paper replay (`$HORSETRACK_DATA_DIR/reports/combination-playbook/japan-combination-playbook-v1-5d92e2307fee3045-paper-replay.md`), the private live spec (`$HORSETRACK_DATA_DIR/features/japan/models/combination_playbook/japan-combination-playbook-v1-5d92e2307fee3045-live-spec.json`), and the registry records; this page gives no figure, sign, outcome count or selection identity.

## Owner decision used

- **Locked candidate pool set (owner, 2026-12-10):** restricts the candidate pool universe strictly to `WIN`, `PLACE`, `BRACKET_QUINELLA` (`枠連`), and `QUINELLA` (`馬連`), excluding `WIDE` (`QUINELLA_PLACE`), `TRIO` (`三連複`), and `FORECAST` (Exacta).
- **D7, D9, D14, D16, D17, D19 & D21:** causal `T-3 -> BET` decision-time routing on strictly prior-quarter (`< k`) post-calibrated inputs, flat-stake evaluation with `¥1,000` capacity dilution on `BRACKET_QUINELLA`, D7 one-sided 95% meeting-cluster bootstrap, and joint family multiple-testing control via Hansen's SPA and Romano-Wolf StepM (`block_size = 5`, `FWER = 0.05`). Holdout days are skipped unread via `development_filter`; all empirical outputs and live bundle artifacts stay outside git under `$HORSETRACK_DATA_DIR`.

## Hypothesis

In races with multiple overlays across `WIN`, `PLACE`, `BRACKET_QUINELLA`, and `QUINELLA`, forcing a strict `either/or` single-ticket choice per race leaves positive marginal expected value unused when distinct pools share partial or negative payoff correlation, whereas naive multi-ticket stacking ignores horse-in-bracket and horse-in-pair outcome overlap and multi-combination variance. Computing the exact intra-race ticket payoff covariance matrix `Sigma_race` over all $N(N-1)(N-2)$ ordered top-3 Plackett-Luce states `(i_1, i_2, i_3)` from `#1307`'s decision-time runner strengths `(u, gamma_2, gamma_3)` and gating multi-pool combinations on `#1359`'s post-calibrated `EV_cal >= 1 + m`, orthogonal non-market consensus `conf_dml > 0`, and covariance-penalized marginal utility `(EV_cal - 1) - lambda_var * delta_var >= 0.75 * m` allows disciplined confidence stacking across distinct pools without over-concentrating correlated single-horse risk. The null: no single-ticket or multi-pool combination rule beats break-even after own-stake capacity dilution and family-wide multiple-testing adjustment.

## Method (frozen in the spec before any scored read)

- **Exact intra-race top-3 state-space covariance `Sigma_race`:** for each `(decision, race_id)`, enumerates all ordered top-3 finishing states `(i_1, i_2, i_3)` on the decision-time active priced field (`k_places` derived from the decision-time active runner count under JRA pre-sales withdrawal rules) weighted by `#1307`'s discounted Plackett-Luce probabilities `P(i_1, i_2, i_3)`, maps candidate `WIN`, `PLACE`, `BRACKET_QUINELLA`, and `QUINELLA` hit indicators onto the shared state space, scales ticket payoffs to match each candidate's decision-time `SD_ticket`, and forms the exact positive semi-definite covariance and correlation matrices `(cov, corr)`.
- **Causal two-pass `T-3 -> BET` clock and compact 12-variant combination family (`4 modes x 3 post-calibrated margins m in {0.04, 0.08, 0.12}` across `2021Q4-2026Q3`):**
  1. `either_or_best1`: causal `T-3` (`WIN`, `BRACKET_QUINELLA`) -> `BET` (any remaining locked pool on races without a `T-3` commitment), placing at most 1 ticket per race ranked by `(EV_cal - 1) / SD_ticket`.
  2. `two_pass_uncorrelated`: commits at most 1 `T-3` ticket (`WIN` or `BRACKET_QUINELLA`) and adds at most 1 `BET` ticket (`PLACE` or `QUINELLA`) only when exact intra-race ticket correlation satisfies `rho_ab <= 0.25`.
  3. `two_pass_confidence_stack`: commits up to 2 distinct-pool tickets at `T-3` (`WIN`, `BRACKET_QUINELLA`) and stacks up to `max_tickets = 3` total distinct-pool tickets per race at `BET` (`PLACE`, `QUINELLA`) when candidates satisfy `EV_cal >= 1 + m`, `conf_dml > 0`, and greedy covariance-penalized marginal utility `(EV_cal - 1) - 0.0004 * delta_var >= 0.75 * m` (where `delta_var = cov_ii + 2 * sum_{j in S} cov_ij`).
  4. `single_horizon_bet_stack`: evaluates the same DML-gated covariance-penalized confidence-stacking allocator strictly at `BET` across all 4 locked pools.
- **Settlement, combination-pattern diagnostics, and private Saturday live bundle refresh:** settles all routed tickets at real JRA-VAN dividends (accounting for refunds and the exact per-race count of active `BRACKET_QUINELLA` tickets in `¥1,000` capacity dilution), breaks down combination patterns (`WIN`, `BRACKET_QUINELLA`, `PLACE`, `QUINELLA`, `BRACKET_QUINELLA+WIN`, `BRACKET_QUINELLA+PLACE`, `BRACKET_QUINELLA+QUINELLA`, etc.) overall and by `class_tier`, writes a private paper replay on the final settled development days, and refreshes `$HORSETRACK_DATA_DIR/features/japan/models/live/2026-12-12-playbook/` with full-development (`<= 2026Q3`, zero holdout days opened) PAV EV post-calibrators and the locked 4-pool live spec.

## Execution

Frozen and scored as `japan-combination-playbook-v1`, spec sha256 `5d92e2307fee3045cac6e8ff6c7da169aecacd7ffeba4c698fbb3e9f9fabb305` (git `1ad0d3d`, 2026-12-10, exit 0). All 12 counted variants scored across `2021Q4-2026Q3` on development days only with zero failed records and zero holdout days opened.

## Results

Withheld (D21). All router return tables, combination-pattern breakdowns, class-tier regime tables, settled development-day paper replay ledgers, and joint Hansen SPA / Romano-Wolf StepM statistics live in `$HORSETRACK_DATA_DIR/reports/combination-playbook/japan-combination-playbook-v1-5d92e2307fee3045.md`, `$HORSETRACK_DATA_DIR/reports/combination-playbook/japan-combination-playbook-v1-5d92e2307fee3045-spa-stepm.json`, `$HORSETRACK_DATA_DIR/reports/combination-playbook/japan-combination-playbook-v1-5d92e2307fee3045-paper-replay.md`, and the family's registry records.

## Alternatives rejected and why

- **Diagonal/independent multi-pool variance assumption:** rejected because a `WIN` or `PLACE` ticket on a runner sitting inside a backed `BRACKET_QUINELLA` bracket or `QUINELLA` pair carries positive top-3 state-space payoff covariance, whereas disjoint brackets carry negative covariance; exact enumeration over `(i_1, i_2, i_3)` captures both without Monte Carlo noise.
- **Deriving `k_places` from declared card size instead of decision-time active field size:** rejected because JRA pre-sales withdrawals reducing a declared 8-runner race to 7 active runners at sales open pay 2 places rather than 3.
- **Letting `T-3` ticket selection read `BET` candidate values or `BET` ordering matrices:** rejected because `T-3` commitments happen ~2 minutes before `BET` and must be invariant to `BET` perturbations (enforced by unit test).

## What this rules out

Withheld (D21): every return, interval, combination-pattern share, correlation and SPA/StepM statistic lives in the private reports and registry records. Read against the frozen protocol, the run compares `either/or` single-ticket selection against correlation-capped and DML-gated covariance-penalized multi-pool stacking across `WIN`, `PLACE`, `BRACKET_QUINELLA`, and `QUINELLA` over development quarters `2021Q4-2026Q3` only. None of it opens or speaks for the locked holdout, and it is a single run (ledger).

## Leaderboard rows

One row per frozen `mode x margin` (`4 x 3 = 12` rows). Built on licensed sources, so only option patterns are listed here, with no rank or figure (D21). The public `docs/leaderboard/japan.md` is not regenerated by this PR, and no committed registry summary is written (#1336).

- `japan-combination-playbook-v1/{either_or_best1,two_pass_uncorrelated,two_pass_confidence_stack,single_horizon_bet_stack}:m{0.04,0.08,0.12}`

## Follow-ups

Paper/manual race-day shadow execution on Saturday development cards using `$HORSETRACK_DATA_DIR/features/japan/models/live/2026-12-12-playbook/` under flat `¥1,000` stakes (`live/betting.yaml` limits remain owner-controlled under D19), while keeping Sunday holdout cards unopened (D14).
