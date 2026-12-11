# Experiment report: Dynamic concave-impact covariance staking v2 with 2x Bracket wheeling and ¥10,000 vs ¥20,000 caps (Japan, #1371)

Ticket #1371 (epic #1185). Family `japan-dynamic-staking-v2` (hypothesis `E1371`). Modules `studies/dynamic_staking_v2.py` and `studies/dynamic_staking_v2_run.py`, command `horsetrack japan dynamic-staking-v2`. **Nothing is adopted into live configuration automatically** (D16, D17, D19): every variant is a registry record, `betting.yaml` is untouched, no holdout is opened and no bet is placed by code.

**Every figure is withheld (D21).** The study reads JRA-VAN runs, realized dividends and 4-pool Yen totals (`y_pool_yen_{win,place,bracket_quinella,quinella}`), `#1370`'s causal meta-calibrated OOF candidate parquets (`ev_meta_post`, `se_meta_est`, `odds_eff_d`, `odds_band`, `v_hat_pool`, `payout_rate_race`, `conf_dml`, fine-regime columns; built on JRA-VAN, JRDB and Team-Nave), and `0a` (`dual_stage_order`, falling back to `#1307` `gbm_blend_pl`) decision-time ordering strengths, so every capital-weighted return, daily Yen P&L statistic, 3-venue Saturday race-day outlay quantile, drawdown, rescued `WIN` share, stake distribution, pool x odds-band profile, sub-regime allocation row, paper-replay ledger, SPA p-value, StepM superior set, recommended staking variant identity and refreshed live bundle artifact lives outside git under `$HORSETRACK_DATA_DIR/reports/dynamic-staking-v2/`, `$HORSETRACK_DATA_DIR/features/japan/models/dynamic_staking_v2/`, `$HORSETRACK_DATA_DIR/features/japan/models/live/2026-12-12-playbook/`, and the registry records; this page gives no figure, sign, outcome count or selection identity.

## Owner decision used

- **Locked 4-pool universe and `¥10,000` vs `¥20,000` variable ticket caps (owner, 2026-12-10):** locks the candidate pool set strictly to `WIN`, `PLACE`, `BRACKET_QUINELLA` (`枠連`), and `QUINELLA` (`馬連`), excluding `WIDE`, `TRIO`, and `FORECAST` (fail closed), and authorizes evaluating mathematical on-the-fly integer stake sizing on the JRA `¥100`-unit grid (`min_stake_yen = 100`, `stake_step_yen = 100`) at both `max_stake_yen = 10000` and `max_stake_yen = 20000` against the `flat_1000` D19 flat-stake comparator while keeping `countries/japan/config/betting.yaml` and `bets/pat.py` unchanged unless edited by the owner.
- **D7, D9, D14, D16, D17, D19 & D21:** strictly prior-quarter (`< q`) causal upstream inputs (`#1370` meta-calibrated OOF parquets and `0a`/`#1307` ordering cards), strict causal `T-3 -> BET` two-pass optimization, exact per-race `payout_rate_race` + multi-ticket `S_pool` 4-pool settlement dilution, D7 one-sided 95% meeting-cluster ratio bootstrap, and joint family multiple-testing control via Hansen's SPA and Romano-Wolf StepM (`block_size = 5`, `FWER = 0.05`) on meeting net Yen loss vs break-even (`0` Yen). Holdout days are skipped unread via `development_filter`; all empirical outputs and live bundles stay outside git under `$HORSETRACK_DATA_DIR`.

## Hypothesis

1. **Unified `R_lcb > 1.0` gating without the `1.03` step-PAV pre-cliff or binary cell veto:** replacing `#1365`'s `ev_cal >= 1.03` step-PAV pre-filter and 10-cell binary veto (`cell_shrunk_ret_oof > 100`) with `#1370`'s continuous 2D `(EV_raw, odds_band)` + fine-regime posterior `(ev_meta_post, se_meta_est)` directly under `R_lcb = ev_meta_post - kappa_lcb * se_meta_est > 1.0` and `conf_dml > 0` rescues low-variance `< 6x` `WIN` overlays with `1.0 < R_lcb < 1.03` while allowing epistemic uncertainty `se_meta_est` to down-weight sparse or high-variance cells continuously.
2. **`2x BRACKET_QUINELLA` wheeling, joint `S_pool` dilution & `¥20,000` deep-pool cap:** extending discrete `¥100`-grid coordinate ascent (`solve_race_stakes_v2`) to wheel up to `2` `BRACKET_QUINELLA` combinations and dutch up to `2` `WIN` overlays while modeling joint same-pool dilution `S_pool = sum_{j in pool} s_j` at each race's exact `payout_rate_race` (`takeout.race_takeout`) and total covariance `Omega = Sigma_race + Omega_ep` (top-3 Plackett-Luce outcome covariance plus PSD shared-anchor epistemic covariance) rewards mutually exclusive disjoint bracket pairs `(1,2) & (3,4)` over anchor-overlapping pairs `(1,2) & (1,3)`, allows deep-pool `WIN`/`PLACE` convictions to scale past `¥10,000` under `cap20000`, and automatically self-caps thin `BRACKET_QUINELLA` pools before marginal concave profit turns negative. The null: no staking rule in the frozen 12-variant family beats break-even (`0` Yen net loss) after exact 4-pool `payout_rate_race` + `S_pool` dilution and family-wide multiple-testing control.

## Method (frozen in the spec before any scored read)

- **Unified causal candidate entry & per-pool caps (`solve_race_stakes_v2`):**
  - Excludes jump races, floor-bound pools, `conf_dml <= 0`, and non-positive LCB edge `R_lcb <= 1.0` with no `1.03` pre-cliff and no binary sub-regime veto.
  - Ranks eligible candidates per race by `(R_lcb - 1) / sd_ticket` and enforces per-pool caps (`max_win_dutch = 2` on `WIN`, `max_waku_dutch in {1, 2}` on `BRACKET_QUINELLA`, `1` on `PLACE`, `1` on `QUINELLA`; up to `max_tickets = 6` per race).
- **Joint same-pool concave impact & shared-anchor covariance solver (`solve_race_stakes_v2`):**
  - Models combination $i$'s effective crowd backing from strictly `< q` pool depth `v_hat_pool` and exact per-race `payout_rate_race` $\rho_{r,p}$ as $w_i = (\rho_{r,p} / K_i) \, \hat{V}_i / \max(O_{i,d}, 1.1)$ ($K_i = \max(k_{\text{places}}, 1)$ for `PLACE`, else $1$).
  - Maximizes $\sum_i s_i \bigl(R_{\text{lcb},i} \min\bigl(\frac{1 + S_{\text{pool}(i)} / \hat{V}_i}{1 + s_i / w_i}, 1\bigr) - 1\bigr) - \frac{1}{2 \tau} \tilde{s}^\top (\Sigma_{\text{race}} + \Omega_{\text{ep}}) \tilde{s}$ over $s_i \in \{0, 100, \dots, \text{cap}\}$ (`cap in {10000, 20000}`) by cyclic `¥100`-grid coordinate ascent at `T-3` (`WIN`, `BRACKET_QUINELLA` using `T-3` cards only), then at `BET` (`PLACE`, `QUINELLA`) holding committed $s_{\text{T-3}}$ strictly fixed.
  - Shared-anchor epistemic covariance $\Omega_{\text{ep}} = (\text{se}\,\text{se}^\top) \odot (V V^\top)$ assigns unit-norm exposure $v_{i,a} = 1 / \sqrt{|A_i|}$ over each ticket's anchor brackets (`BRACKET_QUINELLA`) or runner IDs (`WIN`, `PLACE`, `QUINELLA`), guaranteeing positive semidefiniteness while penalizing overlapping pairs `(1,2) & (1,3)` (`+0.5 * se_i * se_j`) relative to disjoint pairs `(1,2) & (3,4)` (`0.0`).
- **Frozen 12-variant family & exact 4-pool settlement (`settle_dynamic_tickets_v2`, `score_study`):**
  - `2` D19 flat comparators: `flat_1000:w2b2:k{0.0,0.5}`.
  - `4` moderate concave-Kelly rules ($\tau = 120{,}000$ Yen): `concave_kelly_moderate:cap{10000,20000}:w2b2:k{0.0,0.5}`.
  - `4` aggressive concave-Kelly rules ($\tau = 300{,}000$ Yen): `concave_kelly_aggressive:cap{10000,20000}:w2b2:k{0.0,0.5}`.
  - `2` 1x-WAKU ablation rules: `concave_kelly_aggressive:cap{10000,20000}:w2b1:k0.0`.
  - Settles winning tickets at real JRA-VAN dividends and 4-pool Yen totals `y_pool_yen_*` (fallback `v_hat_pool`) using exact per-race `payout_rate_race` (supporting JRA takeout-boost races) and active same-(race, pool) total stake `S_pool` (refunds return exact `stake_yen` without inflating `S_pool`), reporting D7 meeting bootstrap ROI, daily Yen P&L, 3-venue Saturday race-day profile (`tickets/day`, rescued `WIN` share, `p50/p90/p99/max` daily outlay, max drawdown), and joint Hansen SPA / Romano-Wolf StepM (`FWER = 0.05`).
- **Private Saturday live bundle refresh (`_write_live_bundle`):** refreshes `<live_root>/2026-12-12-playbook/` outside git (`live-spec.json` supporting both `¥10,000` and `¥20,000` caps, `pool_depths_vhat.json`, `{T-3,BET}/regime_meta_calibrator.json`, `{T-3,BET}/dual_stage_ordering_manifest.json`, and `manifest.json` with `holdout_days_opened = 0`).

## Execution

Frozen as `japan-dynamic-staking-v2`, spec sha256 `af7c90956b5f8ff42e19237ce33145114f6340df5aabd8ebb9837752c5de993e` (scored run across `2022Q1–2026Q3`, 2026-12-10, 12 frozen variants, exit 0; development days only, zero holdout days opened). Private scored run outputs, paper replay ledgers, refreshed `live/2026-12-12-playbook/` bundle artifacts, and registry entries remain under `$HORSETRACK_DATA_DIR` (D21).

## Results

Withheld (D21). All 12-variant capital-weighted ROI and daily Yen P&L tables, 3-venue Saturday race-day profiles, pool x odds-band stake/return tables, sub-regime capital allocations, settled paper-replay ledgers, and joint Hansen SPA / Romano-Wolf StepM statistics live under `$HORSETRACK_DATA_DIR/reports/dynamic-staking-v2/` and the family's registry records.

## Alternatives rejected and why

- **Keeping `#1365`'s `ev_cal >= 1.03` step-PAV pre-cliff and 10-cell binary veto:** rejected because low-variance `< 6x` `WIN` overlays with `1.0 < R_lcb < 1.03` were hard-dropped prior to covariance sizing even when `#1370`'s continuous 2D meta-calibrator places their posterior LCB above break-even.
- **Diagonal-only epistemic covariance `diag(se^2)` for `2x BRACKET_QUINELLA` wheeling:** rejected because two mutually exclusive bracket pairs `(1,2) & (1,3)` and `(1,2) & (3,4)` of equal hit probability have identical pure outcome covariance `-p^2` in `Sigma_race`, failing to penalize shared-anchor model error on bracket `1`; PSD shared-anchor covariance `Omega_ep` cleanly separates overlapping from disjoint wheel pairs.
- **Ignoring joint `S_pool` or per-race `payout_rate_race` inside the stake solver:** rejected because wheeling `2` tickets in the same pool modifies total pool volume `V + S_pool` across all same-pool tickets and JRA takeout-boost races increase implied crowd backing `w_i` directly.

## What this rules out

Withheld (D21): every return, daily Yen P&L figure, race-day outlay quantile, drawdown, rescued `WIN` share, and SPA/StepM statistic lives in the private report and registry records. Read against the frozen protocol, the family evaluates unified-LCB concave-impact covariance staking v2 (`2x WIN`, `1x` vs `2x BRACKET_QUINELLA`, `¥10,000` vs `¥20,000` caps) against `flat_1000` across the locked 4-pool universe on development quarters only, without opening the locked holdout or modifying live placement/staking config (D14, D19).

## Leaderboard rows

One row per frozen variant (`12` rows). Built on licensed sources (`jravan`, `jrdb`, `teamnave`), so only option patterns are listed here, with no rank or figure (D21). The public `docs/leaderboard/japan.md` is not regenerated by this PR, and no committed registry summary is written (#1336).

- `japan-dynamic-staking-v2/flat_1000:w2b2:k{0.0,0.5}`
- `japan-dynamic-staking-v2/{concave_kelly_moderate,concave_kelly_aggressive}:cap{10000,20000}:w2b2:k{0.0,0.5}`
- `japan-dynamic-staking-v2/concave_kelly_aggressive:cap{10000,20000}:w2b1:k0.0`

## Follow-ups

Consume the refreshed `$HORSETRACK_DATA_DIR/features/japan/models/live/2026-12-12-playbook/` v2 bundle in `#1372` (`playbook-live` read-only 3-venue `T-3`/`BET` scorer CLI and `/best-bets` wiring) while keeping `betting.yaml`, `bets/pat.py`, and locked holdout days untouched (D14, D19).
