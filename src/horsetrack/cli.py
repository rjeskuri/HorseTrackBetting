"""The `horsetrack` CLI root. Commands live in their own modules and register on a group."""

import typer

from horsetrack import __version__
from horsetrack.core.ingest.cli import scrape_app
from horsetrack.core.store.cli import store_app
from horsetrack.countries.japan.bets.cli import bets_app
from horsetrack.countries.japan.bets.playbook_live import playbook_live_command
from horsetrack.countries.japan.board.server import board_serve_command
from horsetrack.countries.japan.features.cli import features_app
from horsetrack.countries.japan.frame.cli import frame_app
from horsetrack.countries.japan.handicap.workouts_jravan import (
    workouts_command as jravan_workouts_command,
)
from horsetrack.countries.japan.jma.weather import weather_app
from horsetrack.countries.japan.jra.going_fetch import fetch_going_command
from horsetrack.countries.japan.jra.going_measurements import (
    going_backfill_command,
    going_live_command,
)
from horsetrack.countries.japan.jra.win_sales_fetch import fetch_win_sales_command
from horsetrack.countries.japan.jravan.bloodlines import (
    bloodlines_command as jravan_bloodlines_command,
)
from horsetrack.countries.japan.jravan.card_versions import (
    card_versions_command as jravan_card_versions_command,
)
from horsetrack.countries.japan.jravan.career_counts import (
    career_counts_command as jravan_career_counts_command,
)
from horsetrack.countries.japan.jravan.check import check_command as jravan_check_command
from horsetrack.countries.japan.jravan.dividends import (
    dividends_command as jravan_dividends_command,
)
from horsetrack.countries.japan.jravan.dump import dump_command as jravan_dump_command
from horsetrack.countries.japan.jravan.exclusions import (
    exclusions_command as jravan_exclusions_command,
)
from horsetrack.countries.japan.jravan.horse_runs import (
    horse_runs_command as jravan_horse_runs_command,
)
from horsetrack.countries.japan.jravan.masters import masters_command as jravan_masters_command
from horsetrack.countries.japan.jravan.mining import mining_command as jravan_mining_command
from horsetrack.countries.japan.jravan.notices import notices_command as jravan_notices_command
from horsetrack.countries.japan.jravan.odds import final_odds_command as jravan_final_odds_command
from horsetrack.countries.japan.jravan.people import people_command as jravan_people_command
from horsetrack.countries.japan.jravan.race_extras import (
    race_extras_command as jravan_race_extras_command,
)
from horsetrack.countries.japan.jravan.races import races_command as jravan_races_command
from horsetrack.countries.japan.jravan.reconcile import (
    reconcile_command as jravan_reconcile_command,
)
from horsetrack.countries.japan.jravan.runner_extras import (
    runner_extras_command as jravan_runner_extras_command,
)
from horsetrack.countries.japan.jravan.runners import runners_command as jravan_runners_command
from horsetrack.countries.japan.jravan.sales import sales_command as jravan_sales_command
from horsetrack.countries.japan.jravan.timeseries import (
    timeseries_command as jravan_timeseries_command,
)
from horsetrack.countries.japan.jravan.votes import votes_command as jravan_votes_command
from horsetrack.countries.japan.jrdb.backfill import backfill_command as jrdb_backfill_command
from horsetrack.countries.japan.jrdb.catalogue import catalogue_command as jrdb_catalogue_command
from horsetrack.countries.japan.jrdb.fetch import fetch_command as jrdb_fetch_command
from horsetrack.countries.japan.jrdb.tables import build_command as jrdb_build_command
from horsetrack.countries.japan.logger.compact import compact
from horsetrack.countries.japan.logger.compare import compare_logs_command
from horsetrack.countries.japan.logger.launchd import launchd_command
from horsetrack.countries.japan.logger.log_day import log_day
from horsetrack.countries.japan.logger.pull_vm import pull_vm_command
from horsetrack.countries.japan.logger.systemd import systemd_command
from horsetrack.countries.japan.models.v0.nowcast_store import nowcast_fit_command
from horsetrack.countries.japan.models.v0.ordering import ordering_fit_command
from horsetrack.countries.japan.research.board_lag import board_lag_app
from horsetrack.countries.japan.research.coverage import coverage_command
from horsetrack.countries.japan.research.data_audit import data_audit_command
from horsetrack.countries.japan.research.exacta_impact import exacta_impact_command
from horsetrack.countries.japan.research.exacta_rules import exacta_rules_command
from horsetrack.countries.japan.research.leaderboard_build import leaderboard_command
from horsetrack.countries.japan.research.logger_lag import logger_lag_app
from horsetrack.countries.japan.research.market_form_run import market_form_app
from horsetrack.countries.japan.research.money_flow import money_flow_app
from horsetrack.countries.japan.research.pool_depth import pool_depth_app
from horsetrack.countries.japan.research.pre_reform_takeout import payout_rates_app
from horsetrack.countries.japan.research.predicted_final import predicted_final_app
from horsetrack.countries.japan.research.spread_scan import spread_scan_app
from horsetrack.countries.japan.research.win5_backfill import win5_history_command
from horsetrack.countries.japan.shadow.day import shadow_day_command
from horsetrack.countries.japan.studies.ability import ability_study_command
from horsetrack.countries.japan.studies.combination_playbook_run import (
    combination_playbook_command,
)
from horsetrack.countries.japan.studies.debut_members import debut_members_command
from horsetrack.countries.japan.studies.dual_stage_order_run import dual_stage_order_command
from horsetrack.countries.japan.studies.dynamic_staking_run import dynamic_staking_command
from horsetrack.countries.japan.studies.dynamic_staking_v2_run import dynamic_staking_v2_command
from horsetrack.countries.japan.studies.ev_calibration_dml_run import ev_calibration_dml_command
from horsetrack.countries.japan.studies.exacta_exotics_run import exacta_exotics_command
from horsetrack.countries.japan.studies.gbm_blend_pl_run import gbm_blend_pl_command
from horsetrack.countries.japan.studies.gbm_challenger_run import gbm_challenger_command
from horsetrack.countries.japan.studies.gbm_challenger_wave3_run import gbm_challenger_v2_command
from horsetrack.countries.japan.studies.late_flow_timing_run import late_flow_timing_command
from horsetrack.countries.japan.studies.multipool_router_run import multipool_router_command
from horsetrack.countries.japan.studies.nowcast import nowcast_study_command
from horsetrack.countries.japan.studies.pair_final_odds_run import pair_final_odds_command
from horsetrack.countries.japan.studies.place_model_run import place_model_command
from horsetrack.countries.japan.studies.place_money_run import place_money_command
from horsetrack.countries.japan.studies.race_selectivity_run import race_selectivity_command
from horsetrack.countries.japan.studies.regime_meta_calibrator_run import (
    regime_meta_calibrator_command,
)
from horsetrack.countries.japan.studies.subregime_dutching_run import subregime_dutching_command
from horsetrack.countries.japan.studies.training_span_run import training_span_command
from horsetrack.countries.japan.studies.wide_quinella_run import wide_quinella_command
from horsetrack.countries.japan.studies.win_forecast_price_run import (
    win_forecast_price_command,
)
from horsetrack.countries.japan.studies.win_return_run import win_return_command
from horsetrack.countries.japan.teamnave.cli import teamnave_app

app = typer.Typer(no_args_is_help=True)
japan = typer.Typer(no_args_is_help=True, help="Japan commands.")
app.add_typer(japan, name="japan")
app.add_typer(scrape_app, name="scrape")
app.add_typer(store_app, name="store")
japan.command("compact")(compact)
japan.command("log-day")(log_day)
japan.command("launchd")(launchd_command)
japan.command("systemd")(systemd_command)
japan.command("pull-vm")(pull_vm_command)
japan.command("board-serve")(board_serve_command)
japan.command("shadow-day")(shadow_day_command)
japan.command("win5-history")(win5_history_command)
japan.command("fetch-going")(fetch_going_command)
japan.command("going-backfill")(going_backfill_command)
japan.command("going-live")(going_live_command)
japan.command("fetch-win-sales")(fetch_win_sales_command)
japan.command("exacta-impact")(exacta_impact_command)
japan.command("exacta-rules")(exacta_rules_command)
japan.add_typer(pool_depth_app, name="pool-depth")
japan.command("nowcast-study")(nowcast_study_command)
japan.command("nowcast-fit")(nowcast_fit_command)
japan.command("ordering-fit")(ordering_fit_command)
japan.command("ability-study")(ability_study_command)
japan.command("debut-members")(debut_members_command)
japan.command("training-span")(training_span_command)
japan.command("win-return")(win_return_command)
japan.command("win-forecast-price")(win_forecast_price_command)
japan.command("race-selectivity")(race_selectivity_command)
japan.command("place-model")(place_model_command)
japan.command("place-money")(place_money_command)
japan.command("wide-quinella")(wide_quinella_command)
japan.command("exacta-exotics")(exacta_exotics_command)
japan.command("multipool-router")(multipool_router_command)
japan.command("late-flow-timing")(late_flow_timing_command)
japan.command("ev-calibration-dml")(ev_calibration_dml_command)
japan.command("combination-playbook")(combination_playbook_command)
japan.command("subregime-dutching")(subregime_dutching_command)
japan.command("dynamic-staking")(dynamic_staking_command)
japan.command("dual-stage-order")(dual_stage_order_command)
japan.command("pair-final-odds")(pair_final_odds_command)
japan.command("regime-meta-calibrator")(regime_meta_calibrator_command)
japan.command("dynamic-staking-v2")(dynamic_staking_v2_command)
japan.command("playbook-live")(playbook_live_command)
japan.command("gbm-challenger")(gbm_challenger_command)
japan.command("gbm-challenger-v2")(gbm_challenger_v2_command)
japan.command("gbm-blend-pl")(gbm_blend_pl_command)
japan.command("coverage")(coverage_command)
japan.command("data-audit")(data_audit_command)
japan.command("leaderboard")(leaderboard_command)
japan.add_typer(spread_scan_app, name="spread-scan")
japan.add_typer(predicted_final_app, name="predicted-final")
japan.add_typer(market_form_app, name="market-form")
japan.add_typer(board_lag_app, name="board-lag")
japan.add_typer(logger_lag_app, name="logger-lag")
japan.add_typer(payout_rates_app, name="payout-rates")
japan.add_typer(bets_app, name="bets")
japan.add_typer(frame_app, name="frame")
japan.add_typer(features_app, name="features")
japan.add_typer(weather_app, name="weather")
japan.add_typer(teamnave_app, name="teamnave")
mining = typer.Typer(no_args_is_help=True, help="The mining harness's families (#807, #808).")
japan.add_typer(mining, name="mining")
mining.add_typer(money_flow_app, name="money-flow")
jrdb = typer.Typer(no_args_is_help=True, help="JRDB commands.")
japan.add_typer(jrdb, name="jrdb")
jrdb.command("build")(jrdb_build_command)
jrdb.command("fetch")(jrdb_fetch_command)
jrdb.command("backfill")(jrdb_backfill_command)
jrdb.command("catalogue")(jrdb_catalogue_command)
jravan = typer.Typer(no_args_is_help=True, help="JRA-VAN DataLab (JV-Data) commands.")
japan.add_typer(jravan, name="jravan")
jravan.command("bloodlines")(jravan_bloodlines_command)
jravan.command("card-versions")(jravan_card_versions_command)
jravan.command("career-counts")(jravan_career_counts_command)
jravan.command("check")(jravan_check_command)
jravan.command("dividends")(jravan_dividends_command)
jravan.command("dump")(jravan_dump_command)
jravan.command("exclusions")(jravan_exclusions_command)
jravan.command("final-odds")(jravan_final_odds_command)
jravan.command("horse-runs")(jravan_horse_runs_command)
jravan.command("masters")(jravan_masters_command)
jravan.command("mining")(jravan_mining_command)
jravan.command("notices")(jravan_notices_command)
jravan.command("people")(jravan_people_command)
jravan.command("race-extras")(jravan_race_extras_command)
jravan.command("races")(jravan_races_command)
jravan.command("reconcile")(jravan_reconcile_command)
jravan.command("runner-extras")(jravan_runner_extras_command)
jravan.command("runners")(jravan_runners_command)
jravan.command("sales")(jravan_sales_command)
jravan.command("timeseries")(jravan_timeseries_command)
jravan.command("votes")(jravan_votes_command)
jravan.command("workouts")(jravan_workouts_command)


def _version_callback(value: bool) -> None:
    if value:
        typer.echo(__version__)
        raise typer.Exit()


@app.callback()
def main(
    version: bool = typer.Option(
        False,
        "--version",
        callback=_version_callback,
        is_eager=True,
        help="Print the package version and exit.",
    ),
) -> None:
    """HorseTrackBetting research and tooling."""


japan.command("compare-logs")(compare_logs_command)
