/* The shadow page (#122): the live board (board.js, #42) plus each row's shadow value, the bucket
 * the value was read at, and the avoid flags (#117, candidate rules of #82, none adopted).
 *
 * renderShadow draws board.js's renderBoard with extra cells per row: the odds ladder (#499 on
 * #819's rungs: T-20, T-11, T-6, T-<final_min> (the plain race's `final_min`) and the final from
 * the shadow entry's `ladder`, observed odds as figures coloured
 * by their move since T-20 and, when the point has one (#627), the projection made one rung earlier
 * muted beside them as '(≈x.x)', the nowcast's projection of a checkpoint still ahead as '≈x.x'; without
 * a ladder, or when the shadow race's post time is not /feed's (the schedule authority), the plain
 * row's t20/t11/t6/tfinal_odds and '-' ahead), the value (WIN: mean with its 5-95%
 * band; other pools: the value at the low and the high odds), the bucket label and the flag chips.
 * One race per page, one section per bet type whatever the plain feed holds (#506, SECTIONS):
 * Win, Place, Quinella, Wide, Exacta, Trio, Trifecta, Bracket quinella. Their rows come from the
 * plain feed in board.js's order, favourite first by the crowd's current odds (#498, the owner's
 * display choice), except Exacta, Trio and Trifecta: the shadow race's 15 most likely
 * combinations by `p_model`, most likely first, each joined to the plain row of its odds ('-'
 * without one), leaving out first every combination /feed shows scratched (a runner SCR on its
 * WIN or PLACE row, or the combination's own row SCR). Every row has a Model p cell, the shadow
 * race's `p_model` as a percent. In a DEBUT or MAIDEN race whose shadow race has a `member`
 * (#717, display only), the Win section adds a Horse model % column beside Model p: the shadow
 * race's `p_member` as a percent ('-' without one), a mark (data-member-mark, its title the k) on
 * the rows of `member.marked` (p_member / q at least the leaderboard's k, an exception to the
 * rule below), and a note in the section head; with a `member.status` ("no JRDB data") the
 * note says so and the column shows no figure and no mark. The pools
 * without a price forecast (NO_FORECAST: no nowcast, #400) show value = Model p x the odds now
 * and say so; the tier-2 sections show their capture's age. The shadow feed (#121) is joined on
 * (race_id, pool, combination) and never highlights or colours a row by value or probability.
 * Besides the member mark, the one highlight is the owner's own selection rule (D19, #714): the
 * race's top three best bets of /best-bets (the leaderboard's shrunk return per ¥100 at the
 * current checkpoint's predicted final board) carry a rank badge, strong at ¥100 or more and
 * muted below, and the page states the rule beside them (BEST_RULE). renderBestBets draws the selected venue's best-bets tab: its
 * next race's best bets with their figures, the ticket's odds from /feed and its Model % from
 * /shadow-feed (shown, never selecting), the rule in plain English, the duplicate rows and the
 * rows no matcher reads, its checkpoint (`data-best-checkpoint`, T-11, T-6 or the final minute)
 * and, at the final checkpoint, which rows it reads (`data-best-measured`: T-6's, with the logged
 * cells, #818). Above the next race, the payload's `plans` (#820): one plan per upcoming race in
 * the payload's order (data-best-plans, data-best-plan), its tickets, cost, figures and a
 * "provisional" label while the ensemble is; a race without a plan shows its reason. At T-11
 * and T-6 the next race and each plan show their `decision_moment` (#1103, data-decision-moment):
 * the stamped board's stamp and when it was fetched, or that it is awaited.
 * The race follows the URL hash as on the board page.
 * Values are gross return per 1 yen at the final price: information only, nothing here is a bet.
 * On a WIN5 day (#135) a line above the board, the element with data-win5, shows the shadow feed's
 * `win5`: the whole WIN5 pool's gross return per 1 yen with the carryover (two decimals), the
 * carryover and the tickets sold so far. No such element when `win5` is null.
 * Feed text is untrusted: every feed string goes through esc() before it reaches the markup.
 */
(function () {
  "use strict";

  var board = typeof module !== "undefined" && module.exports && typeof require === "function"
    ? require("./board.js")
    : window.HorseBoard;
  var esc = board.esc, num = board.num;
  var POLL_MS = 5000;
  var DASH = "-";
  var has = Object.prototype.hasOwnProperty;
  var SECTIONS = ["WIN", "PLACE", "QUINELLA", "QUINELLA_PLACE", "FORECAST", "TRIO", "TIERCE",
    "BRACKET_QUINELLA"];
  var TOP = 15;  // rows of a ranked section
  var RANKED = { FORECAST: true, TRIO: true, TIERCE: true };
  var NO_FORECAST = { QUINELLA: true, BRACKET_QUINELLA: true, FORECAST: true, TRIO: true,
    TIERCE: true };
  var LATEST_ONLY = { BRACKET_QUINELLA: true, FORECAST: true, TRIO: true, TIERCE: true };
  var NO_FORECAST_NOTE = '<span class="muted small">no price forecast: value is Model p × the ' +
    "odds now</span>";

  function own(obj, key) {
    return obj && typeof obj === "object" && has.call(obj, key) ? obj[key] : null;
  }

  function figure(value) {
    var n = num(value);
    return n === null ? DASH : n.toFixed(2);
  }

  function allNull(values) {
    return values.every(function (v) { return num(v) === null; });
  }

  /* WIN: 'mean (q05–q95)'; other pools: 'low–high'; '-' for a null figure, '-' alone for none. */
  function valueText(code, entry) {
    if (code === "WIN") {
      var w = [own(entry, "value_mean"), own(entry, "value_q05"), own(entry, "value_q95")];
      if (allNull(w)) return DASH;
      return figure(w[0]) + " (" + figure(w[1]) + "–" + figure(w[2]) + ")";
    }
    var r = [own(entry, "value_at_low"), own(entry, "value_at_high")];
    if (allNull(r)) return DASH;
    return figure(r[0]) + "–" + figure(r[1]);
  }

  /* A pool without a price forecast: Model p x the plain row's odds now, two decimals; '-'
   * without both (a scratched row has no odds). */
  function productText(p, line) {
    var odds = line.status === "SCR" ? null : num(line.odds);
    return p === null || odds === null ? DASH : (p * odds).toFixed(2);
  }

  /* 0.1234 -> '12.3%'; '-' for none. */
  function percentText(p) {
    return p === null ? DASH : (p * 100).toFixed(1) + "%";
  }

  /* The shadow race's p_model of one pool, {combination: probability}, or null. */
  function pModelOf(race, code) {
    var p = own(own(race, "p_model"), code);
    return p && typeof p === "object" ? p : null;
  }

  /* The runners the plain feed marks scratched, {horse number text: true}: a current SCR row on
   * WIN or on PLACE, either is enough. */
  function scratchedRunners(pools) {
    var out = Object.create(null);
    ["WIN", "PLACE"].forEach(function (code) {
      var body = own(pools, code);
      (body && Array.isArray(body.rows) ? body.rows : []).forEach(function (l) {
        if (l && typeof l === "object" && l.status === "SCR") out[String(l.combination)] = true;
      });
    });
    return out;
  }

  /* A ranked section's rows: the TOP combinations of `p` by probability, most likely first (ties
   * in the feed's order), each the plain row of the same combination or a row without odds. The
   * two feeds are polled apart, so `p` can predate a scratch /feed already shows: a combination
   * with a runner in `scratched`, or whose own plain row is SCR, is left out before the TOP. */
  function topRows(p, body, scratched) {
    if (!p) return [];
    var lines = Object.create(null);
    (body && Array.isArray(body.rows) ? body.rows : []).forEach(function (l) {
      if (l && typeof l === "object") lines[String(l.combination)] = l;
    });
    var probs = Object.create(null);
    var keys = Object.keys(p).filter(function (c) {
      probs[c] = num(p[c]);
      if (probs[c] === null || (c in lines && lines[c].status === "SCR")) return false;
      return !c.split(",").some(function (h) { return scratched[h] === true; });
    });
    keys.sort(function (a, b) { return probs[b] - probs[a]; });
    return keys.slice(0, TOP).map(function (c) {
      return c in lines ? lines[c] : { combination: c, odds: null, odds_hi: null, status: null };
    });
  }

  /* The age of a tier-2 pool's capture at nowMs, in whole minutes. */
  function captureAgeNote(body, nowMs) {
    var at = board.instantMs(own(body, "capture_utc"));
    var said = at === null ? "not captured yet"
      : "captured " + Math.max(0, Math.floor((nowMs - at) / 60000)) + " min ago";
    return '<span class="muted small mono" data-capture-age>' + esc(said) + "</span>";
  }

  function flagLabel(code) { return String(code).replace(/_/g, " "); }

  function flagChips(entry) {
    var flags = own(entry, "flags");
    if (!Array.isArray(flags)) return "";
    return flags.map(function (f) {
      return '<span class="chip flag" data-flag="' + esc(f) + '">' + esc(flagLabel(f)) + "</span>";
    }).join(" ");
  }

  /* race_id -> shadow race, from the shadow feed (or none). */
  function shadowRaces(shadowFeed) {
    var out = {};
    var races = (shadowFeed && Array.isArray(shadowFeed.races)) ? shadowFeed.races : [];
    races.forEach(function (r) {
      if (r && r.race_id !== null && r.race_id !== undefined) out[String(r.race_id)] = r;
    });
    return out;
  }

  function bucketText(race) {
    var tau = num(own(race, "tau_bucket_min"));
    return tau === null ? DASH : "@T-" + tau;
  }

  /* 1234567 -> '¥1,234,567'; '-' for a null figure. */
  function yen(value) {
    var n = num(value);
    if (n === null) return DASH;
    return "¥" + String(Math.round(n)).replace(/\B(?=(\d{3})+(?!\d))/g, ",");
  }

  /* The WIN5 line of the shadow feed, or '' when the feed has none. */
  function win5Line(shadowFeed) {
    var w = own(shadowFeed, "win5");
    if (!w || typeof w !== "object") return "";
    return '<p class="win5 small" data-win5>WIN5 pool, gross return per ¥1 with the carryover: ' +
      '<b class="mono">' + esc(figure(own(w, "pool_ev"))) + "</b> · carryover " +
      '<span class="mono">' + esc(yen(own(w, "carryover"))) + "</span> · sold so far " +
      '<span class="mono">' + esc(yen(own(w, "investment"))) + "</span></p>";
  }

  /* The odds ladder (#499, #819's rungs): [column, shadow ladder key, plain-feed reference,
   * header] for a race whose final reference is `finalMin` minutes before the post (the plain
   * race's `final_min`, decision.yaml's primary_min; 2 when the race lacks it). */
  var FINAL_MIN = 2;
  function ladderOfRace(finalMin) {
    var fm = String(finalMin);
    return [
      ["ladder-t20", "20", "t20_odds", "T-20"],
      ["ladder-t11", "11", "t11_odds", "T-11"],
      ["ladder-t6", "6", "t6_odds", "T-6"],
      ["ladder-tfinal", fm, "tfinal_odds", "T-" + fm],
      ["ladder-final", "0", null, "Final"],
    ];
  }

  /* race_id -> the plain race's final_min (a whole number of minutes), FINAL_MIN without one. */
  function finalMins(feed) {
    var out = {};
    var venues = feed && Array.isArray(feed.venues) ? feed.venues : [];
    venues.forEach(function (v) {
      (v && Array.isArray(v.races) ? v.races : []).forEach(function (r) {
        if (!r) return;
        var fm = num(r.final_min);
        out[String(r.race_id)] = fm !== null && fm > 0 && fm === Math.floor(fm) ? fm : FINAL_MIN;
      });
    });
    return out;
  }

  /* The five checkpoints of a row, each {odds, observed} or null. /feed is the schedule
   * authority: the shadow entry's ladder is used only when the shadow race has /feed's post time
   * (`sameSchedule`); otherwise its timed checkpoints and a projected Final are for another
   * schedule and are ignored, but an observed Final is the price that paid and always stays.
   * With a ladder of the same schedule an observed ladder point stays, else the plain row's
   * reference replaces a projected or null point (the feeds refresh apart). Without one, the
   * plain row's references as observed and null ahead (the final unless observed). */
  function ladderOf(rungs, entry, line, sameSchedule) {
    var ladder = own(entry, "ladder");
    var hasLadder = ladder && typeof ladder === "object";
    return rungs.map(function (c) {
      var point = hasLadder ? own(ladder, c[1]) : null;
      if (!point || typeof point !== "object" || num(own(point, "odds")) === null) point = null;
      else {
        var earlier = own(point, "projected");
        point = { odds: num(point.odds), observed: point.observed === true };
        if (point.observed && num(earlier) !== null) point.projected = num(earlier);
      }
      if (point !== null && !sameSchedule && !(c[1] === "0" && point.observed)) point = null;
      /* the T-final projection of an observed Final belongs to the shadow race's own schedule */
      if (point !== null && !sameSchedule) delete point.projected;
      if (point !== null && point.observed) return point;
      var ref = c[2] === null ? null : num(own(line, c[2]));
      return ref !== null ? { odds: ref, observed: true } : point;
    });
  }

  /* Observed odds with one decimal, coloured up / down against an observed T-20, and when the
   * point has the projection made one rung earlier (#627) a muted '(≈x.x)' after it in the same
   * cell; projected ones as '≈' and the odds, muted; '-' for none. */
  function ladderCells(rungs, entry, line, sameSchedule) {
    var points = ladderOf(rungs, entry, line, sameSchedule);
    var t20 = points[0] && points[0].observed ? points[0].odds : null;
    return points.map(function (p, i) {
      var cls = "num lad", shown = esc(DASH);
      if (p !== null && p.observed) {
        shown = esc(p.odds.toFixed(1));
        if (i > 0 && t20 !== null && p.odds !== t20) {
          cls += " mv " + (p.odds > t20 ? "up" : "down");
        }
        if (p.projected !== undefined) {
          shown += ' <span class="projected">(≈' + esc(p.projected.toFixed(1)) + ")</span>";
        }
      } else if (p !== null) {
        shown = esc("≈" + p.odds.toFixed(1));
        cls += " projected";
      }
      return '<td data-col="' + rungs[i][0] + '" class="' + cls + '">' + shown + "</td>";
    }).join("");
  }

  function headP(rungs) {
    return rungs.map(function (c) { return '<th scope="col" class="num">' + esc(c[3]) + "</th>"; })
      .join("") + '<th scope="col" class="num">Model p</th>';
  }
  var HEAD_MEMBER = '<th scope="col" class="num">Horse model %</th>';
  var HEAD_REST = '<th scope="col" class="num">Value</th>' +
    '<th scope="col">Read at</th><th scope="col">Flags</th>';

  /* The shadow race's horse member (#717), {segment, k, status, marked}, or null. */
  function memberOf(race) {
    var m = own(race, "member");
    return m && typeof m === "object" ? m : null;
  }

  /* Whether a section shows the Horse model % column: the Win section of a member race. */
  function memberShown(race, code) {
    return code === "WIN" && memberOf(race) !== null;
  }

  /* The horse-model cell: p_member as a percent ('-' without one), and the p/q mark of a horse
   * in `marked` (an empty element drawn by CSS, its title naming the k). */
  function memberCell(race, line) {
    var m = memberOf(race), horse = String(line.combination);
    var figures = m.status === null || m.status === undefined;
    var p = figures ? num(own(own(race, "p_member"), horse)) : null;
    var marked = figures && Array.isArray(m.marked) && m.marked.map(String).indexOf(horse) >= 0;
    var k = num(m.k);
    var mark = marked ? '<span class="member-mark" data-member-mark title="' +
      esc("p/q ≥ " + (k === null ? "k" : k.toFixed(2))) + '"></span>' : "";
    return '<td data-col="horse-model" class="num">' + mark + esc(percentText(p)) + "</td>";
  }

  /* The Win section's note on the member: its status ("no JRDB data") when it has no figures,
   * else what the column is and the k of the mark. */
  function memberNote(race) {
    var m = memberOf(race);
    if (m === null) return "";
    if (m.status !== null && m.status !== undefined) {
      return '<span class="muted small" data-member-status>' + esc(String(m.status)) + "</span>";
    }
    var k = num(m.k);
    return '<span class="muted small">Horse model %: ' + esc(String(m.segment)) +
      " member" + (k === null ? "" : ", ▲ at p/q ≥ " + esc(k.toFixed(2))) + "</span>";
  }

  /* race_id -> whether the shadow race has the plain feed's post time (the same instant, or a
   * null post time on both feeds: the same unknown schedule). */
  function sameSchedules(feed, races) {
    var same = {};
    var venues = feed && Array.isArray(feed.venues) ? feed.venues : [];
    venues.forEach(function (v) {
      (v && Array.isArray(v.races) ? v.races : []).forEach(function (r) {
        var id = r ? String(r.race_id) : null;
        if (id === null || !has.call(races, id)) return;
        if (r.post_utc == null && races[id].post_utc == null) {
          same[id] = true;
          return;
        }
        var plainMs = board.instantMs(r.post_utc);
        same[id] = plainMs !== null && plainMs === board.instantMs(races[id].post_utc);
      });
    });
    return same;
  }

  /* ------------------------------------------------------------ best bets (#714) */

  var BADGES = 3;  // the race's top three best bets carry a badge
  var BEST_SHOWN = 15;  // owner 2026-11-29: the best-bets page lists each venue's top 15
  /* #818: no fixed checkpoint here; the tab names the payload's (data-best-checkpoint) */
  var BEST_RULE = "Badges 1–3 mark this race's top three best bets, the owner's selection rule " +
    "(D19): the leaderboard's rows measured at the current checkpoint (11 or 6 minutes before " +
    "the post; at the final checkpoint the 6-minute rows) read on the nowcast's predicted final " +
    "board, with at least 100 bets and 20 meetings, ranked by shrunk return per ¥100. " +
    "Provisional until the final checkpoint, frozen from it. Bright: a shrunk return of ¥100 or " +
    "more; muted: below ¥100. Model p plays no part.";
  var BADGE_CLASS = { strong: "best-rank best-strong", muted: "best-rank best-muted" };

  function bestBetsOf(best) {
    var bets = own(best, "best_bets");
    return Array.isArray(bets) ? bets.filter(function (b) { return b && typeof b === "object"; })
      : [];
  }

  function bestRaceId(best) {
    var race = own(best, "race");
    var id = own(race, "race_id");
    return id === null || id === undefined ? null : String(id);
  }

  function tone(bet) {
    var shrunk = num(own(bet, "shrunk_per_100"));
    return shrunk !== null && shrunk >= 100 ? "strong" : "muted";
  }

  /* "pool|combination" -> bet, of the first BADGES bets of `best` when it is of race `raceId`. */
  function badgedBets(best, raceId) {
    var out = Object.create(null);
    if (bestRaceId(best) === null || bestRaceId(best) !== String(raceId)) return out;
    bestBetsOf(best).slice(0, BADGES).forEach(function (b) {
      out[String(b.pool) + "|" + String(b.combination)] = b;
    });
    return out;
  }

  function badge(bet) {
    var rank = num(own(bet, "rank"));
    var t = tone(bet);
    return '<span class="' + BADGE_CLASS[t] + '" data-best-rank="' + esc(rank) +
      '" data-highlight="' + t + '" title="Best bet ' + esc(rank) + '">' + esc(rank) + "</span>";
  }

  /* One decimal, '-' for none. */
  function one(value) {
    var n = num(value);
    return n === null ? DASH : n.toFixed(1);
  }

  /* The plain feed's row of (race, pool, combination), or null. */
  function plainLine(feed, raceId, code, combination) {
    var found = null;
    ((feed && Array.isArray(feed.venues)) ? feed.venues : []).forEach(function (v) {
      (v && Array.isArray(v.races) ? v.races : []).forEach(function (r) {
        if (found || !r || String(r.race_id) !== raceId) return;
        var body = own(r.pools, code);
        (body && Array.isArray(body.rows) ? body.rows : []).forEach(function (l) {
          if (!found && l && String(l.combination) === combination) found = l;
        });
      });
    });
    return found;
  }

  /* The current odds of a plain row with one decimal ('low–high' for a range), '-' without. */
  function currentOdds(line) {
    var odds = line && line.status !== "SCR" ? num(line.odds) : null;
    if (odds === null) return DASH;
    var hi = num(own(line, "odds_hi"));
    return odds.toFixed(1) + (hi === null ? "" : "–" + hi.toFixed(1));
  }

  var POOL_NAMES = { WIN: "Win", PLACE: "Place", QUINELLA: "Quinella", QUINELLA_PLACE: "Wide",
    FORECAST: "Exacta", TRIO: "Trio", TIERCE: "Trifecta", BRACKET_QUINELLA: "Bracket quinella" };

  /* The ticket: the pool and each horse number with its name when the card gave one. */
  function ticketText(bet) {
    var code = String(own(bet, "pool"));
    var horses = own(bet, "horses");
    var said = Array.isArray(horses) && horses.length ? horses.map(function (h) {
      var name = own(h, "name");
      return String(own(h, "no")) + (typeof name === "string" && name ? " " + name : "");
    }).join(" – ") : String(own(bet, "combination")).split(",").join("-");
    return (has.call(POOL_NAMES, code) ? POOL_NAMES[code] : code) + " " + said;
  }

  function item(label, col, shown, cls) {
    return '<div class="best-item"><dt>' + label + '</dt><dd data-col="' + col + '" class="' +
      (cls || "num") + '">' + esc(shown) + "</dd></div>";
  }

  function betHtml(bet, feed, raceId, race) {
    var code = String(own(bet, "pool")), combination = String(own(bet, "combination"));
    var p = num(own(pModelOf(race, code), combination));
    var dups = own(bet, "duplicates");
    dups = Array.isArray(dups) ? dups.filter(function (d) { return d && typeof d === "object"; })
      : [];
    var t = tone(bet);
    var out = '<li class="best-bet" data-best-bet="' + esc(own(bet, "rank")) +
      '" data-best-pool="' + esc(code) + '" data-best-combination="' + esc(combination) + '">' +
      '<div class="best-head"><span class="' + BADGE_CLASS[t] + '" data-highlight="' + t + '">' +
      esc(own(bet, "rank")) + '</span><b class="mono" data-col="ticket">' + esc(ticketText(bet)) +
      "</b></div><dl class=\"best-figures\">" +
      item("Shrunk / ¥100", "shrunk", one(own(bet, "shrunk_per_100"))) +
      item("Raw / ¥100", "raw", one(own(bet, "return_per_100"))) +
      item("CI", "ci", one(own(bet, "ci_lo")) + " to " + one(own(bet, "ci_hi"))) +
      item("Bets", "bets", own(bet, "n") === null ? DASH : String(own(bet, "n"))) +
      item("Meetings", "meetings",
        own(bet, "n_meetings") === null ? DASH : String(own(bet, "n_meetings"))) +
      item("Variants", "variants", String(own(bet, "variants_searched"))) +
      item("Odds now", "odds", currentOdds(plainLine(feed, raceId, code, combination))) +
      item("Model p", "p-model", percentText(p)) +
      "</dl>" + '<p class="small" data-col="rule">' + esc(own(bet, "description")) + "</p>";
    if (dups.length) {
      out += '<p class="small muted">Also bought by:</p><ul class="best-dups small mono">' +
        dups.map(function (d) {
          return '<li data-duplicate="' + esc(own(d, "option_id")) + '">' +
            esc(own(d, "option_id")) + " · " + esc(one(own(d, "shrunk_per_100"))) + "</li>";
        }).join("") + "</ul>";
    }
    return out + "</li>";
  }

  /* Owner 2026-11-29: a spread or box is one bet placed together. The payload lists each ticket
   * once under its best row, the other rows buying it as duplicates; regroup it per row (rule),
   * every ticket the rule buys on this board, one group per distinct ticket set (its best row),
   * ranked by that row's shrunk return. */
  function betGroups(best) {
    var byRow = {}, order = [];
    bestBetsOf(best).forEach(function (e) {
      var dups = own(e, "duplicates");
      var rows = [e].concat(Array.isArray(dups) ? dups.filter(function (d) {
        return d && typeof d === "object";
      }) : []);
      var ticket = { pool: own(e, "pool"), combination: own(e, "combination"),
        horses: own(e, "horses") };
      rows.forEach(function (r) {
        var id = String(own(r, "option_id"));
        if (!has.call(byRow, id)) { byRow[id] = { row: r, tickets: [] }; order.push(id); }
        byRow[id].tickets.push(ticket);
      });
    });
    var shrunk = function (g) { var n = num(own(g.row, "shrunk_per_100")); return n === null ? -1e9 : n; };
    var groups = order.map(function (id) { return byRow[id]; });
    groups.sort(function (a, b) {
      return shrunk(b) - shrunk(a) || String(own(a.row, "option_id")).localeCompare(String(own(b.row, "option_id")));
    });
    var seen = {}, out = [];
    groups.forEach(function (g) {
      var key = g.tickets.map(function (t) { return t.pool + ":" + t.combination; }).sort().join("|");
      if (has.call(seen, key)) { seen[key].also.push(g.row); return; }
      g.also = []; seen[key] = g; out.push(g);
    });
    return out;
  }

  /* #817: the payload's `by_pool` ([{pool, entries}], each pool cut and ranked by the server) as
   * [{pool, groups}] in the payload's order, a pool without an entry left out; null when the
   * payload has no `by_pool` (an older server), which draws the flat list as before. */
  function poolGroups(best) {
    var pools = own(best, "by_pool");
    if (!Array.isArray(pools)) return null;
    var out = [];
    pools.forEach(function (p) {
      var entries = own(p, "entries");
      var groups = (Array.isArray(entries) ? entries : []).filter(function (e) {
        return e && typeof e === "object";
      }).map(function (e) {
        var tickets = own(e, "tickets"), also = own(e, "also");
        return { row: e, tickets: Array.isArray(tickets) ? tickets : [],
          also: Array.isArray(also) ? also : [] };
      });
      if (groups.length) out.push({ pool: String(own(p, "pool")), groups: groups });
    });
    return out;
  }

  function groupHtml(g, rank, feed, raceId, race) {
    var r = g.row, t = num(own(r, "shrunk_per_100")) !== null && num(own(r, "shrunk_per_100")) >= 100 ? "strong" : "muted";
    var pools = {};
    g.tickets.forEach(function (k) { pools[String(k.pool)] = true; });
    var poolText = Object.keys(pools).map(function (c) { return has.call(POOL_NAMES, c) ? POOL_NAMES[c] : c; }).join(" + ");
    var n = g.tickets.length;
    var out = '<li class="best-bet" data-best-group="' + esc(own(r, "option_id")) + '">' +
      '<div class="best-head"><span class="' + BADGE_CLASS[t] + '" data-highlight="' + t + '">' +
      esc(rank) + '</span><b data-col="bet">' + esc(poolText) + " · " + n + " ticket" + (n === 1 ? "" : "s") +
      " · ¥" + (n * 100).toLocaleString("en") + " at ¥100 each</b></div>" +
      '<p class="small" data-col="rule">' + esc(own(r, "description")) + "</p>" +
      '<table class="small mono best-tickets"><thead><tr><th>Ticket</th><th class="num">Odds now</th><th class="num">Model p</th></tr></thead><tbody>' +
      g.tickets.map(function (k) {
        var code = String(k.pool), combination = String(k.combination);
        var p = num(own(pModelOf(race, code), combination));
        return '<tr data-best-pool="' + esc(code) + '" data-best-combination="' + esc(combination) + '"><td>' +
          esc(ticketText(k)) + '</td><td class="num">' + esc(currentOdds(plainLine(feed, raceId, code, combination))) +
          '</td><td class="num">' + esc(percentText(p)) + "</td></tr>";
      }).join("") + "</tbody></table>" +
      '<dl class="best-figures">' +
      item("Shrunk / ¥100", "shrunk", one(own(r, "shrunk_per_100"))) +
      item("Raw / ¥100", "raw", one(own(r, "return_per_100"))) +
      item("CI", "ci", one(own(r, "ci_lo")) + " to " + one(own(r, "ci_hi"))) +
      item("Bets", "bets", own(r, "n") === null ? DASH : String(own(r, "n"))) +
      item("Meetings", "meetings", own(r, "n_meetings") === null ? DASH : String(own(r, "n_meetings"))) +
      item("Variants", "variants", String(own(r, "variants_searched"))) + "</dl>";
    if (g.also.length) {
      out += '<p class="small muted">Same tickets, lower-ranked rows: ' + g.also.map(function (a) {
        return esc(own(a, "option_id")) + " · " + esc(one(own(a, "shrunk_per_100")));
      }).join("; ") + "</p>";
    }
    return out + "</li>";
  }

  /* ------------------------------------------------------------ plans (#820) */

  var PLAN_RULE = "One plan per race still to run, ranked by shrunk return per ¥100: the plan " +
    "row of the private leaderboard (upside only, or cover plus upside) with the highest shrunk " +
    "return at the race's checkpoint, with at least 100 races and 20 meetings, that buys " +
    "something on the predicted final board with the ensemble's Model p. Cover is kept only when " +
    "its row ranks above the same bet type's upside-only row. The cost is the tickets at the " +
    "flat amount per ticket of betting.yaml.";

  /* The payload's `plans` (one entry per upcoming race, in the server's order), or null when the
   * payload has none (an older server). */
  function plansOf(best) {
    var plans = own(best, "plans");
    return Array.isArray(plans) ? plans.filter(function (e) { return e && typeof e === "object"; })
      : null;
  }

  /* #1103: the payload's decision moment ("T-6 board (stamped 10:54) ready at 10:55:45", JST),
   * a span; "" without one (the final checkpoint, an older server). */
  function momentSpan(payload) {
    var moment = own(payload, "decision_moment");
    return typeof moment === "string" && moment
      ? "<span data-decision-moment>" + esc(moment) + "</span>" : "";
  }

  function planHead(entry) {
    var no = num(own(entry, "race_no"));
    var postMs = board.instantMs(own(entry, "post_utc"));
    var k = num(own(entry, "checkpoint_min"));
    return '<p class="meta mono"><span>' + esc(no === null ? own(entry, "race_id") : no + "R") +
      "</span>" + (postMs === null ? "" : "<span>Post " + esc(new Date(postMs + 9 * 3600 * 1000)
        .toISOString().slice(11, 16)) + " JST</span>") +
      (k === null ? "" : "<span>" + esc(k) + " min checkpoint</span>") + momentSpan(entry) +
      "</p>";
  }

  function planHtml(entry, rank) {
    var raceId = String(own(entry, "race_id"));
    var plan = own(entry, "plan");
    var out = '<li class="best-bet" data-best-plan="' + esc(raceId) + '">';
    if (!plan || typeof plan !== "object") {
      var reason = own(entry, "reason");
      return out + planHead(entry) + '<p class="muted small">No plan: ' +
        esc(typeof reason === "string" && reason ? reason : "no reason given") + "</p></li>";
    }
    var code = String(own(plan, "pool"));
    var tickets = own(plan, "tickets");
    tickets = Array.isArray(tickets) ? tickets.filter(function (t) {
      return t && typeof t === "object";
    }) : [];
    var cover = num(own(plan, "cover_n")), k = num(own(plan, "k"));
    var shape = (cover === null ? "upside only" : "cover the top " + cover + " + upside") +
      (k === null ? "" : " at " + k + " × the crowd's chance");
    var t = tone(plan), n = tickets.length;
    var cost = num(own(plan, "cost_yen"));
    var each = cost !== null && n ? cost / n : null;
    out += '<div class="best-head"><span class="' + BADGE_CLASS[t] + '" data-highlight="' + t +
      '">' + esc(rank) + '</span><b data-col="plan">' +
      esc(has.call(POOL_NAMES, code) ? POOL_NAMES[code] : code) + " · " + esc(shape) + "</b>" +
      (own(plan, "provisional") === true
        ? ' <span class="chip" data-plan-provisional>provisional</span>' : "") + "</div>" +
      planHead(entry) +
      '<ul class="plan-tickets small mono">' + tickets.map(function (tk) {
        return '<li data-plan-ticket data-plan-pool="' + esc(own(tk, "pool")) +
          '" data-plan-combination="' + esc(own(tk, "combination")) + '">' +
          esc(ticketText(tk)) + "</li>";
      }).join("") + "</ul>" +
      '<p class="small" data-plan-cost>Cost ' + (cost === null ? DASH : "¥" +
        cost.toLocaleString("en")) + ": " + n + " ticket" + (n === 1 ? "" : "s") +
      (each === null ? "" : " at ¥" + each.toLocaleString("en") + " each") + "</p>" +
      '<dl class="best-figures">' +
      item("Shrunk / ¥100", "shrunk", one(own(plan, "shrunk_per_100"))) +
      item("Raw / ¥100", "raw", one(own(plan, "return_per_100"))) +
      item("CI", "ci", one(own(plan, "ci_lo")) + " to " + one(own(plan, "ci_hi"))) +
      item("Races", "bets", own(plan, "n") === null ? DASH : String(own(plan, "n"))) +
      item("Meetings", "meetings",
        own(plan, "n_meetings") === null ? DASH : String(own(plan, "n_meetings"))) +
      item("Variants", "variants", String(own(plan, "variants_searched"))) + "</dl>";
    return out + "</li>";
  }

  /* The plans section (#820): every entry once, in the payload's order, before the pool sections;
   * "" when the payload has no plans. */
  function plansHtml(best) {
    var entries = plansOf(best);
    if (entries === null || !entries.length) return "";
    var rank = 0;
    return '<section class="best-plans" data-best-plans><h3>Plans · one per race</h3>' +
      '<p class="legend">' + esc(PLAN_RULE) + "</p>" +
      '<ol class="best-list">' + entries.map(function (e) {
        var plan = own(e, "plan");
        if (plan && typeof plan === "object") rank += 1;
        return planHtml(e, rank);
      }).join("") + "</ol></section>";
  }

  /* The best-bets tab of one venue: `best` is one /best-bets?venue= payload. */
  function renderBestBets(best, feed, shadowFeed, opts) {
    opts = opts || {};
    var venue = String(own(best, "venue") || "");
    var raceId = bestRaceId(best);
    var out = '<section class="best" data-best-venue="' + esc(venue) + '"><div class="pool-head">' +
      "<h2>Best bets · " + esc(venue) + "</h2></div>" + plansHtml(best);
    if (raceId === null) {
      return out + '<p class="muted small">No race left at this venue today.</p></section>';
    }
    var race = own(shadowRaces(shadowFeed), raceId);
    var postMs = board.instantMs(own(own(best, "race"), "post_utc"));
    var k = num(own(best, "checkpoint_min"));
    var state = (own(best, "frozen") === true ? "frozen" : "provisional") +
      (k === null ? "" : " at T-" + k);
    /* #818: the final checkpoint reads the T-6 rows on the board projected with logged cells */
    var measured = own(best, "measured_at");
    var cells = own(best, "cells");
    var measuredNote = typeof measured === "string" && measured && k !== null &&
      measured !== "T-" + k ? '<p class="legend" data-best-measured>Picks: the ' + esc(measured) +
      " rows' rules, read on the board projected with the live nowcast's cells (" +
      esc(typeof cells === "string" && cells ? cells : "cells unknown") + ").</p>" : "";
    var no = num(own(own(best, "race"), "race_no"));
    out += '<div data-best-race="' + esc(raceId) + '"><p class="meta mono">' +
      "<span>" + esc(no === null ? raceId : no + "R") + "</span>" +
      (postMs === null ? "" : "<span>Post " + esc(new Date(postMs + 9 * 3600 * 1000)
        .toISOString().slice(11, 16)) + " JST</span>") +
      "<span data-best-checkpoint>" + esc(state) + "</span>" + momentSpan(best) + "</p>" +
      measuredNote +
      '<p class="legend" data-best-rule>' + esc(BEST_RULE) + "</p>";
    var bets = bestBetsOf(best);
    var note = own(best, "note");
    var pooled = poolGroups(best);
    if (pooled !== null) {  // #817: one section per bet type, each entry a bet placed together
      if (!pooled.length) {
        out += '<p class="muted small">No best bet on this board' +
          (typeof note === "string" && note ? ": " + esc(note) : "") + ".</p>";
      } else {
        var total = pooled.reduce(function (n, p) { return n + p.groups.length; }, 0);
        out += '<p class="muted small" data-best-shown>' + total + " bets in " + pooled.length +
          " bet type" + (pooled.length === 1 ? "" : "s") + " (top " + BEST_SHOWN + " of each); " +
          "each bet is every ticket its rule buys on this board, placed together.</p>";
        pooled.forEach(function (p) {
          var name = has.call(POOL_NAMES, p.pool) ? POOL_NAMES[p.pool] : p.pool;
          out += '<section class="best-pool" data-best-pool="' + esc(p.pool) + '"><h3>' +
            esc(name) + "</h3>" + '<ol class="best-list">' + p.groups.map(function (g, i) {
              return groupHtml(g, i + 1, feed, raceId, race);
            }).join("") + "</ol></section>";
        });
      }
    } else if (!bets.length) {
      out += '<p class="muted small">No best bet on this board' +
        (typeof note === "string" && note ? ": " + esc(note) : "") + ".</p>";
    } else {
      var groups = betGroups(best);
      out += '<p class="muted small" data-best-shown>' + (groups.length > BEST_SHOWN ? "Top " +
        BEST_SHOWN + " of " + groups.length : groups.length) + " bets; each bet is every ticket " +
        "its rule buys on this board, placed together.</p>";
      out += '<ol class="best-list">' + groups.slice(0, BEST_SHOWN).map(function (g, i) {
        return groupHtml(g, i + 1, feed, raceId, race);
      }).join("") + "</ol>";
    }
    out += "</div>";
    var unmatched = own(best, "unmatched");
    unmatched = Array.isArray(unmatched) ? unmatched.filter(function (u) {
      return u && typeof u === "object";
    }) : [];
    if (unmatched.length) {
      out += '<p class="muted small" data-unmatched-count>' + unmatched.length +
        " leaderboard rows have no matcher on this board.</p>";
    }
    return out + "</section>";
  }

  /* The HTML of the shadow page for one race of one venue: the board's header and one section per
   * bet type, each row with ladder, Model p, value, bucket and flag cells. /feed is the schedule
   * authority: its post times set the header, the countdown, the strip and the next-race choice.
   * opts.bestBets (optional): a /best-bets payload; its top three badge their rows when it is of
   * the race drawn. */
  function renderShadow(feed, shadowFeed, opts) {
    opts = opts || {};
    var races = shadowRaces(shadowFeed);
    var same = sameSchedules(feed, races);
    var mins = finalMins(feed);
    var badged = false;
    function shadowRace(raceId) {
      return has.call(races, String(raceId)) ? races[String(raceId)] : null;
    }
    function rungsOf(raceId) {
      return ladderOfRace(has.call(mins, String(raceId)) ? mins[String(raceId)] : FINAL_MIN);
    }
    var columns = {
      head: function (raceId, code) {
        return headP(rungsOf(raceId)) + (memberShown(shadowRace(raceId), code) ? HEAD_MEMBER : "") +
          HEAD_REST;
      },
      cells: function (raceId, code, line) {
        var race = shadowRace(raceId);
        var entry = own(own(own(race, "pools"), code), String(line.combination));
        var p = num(own(pModelOf(race, code), String(line.combination)));
        var value = NO_FORECAST[code] ? productText(p, line) : valueText(code, entry);
        var bet = own(badgedBets(opts.bestBets, raceId), code + "|" + String(line.combination));
        if (bet) badged = true;
        return ladderCells(rungsOf(raceId), entry, line, same[String(raceId)] === true) +
          '<td data-col="p-model" class="num">' + esc(percentText(p)) + "</td>" +
          (memberShown(race, code) ? memberCell(race, line) : "") +
          '<td data-col="value" class="num val">' + esc(value) + "</td>" +
          '<td data-col="bucket" class="mono small">' + esc(race ? bucketText(race) : DASH) +
          "</td>" + '<td data-col="flags" class="flags">' + (bet ? badge(bet) + " " : "") +
          flagChips(entry) + "</td>";
      },
    };
    function sections(race, nowMs) {
      var scratched = scratchedRunners(race.pools);
      return SECTIONS.map(function (code) {
        var body = own(race.pools, code);
        var section = { code: code, body: body,
          note: (NO_FORECAST[code] ? NO_FORECAST_NOTE : "") +
            (LATEST_ONLY[code] ? captureAgeNote(body, nowMs) : "") +
            (memberShown(shadowRace(race.race_id), code) ? memberNote(shadowRace(race.race_id))
              : "") };
        if (RANKED[code]) {
          section.rows = topRows(pModelOf(shadowRace(race.race_id), code), body, scratched);
        }
        return section;
      });
    }
    var drawn = board.renderBoard(feed, { now: opts.now, venue: opts.venue, race: opts.race,
      columns: columns, sections: sections });
    var rule = badged ? '<p class="legend best-rule" data-best-rule>' + esc(BEST_RULE) + "</p>"
      : "";
    return win5Line(shadowFeed) + rule + drawn;
  }

  /* ------------------------------------------------------------ the browser glue */

  var state = { feed: null, feedTag: null, shadow: null, shadowTag: null, venue: null,
    best: null, bestTag: null };

  /* The venue drawn: the hash's or the chosen one, else the plain feed's first; null without a
   * feed. */
  function selectedVenue() {
    if (!state.feed) return null;
    var venues = Array.isArray(state.feed.venues) ? state.feed.venues : [];
    var asked = board.selection(state.feed, state.venue).venue;
    var known = venues.some(function (v) { return v && v.venue === asked; });
    if (known) return asked;
    return venues.length && venues[0] ? venues[0].venue : null;
  }

  /* One GET of the venue's best bets; a 200 replaces them. */
  function fetchBest(venue) {
    if (venue === null || venue === undefined) return Promise.resolve(0);
    return fetchFeed("best-bets?venue=" + encodeURIComponent(venue), "bestTag", "best");
  }

  function setStatus(text, cls) {
    if (typeof document === "undefined") return;
    var el = document.getElementById("status");
    if (!el) return;
    el.textContent = text;
    el.className = "chip" + (cls ? " " + cls : "");
  }

  /* The race drawn in #shadow, or null. */
  function drawnRace(root) {
    var block = root.querySelector ? root.querySelector("[data-race]") : null;
    return block && block.getAttribute ? block.getAttribute("data-race") : null;
  }

  /* Each pool's horizontal scroll ({pool code: scrollLeft}); the .pool sections scroll sideways
   * on a narrow screen and innerHTML replaces them. */
  function poolScroll(root) {
    var out = {};
    var pools = root.querySelectorAll ? root.querySelectorAll("[data-pool]") : [];
    Array.prototype.forEach.call(pools, function (e) {
      out[e.getAttribute("data-pool")] = e.scrollLeft;
    });
    return out;
  }

  function draw() {
    var root = document.getElementById("shadow");
    if (!root || !state.feed) return;
    var pick = board.selection(state.feed, state.venue);
    state.venue = pick.venue;
    var race = drawnRace(root), scroll = poolScroll(root);
    var venue = selectedVenue();
    var best = state.best && own(state.best, "venue") === venue ? state.best : null;
    root.innerHTML = renderShadow(state.feed, state.shadow,
      { now: Date.now(), venue: pick.venue, race: pick.race, bestBets: best });
    var tab = document.getElementById("best");
    if (tab) {
      tab.innerHTML = best ? renderBestBets(best, state.feed, state.shadow, { now: Date.now() })
        : '<p class="muted small">No best bets for this venue yet.</p>';
    }
    if (race !== null && drawnRace(root) === race) {  // the same race redrawn: keep each pool
      var pools = root.querySelectorAll ? root.querySelectorAll("[data-pool]") : [];
      Array.prototype.forEach.call(pools, function (e) {
        var code = e.getAttribute("data-pool");
        if (has.call(scroll, code) && scroll[code]) e.scrollLeft = scroll[code];
      });
    }
    board.followSelected("#shadow");
  }

  /* One GET with If-None-Match: resolves to the HTTP status (200 stores the body and its ETag). */
  function fetchFeed(url, tagKey, bodyKey) {
    var headers = {};
    if (state[tagKey]) headers["If-None-Match"] = state[tagKey];
    return fetch(url, { headers: headers, cache: "no-store" })
      .then(function (res) {
        if (res.status !== 200) return res.status;
        return res.json().then(function (body) {
          state[bodyKey] = body;
          state[tagKey] = (res.headers && res.headers.get("ETag")) || null;
          return 200;
        });
      })
      .catch(function () { return 0; });
  }

  /* One GET of each feed and of the selected venue's best bets (once a plain feed names the
   * venue: on the first load right after it); a 200 replaces that feed, a 304 or an error keeps
   * the last one. */
  function poll() {
    var venue = selectedVenue();
    return Promise.all([
      fetchBest(venue),
      fetchFeed("feed", "feedTag", "feed"),
      fetchFeed("shadow-feed", "shadowTag", "shadow"),
    ]).then(function (codes) {
      if (venue === null && state.feed) return fetchBest(selectedVenue()).then(function () {
        return codes;
      });
      return codes;
    }).then(function (codes) {
      draw();
      var plain = codes[1], shadow = codes[2];
      if (plain !== 200 && plain !== 304) {
        setStatus(plain === 503 ? "waiting for the first capture"
          : plain === 0 ? "no connection" : "feed error " + plain, "stale");
      } else if (shadow !== 200 && shadow !== 304) {
        setStatus(state.shadow ? "values not refreshed" : "no shadow values yet", "stale");
      } else {
        setStatus("live", "live");
      }
    });
  }

  function onClick(event) {
    var target = event && event.target;
    var tab = target && target.closest ? target.closest("[data-venue]") : null;
    if (!tab) return;
    state.venue = tab.getAttribute("data-venue");
    board.chooseVenue(state.feed, state.venue, Date.now());
    draw();
    board.toTop();
    fetchBest(selectedVenue()).then(function (code) { if (code === 200) draw(); });
  }

  /* A strip link, a step link or back: draw the race the hash names, from its top. */
  function onHashChange() {
    draw();
    board.toTop();
  }

  /* ------------------------------------------------------------ the best-bets page (/best) */

  var bestPage = { venue: null, all: {} };

  function drawBestPage() {
    var root = document.getElementById("best-page");
    if (!root || !state.feed) return;
    var venues = (Array.isArray(state.feed.venues) ? state.feed.venues : []).map(function (v) {
      return v && v.venue;
    }).filter(Boolean);
    if (!venues.length) {
      root.innerHTML = '<p class="muted small">No venues yet.</p>';
      return;
    }
    if (venues.indexOf(bestPage.venue) < 0) bestPage.venue = venues[0];
    var tabs = '<nav class="tabs" aria-label="Venues">' + venues.map(function (v) {
      var name = typeof board.venueName === "function" ? board.venueName(v) : v;
      return '<button type="button" class="tab" data-best-pick="' + esc(v) + '" aria-pressed="' +
        (v === bestPage.venue ? "true" : "false") + '">' + esc(name) + "</button>";
    }).join("") + "</nav>";
    var best = bestPage.all[bestPage.venue];
    root.innerHTML = tabs + (best ? renderBestBets(best, state.feed, state.shadow, { now: Date.now() })
      : '<p class="muted small">No best bets for this venue yet.</p>');
  }

  function pollBestPage() {
    return Promise.all([
      fetchFeed("feed", "feedTag", "feed"),
      fetchFeed("shadow-feed", "shadowTag", "shadow"),
    ]).then(function (codes) {
      var venues = state.feed && Array.isArray(state.feed.venues) ? state.feed.venues : [];
      return Promise.all(venues.map(function (v) {
        var code = v && v.venue;
        if (!code) return null;
        return fetch("best-bets?venue=" + encodeURIComponent(code), { cache: "no-store" })
          .then(function (res) { return res.status === 200 ? res.json() : null; })
          .then(function (body) { if (body) bestPage.all[code] = body; })
          .catch(function () { return null; });
      })).then(function () { return codes; });
    }).then(function (codes) {
      drawBestPage();
      var plain = codes[0];
      if (plain !== 200 && plain !== 304) {
        setStatus(plain === 0 ? "no connection" : "feed error " + plain, "stale");
      } else {
        setStatus("live", "live");
      }
    });
  }

  function startBestPage() {
    var root = document.getElementById("best-page");
    root.addEventListener("click", function (event) {
      var t = event && event.target && event.target.closest ? event.target.closest("[data-best-pick]") : null;
      if (!t) return;
      bestPage.venue = t.getAttribute("data-best-pick");
      drawBestPage();
    });
    (function tick() {
      pollBestPage().then(function () { setTimeout(tick, POLL_MS); });
    })();
  }

  function start() {
    var root = document.getElementById("shadow");
    if (root) root.addEventListener("click", onClick);
    window.addEventListener("hashchange", onHashChange);
    (function tick() {
      poll().then(function () { setTimeout(tick, POLL_MS); });
    })();
  }

  var api = { renderShadow: renderShadow, renderBestBets: renderBestBets, poll: poll };
  if (typeof module !== "undefined" && module.exports) module.exports = api;
  if (typeof document !== "undefined" && typeof fetch === "function" &&
      document.getElementById("shadow")) {
    if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", start);
    else start();
  } else if (typeof document !== "undefined" && typeof fetch === "function" &&
      document.getElementById("best-page")) {
    if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", startBestPage);
    else startBestPage();
  }
})();
