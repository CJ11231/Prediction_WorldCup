"""
simulate_knockout_stage.py — 2026 FIFA World Cup Knockout Stage Simulator
=========================================================================
Ingests the Round of 32 fixtures produced by simulate_2026_world_cup.py,
then simulates the full knockout bracket:

  Round of 32  (16 matches)
  → Round of 16 (8 matches)
  → Quarterfinals (4 matches)
  → Semifinals    (2 matches)
  → Third-Place Playoff (1 match)
  → Final         (1 match)
  → Champion 🏆

Live Momentum:
  The group stage is re-run matchday-by-matchday so every team's
  quality-weighted EWMA form reflects in-tournament results.
  In the knockout rounds, each team's form continues to compound:
  a win against a high-Elo side boosts their quality-weighted score,
  making a hot streak measurably shift subsequent predictions.

For every knockout match:
  1. Build a feature row using current Elo + live EWMA form.
  2. Predict the regulation score with the Poisson models.
  3. If the score is a draw → simulate extra time / penalty via
     a Bernoulli draw weighted by the Elo-based win probability.
     (The winner is recorded; score shown as "X–X (aet/pens)".)
  4. Update LiveFormTracker for both teams.

Outputs:
  visuals/bracket_results.json      — full knockout bracket
  visuals/group_stage_results.json  — group standings + scorelines
  (Also prints the bracket tree to stdout.)

Usage:
    python src/simulate_knockout_stage.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Paths & imports
# ---------------------------------------------------------------------------
ROOT       = Path(__file__).resolve().parent.parent
SRC_DIR    = Path(__file__).resolve().parent
MODELS_DIR = ROOT / "models"
VISUALS_DIR = ROOT / "visuals"

sys.path.insert(0, str(SRC_DIR))

from simulate_2026_world_cup import (  # noqa: E402
    build_current_elo,
    compress_elo_levels,
    build_elo_velocity_lookup,
    build_form_lookup,
    build_modern_form_lookup,
    build_squad_lookup,
    build_fixtures,
    predict_scores,
    compute_standings,
    rank_third_place,
    build_round_of_32,
    simulate_group_stage_live,
    build_pre_tournament_rest_lookup,
    LiveFormTracker,
    _serialize_group_stage,
    _xg_perf_proxy,
    _rest_diff,
    elo_3way,
    _score_from_blend,
    BLEND_ALPHA,
    FEATURE_COLS,
    DEFAULT_ELO,
    _norm,
    GROUPS,
    _MATCHDAY_DATES,
)
from train import poisson_3way  # noqa: E402
from feature_engineering import (  # noqa: E402
    assign_fan_tier,
    AVAILABILITY_RATE_2026,
)



# ---------------------------------------------------------------------------
# Single-match simulation
# ---------------------------------------------------------------------------

def _elo_win_prob(elo_a: float, elo_b: float) -> float:
    """Standard Elo win probability for team A."""
    return 1.0 / (1.0 + 10.0 ** ((elo_b - elo_a) / 400.0))


def simulate_match(
    team_a: str,
    team_b: str,
    model_a,
    model_b,
    current_elo: dict[str, float],
    form_lookup: dict[str, dict],
    live_form: LiveFormTracker | None = None,
    squad_lookup: dict[str, dict] | None = None,
    elo_velocity: dict[str, float] | None = None,
    fan_tier_lookup: dict[str, int] | None = None,
) -> dict:
    """
    Simulate a single knockout match.
    After the result is determined, live_form is updated for both teams
    so subsequent matches see the compounded in-tournament momentum.

    Returns a dict with:
      team_a, team_b, goals_a, goals_b, winner,
      went_to_et (bool), score_display (str)
    """
    ta = _norm(team_a)
    tb = _norm(team_b)

    elo_a = current_elo.get(ta, DEFAULT_ELO)
    elo_b = current_elo.get(tb, DEFAULT_ELO)

    fa  = form_lookup.get(ta, {})
    fb  = form_lookup.get(tb, {})
    mfa = live_form.get(ta) if live_form is not None else {}
    mfb = live_form.get(tb) if live_form is not None else {}
    sq  = squad_lookup or {}
    sqa = sq.get(ta, {})
    sqb = sq.get(tb, {})

    ov_a = sqa.get("avg_overall_2026", np.nan)
    ov_b = sqb.get("avg_overall_2026", np.nan)
    at_a = sqa.get("avg_attack_2026",  np.nan)
    at_b = sqb.get("avg_attack_2026",  np.nan)
    df_a = sqa.get("avg_defense_2026", np.nan)
    df_b = sqb.get("avg_defense_2026", np.nan)
    sz_a = sqa.get("squad_size_2026",  np.nan)
    sz_b = sqb.get("squad_size_2026",  np.nan)

    vel  = elo_velocity or {}
    fs_a = fa.get("form_scored",   np.nan)
    fs_b = fb.get("form_scored",   np.nan)
    fc_a = fa.get("form_conceded", np.nan)
    fc_b = fb.get("form_conceded", np.nan)

    ft = fan_tier_lookup or {}
    fan_tier_a = ft.get(ta, 1)
    fan_tier_b = ft.get(tb, 1)

    feat = {
        "team_a_elo":           elo_a,
        "team_b_elo":           elo_b,
        "elo_diff":             elo_a - elo_b,
        "team_a_squad_size":    sz_a,
        "team_b_squad_size":    sz_b,
        "team_a_avg_overall":   ov_a,
        "team_b_avg_overall":   ov_b,
        "overall_diff":         ov_a - ov_b if (not np.isnan(ov_a) and not np.isnan(ov_b)) else np.nan,
        "team_a_avg_attack":    at_a,
        "team_b_avg_attack":    at_b,
        "attack_diff":          at_a - at_b if (not np.isnan(at_a) and not np.isnan(at_b)) else np.nan,
        "team_a_avg_defense":   df_a,
        "team_b_avg_defense":   df_b,
        "defense_diff":         df_a - df_b if (not np.isnan(df_a) and not np.isnan(df_b)) else np.nan,
        "team_a_form_scored":   fs_a,
        "team_b_form_scored":   fs_b,
        "team_a_form_conceded": fc_a,
        "team_b_form_conceded": fc_b,
        "team_a_form_win_rate": fa.get("form_win_rate", np.nan),
        "team_b_form_win_rate": fb.get("form_win_rate", np.nan),
        # Live modern form (compounded through all prior tournament matches)
        "team_a_mf_scored_2020":    mfa.get("mf_scored_2020",    np.nan),
        "team_b_mf_scored_2020":    mfb.get("mf_scored_2020",    np.nan),
        "team_a_mf_conceded_2020":  mfa.get("mf_conceded_2020",  np.nan),
        "team_b_mf_conceded_2020":  mfb.get("mf_conceded_2020",  np.nan),
        "team_a_mf_cleansheet_2020": mfa.get("mf_cleansheet_2020", np.nan),
        "team_b_mf_cleansheet_2020": mfb.get("mf_cleansheet_2020", np.nan),
        # Squad-profile vectors (FIFA-scale; match training)
        "team_a_attack_rating_squad":   sqa.get("attack_rating_squad",   np.nan),
        "team_b_attack_rating_squad":   sqb.get("attack_rating_squad",   np.nan),
        "team_a_defense_rating_squad":  sqa.get("defense_rating_squad",  np.nan),
        "team_b_defense_rating_squad":  sqb.get("defense_rating_squad",  np.nan),
        # Squad age profile
        "team_a_squad_avg_age":         sqa.get("squad_avg_age",         np.nan),
        "team_b_squad_avg_age":         sqb.get("squad_avg_age",         np.nan),
        "team_a_peak_age_factor":       sqa.get("peak_age_factor",       np.nan),
        "team_b_peak_age_factor":       sqb.get("peak_age_factor",       np.nan),
        # Modern Midfield Control (2020+ feature)
        "team_a_midfield_control_squad": sqa.get("midfield_control_squad", np.nan),
        "team_b_midfield_control_squad": sqb.get("midfield_control_squad", np.nan),
        # Elo velocity
        "team_a_elo_velocity_24m": vel.get(ta, np.nan),
        "team_b_elo_velocity_24m": vel.get(tb, np.nan),
        # Opponent-adjusted xG proxy
        "team_a_xg_proxy": fs_a - fc_b if (not np.isnan(fs_a) and not np.isnan(fc_b)) else np.nan,
        "team_b_xg_proxy": fs_b - fc_a if (not np.isnan(fs_b) and not np.isnan(fc_a)) else np.nan,
        # Fan attendance tiers (dynamic)
        "fan_tier_diff":        fan_tier_a - fan_tier_b,
        # xG performance proxy (live modern form 2020+)
        "team_a_xg_perf_proxy": _xg_perf_proxy(mfa),
        "team_b_xg_perf_proxy": _xg_perf_proxy(mfb),
        # Availability rate
        "team_a_availability_rate": AVAILABILITY_RATE_2026.get(ta, 1.0),
        "team_b_availability_rate": AVAILABILITY_RATE_2026.get(tb, 1.0),
        "penalty_shootout": 0,
        # Scheduling rest inequality — both teams have same inter-round rest in KO
        "opponent_rest_days_diff": 0.0,
        # Venue climate stress — neutral placeholder (venue unknown for KO rounds)
        "venue_climate_stress": 1,
    }

    X = pd.DataFrame([feat])[FEATURE_COLS]
    lambda_a = float(np.clip(model_a.predict(X)[0], 0.05, None))
    lambda_b = float(np.clip(model_b.predict(X)[0], 0.05, None))

    # Ensemble blend: p_final = 0.30 * p_lgbm + 0.70 * p_elo
    lgbm_p  = poisson_3way(lambda_a, lambda_b)
    elo_p   = elo_3way(elo_a, elo_b)
    p_win   = (1.0 - BLEND_ALPHA) * lgbm_p[0] + BLEND_ALPHA * elo_p[0]
    p_draw  = (1.0 - BLEND_ALPHA) * lgbm_p[1] + BLEND_ALPHA * elo_p[1]
    p_loss  = (1.0 - BLEND_ALPHA) * lgbm_p[2] + BLEND_ALPHA * elo_p[2]
    goals_a, goals_b = _score_from_blend(lambda_a, lambda_b, p_win, p_draw, p_loss)

    went_to_et = False
    if goals_a == goals_b:
        # Deterministic penalty resolution: higher Elo probability wins
        went_to_et = True
        win_prob_a = _elo_win_prob(elo_a, elo_b)
        winner = team_a if win_prob_a >= 0.5 else team_b
        score_display = f"{goals_a}–{goals_b} (pens)"
    else:
        winner = team_a if goals_a > goals_b else team_b
        score_display = f"{goals_a}–{goals_b}"

    # Update live form — both teams see the result of this match
    if live_form is not None:
        live_form.update(ta, goals_a, goals_b, team_b)
        live_form.update(tb, goals_b, goals_a, team_a)

    return {
        "team_a":         team_a,
        "team_b":         team_b,
        "goals_a":        goals_a,
        "goals_b":        goals_b,
        "winner":         winner,
        "went_to_et":     went_to_et,
        "score_display":  score_display,
    }


# ---------------------------------------------------------------------------
# Simulate one full round
# ---------------------------------------------------------------------------

def simulate_round(
    matchups: list[tuple[str, str]],
    round_name: str,
    model_a,
    model_b,
    current_elo: dict[str, float],
    form_lookup: dict[str, dict],
    live_form: LiveFormTracker | None = None,
    squad_lookup: dict[str, dict] | None = None,
    elo_velocity: dict[str, float] | None = None,
    fan_tier_lookup: dict[str, int] | None = None,
) -> list[dict]:
    """
    Simulate every match in a round.
    Returns list of result dicts (same schema as simulate_match output,
    plus 'round' and 'match_no' fields).
    """
    results = []
    for i, (ta, tb) in enumerate(matchups, start=1):
        r = simulate_match(ta, tb, model_a, model_b, current_elo,
                           form_lookup, live_form, squad_lookup, elo_velocity,
                           fan_tier_lookup)
        r["round"]    = round_name
        r["match_no"] = i
        results.append(r)
    return results


# ---------------------------------------------------------------------------
# Pretty-print helpers
# ---------------------------------------------------------------------------

def _print_round(results: list[dict]) -> None:
    round_name = results[0]["round"]
    print(f"\n{'═'*60}")
    print(f"  {round_name.upper()}")
    print(f"{'═'*60}")
    for r in results:
        et_tag = " ★ aet/pens" if r["went_to_et"] else ""
        print(
            f"  {r['team_a']:<26} {r['score_display']:<14} {r['team_b']}"
            f"  → {r['winner']}{et_tag}"
        )


# ---------------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------------

def main() -> None:
    print("\n=== 2026 World Cup Knockout Stage Simulator ===\n")

    # ── Step 1: Build Elo + form lookups ─────────────────────────────────────
    print("Step 1/3 — Setting up lookups …")
    current_elo_raw    = build_current_elo()
    elo_velocity       = build_elo_velocity_lookup(current_elo_raw)   # velocity on RAW Elo
    current_elo        = compress_elo_levels(current_elo_raw)         # compressed level feature
    form_lookup        = build_form_lookup()
    modern_form_lookup = build_modern_form_lookup()
    squad_lookup       = build_squad_lookup()

    # ── Step 2: Load Poisson models ───────────────────────────────────────────
    print(f"\nStep 2/3 — Loading Poisson models …")
    model_a = joblib.load(MODELS_DIR / "lgbm_team_a.pkl")
    model_b = joblib.load(MODELS_DIR / "lgbm_team_b.pkl")

    # ── Step 3: Live group stage simulation ───────────────────────────────────
    print(f"\nStep 3/3 — Simulating full tournament …")
    print("  Group stage (matchday-by-matchday with live momentum):")

    # Build fan tier lookup using RAW Elo (pre-compression) for threshold check
    fan_tier_lookup: dict[str, int] = {
        _norm(t): assign_fan_tier(_norm(t), "WC-2026", current_elo_raw.get(_norm(t), DEFAULT_ELO))
        for members in GROUPS.values()
        for t in members
    }

    rest_lookup  = build_pre_tournament_rest_lookup()
    live_form    = LiveFormTracker(modern_form_lookup, current_elo_raw)   # raw opp weighting
    fixtures     = simulate_group_stage_live(
        current_elo, form_lookup, live_form, model_a, model_b,
        squad_lookup=squad_lookup,
        elo_velocity=elo_velocity,
        fan_tier_lookup=fan_tier_lookup,
        rest_lookup=rest_lookup,
    )
    standings    = compute_standings(fixtures)
    third_place  = rank_third_place(standings)
    r32_matchups = build_round_of_32(standings, third_place)

    # Save group stage JSON for the visualiser
    VISUALS_DIR.mkdir(exist_ok=True)
    gs_data = _serialize_group_stage(fixtures, standings, third_place)
    gs_json_path = VISUALS_DIR / "group_stage_results.json"
    with open(gs_json_path, "w", encoding="utf-8") as f:
        json.dump(gs_data, f, indent=2)
    print(f"  Group stage data saved → {gs_json_path}")

    # ── Round of 32 (live form continues) ─────────────────────────────────────
    r32_pairs = [(m["side_a_team"], m["side_b_team"]) for m in r32_matchups]
    r32_results = simulate_round(r32_pairs, "Round of 32", model_a, model_b,
                                  current_elo, form_lookup, live_form, squad_lookup,
                                  elo_velocity, fan_tier_lookup)
    _print_round(r32_results)

    # ── Round of 16 ──────────────────────────────────────────────────────────
    r32_winners = [r["winner"] for r in r32_results]
    r16_pairs = [(r32_winners[i], r32_winners[i + 1])
                 for i in range(0, len(r32_winners), 2)]
    r16_results = simulate_round(r16_pairs, "Round of 16", model_a, model_b,
                                  current_elo, form_lookup, live_form, squad_lookup,
                                  elo_velocity, fan_tier_lookup)
    _print_round(r16_results)

    # ── Quarterfinals ─────────────────────────────────────────────────────────
    r16_winners = [r["winner"] for r in r16_results]
    qf_pairs = [(r16_winners[i], r16_winners[i + 1])
                for i in range(0, len(r16_winners), 2)]
    qf_results = simulate_round(qf_pairs, "Quarterfinals", model_a, model_b,
                                 current_elo, form_lookup, live_form, squad_lookup,
                                 elo_velocity, fan_tier_lookup)
    _print_round(qf_results)

    # ── Semifinals ───────────────────────────────────────────────────────────
    qf_winners = [r["winner"] for r in qf_results]
    sf_pairs = [(qf_winners[0], qf_winners[1]), (qf_winners[2], qf_winners[3])]
    sf_results = simulate_round(sf_pairs, "Semifinals", model_a, model_b,
                                 current_elo, form_lookup, live_form, squad_lookup,
                                 elo_velocity, fan_tier_lookup)
    _print_round(sf_results)

    sf_winners = [r["winner"] for r in sf_results]
    sf_losers  = [
        r["team_b"] if r["winner"] == r["team_a"] else r["team_a"]
        for r in sf_results
    ]

    # ── Third-Place Playoff ───────────────────────────────────────────────────
    tp_results = simulate_round(
        [(sf_losers[0], sf_losers[1])],
        "Third-Place Playoff",
        model_a, model_b, current_elo, form_lookup, live_form, squad_lookup,
        elo_velocity, fan_tier_lookup,
    )
    _print_round(tp_results)
    third_place_winner = tp_results[0]["winner"]

    # ── Final ─────────────────────────────────────────────────────────────────
    final_results = simulate_round(
        [(sf_winners[0], sf_winners[1])],
        "World Cup Final",
        model_a, model_b, current_elo, form_lookup, live_form, squad_lookup,
        elo_velocity, fan_tier_lookup,
    )
    _print_round(final_results)

    champion = final_results[0]["winner"]
    finalist = (
        final_results[0]["team_b"]
        if champion == final_results[0]["team_a"]
        else final_results[0]["team_a"]
    )

    print(f"\n{'★'*60}")
    print(f"  🏆  2026 FIFA WORLD CUP CHAMPION: {champion.upper()}")
    print(f"  🥈  Runner-Up : {finalist}")
    print(f"  🥉  Third Place : {third_place_winner}")
    print(f"{'★'*60}\n")

    # ── Assemble bracket_results.json ─────────────────────────────────────────
    bracket = {
        "round_of_32":         r32_results,
        "round_of_16":         r16_results,
        "quarterfinals":       qf_results,
        "semifinals":          sf_results,
        "third_place_playoff": tp_results,
        "final":               final_results,
        "champion":            champion,
        "runner_up":           finalist,
        "third_place":         third_place_winner,
    }

    out_path = VISUALS_DIR / "bracket_results.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(bracket, f, indent=2)
    print(f"Bracket results saved → {out_path}")


if __name__ == "__main__":
    main()
