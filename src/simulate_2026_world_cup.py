"""
simulate_2026_world_cup.py — 2026 FIFA World Cup Group Stage Simulator
=======================================================================
Loads the trained LightGBM Poisson models and predicts exact scorelines
for all 72 group-stage matches of the 2026 FIFA World Cup.

Pipeline:
  1. Re-run Elo computation on all of results.csv (through June 10 2026)
     to get fully up-to-date ratings for all 48 qualified teams.
  2. Pull latest form features from teams_form.csv.
  3. Build a feature row per fixture (squad quality = NaN — consistent
     with how the model was trained on pre-2014 data).
  4. Predict with models/lgbm_team_a.pkl and models/lgbm_team_b.pkl.
  5. Simulate group standings (W/D/L, GD, GF tiebreakers).
  6. Write a formatted Markdown report to reports/wc2026_group_stage.md.

Live Momentum:
  Group stage is simulated matchday-by-matchday (3 rounds × 24 games).
  After each matchday, every team's quality-weighted EWMA form is updated
  so Matchday 2 & 3 predictions reflect in-tournament momentum.

Usage:
    python src/simulate_2026_world_cup.py
"""

from __future__ import annotations

import json
import sys
from itertools import combinations
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
ROOT        = Path(__file__).resolve().parent.parent
SRC_DIR     = Path(__file__).resolve().parent
MODELS_DIR  = ROOT / "models"
REPORTS_DIR = ROOT / "reports"
VISUALS_DIR = ROOT / "visuals"

# Add src/ to path so we can import feature_engineering helpers
sys.path.insert(0, str(SRC_DIR))
from feature_engineering import (  # noqa: E402
    load_former_names,
    load_results,
    compute_elo_history,
    compute_modern_form_2020,
    compress_elo,
    assign_fan_tier,
    FORMER_NAMES_CSV,
    MODERN_FORM_EWM_SPAN,
    WC_HOST_MAP,
    WC_WINNERS,
    ELO_TIER2_THRESHOLD,
    AVAILABILITY_RATE_2026,
)
from generate_advanced_lookups import group_climate_stress_2026  # noqa: E402
from train import poisson_3way  # noqa: E402

TEAMS_FORM_CSV  = ROOT / "International Football Match_Features" / "teams_form.csv"
SQUAD_2026_CSV  = ROOT / "data" / "squad_player_features_2026.csv"

# ---------------------------------------------------------------------------
# 2026 World Cup Group Definitions
# (team names as they appear in results.csv / our Elo dictionary)
# ---------------------------------------------------------------------------

# Mapping from "official FIFA label" → canonical name used in results.csv
_NAME_MAP: dict[str, str] = {
    "Czechia":                    "Czech Republic",
    "Türkiye":                    "Turkey",
    "Bosnia & Herzegovina":       "Bosnia and Herzegovina",
    "USA":                        "United States",
    "Cabo Verde":                 "Cape Verde",
}

def _norm(name: str) -> str:
    return _NAME_MAP.get(name, name)


GROUPS: dict[str, list[str]] = {
    "A": ["Mexico",            "South Africa",         "South Korea",  "Czechia"],
    "B": ["Canada",            "Bosnia & Herzegovina", "Qatar",        "Switzerland"],
    "C": ["Brazil",            "Morocco",              "Haiti",        "Scotland"],
    "D": ["USA",               "Paraguay",             "Australia",    "Türkiye"],
    "E": ["Germany",           "Curaçao",              "Ivory Coast",  "Ecuador"],
    "F": ["Netherlands",       "Japan",                "Sweden",       "Tunisia"],
    "G": ["Belgium",           "Egypt",                "Iran",         "New Zealand"],
    "H": ["Spain",             "Cabo Verde",           "Saudi Arabia", "Uruguay"],
    "I": ["France",            "Senegal",              "Iraq",         "Norway"],
    "J": ["Argentina",         "Algeria",              "Austria",      "Jordan"],
    "K": ["Portugal",          "DR Congo",             "Uzbekistan",   "Colombia"],
    "L": ["England",           "Croatia",              "Ghana",        "Panama"],
}

# Feature columns expected by the model (must match train.py exactly)
FEATURE_COLS = [
    "team_a_elo", "team_b_elo", "elo_diff",
    "team_a_squad_avg_age",         "team_b_squad_avg_age",
    "team_a_peak_age_factor",       "team_b_peak_age_factor",
    "team_a_elo_velocity_24m",      "team_b_elo_velocity_24m",
    "team_a_xg_proxy",              "team_b_xg_proxy",
    "team_a_attack_rating_squad",   "team_b_attack_rating_squad",
    "team_a_defense_rating_squad",  "team_b_defense_rating_squad",
    "team_a_midfield_control_squad","team_b_midfield_control_squad",
    "fan_tier_diff",
    "team_a_xg_perf_proxy",         "team_b_xg_perf_proxy",
    "team_a_availability_rate",     "team_b_availability_rate",
    "opponent_rest_days_diff",       # team_a_rest − team_b_rest (days)
    "venue_climate_stress",          # 0=cool … 3=extreme heat+humidity
]

DEFAULT_ELO      = 1500.0
SIM_DATE         = pd.Timestamp("2026-06-15")   # representative group-stage date
VELOCITY_CUTOFF  = SIM_DATE - pd.Timedelta(days=730)   # ~24 months prior

# 2026 WC group-stage matchday representative dates (used for rest computation)
WC_2026_START   = pd.Timestamp("2026-06-12")
_MATCHDAY_DATES = {
    1: pd.Timestamp("2026-06-14"),   # MD1 representative date
    2: pd.Timestamp("2026-06-20"),   # MD2 representative date
    3: pd.Timestamp("2026-06-26"),   # MD3 representative date
}

# Ensemble blend weight — CV-validated via src/blend_ensemble.py (α sweep).
# p_final = (1 − BLEND_ALPHA) * p_lgbm + BLEND_ALPHA * p_elo
# α=0.70 minimises CV Brier while protecting against single-tournament outliers.
BLEND_ALPHA = 0.70

# Matchday schedule within each group (4-team round-robin).
# Each tuple gives (team_index_a, team_index_b) from the group's member list.
MATCHDAY_SCHEDULE: list[list[tuple[int, int]]] = [
    [(0, 1), (2, 3)],   # Matchday 1
    [(0, 2), (1, 3)],   # Matchday 2
    [(0, 3), (1, 2)],   # Matchday 3
]

# ---------------------------------------------------------------------------
# Round of 32 bracket structure
# ---------------------------------------------------------------------------

# Fixed runner-up vs runner-up matchups (and two group-winner vs runner-up)
# Format: (side_a_description, side_b_description)
FIXED_R32_MATCHUPS: list[tuple[str, str]] = [
    ("W-C",  "RU-F"),
    ("W-F",  "RU-C"),
    ("W-H",  "RU-J"),
    ("W-J",  "RU-H"),
    ("RU-A", "RU-B"),
    ("RU-E", "RU-I"),
    ("RU-K", "RU-L"),
    ("RU-D", "RU-G"),
]

# For the 8 bracket slots that feature a Group Winner vs a qualified 3rd-place
# team, FIFA specifies the possible groups the 3rd-place team can come from.
THIRD_PLACE_SLOTS: dict[str, list[str]] = {
    "W-E": ["A", "B", "C", "D", "F"],
    "W-I": ["C", "D", "F", "G", "H"],
    "W-A": ["C", "E", "F", "H", "I"],
    "W-L": ["E", "H", "I", "J", "K"],
    "W-G": ["A", "E", "H", "I", "J"],
    "W-D": ["B", "E", "F", "I", "J"],
    "W-B": ["E", "F", "G", "I", "J"],
    "W-K": ["D", "E", "I", "J", "L"],
}


# ---------------------------------------------------------------------------
# Elo Recency Compression
# ---------------------------------------------------------------------------

def compress_elo_levels(current_elo: dict[str, float]) -> dict[str, float]:
    """
    Build the Elo *level feature* dict by applying feature_engineering.compress_elo
    uniformly to every team (Finding 2 — train/serve parity).

    This is the inference counterpart of the compression now baked into
    feature_engineering.assemble_and_save. It is applied to ALL teams (not just
    the 48 qualified ones) so the transform is identical to training; the RAW
    Elo dict is kept separately for velocity and opponent-quality weighting,
    exactly as during feature engineering.
    """
    compressed = {team: compress_elo(elo) for team, elo in current_elo.items()}
    print(f"  Elo level feature compressed for {len(compressed)} teams "
          f"(elo×{0.75} + 1500×{0.25}; raw Elo retained for velocity/form weights)")
    return compressed


# ---------------------------------------------------------------------------
# Step 1b — Elo velocity lookup (24-month momentum derivative)
# ---------------------------------------------------------------------------

def build_elo_velocity_lookup(current_elo: dict[str, float]) -> dict[str, float]:
    """
    Compute 24-month Elo velocity for every team:
        velocity = current_elo - elo_at(SIM_DATE - 730 days)

    Runs the Elo computation on results.csv up to VELOCITY_CUTOFF (~June 2024)
    to establish the baseline rating, then subtracts from current_elo.
    Returns {team: elo_velocity_24m}.
    """
    print(f"Computing 24-month Elo velocity (baseline cutoff: {VELOCITY_CUTOFF.date()}) …")
    former_names_df = load_former_names(FORMER_NAMES_CSV)
    results_df      = load_results(former_names_df)
    results_past    = results_df[results_df["date"] <= VELOCITY_CUTOFF]

    elo_past:    dict[str, float] = {}
    match_count: dict[str, int]   = {}

    ELO_INIT      = 1500.0
    K_EARLY       = 40.0
    K_ESTABLISHED = 20.0
    K_THRESHOLD   = 30
    SHOOTOUT_KFRAC = 0.10

    def _tw(t: str) -> float:
        lower = str(t).lower()
        if "qualifier" in lower and "world cup" in lower: return 1.25
        if "world cup" in lower:                          return 1.50
        if any(k in lower for k in ("copa america", "africa cup", "african cup",
                                    "asian cup", "uefa euro", "gold cup",
                                    "confederations cup", "nations league")): return 1.00
        if "friendly" in lower:                           return 0.50
        return 1.00

    def _gd(gd: int) -> float:
        if gd <= 1: return 1.0
        if gd == 2: return 1.5
        if gd == 3: return 1.75
        return 1.75 + (gd - 3) / 8.0

    for row in results_past.itertuples(index=False):
        ta, tb = row.team_a, row.team_b
        if ta not in elo_past: elo_past[ta] = ELO_INIT;  match_count[ta] = 0
        if tb not in elo_past: elo_past[tb] = ELO_INIT;  match_count[tb] = 0
        ea, eb = elo_past[ta], elo_past[tb]
        ka = K_EARLY if match_count[ta] < K_THRESHOLD else K_ESTABLISHED
        kb = K_EARLY if match_count[tb] < K_THRESHOLD else K_ESTABLISHED
        k_eff = ((ka + kb) / 2.0) * _tw(row.tournament)
        exp_a = 1.0 / (1.0 + 10.0 ** ((eb - ea) / 400.0))
        if row.went_to_shootout:
            act_a, gd = 0.5, 0
        else:
            sa, sb = int(row.score_a), int(row.score_b)
            act_a = 1.0 if sa > sb else (0.5 if sa == sb else 0.0)
            gd = abs(sa - sb)
        delta = k_eff * _gd(gd) * (act_a - exp_a)
        elo_past[ta] = ea + delta
        elo_past[tb] = eb - delta
        if row.went_to_shootout and pd.notna(row.shootout_winner):
            ks = k_eff * SHOOTOUT_KFRAC
            sd = ks * ((1.0 if row.shootout_winner == ta else 0.0) - 0.5)
            elo_past[ta] += sd
            elo_past[tb] -= sd
        match_count[ta] += 1
        match_count[tb] += 1

    velocity: dict[str, float] = {}
    for team, curr in current_elo.items():
        past = elo_past.get(team, curr)   # if team didn't exist 24m ago → velocity 0
        velocity[team] = curr - past

    qualified = {_norm(t) for members in GROUPS.values() for t in members}
    print(f"  Velocity computed for {len(velocity)} teams; "
          f"qualified team range: "
          f"{min(velocity.get(t,0) for t in qualified if t in velocity):+.0f} to "
          f"{max(velocity.get(t,0) for t in qualified if t in velocity):+.0f} Elo pts")
    return velocity


# ---------------------------------------------------------------------------
# Step 1 — Pre-tournament rest lookup
# ---------------------------------------------------------------------------

def build_pre_tournament_rest_lookup() -> dict[str, pd.Timestamp]:
    """
    For every team, find the date of their most recent international match
    BEFORE WC_2026_START (June 12 2026) from results.csv.

    Used to seed the rest-days tracker so that MD1 opponent_rest_days_diff
    reflects each team's actual pre-tournament scheduling.

    Returns {canonical_team_name: last_match_date}.
    """
    print(f"Computing pre-tournament rest (last match before {WC_2026_START.date()}) …")
    former_names_df = load_former_names(FORMER_NAMES_CSV)
    results_df = load_results(former_names_df)
    pre = results_df[results_df["date"] < WC_2026_START]

    home = pre[["date", "team_a"]].rename(columns={"team_a": "team"})
    away = pre[["date", "team_b"]].rename(columns={"team_b": "team"})
    all_matches = pd.concat([home, away], ignore_index=True)

    last_dates: dict[str, pd.Timestamp] = (
        all_matches.sort_values("date")
        .groupby("team")["date"]
        .last()
        .to_dict()
    )

    qualified = {_norm(t) for members in GROUPS.values() for t in members}
    found = sum(1 for t in qualified if t in last_dates)
    print(f"  Pre-tournament rest lookup: {found}/{len(qualified)} qualified teams found")
    return last_dates


# ---------------------------------------------------------------------------
# Step 1b — Build current Elo ratings
# ---------------------------------------------------------------------------

def build_current_elo() -> dict[str, float]:
    """Run sequential Elo computation on all of results.csv → current_elo dict."""
    print("Computing Elo through results.csv …")
    former_names_df = load_former_names(FORMER_NAMES_CSV)
    results_df      = load_results(former_names_df)

    current_elo:  dict[str, float] = {}
    match_count:  dict[str, int]   = {}

    ELO_INIT      = 1500.0
    K_EARLY       = 40.0
    K_ESTABLISHED = 20.0
    K_THRESHOLD   = 30
    SHOOTOUT_KFRAC = 0.10

    def _tournament_weight(t: str) -> float:
        lower = str(t).lower()
        if "qualifier" in lower and "world cup" in lower:
            return 1.25
        if "world cup" in lower:
            return 1.50
        if any(k in lower for k in ("copa america", "africa cup", "african cup",
                                    "asian cup", "uefa euro", "gold cup",
                                    "confederations cup", "nations league")):
            return 1.00
        if "friendly" in lower:
            return 0.50
        return 1.00

    def _gd_mult(gd: int) -> float:
        if gd <= 1:   return 1.0
        if gd == 2:   return 1.5
        if gd == 3:   return 1.75
        return 1.75 + (gd - 3) / 8.0

    for row in results_df.itertuples(index=False):
        ta, tb = row.team_a, row.team_b
        if ta not in current_elo:
            current_elo[ta] = ELO_INIT;  match_count[ta] = 0
        if tb not in current_elo:
            current_elo[tb] = ELO_INIT;  match_count[tb] = 0

        elo_a, elo_b = current_elo[ta], current_elo[tb]
        ka = K_EARLY if match_count[ta] < K_THRESHOLD else K_ESTABLISHED
        kb = K_EARLY if match_count[tb] < K_THRESHOLD else K_ESTABLISHED
        k_eff = ((ka + kb) / 2.0) * _tournament_weight(row.tournament)
        expected_a = 1.0 / (1.0 + 10.0 ** ((elo_b - elo_a) / 400.0))

        if row.went_to_shootout:
            actual_a, gd = 0.5, 0
        else:
            sa, sb = int(row.score_a), int(row.score_b)
            actual_a = 1.0 if sa > sb else (0.5 if sa == sb else 0.0)
            gd = abs(sa - sb)

        delta = k_eff * _gd_mult(gd) * (actual_a - expected_a)
        current_elo[ta] = elo_a + delta
        current_elo[tb] = elo_b - delta

        if row.went_to_shootout and pd.notna(row.shootout_winner):
            k_shoot = k_eff * SHOOTOUT_KFRAC
            sd = k_shoot * ((1.0 if row.shootout_winner == ta else 0.0) - 0.5)
            current_elo[ta] += sd
            current_elo[tb] -= sd

        match_count[ta] += 1
        match_count[tb] += 1

    print(f"  {len(current_elo)} teams tracked; "
          f"latest match: {results_df['date'].max().date()}")
    return current_elo


# ---------------------------------------------------------------------------
# Step 2 — Latest form features per team
# ---------------------------------------------------------------------------

def build_form_lookup() -> dict[str, dict]:
    """Return {canonical_name → {form_scored, form_conceded, form_win_rate}}."""
    form = pd.read_csv(TEAMS_FORM_CSV, parse_dates=["match_date"])
    # Keep most-recent entry per team
    form = form.sort_values("match_date").groupby("team").last().reset_index()
    result: dict[str, dict] = {}
    for _, r in form.iterrows():
        result[r["team"]] = {
            "form_scored":    r["avg_goals_scored"],
            "form_conceded":  r["avg_goals_conceded"],
            "form_win_rate":  r["win_rate"],
        }
    # Also index by "Czech Republic" when "Czechia" exists (both present in form CSV)
    # The results.csv uses "Czech Republic", so current_elo uses that key.
    # Ensure lookups work for both.
    for alias, canonical in _NAME_MAP.items():
        if canonical not in result and alias in result:
            result[canonical] = result[alias]
    return result


# ---------------------------------------------------------------------------
# Step 2b — Modern form lookup (2020+ quality-weighted EWMA)
# ---------------------------------------------------------------------------

def build_modern_form_lookup() -> dict[str, dict]:
    """
    Compute quality-weighted modern form (2020+) for every team and
    return the most recent snapshot per team.
    Returns {canonical_name → {mf_scored_2020, mf_conceded_2020, mf_cleansheet_2020}}.
    """
    print("Computing 2020+ modern form features …")
    former_names_df  = load_former_names(FORMER_NAMES_CSV)
    results_df       = load_results(former_names_df)
    elo_history      = compute_elo_history(results_df)
    mf_df            = compute_modern_form_2020(results_df, elo_history)

    if mf_df.empty:
        return {}

    # Most recent snapshot per team
    latest = mf_df.sort_values("match_date").groupby("team").last().reset_index()
    result: dict[str, dict] = {}
    for _, row in latest.iterrows():
        result[row["team"]] = {
            "mf_scored_2020":    float(row["mf_scored_2020"]),
            "mf_conceded_2020":  float(row["mf_conceded_2020"]),
            "mf_cleansheet_2020": float(row["mf_cleansheet_2020"]),
        }
    # Mirror name-map aliases so both spellings resolve
    for alias, canonical in _NAME_MAP.items():
        if canonical not in result and alias in result:
            result[canonical] = result[alias]
    print(f"  Modern form lookup: {len(result)} teams")
    return result


# ---------------------------------------------------------------------------
# Step 2c — 2026 Squad Lookup
# ---------------------------------------------------------------------------

def build_squad_lookup() -> dict[str, dict]:
    """
    Load data/squad_player_features_2026.csv and return a per-team dict
    containing both the raw 2026 positional vectors and FIFA-scale squad
    quality values mapped to the model's existing avg_overall/attack/defense
    feature columns.

    Returns:
        {canonical_team_name: {
            attack_rating_2026, midfield_rating_2026, defense_rating_2026,
            log_squad_value_2026,
            # also pre-computed FIFA-scale versions for existing model features:
            avg_overall_2026, avg_attack_2026, avg_defense_2026,
            squad_size_2026,
        }}

    Scale for avg_overall/attack/defense: 62 + raw_rating * 0.27
    This maps the 0-100 scale onto the ~65–87 range used by the training
    data's FIFA video-game player aggregates (WC-2014 and WC-2018).
    """
    if not SQUAD_2026_CSV.exists():
        print("  WARNING: squad_player_features_2026.csv not found — "
              "squad features will remain NaN.")
        return {}

    df = pd.read_csv(SQUAD_2026_CSV)
    result: dict[str, dict] = {}
    for _, row in df.iterrows():
        atk = float(row["attack_rating_2026"])
        mid = float(row["midfield_rating_2026"])
        dfe = float(row["defense_rating_2026"])
        composite = (atk + mid + dfe) / 3.0
        # Map the 0–100 scale onto the FIFA ~65–87 overall scale the model trained
        # on, so the generic squad features match the historical backfill exactly.
        fifa_overall = round(62.0 + composite * 0.27, 2)
        fifa_attack  = round(62.0 + atk       * 0.27, 2)
        fifa_defense = round(62.0 + dfe       * 0.27, 2)
        result[row["team"]] = {
            # FIFA-scale mappings for the existing avg_* model features
            "avg_overall_2026": fifa_overall,
            "avg_attack_2026":  fifa_attack,
            "avg_defense_2026": fifa_defense,
            "squad_size_2026":  26,
            # Lean squad-profile features (same names/scale as training backfill)
            "attack_rating_squad":    fifa_attack,
            "defense_rating_squad":   fifa_defense,
            "squad_avg_age":          float(row["squad_avg_age_2026"]),   # REAL age
            "peak_age_factor":        float(row["peak_age_factor_2026"]),
            "midfield_control_squad": float(row["midfield_control_squad"]),  # Modern Midfield Control
        }
    # Mirror name-map aliases
    for alias, canonical in _NAME_MAP.items():
        if canonical not in result and alias in result:
            result[canonical] = result[alias]
    print(f"  Squad lookup: {len(result)} teams loaded from {SQUAD_2026_CSV.name}")
    return result


# ---------------------------------------------------------------------------
# Live Form Tracker — updates EWMA state after every simulated match
# ---------------------------------------------------------------------------

class LiveFormTracker:
    """
    Maintains running quality-weighted EWMA form state for every team.
    Initialized from the pre-tournament modern form snapshot, then updated
    after each simulated match so subsequent predictions see live momentum.

    Alpha = 2 / (span + 1) ≈ 0.077 — dampened span of 25 so a single
    high-scoring match doesn't wildly distort a team's baseline ability.
    """

    LIVE_EWM_SPAN: int   = 25
    ALPHA:         float = 2.0 / (25 + 1)   # ≈ 0.0769

    def __init__(
        self,
        base_lookup: dict[str, dict],
        current_elo: dict[str, float],
    ) -> None:
        # Deep-copy so we don't mutate the source lookup
        self._state: dict[str, dict[str, float]] = {
            team: dict(vals) for team, vals in base_lookup.items()
        }
        self._elo = current_elo

    def get(self, team: str) -> dict[str, float]:
        """Return current EWMA form snapshot for *team* (empty dict if unknown)."""
        return dict(self._state.get(team, {}))

    def update(
        self,
        team: str,
        goals_for: int,
        goals_against: int,
        opp_team: str,
    ) -> None:
        """
        Apply one EWMA step after a match result.
        Quality weight = clamp(opp_elo / 1600, 0.5, 2.0).
        Goals conceded are tracked raw (no quality adjustment).
        """
        opp_elo = self._elo.get(_norm(opp_team), DEFAULT_ELO)
        q_w     = min(max(opp_elo / 1600.0, 0.5), 2.0)
        gf_w    = goals_for * q_w
        cs_w    = float(goals_against == 0) * q_w

        if team not in self._state:
            self._state[team] = {
                "mf_scored_2020":     gf_w,
                "mf_conceded_2020":   float(goals_against),
                "mf_cleansheet_2020": cs_w,
            }
            return

        a = self.ALPHA
        s = self._state[team]
        s["mf_scored_2020"]     = a * gf_w         + (1.0 - a) * s["mf_scored_2020"]
        s["mf_conceded_2020"]   = a * goals_against + (1.0 - a) * s["mf_conceded_2020"]
        s["mf_cleansheet_2020"] = a * cs_w          + (1.0 - a) * s["mf_cleansheet_2020"]


# ---------------------------------------------------------------------------
# Step 3a — Build fixture feature rows (batch, static form)
# ---------------------------------------------------------------------------

def _xg_perf_proxy(mf: dict) -> float:
    """Compute per-team xG performance proxy from modern form dict (NaN-safe)."""
    s = mf.get("mf_scored_2020", np.nan)
    c = mf.get("mf_conceded_2020", np.nan)
    if np.isnan(s) or np.isnan(c):
        return np.nan
    return round(float(s) - float(c), 4)


def build_fixtures(
    current_elo: dict[str, float],
    form_lookup: dict[str, dict],
    modern_form_lookup: dict[str, dict] | None = None,
    squad_lookup: dict[str, dict] | None = None,
    elo_velocity: dict[str, float] | None = None,
    fan_tier_lookup: dict[str, int] | None = None,
    rest_lookup: dict[str, pd.Timestamp] | None = None,
) -> pd.DataFrame:
    """
    Generate one row per fixture for all 72 group-stage matches.
    Squad quality features populated from squad_lookup when available.
    modern_form_lookup: {team → {mf_scored_2020, mf_conceded_2020, mf_cleansheet_2020}}
    squad_lookup: {team → positional vectors + FIFA-scale averages}
    elo_velocity: {team → 24-month Elo velocity}
    fan_tier_lookup: {canonical_team → tier int (1/2/3)}
    """
    sq   = squad_lookup or {}
    vel  = elo_velocity or {}
    ft   = fan_tier_lookup or {}
    rest = rest_lookup or {}
    md1_date = _MATCHDAY_DATES[1]
    rows: list[dict] = []
    for group_id, members in GROUPS.items():
        # Round-robin: every pair plays once
        for team_a_raw, team_b_raw in combinations(members, 2):
            ta = _norm(team_a_raw)
            tb = _norm(team_b_raw)
            elo_a = current_elo.get(ta, DEFAULT_ELO)
            elo_b = current_elo.get(tb, DEFAULT_ELO)

            fa  = form_lookup.get(ta, {})
            fb  = form_lookup.get(tb, {})
            mfa = (modern_form_lookup or {}).get(ta, {})
            mfb = (modern_form_lookup or {}).get(tb, {})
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

            fs_a = fa.get("form_scored",   np.nan)
            fs_b = fb.get("form_scored",   np.nan)
            fc_a = fa.get("form_conceded", np.nan)
            fc_b = fb.get("form_conceded", np.nan)

            fan_tier_a = ft.get(ta, 1)
            fan_tier_b = ft.get(tb, 1)

            rows.append({
                "group":   group_id,
                "team_a_label": team_a_raw,
                "team_b_label": team_b_raw,
                "team_a_canon": ta,
                "team_b_canon": tb,
                # Elo features
                "team_a_elo":  elo_a,
                "team_b_elo":  elo_b,
                "elo_diff":    elo_a - elo_b,
                # Squad quality (populated from 2026 estimates)
                "team_a_squad_size":  sz_a,
                "team_b_squad_size":  sz_b,
                "team_a_avg_overall": ov_a,
                "team_b_avg_overall": ov_b,
                "overall_diff":       ov_a - ov_b if (not np.isnan(ov_a) and not np.isnan(ov_b)) else np.nan,
                "team_a_avg_attack":  at_a,
                "team_b_avg_attack":  at_b,
                "attack_diff":        at_a - at_b if (not np.isnan(at_a) and not np.isnan(at_b)) else np.nan,
                "team_a_avg_defense": df_a,
                "team_b_avg_defense": df_b,
                "defense_diff":       df_a - df_b if (not np.isnan(df_a) and not np.isnan(df_b)) else np.nan,
                # Rolling form features
                "team_a_form_scored":   fs_a,
                "team_b_form_scored":   fs_b,
                "team_a_form_conceded": fc_a,
                "team_b_form_conceded": fc_b,
                "team_a_form_win_rate": fa.get("form_win_rate", np.nan),
                "team_b_form_win_rate": fb.get("form_win_rate", np.nan),
                # Modern form (2020+ quality-weighted EWMA)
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
                # Elo velocity (24-month momentum)
                "team_a_elo_velocity_24m": vel.get(ta, np.nan),
                "team_b_elo_velocity_24m": vel.get(tb, np.nan),
                # Opponent-adjusted xG proxy
                "team_a_xg_proxy": fs_a - fc_b if (not np.isnan(fs_a) and not np.isnan(fc_b)) else np.nan,
                "team_b_xg_proxy": fs_b - fc_a if (not np.isnan(fs_b) and not np.isnan(fc_a)) else np.nan,
                # Fan attendance tiers (dynamic)
                "team_a_fan_tier":      fan_tier_a,
                "team_b_fan_tier":      fan_tier_b,
                "fan_tier_diff":        fan_tier_a - fan_tier_b,
                # xG performance proxy (modern form 2020+)
                "team_a_xg_perf_proxy": _xg_perf_proxy(mfa),
                "team_b_xg_perf_proxy": _xg_perf_proxy(mfb),
                # Availability rate (from AVAILABILITY_RATE_2026; default 1.0)
                "team_a_availability_rate": AVAILABILITY_RATE_2026.get(ta, 1.0),
                "team_b_availability_rate": AVAILABILITY_RATE_2026.get(tb, 1.0),
                # Match context
                "penalty_shootout": 0,
                # Scheduling rest inequality (pre-tournament rest only in batch mode)
                "opponent_rest_days_diff": _rest_diff(ta, tb, md1_date, rest),
                # Venue climate stress (group→city→stress)
                "venue_climate_stress": group_climate_stress_2026(group_id),
            })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Ensemble probability helpers
# ---------------------------------------------------------------------------

def elo_3way(elo_a: float, elo_b: float) -> tuple[float, float, float]:
    """
    Standard Elo 3-way probability model (same formula used in verify_calibration.py
    and blend_ensemble.py for train/serve parity).
    Uses compressed Elo values — consistent with the training feature representation.
    """
    e_a    = 1.0 / (1.0 + 10.0 ** ((elo_b - elo_a) / 400.0))
    p_draw = 0.30 * 2.0 * min(e_a, 1.0 - e_a)
    p_win  = e_a  * (1.0 - p_draw)
    p_loss = (1.0 - e_a) * (1.0 - p_draw)
    total  = p_win + p_draw + p_loss
    return p_win / total, p_draw / total, p_loss / total


def _score_from_blend(
    lambda_a: float,
    lambda_b: float,
    p_win:    float,
    p_draw:   float,
    p_loss:   float,
) -> tuple[int, int]:
    """
    Convert ensemble outcome probabilities + LightGBM Poisson lambdas into an
    integer scoreline.

    The blend probabilities decide WHO wins (or draws); the Poisson lambdas
    determine the goal magnitude so scorelines remain calibrated to historical
    scoring rates.

      p_draw is dominant  → 0–0 (low-scoring game) or 1–1 (high-scoring game)
      p_win  is dominant  → team_a wins; enforce goals_a > goals_b
      p_loss is dominant  → team_b wins; enforce goals_b > goals_a
    """
    outcome  = int(np.argmax([p_win, p_draw, p_loss]))   # 0=win, 1=draw, 2=loss
    goals_a  = max(0, round(lambda_a))
    goals_b  = max(0, round(lambda_b))

    if outcome == 1:   # draw
        avg_lambda = (lambda_a + lambda_b) / 2.0
        g = 1 if avg_lambda >= 1.0 else 0
        return g, g
    elif outcome == 0:   # team_a wins
        if goals_a <= goals_b:
            goals_b = max(0, goals_a - 1)
        return goals_a, goals_b
    else:   # team_b wins
        if goals_b <= goals_a:
            goals_a = max(0, goals_b - 1)
        return goals_a, goals_b


# ---------------------------------------------------------------------------
# Scoreline helper — deterministic expected-value with margin buffer
# (retained for reference; main pipeline now uses _score_from_blend)
# ---------------------------------------------------------------------------

def _score_from_lambdas(lambda_a: float, lambda_b: float) -> tuple[int, int]:
    """
    Translate raw Poisson expected goals into an integer scoreline.

    Decision logic (avoids both the rounding-collapse trap and unrealistic
    high-variance noise from pure Poisson sampling):

      |diff| < 0.25  →  Draw: 0-0 if both lambdas < 1.0, else 1-1
      diff  >=  0.25 →  Team A wins; round each lambda, then enforce A > B
      diff  <= -0.25 →  Team B wins; round each lambda, then enforce B > A
    """
    diff    = lambda_a - lambda_b
    goals_a = max(0, round(lambda_a))
    goals_b = max(0, round(lambda_b))

    if abs(diff) < 0.25:
        # Draw branch
        if lambda_a < 1.0 and lambda_b < 1.0:
            return 0, 0
        return 1, 1
    elif diff >= 0.25:
        # A should win — clamp B down if rounding produced a tie or B-win
        if goals_a <= goals_b:
            goals_b = max(0, goals_a - 1)
        return goals_a, goals_b
    else:
        # B should win — clamp A down if rounding produced a tie or A-win
        if goals_b <= goals_a:
            goals_a = max(0, goals_b - 1)
        return goals_a, goals_b


# ---------------------------------------------------------------------------
# Rest-days helper (used by both group stage and knockout stage)
# ---------------------------------------------------------------------------

def _rest_diff(
    ta: str,
    tb: str,
    match_date: pd.Timestamp,
    last_match_date: dict[str, pd.Timestamp],
    default_days: int = 21,
) -> float:
    """
    opponent_rest_days_diff = team_a_rest_days − team_b_rest_days.

    rest_days_X = (match_date − last_match_date[X]).days
    Falls back to default_days (21) when no prior match is recorded.
    Clipped to [−30, 30] to suppress extreme outliers.
    """
    def _days(team: str) -> float:
        last = last_match_date.get(team)
        if last is None:
            return float(default_days)
        return float((match_date - last).days)

    return float(np.clip(_days(ta) - _days(tb), -30, 30))


# ---------------------------------------------------------------------------
# Step 3b — Live group-stage simulation (matchday-by-matchday)
# ---------------------------------------------------------------------------

def simulate_group_stage_live(
    current_elo: dict[str, float],
    form_lookup: dict[str, dict],
    live_form: LiveFormTracker,
    model_a,
    model_b,
    squad_lookup: dict[str, dict] | None = None,
    elo_velocity: dict[str, float] | None = None,
    fan_tier_lookup: dict[str, int] | None = None,
    rest_lookup: dict[str, pd.Timestamp] | None = None,
) -> pd.DataFrame:
    """
    Simulate the group stage matchday-by-matchday.
    After each matchday, LiveFormTracker is updated so the next matchday
    reflects the accumulated in-tournament momentum.

    Matchday 1 → predict 24 matches → update form
    Matchday 2 → predict 24 matches with updated form → update form
    Matchday 3 → predict 24 matches with further-updated form

    Returns a DataFrame of all 72 matches with pred_a / pred_b columns.
    """
    sq  = squad_lookup or {}
    vel = elo_velocity or {}
    ft  = fan_tier_lookup or {}
    all_batches: list[pd.DataFrame] = []

    # Seed the last-match-date tracker from pre-tournament results
    last_match_date: dict[str, pd.Timestamp] = dict(rest_lookup or {})

    for md_idx, md_pairs in enumerate(MATCHDAY_SCHEDULE, start=1):
        md_date = _MATCHDAY_DATES.get(md_idx, SIM_DATE)
        md_rows: list[dict] = []

        for group_id, members in GROUPS.items():
            for (ia, ib) in md_pairs:
                team_a_raw = members[ia]
                team_b_raw = members[ib]
                ta  = _norm(team_a_raw)
                tb  = _norm(team_b_raw)
                elo_a = current_elo.get(ta, DEFAULT_ELO)
                elo_b = current_elo.get(tb, DEFAULT_ELO)
                fa  = form_lookup.get(ta, {})
                fb  = form_lookup.get(tb, {})
                mfa = live_form.get(ta)
                mfb = live_form.get(tb)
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

                fs_a = fa.get("form_scored",   np.nan)
                fs_b = fb.get("form_scored",   np.nan)
                fc_a = fa.get("form_conceded", np.nan)
                fc_b = fb.get("form_conceded", np.nan)

                fan_tier_a = ft.get(ta, 1)
                fan_tier_b = ft.get(tb, 1)

                md_rows.append({
                    "group":          group_id,
                    "matchday":       md_idx,
                    "team_a_label":   team_a_raw,
                    "team_b_label":   team_b_raw,
                    "team_a_canon":   ta,
                    "team_b_canon":   tb,
                    # Elo
                    "team_a_elo":     elo_a,
                    "team_b_elo":     elo_b,
                    "elo_diff":       elo_a - elo_b,
                    # Squad quality (populated from 2026 estimates)
                    "team_a_squad_size":  sz_a,
                    "team_b_squad_size":  sz_b,
                    "team_a_avg_overall": ov_a,
                    "team_b_avg_overall": ov_b,
                    "overall_diff":       ov_a - ov_b if (not np.isnan(ov_a) and not np.isnan(ov_b)) else np.nan,
                    "team_a_avg_attack":  at_a,
                    "team_b_avg_attack":  at_b,
                    "attack_diff":        at_a - at_b if (not np.isnan(at_a) and not np.isnan(at_b)) else np.nan,
                    "team_a_avg_defense": df_a,
                    "team_b_avg_defense": df_b,
                    "defense_diff":       df_a - df_b if (not np.isnan(df_a) and not np.isnan(df_b)) else np.nan,
                    # Rolling form
                    "team_a_form_scored":   fs_a,
                    "team_b_form_scored":   fs_b,
                    "team_a_form_conceded": fc_a,
                    "team_b_form_conceded": fc_b,
                    "team_a_form_win_rate": fa.get("form_win_rate", np.nan),
                    "team_b_form_win_rate": fb.get("form_win_rate", np.nan),
                    # Live modern form (updated after previous matchdays)
                    "team_a_mf_scored_2020":     mfa.get("mf_scored_2020",     np.nan),
                    "team_b_mf_scored_2020":     mfb.get("mf_scored_2020",     np.nan),
                    "team_a_mf_conceded_2020":   mfa.get("mf_conceded_2020",   np.nan),
                    "team_b_mf_conceded_2020":   mfb.get("mf_conceded_2020",   np.nan),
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
                    "team_a_fan_tier":      fan_tier_a,
                    "team_b_fan_tier":      fan_tier_b,
                    "fan_tier_diff":        fan_tier_a - fan_tier_b,
                    # xG performance proxy (live modern form 2020+)
                    "team_a_xg_perf_proxy": _xg_perf_proxy(mfa),
                    "team_b_xg_perf_proxy": _xg_perf_proxy(mfb),
                    # Availability rate
                    "team_a_availability_rate": AVAILABILITY_RATE_2026.get(ta, 1.0),
                    "team_b_availability_rate": AVAILABILITY_RATE_2026.get(tb, 1.0),
                    "penalty_shootout": 0,
                    # Scheduling rest inequality
                    "opponent_rest_days_diff": _rest_diff(ta, tb, md_date, last_match_date),
                    # Venue climate stress (group→city→stress lookup)
                    "venue_climate_stress": group_climate_stress_2026(group_id),
                })

        md_df = pd.DataFrame(md_rows)
        X     = md_df[FEATURE_COLS]
        lambda_a = np.clip(model_a.predict(X), 0.05, None)
        lambda_b = np.clip(model_b.predict(X), 0.05, None)

        # Ensemble blend: p_final = 0.30 * p_lgbm + 0.70 * p_elo
        lgbm_probs = np.array([
            poisson_3way(float(la), float(lb))
            for la, lb in zip(lambda_a, lambda_b)
        ])
        elo_probs = np.array([
            elo_3way(float(row["team_a_elo"]), float(row["team_b_elo"]))
            for _, row in md_df.iterrows()
        ])
        blend_probs = (1.0 - BLEND_ALPHA) * lgbm_probs + BLEND_ALPHA * elo_probs

        scores = [
            _score_from_blend(float(la), float(lb), float(p[0]), float(p[1]), float(p[2]))
            for la, lb, p in zip(lambda_a, lambda_b, blend_probs)
        ]
        # Explicit int() cast keeps the column dtype as int64 and prevents any
        # numpy scalar or float leaking through to standings aggregation or JSON.
        md_df["pred_a"] = [int(s[0]) for s in scores]
        md_df["pred_b"] = [int(s[1]) for s in scores]

        # Update live form and last-match-date tracker for all teams
        for _, r in md_df.iterrows():
            live_form.update(r["team_a_canon"], int(r["pred_a"]), int(r["pred_b"]), r["team_b_canon"])
            live_form.update(r["team_b_canon"], int(r["pred_b"]), int(r["pred_a"]), r["team_a_canon"])
            last_match_date[r["team_a_canon"]] = md_date
            last_match_date[r["team_b_canon"]] = md_date

        all_batches.append(md_df)
        print(f"  Matchday {md_idx}: {len(md_df)} matches simulated → live form + rest tracker updated.")

    return pd.concat(all_batches, ignore_index=True)


# ---------------------------------------------------------------------------
# Step 4 — Predict (batch mode, used when models are loaded externally)
# ---------------------------------------------------------------------------

def predict_scores(fixtures: pd.DataFrame) -> pd.DataFrame:
    """Load models and append pred_a / pred_b via the ensemble blend."""
    model_a = joblib.load(MODELS_DIR / "lgbm_team_a.pkl")
    model_b = joblib.load(MODELS_DIR / "lgbm_team_b.pkl")

    X        = fixtures[FEATURE_COLS]
    lambda_a = np.clip(model_a.predict(X), 0.05, None)
    lambda_b = np.clip(model_b.predict(X), 0.05, None)

    lgbm_probs = np.array([
        poisson_3way(float(la), float(lb))
        for la, lb in zip(lambda_a, lambda_b)
    ])
    elo_probs = np.array([
        elo_3way(float(row["team_a_elo"]), float(row["team_b_elo"]))
        for _, row in fixtures.iterrows()
    ])
    blend_probs = (1.0 - BLEND_ALPHA) * lgbm_probs + BLEND_ALPHA * elo_probs

    fixtures = fixtures.copy()
    scores = [
        _score_from_blend(float(la), float(lb), float(p[0]), float(p[1]), float(p[2]))
        for la, lb, p in zip(lambda_a, lambda_b, blend_probs)
    ]
    fixtures["pred_a"] = [s[0] for s in scores]
    fixtures["pred_b"] = [s[1] for s in scores]
    return fixtures


# ---------------------------------------------------------------------------
# Step 5 — Compute group standings
# ---------------------------------------------------------------------------

def compute_standings(fixtures: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """
    For each group, aggregate points / GD / GF from predicted results.
    Returns {group_id → standings DataFrame} sorted by (pts, gd, gf) desc.
    """
    standings: dict[str, dict[str, dict]] = {}

    for _, row in fixtures.iterrows():
        grp = row["group"]
        ta, tb = row["team_a_label"], row["team_b_label"]
        pa, pb = int(row["pred_a"]), int(row["pred_b"])

        for team, scored, conceded in [(ta, pa, pb), (tb, pb, pa)]:
            if grp not in standings:
                standings[grp] = {}
            if team not in standings[grp]:
                standings[grp][team] = {"P": 0, "W": 0, "D": 0, "L": 0,
                                        "GF": 0, "GA": 0, "GD": 0, "Pts": 0}
            s = standings[grp][team]
            s["P"]  += 1
            s["GF"] += scored
            s["GA"] += conceded
            s["GD"]  = s["GF"] - s["GA"]
            if scored > conceded:
                s["W"] += 1;  s["Pts"] += 3
            elif scored == conceded:
                s["D"] += 1;  s["Pts"] += 1
            else:
                s["L"] += 1

    result: dict[str, pd.DataFrame] = {}
    for grp, teams in standings.items():
        df = pd.DataFrame.from_dict(teams, orient="index")
        df.index.name = "Team"
        df = df.reset_index()
        df = df.sort_values(["Pts", "GD", "GF"], ascending=False).reset_index(drop=True)
        df.index += 1   # 1-based rank
        result[grp] = df
    return result


# ---------------------------------------------------------------------------
# Step 6 — Third-place ranking & Round of 32 bracket
# ---------------------------------------------------------------------------

def rank_third_place(standings: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """
    Collect the 3rd-placed team from every group, rank by FIFA tiebreakers
    (Pts DESC → GD DESC → GF DESC), and return a DataFrame with all 12 teams.
    The top 8 rows advance to the Round of 32.
    """
    thirds: list[dict] = []
    for group_id in sorted(standings.keys()):
        tbl = standings[group_id]
        row = tbl.iloc[2]   # 0-based index 2 = 1-based position 3
        thirds.append({
            "Group": group_id,
            "Team":  row["Team"],
            "P":     row["P"],
            "W":     row["W"],
            "D":     row["D"],
            "L":     row["L"],
            "GF":    row["GF"],
            "GA":    row["GA"],
            "GD":    row["GD"],
            "Pts":   row["Pts"],
        })
    df = (
        pd.DataFrame(thirds)
        .sort_values(["Pts", "GD", "GF"], ascending=False)
        .reset_index(drop=True)
    )
    df.index += 1   # 1-based rank
    return df


def assign_third_place(
    qualifying_thirds: pd.DataFrame,
) -> dict[str, dict]:
    """
    Bipartite-match the 8 qualifying 3rd-place teams to the 8 bracket slots.
    Uses backtracking; always finds a valid assignment given the FIFA template.
    Returns {slot_label → row_dict}.
    """
    slots          = list(THIRD_PLACE_SLOTS.keys())
    group_to_row   = {row["Group"]: row for _, row in qualifying_thirds.iterrows()}
    valid_groups   = set(group_to_row.keys())

    assignment: dict[str, dict] = {}
    used:       set[str]        = set()

    def backtrack(slot_idx: int) -> bool:
        if slot_idx == len(slots):
            return True
        slot = slots[slot_idx]
        for g in THIRD_PLACE_SLOTS[slot]:
            if g in valid_groups and g not in used:
                assignment[slot] = group_to_row[g]
                used.add(g)
                if backtrack(slot_idx + 1):
                    return True
                used.discard(g)
                del assignment[slot]
        return False

    if not backtrack(0):
        # Fallback: assign greedily in order (should not happen with real FIFA groups)
        remaining = list(valid_groups - used)
        for slot in slots:
            if slot not in assignment and remaining:
                assignment[slot] = group_to_row[remaining.pop(0)]

    return assignment


def build_round_of_32(
    standings: dict[str, pd.DataFrame],
    third_place_df: pd.DataFrame,
) -> list[dict]:
    """
    Construct the 16 Round of 32 matchups.
    Returns a list of dicts: {match_no, side_a_desc, side_a_team,
                               side_b_desc, side_b_team}.
    """
    # Helpers to pull winner / runner-up from standings
    def winner(g: str) -> str:
        return standings[g].iloc[0]["Team"]

    def runner_up(g: str) -> str:
        return standings[g].iloc[1]["Team"]

    # Top 8 third-place teams
    top8_thirds = third_place_df.iloc[:8]   # ranks 1–8 (0-based 0–7)
    slot_assignment = assign_third_place(top8_thirds)

    matchups: list[dict] = []
    match_no = 1

    # ── Fixed matchups ──────────────────────────────────────────────────────
    for side_a_desc, side_b_desc in FIXED_R32_MATCHUPS:
        def resolve(desc: str) -> str:
            if desc.startswith("W-"):
                return winner(desc[2:])
            if desc.startswith("RU-"):
                return runner_up(desc[3:])
            return desc

        matchups.append({
            "match_no":    match_no,
            "side_a_desc": side_a_desc,
            "side_a_team": resolve(side_a_desc),
            "side_b_desc": side_b_desc,
            "side_b_team": resolve(side_b_desc),
        })
        match_no += 1

    # ── Group Winner vs 3rd-place matchups ──────────────────────────────────
    for slot_label, valid_groups in THIRD_PLACE_SLOTS.items():
        third_row   = slot_assignment.get(slot_label, {})
        third_team  = third_row.get("Team",  "TBD")
        third_group = third_row.get("Group", "?")
        group_winner_label = slot_label[2:]  # "W-E" → "E"

        matchups.append({
            "match_no":    match_no,
            "side_a_desc": slot_label,
            "side_a_team": winner(group_winner_label),
            "side_b_desc": f"3rd-{third_group}",
            "side_b_team": third_team,
        })
        match_no += 1

    return matchups


# ---------------------------------------------------------------------------
# Group stage JSON serialisation (for visualiser)
# ---------------------------------------------------------------------------

def _serialize_group_stage(
    fixtures: pd.DataFrame,
    standings: dict[str, pd.DataFrame],
    third_place_df: pd.DataFrame,
) -> dict:
    """Convert group stage results to a JSON-serialisable dict."""
    qualifying_thirds = sorted(
        third_place_df.iloc[:8]["Group"].tolist()
    )
    groups_data: dict = {}
    for gid in sorted(GROUPS.keys()):
        gf = fixtures[fixtures["group"] == gid]
        st = standings[gid]
        groups_data[gid] = {
            "fixtures": [
                {
                    "team_a": r["team_a_label"],
                    "team_b": r["team_b_label"],
                    "pred_a": int(r["pred_a"]),
                    "pred_b": int(r["pred_b"]),
                }
                for _, r in gf.iterrows()
            ],
            "standings": [
                {
                    "pos":  int(pos),
                    "team": row["Team"],
                    "P":    int(row["P"]),
                    "W":    int(row["W"]),
                    "D":    int(row["D"]),
                    "L":    int(row["L"]),
                    "GF":   int(row["GF"]),
                    "GA":   int(row["GA"]),
                    "GD":   int(row["GD"]),
                    "Pts":  int(row["Pts"]),
                }
                for pos, row in st.iterrows()
            ],
        }
    return {"groups": groups_data, "qualifying_thirds": qualifying_thirds}


# ---------------------------------------------------------------------------
# Step 7 — Markdown report
# ---------------------------------------------------------------------------

def _elo_str(team_raw: str, current_elo: dict[str, float]) -> str:
    canon = _norm(team_raw)
    elo = current_elo.get(canon, DEFAULT_ELO)
    return f"{elo:.0f}"


def generate_markdown(
    fixtures: pd.DataFrame,
    standings: dict[str, pd.DataFrame],
    current_elo: dict[str, float],
    third_place_df: pd.DataFrame,
    round_of_32: list[dict],
) -> str:
    lines: list[str] = []

    lines += [
        "# 2026 FIFA World Cup — Group Stage Simulation",
        "",
        "> **Model:** Ensemble blend — 30% LightGBM Poisson + 70% Elo-formula (α=0.70, CV-validated)  ",
        "> **Elo ratings:** Recomputed through June 10 2026 (all pre-tournament results)  ",
        "> **Form features:** 5-match rolling averages (latest available per team)  ",
        "> **Squad quality:** Not available for 2026 → NaN (model handles gracefully)  ",
        "",
        "---",
        "",
    ]

    for group_id in sorted(GROUPS.keys()):
        members = GROUPS[group_id]
        group_fixtures = fixtures[fixtures["group"] == group_id].reset_index(drop=True)
        group_standings = standings[group_id]

        # ── Group header ────────────────────────────────────────────────
        lines += [
            f"## Group {group_id}",
            "",
            "**Teams & current Elo:**",
            "",
        ]
        for m in members:
            canon = _norm(m)
            elo = current_elo.get(canon, DEFAULT_ELO)
            lines.append(f"- {m} *(Elo {elo:.0f})*")
        lines.append("")

        # ── Match predictions ────────────────────────────────────────────
        lines += ["**Predicted Scores:**", ""]
        lines += ["| Match | Score |",
                  "|-------|-------|"]
        for _, r in group_fixtures.iterrows():
            lines.append(
                f"| {r['team_a_label']} vs {r['team_b_label']} "
                f"| **{r['pred_a']} – {r['pred_b']}** |"
            )
        lines.append("")

        # ── Standings table ──────────────────────────────────────────────
        lines += ["**Final Standings:**", ""]
        lines += ["| Pos | Team | P | W | D | L | GF | GA | GD | Pts |",
                  "|-----|------|---|---|---|---|----|----|-----|-----|"]
        for pos, row in group_standings.iterrows():
            bold_open  = "**" if pos <= 2 else ""
            bold_close = "**" if pos <= 2 else ""
            lines.append(
                f"| {bold_open}{pos}{bold_close} "
                f"| {bold_open}{row['Team']}{bold_close} "
                f"| {row['P']} | {row['W']} | {row['D']} | {row['L']} "
                f"| {row['GF']} | {row['GA']} | {row['GD']:+d} "
                f"| {bold_open}{row['Pts']}{bold_close} |"
            )
        lines.append("")

    # ── Round of 32 qualifiers (top 2 per group) ────────────────────────────
    lines += [
        "---",
        "",
        "## Round of 32 — Group Qualifiers",
        "",
        "The top **2 teams from each group** advance automatically:",
        "",
    ]
    for group_id in sorted(GROUPS.keys()):
        tbl = standings[group_id]
        q1 = tbl.iloc[0]["Team"];  pts1 = tbl.iloc[0]["Pts"]
        q2 = tbl.iloc[1]["Team"];  pts2 = tbl.iloc[1]["Pts"]
        lines.append(
            f"- **Group {group_id}:** **{q1}** ({pts1} pts)  &  **{q2}** ({pts2} pts)"
        )
    lines.append("")

    # ── Third-place standings matrix ─────────────────────────────────────────
    lines += [
        "---",
        "",
        "## Third-Place Standings Matrix",
        "",
        "All 12 third-placed teams ranked by FIFA tiebreakers "
        "(Pts → GD → GF). The top **8** advance; bottom 4 are eliminated.",
        "",
        "| Rank | Group | Team | P | W | D | L | GF | GA | GD | Pts | Status |",
        "|------|-------|------|---|---|---|---|----|----|-----|-----|--------|",
    ]
    for rank, row in third_place_df.iterrows():
        status = "**ADVANCE**" if rank <= 8 else "Eliminated"
        lines.append(
            f"| {rank} | {row['Group']} | {row['Team']} "
            f"| {row['P']} | {row['W']} | {row['D']} | {row['L']} "
            f"| {row['GF']} | {row['GA']} | {row['GD']:+d} "
            f"| {row['Pts']} | {status} |"
        )
    lines.append("")

    # ── Round of 32 bracket ───────────────────────────────────────────────────
    lines += [
        "---",
        "",
        "## Round of 32 — Full Bracket",
        "",
        "| Match | Side A | vs | Side B |",
        "|-------|--------|:--:|--------|",
    ]
    for m in round_of_32:
        lines.append(
            f"| R32-{m['match_no']:02d} "
            f"| **{m['side_a_team']}** *(_{m['side_a_desc']}_)* "
            f"| vs "
            f"| **{m['side_b_team']}** *(_{m['side_b_desc']}_)* |"
        )
    lines.append("")

    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main() -> None:
    print("\n=== 2026 World Cup Group Stage Simulator ===\n")

    # 1. Current Elo — keep the RAW ratings for velocity & form-weighting, and a
    #    compressed copy for the Elo level feature (parity with training; Finding 2).
    current_elo_raw = build_current_elo()

    # 1b. 24-month Elo velocity (momentum derivative) — computed on RAW Elo
    elo_velocity = build_elo_velocity_lookup(current_elo_raw)

    # 1c. Compressed Elo level feature (what the model consumes)
    current_elo = compress_elo_levels(current_elo_raw)

    # 2. Form features
    print("Loading form features …")
    form_lookup = build_form_lookup()

    # 2b. Modern form (2020+ quality-weighted EWMA)
    modern_form_lookup = build_modern_form_lookup()

    # 2c. Squad player feature vectors for 2026
    print("Loading 2026 squad features …")
    squad_lookup = build_squad_lookup()

    # 2d. Pre-tournament rest lookup (for opponent_rest_days_diff at MD1)
    rest_lookup = build_pre_tournament_rest_lookup()

    # 2e. Load Poisson models (needed for live simulation)
    print("Loading Poisson models …")
    model_a = joblib.load(MODELS_DIR / "lgbm_team_a.pkl")
    model_b = joblib.load(MODELS_DIR / "lgbm_team_b.pkl")

    # 2f. Initialise live form tracker from pre-tournament state.
    #     Uses RAW Elo for opponent-quality weighting (matches training's modern form).
    live_form = LiveFormTracker(modern_form_lookup, current_elo_raw)

    # 2g. Build fan tier lookup using RAW Elo (pre-compression) for threshold check.
    print("Building fan tier lookup for 2026 qualified teams …")
    fan_tier_lookup: dict[str, int] = {
        _norm(t): assign_fan_tier(_norm(t), "WC-2026", current_elo_raw.get(_norm(t), DEFAULT_ELO))
        for members in GROUPS.values()
        for t in members
    }
    tier3 = [t for t, tier in fan_tier_lookup.items() if tier == 3]
    tier2 = [t for t, tier in fan_tier_lookup.items() if tier == 2]
    print(f"  Tier-3 (hosts):  {sorted(tier3)}")
    print(f"  Tier-2 (elite):  {sorted(tier2)}")

    # 3. Simulate group stage matchday-by-matchday (live momentum)
    print("\nSimulating group stage with live momentum …")
    fixtures = simulate_group_stage_live(
        current_elo, form_lookup, live_form, model_a, model_b,
        squad_lookup=squad_lookup,
        elo_velocity=elo_velocity,
        fan_tier_lookup=fan_tier_lookup,
        rest_lookup=rest_lookup,
    )

    # 4. Standings
    print("Computing group standings …")
    standings = compute_standings(fixtures)

    # 5. Third-place ranking & Round of 32 bracket
    print("Ranking third-place teams …")
    third_place_df = rank_third_place(standings)
    round_of_32    = build_round_of_32(standings, third_place_df)

    # 6. Save group stage results for visualiser
    VISUALS_DIR.mkdir(exist_ok=True)
    gs_json_path = VISUALS_DIR / "group_stage_results.json"
    gs_data = _serialize_group_stage(fixtures, standings, third_place_df)
    with open(gs_json_path, "w", encoding="utf-8") as f:
        json.dump(gs_data, f, indent=2)
    print(f"Group stage data saved → {gs_json_path}")

    # 7. Markdown report
    print("Generating Markdown report …")
    REPORTS_DIR.mkdir(exist_ok=True)
    report_path = REPORTS_DIR / "wc2026_group_stage.md"
    md = generate_markdown(fixtures, standings, current_elo, third_place_df, round_of_32)
    report_path.write_text(md, encoding="utf-8")
    print(f"\nReport saved → {report_path}")

    # ── Group stage summary ──────────────────────────────────────────────────
    print("\n" + "=" * 65)
    print("  2026 WORLD CUP GROUP STAGE — SIMULATED RESULTS")
    print("=" * 65)

    for group_id in sorted(GROUPS.keys()):
        group_fixtures  = fixtures[fixtures["group"] == group_id]
        group_standings = standings[group_id]
        print(f"\n{'─'*65}")
        print(f"  GROUP {group_id}")
        print(f"{'─'*65}")
        for _, r in group_fixtures.iterrows():
            print(f"  {r['team_a_label']:<26} {r['pred_a']} – {r['pred_b']:<2} {r['team_b_label']}")
        print()
        print(f"  {'Pos':<4} {'Team':<26} {'P':>2} {'W':>2} {'D':>2} {'L':>2} "
              f"{'GF':>3} {'GA':>3} {'GD':>4} {'Pts':>4}")
        print(f"  {'─'*4} {'─'*26} {'─':>2} {'─':>2} {'─':>2} {'─':>2} "
              f"{'─':>3} {'─':>3} {'─':>4} {'─':>4}")
        for pos, row in group_standings.iterrows():
            if pos <= 2:
                marker = "✓"
            elif pos == 3 and third_place_df[third_place_df["Team"] == row["Team"]].index[0] <= 8:
                marker = "3"   # qualified as best 3rd
            else:
                marker = " "
            print(f"  {pos:<4} {row['Team']:<26} {row['P']:>2} {row['W']:>2} "
                  f"{row['D']:>2} {row['L']:>2} {row['GF']:>3} {row['GA']:>3} "
                  f"{row['GD']:>+4} {row['Pts']:>4}  {marker}")

    # ── Third-place standings matrix ─────────────────────────────────────────
    print(f"\n{'═'*65}")
    print("  THIRD-PLACE STANDINGS MATRIX")
    print(f"{'═'*65}")
    print(f"  {'Rank':<5} {'Grp':<5} {'Team':<26} {'Pts':>4} {'GD':>5} {'GF':>4}  Status")
    print(f"  {'─'*5} {'─'*5} {'─'*26} {'─':>4} {'─':>5} {'─':>4}  {'─'*9}")
    for rank, row in third_place_df.iterrows():
        status = "ADVANCE" if rank <= 8 else "OUT"
        sep    = "  ───────────────────────────────────────────────────" if rank == 8 else ""
        print(f"  {rank:<5} {row['Group']:<5} {row['Team']:<26} "
              f"{row['Pts']:>4} {row['GD']:>+5} {row['GF']:>4}  {status}")
        if sep:
            print(sep)

    # ── Round of 32 bracket ───────────────────────────────────────────────────
    print(f"\n{'═'*65}")
    print("  ROUND OF 32 — FULL BRACKET")
    print(f"{'═'*65}")
    for m in round_of_32:
        print(f"  R32-{m['match_no']:02d}  {m['side_a_team']:<26} vs  {m['side_b_team']}")

    print(f"\n{'═'*65}\n")


if __name__ == "__main__":
    main()
