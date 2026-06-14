"""
Feature Engineering Pipeline — World Cup Score Prediction
==========================================================
Computes historical Elo ratings sequentially for all national teams,
then merges with World Cup group-stage data to produce:

    processed_training_data.csv

Each row = one WC group-stage match, with pre-match features and
exact-score targets (team_a_score, team_b_score).

Usage:
    python src/feature_engineering.py
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

# ──────────────────────────────────────────────────────────────────────────────
# Paths
# ──────────────────────────────────────────────────────────────────────────────

BASE_DIR = Path(__file__).resolve().parent.parent

RESULTS_CSV      = BASE_DIR / "International_football results" / "results.csv"
SHOOTOUTS_CSV    = BASE_DIR / "International_football results" / "shootouts.csv"
FORMER_NAMES_CSV = BASE_DIR / "International_football results" / "former_names.csv"
MATCHES_CSV      = BASE_DIR / "Comprehensive Database on the World Cup" / "matches.csv"
SQUADS_CSV       = BASE_DIR / "Comprehensive Database on the World Cup" / "squads.csv"
PLAYERS_CSV      = BASE_DIR / "Comprehensive Database on the World Cup" / "players.csv"
TEAMS_FORM_CSV   = BASE_DIR / "International Football Match_Features" / "teams_form.csv"
PLAYER_AGG_CSV   = BASE_DIR / "International Football Match_Features" / "player_aggregates.csv"
SQUAD_2026_CSV   = BASE_DIR / "data" / "squad_player_features_2026.csv"
OUTPUT_CSV       = BASE_DIR / "processed_training_data.csv"

# ──────────────────────────────────────────────────────────────────────────────
# Elo Configuration
# ──────────────────────────────────────────────────────────────────────────────

ELO_INIT       = 1500.0
K_EARLY        = 40.0   # first K_THRESHOLD matches for a team
K_ESTABLISHED  = 20.0
K_THRESHOLD    = 30     # matches played before team is "established"
SHOOTOUT_KFRAC = 0.10   # fraction of effective K used for shootout bonus

# ── Elo recency compression (Finding 2 — train/serve parity) ──────────────────
# Applied to the Elo *level feature* (team_a_elo / team_b_elo / elo_diff) in BOTH
# training (here) and inference (simulators import compress_elo). The raw running
# Elo state used to *update* ratings and to compute velocity / opponent-quality
# weights is left untouched — only the recorded feature is compressed.
# NOTE: this is a monotone linear transform, so for gradient-boosted trees it does
# not change which splits are reachable; its sole purpose is to keep the training
# feature distribution identical to what the 2026 simulators feed at inference.
ELO_COMPRESS_W      = 0.75     # weight on the team's own rating
ELO_COMPRESS_ANCHOR = 1500.0   # global anchor the rating is pulled toward


def compress_elo(elo: float) -> float:
    """Soft recency compression: elo*0.75 + 1500*0.25 (NaN-safe)."""
    return elo * ELO_COMPRESS_W + ELO_COMPRESS_ANCHOR * (1.0 - ELO_COMPRESS_W)


def assign_fan_tier(team: str, tournament_id: str, raw_elo: float) -> int:
    """
    Dynamically classify a team's crowd-pressure tier for a given tournament.

    Tier 3 — Absolute Host: team is the host nation of this specific tournament.
    Tier 2 — Global Draw:   historical WC winner OR pre-compression Elo ≥ 1850.
    Tier 1 — Standard:      all remaining qualified teams.

    raw_elo must be the uncompressed Elo (before compress_elo is applied) so that
    the 1850 threshold is comparable across training history and 2026 inference.
    Only considers actually-qualified nations via the caller's team list — the
    Elo guard naturally excludes unqualified nations (e.g. Italy in 2026) because
    their Elo is never in the fixture lookup.
    """
    if team in WC_HOST_MAP.get(tournament_id, set()):
        return 3
    if team in WC_WINNERS or raw_elo >= ELO_TIER2_THRESHOLD:
        return 2
    return 1


def _peak_age_factor(age: float) -> float:
    """
    Piecewise-linear squad-age efficiency curve (canonical definition; also
    imported by initialize_squad_features.py so training and the 2026 squad
    file share one implementation).

    Peak physical window 24–27 → 1.0; mild penalty below 24; gradual decline
    27–28; accelerated decline above 28. Continuous at every breakpoint.
    """
    if age < 24.0:
        return round(1.0 - 0.02 * (24.0 - age), 4)
    elif age <= 27.0:
        return 1.0
    elif age <= 28.0:
        return round(1.0 - 0.03 * (age - 27.0), 4)
    else:
        return round(0.97 - 0.06 * (age - 28.0), 4)


# Midfield-control modulation by squad shape:
#   control = passing/dribbling composite × (MID_SHARE_BASE + MID_SHARE_SLOPE × midfield_share)
# A representative midfield share (~0.30 of a 26-man squad) is used at 2026
# inference where per-position roster data is unavailable.
MID_SHARE_BASE   = 0.85
MID_SHARE_SLOPE  = 0.30
MID_SHARE_DEFAULT = 0.30

# Tournament type → K weight multiplier (case-insensitive substring matching)
_TOURNAMENT_RULES: list[tuple[str, float]] = [
    ("world cup qualifier",          1.25),
    ("world cup",                    1.50),   # must come after "qualifier" check
    ("copa america",                 1.00),
    ("africa cup",                   1.00),
    ("african cup",                  1.00),
    ("asian cup",                    1.00),
    ("uefa euro",                    1.00),
    ("gold cup",                     1.00),
    ("confederations cup",           1.00),
    ("nations league",               1.00),
    ("friendly",                     0.50),
]

# FIFA game version to use for each World Cup year
# (released in September before the summer WC)
FIFA_VERSION_MAP: dict[int, int] = {
    2014: 15,
    2018: 18,
    2022: 23,
}

# ── Modern form (2020+) configuration ────────────────────────────────────────
MODERN_FORM_CUTOFF   = pd.Timestamp("2020-01-01")
MODERN_FORM_EWM_SPAN = 10   # EWMA span ≈ weighted average of last 10 matches

# ── Historical venue climate stress per World Cup tournament ──────────────────
# Scale: 0=cool  1=warm-moderate  2=hot-humid  3=extreme heat+humidity
# Sourced from host-city June–July WBGT / historical temperature records.
TOURNAMENT_CLIMATE_STRESS: dict[str, int] = {
    "WC-1930": 1,   # Uruguay, winter
    "WC-1934": 1,   # Italy, spring
    "WC-1938": 1,   # France, spring
    "WC-1950": 1,   # Brazil, June–July (winter; mild in most venues)
    "WC-1954": 1,   # Switzerland
    "WC-1958": 1,   # Sweden
    "WC-1962": 1,   # Chile, autumn
    "WC-1966": 1,   # England
    "WC-1970": 2,   # Mexico — summer heat + 2 240 m altitude stress
    "WC-1974": 1,   # West Germany
    "WC-1978": 1,   # Argentina, autumn
    "WC-1982": 1,   # Spain
    "WC-1986": 2,   # Mexico — repeat summer heat + altitude
    "WC-1990": 1,   # Italy
    "WC-1994": 2,   # USA — July heat across Dallas, NY, LA
    "WC-1998": 1,   # France
    "WC-2002": 2,   # Korea/Japan — East Asian summer heat + humidity
    "WC-2006": 1,   # Germany
    "WC-2010": 1,   # South Africa — austral winter, mild
    "WC-2014": 2,   # Brazil — tropical venues (Manaus, Recife, Cuiabá)
    "WC-2018": 1,   # Russia
    "WC-2022": 3,   # Qatar — extreme ambient heat even in Nov/Dec
}

# ── Fan Attendance Tier configuration ─────────────────────────────────────────
# Tier 3: host nation of the specific tournament (absolute home advantage)
# Tier 2: historical WC winner OR pre-compression Elo ≥ 1850 (elite global draw)
# Tier 1: all remaining qualified teams
ELO_TIER2_THRESHOLD: float = 1850.0

WC_HOST_MAP: dict[str, set] = {
    "WC-1930": {"Uruguay"},
    "WC-1934": {"Italy"},
    "WC-1938": {"France"},
    "WC-1950": {"Brazil"},
    "WC-1954": {"Switzerland"},
    "WC-1958": {"Sweden"},
    "WC-1962": {"Chile"},
    "WC-1966": {"England"},
    "WC-1970": {"Mexico"},
    "WC-1974": {"Germany"},
    "WC-1978": {"Argentina"},
    "WC-1982": {"Spain"},
    "WC-1986": {"Mexico"},
    "WC-1990": {"Italy"},
    "WC-1994": {"United States"},
    "WC-1998": {"France"},
    "WC-2002": {"South Korea", "Japan"},
    "WC-2006": {"Germany"},
    "WC-2010": {"South Africa"},
    "WC-2014": {"Brazil"},
    "WC-2018": {"Russia"},
    "WC-2022": {"Qatar"},
    "WC-2026": {"United States", "Mexico", "Canada"},
}

WC_WINNERS: frozenset = frozenset({
    "Uruguay", "Italy", "Germany", "Brazil", "England",
    "Argentina", "France", "Spain",
})

# Availability rate per 2026 squad — defaults to 1.0 (full squad); adjust for
# injury shocks before simulation without changing the feature vector structure.
AVAILABILITY_RATE_2026: dict[str, float] = {
    "Mexico": 1.0,         "South Africa": 1.0,  "South Korea": 1.0,  "Czech Republic": 1.0,
    "Canada": 1.0,         "Bosnia and Herzegovina": 1.0, "Qatar": 1.0, "Switzerland": 1.0,
    "Brazil": 1.0,         "Morocco": 1.0,        "Haiti": 1.0,        "Scotland": 1.0,
    "United States": 1.0,  "Paraguay": 1.0,       "Australia": 1.0,    "Turkey": 1.0,
    "Germany": 1.0,        "Curaçao": 1.0,        "Ivory Coast": 1.0,  "Ecuador": 1.0,
    "Netherlands": 1.0,    "Japan": 1.0,           "Sweden": 1.0,       "Tunisia": 1.0,
    "Belgium": 1.0,        "Egypt": 1.0,           "Iran": 1.0,         "New Zealand": 1.0,
    "Spain": 1.0,          "Cape Verde": 1.0,      "Saudi Arabia": 1.0, "Uruguay": 1.0,
    "France": 1.0,         "Senegal": 1.0,         "Iraq": 1.0,         "Norway": 1.0,
    "Argentina": 1.0,      "Algeria": 1.0,         "Austria": 1.0,      "Jordan": 1.0,
    "Portugal": 1.0,       "DR Congo": 1.0,        "Uzbekistan": 1.0,   "Colombia": 1.0,
    "England": 1.0,        "Croatia": 1.0,         "Ghana": 1.0,        "Panama": 1.0,
}

# WC 2022 group assignments (canonical team names from results.csv)
# Used to supplement matches.csv (which only covers through WC-2018).
WC2022_TEAM_GROUPS: dict[str, str] = {
    "Qatar": "A",        "Ecuador": "A",       "Senegal": "A",       "Netherlands": "A",
    "England": "B",      "Iran": "B",           "United States": "B", "Wales": "B",
    "Argentina": "C",    "Saudi Arabia": "C",   "Mexico": "C",        "Poland": "C",
    "France": "D",       "Australia": "D",      "Denmark": "D",       "Tunisia": "D",
    "Spain": "E",        "Costa Rica": "E",     "Germany": "E",       "Japan": "E",
    "Belgium": "F",      "Canada": "F",         "Morocco": "F",       "Croatia": "F",
    "Brazil": "G",       "Serbia": "G",         "Switzerland": "G",   "Cameroon": "G",
    "Portugal": "H",     "Ghana": "H",          "Uruguay": "H",       "South Korea": "H",
}
WC2022_GROUP_STAGE_END = pd.Timestamp("2022-12-02")

# Supplemental name mappings not covered by former_names.csv.
# These align matches.csv historical team names with the canonical names
# used by results.csv (which already uses successor-state names).
#   - West Germany: results.csv always uses "Germany" for German national team
#   - East Germany: results.csv uses "German DR" (the IOC/FIFA variant)
#   - Zaire: former_names.csv has "Zaïre" (accented) but matches.csv has "Zaire"
#   - Yugoslavia post-1991: results.csv uses "Serbia" for the FR Yugoslavia era
_SUPPLEMENTAL_FORMER_NAMES = pd.DataFrame([
    {"current": "Germany",   "former": "West Germany",
     "start_date": "1949-05-23", "end_date": "1990-10-02"},
    {"current": "German DR", "former": "East Germany",
     "start_date": "1949-10-07", "end_date": "1990-10-03"},
    {"current": "DR Congo",  "former": "Zaire",
     "start_date": "1960-06-30", "end_date": "1997-05-17"},
    # FR Yugoslavia competed as "Yugoslavia" in matches.csv but results.csv
    # lists them as "Serbia" from 1992 onward (successor state continuity)
    {"current": "Serbia",    "former": "Yugoslavia",
     "start_date": "1992-04-27", "end_date": "1999-12-31"},
])


# ──────────────────────────────────────────────────────────────────────────────
# Step 1 — Name Normalisation
# ──────────────────────────────────────────────────────────────────────────────

def load_former_names(path: Path) -> pd.DataFrame:
    """
    Load former_names.csv with parsed dates and append supplemental mappings
    for historical team names not covered by the CSV (West Germany, East
    Germany, unaccented Zaire, post-1991 Yugoslavia → Serbia).
    """
    df = pd.read_csv(path, parse_dates=["start_date", "end_date"])
    supp = _SUPPLEMENTAL_FORMER_NAMES.copy()
    supp["start_date"] = pd.to_datetime(supp["start_date"])
    supp["end_date"]   = pd.to_datetime(supp["end_date"])
    df = pd.concat([df, supp], ignore_index=True)
    return df


def apply_name_normalization(
    series: pd.Series,
    dates: pd.Series,
    former_names_df: pd.DataFrame,
) -> pd.Series:
    """
    Vectorised: for each (name, date) pair, if the name appears in
    former_names_df.former within its active date range, replace it
    with former_names_df.current.
    """
    result = series.copy()
    for _, row in former_names_df.iterrows():
        mask = (
            (series == row["former"])
            & (dates >= row["start_date"])
            & (dates <= row["end_date"])
        )
        result[mask] = row["current"]
    return result


# ──────────────────────────────────────────────────────────────────────────────
# Step 2 — Load & Prepare Results
# ──────────────────────────────────────────────────────────────────────────────

def load_results(former_names_df: pd.DataFrame) -> pd.DataFrame:
    """
    Load results.csv + shootouts.csv, normalise team names, sort by date.

    Returns columns:
        date, team_a, team_b, score_a, score_b, tournament,
        neutral, went_to_shootout, shootout_winner
    """
    print("  Loading results.csv …")
    res = pd.read_csv(RESULTS_CSV, parse_dates=["date"])
    res = res.sort_values("date", kind="stable").reset_index(drop=True)

    # Normalise team names
    res["home_team"] = apply_name_normalization(res["home_team"], res["date"], former_names_df)
    res["away_team"] = apply_name_normalization(res["away_team"], res["date"], former_names_df)

    print("  Loading shootouts.csv …")
    shoot = pd.read_csv(SHOOTOUTS_CSV, parse_dates=["date"])
    shoot["home_team"] = apply_name_normalization(shoot["home_team"], shoot["date"], former_names_df)
    shoot["away_team"] = apply_name_normalization(shoot["away_team"], shoot["date"], former_names_df)
    shoot["winner"]    = apply_name_normalization(
        shoot["winner"], shoot["date"], former_names_df
    )
    shoot = shoot[["date", "home_team", "away_team", "winner"]].rename(
        columns={"winner": "shootout_winner"}
    )

    # Merge shootout info
    res = res.merge(shoot, on=["date", "home_team", "away_team"], how="left")
    res["went_to_shootout"] = res["shootout_winner"].notna()

    res = res.rename(columns={
        "home_team":  "team_a",
        "away_team":  "team_b",
        "home_score": "score_a",
        "away_score": "score_b",
    })

    # Drop unplayed matches (no score recorded yet)
    pre = len(res)
    res = res.dropna(subset=["score_a", "score_b"]).reset_index(drop=True)
    dropped = pre - len(res)
    if dropped:
        print(f"  Dropped {dropped} rows with missing scores (unplayed fixtures).")

    print(f"  Results loaded: {len(res):,} matches ({res['date'].min().year}–{res['date'].max().year})")
    return res[["date", "team_a", "team_b", "score_a", "score_b",
                "tournament", "neutral", "went_to_shootout", "shootout_winner"]]


# ──────────────────────────────────────────────────────────────────────────────
# Step 3 — Sequential Elo Computation
# ──────────────────────────────────────────────────────────────────────────────

def get_tournament_weight(tournament_name: str) -> float:
    """Return the K multiplier for the given tournament string."""
    lower = str(tournament_name).lower()
    # Qualifiers must be checked before the generic "world cup" rule
    if "qualifier" in lower and "world cup" in lower:
        return 1.25
    for keyword, weight in _TOURNAMENT_RULES:
        if keyword in lower:
            return weight
    return 1.0   # default for unrecognised competitions


# Match importance weights for the quality-adjusted EWMA form tracker.
# Qualifiers and "qualification" are checked before "world cup" so they
# correctly receive 0.60 rather than 1.00.
_MATCH_IMPORTANCE_RULES: list[tuple[str, float]] = [
    ("world cup qualifier",  0.60),
    ("qualification",        0.60),   # catches all continental qualifiers
    ("world cup",            1.00),   # must follow qualifier checks
    ("copa america",         0.85),
    ("africa cup",           0.85),
    ("african cup",          0.85),
    ("asian cup",            0.85),
    ("uefa euro",            0.85),
    ("gold cup",             0.85),
    ("confederations cup",   0.85),
    ("nations league",       0.40),
    ("friendly",             0.15),
]


def match_importance_weight(tournament_name: str) -> float:
    """
    Competitive intensity coefficient for EWMA form scaling.

    Scales goal metrics before the quality-weighted EWMA so that a 0-0
    friendly draw does not flush competitive form signal. Official WC
    matches anchor at 1.0; friendlies are heavily penalised at 0.15.
    """
    lower = str(tournament_name).lower()
    for keyword, weight in _MATCH_IMPORTANCE_RULES:
        if keyword in lower:
            return weight
    return 0.60   # unrecognised tournament → treat as qualifier-level


def gd_multiplier(gd: int) -> float:
    """
    World Football Elo goal-difference multiplier.
    GD=0 or 1 → 1.0 | GD=2 → 1.5 | GD=3 → 1.75 | GD≥4 → 1.75 + (GD-3)/8
    """
    if gd <= 1:
        return 1.0
    if gd == 2:
        return 1.5
    if gd == 3:
        return 1.75
    return 1.75 + (gd - 3) / 8.0


def compute_elo_history(results_df: pd.DataFrame) -> pd.DataFrame:
    """
    Iterate every match chronologically, recording PRE-match Elo for each row,
    then update Elo using the result.

    Returns DataFrame with columns:
        date, team_a, team_b, team_a_elo_pre, team_b_elo_pre, elo_diff
    """
    print("  Running sequential Elo computation …")

    current_elo:   dict[str, float] = {}
    match_count:   dict[str, int]   = {}
    records: list[dict] = []

    for row in results_df.itertuples(index=False):
        ta: str = row.team_a
        tb: str = row.team_b

        # Initialise unseen teams
        if ta not in current_elo:
            current_elo[ta] = ELO_INIT
            match_count[ta] = 0
        if tb not in current_elo:
            current_elo[tb] = ELO_INIT
            match_count[tb] = 0

        elo_a = current_elo[ta]
        elo_b = current_elo[tb]

        # ── Record PRE-match snapshot ──────────────────────────────────────
        records.append({
            "date":           row.date,
            "team_a":         ta,
            "team_b":         tb,
            "team_a_elo_pre": elo_a,
            "team_b_elo_pre": elo_b,
            "elo_diff":       elo_a - elo_b,
        })

        # ── Effective K (average of each team's stage, × tournament weight) ─
        ka = K_EARLY if match_count[ta] < K_THRESHOLD else K_ESTABLISHED
        kb = K_EARLY if match_count[tb] < K_THRESHOLD else K_ESTABLISHED
        k_eff = ((ka + kb) / 2.0) * get_tournament_weight(row.tournament)

        # ── Expected score for team_a ─────────────────────────────────────
        expected_a = 1.0 / (1.0 + 10.0 ** ((elo_b - elo_a) / 400.0))

        # ── Actual result  ────────────────────────────────────────────────
        # If the match ended in a draw and went to a shootout, use draw (0.5)
        # for the main Elo update (goals don't determine the winner).
        if row.went_to_shootout:
            actual_a = 0.5
            gd = 0
        else:
            sa, sb = int(row.score_a), int(row.score_b)
            actual_a = 1.0 if sa > sb else (0.5 if sa == sb else 0.0)
            gd = abs(sa - sb)

        # ── Main Elo delta (with GD multiplier) ───────────────────────────
        delta = k_eff * gd_multiplier(gd) * (actual_a - expected_a)
        current_elo[ta] = elo_a + delta
        current_elo[tb] = elo_b - delta

        # ── Shootout bonus (heavily reduced K) ────────────────────────────
        if row.went_to_shootout and pd.notna(row.shootout_winner):
            k_shoot = k_eff * SHOOTOUT_KFRAC
            shoot_actual_a = 1.0 if row.shootout_winner == ta else 0.0
            shoot_delta = k_shoot * (shoot_actual_a - 0.5)
            current_elo[ta] += shoot_delta
            current_elo[tb] -= shoot_delta

        match_count[ta] += 1
        match_count[tb] += 1

    elo_history = pd.DataFrame(records)
    print(f"  Elo history built: {len(elo_history):,} match snapshots, "
          f"{len(current_elo):,} unique teams tracked")
    return elo_history


# ──────────────────────────────────────────────────────────────────────────────
# Step 3b — Modern Form (2020+) Quality-Weighted EWMA
# ──────────────────────────────────────────────────────────────────────────────

def compute_modern_form_2020(
    results_df: pd.DataFrame,
    elo_history: pd.DataFrame,
) -> pd.DataFrame:
    """
    Compute per-team exponentially-weighted quality-adjusted form metrics
    using only matches from MODERN_FORM_CUTOFF (2020-01-01) onwards.

    Quality weighting scales goals scored and clean sheets by:
        quality_w = clamp(opponent_elo / 1600, 0.5, 2.0)
    so performance vs top-Elo sides (>1800) is rewarded more.
    Goals conceded are unweighted (conceding to any opponent is bad).

    Returns DataFrame: team | match_date | mf_scored_2020 | mf_conceded_2020 | mf_cleansheet_2020
    Each row is the EWMA state AFTER that match — use merge_asof(direction='backward')
    to get the pre-match snapshot for the NEXT fixture.
    """
    elo_pair = elo_history[["date", "team_a", "team_b",
                             "team_a_elo_pre", "team_b_elo_pre"]].copy()

    # Home-side perspective
    home = (
        results_df[["date", "team_a", "team_b", "score_a", "score_b", "tournament"]]
        .merge(elo_pair, on=["date", "team_a", "team_b"], how="left")
        [["date", "team_a", "score_a", "score_b", "team_b_elo_pre", "tournament"]]
        .rename(columns={
            "team_a": "team", "score_a": "gf",
            "score_b": "ga", "team_b_elo_pre": "opp_elo",
        })
    )

    # Away-side perspective
    away = (
        results_df[["date", "team_a", "team_b", "score_a", "score_b", "tournament"]]
        .merge(elo_pair, on=["date", "team_a", "team_b"], how="left")
        [["date", "team_b", "score_b", "score_a", "team_a_elo_pre", "tournament"]]
        .rename(columns={
            "team_b": "team", "score_b": "gf",
            "score_a": "ga", "team_a_elo_pre": "opp_elo",
        })
    )

    combined = (
        pd.concat([home, away], ignore_index=True)
        .sort_values(["team", "date"])
        .reset_index(drop=True)
    )

    recent = combined[combined["date"] >= MODERN_FORM_CUTOFF].copy()
    if recent.empty:
        return pd.DataFrame(columns=[
            "team", "match_date",
            "mf_scored_2020", "mf_conceded_2020", "mf_cleansheet_2020",
        ])

    # Quality weight normalised around 1600 Elo baseline
    recent["opp_elo"]     = recent["opp_elo"].fillna(1500.0)
    recent["quality_w"]   = (recent["opp_elo"] / 1600.0).clip(0.5, 2.0)

    # Match importance weight: WC=1.0, continental=0.85, qualifiers=0.60,
    # nations league=0.40, friendlies=0.15.  Multiplied into each metric so
    # that a 0-0 friendly does not flush competitive form signal.
    recent["importance_w"] = recent["tournament"].map(match_importance_weight)

    recent["gf_w"] = (
        recent["gf"].astype(float) * recent["quality_w"] * recent["importance_w"]
    )
    recent["cleansheet_w"] = (
        (recent["ga"].astype(float) == 0).astype(float)
        * recent["quality_w"] * recent["importance_w"]
    )
    # Goals conceded: no quality weighting (conceding to anyone is bad), but
    # importance-scaled so a 3-0 friendly loss doesn't distort the EWMA.
    recent["ga_w"] = recent["ga"].astype(float) * recent["importance_w"]

    rows: list[dict] = []
    for team, grp in recent.groupby("team", sort=False):
        grp = grp.sort_values("date").reset_index(drop=True)
        ew_s  = grp["gf_w"].ewm(span=MODERN_FORM_EWM_SPAN, adjust=False).mean()
        ew_c  = grp["ga_w"].ewm(span=MODERN_FORM_EWM_SPAN, adjust=False).mean()
        ew_cs = grp["cleansheet_w"].ewm(span=MODERN_FORM_EWM_SPAN, adjust=False).mean()
        for i in range(len(grp)):
            rows.append({
                "team":              team,
                "match_date":        grp.loc[i, "date"],
                "mf_scored_2020":    float(ew_s.iloc[i]),
                "mf_conceded_2020":  float(ew_c.iloc[i]),
                "mf_cleansheet_2020": float(ew_cs.iloc[i]),
            })

    result = (
        pd.DataFrame(rows)
        .sort_values(["team", "match_date"])
        .reset_index(drop=True)
    )
    print(f"  Modern form (2020+): {len(result):,} snapshots, "
          f"{result['team'].nunique()} teams")
    return result


# ──────────────────────────────────────────────────────────────────────────────
# Step 3c — WC 2022 Group Stage Supplement
# ──────────────────────────────────────────────────────────────────────────────

def _load_wc2022_group_stage(
    results_df: pd.DataFrame,
    elo_history: pd.DataFrame,
) -> pd.DataFrame | None:
    """
    Build WC 2022 group-stage training rows from results.csv + Elo history.
    The Comprehensive Database (matches.csv) only covers WC 1930–2018;
    this function fills the gap so modern-form features have signal to train on.
    """
    gs = results_df[
        (results_df["tournament"] == "FIFA World Cup")
        & (results_df["date"] >= pd.Timestamp("2022-11-20"))
        & (results_df["date"] <= WC2022_GROUP_STAGE_END)
    ].copy()

    if gs.empty:
        print("  WARNING: No WC 2022 data found in results.csv — skipping.")
        return None

    gs["group_name"] = gs["team_a"].map(WC2022_TEAM_GROUPS).fillna("?")

    # Merge pre-match Elo (pass 1: direct)
    elo_lookup = elo_history[["date", "team_a", "team_b",
                               "team_a_elo_pre", "team_b_elo_pre", "elo_diff"]].copy()
    gs = gs.merge(elo_lookup, on=["date", "team_a", "team_b"], how="left")

    # Pass 2: swapped join for any unmatched rows
    unmatched = gs["team_a_elo_pre"].isna()
    if unmatched.any():
        elo_swap = elo_lookup.rename(columns={
            "team_a": "team_b", "team_b": "team_a",
            "team_a_elo_pre": "_tb_elo", "team_b_elo_pre": "_ta_elo",
            "elo_diff": "_swap_diff",
        })
        fixed = (
            gs[unmatched]
            .drop(columns=["team_a_elo_pre", "team_b_elo_pre", "elo_diff"])
            .merge(elo_swap, on=["date", "team_a", "team_b"], how="left")
            .rename(columns={"_ta_elo": "team_a_elo_pre", "_tb_elo": "team_b_elo_pre"})
        )
        fixed["elo_diff"] = fixed["team_a_elo_pre"] - fixed["team_b_elo_pre"]
        fixed = fixed.drop(columns=["_swap_diff"])
        gs.loc[unmatched, ["team_a_elo_pre", "team_b_elo_pre", "elo_diff"]] = (
            fixed[["team_a_elo_pre", "team_b_elo_pre", "elo_diff"]].values
        )

    out = pd.DataFrame({
        "date":             gs["date"].values,
        "tournament_id":    "WC-2022",
        "tournament_name":  "2022 FIFA World Cup",
        "group_name":       gs["group_name"].values,
        "team_a":           gs["team_a"].values,
        "team_b":           gs["team_b"].values,
        "team_a_score":     gs["score_a"].astype(int).values,
        "team_b_score":     gs["score_b"].astype(int).values,
        "team_a_elo_pre":   gs["team_a_elo_pre"].values,
        "team_b_elo_pre":   gs["team_b_elo_pre"].values,
        "elo_diff":         gs["elo_diff"].values,
        "penalty_shootout": 0,
    })
    print(f"  WC 2022 group stage: {len(out)} rows loaded from results.csv")
    return out


# ──────────────────────────────────────────────────────────────────────────────
# Step 4 — Load WC Group-Stage Matches & Merge Elo
# ──────────────────────────────────────────────────────────────────────────────

def load_wc_group_matches(
    former_names_df: pd.DataFrame,
    elo_history: pd.DataFrame,
    results_df: pd.DataFrame,
) -> pd.DataFrame:
    """
    Load matches.csv (WC 1930–2018), filter to group-stage rows, normalise team names,
    join pre-match Elo ratings, and append WC 2022 rows from results.csv.
    """
    print("  Loading WC matches …")
    matches = pd.read_csv(MATCHES_CSV, parse_dates=["match_date"])
    group = matches[matches["group_stage"] == 1].copy()

    # Normalise team names in WC data to match Elo history
    group["home_team_name"] = apply_name_normalization(
        group["home_team_name"], group["match_date"], former_names_df
    )
    group["away_team_name"] = apply_name_normalization(
        group["away_team_name"], group["match_date"], former_names_df
    )

    # Keep only the columns we need
    group = group[[
        "match_date", "tournament_id", "tournament_name",
        "group_name", "home_team_name", "away_team_name",
        "home_team_score", "away_team_score",
        "home_team_win", "away_team_win", "draw",
        "penalty_shootout",
    ]].rename(columns={
        "match_date":     "date",
        "home_team_name": "team_a",
        "away_team_name": "team_b",
        "home_team_score":"team_a_score",
        "away_team_score":"team_b_score",
    })

    # ── Merge Elo via two-pass join ────────────────────────────────────────
    # results.csv and matches.csv assign home/away differently for some early
    # WC games.  Try the direct join first; for remaining unmatched rows, try
    # with team_a / team_b swapped (then un-swap the Elo columns).
    elo_lookup = elo_history[["date", "team_a", "team_b",
                               "team_a_elo_pre", "team_b_elo_pre", "elo_diff"]].copy()

    # Pass 1: direct join (matches.csv home = results.csv home)
    group = group.merge(elo_lookup, on=["date", "team_a", "team_b"], how="left")

    # Pass 2: swapped join for rows that didn't match
    unmatched_mask = group["team_a_elo_pre"].isna()
    if unmatched_mask.any():
        elo_swap = elo_lookup.rename(columns={
            "team_a":         "team_b",
            "team_b":         "team_a",
            "team_a_elo_pre": "_team_b_elo_pre",   # note swap
            "team_b_elo_pre": "_team_a_elo_pre",
            "elo_diff":       "_elo_diff_swap",
        })
        fixed = group[unmatched_mask].drop(
            columns=["team_a_elo_pre", "team_b_elo_pre", "elo_diff"]
        ).merge(elo_swap, on=["date", "team_a", "team_b"], how="left")

        # Rename swap columns to canonical names
        fixed = fixed.rename(columns={
            "_team_a_elo_pre": "team_a_elo_pre",
            "_team_b_elo_pre": "team_b_elo_pre",
        })
        # elo_diff must reflect team_a perspective (home in matches.csv)
        fixed["elo_diff"] = fixed["team_a_elo_pre"] - fixed["team_b_elo_pre"]
        fixed = fixed.drop(columns=["_elo_diff_swap"])

        # Write fixed rows back
        group.loc[unmatched_mask, ["team_a_elo_pre", "team_b_elo_pre", "elo_diff"]] = \
            fixed[["team_a_elo_pre", "team_b_elo_pre", "elo_diff"]].values

    still_missing = group["team_a_elo_pre"].isna().sum()
    if still_missing:
        print(f"  WARNING: {still_missing} WC matches still unresolved after two-pass join "
              f"(likely defunct teams with no results data).")

    # ── Append WC 2022 group stage from results.csv ───────────────────────────
    wc2022 = _load_wc2022_group_stage(results_df, elo_history)
    if wc2022 is not None:
        # Align columns: drop extra cols from matches.csv that WC2022 lacks
        common_cols = [c for c in group.columns if c in wc2022.columns]
        group = pd.concat(
            [group[common_cols], wc2022[common_cols]],
            ignore_index=True,
        ).sort_values("date").reset_index(drop=True)

    print(f"  WC group-stage matches: {len(group):,} rows "
          f"({group['tournament_id'].nunique()} tournaments)")
    return group


# ──────────────────────────────────────────────────────────────────────────────
# Step 5 — Squad Strength Features
# ──────────────────────────────────────────────────────────────────────────────

def add_squad_features(df: pd.DataFrame, former_names_df: pd.DataFrame) -> pd.DataFrame:
    """
    Merge squad size (from squads.csv) and player quality
    (from player_aggregates.csv) for the home and away sides.
    """
    print("  Adding squad features …")

    # ── Squad size per (tournament_id, team) ─────────────────────────────
    squads = pd.read_csv(SQUADS_CSV)
    squad_size = (
        squads.groupby(["tournament_id", "team_name"])
        .size()
        .reset_index(name="squad_size")
    )
    # Normalise names (use tournament start date approximated from ID)
    # squad_size doesn't need date-based normalisation — WC team names are stable
    # within their tournament. Just do a string-level normalisation pass.
    # We'll apply it using a fixed large date to capture all mappings.
    # A simpler approach: align to the canonical names already in `df`.
    # (WC team names like "West Germany" only appear before the end_date anyway.)

    # ── Player quality per team per FIFA version ──────────────────────────
    player_agg = pd.read_csv(PLAYER_AGG_CSV)
    player_agg = player_agg.rename(columns={"country": "team_name"})

    # Extract WC year from tournament_id (e.g. "WC-2018" → 2018)
    df["_wc_year"] = df["tournament_id"].str.extract(r"(\d{4})").astype("Int64")

    # Map WC year → FIFA version
    df["_fifa_ver"] = df["_wc_year"].map(FIFA_VERSION_MAP)

    # Build a lookup: (team_name, fifa_version) → quality metrics
    quality_cols = ["avg_overall", "avg_attack_overall", "avg_defense_overall"]
    quality_lookup = player_agg[["team_name", "fifa_version"] + quality_cols].copy()

    def _merge_side(side: str) -> pd.DataFrame:
        """Merge squad size + quality for one side (team_a or team_b)."""
        team_col = side  # "team_a" or "team_b"

        # Squad size
        merged = df[["tournament_id", team_col]].rename(columns={team_col: "team_name"})
        merged = merged.merge(squad_size, on=["tournament_id", "team_name"], how="left")
        df[f"{side}_squad_size"] = merged["squad_size"].values

        # Player quality (requires FIFA version)
        merged2 = pd.DataFrame({
            "team_name":    df[team_col].values,
            "fifa_version": df["_fifa_ver"].values,
        })
        merged2 = merged2.merge(quality_lookup, on=["team_name", "fifa_version"], how="left")
        df[f"{side}_avg_overall"]  = merged2["avg_overall"].values
        df[f"{side}_avg_attack"]   = merged2["avg_attack_overall"].values
        df[f"{side}_avg_defense"]  = merged2["avg_defense_overall"].values

        return df

    _merge_side("team_a")
    _merge_side("team_b")

    df["overall_diff"] = df["team_a_avg_overall"] - df["team_b_avg_overall"]
    df["attack_diff"]  = df["team_a_avg_attack"]  - df["team_b_avg_attack"]
    df["defense_diff"] = df["team_a_avg_defense"] - df["team_b_avg_defense"]

    # Drop temp columns
    df = df.drop(columns=["_wc_year", "_fifa_ver"])
    return df


# ──────────────────────────────────────────────────────────────────────────────
# Step 6 — Recent Form Features
# ──────────────────────────────────────────────────────────────────────────────

def add_form_features(df: pd.DataFrame, former_names_df: pd.DataFrame) -> pd.DataFrame:
    """
    Merge pre-computed rolling-window form stats from teams_form.csv
    for both team_a and team_b.
    """
    print("  Adding form features …")
    form = pd.read_csv(TEAMS_FORM_CSV, parse_dates=["match_date"])

    # Normalise team names in form data
    form["team"] = apply_name_normalization(form["team"], form["match_date"], former_names_df)

    form = form.rename(columns={
        "avg_goals_scored":   "form_scored",
        "avg_goals_conceded": "form_conceded",
        "win_rate":           "form_win_rate",
    })

    for side, team_col in [("team_a", "team_a"), ("team_b", "team_b")]:
        merged = df[["date", team_col]].rename(
            columns={"date": "match_date", team_col: "team"}
        )
        merged = merged.merge(form, on=["team", "match_date"], how="left")
        df[f"{side}_form_scored"]   = merged["form_scored"].values
        df[f"{side}_form_conceded"] = merged["form_conceded"].values
        df[f"{side}_form_win_rate"] = merged["form_win_rate"].values

    return df


# ──────────────────────────────────────────────────────────────────────────────
# Step 6b — Modern Form 2020+ Features
# ──────────────────────────────────────────────────────────────────────────────

def add_modern_form_features(
    df: pd.DataFrame,
    modern_form_df: pd.DataFrame,
) -> pd.DataFrame:
    """
    Merge quality-adjusted modern form (2020+ EWMA) into each WC match row
    using merge_asof — so each row gets the most recent snapshot BEFORE
    the match date (strictly pre-match).

    These features will be NaN for WC 1930–2018 (no 2020+ data available).
    They are populated for WC 2022 matches, giving the model real signal
    to learn from for modern-era prediction.
    """
    if modern_form_df.empty:
        for col in ["team_a_mf_scored_2020", "team_b_mf_scored_2020",
                    "team_a_mf_conceded_2020", "team_b_mf_conceded_2020",
                    "team_a_mf_cleansheet_2020", "team_b_mf_cleansheet_2020"]:
            df[col] = np.nan
        return df

    mf = modern_form_df.sort_values("match_date").reset_index(drop=True)

    for side, team_col in [("team_a", "team_a"), ("team_b", "team_b")]:
        sub = df[["date", team_col]].copy()
        sub.columns = ["match_date", "team"]
        sub["_orig_idx"] = np.arange(len(sub))
        sub = sub.sort_values("match_date").reset_index(drop=True)

        merged = pd.merge_asof(
            sub,
            mf,
            on="match_date",
            by="team",
            direction="backward",
            allow_exact_matches=False,   # strictly before match day
        )
        merged = merged.sort_values("_orig_idx").reset_index(drop=True)

        df[f"{side}_mf_scored_2020"]     = merged["mf_scored_2020"].values
        df[f"{side}_mf_conceded_2020"]   = merged["mf_conceded_2020"].values
        df[f"{side}_mf_cleansheet_2020"] = merged["mf_cleansheet_2020"].values

    filled_a = df["team_a_mf_scored_2020"].notna().sum()
    print(f"  Modern form features: {filled_a} / {len(df)} rows populated "
          f"(NaN for pre-2020 WC matches — handled by LightGBM)")
    return df


# ──────────────────────────────────────────────────────────────────────────────
# Step 6c — 2026 Squad Player Feature Vectors
# ──────────────────────────────────────────────────────────────────────────────

def _compute_squad_ages() -> pd.DataFrame:
    """
    Compute squad average age per (tournament_id, team_name) by joining the
    tournament squad lists (squads.csv) to player birth dates (players.csv).

    Age is taken at a fixed June-1 reference of each World Cup year. Players with
    a missing birth_date are dropped from that squad's mean. Available for every
    World Cup in squads.csv (1930–2022), so this is *real* historical data, not a
    placeholder.

    Returns: tournament_id | team_name | squad_avg_age
    """
    squads  = pd.read_csv(SQUADS_CSV, usecols=["tournament_id", "team_name", "player_id"])
    players = pd.read_csv(PLAYERS_CSV, usecols=["player_id", "birth_date"])
    sp = squads.merge(players, on="player_id", how="left")

    sp["birth_date"] = pd.to_datetime(sp["birth_date"], errors="coerce")
    wc_year = sp["tournament_id"].str.extract(r"(\d{4})")[0]
    ref = pd.to_datetime(wc_year + "-06-01", errors="coerce")
    sp["age"] = (ref - sp["birth_date"]).dt.days / 365.25

    ages = (
        sp.dropna(subset=["age"])
        .groupby(["tournament_id", "team_name"])["age"]
        .mean()
        .reset_index(name="squad_avg_age")
    )
    return ages


def _compute_midfield_share() -> pd.DataFrame:
    """
    Squad configuration: fraction of each tournament squad listed as midfielders
    (position_code == "MF" in squads.csv). Used to modulate the midfield-control
    rating by how midfield-heavy a team's roster actually is.

    Returns: tournament_id | team_name | midfield_share
    """
    squads = pd.read_csv(SQUADS_CSV, usecols=["tournament_id", "team_name", "position_code"])
    total = squads.groupby(["tournament_id", "team_name"]).size().rename("n_total")
    n_mid = (
        squads[squads["position_code"] == "MF"]
        .groupby(["tournament_id", "team_name"]).size().rename("n_mid")
    )
    out = pd.concat([total, n_mid], axis=1).reset_index()
    out["n_mid"] = out["n_mid"].fillna(0.0)
    out["midfield_share"] = out["n_mid"] / out["n_total"]
    return out[["tournament_id", "team_name", "midfield_share"]]


def add_modern_squad_profile(df: pd.DataFrame) -> pd.DataFrame:
    """
    Backfill real, generic squad-profile features so LightGBM trains on
    non-missing rows instead of all-NaN placeholders.

    Per side, columns added:
        team_{a,b}_attack_rating_squad   ← player_aggregates.avg_attack_overall   (REAL, FIFA-era WCs)
        team_{a,b}_defense_rating_squad  ← player_aggregates.avg_defense_overall  (REAL, FIFA-era WCs)
        team_{a,b}_squad_avg_age         ← squads.csv ∪ players.birth_date         (REAL, all WCs)
        team_{a,b}_peak_age_factor       ← _peak_age_factor(squad_avg_age)         (REAL, non-linear)
        team_{a,b}_midfield_control_squad ← Modern Midfield Control (see below)     (REAL, 2020+ ONLY)

    Modern Midfield Control (strictly date >= 2020-01-01):
        control = (avg_passing + avg_dribbling) / 2                 ← real player aggregates
                  × (MID_SHARE_BASE + MID_SHARE_SLOPE × midfield_share)   ← squad configuration
    For every match dated before 2020-01-01 the column is left NaN by design, so
    it is a genuinely modern-era feature (only WC-2022 qualifies in the WC data).
    """
    print("  Backfilling squad-profile features (attack/defense/age) + Modern Midfield Control …")

    player_agg = pd.read_csv(PLAYER_AGG_CSV).rename(columns={"country": "team_name"})
    quality = player_agg[["team_name", "fifa_version",
                          "avg_attack_overall", "avg_defense_overall",
                          "avg_passing", "avg_dribbling"]]
    ages      = _compute_squad_ages()
    mid_share = _compute_midfield_share()

    df["_wc_year"]  = df["tournament_id"].str.extract(r"(\d{4})").astype("Int64")
    df["_fifa_ver"] = df["_wc_year"].map(FIFA_VERSION_MAP)
    modern_mask = (df["date"] >= MODERN_FORM_CUTOFF).to_numpy()   # 2020-01-01 gate

    for side in ["team_a", "team_b"]:
        base = pd.DataFrame({
            "team_name":     df[side].values,
            "fifa_version":  df["_fifa_ver"].values,
            "tournament_id": df["tournament_id"].values,
        })
        m = base.merge(quality, on=["team_name", "fifa_version"], how="left")
        m = m.merge(ages,      on=["tournament_id", "team_name"], how="left")
        m = m.merge(mid_share, on=["tournament_id", "team_name"], how="left")

        age = m["squad_avg_age"].to_numpy(dtype=float)

        # Modern Midfield Control — real passing/dribbling composite × squad shape
        pd_composite = (m["avg_passing"].to_numpy(dtype=float)
                        + m["avg_dribbling"].to_numpy(dtype=float)) / 2.0
        share = m["midfield_share"].to_numpy(dtype=float)
        share = np.where(np.isnan(share), MID_SHARE_DEFAULT, share)
        control = pd_composite * (MID_SHARE_BASE + MID_SHARE_SLOPE * share)
        control = np.where(modern_mask, np.round(control, 2), np.nan)   # 2020+ only

        df[f"{side}_attack_rating_squad"]    = m["avg_attack_overall"].values
        df[f"{side}_defense_rating_squad"]   = m["avg_defense_overall"].values
        df[f"{side}_squad_avg_age"]          = age
        df[f"{side}_peak_age_factor"]        = [
            _peak_age_factor(a) if not math.isnan(a) else np.nan for a in age
        ]
        df[f"{side}_midfield_control_squad"] = control

    df = df.drop(columns=["_wc_year", "_fifa_ver"])

    n_rate = df["team_a_attack_rating_squad"].notna().sum()
    n_age  = df["team_a_squad_avg_age"].notna().sum()
    n_mid  = df["team_a_midfield_control_squad"].notna().sum()
    print(f"    attack/defense backfilled: {n_rate}/{len(df)} (FIFA-era) | "
          f"age/peak-age: {n_age}/{len(df)} | midfield-control (2020+): {n_mid}/{len(df)}")
    return df


# ──────────────────────────────────────────────────────────────────────────────
# Step 6d — Elo Velocity (24-month momentum derivative)
# ──────────────────────────────────────────────────────────────────────────────

def add_elo_velocity_features(df: pd.DataFrame, elo_history: pd.DataFrame) -> pd.DataFrame:
    """
    Compute 24-month Elo velocity for team_a and team_b at each WC match.

    velocity = elo_at_match_date - elo_24_months_prior

    Positive values reward teams on upward trajectories under new tactical eras;
    negative values flag legacy giants trading on historical Elo credit while
    dropping points in recent competition.  NaN where <24 months of history
    exist — LightGBM handles these natively.
    """
    # Build a per-team Elo time-series from both perspectives in elo_history
    ta_ts = (elo_history[["date", "team_a", "team_a_elo_pre"]]
             .rename(columns={"team_a": "team", "team_a_elo_pre": "elo"}))
    tb_ts = (elo_history[["date", "team_b", "team_b_elo_pre"]]
             .rename(columns={"team_b": "team", "team_b_elo_pre": "elo"}))
    elo_ts = (pd.concat([ta_ts, tb_ts], ignore_index=True)
              .sort_values(["team", "date"])
              .drop_duplicates(subset=["team", "date"], keep="last")
              .reset_index(drop=True))

    ts_sorted = elo_ts.rename(columns={"date": "target_date"}).sort_values("target_date")

    for side in ["team_a", "team_b"]:
        lookup = pd.DataFrame({
            "target_date": (df["date"] - pd.Timedelta(days=730)).values,
            "team":        df[side].values,
            "_idx":        np.arange(len(df)),
        }).sort_values("target_date")

        merged = (
            pd.merge_asof(lookup, ts_sorted, on="target_date", by="team",
                          direction="backward")
            .sort_values("_idx")
            .reset_index(drop=True)
        )
        current_col = f"{side}_elo_pre"
        df[f"{side}_elo_velocity_24m"] = df[current_col].values - merged["elo"].values

    n_valid = df["team_a_elo_velocity_24m"].notna().sum()
    print(f"  Elo velocity (24m): {n_valid}/{len(df)} rows populated")
    return df


# ──────────────────────────────────────────────────────────────────────────────
# Step 6e — Opponent-Adjusted xG Proxy
# ──────────────────────────────────────────────────────────────────────────────

def add_xg_proxy_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Opponent-adjusted expected goals proxy derived from rolling form statistics.

    xg_proxy_a = team_a_form_scored  - team_b_form_conceded
    xg_proxy_b = team_b_form_scored  - team_a_form_conceded

    Pairs each team's recent scoring rate against the specific opponent's
    defensive record, filtering fluke counter-attack scorelines by giving
    the model a single pre-matched signal per fixture side.

    Note: feature is added as an INPUT to the model (not target scaling),
    which preserves the Poisson lambda → raw goal count interpretation
    required by the deterministic scorer at inference time.
    """
    df["team_a_xg_proxy"] = df["team_a_form_scored"] - df["team_b_form_conceded"]
    df["team_b_xg_proxy"] = df["team_b_form_scored"] - df["team_a_form_conceded"]
    n_valid = df["team_a_xg_proxy"].notna().sum()
    print(f"  xG proxy features:  {n_valid}/{len(df)} rows populated")
    return df


# ──────────────────────────────────────────────────────────────────────────────
# Step 6f — Fan Attendance Tier Backfill
# ──────────────────────────────────────────────────────────────────────────────

def add_fan_tier_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Assign fan attendance tiers to both sides for every WC group-stage row.

    Uses the raw (pre-compression) Elo values still present as team_a_elo_pre /
    team_b_elo_pre so the ELO_TIER2_THRESHOLD comparison is on a consistent scale
    across all historical tournaments and the 2026 inference path.

    Historical host assignments are driven by WC_HOST_MAP keyed on tournament_id,
    so this is fully automated — no hardcoded team lists per edition.
    """
    print("  Assigning fan tiers (host=Tier3, WC-winner/Elo≥1850=Tier2, else Tier1) …")
    tier_a = [
        assign_fan_tier(ta, tid, elo)
        for ta, tid, elo in zip(df["team_a"], df["tournament_id"], df["team_a_elo_pre"])
    ]
    tier_b = [
        assign_fan_tier(tb, tid, elo)
        for tb, tid, elo in zip(df["team_b"], df["tournament_id"], df["team_b_elo_pre"])
    ]
    df["team_a_fan_tier"] = tier_a
    df["team_b_fan_tier"] = tier_b
    df["fan_tier_diff"]   = df["team_a_fan_tier"] - df["team_b_fan_tier"]
    n3 = sum(t == 3 for t in tier_a + tier_b)
    n2 = sum(t == 2 for t in tier_a + tier_b)
    print(f"    Tier-3 (host): {n3} side-slots | Tier-2 (elite draw): {n2} side-slots")
    return df


# ──────────────────────────────────────────────────────────────────────────────
# Step 6g — xG Performance Proxy (2020+ only)
# ──────────────────────────────────────────────────────────────────────────────

def add_xg_performance_proxy(df: pd.DataFrame) -> pd.DataFrame:
    """
    Per-team xG performance proxy derived from 2020+ quality-weighted EWMA metrics.

    Combines the quality-adjusted goals-scored rate (proxy for big-chances created)
    with the goals-conceded rate (proxy for shot-on-target ratio allowed) into a
    net performance signal:

        xg_perf_proxy = mf_scored_2020 - mf_conceded_2020

    Strictly NaN for all match rows dated before 2020-01-01 — LightGBM handles
    these missing values natively, exactly as with Modern Midfield Control.
    """
    modern_mask = (df["date"] >= MODERN_FORM_CUTOFF).to_numpy()
    for side in ["team_a", "team_b"]:
        scored   = df[f"{side}_mf_scored_2020"].to_numpy(dtype=float)
        conceded = df[f"{side}_mf_conceded_2020"].to_numpy(dtype=float)
        proxy    = scored - conceded
        df[f"{side}_xg_perf_proxy"] = np.where(
            modern_mask & ~np.isnan(scored) & ~np.isnan(conceded),
            np.round(proxy, 4),
            np.nan,
        )
    n = int(np.sum(~np.isnan(df["team_a_xg_perf_proxy"].to_numpy(dtype=float))))
    print(f"  xG performance proxy (2020+): {n}/{len(df)} rows populated")
    return df


# ──────────────────────────────────────────────────────────────────────────────
# Step 6h — Availability Rate (structural placeholder, all 1.0 at training time)
# ──────────────────────────────────────────────────────────────────────────────

def add_availability_rate(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add per-side availability rate columns (default 1.0 for all historical rows).
    At 2026 inference, values can be overridden per team from AVAILABILITY_RATE_2026
    to model injury shocks without retraining.
    """
    df["team_a_availability_rate"] = 1.0
    df["team_b_availability_rate"] = 1.0
    return df


# ──────────────────────────────────────────────────────────────────────────────
# Step 6i — Scheduling Rest Inequality (2020+ only)
# ──────────────────────────────────────────────────────────────────────────────

def add_rest_days_diff(df: pd.DataFrame, results_df: pd.DataFrame) -> pd.DataFrame:
    """
    opponent_rest_days_diff = team_a_rest_days − team_b_rest_days

    rest_days = calendar days since the team's most recent international match
    strictly before this WC group-stage date (from results.csv).

    A positive value means team_a entered the match more rested; negative means
    team_b had the scheduling advantage.

    Only computed for 2020+ rows — the signal is most relevant for the modern
    era where dense fixture schedules and intercontinental travel create real
    fatigue asymmetry. Pre-2020 rows receive 0 (neutral).
    """
    modern_mask = (df["date"] >= MODERN_FORM_CUTOFF).to_numpy()
    df["opponent_rest_days_diff"] = 0.0

    n_modern = int(modern_mask.sum())
    if n_modern == 0:
        print("  Rest days diff: no 2020+ rows — all set to 0.")
        return df

    # Build complete per-team match-date history (home + away)
    home_h = (
        results_df[["date", "team_a"]]
        .rename(columns={"team_a": "team", "date": "last_date"})
    )
    away_h = (
        results_df[["date", "team_b"]]
        .rename(columns={"team_b": "team", "date": "last_date"})
    )
    hist = (
        pd.concat([home_h, away_h], ignore_index=True)
        .drop_duplicates()
        .sort_values("last_date")          # merge_asof requires globally sorted key
        .reset_index(drop=True)
    )

    modern_df = df[modern_mask].reset_index(drop=True)   # 0 … n_modern-1

    # Track sort-order so merge_asof result maps back to the 0-based modern_df
    modern_sorted = modern_df.copy()
    modern_sorted["_pos"] = np.arange(n_modern)
    modern_sorted = modern_sorted.sort_values("date").reset_index(drop=True)

    rest: dict[str, np.ndarray] = {}
    for side in ["team_a", "team_b"]:
        q = modern_sorted[["date", side, "_pos"]].rename(columns={side: "team"})
        m = pd.merge_asof(
            q, hist,
            left_on="date", right_on="last_date",
            by="team",
            direction="backward",
            allow_exact_matches=False,   # strictly before match date
        )
        days = (m["date"] - m["last_date"]).dt.days.fillna(30.0).clip(0, 90).values
        arr = np.full(n_modern, 30.0)
        arr[m["_pos"].values] = days
        rest[side] = arr

    diff = (rest["team_a"] - rest["team_b"]).clip(-30, 30)

    # Write back: boolean-mask assignment aligns positionally with modern_df order
    df.loc[modern_mask, "opponent_rest_days_diff"] = diff

    rng = f"[{diff.min():.0f}, {diff.max():.0f}]"
    print(f"  Rest days diff: {n_modern} modern rows computed  "
          f"(range {rng} days; pre-2020 rows → 0)")
    return df


# ──────────────────────────────────────────────────────────────────────────────
# Step 6j — Venue Climate Stress
# ──────────────────────────────────────────────────────────────────────────────

def add_venue_climate_stress(df: pd.DataFrame) -> pd.DataFrame:
    """
    Map each WC tournament to a climate stress index (0–3) based on the host
    city's historical June–July heat and humidity conditions.

    0 = cool/comfortable  |  1 = warm, manageable  |
    2 = hot / humid       |  3 = extreme heat + humidity

    The index is constant within a tournament (all group matches share the same
    general conditions). This gives LightGBM a clean signal to learn how scoring
    rates compress in extreme heat — Qatar 2022 (WC-2022, score=3) had the lowest
    average goals per game of any modern WC at 2.6.

    Unknown tournaments default to 1 (moderate). The 2026 row-level values are
    assigned at inference time by the simulator using the group→city lookup.
    """
    df["venue_climate_stress"] = (
        df["tournament_id"]
        .map(TOURNAMENT_CLIMATE_STRESS)
        .fillna(1)
        .astype(int)
    )
    dist = df["venue_climate_stress"].value_counts().sort_index()
    print(f"  Venue climate stress:  {dict(dist)}  (0=cool … 3=extreme)")
    return df


# ──────────────────────────────────────────────────────────────────────────────
# Step 7 — Assemble & Save
# ──────────────────────────────────────────────────────────────────────────────

def assemble_and_save(df: pd.DataFrame) -> pd.DataFrame:
    """
    Select final columns, validate targets, and write processed_training_data.csv.
    """
    output_cols = [
        # Match identity
        "date", "tournament_id", "tournament_name", "group_name",
        "team_a", "team_b",
        # Elo features
        "team_a_elo", "team_b_elo", "elo_diff",
        # Squad quality (available from ~2014 WC onward)
        "team_a_squad_size",   "team_b_squad_size",
        "team_a_avg_overall",  "team_b_avg_overall",  "overall_diff",
        "team_a_avg_attack",   "team_b_avg_attack",   "attack_diff",
        "team_a_avg_defense",  "team_b_avg_defense",  "defense_diff",
        # Form (rolling 5-match averages)
        "team_a_form_scored",   "team_b_form_scored",
        "team_a_form_conceded", "team_b_form_conceded",
        "team_a_form_win_rate", "team_b_form_win_rate",
        # Modern form (2020+ quality-weighted EWMA; NaN for pre-2022 WC matches)
        "team_a_mf_scored_2020",    "team_b_mf_scored_2020",
        "team_a_mf_conceded_2020",  "team_b_mf_conceded_2020",
        "team_a_mf_cleansheet_2020","team_b_mf_cleansheet_2020",
        # Squad-profile vectors (attack/defense backfilled for FIFA-era WCs)
        "team_a_attack_rating_squad",   "team_b_attack_rating_squad",
        "team_a_defense_rating_squad",  "team_b_defense_rating_squad",
        # Squad age profile (REAL; backfilled for every WC with squad lists)
        "team_a_squad_avg_age",         "team_b_squad_avg_age",
        "team_a_peak_age_factor",       "team_b_peak_age_factor",
        # Modern Midfield Control (REAL; 2020+ rows only, else NaN)
        "team_a_midfield_control_squad","team_b_midfield_control_squad",
        # Elo momentum (24-month velocity; NaN where <2 years of history)
        "team_a_elo_velocity_24m",     "team_b_elo_velocity_24m",
        # Opponent-adjusted xG proxy (from rolling form)
        "team_a_xg_proxy",             "team_b_xg_proxy",
        # Fan attendance tiers (dynamic: host=3, WC-winner/Elo≥1850=2, else 1)
        "team_a_fan_tier",             "team_b_fan_tier",   "fan_tier_diff",
        # xG performance proxy (2020+ only; NaN for pre-2020 WC rows)
        "team_a_xg_perf_proxy",        "team_b_xg_perf_proxy",
        # Availability rate (1.0 for all historical rows; adjustable at 2026 inference)
        "team_a_availability_rate",    "team_b_availability_rate",
        # Match context
        "penalty_shootout",
        # Scheduling & environment features
        "opponent_rest_days_diff",     # team_a_rest_days − team_b_rest_days (0 pre-2020)
        "venue_climate_stress",        # 0=cool … 3=extreme heat+humidity
        # Targets
        "team_a_score", "team_b_score",
    ]

    # Rename Elo columns to final names
    df = df.rename(columns={
        "team_a_elo_pre": "team_a_elo",
        "team_b_elo_pre": "team_b_elo",
    })

    # ── Elo recency compression (Finding 2 — train/serve parity) ──────────────
    # Compress the Elo *level feature* uniformly. Done here (after velocity was
    # computed on raw pre-match Elo) so the training feature matches exactly what
    # the 2026 simulators feed via feature_engineering.compress_elo at inference.
    df["team_a_elo"] = compress_elo(df["team_a_elo"])
    df["team_b_elo"] = compress_elo(df["team_b_elo"])
    df["elo_diff"]   = df["team_a_elo"] - df["team_b_elo"]

    # Validate targets
    missing_targets = df[["team_a_score", "team_b_score"]].isna().sum()
    if missing_targets.any():
        print(f"  WARNING: Missing target values — {missing_targets.to_dict()}")

    # Validate Elo
    missing_elo = df["team_a_elo"].isna().sum()
    if missing_elo:
        print(f"  WARNING: {missing_elo} rows missing Elo values (dropping).")
        df = df.dropna(subset=["team_a_elo", "team_b_elo"])

    df = df[output_cols].reset_index(drop=True)
    df.to_csv(OUTPUT_CSV, index=False)
    print(f"\n  Saved: {OUTPUT_CSV}")
    print(f"  Shape: {df.shape[0]} rows × {df.shape[1]} columns")
    return df


# ──────────────────────────────────────────────────────────────────────────────
# Verification helpers
# ──────────────────────────────────────────────────────────────────────────────

def verify_form_no_leakage(
    df: pd.DataFrame,
    results_df: pd.DataFrame,
    n_samples: int = 6,
    seed: int = 0,
) -> None:
    """
    Finding 4 diagnostic: prove the merged rolling-form features are built only
    from matches strictly BEFORE each match date (no current-match target leak).

    For randomly sampled WC rows, reconstruct the team's last-5 goals-scored
    average from results.csv twice — once using matches with date < match_date
    (prior-only) and once with date <= match_date (includes the current result).
    The merged feature must sit at least as close to the prior-only value as to
    the include-current value; otherwise the merge is leaking the target.
    """
    print("\n[Leakage diagnostic] Verifying rolling form is strictly pre-match …")
    cand = df[df["team_a_form_scored"].notna()].reset_index(drop=True)
    if cand.empty:
        print("  (no populated form rows to sample)")
        return

    rng  = np.random.default_rng(seed)
    idxs = rng.choice(len(cand), size=min(n_samples, len(cand)), replace=False)
    all_ok = True

    for i in idxs:
        row   = cand.iloc[i]
        team  = row["team_a"]
        dt    = row["date"]
        merged = float(row["team_a_form_scored"])

        played = results_df[
            ((results_df["team_a"] == team) | (results_df["team_b"] == team))
        ].sort_values("date")

        def _mean_gf(window: pd.DataFrame) -> float | None:
            w = window.tail(5)
            if w.empty:
                return None
            gf = [(r.score_a if r.team_a == team else r.score_b) for r in w.itertuples()]
            return sum(gf) / len(gf)

        prior = _mean_gf(played[played["date"] < dt])
        incl  = _mean_gf(played[played["date"] <= dt])
        if prior is None or incl is None:
            continue

        ok = abs(prior - merged) <= abs(incl - merged) + 1e-9
        all_ok &= ok
        print(f"   {team:<18} {str(dt.date())}: merged={merged:.3f}  "
              f"prior-only(<date)={prior:.3f}  incl-current(<=date)={incl:.3f}  "
              f"{'PASS' if ok else 'LEAK?'}")

    assert all_ok, (
        "Form leakage detected: merged rolling stats track the include-current "
        "window — current-match result is leaking into the features!"
    )
    print("   ✓ All sampled rows: form built strictly from matches < match_date "
          "(no target leakage).")


def run_verification(df: pd.DataFrame, elo_history: pd.DataFrame) -> None:
    """Print sanity-check statistics to stdout."""
    print("\n" + "=" * 60)
    print("VERIFICATION")
    print("=" * 60)

    # Row count
    print(f"Total rows        : {len(df):,}")
    print(f"Tournaments       : {df['tournament_id'].nunique()}")
    print(f"Unique teams      : {pd.concat([df['team_a'], df['team_b']]).nunique()}")

    # Target completeness
    print(f"NaN team_a_score  : {df['team_a_score'].isna().sum()}")
    print(f"NaN team_b_score  : {df['team_b_score'].isna().sum()}")
    print(f"NaN team_a_elo    : {df['team_a_elo'].isna().sum()}")

    # Elo sanity — final Elo per well-known teams (from full history)
    print("\nEnd-of-history Elo (spot check):")
    # Get the last recorded pre-match Elo per team
    last_elo = (
        elo_history.sort_values("date")
        .groupby("team_a")[["date", "team_a_elo_pre"]]
        .last()
        .rename(columns={"team_a_elo_pre": "final_elo"})
    )
    for team in ["Brazil", "Germany", "Argentina", "France", "Afghanistan"]:
        if team in last_elo.index:
            row = last_elo.loc[team]
            print(f"  {team:<15}: {row['final_elo']:.1f}  (last match: {row['date'].date()})")
        else:
            print(f"  {team:<15}: not found in Elo history")

    # Name normalisation check
    wg_rows = df[df["team_a"].str.contains("West Germany", na=False)
                 | df["team_b"].str.contains("West Germany", na=False)]
    print(f"\n'West Germany' still present in output: {len(wg_rows)} rows "
          f"(expected 0 after normalisation)")

    # Score distribution
    print("\nScore distribution (team_a_score):")
    print(df["team_a_score"].value_counts().sort_index().head(10).to_string())
    print("=" * 60)


# ──────────────────────────────────────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────────────────────────────────────

def main() -> None:
    print("=" * 60)
    print("World Cup Feature Engineering Pipeline")
    print("=" * 60)

    # Step 1 — name normalisation utility
    print("\n[Step 1] Loading name mappings …")
    former_names_df = load_former_names(FORMER_NAMES_CSV)
    print(f"  {len(former_names_df)} former-name mappings loaded")

    # Step 2 — load & normalise all international results
    print("\n[Step 2] Loading international results …")
    results_df = load_results(former_names_df)

    # Step 3 — sequential Elo computation
    print("\n[Step 3] Computing Elo ratings …")
    elo_history = compute_elo_history(results_df)

    # Step 4 — WC group-stage matches + Elo merge (includes WC 2022 from results.csv)
    print("\n[Step 4] Merging WC group matches with Elo …")
    df = load_wc_group_matches(former_names_df, elo_history, results_df)

    # Step 5 — squad strength features
    print("\n[Step 5] Adding squad strength features …")
    df = add_squad_features(df, former_names_df)

    # Step 6 — form features
    print("\n[Step 6] Adding form features …")
    df = add_form_features(df, former_names_df)

    # Step 6b — modern form (2020+ quality-weighted EWMA)
    print("\n[Step 6b] Computing 2020+ modern form features …")
    modern_form_df = compute_modern_form_2020(results_df, elo_history)
    df = add_modern_form_features(df, modern_form_df)

    # Step 6c — generic squad-profile features, backfilled from real data
    print("\n[Step 6c] Backfilling generic squad-profile features …")
    df = add_modern_squad_profile(df)

    # Step 6d — Elo velocity (24-month momentum derivative)
    print("\n[Step 6d] Computing 24-month Elo velocity …")
    df = add_elo_velocity_features(df, elo_history)

    # Step 6e — Opponent-adjusted xG proxy
    print("\n[Step 6e] Computing opponent-adjusted xG proxy …")
    df = add_xg_proxy_features(df)

    # Step 6f — Fan attendance tier backfill (dynamic host/winner/Elo logic)
    print("\n[Step 6f] Backfilling fan attendance tiers …")
    df = add_fan_tier_features(df)

    # Step 6g — xG performance proxy (2020+ only)
    print("\n[Step 6g] Computing xG performance proxy (2020+ rows only) …")
    df = add_xg_performance_proxy(df)

    # Step 6h — Availability rate (structural placeholder)
    print("\n[Step 6h] Adding availability rate columns …")
    df = add_availability_rate(df)

    # Step 6i — Scheduling rest inequality (2020+ only)
    print("\n[Step 6i] Computing opponent rest days differential …")
    df = add_rest_days_diff(df, results_df)

    # Step 6j — Venue climate stress (tournament-level lookup)
    print("\n[Step 6j] Mapping venue climate stress …")
    df = add_venue_climate_stress(df)

    # Step 7 — assemble & save
    print("\n[Step 7] Assembling final dataset …")
    df = assemble_and_save(df)

    # Verification
    run_verification(df, elo_history)
    verify_form_no_leakage(df, results_df)


if __name__ == "__main__":
    main()
