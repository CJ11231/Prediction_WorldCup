# 2026 FIFA World Cup Prediction System

A full machine-learning pipeline that predicts exact scorelines for every 2026 FIFA World Cup match — from the opening group-stage fixtures all the way through the Final — using sequential Elo ratings, LightGBM Poisson regression, a CV-validated ensemble blend, and live in-tournament momentum tracking.

---

## Predicted Results

| Position | Team |
|----------|------|
| 🏆 Champion | **Spain** |
| 🥈 Runner-Up | **France** |
| 🥉 Third Place | **Portugal** |

---

## Group Stage Dashboard

![2026 World Cup Group Stage](visuals/world_cup_2026_groups.png)

---

## Bracket

![2026 World Cup Bracket](visuals/world_cup_2026_bracket.png)

---

## Architecture

```
International results (1872–2026)      WC match database (1930–2022)
  49,405 matches · 336 teams                 718 group-stage rows
            │                                       │
            ▼                                       ▼
  Sequential Elo Computation           Feature Engineering Pipeline
  K=40 (new) / K=20 (established)     • Squad size + FIFA player ratings
  Tournament weight multipliers        • Rolling 5-match form averages
  GD multiplier · Shootout bonus       • 2020+ Quality-weighted EWMA form
  Elo recency compression (×0.75)        – Goals/clean-sheets vs Elo-weighted
            │                            – Match importance scaling (WC=1.0 …
            │                              Friendly=0.15) before EWMA update
            │                          • 24-month Elo velocity
            │                          • Opponent-adjusted xG proxy
            │                          • Fan attendance tier (host/elite/std)
            │                          • xG performance proxy (2020+)
            │                          • Scheduling rest inequality (2020+)
            │                          • Venue climate stress (0–3 scale)
            └──────────────────┬──────────────────────────────┘
                               ▼
                  processed_training_data.csv
                    718 rows · 58 features · 20 WC tournaments
                               │
                               ▼
            LightGBM Poisson Regressor × 2
              model_a → team_a_score λ
              model_b → team_b_score λ
              Poisson objective · max_depth=3 · 800 trees
              Walk-forward CV (WC 1990–2014, 7 folds)
              Isotonic calibration layer fitted on OOF probabilities
                               │
                               ▼
          Ensemble Blend (α=0.70, CV-validated)
          p_final = 0.30 × p_LightGBM + 0.70 × p_Elo-formula
          CV Brier improvement: +0.023 vs pure LightGBM
                               │
                               ▼
          2026 Group Stage Simulation (72 matches, 12 groups)
          Live momentum: importance-weighted EWMA updated per matchday
          Scheduling rest differential computed per match
          Venue climate stress mapped per group host city
          → Group standings + 3rd-place matrix + Round of 32 bracket
                               │
                               ▼
          Knockout Stage (R32 → R16 → QF → SF → Final)
          Live form compounds after every match
          Draws resolved via Elo-weighted penalty shootout
                               │
                               ▼
      Group Dashboard (4×3 grid) · Bracket Diagram · Markdown report
```

---

## Pipeline Scripts

| Script | Purpose |
|--------|---------|
| `src/feature_engineering.py` | Builds Elo history + all feature columns → `processed_training_data.csv` |
| `src/train.py` | Trains two Poisson regressors; walk-forward CV; isotonic calibration |
| `src/ablation_elo_only.py` | Diagnostic: full 22-feature vs 5-feature Elo-only ablation across CV folds |
| `src/blend_ensemble.py` | Sweeps α ∈ [0, 1] to find CV-optimal LightGBM × Elo blend weight |
| `src/verify_calibration.py` | WC-2022 out-of-sample backtest + reliability diagram |
| `src/generate_advanced_lookups.py` | Hardcoded climate stress & group→city mappings for 2026 inference |
| `src/simulate_2026_world_cup.py` | Group stage simulator: matchday-by-matchday live momentum + new env features |
| `src/simulate_knockout_stage.py` | Knockout stage: R32 through Final with compounding live form |
| `src/generate_visuals.py` | Renders group dashboard, bracket diagram, and README |

---

## Modelling Approach

### 1. Sequential Elo Ratings

Computed over **49,405 international results** from 1872 through June 10, 2026:

- **Variable K-factor:** K=40 for the first 30 appearances, K=20 thereafter
- **Tournament multipliers:** World Cup ×1.5 · WC Qualifier ×1.25 · Continental Cup ×1.0 · Friendly ×0.5
- **Goal-difference multiplier:** GD=1→1.0, GD=2→1.5, GD=3→1.75, GD≥4→1.75+(GD−3)/8
- **Shootout bonus:** 10% of effective K applied to the penalty winner
- **Recency compression:** `elo_feature = raw_elo × 0.75 + 1500 × 0.25` — applied identically at training and 2026 inference to eliminate train/serve skew

### 2. Feature Set (24 model features)

| Group | Features |
|-------|----------|
| Elo level | `team_a_elo`, `team_b_elo`, `elo_diff` |
| Elo momentum | `team_a_elo_velocity_24m`, `team_b_elo_velocity_24m` |
| Squad age | `team_a/b_squad_avg_age`, `team_a/b_peak_age_factor` |
| Squad quality | `team_a/b_attack_rating_squad`, `team_a/b_defense_rating_squad` |
| Midfield | `team_a/b_midfield_control_squad` (2020+ only) |
| Form | `team_a/b_xg_proxy`, `team_a/b_xg_perf_proxy` (2020+) |
| Crowd | `fan_tier_diff` (host=3, WC-winner/Elo≥1850=2, else 1) |
| Availability | `team_a/b_availability_rate` |
| **Scheduling** | **`opponent_rest_days_diff`** (team_a rest − team_b rest, days; 2020+) |
| **Environment** | **`venue_climate_stress`** (0=cool … 3=extreme heat+humidity) |

### 3. Match Importance Weighting in EWMA Form

The 2020+ quality-weighted EWMA form tracker scales all goal metrics by a **competitive intensity coefficient** before the EWMA update, so a friendly 0-0 draw does not flush accumulated WC-qualifying signal:

| Competition | Importance Weight |
|-------------|:-----------------:|
| FIFA World Cup | 1.00 |
| Continental tournaments (Euros, Copa América, AFCON, …) | 0.85 |
| World Cup / continental qualifiers | 0.60 |
| Nations League | 0.40 |
| International friendlies | 0.15 |

### 4. Venue Climate Stress

A tournament-level (historical) and group-level (2026) index on a 0–3 scale based on host-city June–July wet-bulb heat and humidity:

| Score | Conditions | 2026 Examples |
|-------|-----------|---------------|
| 3 | Extreme heat + humidity | Houston · Miami · Monterrey |
| 2 | Hot / humid summer | Atlanta · New York · Dallas · Mexico City |
| 1 | Warm, manageable | Los Angeles · Kansas City · Guadalajara |
| 0 | Cool / comfortable | Vancouver · Seattle · Toronto · San Francisco |

Historical mappings: Qatar 2022 = 3, USA 1994 / Korea-Japan 2002 / Brazil 2014 = 2, most European hosts = 1.

### 5. CV-Validated Ensemble Blend

`src/blend_ensemble.py` sweeps α ∈ [0, 1] in steps of 0.05 and evaluates:

```
p_blend = (1 − α) × p_LightGBM + α × p_Elo-formula
```

across 7-fold walk-forward CV and the WC-2022 holdout:

| α | CV Brier | WC-22 Brier | WC-22 Skill |
|---|----------|-------------|-------------|
| 0.00 (pure LightGBM) | 0.6172 | 0.6685 | −0.003 |
| 0.60 (CV-optimal) | 0.5931 | 0.6259 | +0.061 |
| **0.70 (selected)** | **0.5934** | **0.6210** | **+0.069** |
| 1.00 (pure Elo) | 0.6021 | 0.6102 | +0.085 |

**α=0.70** adopted for defensive robustness: the CV loss surface is flat from α=0.55–0.70, and leaning heavier on Elo protects against single-tournament LightGBM outlier variance confirmed in the feature ablation.

### 6. Isotonic Calibration Layer

Fitted on 312 out-of-fold (WC-1990–WC-2014) probability predictions using per-class isotonic regression. Persisted to `models/prob_calibrators.pkl` and verified against WC-2022.

### 7. Live Tournament Momentum

Group stage simulated **matchday-by-matchday** (3 rounds of 24 matches):

- Each team's quality-weighted EWMA form is updated from predicted results after every matchday
- Importance weighting applies to simulated match goals at `WC importance = 1.0`
- Scheduling rest tracker seeded from each team's last competitive match before June 12, 2026; updated live after each matchday
- Knockout stage continues compounding: a hot streak measurably shifts subsequent predictions via the EWMA span-25 tracker (α ≈ 0.077)

---

## Diagnostic Scripts

### Feature Ablation (`src/ablation_elo_only.py`)

Compares the full 24-feature model against a trimmed 5-feature Elo-only baseline and the raw Elo-formula across 7 CV folds and WC-2022:

| Model | CV Brier | WC-22 Brier | WC-22 Skill |
|-------|----------|-------------|-------------|
| Full LightGBM (24 features) | 0.6179 | 0.6685 | −0.003 |
| Trimmed / Elo-only (5 features) | 0.6386 | 0.6758 | −0.014 |
| Elo-formula baseline | 0.6014 | 0.6102 | +0.085 |

CV mean Δ (Full LightGBM − Elo-formula) = +0.016 over 7 folds — not a systematic gap (LightGBM wins only 3/7 folds), confirming PATH B: ensemble blend rather than Dixon-Coles correction.

### Calibration Verification (`src/verify_calibration.py`)

Out-of-sample reliability diagram on WC-2022 showing isotonic calibration layer post-processing.

---

## Knockout Draw Resolution

When the ensemble probabilities select a draw in a knockout match:

```
P(team_a wins penalties) = 1 / (1 + 10^((Elo_B − Elo_A) / 400))
```

The higher-Elo team advances. Score displayed as `X–X (pens)`.

---

## Reproducibility

Run the full pipeline in order:

```bash
python src/feature_engineering.py     # → processed_training_data.csv (718 × 58)
python src/train.py                   # → models/lgbm_team_a.pkl, lgbm_team_b.pkl
python src/simulate_knockout_stage.py # → visuals/group_stage_results.json + bracket_results.json
python src/generate_visuals.py        # → visuals/world_cup_2026_groups.png + bracket.png
```

Diagnostic / analysis scripts (optional, do not modify trained models):

```bash
python src/ablation_elo_only.py   # feature ablation report
python src/blend_ensemble.py      # α-sweep ensemble analysis
python src/verify_calibration.py  # WC-2022 calibration check
```

---

## Key Files

```
World_Cup_Project/
├── src/
│   ├── feature_engineering.py        # Elo + all 58-column feature pipeline
│   ├── generate_advanced_lookups.py  # Climate stress & city→group mappings
│   ├── train.py                      # LightGBM training + calibration
│   ├── ablation_elo_only.py          # Diagnostic: full vs Elo-only ablation
│   ├── blend_ensemble.py             # Diagnostic: α sweep
│   ├── verify_calibration.py         # Diagnostic: WC-2022 calibration
│   ├── simulate_2026_world_cup.py    # Group stage simulator
│   ├── simulate_knockout_stage.py    # Knockout simulator
│   └── generate_visuals.py           # PNG outputs + README
├── models/
│   ├── lgbm_team_a.pkl               # Deployment model (team_a goals)
│   ├── lgbm_team_b.pkl               # Deployment model (team_b goals)
│   └── prob_calibrators.pkl          # Isotonic calibration layer
├── reports/
│   └── wc2026_group_stage.md         # Markdown group-stage report
├── visuals/
│   ├── world_cup_2026_groups.png     # Group standings dashboard
│   ├── world_cup_2026_bracket.png    # Full tournament bracket
│   ├── model_calibration_reliability.png
│   ├── group_stage_results.json
│   └── bracket_results.json
├── data/
│   └── squad_player_features_2026.csv
└── processed_training_data.csv       # 718 rows × 58 columns
```

---

*Elo ratings computed through June 10, 2026. Ensemble blend (α=0.70) CV-validated across WC-1990–WC-2014. All group-stage and knockout simulations use live quality-weighted EWMA momentum with match importance scaling.*
