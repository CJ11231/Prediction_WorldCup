# 2026 FIFA World Cup Prediction System

A machine-learning pipeline that predicts exact scorelines for every 2026 FIFA World Cup match — from the opening group-stage fixtures all the way to the Final.

---

## Architecture Overview

```
International results (1872–2026)      WC database (1930–2018) + WC 2022 from results.csv
            │                                          │
            ▼                                          ▼
  Sequential Elo Computation      Squad/Form + Modern Form Feature Engineering
  (49,405 matches, K=40/20)       • Squad size, FIFA ratings, rolling form
            │                     • 2020+ Quality-weighted EWMA
            │                       – Scores & clean sheets vs Elo 1800+ teams
            │                         weighted up to 2x for quality opposition
            └──────────────────┬───────────────────────┘
                               ▼
                  processed_training_data.csv
                   (718 group-stage rows, 20 tournaments)
                               │
                               ▼
            LightGBM Poisson Regressor × 2
              model_a → team_a_score
              model_b → team_b_score
              (walk-forward CV, WC 1930–2014 train)
              Modern form feature in top-10 importances
                               │
                               ▼
          2026 Group Stage Simulation (72 matches)
          Live momentum: EWMA form updated after each matchday
          → Group standings + 3rd-place ranking
          → Round of 32 bracket (FIFA pairing rules)
                               │
                               ▼
          Knockout Stage Simulation (R32 → Final)
          Live momentum: EWMA compounded after every knockout win
          Draw resolution via Elo-weighted penalty shootout
                               │
                               ▼
      Group Dashboard (4×3 grid) + Tournament Bracket Visualization
```

---

## Pipeline Scripts

| Script | Purpose |
|--------|---------|
| `src/feature_engineering.py` | Builds sequential Elo history + squad/form features → `processed_training_data.csv` |
| `src/train.py` | Trains two LightGBM Poisson regressors with walk-forward CV |
| `src/simulate_2026_world_cup.py` | Simulates all 72 group-stage matches with live momentum; outputs standings + R32 bracket |
| `src/simulate_knockout_stage.py` | Simulates R32 → Final using trained models + live form compounding + Elo draw resolution |
| `src/generate_visuals.py` | Renders group standings dashboard, bracket tree diagram, and this README |

---

## Modelling Approach

### Sequential Elo Ratings
- Computed over **49,405 international results** from 1872 to June 10, 2026
- Variable K-factor: K=40 (first 30 matches), K=20 (established teams)
- Tournament weight multipliers: World Cup ×1.5 · WC Qualifier ×1.25 · Major Cup ×1.0 · Friendly ×0.5
- Goal-difference multiplier (GD=1→1.0, GD=2→1.5, GD=3→1.75, GD≥4→1.75+(GD−3)/8)
- Shootout bonus: 10% of effective K applied to the penalties winner

### Modern Form Features (2020+ Quality-Weighted EWMA)
- Only matches from **January 1, 2020 onwards** contribute to these features
- **Quality weight** = `clamp(opponent_Elo / 1600, 0.5, 2.0)` — beating a 1900-Elo side is worth twice as much as beating a 1200-Elo side
- Three features per team: EWMA goals scored (quality-adjusted), EWMA goals conceded (raw), EWMA clean-sheet rate (quality-adjusted)
- EWMA span = 10 matches (half-life ≈ 7 matches)
- WC 2022 group stage added to training data so the model learns from these features

### Live Tournament Momentum
- Group stage simulated **matchday-by-matchday** (3 rounds of 24 games each)
- After each matchday, every team's quality-weighted EWMA is updated from the predicted results
- Knockout stage continues compounding: each win updates the team's EWMA before their next match
- Alpha ≈ 0.182 per match — a dominant 3-match run visibly shifts subsequent predictions

### LightGBM Poisson Regressors
- `objective='poisson'` — directly models goal counts; predictions always positive
- Two independent models: one for team A goals, one for team B goals
- Regularised: `max_depth=3`, `num_leaves=7`, `min_child_samples=15`, `learning_rate=0.03`
- Train / test split: WC 1930–2022 (train, 19 tournaments) · WC 2018 (holdout)
- Walk-forward cross-validation across 7 World Cup years (1990–2014)

### Knockout Draw Resolution
When the Poisson models predict a draw in a knockout match:
- Elo-based win probability: `P(A wins) = 1 / (1 + 10^((Elo_B − Elo_A) / 400))`
- A single Bernoulli sample determines the penalty-shootout winner
- Displayed as `X–X (pens)` in the bracket

---

## 2026 Predicted Results

| Position | Team |
|----------|------|
| 🏆 Champion | **Spain** |
| 🥈 Runner-Up | **France** |
| 🥉 Third Place | **Colombia** |

---

## Group Stage Dashboard

![2026 World Cup Group Stage](visuals/world_cup_2026_groups.png)

---

## Bracket Visualization

![2026 World Cup Bracket](visuals/world_cup_2026_bracket.png)

---

## Key Files

```
World_Cup_Project/
├── src/
│   ├── feature_engineering.py
│   ├── train.py
│   ├── simulate_2026_world_cup.py
│   ├── simulate_knockout_stage.py
│   └── generate_visuals.py
├── models/
│   ├── lgbm_team_a.pkl
│   └── lgbm_team_b.pkl
├── reports/
│   └── wc2026_group_stage.md
├── visuals/
│   ├── bracket_results.json
│   ├── group_stage_results.json
│   ├── world_cup_2026_groups.png
│   └── world_cup_2026_bracket.png
└── processed_training_data.csv
```

---

*Generated by `src/generate_visuals.py` — model trained on WC data 1930–2022 with 2020+ quality-weighted modern form features and live tournament momentum compounding; Elo ratings computed through June 10 2026.*
