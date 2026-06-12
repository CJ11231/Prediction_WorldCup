# 2026 FIFA World Cup Prediction System

Every four years I end up watching too much football and convincing myself I can predict the results better than a gut feeling. This time I actually built something to try. This project runs a full end-to-end machine learning pipeline — from raw historical match data all the way to a predicted bracket for the 2026 World Cup.

The short version: **Brazil wins it**, beating France in the final, with Portugal taking third.

---

## What it does

The pipeline has five main stages:

1. **Feature engineering** — Builds sequential Elo ratings across 49,000+ international matches dating back to 1872, then layers in rolling form features, 2020+ quality-weighted EWMA form, squad age profiles, and 24-month Elo velocity (momentum).

2. **Model training** — Trains two independent LightGBM Poisson regressors (one predicting goals for team A, one for team B) on World Cup group-stage data from 1930–2022. Walk-forward cross-validation across 7 World Cup years keeps it honest.

3. **Group stage simulation** — Simulates all 72 group matches matchday-by-matchday. After each round of 24 games, every team's form state is updated so Matchday 2 and 3 predictions actually reflect what happened in Matchday 1. Group standings, GD tiebreakers, and the best-8-third-place rankings are all handled.

4. **Knockout simulation** — Takes the Round of 32 bracket (built using FIFA's actual pairing rules) and simulates through to the Final. Draws in knockout rounds are resolved via Elo-weighted penalty shootout probability.

5. **Visualisation** — Renders a group standings dashboard and a full bracket diagram.

---

## Results

| | |
|---|---|
| 🏆 Champion | **Brazil** |
| 🥈 Runner-Up | **France** |
| 🥉 Third Place | **Portugal** |

### Group Stage Dashboard

![Group Stage Results](visuals/world_cup_2026_groups.png)

### Full Bracket

![Tournament Bracket](visuals/world_cup_2026_bracket.png)

---

## How to run it

You'll need Python 3.10+ and the dependencies below. Clone the repo and run the scripts in order — each one feeds into the next.

```bash
pip install lightgbm scikit-learn pandas numpy joblib matplotlib
```

```bash
# 1. Build features and training data
python src/feature_engineering.py

# 2. Train the models
python src/train.py

# 3. Simulate the group stage (writes group_stage_results.json + Markdown report)
python src/simulate_2026_world_cup.py

# 4. Simulate the knockout stage (writes bracket_results.json)
python src/simulate_knockout_stage.py

# 5. Generate the visuals
python src/generate_visuals.py
```

The group stage report lands at `reports/wc2026_group_stage.md`. The two PNGs go into `visuals/`.

---

## Project structure

```
World_Cup_Project/
│
├── src/
│   ├── feature_engineering.py        # Elo + form + squad features
│   ├── train.py                      # LightGBM Poisson training + CV
│   ├── simulate_2026_world_cup.py    # Group stage simulation (live momentum)
│   ├── simulate_knockout_stage.py    # Knockout bracket simulation
│   └── generate_visuals.py          # PNG dashboard + bracket diagram
│
├── models/
│   ├── lgbm_team_a.pkl               # Trained model (team A goals)
│   └── lgbm_team_b.pkl               # Trained model (team B goals)
│
├── data/
│   └── squad_player_features_2026.csv   # 2026 squad profiles per team
│
├── International_football results/
│   ├── results.csv                   # 49,000+ international results (1872–2026)
│   ├── shootouts.csv
│   ├── goalscorers.csv
│   └── former_names.csv
│
├── International Football Match_Features/
│   ├── teams_form.csv
│   ├── teams_match_features.csv
│   └── player_aggregates.csv
│
├── Comprehensive Database on the World Cup/
│   └── (full historical WC match/player/squad data)
│
├── visuals/
│   ├── world_cup_2026_groups.png
│   ├── world_cup_2026_bracket.png
│   ├── group_stage_results.json
│   └── bracket_results.json
│
├── reports/
│   └── wc2026_group_stage.md         # Full group stage predictions
│
└── processed_training_data.csv       # Assembled training dataset
```

---

## Modelling approach

### Elo ratings

Elo is computed sequentially across all 49,405 matches in the dataset. K-factors are variable: K=40 for a team's first 30 matches, dropping to K=20 once established. Tournament weight multipliers scale the effective K — World Cup matches carry 1.5×, qualifiers 1.25×, friendlies 0.5×. Goal difference adds another multiplier on top of that, and penalty shootout winners get a small bonus (10% of the effective K).

For the 2026 simulation, Elo values are lightly compressed toward the mean (a 75/25 blend of raw and neutral Elo) to reduce the model seeing extreme outlier ratings it wasn't trained on.

### Form features

Two layers of form are used:

- **Rolling form** — 5-match rolling averages for goals scored/conceded and win rate, computed strictly from matches before each fixture date (no leakage).

- **Modern form (2020+)** — Quality-weighted EWMA covering only matches from January 2020 onwards. The quality weight is `clamp(opponent_Elo / 1600, 0.5, 2.0)`, so scoring against a 1900-Elo side counts for twice as much as scoring against a 1200-Elo side. Three features come out: EWMA goals scored (quality-adjusted), EWMA goals conceded (raw), and EWMA clean-sheet rate (quality-adjusted). EWMA span = 10.

### Live tournament momentum

The group stage is simulated three rounds at a time. After each matchday, the modern form EWMA is updated based on the predicted results, so Matchday 2 predictions reflect the simulated Matchday 1 outcomes. The same compounding continues through the knockout stage.

### Scoreline generation

Raw model outputs are Poisson expected goals (lambdas). These get translated to integer scorelines using a deterministic rule: if the difference between the two lambdas is less than 0.25, it's called a draw; otherwise the higher lambda team wins. Rounding is enforced to match the win/draw/loss direction.

---

## Data sources

- **International results** — international football results database (1872–2026)
- **World Cup database** — comprehensive historical WC match and squad data
- **2026 squad profiles** — manually assembled squad quality estimates for all 48 qualified teams

---

*Elo ratings computed through June 10 2026. Predictions represent the model's best estimate based on pre-tournament form — not a guarantee that Brazil will actually win (but it wouldn't surprise me).*
