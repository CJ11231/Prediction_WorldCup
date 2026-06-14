"""
train.py — World Cup exact-score prediction training pipeline.

Time-based split:
  Train : WC-1930 through WC-2014  (622 group-stage matches)
  Test  : WC-2018                  ( 48 group-stage matches)

Two independent LightGBM Poisson regressors are trained:
  model_a  →  team_a_score
  model_b  →  team_b_score

Goals are integer counts — Poisson objective models that distribution
directly and naturally prevents negative predictions.

LightGBM handles NaN natively (squad quality features are NaN for all
tournaments before WC-2014, which is expected and fine).

Cross-validation uses a walk-forward scheme: for each WC year T
(from WC-1990 onwards), train on all prior WC years, evaluate on T.
This mirrors the real prediction scenario and prevents future leakage.

Outputs:
  models/lgbm_team_a.pkl
  models/lgbm_team_b.pkl
"""

from __future__ import annotations

import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from scipy.stats import poisson
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import mean_squared_error

warnings.filterwarnings("ignore", category=UserWarning)

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT / "processed_training_data.csv"
MODELS_DIR = ROOT / "models"

# ---------------------------------------------------------------------------
# Feature columns
# ---------------------------------------------------------------------------
# Lean, leak-free feature set — Elo level/momentum, squad age profile,
# opponent-adjusted xG, real attack/defense ratings, and the Modern Midfield
# Control feature (2020+ only). No raw form, no modern-form EWMA, no proxies.
FEATURE_COLS = [
    # Elo level + differential
    "team_a_elo",
    "team_b_elo",
    "elo_diff",
    # Squad age profile (REAL; peak window 24–27)
    "team_a_squad_avg_age",
    "team_b_squad_avg_age",
    "team_a_peak_age_factor",
    "team_b_peak_age_factor",
    # Elo momentum (24-month velocity)
    "team_a_elo_velocity_24m",
    "team_b_elo_velocity_24m",
    # Opponent-adjusted xG proxy
    "team_a_xg_proxy",
    "team_b_xg_proxy",
    # Real attack / defense squad ratings (FIFA-era WCs)
    "team_a_attack_rating_squad",
    "team_b_attack_rating_squad",
    "team_a_defense_rating_squad",
    "team_b_defense_rating_squad",
    # Modern Midfield Control (2020+ rows only)
    "team_a_midfield_control_squad",
    "team_b_midfield_control_squad",
    # Fan attendance tier differential (dynamic: host=3, WC-winner/Elo≥1850=2, else 1)
    "fan_tier_diff",
    # xG performance proxy (2020+ only; NaN-safe for LightGBM)
    "team_a_xg_perf_proxy",
    "team_b_xg_perf_proxy",
    # Availability rate (1.0 for all historical rows; adjustable at 2026 inference)
    "team_a_availability_rate",
    "team_b_availability_rate",
    # Scheduling & environment features
    "opponent_rest_days_diff",   # team_a_rest_days − team_b_rest_days (0 pre-2020)
    "venue_climate_stress",      # 0=cool … 3=extreme heat+humidity
]

TARGET_A = "team_a_score"
TARGET_B = "team_b_score"

TEST_TOURNAMENT = "WC-2018"

MAX_GOALS = 8   # PMF truncation ceiling; P(goals > 8) ≈ 0 for any realistic lambda


# ---------------------------------------------------------------------------
# Poisson probability matrix + isotonic calibration layer
# ---------------------------------------------------------------------------

def poisson_3way(lambda_a: float, lambda_b: float) -> tuple[float, float, float]:
    """
    P(Win), P(Draw), P(Loss) for team_a via the bivariate Poisson PMF over
    all (i, j) goal combinations with i, j ≤ MAX_GOALS. Renormalized to sum to 1.
    """
    goals  = np.arange(MAX_GOALS + 1)
    joint  = np.outer(poisson.pmf(goals, lambda_a), poisson.pmf(goals, lambda_b))
    p_win  = float(np.tril(joint, k=-1).sum())
    p_draw = float(np.diag(joint).sum())
    p_loss = float(np.triu(joint, k=1).sum())
    total  = p_win + p_draw + p_loss
    return p_win / total, p_draw / total, p_loss / total


def fit_calibration_layer(
    oof_probs: np.ndarray,
    oof_outcomes: np.ndarray,
) -> dict[str, IsotonicRegression]:
    """
    Fit one IsotonicRegression per class on out-of-fold probability predictions.

    oof_probs    : (N, 3) — [p_win, p_draw, p_loss] from walk-forward CV
    oof_outcomes : (N, 3) — one-hot true outcomes

    Returns a dict keyed 'win' | 'draw' | 'loss', each an IsotonicRegression
    fit to map raw predicted probabilities onto empirically calibrated ones.
    Renormalization to sum-to-1 is handled at inference time by apply_calibration.
    """
    calibrators: dict[str, IsotonicRegression] = {}
    for k, name in enumerate(["win", "draw", "loss"]):
        ir = IsotonicRegression(out_of_bounds="clip")
        ir.fit(oof_probs[:, k], oof_outcomes[:, k])
        calibrators[name] = ir
    return calibrators


def apply_calibration(
    raw_probs: np.ndarray,
    calibrators: dict[str, IsotonicRegression],
) -> np.ndarray:
    """
    Apply per-class isotonic calibrators then renormalize rows to sum to 1.

    raw_probs : (N, 3) — uncalibrated [p_win, p_draw, p_loss]
    Returns   : (N, 3) — calibrated probabilities, each row sums to 1.
    """
    cal = np.column_stack([
        calibrators["win"].predict(raw_probs[:, 0]),
        calibrators["draw"].predict(raw_probs[:, 1]),
        calibrators["loss"].predict(raw_probs[:, 2]),
    ])
    row_sums = cal.sum(axis=1, keepdims=True)
    row_sums = np.where(row_sums == 0, 1.0, row_sums)
    return cal / row_sums


# ---------------------------------------------------------------------------
# LGBM hyperparameters — Poisson objective with strict regularization
# ---------------------------------------------------------------------------
# objective='poisson': models goal counts as a Poisson distribution.
#   - Predictions are always positive (no clipping needed for sign).
#   - Better calibrated for count data than MSE.
# Shallow trees + high min_child_samples heavily penalise overfitting.
LGBM_PARAMS = dict(
    objective="poisson",
    n_estimators=800,
    learning_rate=0.03,
    max_depth=3,
    num_leaves=7,
    min_child_samples=15,
    subsample=0.8,
    colsample_bytree=0.8,
    reg_alpha=0.5,
    reg_lambda=1.0,
    random_state=42,
    n_jobs=-1,
    verbose=-1,
)

# Walk-forward CV: evaluate on these test tournaments (train = all prior years)
CV_TEST_TOURNAMENTS = [
    "WC-1990", "WC-1994", "WC-1998", "WC-2002",
    "WC-2006", "WC-2010", "WC-2014",
]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.sqrt(mean_squared_error(y_true, y_pred)))


def exact_score_accuracy(
    y_true_a: np.ndarray,
    y_true_b: np.ndarray,
    y_pred_a: np.ndarray,
    y_pred_b: np.ndarray,
) -> float:
    """Fraction of matches where both rounded predictions equal both true scores."""
    pred_a = np.clip(np.round(y_pred_a).astype(int), 0, None)
    pred_b = np.clip(np.round(y_pred_b).astype(int), 0, None)
    correct = np.sum((pred_a == y_true_a.astype(int)) & (pred_b == y_true_b.astype(int)))
    return correct / len(y_true_a)


def outcome_accuracy(
    y_true_a: np.ndarray,
    y_true_b: np.ndarray,
    y_pred_a: np.ndarray,
    y_pred_b: np.ndarray,
) -> float:
    """Fraction of matches where the predicted winner/draw matches the actual result."""
    pred_a = np.clip(np.round(y_pred_a).astype(int), 0, None)
    pred_b = np.clip(np.round(y_pred_b).astype(int), 0, None)
    true_outcome = np.sign(y_true_a.astype(int) - y_true_b.astype(int))
    pred_outcome = np.sign(pred_a - pred_b)
    return float(np.mean(true_outcome == pred_outcome))


# ---------------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------------

def load_data() -> pd.DataFrame:
    df = pd.read_csv(DATA_PATH, parse_dates=["date"])
    print(f"Loaded {len(df)} rows × {len(df.columns)} cols from {DATA_PATH.name}")
    return df


def split_data(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Honest holdout (Finding 3): train STRICTLY on tournaments chronologically
    before WC-2018, isolating WC-2022 (a *future* tournament) from the holdout.
    Using `tournament_id != WC-2018` would have leaked WC-2022 into training."""
    test = df[df["tournament_id"] == TEST_TOURNAMENT].copy()
    test_date = test["date"].min()
    train = df[df["date"] < test_date].copy()          # excludes WC-2018 and WC-2022
    leaked = df[(df["date"] >= test_date) & (df["tournament_id"] != TEST_TOURNAMENT)]
    print(f"Train: {len(train)} rows  ({train['tournament_id'].nunique()} tournaments, "
          f"all chronologically before {TEST_TOURNAMENT})")
    print(f"Test : {len(test)} rows  ({TEST_TOURNAMENT})")
    print(f"Held out of holdout-train (future of test): "
          f"{sorted(leaked['tournament_id'].unique())}")
    return train, test


def train_model(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    target_name: str,
) -> LGBMRegressor:
    model = LGBMRegressor(**LGBM_PARAMS)
    model.fit(X_train, y_train)
    print(f"  Trained {target_name} — {LGBM_PARAMS['n_estimators']} trees, "
          f"Poisson objective, max_depth={LGBM_PARAMS['max_depth']}")
    return model


def walk_forward_cv(
    df: pd.DataFrame,
) -> tuple[np.ndarray, np.ndarray]:
    """Walk-forward cross-validation across WC tournaments.

    For each test tournament T in CV_TEST_TOURNAMENTS:
      train = all rows with tournament_id chronologically before T
      test  = rows in T
    Reports per-fold and mean metrics.

    Returns:
        oof_probs    : (N, 3) float array of [p_win, p_draw, p_loss] for every
                       OOF match — used to fit the isotonic calibration layer.
        oof_outcomes : (N, 3) float array of one-hot true outcomes.
    """
    # Ordered list of all tournaments in the data
    all_tournaments = (
        df.drop_duplicates("tournament_id")
        .sort_values("date")[["tournament_id"]]
        ["tournament_id"]
        .tolist()
    )

    fold_results:     list[dict]       = []
    oof_probs_list:   list[np.ndarray] = []
    oof_outcomes_list: list[np.ndarray] = []

    print(f"\n{'='*60}")
    print(" Walk-Forward Cross-Validation")
    print(f"{'='*60}")
    print(f"  {'Fold':<12} {'Train rows':>11} {'RMSE-A':>8} {'RMSE-B':>8} {'Exact%':>8} {'Outcome%':>10}")
    print(f"  {'-'*12} {'-'*11} {'-'*8} {'-'*8} {'-'*8} {'-'*10}")

    for test_tid in CV_TEST_TOURNAMENTS:
        if test_tid not in all_tournaments:
            continue
        test_idx = all_tournaments.index(test_tid)
        prior_tournaments = set(all_tournaments[:test_idx])

        train_fold = df[df["tournament_id"].isin(prior_tournaments)]
        test_fold = df[df["tournament_id"] == test_tid]

        if len(train_fold) < 20 or len(test_fold) == 0:
            continue

        X_tr = train_fold[FEATURE_COLS]
        X_te = test_fold[FEATURE_COLS]

        m_a = LGBMRegressor(**LGBM_PARAMS)
        m_b = LGBMRegressor(**LGBM_PARAMS)
        m_a.fit(X_tr, train_fold[TARGET_A])
        m_b.fit(X_tr, train_fold[TARGET_B])

        pred_a = m_a.predict(X_te)
        pred_b = m_b.predict(X_te)

        # Accumulate OOF Poisson probabilities for calibration layer fitting
        fold_probs = np.array([poisson_3way(la, lb) for la, lb in zip(pred_a, pred_b)])
        fold_outcomes = np.sign(
            test_fold[TARGET_A].values.astype(int) - test_fold[TARGET_B].values.astype(int)
        )
        fold_y_oh = np.zeros((len(test_fold), 3), dtype=float)
        fold_y_oh[fold_outcomes == 1,  0] = 1.0
        fold_y_oh[fold_outcomes == 0,  1] = 1.0
        fold_y_oh[fold_outcomes == -1, 2] = 1.0
        oof_probs_list.append(fold_probs)
        oof_outcomes_list.append(fold_y_oh)

        r_a = rmse(test_fold[TARGET_A].values, pred_a)
        r_b = rmse(test_fold[TARGET_B].values, pred_b)
        esa = exact_score_accuracy(
            test_fold[TARGET_A].values, test_fold[TARGET_B].values, pred_a, pred_b
        )
        oa = outcome_accuracy(
            test_fold[TARGET_A].values, test_fold[TARGET_B].values, pred_a, pred_b
        )

        fold_results.append({"rmse_a": r_a, "rmse_b": r_b, "exact": esa, "outcome": oa})
        print(
            f"  {test_tid:<12} {len(train_fold):>11} {r_a:>8.4f} {r_b:>8.4f} "
            f"{esa*100:>7.1f}% {oa*100:>9.1f}%"
        )

    if fold_results:
        mean_ra = np.mean([f["rmse_a"] for f in fold_results])
        mean_rb = np.mean([f["rmse_b"] for f in fold_results])
        mean_esa = np.mean([f["exact"] for f in fold_results])
        mean_oa = np.mean([f["outcome"] for f in fold_results])
        print(f"  {'':12} {'':>11} {'-'*8} {'-'*8} {'-'*8} {'-'*10}")
        print(
            f"  {'MEAN':<12} {'':>11} {mean_ra:>8.4f} {mean_rb:>8.4f} "
            f"{mean_esa*100:>7.1f}% {mean_oa*100:>9.1f}%"
        )
    print(f"{'='*60}\n")

    return np.vstack(oof_probs_list), np.vstack(oof_outcomes_list)


def evaluate(
    model_a: LGBMRegressor,
    model_b: LGBMRegressor,
    X_test: pd.DataFrame,
    y_test: pd.DataFrame,
    label: str = "Test",
) -> dict:
    pred_a = model_a.predict(X_test)
    pred_b = model_b.predict(X_test)

    metrics = {
        "rmse_a": rmse(y_test[TARGET_A].values, pred_a),
        "rmse_b": rmse(y_test[TARGET_B].values, pred_b),
        "exact_score_acc": exact_score_accuracy(
            y_test[TARGET_A].values, y_test[TARGET_B].values, pred_a, pred_b
        ),
        "outcome_acc": outcome_accuracy(
            y_test[TARGET_A].values, y_test[TARGET_B].values, pred_a, pred_b
        ),
    }

    print(f"\n{'='*50}")
    print(f" {label} Set Evaluation")
    print(f"{'='*50}")
    print(f"  RMSE  team_a_score : {metrics['rmse_a']:.4f} goals")
    print(f"  RMSE  team_b_score : {metrics['rmse_b']:.4f} goals")
    print(f"  Exact score acc    : {metrics['exact_score_acc']*100:.1f}%")
    print(f"  Outcome acc (W/D/L): {metrics['outcome_acc']*100:.1f}%")
    print(f"{'='*50}\n")
    return metrics


def print_predictions(
    model_a: LGBMRegressor,
    model_b: LGBMRegressor,
    X_test: pd.DataFrame,
    df_test: pd.DataFrame,
) -> None:
    pred_a = np.clip(np.round(model_a.predict(X_test)).astype(int), 0, None)
    pred_b = np.clip(np.round(model_b.predict(X_test)).astype(int), 0, None)

    results = df_test[["date", "team_a", "team_b", TARGET_A, TARGET_B]].copy()
    results["pred_a"] = pred_a
    results["pred_b"] = pred_b
    results["correct"] = (results["pred_a"] == results[TARGET_A]) & (
        results["pred_b"] == results[TARGET_B]
    )

    print("WC-2018 Group Stage Predictions vs Actuals:")
    print(f"{'Date':<12} {'Team A':<22} {'Team B':<22} {'Actual':>8} {'Predicted':>10} {'Hit':>5}")
    print("-" * 85)
    for _, r in results.iterrows():
        actual = f"{int(r[TARGET_A])}-{int(r[TARGET_B])}"
        predicted = f"{r['pred_a']}-{r['pred_b']}"
        hit = "✓" if r["correct"] else ""
        print(
            f"{str(r['date'].date()):<12} {r['team_a']:<22} {r['team_b']:<22} "
            f"{actual:>8} {predicted:>10} {hit:>5}"
        )


def save_models(model_a: LGBMRegressor, model_b: LGBMRegressor) -> None:
    MODELS_DIR.mkdir(exist_ok=True)
    path_a = MODELS_DIR / "lgbm_team_a.pkl"
    path_b = MODELS_DIR / "lgbm_team_b.pkl"
    joblib.dump(model_a, path_a)
    joblib.dump(model_b, path_b)
    print(f"Saved: {path_a}")
    print(f"Saved: {path_b}")


def save_calibrators(calibrators: dict) -> None:
    MODELS_DIR.mkdir(exist_ok=True)
    path = MODELS_DIR / "prob_calibrators.pkl"
    joblib.dump(calibrators, path)
    print(f"Saved: {path}")


def print_feature_importance(
    model_a: LGBMRegressor,
    model_b: LGBMRegressor,
    feature_names: list[str],
) -> None:
    imp_a = pd.Series(model_a.feature_importances_, index=feature_names).sort_values(ascending=False)
    imp_b = pd.Series(model_b.feature_importances_, index=feature_names).sort_values(ascending=False)

    print("\nTop-10 Feature Importances (team_a model):")
    for feat, val in imp_a.head(10).items():
        bar = "█" * int(val / imp_a.max() * 30)
        print(f"  {feat:<30} {val:>6.0f}  {bar}")

    print("\nTop-10 Feature Importances (team_b model):")
    for feat, val in imp_b.head(10).items():
        bar = "█" * int(val / imp_b.max() * 30)
        print(f"  {feat:<30} {val:>6.0f}  {bar}")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main() -> None:
    print("\n=== World Cup Score Prediction — Training Pipeline ===\n")

    # 1. Load
    df = load_data()

    # 2. Honest holdout split (train strictly before WC-2018; Finding 3)
    holdout_train, holdout_test = split_data(df)

    # 3. Walk-forward CV — also collects OOF probabilities for calibration fitting
    oof_probs, oof_outcomes = walk_forward_cv(df)

    # 3b. Fit isotonic calibration layer on OOF predictions and persist it
    print("Fitting isotonic calibration layer on walk-forward OOF predictions...")
    calibrators = fit_calibration_layer(oof_probs, oof_outcomes)
    print(f"  Calibration layer fitted on {len(oof_probs)} OOF match predictions.\n")

    # 4. Honest holdout evaluation — models trained ONLY on pre-2018 tournaments
    print("Training holdout models on pre-2018 tournaments only...")
    hold_a = train_model(holdout_train[FEATURE_COLS], holdout_train[TARGET_A], TARGET_A)
    hold_b = train_model(holdout_train[FEATURE_COLS], holdout_train[TARGET_B], TARGET_B)
    evaluate(hold_a, hold_b, holdout_test[FEATURE_COLS], holdout_test,
             label=f"Holdout ({TEST_TOURNAMENT}, pre-2018 train)")
    print_predictions(hold_a, hold_b, holdout_test[FEATURE_COLS], holdout_test)

    # 5. Final DEPLOYMENT models — retrained on ALL tournaments (incl. WC-2018/2022)
    #    so the 2026 simulators benefit from every available modern match.
    print("\nTraining final deployment models on the full dataset...")
    X_full = df[FEATURE_COLS]
    model_a = train_model(X_full, df[TARGET_A], TARGET_A)
    model_b = train_model(X_full, df[TARGET_B], TARGET_B)
    evaluate(model_a, model_b, X_full, df, label="Full-data fit (in-sample sanity)")

    # 6. Feature importance (from the deployed models)
    print_feature_importance(model_a, model_b, FEATURE_COLS)

    # 7. Save deployment models and calibration layer
    print()
    save_models(model_a, model_b)
    save_calibrators(calibrators)

    print("\nDone.")


if __name__ == "__main__":
    main()
