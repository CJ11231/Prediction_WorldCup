"""
ablation_elo_only.py — Feature Ablation Experiment
====================================================
Compares the full LightGBM feature set against a trimmed Elo-only feature
set across two evaluation surfaces:

  1. Walk-forward CV  (WC-1990 → WC-2014, same 7 folds as train.py)
  2. WC-2022 holdout  (train strictly before 2022-11-20, test 48 matches)

Neither the saved model files (models/) nor any source file is modified.
All models are trained in memory for this diagnostic only.

Usage:
    python src/ablation_elo_only.py
"""

from __future__ import annotations

import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor

_SRC = Path(__file__).resolve().parent
sys.path.insert(0, str(_SRC))
from train import (  # noqa: E402
    FEATURE_COLS,
    LGBM_PARAMS,
    TARGET_A,
    TARGET_B,
    CV_TEST_TOURNAMENTS,
    poisson_3way,
    rmse,
    exact_score_accuracy,
    outcome_accuracy,
)

warnings.filterwarnings("ignore", category=UserWarning)

# ---------------------------------------------------------------------------
# Paths & constants
# ---------------------------------------------------------------------------
ROOT      = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT / "processed_training_data.csv"

WC2022_CUTOFF = pd.Timestamp("2022-11-20")

TRIMMED_FEATURE_COLS = [
    "team_a_elo",
    "team_b_elo",
    "elo_diff",
    "team_a_elo_velocity_24m",
    "team_b_elo_velocity_24m",
]


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------

def multiclass_brier(y_true_onehot: np.ndarray, y_prob: np.ndarray) -> float:
    return float(np.mean(np.sum((y_true_onehot - y_prob) ** 2, axis=1)))


def multiclass_logloss(y_true_onehot: np.ndarray, y_prob: np.ndarray) -> float:
    eps = 1e-15
    p = np.clip(y_prob, eps, 1 - eps)
    return float(-np.mean(np.sum(y_true_onehot * np.log(p), axis=1)))


def make_onehot(score_a: np.ndarray, score_b: np.ndarray) -> np.ndarray:
    outcomes = np.sign(score_a.astype(int) - score_b.astype(int))
    y = np.zeros((len(score_a), 3), dtype=float)
    y[outcomes == 1,  0] = 1.0
    y[outcomes == 0,  1] = 1.0
    y[outcomes == -1, 2] = 1.0
    return y


# ---------------------------------------------------------------------------
# Elo-only formula baseline (same as verify_calibration.py)
# ---------------------------------------------------------------------------

def elo_3way(elo_a: float, elo_b: float) -> tuple[float, float, float]:
    e_a    = 1.0 / (1.0 + 10.0 ** ((elo_b - elo_a) / 400.0))
    p_draw = 0.30 * 2.0 * min(e_a, 1.0 - e_a)
    p_win  = e_a  * (1.0 - p_draw)
    p_loss = (1.0 - e_a) * (1.0 - p_draw)
    total  = p_win + p_draw + p_loss
    return p_win / total, p_draw / total, p_loss / total


# ---------------------------------------------------------------------------
# Per-fold metric bundle
# ---------------------------------------------------------------------------

def fold_metrics(
    train_fold: pd.DataFrame,
    test_fold: pd.DataFrame,
    feat_cols: list[str],
) -> dict:
    m_a = LGBMRegressor(**LGBM_PARAMS)
    m_b = LGBMRegressor(**LGBM_PARAMS)
    m_a.fit(train_fold[feat_cols], train_fold[TARGET_A])
    m_b.fit(train_fold[feat_cols], train_fold[TARGET_B])

    pred_a = m_a.predict(test_fold[feat_cols])
    pred_b = m_b.predict(test_fold[feat_cols])

    probs   = np.array([poisson_3way(la, lb) for la, lb in zip(pred_a, pred_b)])
    y_oh    = make_onehot(test_fold[TARGET_A].values, test_fold[TARGET_B].values)

    return {
        "rmse_a":   rmse(test_fold[TARGET_A].values, pred_a),
        "rmse_b":   rmse(test_fold[TARGET_B].values, pred_b),
        "exact":    exact_score_accuracy(
                        test_fold[TARGET_A].values, test_fold[TARGET_B].values,
                        pred_a, pred_b),
        "outcome":  outcome_accuracy(
                        test_fold[TARGET_A].values, test_fold[TARGET_B].values,
                        pred_a, pred_b),
        "brier":    multiclass_brier(y_oh, probs),
        "logloss":  multiclass_logloss(y_oh, probs),
        "n":        len(test_fold),
    }


# ---------------------------------------------------------------------------
# Walk-forward CV (both feature sets in parallel)
# ---------------------------------------------------------------------------

def elo_fold_metrics(te: pd.DataFrame) -> dict:
    probs = np.array([
        elo_3way(ea, eb)
        for ea, eb in zip(te["team_a_elo"].values, te["team_b_elo"].values)
    ])
    y_oh = make_onehot(te[TARGET_A].values, te[TARGET_B].values)
    return {
        "brier":   multiclass_brier(y_oh, probs),
        "logloss": multiclass_logloss(y_oh, probs),
        "n":       len(te),
    }


def run_walkforward_cv(df: pd.DataFrame) -> tuple[list[dict], list[dict], list[dict]]:
    all_tournaments = (
        df.drop_duplicates("tournament_id")
        .sort_values("date")["tournament_id"]
        .tolist()
    )

    full_results:    list[dict] = []
    trimmed_results: list[dict] = []
    elo_results:     list[dict] = []

    hdr = (
        f"  {'Fold':<10} "
        f"{'N':>4} "
        f"{'FULL':^18} "
        f"{'TRIMMED':^18} "
        f"{'ELO-FORMULA':^18} "
        f"{'Δ Full-Elo':>11} "
        f"{'Δ Trim-Elo':>11}"
    )
    sub = (
        f"  {'':<10} "
        f"{'':>4} "
        f"{'Brier':>8} {'LogLoss':>9}  "
        f"{'Brier':>8} {'LogLoss':>9}  "
        f"{'Brier':>8} {'LogLoss':>9}  "
        f"{'Brier':>11} "
        f"{'Brier':>11}"
    )
    sep = "=" * len(sub)

    print(f"\n{sep}")
    print(" Walk-Forward CV — Full vs. Trimmed vs. Elo-Formula Baseline")
    print(sep)
    print(hdr)
    print(sub)
    print("-" * len(sub))

    for test_tid in CV_TEST_TOURNAMENTS:
        if test_tid not in all_tournaments:
            continue
        idx   = all_tournaments.index(test_tid)
        prior = set(all_tournaments[:idx])
        tr    = df[df["tournament_id"].isin(prior)]
        te    = df[df["tournament_id"] == test_tid]
        if len(tr) < 20 or len(te) == 0:
            continue

        f = fold_metrics(tr, te, FEATURE_COLS)
        t = fold_metrics(tr, te, TRIMMED_FEATURE_COLS)
        e = elo_fold_metrics(te)
        full_results.append(f)
        trimmed_results.append(t)
        elo_results.append(e)

        delta_full = f["brier"] - e["brier"]
        delta_trim = t["brier"] - e["brier"]

        print(
            f"  {test_tid:<10} "
            f"{f['n']:>4} "
            f"{f['brier']:>8.4f} {f['logloss']:>9.4f}  "
            f"{t['brier']:>8.4f} {t['logloss']:>9.4f}  "
            f"{e['brier']:>8.4f} {e['logloss']:>9.4f}  "
            f"{delta_full:>+11.4f} "
            f"{delta_trim:>+11.4f}"
        )

    def mean_col(results: list[dict], key: str) -> float:
        return float(np.mean([r[key] for r in results]))

    print("-" * len(sub))
    f_m = {k: mean_col(full_results, k)    for k in ["brier","logloss"]}
    t_m = {k: mean_col(trimmed_results, k) for k in ["brier","logloss"]}
    e_m = {k: mean_col(elo_results, k)     for k in ["brier","logloss"]}
    mean_delta_full = f_m["brier"] - e_m["brier"]
    mean_delta_trim = t_m["brier"] - e_m["brier"]

    print(
        f"  {'MEAN':<10} "
        f"{'':>4} "
        f"{f_m['brier']:>8.4f} {f_m['logloss']:>9.4f}  "
        f"{t_m['brier']:>8.4f} {t_m['logloss']:>9.4f}  "
        f"{e_m['brier']:>8.4f} {e_m['logloss']:>9.4f}  "
        f"{mean_delta_full:>+11.4f} "
        f"{mean_delta_trim:>+11.4f}"
    )
    print(sep)

    print(f"\n  Mean Δ (Full LightGBM − Elo-formula) over {len(CV_TEST_TOURNAMENTS)} folds: {mean_delta_full:+.4f}")
    print(f"  Mean Δ (Trimmed LightGBM − Elo-formula) over {len(CV_TEST_TOURNAMENTS)} folds: {mean_delta_trim:+.4f}")

    if abs(mean_delta_full) <= 0.015:
        print("  → PATH B: Δ ≤ 0.015 — LightGBM historically matches Elo. WC-2022 gap is high-variance anomaly.")
    else:
        print(f"  → PATH A: Δ = {mean_delta_full:+.4f} — gap is systematic. Dixon-Coles correction warranted.")

    return full_results, trimmed_results, elo_results


# ---------------------------------------------------------------------------
# WC-2022 holdout comparison
# ---------------------------------------------------------------------------

def run_wc2022_holdout(df: pd.DataFrame) -> dict[str, dict]:
    train = df[df["date"] < WC2022_CUTOFF].copy()
    test  = df[df["tournament_id"] == "WC-2022"].copy().reset_index(drop=True)

    assert len(test) == 48, f"Expected 48 WC-2022 rows, got {len(test)}"
    assert (test["date"] < WC2022_CUTOFF).sum() == 0, "Data leak detected!"

    print(f"\n  Train : {len(train)} rows (< {WC2022_CUTOFF.date()})")
    print(f"  Test  : {len(test)} rows (WC-2022 group stage)")

    y_oh       = make_onehot(test[TARGET_A].values, test[TARGET_B].values)
    naive_bs   = multiclass_brier(y_oh, np.full((len(test), 3), 1.0 / 3))

    results: dict[str, dict] = {}

    for label, feat_cols in [("Full", FEATURE_COLS), ("Trimmed", TRIMMED_FEATURE_COLS)]:
        m_a = LGBMRegressor(**LGBM_PARAMS)
        m_b = LGBMRegressor(**LGBM_PARAMS)
        m_a.fit(train[feat_cols], train[TARGET_A])
        m_b.fit(train[feat_cols], train[TARGET_B])
        pred_a = m_a.predict(test[feat_cols])
        pred_b = m_b.predict(test[feat_cols])
        probs  = np.array([poisson_3way(la, lb) for la, lb in zip(pred_a, pred_b)])
        bs     = multiclass_brier(y_oh, probs)
        ll     = multiclass_logloss(y_oh, probs)
        results[label] = {
            "brier": bs,
            "logloss": ll,
            "skill": 1.0 - bs / naive_bs,
        }

    elo_probs = np.array([
        elo_3way(ea, eb)
        for ea, eb in zip(test["team_a_elo"].values, test["team_b_elo"].values)
    ])
    elo_bs = multiclass_brier(y_oh, elo_probs)
    elo_ll = multiclass_logloss(y_oh, elo_probs)
    results["Elo-formula"] = {
        "brier": elo_bs,
        "logloss": elo_ll,
        "skill": 1.0 - elo_bs / naive_bs,
    }

    results["Naive"] = {
        "brier": naive_bs,
        "logloss": multiclass_logloss(y_oh, np.full((len(test), 3), 1.0 / 3)),
        "skill": 0.0,
    }

    return results


# ---------------------------------------------------------------------------
# Summary table + interpretation
# ---------------------------------------------------------------------------

def print_summary(
    full_cv:    list[dict],
    trimmed_cv: list[dict],
    elo_cv:     list[dict],
    wc22:       dict[str, dict],
) -> None:
    def cv_mean(results: list[dict], key: str) -> float:
        return float(np.mean([r[key] for r in results]))

    rows = [
        ("Full feature set (22 cols)",  cv_mean(full_cv, "brier"),    cv_mean(full_cv, "logloss"),    wc22["Full"]["brier"],       wc22["Full"]["logloss"],       wc22["Full"]["skill"]),
        ("Trimmed / Elo-only (5 cols)", cv_mean(trimmed_cv, "brier"), cv_mean(trimmed_cv, "logloss"), wc22["Trimmed"]["brier"],    wc22["Trimmed"]["logloss"],    wc22["Trimmed"]["skill"]),
        ("Elo-formula baseline",        cv_mean(elo_cv, "brier"),      cv_mean(elo_cv, "logloss"),     wc22["Elo-formula"]["brier"],wc22["Elo-formula"]["logloss"],wc22["Elo-formula"]["skill"]),
        ("Naive (1/3 each)",            float("nan"),                  float("nan"),                   wc22["Naive"]["brier"],      wc22["Naive"]["logloss"],      wc22["Naive"]["skill"]),
    ]

    sep = "=" * 88
    print(f"\n{sep}")
    print(" SUMMARY: Full vs. Trimmed Feature Set")
    print(sep)
    print(
        f"  {'Model':<30} "
        f"{'CV Brier':>9} {'CV LogLoss':>11} "
        f"{'WC22 Brier':>11} {'WC22 LogLoss':>13} {'WC22 Skill':>11}"
    )
    print(f"  {'-'*30} {'-'*9} {'-'*11} {'-'*11} {'-'*13} {'-'*11}")
    for label, cv_b, cv_l, w22_b, w22_l, w22_s in rows:
        cv_b_s = f"{cv_b:.4f}"  if not np.isnan(cv_b) else "   —  "
        cv_l_s = f"{cv_l:.4f}"  if not np.isnan(cv_l) else "   —  "
        print(
            f"  {label:<30} "
            f"{cv_b_s:>9} {cv_l_s:>11} "
            f"{w22_b:>11.4f} {w22_l:>13.4f} {w22_s:>+11.4f}"
        )
    print(sep)

    # Automated interpretation
    full_bs    = wc22["Full"]["brier"]
    trim_bs    = wc22["Trimmed"]["brier"]
    elo_bs     = wc22["Elo-formula"]["brier"]
    gap_full   = full_bs - elo_bs       # how far full model is from Elo-formula
    gap_trim   = trim_bs - elo_bs       # how far trimmed model is from Elo-formula
    gap_closed = gap_full - gap_trim    # positive = trimmed is closer to Elo-formula

    print("\n  Automated Interpretation:")
    print(f"  Elo-formula Brier: {elo_bs:.4f}  |  Full model gap: {gap_full:+.4f}  |  Trimmed model gap: {gap_trim:+.4f}")

    if gap_trim <= 0.02 and gap_trim < gap_full * 0.5:
        print(
            f"  The trimmed (Elo-only) LightGBM model closes {gap_closed:.4f} of the {gap_full:.4f} Brier gap "
            f"between the full model and the Elo-formula baseline."
        )
        print(
            "  This strongly suggests the extra features (squad age, xG proxies, ratings) are adding noise "
            "rather than signal on this 48-match out-of-sample window."
        )
        print("  RECOMMENDATION: ship the trimmed 5-feature set for production inference.")
    elif abs(gap_trim - gap_full) < 0.02:
        print(
            f"  The trimmed model's Brier ({trim_bs:.4f}) is within 0.02 of the full model ({full_bs:.4f}), "
            f"and both remain {gap_full:.4f}–{gap_trim:.4f} above the Elo-formula baseline."
        )
        print(
            "  Removing 17 features does not worsen performance, but the gap to Elo-formula persists."
        )
        print(
            "  The bottleneck is more likely the modeling approach (independent Poisson, no Dixon-Coles "
            "score correlation term) than feature count. Consider a Dixon-Coles correction or bivariate Poisson "
            "before adding more features."
        )
    else:
        print(
            f"  The trimmed model's Brier ({trim_bs:.4f}) is notably worse than the full model ({full_bs:.4f}), "
            f"suggesting the extra features carry genuine signal on this dataset."
        )
        print(
            "  Neither model closes the gap to the Elo-formula baseline, which points to a modeling approach "
            "limitation (no Dixon-Coles correlation, independent Poisson marginals) rather than feature count."
        )
    print()


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main() -> None:
    print("\n=== Feature Ablation Experiment: Full vs. Trimmed (Elo-Only) Feature Set ===")
    print(f"  Full feature set  : {len(FEATURE_COLS)} features")
    print(f"  Trimmed feature set: {len(TRIMMED_FEATURE_COLS)} features  {TRIMMED_FEATURE_COLS}\n")

    df = pd.read_csv(DATA_PATH, parse_dates=["date"])
    print(f"Loaded {len(df)} rows from {DATA_PATH.name}.\n")

    # 1. Walk-forward CV on the full dataset (all tournaments, both feature sets)
    full_cv, trimmed_cv, elo_cv = run_walkforward_cv(df)

    # 2. WC-2022 holdout (train < 2022-11-20, test = 48 WC-2022 group-stage matches)
    print("\n=== WC-2022 Holdout Comparison ===")
    wc22_results = run_wc2022_holdout(df)

    # 3. Summary table + interpretation
    print_summary(full_cv, trimmed_cv, elo_cv, wc22_results)


if __name__ == "__main__":
    main()
