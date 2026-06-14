"""
verify_calibration.py — Out-of-Sample Validation & Calibration Report
======================================================================
Performs a rigorous 2022 World Cup backtest with a calibration layer:

  1. Trains LightGBM Poisson models BLIND to WC-2022 (data < 2022-11-20).
  2. Runs walk-forward CV on the same pre-2022 training split (WC-1990 through
     WC-2018 as test folds) to collect out-of-fold Poisson probabilities.
  3. Fits an isotonic regression calibration layer on those OOF probs — also
     completely blind to WC-2022.
  4. Predicts lambdas for all 48 WC-2022 matches; converts to 3-way probs via
     Poisson PMF; applies the calibration layer.
  5. Computes Multiclass Brier Score, Log-Loss, and Brier Skill Score for:
         - LightGBM + Isotonic Calibration  (primary)
         - LightGBM raw (uncalibrated)
         - Elo-only baseline
         - Naive uniform (1/3 each)
  6. Regenerates visuals/model_calibration_reliability.png.

Usage:
    python src/verify_calibration.py
"""

from __future__ import annotations

import sys
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from sklearn.calibration import calibration_curve

# ---------------------------------------------------------------------------
# Import shared utilities from train.py
# ---------------------------------------------------------------------------
_SRC = Path(__file__).resolve().parent
sys.path.insert(0, str(_SRC))
from train import (  # noqa: E402
    FEATURE_COLS,
    LGBM_PARAMS,
    TARGET_A,
    TARGET_B,
    CV_TEST_TOURNAMENTS,
    poisson_3way,
    fit_calibration_layer,
    apply_calibration,
)

warnings.filterwarnings("ignore", category=UserWarning)

# ---------------------------------------------------------------------------
# Paths & constants
# ---------------------------------------------------------------------------
ROOT        = Path(__file__).resolve().parent.parent
DATA_PATH   = ROOT / "processed_training_data.csv"
VISUALS_DIR = ROOT / "visuals"

WC2022_CUTOFF = pd.Timestamp("2022-11-20")

# CV tournaments used to collect OOF probs for calibration fitting.
# Extends train.py's CV set by adding WC-2018 — it sits inside our pre-2022
# training window and is not the held-out test target (WC-2022), so using it
# for calibration OOF is valid and increases the calibration sample size.
_CAL_CV_TOURNAMENTS = CV_TEST_TOURNAMENTS + ["WC-2018"]


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------

def multiclass_brier(y_true_onehot: np.ndarray, y_prob: np.ndarray) -> float:
    """Mean sum-of-squared-errors across all 3 classes per match."""
    return float(np.mean(np.sum((y_true_onehot - y_prob) ** 2, axis=1)))


def multiclass_logloss(y_true_onehot: np.ndarray, y_prob: np.ndarray) -> float:
    """Multiclass cross-entropy loss, clipped to avoid log(0)."""
    eps = 1e-15
    p = np.clip(y_prob, eps, 1 - eps)
    return float(-np.mean(np.sum(y_true_onehot * np.log(p), axis=1)))


# ---------------------------------------------------------------------------
# Elo-only baseline
# ---------------------------------------------------------------------------

def elo_3way(elo_a: float, elo_b: float) -> tuple[float, float, float]:
    """
    Standard Elo 3-way probability model.
    P(Draw) peaks ~0.30 for even matchups, shrinks for mismatches.
    """
    e_a    = 1.0 / (1.0 + 10.0 ** ((elo_b - elo_a) / 400.0))
    p_draw = 0.30 * 2.0 * min(e_a, 1.0 - e_a)
    p_win  = e_a  * (1.0 - p_draw)
    p_loss = (1.0 - e_a) * (1.0 - p_draw)
    total  = p_win + p_draw + p_loss
    return p_win / total, p_draw / total, p_loss / total


# ---------------------------------------------------------------------------
# OOF probability collection for backtest-blind calibration fitting
# ---------------------------------------------------------------------------

def _collect_oof_probs(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """
    Run walk-forward CV on df (the pre-2022 training split) and return
    out-of-fold Poisson probabilities + one-hot outcomes for calibration fitting.

    Each fold trains LightGBM on all tournaments strictly before the test
    tournament, then predicts lambdas → Poisson 3-way probs for the test fold.
    This mirrors the exact same procedure as train.py's walk_forward_cv so the
    calibration layer sees representative OOF uncertainty, not in-sample.

    Returns:
        oof_probs    : (N, 3) — [p_win, p_draw, p_loss] for each OOF match
        oof_outcomes : (N, 3) — one-hot true outcomes
    """
    all_tournaments = (
        df.drop_duplicates("tournament_id")
        .sort_values("date")["tournament_id"]
        .tolist()
    )

    oof_probs_list:    list[np.ndarray] = []
    oof_outcomes_list: list[np.ndarray] = []

    print(f"  Walk-forward OOF collection over {len(_CAL_CV_TOURNAMENTS)} folds...")
    for test_tid in _CAL_CV_TOURNAMENTS:
        if test_tid not in all_tournaments:
            continue
        test_idx   = all_tournaments.index(test_tid)
        prior      = set(all_tournaments[:test_idx])
        train_fold = df[df["tournament_id"].isin(prior)]
        test_fold  = df[df["tournament_id"] == test_tid]
        if len(train_fold) < 20 or len(test_fold) == 0:
            continue

        m_a = LGBMRegressor(**LGBM_PARAMS)
        m_b = LGBMRegressor(**LGBM_PARAMS)
        m_a.fit(train_fold[FEATURE_COLS], train_fold[TARGET_A])
        m_b.fit(train_fold[FEATURE_COLS], train_fold[TARGET_B])

        lam_a = m_a.predict(test_fold[FEATURE_COLS])
        lam_b = m_b.predict(test_fold[FEATURE_COLS])

        fold_probs = np.array([poisson_3way(la, lb) for la, lb in zip(lam_a, lam_b)])

        fold_outcomes = np.sign(
            test_fold[TARGET_A].values.astype(int) - test_fold[TARGET_B].values.astype(int)
        )
        fold_y_oh = np.zeros((len(test_fold), 3), dtype=float)
        fold_y_oh[fold_outcomes == 1,  0] = 1.0
        fold_y_oh[fold_outcomes == 0,  1] = 1.0
        fold_y_oh[fold_outcomes == -1, 2] = 1.0

        oof_probs_list.append(fold_probs)
        oof_outcomes_list.append(fold_y_oh)
        print(f"    {test_tid}: {len(test_fold)} OOF matches")

    oof_probs    = np.vstack(oof_probs_list)
    oof_outcomes = np.vstack(oof_outcomes_list)
    print(f"  Total OOF calibration samples: {len(oof_probs)}\n")
    return oof_probs, oof_outcomes


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    print("\n=== WC 2022 Out-of-Sample Calibration Backtest ===\n")

    # 1. Load data and build train / test splits
    df = pd.read_csv(DATA_PATH, parse_dates=["date"])
    print(f"Loaded {len(df)} total rows.")

    train = df[df["date"] < WC2022_CUTOFF].copy()
    test  = df[df["tournament_id"] == "WC-2022"].copy().reset_index(drop=True)

    print(f"Train : {len(train)} rows (data strictly before {WC2022_CUTOFF.date()})")
    print(f"Test  : {len(test)} rows (WC-2022 group stage, 48 matches)\n")

    assert len(test) == 48, f"Expected 48 WC-2022 matches, got {len(test)}"
    assert (test["date"] < WC2022_CUTOFF).sum() == 0, "WC-2022 rows leaked into train!"

    # 2. Train backtest LightGBM models blind to WC-2022
    print("Training backtest LightGBM models (blind to WC-2022)...")
    m_a = LGBMRegressor(**LGBM_PARAMS)
    m_b = LGBMRegressor(**LGBM_PARAMS)
    m_a.fit(train[FEATURE_COLS], train[TARGET_A])
    m_b.fit(train[FEATURE_COLS], train[TARGET_B])
    print("  Models trained.\n")

    # 3. Collect OOF probs from pre-2022 walk-forward CV and fit calibration layer
    print("Collecting OOF probabilities for calibration layer (blind to WC-2022)...")
    oof_probs, oof_outcomes = _collect_oof_probs(train)
    calibrators = fit_calibration_layer(oof_probs, oof_outcomes)
    print("  Isotonic calibration layer fitted.\n")

    # 4. Predict WC-2022: lambdas → raw Poisson probs → calibrated probs
    lam_a = m_a.predict(test[FEATURE_COLS])
    lam_b = m_b.predict(test[FEATURE_COLS])

    lgbm_probs = np.array([poisson_3way(la, lb) for la, lb in zip(lam_a, lam_b)])
    cal_probs  = apply_calibration(lgbm_probs, calibrators)

    elo_probs = np.array([
        elo_3way(ea, eb)
        for ea, eb in zip(test["team_a_elo"].values, test["team_b_elo"].values)
    ])

    # 5. Build ground-truth one-hot matrix (Win / Draw / Loss from team_a view)
    outcomes = np.sign(
        test[TARGET_A].values.astype(int) - test[TARGET_B].values.astype(int)
    )
    y_onehot = np.zeros((len(test), 3), dtype=float)
    y_onehot[outcomes == 1,  0] = 1.0
    y_onehot[outcomes == 0,  1] = 1.0
    y_onehot[outcomes == -1, 2] = 1.0

    # 6. Compute and print metrics
    naive_probs = np.full((len(test), 3), fill_value=1.0 / 3)
    naive_bs    = multiclass_brier(y_onehot, naive_probs)

    model_rows = [
        ("LightGBM + Isotonic Cal.", cal_probs),
        ("LightGBM Raw (uncalib.)",  lgbm_probs),
        ("Elo-Only Baseline",        elo_probs),
        ("Naive (1/3 each)",         naive_probs),
    ]

    print("=" * 65)
    print(f"  {'Model':<30} {'Brier':>9} {'LogLoss':>9} {'BrierSkill':>10}")
    print(f"  {'-'*30} {'-'*9} {'-'*9} {'-'*10}")
    for label, probs in model_rows:
        bs    = multiclass_brier(y_onehot, probs)
        ll    = multiclass_logloss(y_onehot, probs)
        skill = 1.0 - bs / naive_bs
        print(f"  {label:<30} {bs:>9.4f} {ll:>9.4f} {skill:>+10.4f}")
    print("=" * 65)

    win_count  = int((outcomes == 1).sum())
    draw_count = int((outcomes == 0).sum())
    loss_count = int((outcomes == -1).sum())
    print(f"\n  WC-2022 outcomes (team_a view): W={win_count}  D={draw_count}  L={loss_count}")

    print(f"\n  Mean P(Win) / P(Draw) / P(Loss):")
    for label, probs in model_rows[:-1]:
        print(f"    {label:<30}  {probs[:,0].mean():.3f} / "
              f"{probs[:,1].mean():.3f} / {probs[:,2].mean():.3f}")

    # 7. Calibration reliability diagram (P(Home Win), 5 bins)
    y_true_win = y_onehot[:, 0]

    frac_cal,  mean_cal  = calibration_curve(y_true_win, cal_probs[:, 0],  n_bins=5, strategy="uniform")
    frac_lgbm, mean_lgbm = calibration_curve(y_true_win, lgbm_probs[:, 0], n_bins=5, strategy="uniform")
    frac_elo,  mean_elo  = calibration_curve(y_true_win, elo_probs[:, 0],  n_bins=5, strategy="uniform")

    VISUALS_DIR.mkdir(exist_ok=True)
    out_path = VISUALS_DIR / "model_calibration_reliability.png"

    fig, ax = plt.subplots(figsize=(7, 6))

    ax.plot([0, 1], [0, 1], "k--", lw=1.2, label="Perfect calibration")
    ax.plot(mean_cal,  frac_cal,  "D-",  color="#16A34A", lw=2.2, markersize=8,
            label="LightGBM + Isotonic Cal.")
    ax.plot(mean_lgbm, frac_lgbm, "o:",  color="#2563EB", lw=1.6, markersize=7,
            label="LightGBM raw")
    ax.plot(mean_elo,  frac_elo,  "s--", color="#DC2626", lw=1.8, markersize=7,
            label="Elo-only baseline")

    ax.set_xlabel("Mean predicted P(Home Win)", fontsize=12)
    ax.set_ylabel("Fraction of actual Home Wins", fontsize=12)
    ax.set_title(
        "Calibration Reliability Diagram\nWC-2022 Group Stage — Home Win (5 bins)",
        fontsize=13, pad=10,
    )
    ax.legend(fontsize=11)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.grid(alpha=0.3)

    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)

    print(f"\n  Reliability diagram saved to:\n    {out_path}\n")
    print("Done.")


if __name__ == "__main__":
    main()
