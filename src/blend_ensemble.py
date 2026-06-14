"""
blend_ensemble.py — LightGBM × Elo-Formula Ensemble Sweep
==========================================================
Sweeps the blend weight α from 0.0 to 1.0 (step 0.05) where:

    p_blend = (1 − α) * p_lgbm + α * p_elo

Evaluates each α on:
  1. Walk-forward CV  (WC-1990 → WC-2014, 7 folds, 312 matches)
  2. WC-2022 holdout  (train < 2022-11-20, test 48 group-stage matches)

Models are trained once per fold; stored probabilities are blended for
every α without retraining. No existing files are modified.

Usage:
    python src/blend_ensemble.py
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
)

warnings.filterwarnings("ignore", category=UserWarning)

ROOT      = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT / "processed_training_data.csv"

WC2022_CUTOFF = pd.Timestamp("2022-11-20")
ALPHA_GRID    = np.round(np.arange(0.0, 1.05, 0.05), 2)


# ---------------------------------------------------------------------------
# Shared utilities
# ---------------------------------------------------------------------------

def elo_3way(elo_a: float, elo_b: float) -> tuple[float, float, float]:
    e_a    = 1.0 / (1.0 + 10.0 ** ((elo_b - elo_a) / 400.0))
    p_draw = 0.30 * 2.0 * min(e_a, 1.0 - e_a)
    p_win  = e_a  * (1.0 - p_draw)
    p_loss = (1.0 - e_a) * (1.0 - p_draw)
    total  = p_win + p_draw + p_loss
    return p_win / total, p_draw / total, p_loss / total


def make_onehot(score_a: np.ndarray, score_b: np.ndarray) -> np.ndarray:
    outcomes = np.sign(score_a.astype(int) - score_b.astype(int))
    y = np.zeros((len(score_a), 3), dtype=float)
    y[outcomes == 1,  0] = 1.0
    y[outcomes == 0,  1] = 1.0
    y[outcomes == -1, 2] = 1.0
    return y


def brier(y_oh: np.ndarray, probs: np.ndarray) -> float:
    return float(np.mean(np.sum((y_oh - probs) ** 2, axis=1)))


def logloss(y_oh: np.ndarray, probs: np.ndarray) -> float:
    p = np.clip(probs, 1e-15, 1 - 1e-15)
    return float(-np.mean(np.sum(y_oh * np.log(p), axis=1)))


def blend(lgbm_p: np.ndarray, elo_p: np.ndarray, alpha: float) -> np.ndarray:
    """p_blend = (1-α)*p_lgbm + α*p_elo.  Rows already sum to 1 by linearity."""
    return (1.0 - alpha) * lgbm_p + alpha * elo_p


# ---------------------------------------------------------------------------
# Phase 1 — collect per-fold probability arrays (train models once per fold)
# ---------------------------------------------------------------------------

def collect_cv_probs(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Run walk-forward CV and collect, for every OOF match:
        lgbm_probs : (N, 3)
        elo_probs  : (N, 3)
        y_onehot   : (N, 3)

    Models are trained once per fold; no re-training per α.
    """
    all_tournaments = (
        df.drop_duplicates("tournament_id")
        .sort_values("date")["tournament_id"]
        .tolist()
    )

    lgbm_list, elo_list, y_list = [], [], []

    print(f"  Collecting walk-forward OOF probabilities ({len(CV_TEST_TOURNAMENTS)} folds)...")
    for test_tid in CV_TEST_TOURNAMENTS:
        if test_tid not in all_tournaments:
            continue
        idx   = all_tournaments.index(test_tid)
        prior = set(all_tournaments[:idx])
        tr    = df[df["tournament_id"].isin(prior)]
        te    = df[df["tournament_id"] == test_tid]
        if len(tr) < 20 or len(te) == 0:
            continue

        m_a = LGBMRegressor(**LGBM_PARAMS)
        m_b = LGBMRegressor(**LGBM_PARAMS)
        m_a.fit(tr[FEATURE_COLS], tr[TARGET_A])
        m_b.fit(tr[FEATURE_COLS], tr[TARGET_B])

        pred_a = m_a.predict(te[FEATURE_COLS])
        pred_b = m_b.predict(te[FEATURE_COLS])

        lgbm_p = np.array([poisson_3way(la, lb) for la, lb in zip(pred_a, pred_b)])
        elo_p  = np.array([
            elo_3way(ea, eb)
            for ea, eb in zip(te["team_a_elo"].values, te["team_b_elo"].values)
        ])
        y_oh   = make_onehot(te[TARGET_A].values, te[TARGET_B].values)

        lgbm_list.append(lgbm_p)
        elo_list.append(elo_p)
        y_list.append(y_oh)
        print(f"    {test_tid}: {len(te)} matches")

    lgbm_all = np.vstack(lgbm_list)
    elo_all  = np.vstack(elo_list)
    y_all    = np.vstack(y_list)
    print(f"  Total OOF matches: {len(lgbm_all)}\n")
    return lgbm_all, elo_all, y_all


def collect_wc2022_probs(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Train on rows before WC2022_CUTOFF; collect probs for 48 WC-2022 matches.
    """
    train = df[df["date"] < WC2022_CUTOFF].copy()
    test  = df[df["tournament_id"] == "WC-2022"].copy().reset_index(drop=True)

    assert len(test) == 48
    assert (test["date"] < WC2022_CUTOFF).sum() == 0

    m_a = LGBMRegressor(**LGBM_PARAMS)
    m_b = LGBMRegressor(**LGBM_PARAMS)
    m_a.fit(train[FEATURE_COLS], train[TARGET_A])
    m_b.fit(train[FEATURE_COLS], train[TARGET_B])

    pred_a = m_a.predict(test[FEATURE_COLS])
    pred_b = m_b.predict(test[FEATURE_COLS])

    lgbm_p = np.array([poisson_3way(la, lb) for la, lb in zip(pred_a, pred_b)])
    elo_p  = np.array([
        elo_3way(ea, eb)
        for ea, eb in zip(test["team_a_elo"].values, test["team_b_elo"].values)
    ])
    y_oh   = make_onehot(test[TARGET_A].values, test[TARGET_B].values)

    return lgbm_p, elo_p, y_oh


# ---------------------------------------------------------------------------
# Phase 2 — sweep α and report
# ---------------------------------------------------------------------------

def sweep(
    cv_lgbm:  np.ndarray,
    cv_elo:   np.ndarray,
    cv_y:     np.ndarray,
    w22_lgbm: np.ndarray,
    w22_elo:  np.ndarray,
    w22_y:    np.ndarray,
) -> pd.DataFrame:
    naive_bs = brier(w22_y, np.full((len(w22_y), 3), 1.0 / 3))

    records = []
    for α in ALPHA_GRID:
        cv_blend  = blend(cv_lgbm,  cv_elo,  α)
        w22_blend = blend(w22_lgbm, w22_elo, α)

        cv_b  = brier(cv_y,   cv_blend)
        cv_ll = logloss(cv_y,  cv_blend)
        w_b   = brier(w22_y,  w22_blend)
        w_ll  = logloss(w22_y, w22_blend)
        w_sk  = 1.0 - w_b / naive_bs

        records.append({
            "alpha":      α,
            "cv_brier":   cv_b,
            "cv_logloss": cv_ll,
            "w22_brier":  w_b,
            "w22_logloss":w_ll,
            "w22_skill":  w_sk,
        })

    return pd.DataFrame(records)


def print_sweep_table(df_sweep: pd.DataFrame, best_alpha: float) -> None:
    sep = "=" * 78
    print(f"\n{sep}")
    print(" α Sweep — (1−α)·LightGBM + α·Elo-Formula")
    print(sep)
    print(
        f"  {'α':>5}  "
        f"{'CV Brier':>10} {'CV LogLoss':>11}  "
        f"{'WC22 Brier':>11} {'WC22 LogLoss':>13} {'WC22 Skill':>11}"
    )
    print(f"  {'-'*5}  {'-'*10} {'-'*11}  {'-'*11} {'-'*13} {'-'*11}")
    for _, row in df_sweep.iterrows():
        marker = " ◄ CV-optimal" if row["alpha"] == best_alpha else ""
        print(
            f"  {row['alpha']:>5.2f}  "
            f"{row['cv_brier']:>10.4f} {row['cv_logloss']:>11.4f}  "
            f"{row['w22_brier']:>11.4f} {row['w22_logloss']:>13.4f} "
            f"{row['w22_skill']:>+11.4f}"
            f"{marker}"
        )
    print(sep)


def print_highlights(df_sweep: pd.DataFrame, best_alpha: float) -> None:
    best_row  = df_sweep[df_sweep["alpha"] == best_alpha].iloc[0]
    pure_lgbm = df_sweep[df_sweep["alpha"] == 0.0].iloc[0]
    pure_elo  = df_sweep[df_sweep["alpha"] == 1.0].iloc[0]
    best_w22  = df_sweep.loc[df_sweep["w22_brier"].idxmin()]

    print("\n  Key reference points:")
    print(f"    α=0.00  Pure LightGBM    CV Brier={pure_lgbm['cv_brier']:.4f}  WC22 Brier={pure_lgbm['w22_brier']:.4f}  WC22 Skill={pure_lgbm['w22_skill']:+.4f}")
    print(f"    α={best_alpha:.2f}  CV-optimal blend  CV Brier={best_row['cv_brier']:.4f}  WC22 Brier={best_row['w22_brier']:.4f}  WC22 Skill={best_row['w22_skill']:+.4f}")
    print(f"    α={best_w22['alpha']:.2f}  WC22-optimal      CV Brier={best_w22['cv_brier']:.4f}  WC22 Brier={best_w22['w22_brier']:.4f}  WC22 Skill={best_w22['w22_skill']:+.4f}")
    print(f"    α=1.00  Pure Elo-formula CV Brier={pure_elo['cv_brier']:.4f}  WC22 Brier={pure_elo['w22_brier']:.4f}  WC22 Skill={pure_elo['w22_skill']:+.4f}")

    cv_gain   = pure_lgbm["cv_brier"] - best_row["cv_brier"]
    w22_gain  = pure_lgbm["w22_brier"] - best_row["w22_brier"]
    skill_gain= best_row["w22_skill"] - pure_lgbm["w22_skill"]

    print(f"\n  Blending at α={best_alpha:.2f} vs. pure LightGBM:")
    print(f"    CV Brier improvement  : {cv_gain:+.4f}")
    print(f"    WC22 Brier improvement: {w22_gain:+.4f}")
    print(f"    WC22 Brier Skill gain : {skill_gain:+.4f}")

    print("\n  Interpretation:")
    if best_alpha <= 0.25:
        print(
            f"    Optimal blend is LightGBM-dominant (α={best_alpha:.2f}). The model's squad and xG\n"
            f"    features carry genuine CV signal; Elo acts as a minor regularizer.\n"
            f"    Recommended production blend: α={best_alpha:.2f}."
        )
    elif best_alpha <= 0.60:
        print(
            f"    Optimal blend sits in the middle zone (α={best_alpha:.2f}), indicating neither\n"
            f"    component dominates. Both LightGBM and Elo contribute independent signal.\n"
            f"    Recommended production blend: α={best_alpha:.2f}.\n"
            f"    Note: WC22-optimal α={best_w22['alpha']:.2f} — if you trust the 2022 holdout as\n"
            f"    representative, bias toward that value; else anchor to CV-optimal."
        )
    else:
        print(
            f"    Optimal blend is Elo-dominant (α={best_alpha:.2f}). LightGBM features add noise\n"
            f"    over the CV horizon. This confirms the PATH B diagnosis: a lean Elo-anchored\n"
            f"    blend is the right long-run production strategy.\n"
            f"    Recommended production blend: α={best_alpha:.2f}."
        )

    print()


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main() -> None:
    print("\n=== LightGBM × Elo-Formula Ensemble Blend Sweep ===\n")

    df = pd.read_csv(DATA_PATH, parse_dates=["date"])
    print(f"Loaded {len(df)} rows.\n")

    # --- Walk-forward CV (train models once per fold) ---
    print("Phase 1: Walk-forward CV probability collection")
    cv_lgbm, cv_elo, cv_y = collect_cv_probs(df)

    # --- WC-2022 holdout (train once) ---
    print("Phase 2: WC-2022 holdout probability collection")
    print("  Training on pre-2022 data (670 rows)...")
    w22_lgbm, w22_elo, w22_y = collect_wc2022_probs(df)
    print(f"  WC-2022 test set: 48 matches\n")

    # --- Sweep α ---
    print("Phase 3: Sweeping α ∈ [0.00, 1.00] in steps of 0.05...")
    df_sweep   = sweep(cv_lgbm, cv_elo, cv_y, w22_lgbm, w22_elo, w22_y)
    best_alpha = float(df_sweep.loc[df_sweep["cv_brier"].idxmin(), "alpha"])

    print_sweep_table(df_sweep, best_alpha)
    print_highlights(df_sweep, best_alpha)


if __name__ == "__main__":
    main()
