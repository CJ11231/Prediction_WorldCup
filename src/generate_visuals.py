"""
generate_visuals.py — 2026 World Cup Visualization Suite
=========================================================
Reads:
  visuals/bracket_results.json    — knockout bracket from simulate_knockout_stage.py
  visuals/group_stage_results.json — group standings from simulate_knockout_stage.py

Renders:
  visuals/world_cup_2026_groups.png   — 4×3 group standings dashboard (150 dpi)
  visuals/world_cup_2026_bracket.png  — full knockout bracket tree    (300 dpi)

Also writes README.md embedding both images.

Usage:
    python src/generate_visuals.py
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")   # non-interactive backend — works in all environments
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
ROOT        = Path(__file__).resolve().parent.parent
VISUALS_DIR = ROOT / "visuals"
JSON_PATH   = VISUALS_DIR / "bracket_results.json"
GS_JSON_PATH = VISUALS_DIR / "group_stage_results.json"
PNG_PATH    = VISUALS_DIR / "world_cup_2026_bracket.png"
GROUPS_PNG  = VISUALS_DIR / "world_cup_2026_groups.png"


# ---------------------------------------------------------------------------
# Colour palette (shared across both images)
# ---------------------------------------------------------------------------
C_BG          = "#0a1628"   # deep navy background
C_PANEL       = "#112244"   # match box fill
C_PANEL_DARK  = "#0d1e36"   # group panel background
C_WINNER_BOX  = "#1a3a1a"   # winner highlight fill
C_BORDER      = "#2255aa"   # default box border
C_WINNER_BOR  = "#44cc44"   # winner box border
C_CHAMP_BOX   = "#3a2800"   # champion fill
C_CHAMP_BOR   = "#ffd700"   # gold champion border
C_TEXT_MAIN   = "#e8eaf0"   # primary text
C_TEXT_DIM    = "#8899bb"   # secondary / score text
C_LINE        = "#2255aa"   # connector lines
C_SCORE       = "#aaccff"   # score colour
C_ROUND_HDR   = "#ffd700"   # round header text

# Group-panel–specific palette
C_FIRST_BG    = "#0d2a1a"   # 1st place row fill
C_FIRST_TXT   = "#a8f0a8"
C_FIRST_BOR   = "#44cc44"
C_SECOND_BG   = "#0a2015"   # 2nd place row fill
C_SECOND_TXT  = "#88dd88"
C_SECOND_BOR  = "#33aa33"
C_THIRD_BG    = "#1f1500"   # qualifying 3rd fill
C_THIRD_TXT   = "#ffcc44"
C_THIRD_BOR   = "#ffaa00"
C_ELIM_BG     = "#0d1628"   # eliminated fill
C_ELIM_TXT    = "#5566aa"
C_ELIM_BOR    = "#1a2a4a"
C_HDR_BAR     = "#1a3060"   # group title bar


# ---------------------------------------------------------------------------
# Name shortener (used in both images)
# ---------------------------------------------------------------------------

def _short(name: str, max_len: int = 16) -> str:
    """Shorten long team names to fit in compact cells."""
    replacements = {
        "Bosnia and Herzegovina": "Bosnia & Herz.",
        "Bosnia & Herzegovina":   "Bosnia & Herz.",
        "United States":          "USA",
    }
    s = replacements.get(name, name)
    if len(s) > max_len:
        s = s[:max_len - 1] + "."
    return s


# ===========================================================================
# PART 1 — GROUP STANDINGS DASHBOARD
# ===========================================================================

def _draw_group_panel(
    ax,
    group_id: str,
    group_data: dict,
    qualifying_thirds: set,
) -> None:
    """
    Draw one group panel inside the given axes.
    Axes coordinate system: xlim=[0,10], ylim=[0,10] (y=0 at bottom).
    """
    ax.set_facecolor(C_PANEL_DARK)
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 10)
    ax.axis("off")

    # ── Title bar ──────────────────────────────────────────────────────────
    ax.add_patch(plt.Rectangle(
        (0, 8.95), 10, 1.05,
        color=C_HDR_BAR, zorder=2, transform=ax.transData,
    ))
    ax.text(
        5, 9.5, f"GROUP  {group_id}",
        ha="center", va="center",
        fontsize=9.5, fontweight="bold", color=C_CHAMP_BOR, zorder=3,
    )

    # ── Column headers ─────────────────────────────────────────────────────
    col_x = {
        "pos":  0.45,
        "team": 1.05,
        "P":    5.70,
        "W":    6.45,
        "D":    7.10,
        "L":    7.75,
        "GD":   8.50,
        "Pts":  9.35,
    }
    for key, x in col_x.items():
        lbl = "#" if key == "pos" else key
        ax.text(
            x, 8.55, lbl,
            ha="left" if key == "team" else "center",
            va="center", fontsize=6, color=C_TEXT_DIM,
            fontweight="bold", zorder=3,
        )
    ax.plot([0.2, 9.8], [8.2, 8.2], color=C_BORDER, lw=0.4, zorder=3)

    # ── Team rows ──────────────────────────────────────────────────────────
    standings = group_data["standings"]   # list of {pos, team, P, W, D, L, GF, GA, GD, Pts}
    row_tops  = [7.75, 7.05, 6.35, 5.65]

    for i, tr in enumerate(standings):
        pos  = tr["pos"]
        team = tr["team"]
        ry   = row_tops[i]      # centre y of row

        # Pick colour scheme
        if pos == 1:
            bg, txt, bor = C_FIRST_BG,  C_FIRST_TXT,  C_FIRST_BOR
        elif pos == 2:
            bg, txt, bor = C_SECOND_BG, C_SECOND_TXT, C_SECOND_BOR
        elif pos == 3 and group_id in qualifying_thirds:
            bg, txt, bor = C_THIRD_BG,  C_THIRD_TXT,  C_THIRD_BOR
        else:
            bg, txt, bor = C_ELIM_BG,   C_ELIM_TXT,   C_ELIM_BOR

        # Row background
        ax.add_patch(FancyBboxPatch(
            (0.15, ry - 0.28), 9.7, 0.56,
            boxstyle="round,pad=0.02",
            linewidth=0.7, edgecolor=bor, facecolor=bg, zorder=2,
        ))

        # Pos
        ax.text(col_x["pos"], ry, str(pos),
                ha="center", va="center", fontsize=7,
                color=bor, fontweight="bold", zorder=3)

        # Team name
        ax.text(col_x["team"], ry, _short(team),
                ha="left", va="center", fontsize=6.5,
                color=txt, fontweight="bold" if pos <= 2 else "normal", zorder=3)

        # Stats
        for key in ["P", "W", "D", "L", "GD", "Pts"]:
            val = tr[key]
            val_str = f"{val:+d}" if key == "GD" else str(val)
            ax.text(col_x[key], ry, val_str,
                    ha="center", va="center", fontsize=6.2,
                    color=bor if key == "Pts" else C_TEXT_DIM,
                    fontweight="bold" if key == "Pts" else "normal", zorder=3)

    # ── Separator before matches ────────────────────────────────────────────
    ax.plot([0.2, 9.8], [5.35, 5.35], color=C_BORDER, lw=0.4, zorder=3)

    # ── "PREDICTED SCORELINES" label ────────────────────────────────────────
    ax.text(5, 5.12, "PREDICTED SCORELINES",
            ha="center", va="center", fontsize=5.5,
            color=C_TEXT_DIM, fontweight="bold", zorder=3)

    # ── Match scorelines (6 matches) ───────────────────────────────────────
    fixtures  = group_data["fixtures"]
    match_ys  = [4.72, 4.22, 3.72, 3.22, 2.72, 2.22]
    TA_X, SC_X, TB_X = 4.45, 5.0, 5.55

    for fix, my in zip(fixtures, match_ys):
        pa, pb = fix["pred_a"], fix["pred_b"]
        ta_s   = _short(fix["team_a"], 12)
        tb_s   = _short(fix["team_b"], 12)

        # Winner team is brighter
        ta_col = C_TEXT_MAIN if pa > pb else (C_SCORE if pa == pb else C_TEXT_DIM)
        tb_col = C_TEXT_MAIN if pb > pa else (C_SCORE if pa == pb else C_TEXT_DIM)

        ax.text(TA_X, my, ta_s, ha="right", va="center", fontsize=5.5,
                color=ta_col, zorder=3)
        ax.text(SC_X, my, f"{pa}–{pb}", ha="center", va="center",
                fontsize=6, color=C_CHAMP_BOR, fontweight="bold", zorder=3)
        ax.text(TB_X, my, tb_s, ha="left", va="center", fontsize=5.5,
                color=tb_col, zorder=3)


def generate_groups_image(groups_data: dict) -> plt.Figure:
    """
    Render a 4×3 grid showing all 12 group standings + predicted scorelines.
    """
    FIG_W, FIG_H = 26.0, 20.0
    fig = plt.figure(figsize=(FIG_W, FIG_H), facecolor=C_BG)

    # ── Overall title ─────────────────────────────────────────────────────────
    fig.text(
        0.5, 0.976,
        "2026 FIFA World Cup — Group Stage Predicted Results",
        ha="center", va="top", fontsize=17, fontweight="bold",
        color=C_CHAMP_BOR, transform=fig.transFigure,
    )
    fig.text(
        0.5, 0.952,
        "Ensemble blend: 30% LightGBM Poisson + 70% Elo-formula (α=0.70, CV-validated)  ·  "
        "Live momentum EWMA  ·  Elo ratings through June 10 2026",
        ha="center", va="top", fontsize=8.5, color=C_TEXT_DIM,
        transform=fig.transFigure,
    )

    # ── Legend ───────────────────────────────────────────────────────────────
    legend_y = 0.026
    legend_items = [
        (C_FIRST_BG,  C_FIRST_BOR,  "Group winner (auto-qualify)"),
        (C_SECOND_BG, C_SECOND_BOR, "Runner-up (auto-qualify)"),
        (C_THIRD_BG,  C_THIRD_BOR,  "Best 3rd (qualifying)"),
        (C_ELIM_BG,   C_ELIM_BOR,   "Eliminated"),
    ]
    for i, (fc, ec, label) in enumerate(legend_items):
        lx = 0.05 + i * 0.22
        ax_leg = fig.add_axes([lx, legend_y, 0.015, 0.012])
        ax_leg.add_patch(FancyBboxPatch(
            (0, 0), 1, 1, boxstyle="round,pad=0.05",
            linewidth=1.5, edgecolor=ec, facecolor=fc,
        ))
        ax_leg.axis("off")
        fig.text(lx + 0.018, legend_y + 0.006, label,
                 va="center", fontsize=7.5, color=C_TEXT_DIM,
                 transform=fig.transFigure)

    group_ids         = sorted(groups_data["groups"].keys())   # A–L
    qualifying_thirds = set(groups_data["qualifying_thirds"])

    # ── 4 × 3 panel grid ─────────────────────────────────────────────────────
    NCOLS, NROWS   = 4, 3
    MARGIN_L       = 0.015
    MARGIN_R       = 0.010
    MARGIN_T       = 0.095   # below the title
    MARGIN_B       = 0.055   # above the legend
    GAP_H          = 0.012
    GAP_V          = 0.012

    panel_w = (1.0 - MARGIN_L - MARGIN_R - (NCOLS - 1) * GAP_H) / NCOLS
    panel_h = (1.0 - MARGIN_T - MARGIN_B - (NROWS - 1) * GAP_V) / NROWS

    for idx, gid in enumerate(group_ids):
        col = idx % NCOLS
        row = idx // NCOLS

        left   = MARGIN_L + col * (panel_w + GAP_H)
        bottom = 1.0 - MARGIN_T - (row + 1) * panel_h - row * GAP_V

        ax = fig.add_axes([left, bottom, panel_w, panel_h])
        _draw_group_panel(ax, gid, groups_data["groups"][gid], qualifying_thirds)

    return fig


# ===========================================================================
# PART 2 — KNOCKOUT BRACKET
# ===========================================================================

ROUNDS = [
    ("round_of_32",   "R32",          16),
    ("round_of_16",   "Round of 16",   8),
    ("quarterfinals", "Quarterfinals", 4),
    ("semifinals",    "Semifinals",    2),
    ("final",         "Final",         1),
]

BOX_W  = 2.6    # box width  (data units)
BOX_H  = 0.52   # box height
H_GAP  = 0.18   # vertical gap between boxes that belong to the same match
COL_W  = 3.6    # horizontal step between rounds


def _box_top_y(round_idx: int, match_idx: int, n_matches: int) -> float:
    slots = 32
    slots_per_match = slots // n_matches
    match_centre_slot = match_idx * slots_per_match + slots_per_match / 2.0
    y_centre = slots - match_centre_slot
    return y_centre + (BOX_H + H_GAP) / 2.0


def _box_centre_y(round_idx: int, match_idx: int, n_matches: int,
                  team_pos: int) -> float:
    top_y = _box_top_y(round_idx, match_idx, n_matches)
    return top_y - team_pos * (BOX_H + H_GAP) - BOX_H / 2.0


def draw_match(
    ax,
    x: float,
    match: dict,
    round_idx: int,
    match_idx: int,
    n_matches: int,
    champion: str,
) -> tuple[float, float]:
    ta, tb   = match["team_a"], match["team_b"]
    winner   = match["winner"]
    score    = match["score_display"]

    ta_s = _short(ta, 22)
    tb_s = _short(tb, 22)

    for pos, (team, team_short) in enumerate([(ta, ta_s), (tb, tb_s)]):
        cy = _box_centre_y(round_idx, match_idx, n_matches, pos)
        is_winner = (team == winner)
        is_champ  = (team == champion and round_idx == len(ROUNDS) - 1 and is_winner)

        fill   = C_CHAMP_BOX  if is_champ  else (C_WINNER_BOX if is_winner else C_PANEL)
        border = C_CHAMP_BOR  if is_champ  else (C_WINNER_BOR if is_winner else C_BORDER)
        lw     = 2.2          if (is_winner or is_champ) else 0.8

        box = FancyBboxPatch(
            (x, cy - BOX_H / 2.0), BOX_W, BOX_H,
            boxstyle="round,pad=0.04",
            linewidth=lw, edgecolor=border, facecolor=fill,
            zorder=3,
        )
        ax.add_patch(box)

        txt_col = C_CHAMP_BOR if is_champ else (C_TEXT_MAIN if is_winner else C_TEXT_DIM)
        ax.text(
            x + 0.15, cy, team_short,
            ha="left", va="center", fontsize=7.2, color=txt_col,
            fontweight="bold" if is_winner else "normal",
            zorder=4, clip_on=True,
        )

        if is_winner:
            ax.text(
                x + BOX_W - 0.12, cy, score,
                ha="right", va="center", fontsize=6.5,
                color=C_CHAMP_BOR if is_champ else C_SCORE,
                fontstyle="italic", zorder=4,
            )

    winner_pos = 0 if winner == ta else 1
    y_winner = _box_centre_y(round_idx, match_idx, n_matches, winner_pos)
    return y_winner, x + BOX_W


def draw_connector(ax, x_right: float, y_from: float, x_next: float, y_to: float) -> None:
    x_mid = x_right + (x_next - x_right) / 2.0
    ax.plot(
        [x_right, x_mid, x_mid, x_next],
        [y_from,  y_from, y_to,  y_to],
        color=C_LINE, linewidth=0.8, zorder=2, solid_capstyle="round",
    )


def draw_bracket(bracket: dict) -> plt.Figure:
    FIG_W = COL_W * 5 + 1.0
    FIG_H = 22.0
    fig, ax = plt.subplots(figsize=(FIG_W, FIG_H), facecolor=C_BG)
    ax.set_facecolor(C_BG)
    ax.set_xlim(-0.3, FIG_W - 0.5)
    ax.set_ylim(-2.5, 33.5)
    ax.axis("off")

    # ── Title ─────────────────────────────────────────────────────────────────
    ax.text(
        FIG_W / 2, 33.0,
        "2026 FIFA World Cup — Predicted Bracket",
        ha="center", va="center", fontsize=15, fontweight="bold",
        color=C_CHAMP_BOR, zorder=5,
    )
    ax.text(
        FIG_W / 2, 32.3,
        "Ensemble blend: 30% LightGBM Poisson + 70% Elo-formula (α=0.70)  ·  Elo ratings through June 10 2026  ·  Live momentum EWMA",
        ha="center", va="center", fontsize=8, color=C_TEXT_DIM, zorder=5,
    )

    # ── Round headers ──────────────────────────────────────────────────────────
    for col_idx, (_, label, _) in enumerate(ROUNDS):
        hx = col_idx * COL_W + BOX_W / 2
        ax.text(
            hx, 31.6, label,
            ha="center", va="center", fontsize=8.5, fontweight="bold",
            color=C_ROUND_HDR, zorder=5,
        )

    # ── Draw rounds and collect winner y-positions for connectors ─────────────
    prev_y_winners: list[float] = []
    prev_x_right:   list[float] = []

    for col_idx, (round_key, label, n_matches) in enumerate(ROUNDS):
        matches = bracket[round_key]
        x_left  = col_idx * COL_W

        curr_y_winners: list[float] = []
        curr_x_right:   list[float] = []

        for mi, match in enumerate(matches):
            y_winner, x_right = draw_match(
                ax, x_left, match, col_idx, mi, n_matches, bracket["champion"]
            )
            curr_y_winners.append(y_winner)
            curr_x_right.append(x_right)

        if prev_y_winners:
            for mi in range(n_matches):
                pa_idx = mi * 2
                pb_idx = mi * 2 + 1
                ya = prev_y_winners[pa_idx]
                yb = prev_y_winners[pb_idx]
                draw_connector(ax, prev_x_right[pa_idx], ya,
                               x_left, _box_centre_y(col_idx, mi, n_matches, 0))
                draw_connector(ax, prev_x_right[pb_idx], yb,
                               x_left, _box_centre_y(col_idx, mi, n_matches, 1))

        prev_y_winners = curr_y_winners
        prev_x_right   = curr_x_right

    # ── Third-Place Playoff ───────────────────────────────────────────────────
    ax.text(
        COL_W * 3 + BOX_W / 2, -0.7,
        "Third-Place Playoff",
        ha="center", va="center", fontsize=8.5, fontweight="bold",
        color=C_ROUND_HDR, zorder=5,
    )

    tp_match = bracket["third_place_playoff"][0]
    tp_x     = COL_W * 3

    for pos, team in enumerate([tp_match["team_a"], tp_match["team_b"]]):
        cy = -1.45 - pos * (BOX_H + H_GAP)
        is_winner = (team == tp_match["winner"])
        fill   = C_WINNER_BOX if is_winner else C_PANEL
        border = C_WINNER_BOR if is_winner else C_BORDER
        lw     = 2.0 if is_winner else 0.8
        box = FancyBboxPatch(
            (tp_x, cy - BOX_H / 2.0), BOX_W, BOX_H,
            boxstyle="round,pad=0.04",
            linewidth=lw, edgecolor=border, facecolor=fill, zorder=3,
        )
        ax.add_patch(box)
        txt_col = C_TEXT_MAIN if is_winner else C_TEXT_DIM
        ax.text(
            tp_x + 0.15, cy, _short(team),
            ha="left", va="center", fontsize=7.2, color=txt_col,
            fontweight="bold" if is_winner else "normal", zorder=4,
        )
        if is_winner:
            ax.text(
                tp_x + BOX_W - 0.12, cy, tp_match["score_display"],
                ha="right", va="center", fontsize=6.5,
                color=C_SCORE, fontstyle="italic", zorder=4,
            )

    ax.text(
        tp_x + BOX_W + 0.12, -1.45, "[3rd]  " + bracket["third_place"],
        ha="left", va="center", fontsize=8, color="#cd7f32", fontweight="bold", zorder=5,
    )

    # ── Champion banner ────────────────────────────────────────────────────────
    champ_x = COL_W * 4 + BOX_W + 0.2
    ax.text(champ_x, 16.5, "2026 WORLD CUP",
            ha="left", va="center", fontsize=9, fontweight="bold",
            color=C_CHAMP_BOR, zorder=5)
    ax.text(champ_x, 15.8, "CHAMPION",
            ha="left", va="center", fontsize=8.5,
            color=C_TEXT_DIM, zorder=5)
    ax.text(champ_x, 15.1, bracket["champion"],
            ha="left", va="center", fontsize=11, fontweight="bold",
            color=C_CHAMP_BOR, zorder=5)
    ax.text(champ_x, 14.4, "* * * * *",
            ha="left", va="center", fontsize=10,
            color=C_CHAMP_BOR, zorder=5)

    # ── Legend ─────────────────────────────────────────────────────────────────
    legend_x = 0.05
    legend_y = -1.5
    legend_items = [
        (C_WINNER_BOX, C_WINNER_BOR, "Match winner"),
        (C_CHAMP_BOX,  C_CHAMP_BOR,  "World Cup Champion"),
        (C_PANEL,      C_BORDER,     "Eliminated team"),
    ]
    for i, (fc, ec, label) in enumerate(legend_items):
        bx = legend_x + i * 2.2
        patch = FancyBboxPatch(
            (bx, legend_y - 0.22), 1.0, BOX_H,
            boxstyle="round,pad=0.03",
            linewidth=1.2, edgecolor=ec, facecolor=fc, zorder=3,
        )
        ax.add_patch(patch)
        ax.text(
            bx + 1.08, legend_y - 0.22 + BOX_H / 2, label,
            ha="left", va="center", fontsize=6.8, color=C_TEXT_DIM, zorder=4,
        )

    plt.tight_layout(pad=0.3)
    return fig


# ===========================================================================
# PART 3 — README generator
# ===========================================================================

def generate_readme(bracket: dict) -> str:
    champ     = bracket["champion"]
    runner_up = bracket["runner_up"]
    third     = bracket["third_place"]

    return f"""# 2026 FIFA World Cup Prediction System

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
| 🏆 Champion | **{champ}** |
| 🥈 Runner-Up | **{runner_up}** |
| 🥉 Third Place | **{third}** |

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
"""


# ===========================================================================
# Entry point
# ===========================================================================

def main() -> None:
    print("\n=== 2026 World Cup Visualization Suite ===\n")

    # ── Groups dashboard ──────────────────────────────────────────────────────
    if GS_JSON_PATH.exists():
        print(f"Loading group stage results from {GS_JSON_PATH} …")
        with open(GS_JSON_PATH, encoding="utf-8") as f:
            groups_data = json.load(f)
        print("Drawing group standings dashboard …")
        fig_groups = generate_groups_image(groups_data)
        fig_groups.savefig(GROUPS_PNG, dpi=150, bbox_inches="tight", facecolor=C_BG)
        plt.close(fig_groups)
        print(f"Saved → {GROUPS_PNG}")
    else:
        print(f"WARNING: {GS_JSON_PATH} not found — skipping groups image.")
        print("Run `python src/simulate_knockout_stage.py` first.")

    # ── Bracket diagram ───────────────────────────────────────────────────────
    if not JSON_PATH.exists():
        print(f"ERROR: {JSON_PATH} not found.")
        print("Run `python src/simulate_knockout_stage.py` first.")
        return

    print(f"\nLoading bracket results from {JSON_PATH} …")
    with open(JSON_PATH, encoding="utf-8") as f:
        bracket = json.load(f)

    print("Drawing bracket diagram …")
    fig = draw_bracket(bracket)
    fig.savefig(PNG_PATH, dpi=300, bbox_inches="tight", facecolor=C_BG)
    plt.close(fig)
    print(f"Saved → {PNG_PATH}")

    # ── README ────────────────────────────────────────────────────────────────
    readme_path = ROOT / "README.md"
    print(f"\nWriting README.md → {readme_path} …")
    readme_path.write_text(generate_readme(bracket), encoding="utf-8")
    print(f"Saved → {readme_path}")

    print(f"\n2026 Champion : {bracket['champion']}")
    print(f"Runner-Up     : {bracket['runner_up']}")
    print(f"Third Place   : {bracket['third_place']}")
    print("\nDone.")


if __name__ == "__main__":
    main()
