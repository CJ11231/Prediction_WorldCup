"""
generate_advanced_lookups.py — 2026 World Cup Environmental Lookup Tables
=========================================================================
Hardcoded reference data for venue environment features used during
2026 simulation inference.  Imported by feature_engineering.py (for
historical backfill) and by simulate_2026_world_cup.py (for inference).

Usage:
    from generate_advanced_lookups import (
        CITY_CLIMATE_STRESS,
        GROUP_CITY_2026,
        group_climate_stress_2026,
    )
"""
from __future__ import annotations

# ---------------------------------------------------------------------------
# Climate Stress Index — 16 official 2026 FIFA World Cup host cities
# ---------------------------------------------------------------------------
# Scale:
#   0 = mild / cool (Pacific-maritime or Great-Lakes summer)
#   1 = warm but manageable (dry Mediterranean or continental)
#   2 = hot and humid (Southern US summer; Mexican plateau heat + altitude)
#   3 = extreme heat + humidity (Gulf Coast US; northern Mexico desert)
#
# Values are based on historical June–July daytime temperature and
# wet-bulb conditions at each stadium city.
CITY_CLIMATE_STRESS: dict[str, int] = {
    # ── Extreme heat + humidity (Wet-Bulb Globe Temperature often > 28 °C) ──
    "Houston":       3,
    "Miami":         3,
    "Monterrey":     3,
    # ── Hot / humid summer (significant physiological load) ─────────────────
    "Atlanta":       2,
    "New York":      2,
    "Dallas":        2,
    "Mexico City":   2,   # high altitude (2 240 m) adds respiratory stress
    # ── Warm but manageable ──────────────────────────────────────────────────
    "Kansas City":   1,
    "Philadelphia":  1,
    "Boston":        1,
    "Los Angeles":   1,
    "Guadalajara":   1,
    # ── Cool / comfortable (Pacific-maritime or Great-Lakes climate) ─────────
    "San Francisco": 0,
    "Seattle":       0,
    "Toronto":       0,
    "Vancouver":     0,
}

# ---------------------------------------------------------------------------
# 2026 Group → Representative Host City
# ---------------------------------------------------------------------------
# Plausible assignment based on FIFA's announced regional allocation for
# the 48-team, 12-group tournament format.  Each group's three matches
# are assumed to be hosted in one primary city / metro area.
GROUP_CITY_2026: dict[str, str] = {
    "A": "Guadalajara",    # Mexico (central)
    "B": "Toronto",        # Canada East
    "C": "Miami",          # Southeast US
    "D": "Dallas",         # South-Central US
    "E": "Los Angeles",    # West Coast US
    "F": "Seattle",        # Pacific Northwest
    "G": "Houston",        # Gulf Coast US
    "H": "Atlanta",        # Southeast US
    "I": "New York",       # Northeast US
    "J": "Mexico City",    # Mexico (capital)
    "K": "Vancouver",      # Canada West
    "L": "Monterrey",      # Mexico (North)
}


def group_climate_stress_2026(group_id: str) -> int:
    """Return the climate stress index for a 2026 WC group's host city."""
    city = GROUP_CITY_2026.get(group_id, "Kansas City")
    return CITY_CLIMATE_STRESS.get(city, 1)
