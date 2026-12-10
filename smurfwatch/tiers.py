"""Rank scale helpers.

Ranks map to one ordinal scale measured in divisions: Iron IV at 0 LP is 0.0,
each division adds 1, LP adds a fraction, Diamond I is 27, and the apex tiers
(Master, Grandmaster, Challenger) start at 28 and climb by LP / 100.
"""
from __future__ import annotations

import math

TIERS = ["IRON", "BRONZE", "SILVER", "GOLD", "PLATINUM", "EMERALD", "DIAMOND",
         "MASTER", "GRANDMASTER", "CHALLENGER"]
APEX = {"MASTER", "GRANDMASTER", "CHALLENGER"}
DIVISIONS = ["IV", "III", "II", "I"]


def rank_to_number(tier, division=None, lp=0):
    """Return the ordinal rank, or NaN when the tier is unknown or missing."""
    if not isinstance(tier, str) or tier not in TIERS:
        return float("nan")
    try:
        lp = float(lp)
        if math.isnan(lp):
            lp = 0.0
    except (TypeError, ValueError):
        lp = 0.0
    if tier in APEX:
        return 28.0 + lp / 100.0
    d = DIVISIONS.index(division) if isinstance(division, str) and division in DIVISIONS else 0
    return TIERS.index(tier) * 4 + d + min(lp, 100.0) / 100.0


def number_to_rank(x):
    """Inverse of rank_to_number, used by the synthetic data generator."""
    x = float(x)
    if x >= 28.0:
        lp = (x - 28.0) * 100.0
        tier = "MASTER" if lp < 500 else ("GRANDMASTER" if lp < 1000 else "CHALLENGER")
        return tier, "I", int(round(lp))
    x = max(0.0, min(x, 27.999))
    t = int(x // 4)
    d = int(x % 4)
    lp = min(int(round((x - int(x)) * 100)), 99)
    return TIERS[t], DIVISIONS[d], lp
