"""Canonical treatment profile names used by range CSV exports and analysis.

Treatment profile names — SONIK QA Vision Tool

Behaviour:
    Normalises profile spellings (C2, T1, LUQ-RUQ) used by exports/analysis.
Implementation:
    _profile_key = re.sub(r"[^a-z0-9]", "", casefold); maps to
    TREATMENT_PROFILES; unknown names are preserved.
See: docs/SONIK QA Vision tool -codebase.md §11
"""

import re


TREATMENT_PROFILES = (
    "C2-(Left, Middle, Right)",
    "T1-(Left, Middle, Right)",
    "LUQ-RUQ",
)


def _profile_key(value):
    return re.sub(r"[^a-z0-9]", "", value.casefold())


_CANONICAL_PROFILES = {
    _profile_key(profile): profile for profile in TREATMENT_PROFILES
}


def canonical_treatment_profile(value):
    """Normalize known profile spelling variants; preserve custom profile names."""
    profile = (value or "").strip()
    return _CANONICAL_PROFILES.get(_profile_key(profile), profile)
