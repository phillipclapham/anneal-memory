"""The one bound on a retention day count and the one place a retention cutoff
string is built.

Cutoffs are compared as strings against stored ``...Z`` timestamps, and ``%Y``
is not zero-padded on glibc, so a cutoff before year 1000 would print as
"700-..." and sort after "2026-..." (everything looks old). 365000 days keeps
the cutoff in year 1000 or later, which stays four digits; past about 739000
the subtraction overflows before year 1.
"""

from __future__ import annotations

import argparse
import numbers
from datetime import datetime, timedelta, timezone

MAX_RETENTION_DAYS = 365000


def check_retention_days(days: int, name: str = "days") -> int:
    """Return ``days`` if it is a whole number from 0 to MAX_RETENTION_DAYS."""
    if isinstance(days, bool) or not isinstance(days, numbers.Integral):
        raise ValueError(f"{name} must be a whole number of days, got {days!r}")
    days = int(days)
    if not 0 <= days <= MAX_RETENTION_DAYS:
        raise ValueError(f"{name} must be from 0 to {MAX_RETENTION_DAYS}, got {days}")
    return days


def retention_cutoff(days: int, name: str = "days") -> str:
    """The ``%Y-%m-%dT%H:%M:%S.%fZ`` cutoff ``days`` ago, year always four digits."""
    days = check_retention_days(days, name)
    since = datetime.now(timezone.utc) - timedelta(days=days)
    return f"{since.year:04d}" + since.strftime("-%m-%dT%H:%M:%S.%fZ")


def retention_days_arg(value: str) -> int:
    """argparse type for a retention day-count flag: whole days, 0 to the bound."""
    try:
        days = int(value)
    except ValueError:
        raise argparse.ArgumentTypeError("invalid day count: not a whole number") from None
    if not 0 <= days <= MAX_RETENTION_DAYS:
        raise argparse.ArgumentTypeError(
            f"must be a whole number of days from 0 to {MAX_RETENTION_DAYS}"
        )
    return days
