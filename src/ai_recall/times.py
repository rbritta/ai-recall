"""Times: seconds since the epoch inside, ISO 8601 in the local time zone outside.

Nothing here goes through the C library's time functions on a date they cannot take (before 1970 on
Windows, past 3000 on some systems): one record from 1969, or a service answering "time": 1e20, must not
sink a sync or a search. A time that cannot be read is no time (None), never an error.

Local time on both sides: a bare date in `since` or `until` is a local date, and the dates shown are local,
so "yesterday" means the same day to the person, to the agent and to the filter.
"""

from __future__ import annotations

import math
import re
from datetime import date, datetime, timedelta, timezone

EPOCH = datetime(1970, 1, 1, tzinfo=timezone.utc)
FIRST = (datetime(1, 1, 2, tzinfo=timezone.utc) - EPOCH).total_seconds()
LAST = (datetime(9999, 12, 30, tzinfo=timezone.utc) - EPOCH).total_seconds()
BARE_DATE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
NUMBER = re.compile(r"^-?\d+(\.\d+)?$")
RELATIVE = {"d": 86400, "h": 3600, "m": 60}


def local_zone(dt: datetime | None = None):
    """The local zone for a naive datetime: the system's, daylight saving included, or today's offset when
    the system cannot tell for that date."""
    try:
        return (dt or datetime.now()).astimezone().tzinfo
    except (OSError, OverflowError, ValueError):
        return datetime.now().astimezone().tzinfo


def to_seconds(dt: datetime | date) -> float:
    if not isinstance(dt, datetime):
        dt = datetime(dt.year, dt.month, dt.day)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=local_zone(dt))
    return (dt - EPOCH).total_seconds()


def parse_time(value) -> float | None:
    """Seconds since the epoch, from epoch seconds or milliseconds, an ISO 8601 date or time (local when it
    has no offset), or a datetime. None for anything else, and for times outside years 1 to 9999."""
    if value is None or isinstance(value, bool) or value == "":
        return None
    if isinstance(value, (datetime, date)):
        t = to_seconds(value)
    elif isinstance(value, (int, float)):
        t = float(value)
        if not math.isfinite(t):
            return None
        if abs(t) > 1e11:  # milliseconds
            t /= 1000
    else:
        s = str(value).strip()
        if NUMBER.match(s):
            return parse_time(float(s))
        try:
            t = to_seconds(datetime.fromisoformat(s.replace("Z", "+00:00")))
        except (ValueError, OverflowError):
            return None
    return t if FIRST <= t <= LAST else None


def iso(t) -> str | None:
    """A time as ISO 8601 in the local zone, with its offset ("Z" for UTC); None when there is none."""
    if t is None or isinstance(t, bool):
        return None
    try:
        t = float(t)
    except (TypeError, ValueError):
        return None
    if not (math.isfinite(t) and FIRST <= t <= LAST):
        return None
    utc = EPOCH + timedelta(seconds=t)
    try:
        local = utc.astimezone()
    except (OSError, OverflowError, ValueError):
        local = utc.astimezone(local_zone())
    return local.isoformat(timespec="seconds").replace("+00:00", "Z")


def parse_when(value, end: bool = False) -> float | None:
    """A time filter: an ISO date or time (local unless it has an offset), epoch seconds, or relative
    ("7d", "12h", "30m"). A bare date as `until` means the end of that day."""
    if value is None or value == "":
        return None
    s = str(value).strip()
    if s[-1:] in RELATIVE and s[:-1].isdigit():
        back = RELATIVE[s[-1]] * int(s[:-1]) if len(s) < 12 else math.inf
        if back > 400 * 365 * 86400:
            raise ValueError(f"not a time: {value!r} (more than 400 years back)")
        return datetime.now(timezone.utc).timestamp() - back
    if NUMBER.match(s) and abs(float(s)) < 1e9:
        # "10" is 1970 as epoch seconds: a model that means ten days says so with "10d"
        raise ValueError(f"not a time: {value!r} (a bare number is epoch seconds; for days back write {s}d)")
    if end and BARE_DATE.match(s):
        try:
            return to_seconds(date.fromisoformat(s) + timedelta(days=1))
        except (ValueError, OverflowError):
            pass
    t = parse_time(s)
    if t is None:
        raise ValueError(f"not a time: {value!r} (use 2026-12-01, 2026-12-01T10:00, 7d or epoch seconds)")
    return t
