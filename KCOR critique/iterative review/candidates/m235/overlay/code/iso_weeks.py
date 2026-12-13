"""Parse real ISO calendar weeks without rolling an invalid week into the next year."""
from datetime import datetime
import re


def parse_iso_week(value):
    """Return the Monday of a valid ISO week, as a datetime."""
    match = re.fullmatch(r"([0-9]{4})[-_][Ww]?([0-9]{1,2})", str(value).strip())
    if match:
        try:
            return datetime.fromisocalendar(int(match[1]), int(match[2]), 1)
        except ValueError:
            pass
    raise ValueError(f"Invalid ISO week {value!r}; expected a real ISO year and week")
