"""Recorded age bands used as cohort identifiers in the weekly count workbook."""

import re

import pandas as pd


AGE_COLUMNS = ("AgeBand", "AgeReferenceDate")
AGE_KEY_BASE = 1_000_000
AGE_KEY_STOP = 1_151_000


def age_band_bounds(label):
    """Return inclusive age bounds. A missing upper bound means open-ended."""
    match = re.fullmatch(r"(\d{1,3})(?:-(\d{1,3})|(\+))?", str(label).strip())
    if not match:
        return None
    lower = int(match[1])
    upper = None if match[3] else int(match[2] or match[1])
    if lower > 150 or (upper is not None and not lower <= upper <= 150):
        return None
    return lower, upper


def age_band_key(label):
    bounds = age_band_bounds(label)
    if bounds is None:
        return -1
    lower, upper = bounds
    return AGE_KEY_BASE + 1000 * lower + (999 if upper is None else upper)


def is_source_age_key(key):
    """Works for both a scalar and the numeric YearOfBirth column."""
    return (key >= AGE_KEY_BASE) & (key < AGE_KEY_STOP)


def source_age_label(key):
    lower, upper = divmod(int(key) - AGE_KEY_BASE, 1000)
    if upper == 999:
        return f"Source age {lower}+"
    return f"Source age {lower}" if lower == upper else f"Source age {lower}–{upper}"


def birth_date_bounds(label, reference):
    """Derive the earliest and latest possible birth dates from completed ages."""
    bounds = age_band_bounds(label)
    if bounds is None or pd.isna(reference):
        return pd.NaT, pd.NaT
    lower, upper = bounds
    latest = reference - pd.DateOffset(years=lower)
    earliest = (reference - pd.DateOffset(years=upper + 1) + pd.Timedelta(days=1)
                if upper is not None else pd.NaT)
    return earliest, latest


def source_age_metadata(frame):
    """Return keys and possible birth bounds without imputing a birth year."""
    labels = frame["AgeBand"].fillna("").str.strip()
    dates = pd.to_datetime(frame["AgeReferenceDate"], format="%Y-%m-%d", errors="coerce")
    unique = pd.DataFrame({"label": labels, "reference": dates}).drop_duplicates()
    keys = unique["label"].map(age_band_key)
    windows = [birth_date_bounds(row.label, row.reference) for row in unique.itertuples(index=False)]
    lookup = pd.DataFrame(windows, columns=["EarliestBirthDate", "LatestBirthDate"],
                          index=pd.MultiIndex.from_frame(unique))
    lookup["AgeKey"] = keys.to_numpy()
    return lookup.reindex(pd.MultiIndex.from_arrays([labels, dates])).set_axis(frame.index)
