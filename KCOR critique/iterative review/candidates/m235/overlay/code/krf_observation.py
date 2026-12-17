"""Guard the death-only weekly conversion against recorded KRF exits."""

from pathlib import Path

import pandas as pd


OBSERVATION_COLUMNS = ("CensorDate", "KRFDeathDate")
COMMON_MORTALITY_END = "KRFCommonMortalityEndDate"


def common_mortality_end(frame, *, required=False):
    if COMMON_MORTALITY_END not in frame:
        if required:
            raise ValueError("Japan2 input lacks documented common mortality coverage. Rebuild from source with mortalityCoverage.")
        return None
    values = frame[COMMON_MORTALITY_END]
    dates = pd.to_datetime(values, format="%Y-%m-%d", errors="coerce")
    if dates.empty or dates.isna().any() or dates.nunique() != 1:
        raise ValueError("Expected one verified common mortality end date throughout the input")
    return dates.iloc[0]


def parse_censor_dates(values):
    """An empty cell is absent; a nonblank cell must be an ISO date."""
    text = values.fillna("").str.strip()
    dates = pd.to_datetime(text, format="%Y-%m-%d", errors="coerce")
    invalid = text.ne("") & (~text.str.fullmatch(r"\d{4}-\d{2}-\d{2}") | dates.isna())
    if invalid.any():
        raise ValueError(f"Invalid KRF CensorDate in {int(invalid.sum())} record(s). Use YYYY-MM-DD.")
    return dates


def read_administrative_end(sidecar_path):
    """Read an explicitly designated registry-wide observation cutoff."""
    if not sidecar_path:
        return None
    import yaml

    document = yaml.load(Path(sidecar_path).read_text(encoding="utf-8-sig"), Loader=yaml.BaseLoader)
    configured = document.get("observationEndDate") if isinstance(document, dict) else None
    value = str(configured)
    cutoff = pd.to_datetime(value, format="%Y-%m-%d", errors="coerce")
    if pd.isna(cutoff) or cutoff.date().isoformat() != value:
        raise ValueError(f"{sidecar_path}: observationEndDate must be an inclusive YYYY-MM-DD date")
    return cutoff


def _last_complete_week_end(date):
    return date.normalize() - pd.Timedelta(days=(date.weekday() + 1) % 7)


def observed_calendar_end(frame, last_event, administrative_end=None):
    """Extend the event-based horizon only where KRF observation is documented."""
    if administrative_end is not None:
        return _last_complete_week_end(administrative_end)
    if "CensorDate" not in frame:
        return last_event

    # DateOfDeath is the Monday of the death week. People dead by the last
    # recorded event cannot contribute later risk, even with a blank CensorDate.
    survivors = frame.loc[frame["DateOfDeath"].isna(), "CensorDate"]
    if survivors.empty or survivors.isna().any():
        return last_event
    documented_end = _last_complete_week_end(survivors.min())
    if pd.isna(last_event) or documented_end > last_event + pd.Timedelta(days=6 - last_event.weekday()):
        return documented_end
    return last_event


def reject_early_krf_exits(frame, last_week):
    """Validate observation through the final included week for live subjects."""
    if "CensorDate" not in frame:
        return
    week_date = pd.Timestamp(last_week)
    week_end = week_date + pd.Timedelta(days=6 - week_date.weekday())
    censor = frame["CensorDate"]
    # Use the original day-level death date. A week label cannot establish
    # whether a death within the same week preceded the observation end.
    known_death = frame["KRFDeathDate"].le(censor)
    exits = censor.lt(week_end) & ~known_death
    if exits.any():
        first = censor.loc[exits].min().date()
        raise ValueError(
            f"KRF CensorDate: {int(exits.sum())} record(s) end observation before "
            f"the final included week ends on {week_end.date()} "
            f"(earliest observation end {first}). "
            "The death-only KCOR workflow cannot count this follow-up. "
            "Use observations that cover the analysis period or an exit-aware analysis."
        )
