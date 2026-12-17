"""
KRF → Czech Adapter

Call using make command: 

    make CMR_from_krf DATASET=japan   # or any other dataset name

Purpose: Convert a KRF CSV (ID, YearOfBirth, DeathDate, VnDate/VnBrand, etc.) into a
synthetic "Czech-like" CSV with the exact 53-column header KCOR_CMR.py expects.

The adapter prepares the following fields for the weekly count workbook:
- YearOfBirth → YearOfBirth (as 4-digit year string)
- Sex (M/F/O) → numeric codes expected by KCOR_CMR input (1=Male, 2=Female, else empty)
- DeathDate (YYYY-MM-DD) → ISO week string YYYY-WW in DateOfDeath
- VnDate → first 6 doses mapped to Date_FirstDose..Date_SixthDose as ISO week strings
- Fills the remaining native columns with blanks
- Retains a nonblank person-specific CensorDate and the original death date.
  CMR rejects early nondeath observation ends within its included calendar;
  the final counted week requires observation through Sunday.

Usage:
  python3 krf_adapter.py <krf_input.csv> <czech_like_output.csv>
"""

import sys
import pandas as pd
from datetime import date

from krf_observation import COMMON_MORTALITY_END, OBSERVATION_COLUMNS, common_mortality_end, parse_censor_dates


CZECH_HEADER = [
    'ID', 'Infection', 'Sex', 'YearOfBirth', 'DateOfPositiveTest', 'DateOfResult', 'Recovered', 'Date_COVID_death',
    'Symptom', 'TestType', 'Date_FirstDose', 'Date_SecondDose', 'Date_ThirdDose', 'Date_FourthDose',
    'Date_FifthDose', 'Date_SixthDose', 'Date_SeventhDose', 'VaccineCode_FirstDose', 'VaccineCode_SecondDose',
    'VaccineCode_ThirdDose', 'VaccineCode_FourthDose', 'VaccineCode_FifthDose', 'VaccineCode_SixthDose',
    'VaccineCode_SeventhDose', 'PrimaryCauseHospCOVID', 'bin_Hospitalization', 'min_Hospitalization',
    'days_Hospitalization', 'max_Hospitalization', 'bin_ICU', 'min_ICU', 'days_ICU', 'max_ICU', 'bin_StandardWard',
    'min_StandardWard', 'days_StandardWard', 'max_StandardWard', 'bin_Oxygen', 'min_Oxygen', 'days_Oxygen',
    'max_Oxygen', 'bin_HFNO', 'min_HFNO', 'days_HFNO', 'max_HFNO', 'bin_MechanicalVentilation_ECMO',
    'min_MechanicalVentilation_ECMO', 'days_MechanicalVentilation_ECMO', 'max_MechanicalVentilation_ECMO',
    'Mutation', 'DateOfDeath', 'Long_COVID', 'DCCI'
]


def to_iso_week_str(dt_series: pd.Series) -> pd.Series:
    """Convert a date series to ISO week strings YYYY-WW; blank for NaT."""
    dt = pd.to_datetime(dt_series, errors='coerce')
    out = pd.Series("", index=dt.index, dtype=object)
    mask = dt.notna()
    if mask.any():
        iso = dt.dt.isocalendar()
        year = iso['year']
        week = iso['week']
        out.loc[mask] = year[mask].astype(int).astype(str) + '-' + week[mask].astype(int).astype(str).str.zfill(2)
    return out


def main() -> None:
    if len(sys.argv) < 3:
        print("Usage: python3 krf_adapter.py <krf_input.csv> <czech_like_output.csv>")
        sys.exit(1)
    krf_path, out_path = sys.argv[1], sys.argv[2]

    # Keep nonblank CensorDate text such as "NA" visible to validation.
    header = pd.read_csv(krf_path, nrows=0).columns
    if "KRFTruncatedDoseHistory" in header:
        raise SystemExit(
            "KRF dose history was truncated. Rebuild Japan2 from the original source "
            "using convert.py --for-kcor before assigning enrollment dose groups."
        )
    dtypes = {name: str for name in header if name != "CensorDate"}
    krf = pd.read_csv(krf_path, dtype=dtypes, converters={"CensorDate": str}, low_memory=False)
    req = {"ID", "YearOfBirth", "DeathDate"}
    if not req.issubset(set(krf.columns)):
        print(f"ERROR: Input does not look like KRF (missing required columns: {sorted(req - set(krf.columns))})")
        sys.exit(2)

    raw_death = krf["DeathDate"].str.strip()
    death_date = pd.to_datetime(raw_death, format="%Y-%m-%d", errors="coerce")
    recorded = raw_death.notna() & raw_death.ne("")
    invalid = recorded & (~raw_death.str.fullmatch(r"[0-9]{4}-[0-9]{2}-[0-9]{2}", na=False) | death_date.isna())
    if invalid.any():
        row = invalid.idxmax() + 2
        raise SystemExit(f"Invalid nonblank KRF DeathDate on CSV row {row}; expected a valid ISO calendar date")

    censor = parse_censor_dates(krf["CensorDate"]) if "CensorDate" in krf else None

    # Build base output with all empty strings
    out = pd.DataFrame({col: "" for col in CZECH_HEADER}, index=krf.index).copy()

    # Map straightforward fields
    out['ID'] = krf['ID'].astype(str)
    # Convert YearOfBirth numeric to 5-year bin labels (e.g., 1950-1954)
    try:
        yob_num = pd.to_numeric(krf['YearOfBirth'], errors='coerce')
        cohort_start = (yob_num // 5) * 5
        cohort_end = cohort_start + 4
        out['YearOfBirth'] = pd.Series(
            [f"{int(s)}-{int(e)}" if pd.notna(s) else "" for s, e in zip(cohort_start, cohort_end)],
            index=krf.index,
            dtype=object,
        )
    except Exception:
        out['YearOfBirth'] = krf['YearOfBirth'].astype(str)
    # Sex: KRF M/F/O → Czech numeric codes: 1 male, 2 female, else blank
    sex_map = {'M': '1', 'F': '2'}
    if 'Sex' in krf.columns:
        out['Sex'] = krf['Sex'].map(sex_map).fillna("")

    # Preserve supplied strata. CMR validates and buckets the values.
    out["DCCI"] = krf["DCCI"].fillna("-1") if "DCCI" in krf else "-1"

    # DeathDate to ISO week string (YYYY-WW)
    out['DateOfDeath'] = death_date.dt.strftime('%G-%V').fillna('')

    # Gather vaccination dates; pick first 6 by chronological order (to match Date_FifthDose and Date_SixthDose)
    vdate_cols = [c for c in krf.columns if c.startswith('V') and c.endswith('Date')]
    if vdate_cols:
        # Melt to long with a stable row id
        vd = krf.reset_index()[['index'] + vdate_cols].rename(columns={'index': 'row_id'})
        long = vd.melt(id_vars='row_id', var_name='vcol', value_name='date')
        # Keep the brand belonging to each date when sorting dose histories.
        brand_cols = [c[:-4] + "Brand" for c in vdate_cols]
        brands = krf.reindex(columns=brand_cols).reset_index().rename(columns={'index':'row_id'})
        brands = brands.melt(id_vars='row_id', var_name='vcol', value_name='brand')
        brands['vcol'] = brands['vcol'].str.replace(r'Brand$', 'Date', regex=True)
        long = long.merge(brands, on=['row_id','vcol'], validate='one_to_one')
        raw_vaccination = long['date'].str.strip()
        vaccination = pd.to_datetime(raw_vaccination, format="%Y-%m-%d", errors="coerce")
        recorded = raw_vaccination.notna() & raw_vaccination.ne("")
        invalid = recorded & (
            ~raw_vaccination.str.fullmatch(r"[0-9]{4}-[0-9]{2}-[0-9]{2}", na=False)
            | vaccination.isna()
        )
        if invalid.any():
            first = long.loc[invalid].iloc[0]
            raise SystemExit(
                f"Invalid nonblank KRF {first['vcol']} on CSV row {first['row_id'] + 2}; "
                "expected a valid ISO calendar date"
            )
        long['date'] = vaccination
        long = long.dropna(subset=['date']).sort_values(['row_id', 'date'])
        long['rank'] = long.groupby('row_id').cumcount() + 1
        first6 = long[long['rank'] <= 6].copy()
        if not first6.empty:
            first6['week'] = to_iso_week_str(first6['date'])
            week_wide = first6.pivot(index='row_id', columns='rank', values='week')
            week_wide.columns = [
                f'Date_{name}' for name in ['FirstDose', 'SecondDose', 'ThirdDose', 'FourthDose', 'FifthDose', 'SixthDose'][: len(week_wide.columns)]
            ]
            # Map back by row_id to original index
            for c in week_wide.columns:
                out.loc[week_wide.index, c] = week_wide[c].astype(str)
            # The KRF categories carry manufacturer information, not a
            # specific formulation. CO01/CO02 are the destination's P/M codes;
            # OTHER preserves a known other manufacturer without inventing a brand.
            brand = first6['brand'].fillna('').astype(str).str.strip()
            first6['code'] = brand.replace({'P':'CO01','M':'CO02','O':'OTHER'})
            brand_wide = first6.pivot(index='row_id',columns='rank',values='code')
            names = ['FirstDose','SecondDose','ThirdDose','FourthDose','FifthDose','SixthDose']
            for rank in brand_wide.columns:
                out.loc[brand_wide.index, 'VaccineCode_'+names[int(rank)-1]] = brand_wide[rank].fillna('')

    # The age-band extension is optional. Existing birth-year inputs retain
    # exactly the original header and representation.
    age_columns = ["AgeBand", "AgeReferenceDate"]
    present_age_columns = [name for name in age_columns if name in krf]
    if present_age_columns and present_age_columns != age_columns:
        raise SystemExit("KRF age bands require both AgeBand and AgeReferenceDate columns")
    for name in present_age_columns:
        out[name] = krf[name].fillna("")
    observation_columns = []
    if censor is not None and censor.notna().any():
        out["CensorDate"] = censor.dt.strftime("%Y-%m-%d").fillna("")
        death = death_date.where(censor.notna())
        out["KRFDeathDate"] = death.dt.strftime("%Y-%m-%d").fillna("")
        observation_columns = list(OBSERVATION_COLUMNS)
    coverage_columns = []
    cutoff = common_mortality_end(krf)
    if cutoff is not None:
        out[COMMON_MORTALITY_END] = cutoff.date().isoformat()
        coverage_columns.append(COMMON_MORTALITY_END)
    birth_columns = []
    if not present_age_columns:
        out["KRFSourceBirthYear"] = krf.YearOfBirth.where(krf.YearOfBirth.str.fullmatch(r"[0-9]{4}", na=False), "")
        birth_columns = ["KRFSourceBirthYear"]
    out = out[CZECH_HEADER + present_age_columns + observation_columns + coverage_columns + birth_columns]
    out.to_csv(out_path, index=False, encoding='utf-8')
    print(f"KRF adapter wrote: {out_path}")


if __name__ == '__main__':
    main()


