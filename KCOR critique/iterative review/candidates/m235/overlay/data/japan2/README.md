# Japan2 recorded age groups

**Historical material for information only.** The Japan2 converter, pipeline, worksheets and outputs document prior work. The commands below document how those analyses were produced. Japan2 is outside the scope of routine KCOR review.

The Japanese registry extracts give a person's age band and its reference date. The KRF export keeps these as `AgeBand` and `AgeReferenceDate`. Japan2 leaves `YearOfBirth` blank when exporting those fields because the registry does not provide a single birth year.

The weekly count workbook uses opaque numeric keys in the existing `YearOfBirth` field to keep age-group histories distinct. Read `SourceAgeGroup` in the count workbook and `population_label` in the KCOR output for the actual age labels. Groups retain their source resolution, including `100+`. Reference dates vary by extract and remain in the KRF and adapted person-level CSV.

A source band that could contain people born after enrollment cannot define a fixed cohort at that date. The converter lists affected bands in `SourceAgeBandsWithheld` and reports totals for all available ages. For the standard born-1960-or-later request, `Birth1960Status` and `Birth1960AmbiguousRecords` describe whether source bands leave membership unresolved. Recorded age-band analyses use the supplied bands instead of birth-year-filtered runs.

Run make KCOR DATASET=japan2 from the repository root to rebuild from the source extracts. The earlier bundled workbooks document past analyses for information only. The ordinary workbook supports person-bootstrap intervals within the recorded bands. Explicit birth-year selections, including the dedicated birth-year Monte Carlo run, require compatible birth-year input.

The KCOR pipeline builds a separate full-history input, `krf_kcor.csv`. Run `make convert DATASET=japan2` for a standalone export with its configured date bounds. If those bounds omit recorded doses, the export carries a truncation marker and the KCOR adapter rejects it. Rebuild older exports from source before reusing them for enrollment-dose analysis.

## Mortality coverage for the historical Japan2 route

For a fixed-cohort KCOR build, enter the confirmed inclusive mortality coverage end and evidence for each selected extract in the converter YAML. Keys are the exact source filenames. The structure is:

    mortalityCoverage:
      example.csv.xz:
        endDate: "2024-06-30"
        evidence: "Written registry confirmation of complete mortality follow-up through this date"

That date and evidence illustrate the format. The bundled configuration has no verified dates. Supply actual source documentation before running the pooled analysis. The pipeline uses the last complete ISO week supported by every selected extract. It reports requested endpoints beyond that week as unavailable. Dates of death or vaccination events and standalone export metadata do not establish complete follow-up. If a source has no documented end, the pooled build stops. Rebuild older count workbooks from the verified inputs.

The standalone historical Japanese analysis remains available for information only.
