# m220 — 15.2 Japan2 recorded age bands

2026-12-11. Parent [m219](follow-up-m219.md). The user approved preserving recorded source age groups and flagging unsupported birth-year comparisons.

## Before

The Japan2 converter calculated one proxy birth year from the upper endpoint of each age range, rounded to a five-year start, and the adapter assigned a five-year birth label. Subsequent birth-year cuts could assign an entire straddling source band to one side. The input parser also made the recorded 100+ band unknown. The seven raw extracts contain 4,977 records in that band. [Original finding](15/adjudication.md#r15-a2-japan2-source-age-intervals) · [Boundary recurrence](19/adjudication.md#196-age-intervals-cross-the-reported-five-year-birth-boundaries).

## After

KRF and the adapted CSV preserve the reported band and reference date. The count workbook carries each source band as a distinct cohort key, and the weekly workbook displays its actual source age label. Native birth-year inputs retain their existing path. The Japan2 cutoff metadata explicitly reports unresolved born-1960-or-later membership and the count at enrollment. The weekly output withholds the birth-year-filtered comparison and retains the ordinary person bootstrap for source age cohorts. The Make pipeline requires the source age representation when rebuilding Japan2.

The age bands are measured at the source reference date. A band that could include people born after the analysis enrollment cannot define a fixed cohort at that earlier date. Such bands stay in the input and are listed as withheld in the analysis. Pooled and direct totals are labeled for the available age groups. The analysis rules and historical workbook status are documented in the [Japan2 guide](../../../../work/kcor-review-candidates/m220/data/japan2/README.md).

## Verification

The new tests cover exact compatible birth ranges across two reference dates, preservation of open-ended 100+, enrollment histories and primary workbooks, unavailable birth cutoffs, and ordinary person-bootstrap intervals. The Czech-format regression subset includes the previous KRF product and weekly shape tests. The real-data replay uses the full Makinohara extract at enrollment 2021-W44. Only summarized verification evidence is included here. The historical and synthetic ancestry is preserved via the parent checkpoint.

- Three Japan2 end-to-end tests and 18 regression tests passed. A stale historical workbook is rejected with instructions to rebuild it from source.
- The Makinohara replay covers 40,870 source records. The KRF export retains 210 records aged 100+ and the weekly count workbook includes 171 people aged 100+ at enrollment after existing eligibility screening. The weekly report retains the 100+ label and explicitly reports born-1960-or-later membership unresolved for 6,041 enrollment records. The 0–9 band is withheld at this enrollment date. See the [real-data check](m220-verification/verification.json).
- The real-data replay verifies the point and reporting pipeline for one municipality and enrollment. The workbook bootstrap was checked in the controlled fixture. A full seven-extract analysis was outside this verification run.
- The native Czech workbook and configuration and both manuscript PDFs match m219 by hash.

**Disposition.** Implemented locally. Independent confirmation pending. 15.6 is the remaining open item in this batch. [Evidence](m220-verification/) · [Manifest](m220-manifest.json).


See [m221](follow-up-m221.md) for the implementation of 15.6.
