# m221 — 15.6 KRF observation-end guard

2026-12-11. Parent [m220](follow-up-m220.md). The user approved stopping death-only conversion when a recorded nondeath observation end falls inside the analysis calendar.

## Before and after

The adapter silently discarded the optional CensorDate field. The ordinary converter then counted people whose observation had already ended as still at risk. The review fixture retained three people in the week beginning July 5, 2021, when only two were still observed. [Original finding](15/adjudication.md#r15-b4-recorded-individual-censoring-is-discarded).

The adapter now preserves valid nonblank observation dates and the exact companion death date. Invalid nonblank observation dates fail explicitly. Ordinary and Monte Carlo conversion stop for an exit that occurs before the end of the last included week when a recorded death has yet to occur. The end date is treated as inclusive, so a fully covered final week ends on Sunday. A known death on or before the recorded observation end completes that person's history. The exact death date distinguishes death before and after an exit within the same ISO week.

The check uses the calendar the count workbook would produce, which also supplies the available weeks for fitting. An affected conversion leaves any existing output intact. Inputs already converted by earlier software must be rebuilt from KRF source to recover any discarded dates.

## Verification

- In the controlled three-person replay, m220 publishes an opening risk count of 3 and one death. The observed risk count is 2. m221 reports the early end and publishes no workbook.
- Ordinary and Monte Carlo tests verify rejection, including preservation of an existing output. Other cases test blank dates, exact end-of-week coverage, later end dates, a death after exit in the same week, and malformed dates.
- For the real Makinohara replay, the adapted CSV is byte-identical and both count-workbook sheets match m220 exactly. The estimator and manuscript are inherited from m220. All 22 targeted tests passed.

**Disposition.** 15.6 is implemented locally. No objections in the rounds 15–19 batch remain open for implementation. Independent confirmation of the latest corrections is pending.

[Verification](m221-verification/) · [Manifest](m221-manifest.json).

