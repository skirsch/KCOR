# 22.4 Lost fit warnings in two reports

An older Monte Carlo workbook with a separate sheet for each draw could report a finite fallback and its intervals with blank fit warnings. The sensitivity grid could mark a cell as successful even when both arms had an unidentified fit. The failure is in the delivery of the fit status. It follows the reporting issue in [20.1](../20.1/README.md).

In m186 each numeric worksheet receives its draw identifier before fitting. Endpoint rows and the interval report reuse the diagnostics for that draw. The sensitivity grid checks both arms at the reference and endpoint. A finite flagged value remains numeric in Excel and carries a visible audit-only warning. The companion CSV retains the amount, the warning, and the individual arm statuses.

The regression exercises both layouts through the workbook writer and reopens the Excel grid. [Review evidence](../../iterative%20review/evaluations/22/c2-handoff-reassessment.md) · [Source patch and follow-up](../../iterative%20review/evaluations/22/post-review-revisions.md)
