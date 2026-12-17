# Corrected prior-death export

The ordinary converter now initializes its calendar at enrollment when the first event lies later and resets prior deaths separately within every fixed cohort and inclusive aggregate. The originally archived Czech CMR workbook remains the source used by the preserved analyses and retains its recorded hash.

The following command regenerates the corrected auxiliary field for the historical Czech workbook into a separate new export. It modifies only `cumDead_prev`, preserving the original dates, group membership, opening risk and death counts.

```sh
python analysis/converter_accounting/repair_prior_death_export.py data/Czech/KCOR_CMR.xlsx KCOR_CMR-corrected.xlsx analysis/converter_accounting/export-audit.json
```

The [audit](export-audit.json) records the counts of changed cells and checks opening-risk recurrence for each enrollment. New runs of the ordinary converter directly produce the corrected field.
