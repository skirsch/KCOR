# KCOR m235 follow-up to PR #6

m235 carries forward the approved corrections made after m206 and the ten new fixes from the final Sol batch. The scope includes input and follow-up validation, publication safeguards, reproducible paper builds, and interpretation of exit-capable hazards.

- [Lead-author briefing](../../../PR-BRIEFING.md)
- [Technical presentation](../../../PR-PRESENTATION.md)
- [Ten findings with before and after details](review-findings.md)
- [State and verification](../../../CURRENT-STATE.md)
- [Clean manuscript and supplement](overlay/documentation/preprint/paper.pdf)
- [Linked redline for rounds 76–79](KCOR-redline.pdf)

Run the same overlay workflow used for m206.

    python "KCOR critique/iterative review/candidates/m235/materialize.py" --verify
    python "KCOR critique/iterative review/candidates/m235/materialize.py" ../KCOR-m235

The manifest records the overlay checksums. It applies the files after the merged [m206 checkpoint](../m206/README.md) and reuses inherited data artifacts. Native Czech conversion from raw records requires the documented mortality observation endpoint described in the findings.


## Manuscript refresh (2026-12-17)

The clean paper was refreshed after m235: the abstract spells out Kirsch Cumulative Outcomes Ratio; Jasmin Cardinal Pr?vost is listed second without an affiliation; Box 1 is kept on one page; bootstrap implementation detail is in Supplement S11; S8 retains validation for the current early-calibrated estimator; and Figure 2.10's feedback arrow reaches step 1. The clean PDF is `KCOR-paper-final.pdf`. The cumulative redline has not yet been regenerated for this manuscript refresh and should not be treated as matching the final PDF.
