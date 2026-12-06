# KCOR m206 candidate

m206 keeps the four-week KCOR reference. It uses those four weeks to calibrate the opening mortality rate for each candidate frailty variance, then chooses the variance using the other designated quiet weeks. A change in mortality later in follow-up can therefore show up in anchored KCOR.

From the repository root, verify the frozen edition or materialize it into a new directory.

```sh
python "KCOR critique/iterative review/candidates/m206/materialize.py" --verify
python "KCOR critique/iterative review/candidates/m206/materialize.py" ../KCOR-m206
```

The materializer applies this overlay after [m201](../m201/README.md). Its manifest contains the SHA-256 of every changed file. The previous [m201 clean paper](../m201/overlay/documentation/preprint/paper.pdf) and [m201 redline](../m201/KCOR-redline.pdf) are preserved.

- [Review findings and correction details](review-findings.md)
- [Clean manuscript and supplement](overlay/documentation/preprint/paper.pdf) and [redline against m201](../../KCOR-redline.pdf)
- [Czech Table 8, S6 and sensitivity results](overlay/analysis/early_calibrated_replays/README.md)
- [Independent-dataset coverage validation](overlay/analysis/current_validation/README.md)
- [Joel’s v7.6 benchmark replay and all ten dispositions](<../../../Joel critique/README.md>)

After materializing, run the paper build from the candidate directory using the [existing build instructions](../m200/README.md#rebuild-the-manuscript).
