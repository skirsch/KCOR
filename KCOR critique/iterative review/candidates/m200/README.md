# KCOR m200 review edition

This edition adds an incremental overlay to the [m185 package](../m185/README.md). It includes the code and manuscript evaluated through the [analyst-supplied wave-exponent series](../../evaluations/analyst-supplied-alpha/README.md), plus the approved Round 6 wording corrections. The latest blind review examined m199. See the [current review state](../../../CURRENT-STATE.md).

## Select and verify the edition

From the repository root, fetch the existing Git LFS content and run the materializer with Python 3.11 or newer.

~~~sh
git lfs pull
python "KCOR critique/iterative review/candidates/m200/materialize.py" --verify
python "KCOR critique/iterative review/candidates/m200/materialize.py" ../KCOR-m200
~~~

The materializer verifies SHA-256 hashes for all 1,415 candidate files before writing to a new directory. It reads each file from the m200 overlay, the m185 overlay, or the repository root according to the [manifest](manifest.json). The m185 materializer remains available for selecting the older edition.

## Rebuild the manuscript

The [clean PDF](overlay/documentation/preprint/paper.pdf) and [linked redline PDF](KCOR-redline.pdf) are ready to read. Within the materialized edition, build `documentation/preprint/paper.tex` with XeLaTeX. For the redline, copy [redline.tex](redline.tex) into that same preprint directory. Run XeLaTeX twice from there on each source to resolve cross-references. In the redline PDF, select the bracketed objection labels to jump to their descriptions.
