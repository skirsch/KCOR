import os
from pathlib import Path
import numpy as np
import pandas as pd
here=Path(__file__).resolve().parent
edition=Path(os.environ.get("KCOR_REVIEW_EDITION", Path.cwd())).resolve()
cohort=pd.read_excel(edition/"data/Czech/KCOR_CMR.xlsx",sheet_name="2021_24",
    usecols=["YearOfBirth","Dose","ISOweekDied","Alive","Dead"])
cohort=cohort.loc[cohort.Dose.eq(0) & cohort.ISOweekDied.between("2021-24","2024-14")]
summed=cohort.groupby(["YearOfBirth","ISOweekDied"])[["Alive","Dead"]].sum()
expected=summed.loc[-2].index
all_known=summed.loc[-2]-summed.loc[-1]
bands=summed.index.get_level_values(0).unique()
known=bands[bands>0]
counts=[]
for band in known:
 d=summed.loc[band].reindex(expected)
 assert d.notna().all().all()
 x=d.to_numpy(np.int64).T
 assert (x[0][1:]==(x[0]-x[1])[:-1]).all()
 counts.append(x)
counts=np.asarray(counts)
np.testing.assert_array_equal(counts.sum(axis=0),all_known.to_numpy().T)
np.savez_compressed(here/"2021-w24-dose0-history-counts.npz",weeks=expected.to_numpy(dtype="U7"),bands=known.to_numpy(),counts=counts)
quiet=np.logical_or.reduce([expected.to_series().between(a,b) for a,b in
        [("2021-26","2021-36"),("2022-22","2022-25"),("2023-19","2023-40"),("2024-11","2024-14")]])
assert quiet.sum()==41
for dec in np.unique(known//10*10):
 x=counts[(known//10*10)==dec].sum(axis=0)
 print(dec, x[0,0],int(x[1,quiet].sum()),int((x[1,quiet]==0).sum()))
