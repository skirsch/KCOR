"""Aggregate follow-up for missing-value sentinels and dose sequence semantics."""
from pathlib import Path
from collections import Counter
import json
import pandas as pd

root=Path(__file__).resolve().parents[2]
counts=Counter()
cols=['Infekce','Pohlavi','RokNarozeni','Datum_Prvni_davka','Datum_Druha_davka',
      'Datum_Treti_davka','OckovaciLatkaKod_Prvni_davka','DatumUmrtiLPZ']
for f in pd.read_csv(root/'data/Czech/records.csv',usecols=cols,dtype=str,keep_default_na=False,chunksize=500000):
    b=f[f.Infekce.isin(['','1'])]
    for label,g in [('base',b),('initiators2021',b[b.Datum_Prvni_davka.str.startswith('2021-')])]:
        counts[label+'_n']+=len(g)
        counts[label+'_missing_age']+=int(g.RokNarozeni.isin(['','-']).sum())
        counts[label+'_missing_sex']+=int(g.Pohlavi.eq('').sum())
        counts[label+'_missing_either']+=int((g.RokNarozeni.isin(['','-'])|g.Pohlavi.eq('')).sum())
    z=b[b.Datum_Treti_davka.ne('')&b.Datum_Druha_davka.eq('')]
    unknown=b[b.RokNarozeni.isin(['','-'])]
    counts['unknown_age_ever_first_dose']+=int(unknown.Datum_Prvni_davka.ne('').sum())
    counts['unknown_age_recorded_death']+=int(unknown.DatumUmrtiLPZ.ne('').sum())
    counts['unknown_age_recorded_infection']+=int(unknown.Infekce.ne('').sum())
    for brand,n in z.OckovaciLatkaKod_Prvni_davka.value_counts().items():
        counts['third_without_second_firstbrand_'+brand]+=int(n)
out=Path(__file__).resolve().parent/'out/demographics_followup.json'
out.write_text(json.dumps(dict(counts),indent=2))
print(out.read_text())
