"""Read-only full Czech registry audit; outputs aggregates, never person records.

No causal effect is estimated. Comparison-pool counts are descriptive, not an
implementation of treatment assignment or grace-period handling.
"""
from pathlib import Path
from collections import Counter,defaultdict
import datetime as dt
import hashlib,json,subprocess
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[2]
OUT=Path(__file__).resolve().parent/'out'
SOURCE=ROOT/'data/Czech/records.csv'
OUT.mkdir(exist_ok=True)
DATECOLS=['DatumPozitivity','DatumVysledku','Vylecen','Umrti',
 'Datum_Prvni_davka','Datum_Druha_davka','Datum_Treti_davka','Datum_Ctvrta_davka',
 'Datum_Pata_davka','Datum_Sesta_davka','Datum_Sedma_davka','DatumUmrtiLPZ',
 'Long_COVID','min_Hospitalizace','max_Hospitalizace','min_JIP','max_JIP',
 'min_STAN','max_STAN','min_Kyslik','max_Kyslik','min_HFNO','max_HFNO','min_UPV_ECMO','max_UPV_ECMO']
DOSES=['Prvni','Druha','Treti','Ctvrta','Pata','Sesta','Sedma']
dates={}
for year in range(2010,2031):
 for week in range(1,54):
  try: dates[f'{year}-{week:02d}']=(dt.date.fromisocalendar(year,week,1)-dt.date(1970,1,5)).days//7
  except ValueError: pass
totals=Counter();nonnull=Counter();base_nonnull=Counter();dist=defaultdict(Counter)
dateranges=defaultdict(Counter);checks=Counter();ids=[]
init_cells=Counter();pool_cells=Counter();brand_summaries=Counter();dcci_cross=Counter()
CHECKWEEKS=['2021-10','2021-20','2021-24','2021-30','2021-40']


def accumulate(counter,df,cols):
 for key,value in df.groupby(cols,dropna=False).size().items():
  counter[key if isinstance(key,tuple) else (key,)]+=int(value)


for number,frame in enumerate(pd.read_csv(SOURCE,dtype=str,chunksize=400_000,keep_default_na=False),1):
 totals['rows']+=len(frame)
 ids.append(pd.to_numeric(frame.ID,errors='raise').to_numpy(np.int64))
 for col in frame:
  nonnull[col]+=int(frame[col].ne('').sum())
 for col in DATECOLS:
  s=frame[col];v=s.ne('')
  checks['invalid_date_'+col]+=int((v&~s.isin(dates)).sum())
  dateranges[col].update(s[v].value_counts().to_dict())
 infection=pd.to_numeric(frame.Infekce,errors='coerce')
 dist['all_infection_order'].update(frame.Infekce.value_counts().to_dict())
 base=infection.isna()|infection.le(1)
 checks['infection_order_zero']+=int(infection.eq(0).sum())
 checks['invalid_nonblank_infection_order']+=int((frame.Infekce.ne('')&infection.isna()).sum())
 b=frame.loc[base].copy()
 totals['person_representative_rows']+=len(b)
 totals['repeat_infection_rows']+=int((~base).sum())
 for col in frame:base_nonnull[col]+=int(b[col].ne('').sum())
 for col in ['Pohlavi','RokNarozeni','DCCI','OckovaciLatkaKod_Prvni_davka']:
  dist[col].update(b[col].value_counts().to_dict())
 b['v']=b.Datum_Prvni_davka.map(dates).fillna(-1).astype(int)
 b['death']=b.DatumUmrtiLPZ.map(dates).fillna(-1).astype(int)
 b['inf']=b.DatumPozitivity.map(dates).fillna(-1).astype(int)
 b['hosp']=b.min_Hospitalizace.map(dates).fillna(-1).astype(int)
 b['hosp_end']=b.max_Hospitalizace.map(dates).fillna(-1).astype(int)
 b['long']=b.Long_COVID.map(dates).fillna(-1).astype(int)
 b['birth']=pd.to_numeric(b.RokNarozeni.str[:4],errors='coerce').fillna(-1).astype(int)
 b['brand']=b.OckovaciLatkaKod_Prvni_davka.replace({'':'none'})
 b['infected_record']=b.Infekce.ne('')
 accumulate(dcci_cross,b,['infected_record','DCCI'])
 for dose in DOSES:
  dc=f'Datum_{dose}_davka';bc=f'OckovaciLatkaKod_{dose}_davka'
  checks[f'{dose}_date_no_brand']+=int((b[dc].ne('')&b[bc].eq('')).sum())
  checks[f'{dose}_brand_no_date']+=int((b[dc].eq('')&b[bc].ne('')).sum())
 for before,after in zip(DOSES[:-1],DOSES[1:]):
  a=b[f'Datum_{before}_davka'].map(dates).fillna(-1)
  z=b[f'Datum_{after}_davka'].map(dates).fillna(-1)
  checks[f'{after}_without_{before}']+=int(((z>=0)&(a<0)).sum())
  checks[f'{after}_before_{before}']+=int(((z>=0)&(a>=0)&(z<a)).sum())
 vaccinated=b.v>=0;died=b.death>=0
 checks['death_before_first_dose_week']+=int((vaccinated&died&(b.death<b.v)).sum())
 checks['death_same_first_dose_week']+=int((vaccinated&died&(b.death==b.v)).sum())
 checks['death_first_four_weeks_including_vax_week']+=int((vaccinated&died&((b.death-b.v)>=0)&((b.death-b.v)<4)).sum())
 checks['covid_death_without_lp_death']+=int((b.Umrti.ne('')&b.DatumUmrtiLPZ.eq('')).sum())
 checks['hosp_end_before_start']+=int(((b.hosp>=0)&(b.hosp_end>=0)&(b.hosp_end<b.hosp)).sum())
 checks['first_infection_after_death']+=int(((b.inf>=0)&died&(b.inf>b.death)).sum())
 checks['hospitalization_after_death']+=int(((b.hosp>=0)&died&(b.hosp>b.death)).sum())
 # Pre-shot availability among all 2021 first-dose initiators, not just mRNA.
 v2021=b.Datum_Prvni_davka.str.startswith('2021-')
 totals['first_dose_2021']+=int(v2021.sum())
 for tag,col in [('first_infection','inf'),('first_infection_hospital_start','hosp'),('long_covid','long')]:
  found=b[col]>=0
  for relation,mask in [('strictly_before',found&(b[col]<b.v)),('same_week',found&(b[col]==b.v)),
                        ('after',found&(b[col]>b.v)),('not_recorded',~found)]:
   checks[f'initiators2021_{tag}_{relation}']+=int((v2021&mask).sum())
 dccipos=pd.to_numeric(b.DCCI,errors='coerce').fillna(-1)>0
 for label,mask in [('pre_infection',(b.inf>=0)&(b.inf<b.v)),('sameweek_infection',b.inf==b.v),
                    ('post_infection',b.inf>b.v),('no_recorded_infection',b.inf<0)]:
  checks[f'initiators2021_DCCIpositive_{label}']+=int((v2021&dccipos&mask).sum())
 # Descriptive active-comparator common support, no outcome analysis.
 eligible=v2021&b.birth.between(1900,1995)&b.Pohlavi.isin(['1','2'])&((b.death<0)|(b.death>=b.v))
 e=b[eligible&b.brand.isin(['CO01','CO02'])].copy()
 e['prior_first_infection']=((e.inf>=0)&(e.inf<e.v)).astype(int)
 accumulate(init_cells,e,['Datum_Prvni_davka','RokNarozeni','Pohlavi','prior_first_infection','brand'])
 e['recent_infection']=((e.inf>=0)&(e.inf<e.v)&((e.v-e.inf)<=4)).astype(int)
 e['prior_hosp']=((e.hosp>=0)&(e.hosp<e.v)).astype(int)
 e['sameweek_death']=(e.death==e.v).astype(int)
 e['dccipos']=(pd.to_numeric(e.DCCI,errors='coerce')>0).astype(int)
 for brand,g in e.groupby('brand'):
  brand_summaries[(brand,'n')]+=len(g)
  for c in ['prior_first_infection','recent_infection','prior_hosp','sameweek_death','dccipos']:
   brand_summaries[(brand,c)]+=int(g[c].sum())
 # Five calendar-start risk pools: overlap only. Do not interpret as causal cohorts.
 for label in CHECKWEEKS:
  w=dates[label]
  adult=b.birth.between(1900,1995)&b.Pohlavi.isin(['1','2'])
  risk=adult&((b.death<0)|(b.death>=w))&((b.v<0)|(b.v>=w))
  r=b[risk].copy()
  r['arm']=np.where(r.v==w,'initiate_this_week','not_this_week')
  r['prior_first_infection']=((r.inf>=0)&(r.inf<w)).astype(int)
  r['week']=label
  accumulate(pool_cells,r,['week','RokNarozeni','Pohlavi','prior_first_infection','arm'])
 print('rows scanned',totals['rows'],flush=True)

allids=np.concatenate(ids); unique=len(np.unique(allids));del allids,ids
checks['duplicate_row_ids']=totals['rows']-unique
missing=pd.DataFrame([dict(field=c,all_nonblank=nonnull[c],all_blank=totals['rows']-nonnull[c],
    base_nonblank=base_nonnull[c],base_blank=totals['person_representative_rows']-base_nonnull[c]) for c in nonnull])
missing.to_csv(OUT/'field_completeness.csv',index=False)
pd.DataFrame([dict(field=col,value=value,count=n) for col,values in dist.items() for value,n in values.items()]).to_csv(OUT/'distributions.csv',index=False)
pd.DataFrame([dict(infected_record=a,DCCI=b,count=n) for (a,b),n in dcci_cross.items()]).to_csv(OUT/'dcci_by_recorded_infection.csv',index=False)
pd.DataFrame([dict(field=c,first_week=min(values),last_week=max(values),nonblank=sum(values.values())) for c,values in dateranges.items() if values]).to_csv(OUT/'date_ranges.csv',index=False)
ac=pd.DataFrame([dict(week=w,birth_band=y,sex=s,prior_infection=i,brand=b,n=n) for (w,y,s,i,b),n in init_cells.items()])
ac.to_csv(OUT/'active_comparator_cells.csv',index=False)
pool=pd.DataFrame([dict(week=w,birth_band=y,sex=s,prior_infection=i,arm=a,n=n) for (w,y,s,i,a),n in pool_cells.items()])
pool.to_csv(OUT/'initiation_deferral_pool_cells.csv',index=False)
pd.DataFrame([dict(brand=b,metric=m,count=n) for (b,m),n in brand_summaries.items()]).to_csv(OUT/'brand_covariate_counts.csv',index=False)
support=[]
for source,group,cats in [(ac,'brand',['CO01','CO02']),(pool,'arm',['initiate_this_week','not_this_week'])]:
 wide=source.pivot(index=['week','birth_band','sex','prior_infection'],columns=group,values='n').fillna(0)
 for threshold in [1,20,100]:
  good=(wide[cats]>=threshold).all(axis=1)
  for cat in cats:
   support.append(dict(comparison=group,arm=cat,minimum_per_arm=threshold,total=int(wide[cat].sum()),
      supported=int(wide.loc[good,cat].sum()),fraction=float(wide.loc[good,cat].sum()/wide[cat].sum())))
pd.DataFrame(support).to_csv(OUT/'overlap_summary.csv',index=False)
result=dict(totals=dict(totals),checks=dict(checks),row_identity=dict(unique_ids=unique,
    meaning='row identifier; base representative rule Infekce missing or <=1; not a recovered longitudinal patient key'))
(OUT/'audit.json').write_text(json.dumps(result,indent=2))
with SOURCE.open('rb') as f:digest=hashlib.file_digest(f,'sha256').hexdigest()
manifest=dict(source=str(SOURCE),size=SOURCE.stat().st_size,sha256=digest,
    source_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
    script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),chunksize=400000,
    scope='full read-only descriptive audit, no causal effect estimation',
    adult_overlap_rule='birth-band start 1900..1995, sex 1 or 2, 2021 initiators; not exact adult age')
(OUT/'manifest.json').write_text(json.dumps(manifest,indent=2))
print(json.dumps(result,indent=2),flush=True)
