import pandas as pd, json
from common import F
C=F+['Diabetes_012']; O=[]
for y in (2015,2017,2019,2021,2023,2025):
    w=pd.read_pickle(f'cdc/w{y}.pkl'); d=w.duplicated(C); c=w.Diabetes_012>0
    O.append(dict(year=y,n=len(w),removed=int(d.sum()),pct=100*d.mean(),neg_pct=100*(~c[d]).mean(),still_state=int(w.duplicated(C+['state']).sum()),still_state_date=int(w.duplicated(C+['state','idate']).sum()),still_state_date_wt=int(w.duplicated(C+['state','idate','wt']).sum()),prev=100*c.mean(),prev_dedup=100*c[~d].mean()))
print(pd.DataFrame(O).round(2).to_string()); json.dump(O,open('results/dup_waves.json','w'),indent=1,default=float)
