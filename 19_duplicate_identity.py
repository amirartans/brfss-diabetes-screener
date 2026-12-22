"""Do rows that are exact duplicates in the 22-column file belong to different interviews?"""
import pandas as pd, numpy as np, json
w=pd.read_pickle('cdc/w2015.pkl'); k=pd.read_csv('data/diabetes_012_health_indicators_brfss2015.csv')
C=list(k.columns); print('same rows, same order as distributed file:', bool((w[C].values==k.values).all()))
g=w.groupby(C,sort=False); w['gid']=g.ngroup(); w['n']=g.gid.transform('size'); r=w[w.n>1]; o={'rows_in_groups':len(r),'groups':int(r.gid.nunique())}
o['same_state_seq']=int(w.duplicated(['state','seq']).sum())
o['removed_rows']=int(w.duplicated(C).sum())
for nm,cc in {'state':['state'],'state_date':['state','idate'],'state_weight':['state','wt'],'state_date_weight':['state','idate','wt'],'state_date_weight_race':['state','idate','wt','race']}.items():
    o['still_duplicate_with_'+nm]=int(w.duplicated(C+cc).sum())
o['groups_multi_state_pct']=100*float((r.groupby('gid').state.nunique()>1).mean()); o['distinct_states']=int(w.state.nunique())
print(json.dumps(o,indent=1)); json.dump(o,open('results/dup_identity.json','w'),indent=1)
