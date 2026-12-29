"""Survey-weighted estimates, results by race and ethnicity, and recalibration on BRFSS 2023 tested on BRFSS 2025."""
from common import *
d=load(); tr,va,te=grouped_split(d); o=json.load(open('results/main.json'))['order']
AD=[r for r in json.load(open('results/adaptive.json')) if r['t']==.2 and r['alpha']==.01][0]; B=AD['bounds']; KS=range(3,22)
M={k:xgb().fit(tr[o[:k]],tr.y) for k in KS}; NM={1:'White',2:'Black',3:'Asian',4:'AIAN',5:'Hispanic',6:'Other'}; wa=np.average
lg=lambda p:np.log(np.clip(p,1e-6,1-1e-6)/(1-np.clip(p,1e-6,1-1e-6))); ex=lambda x:1/(1+np.exp(-x))
Q=[]; OUT={'weighted':[],'race':[],'recal':[]}
for y in (2017,2019,2021,2023,2025):
    w=pd.read_pickle(f'cdc/w{y}.pkl'); X=w[F].astype('float32'); last=17 if y==2023 else 21; T=np.zeros((len(w),22))
    for k in range(3,last+1): T[:,k]=M[k].predict_proba(X[o[:k]])[:,1]
    for k in range(last+1,22): T[:,k]=T[:,last]
    n=len(w); st=np.full(n,21); act=np.ones(n,bool)
    for k,(L,U) in B.items():
        k=int(k); s=act&((T[:,k]<L)|(T[:,k]>U)); st[s]=k; act&=~s
    q=pd.DataFrame(dict(year=y,y=(w.Diabetes_012>0).astype(int).values,wt=w.wt.values,race=w.race.values,p=T[:,21],z=T[np.arange(n),st]>=.2,f=T[:,21]>=.2,st=np.minimum(st,last))); Q.append(q)
    g=lambda c,m=slice(None):wa(q[c][m],weights=q.wt[m]); c=q.y==1
    OUT['weighted'].append(dict(year=y,agree=float(((q.z==q.f)*q.wt).sum()/q.wt.sum()),items=g('st'),refer_ad=g('z'),refer_full=g('f'),sens_ad=g('z',c),sens_full=g('f',c),spec_ad=1-g('z',~c),spec_full=1-g('f',~c)))
P=pd.concat(Q)
P['w2']=P.wt/P.groupby('year').wt.transform('sum')   # every survey counts equally in pooled weighted estimates
for r,nm in NM.items():
    m=P[P.race==r]; OUT['race'].append(dict(group=nm,n=len(m),OE_w=wa(m.y,weights=m.w2)/wa(m.p,weights=m.w2),prev_w=wa(m.y,weights=m.w2),by_year={int(y):float(g.y.mean()/g.p.mean()) for y,g in m.groupby('year')}))
a,b=Q[3],Q[4]   # recalibrate on 2023, test on 2025
f=lambda D:LogisticRegression(C=1e6,max_iter=1000).fit(lg(D.p.values).reshape(-1,1),D.y)
al=f(a); G={r:f(a[a.race==r]) for r in NM}; b=b.reset_index(drop=True); L=lg(b.p.values).reshape(-1,1)
b['all']=al.predict_proba(L)[:,1]; b['grp']=0.
for r in NM:
    m=(b.race==r).values; b.loc[m,'grp']=G[r].predict_proba(L[m])[:,1]
for r,nm in [(0,'All')]+list(NM.items()):
    m=b if r==0 else b[b.race==r]; e=dict(group=nm,n=len(m),prev=m.y.mean())
    for c in('p','all','grp'): z=m[c]>=.2; k=ops(m.y,z); e[c]=dict(OE=m.y.mean()/m[c].mean(),sens=k['sens'],spec=k['spec'],flag=k['flag'],OE_w=wa(m.y,weights=m.wt)/wa(m[c],weights=m.wt))
    OUT['recal'].append(e)
dump(OUT,'weighted_recal'); print(pd.DataFrame(OUT['weighted']).round(4).to_string()); print(json.dumps(OUT['race'],default=lambda x:round(float(x),3)))
for e in OUT['recal']: print(e['group'],e['n'],round(e['prev'],3),*[{k:round(float(v),3) for k,v in e[c].items()} for c in('p','all','grp')])
# weighted estimates for the 2015 test data and two worked examples
w=pd.read_pickle('cdc/w2015.pkl').reset_index(drop=True); w=w.iloc[te.index]; assert ((w.Diabetes_012>0).astype(int).values==te.y.values).all() and (w.BMI.values==te.BMI.values).all()
T=np.zeros((len(te),22))
for k in KS: T[:,k]=M[k].predict_proba(te[o[:k]])[:,1]
st=np.full(len(te),21); act=np.ones(len(te),bool)
for k,(L,U) in B.items(): k=int(k); s=act&((T[:,k]<L)|(T[:,k]>U)); st[s]=k; act&=~s
z=T[np.arange(len(te)),st]>=.2; f=T[:,21]>=.2; W=w.wt.values
OUT['test2015']=dict(auc_w=roc_auc_score(te.y,T[:,21],sample_weight=W),OE=te.y.mean()/T[:,21].mean(),OE_w=wa(te.y,weights=W)/wa(T[:,21],weights=W),agree=float((z==f).mean()),agree_w=float(wa(z==f,weights=W)),items_w=float(wa(st,weights=W)))
OUT['examples']={n:float(M[3].predict_proba(pd.DataFrame([v],columns=o[:3]).astype('float32'))[0,1]) for n,v in {'excellent_bmi22_nohbp':[1,22,0],'good_bmi29_nohbp':[3,29,0],'fair_bmi38_hbp':[4,38,1],'poor_bmi40_hbp':[5,40,1]}.items()}; print(o[:3],OUT['test2015'],OUT['examples']); dump(OUT,'weighted_recal')
