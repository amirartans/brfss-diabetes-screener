"""Frozen 2015 models and frozen stopping bounds applied to BRFSS 2017, 2019, 2021, 2023 and 2025."""
from common import *
d=load(); tr,va,te=grouped_split(d); J=json.load(open('results/main.json')); o=J['order']; AD=json.load(open('results/adaptive.json'))
M={k:xgb().fit(tr[o[:k]],tr.y) for k in range(3,22)}; ML=lr().fit(tr[F],tr.y)
def adapt(T,B):
    n=len(T); stop=np.full(n,21); act=np.ones(n,bool)
    for k,(L,U) in B.items():
        k=int(k); s=act&((T[:,k]<L)|(T[:,k]>U)); stop[s]=k; act&=~s
    return stop,T[np.arange(n),stop]
R=[]; pool=[]
for y in (2017,2019,2021,2023,2025):
    w=pd.read_pickle(f'cdc/w{y}.pkl'); X=w[F].astype('float32'); Y=(w.Diabetes_012>0).astype(int).values; wt=w.wt.values
    T=np.zeros((len(w),22)); last=17 if y==2023 else 21
    for k in range(3,last+1): T[:,k]=M[k].predict_proba(X[o[:k]])[:,1]
    for k in range(last+1,22): T[:,k]=T[:,last]
    p=T[:,21]; s,i=cal(Y,p); cdc=(w.Age.map(lambda a:0 if a<=4 else 1 if a<=6 else 2 if a<=8 else 3)+w.Sex+w.HighBP+1-w.PhysActivity+w.BMI.map(lambda b:0 if b<25 else 1 if b<30 else 2 if b<40 else 3)).values
    r=dict(year=y,n=len(w),prev=Y.mean(),prev_w=np.average(Y,weights=wt),auc=auc_ci(Y,p),auc_w=roc_auc_score(Y,p,sample_weight=wt),auc5=auc_ci(Y,T[:,5]),auc8=auc_ci(Y,T[:,8]),brier=brier_score_loss(Y,p),ece=ece(Y,p),slope=s,intercept=i,OE=Y.mean()/p.mean(),OE_w=np.average(Y,weights=wt)/np.average(p,weights=wt),
      cdc_auc=auc_ci(Y,cdc),vs_cdc=delong(Y,p,cdc),cdc5=ops(Y,cdc>=5),lr_auc=None if y==2023 else roc_auc_score(Y,ML.predict_proba(X)[:,1]),policies=[])
    for a in AD:
        t=a['t']; st,pa=adapt(T,a['bounds']); z=pa>=t; f=p>=t; kc=a['kfix']; fx=T[:,kc]>=t; st=np.minimum(st,last)
        q=dict(t=t,alpha=a['alpha'],mean_items=st.mean(),mean_items_w=np.average(st,weights=wt),median=float(np.median(st)),agree=(z==f).mean(),kfix=kc,agree_fixed=(fx==f).mean(),ad=ops(Y,z),full=ops(Y,f),fix=ops(Y,fx),nb=nb(Y,z,t),nb_full=nb(Y,f,t),nb_fix=nb(Y,fx,t),nb_cdc=nb(Y,cdc>=5,t)); r['policies'].append(q)
        if t==.20 and a['alpha']==.01: pool.append(pd.DataFrame(dict(y=Y,p=p,z=z,f=f,st=st,race=w.race.values)))
    R.append(r)
P=pd.concat(pool); S=[]
for c,nm in {1:'White, non-Hispanic',2:'Black, non-Hispanic',3:'Asian, non-Hispanic',4:'American Indian/Alaska Native',5:'Hispanic',6:'Other'}.items():
    m=P[P.race==c]; Y=m.y.values; s,i=cal(Y,m.p.values); S.append(dict(group=nm,n=len(m),prev=Y.mean(),auc=auc_ci(Y,m.p.values),slope=s,intercept=i,OE=Y.mean()/m.p.mean(),mean_items=m.st.mean(),agree=(m.z==m.f).mean(),sens_ad=ops(Y,m.z)['sens'],sens_full=ops(Y,m.f)['sens'],spec_ad=ops(Y,m.z)['spec'],spec_full=ops(Y,m.f)['spec']))
dump(dict(waves=R,race=S,n_total=int(sum(r['n'] for r in R))),'temporal')
for r in R:
    print({k:(np.round(v,3) if not isinstance(v,(dict,list)) else np.round(v,3) if isinstance(v,list) else {a:round(float(b),3) for a,b in v.items()}) for k,v in r.items() if k!='policies' and v is not None})
    print(pd.DataFrame([{k:v for k,v in q.items() if not isinstance(v,dict)}|{'s_ad':q['ad']['sens'],'s_full':q['full']['sens'],'sp_ad':q['ad']['spec'],'sp_full':q['full']['spec']} for q in r['policies'] if q['alpha']==.01]).round(4).to_string())
print(pd.DataFrame(S).round(3).to_string())
