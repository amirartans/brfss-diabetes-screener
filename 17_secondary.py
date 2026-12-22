"""Secondary analyses under the main protocol. Parts: imb | rest"""
from common import *
import sys
from imblearn.over_sampling import SMOTE
from imblearn.under_sampling import RandomUnderSampler
from sklearn.isotonic import IsotonicRegression
from sklearn.model_selection import KFold
d=load(); tr,va,te=grouped_split(d); yv,yt=va.y.values,te.y.values; part=sys.argv[1]; Z=np.load('results/main_probs.npz'); J=json.load(open('results/main.json'))
if part=='imb':
    A={}; X,y=tr[F],tr.y
    A['None']=xgb().fit(X,y); A['Class weighting']=xgb(scale_pos_weight=float((y==0).sum()/(y==1).sum())).fit(X,y)
    A['SMOTE']=xgb().fit(*SMOTE(random_state=SEED).fit_resample(X,y)); A['Undersampling']=xgb().fit(*RandomUnderSampler(random_state=SEED).fit_resample(X,y)); O=[]
    for k,m in A.items():
        pv,pt=(m.predict_proba(x[F])[:,1] for x in (va,te)); iso=IsotonicRegression(out_of_bounds='clip').fit(pv,yv).predict(pt); t=f1_thr(yv,pv)
        O.append(dict(strategy=k,auc=roc_auc_score(yt,pt),ap=average_precision_score(yt,pt),brier=brier_score_loss(yt,pt),ece=ece(yt,pt),OE=yt.mean()/pt.mean(),brier_iso=brier_score_loss(yt,iso),ece_iso=ece(yt,iso),
          sens05=ops(yt,pt>=.5)['sens'],spec05=ops(yt,pt>=.5)['spec'],thr=t,sens_t=ops(yt,pt>=t)['sens'],spec_t=ops(yt,pt>=t)['spec'],f1_t=f1_score(yt,pt>=t)))
    dump(O,'imbalance'); print(pd.DataFrame(O).round(4).T.to_string())
if part=='rest':
    R={}; T21=Z['t21']; full=T21
    age=te.Age.map(lambda a:0 if a<=4 else 1 if a<=6 else 2 if a<=8 else 3); bmi=te.BMI.map(lambda b:0 if b<25 else 1 if b<30 else 2 if b<40 else 3)
    cdc=(age+te.Sex+te.HighBP+1-te.PhysActivity+bmi).values; smp=(age+bmi+te.HighBP).values
    ad=[r for r in json.load(open('results/adaptive.json')) if r['t']==.20 and r['alpha']==.01][0]
    R['screen']={n:dict(auc=auc_ci(yt,s),vs_full=delong(yt,full,s)) for n,s in (('cdc',cdc),('simple',smp))}
    R['cdc5']=ops(yt,cdc>=5); R['cdc_nb']={t:nb(yt,cdc>=5,t) for t in (.1,.15,.2,.25,.3)}
    R['cdc_cuts']={k:ops(yt,cdc>=k) for k in range(3,9)}
    sp=R['cdc5']['spec']; neg=np.sort(full[yt==0]); th=neg[int(np.ceil(sp*len(neg)))]; R['model_at_cdc_spec']=dict(thr=float(th),**ops(yt,full>=th))
    # adaptive run
    import importlib; stop=np.full(len(yt),21); act=np.ones(len(yt),bool); T=np.column_stack([Z[f't{k}'] for k in range(1,22)])
    for k,(L,U) in ad['bounds'].items():
        k=int(k); s=act&((T[:,k-1]<L)|(T[:,k-1]>U)); stop[s]=k; act&=~s
    pa=T[np.arange(len(yt)),stop-1]; za=pa>=.20; zf=full>=.20
    ag=te.Age.values; G={'Men':te.Sex==1,'Women':te.Sex==0,'18-44':ag<=5,'45-64':(ag>=6)&(ag<=9),'65+':ag>=10,'Income <25k':te.Income<=4,'Income 25-50k':te.Income.isin([5,6]),'Income >=50k':te.Income>=7,'High school or less':te.Education<=4,'Beyond high school':te.Education>=5}
    R['sub']=[]
    for g,m in G.items():
        m=np.asarray(m); s,i=cal(yt[m],full[m]); R['sub'].append(dict(group=g,n=int(m.sum()),prev=yt[m].mean(),auc=auc_ci(yt[m],full[m]),slope=s,intercept=i,OE=yt[m].mean()/full[m].mean(),ece=ece(yt[m],full[m]),mean_items=stop[m].mean(),agree=(za==zf)[m].mean(),sens_ad=ops(yt[m],za[m])['sens'],sens_full=ops(yt[m],zf[m])['sens'],spec_ad=ops(yt[m],za[m])['spec'],spec_full=ops(yt[m],zf[m])['spec']))
    m=(te.Diabetes_012!=2).values; R['no_dx']=dict(n=int(m.sum()),pos=int(yt[m].sum()),full=auc_ci(yt[m],full[m]),adaptive=auc_ci(yt[m],pa[m]),cdc=auc_ci(yt[m],cdc[m]))
    R['adaptive_auc']=auc_ci(yt,pa); R['items_by_outcome']={'neg':stop[yt==0].mean(),'pos':stop[yt==1].mean()}; o=J['order']
    # item sensitivity
    for nm,drop in (('no_alcohol',['HvyAlcoholConsump']),('no_cholcheck',['CholCheck']),('neither',['HvyAlcoholConsump','CholCheck'])):
        f=[x for x in F if x not in drop]; p=xgb().fit(tr[f],tr.y).predict_proba(te[f])[:,1]; R[nm]=delong(yt,full,p)
    ts=np.round(np.arange(.02,.51,.01),2); R['dca']=dict(t=ts.tolist(),full=[nb(yt,full>=t,t) for t in ts],k5=[nb(yt,Z['t5']>=t,t) for t in ts],cdc=[nb(yt,cdc>=5,t) for t in ts],all=[nb(yt,full>=0,t) for t in ts])
    R['tiers']={k:dict(auc=auc_ci(yt,Z[f't{k}']),brier=brier_score_loss(yt,Z[f't{k}']),ece=ece(yt,Z[f't{k}']),vs_full=delong(yt,full,Z[f't{k}']) if k<21 else None) for k in (3,5,8,11,15,21)}
    # dedup-developed model applied to all test respondents
    dt=tr.drop_duplicates(F+['Diabetes_012']); q=xgb().fit(dt[F],dt.y).predict_proba(te[F])[:,1]; m=(te.GenHlth<=2).values; R['dedup_model']=dict(auc=auc_ci(yt,q),OE=yt.mean()/q.mean(),ece=ece(yt,q),OE_goodhealth=yt[m].mean()/q[m].mean(),OE_goodhealth_main=yt[m].mean()/full[m].mean())
    np.savez_compressed('results/adaptive_run.npz',stop=stop,pa=pa); dump(R,'secondary'); print(json.dumps({k:v for k,v in R.items() if k not in('dca','sub')},default=float)); print(pd.DataFrame(R['sub']).drop(columns='auc').round(3).to_string())
