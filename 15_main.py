"""Main analysis: all respondents, profile-grouped 70/15/15 split.
tune | main (models, importance, nested subsets, adaptive questionnaire, screeners, subgroups)"""
from common import *
import sys, itertools
d = load(); tr, va, te = grouped_split(d); part = sys.argv[1]
if part == 'tune':
    G = []
    def go(nm, m, **k):
        m.fit(tr[F], tr.y); p = m.predict_proba(va[F])[:,1]; G.append(dict(model=nm, **k, auc=roc_auc_score(va.y,p), ap=average_precision_score(va.y,p)))
    for c in (.001,.01,.1,1,10): go('LR', lr(c), C=c)
    for n,m,l in itertools.product((200,400),(4,6),(.05,.1)): go('XGB', xgb(n_estimators=n,max_depth=m,learning_rate=l), n_estimators=n,max_depth=m,learning_rate=l)
    for n,m,l in itertools.product((200,400),(15,31),(.05,.1)): go('LGBM', lgbm(n_estimators=n,num_leaves=m,learning_rate=l), n_estimators=n,num_leaves=m,learning_rate=l)
    for m,l in itertools.product((10,14,18),(5,10)): go('RF', rf(n_estimators=200,max_depth=m,min_samples_leaf=l), max_depth=m,min_samples_leaf=l)
    dump(G,'tune'); print(pd.DataFrame(G).sort_values(['model','auc'],ascending=[1,0]).groupby('model').head(2).to_string()); sys.exit()
R = dict(n=len(d), prev=float(d.y.mean()), split={k:dict(n=len(x),pos=int(x.y.sum()),prev=float(x.y.mean()),pre=int((x.Diabetes_012==1).sum())) for k,x in zip(('train','val','test'),(tr,va,te))})
yv, yt = va.y.values, te.y.values
P = {}; R['models'] = {}
for nm, m in dict(LR=lr(), RF=rf(), XGB=xgb(), LGBM=lgbm()).items():
    m.fit(tr[F], tr.y); pv, pt, ptr = (m.predict_proba(x[F])[:,1] for x in (va,te,tr)); t = f1_thr(yv, pv); P[nm] = (pv, pt)
    s, i = cal(yt, pt); R['models'][nm] = dict(train_auc=roc_auc_score(tr.y,ptr), val_auc=roc_auc_score(yv,pv), test_auc=auc_ci(yt,pt), ap=average_precision_score(yt,pt),
        brier=brier_score_loss(yt,pt), ece=ece(yt,pt), slope=s, intercept=i, OE=float(yt.mean()/pt.mean()), thr=t, f1=f1_score(yt,pt>=t), **ops(yt,pt>=t))
    if nm=='XGB': mx=m
    if nm=='RF': mr=m
    if nm=='LR': ml=m
R['delong_models'] = {k: delong(yt, P['XGB'][1], P[k][1]) for k in ('LR','RF','LGBM')}
# importance (permutation on validation) and consensus order
rng = np.random.default_rng(SEED); base = roc_auc_score(yv, P['XGB'][0]); perm = {}
for f in F:
    a = []
    for _ in range(5):
        Z = va[F].copy(); Z[f] = rng.permutation(Z[f].values); a.append(base-roc_auc_score(yv, mx.predict_proba(Z)[:,1]))
    perm[f] = float(np.mean(a))
rk = lambda v: pd.Series(v, index=F).rank(ascending=False)
con = pd.concat([rk(list(perm.values())), rk(mx.feature_importances_), rk(mr.feature_importances_), rk(np.abs(ml[-1].coef_[0]))],axis=1)
con.columns=['perm','gain','rf','lr']; order = con.mean(axis=1).sort_values(kind='stable').index.tolist()
R['perm']=perm; R['ranks']=con.to_dict('index'); R['order']=order
Q = {}; R['curve']=[]
for k in range(1,22):
    f = order[:k]; m = xgb().fit(tr[f], tr.y); Q[k] = (m.predict_proba(va[f])[:,1], m.predict_proba(te[f])[:,1]); R['curve'].append(dict(k=k, item=order[k-1], val_auc=roc_auc_score(yv,Q[k][0])))
full = R['curve'][-1]['val_auc']; R['kstar'] = next(c['k'] for c in R['curve'] if c['val_auc']>=full-.005)
np.savez_compressed('results/main_probs.npz', yv=yv, yt=yt, **{f'v{k}':Q[k][0] for k in Q}, **{f't{k}':Q[k][1] for k in Q}, **{f'{n}_t':P[n][1] for n in P}, **{f'{n}_v':P[n][0] for n in P})
te.drop(columns=['g']).to_csv('results/test_grouped.csv',index=False); va.drop(columns=['g']).to_csv('results/val_grouped.csv',index=False)
dump(R,'main'); print(json.dumps({k:R[k] for k in ('split','models','delong_models','order','kstar')},indent=0,default=float)); print(pd.DataFrame(R['curve']).to_string())
