"""Item-by-item adaptive questionnaire evaluated end to end.
After item k the interview stops if the interim risk p_k lies below L_k or above U_k.
Bounds are set on validation data: L_k is the largest value such that at most alpha of
the still-active respondents below it would be referred by the full 21-item model,
U_k the mirror image. The test part is only scored."""
from common import *
Z = np.load('results/main_probs.npz'); yv, yt = Z['yv'], Z['yt']; K = range(1,22)
V = np.column_stack([Z[f'v{k}'] for k in K]); T = np.column_stack([Z[f't{k}'] for k in K])
def bounds(V, t, a, kmin=3):
    n=len(V); act=np.ones(n,bool); fin=V[:,20]>=t; B={}
    for k in range(kmin,21):
        p=V[act,k-1]; f=fin[act]; L=0.; U=1.
        if len(p)>=500:
            o=np.argsort(p); ps=p[o]; fs=f[o]; c=np.cumsum(fs)/np.arange(1,len(p)+1)
            ok=np.where((c<=a)&(ps<t))[0]; ok=ok[ok>=99]; L=ps[ok[-1]] if len(ok) else 0.
            cu=np.cumsum(~fs[::-1])/np.arange(1,len(p)+1); pr=ps[::-1]; ok=np.where((cu<=a)&(pr>=t))[0]; ok=ok[ok>=99]; U=pr[ok[-1]] if len(ok) else 1.
        B[k]=(float(L),float(U)); act&=(V[:,k-1]>=L)&(V[:,k-1]<=U)
    return B
def run(M, B, t):
    n=len(M); stop=np.full(n,21); act=np.ones(n,bool)
    for k,(L,U) in B.items():
        s=act&((M[:,k-1]<L)|(M[:,k-1]>U)); stop[s]=k; act&=~s
    p=M[np.arange(n),stop-1]; return stop,p,p>=t
R=[]; rng=np.random.default_rng(42)
for t in (.10,.15,.20,.25,.30):
    full=T[:,20]>=t
    for a in (.01,.02,.05):
        B=bounds(V,t,a); st,p,z=run(T,B,t); m=st.mean(); k=int(round(m)); kc=int(np.ceil(m)); fx=T[:,kc-1]>=t
        # random stopping with the same distribution of lengths
        rs=rng.permutation(st); rz=T[np.arange(len(T)),rs-1]>=t
        r=dict(t=t,alpha=a,mean_items=m,median=float(np.median(st)),p90=float(np.quantile(st,.9)),all21=float((st==21).mean()),
          agree=float((z==full).mean()),agree_fixed=float((fx==full).mean()),kfix=kc,agree_random=float((rz==full).mean()),
          auc=roc_auc_score(yt,p),**{f'ad_{q}':v for q,v in ops(yt,z).items()},**{f'full_{q}':v for q,v in ops(yt,full).items()},**{f'fix_{q}':v for q,v in ops(yt,fx).items()},
          nb=nb(yt,z,t),nb_full=nb(yt,full,t),nb_fix=nb(yt,fx,t))
        w=t/(1-t); u=lambda q:(q&(yt==1))*1.-(q&(yt==0))*w
        for nm,q in (('full',full),('fix',fx)):
            dd=u(z)-u(q); se=dd.std(ddof=1)/np.sqrt(len(dd)); r[f'dNB_{nm}']=[dd.mean(),dd.mean()-1.96*se,dd.mean()+1.96*se]
        # smallest fixed length with at least the same agreement
        ag=[((T[:,j]>=t)==full).mean() for j in range(21)]; r['k_same_agree']=int(next(j+1 for j in range(21) if ag[j]>=r['agree']))
        r['bounds']=B; r['stop_hist']=np.bincount(st,minlength=22).tolist(); R.append(r)
dump(R,'adaptive')
c=['t','alpha','mean_items','median','p90','all21','agree','kfix','agree_fixed','agree_random','k_same_agree','ad_sens','full_sens','fix_sens','ad_spec','full_spec','fix_spec','nb','nb_full','nb_fix']
print(pd.DataFrame(R)[c].round(4).T.to_string()); print([r['dNB_full'] for r in R if r['alpha']==.02])
