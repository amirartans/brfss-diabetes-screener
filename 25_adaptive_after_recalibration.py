"""Does the adaptive form still work after recalibration by race and ethnicity?
Recalibration and new stopping bounds are both set on BRFSS 2023 (17 questions asked that year) and tested on BRFSS 2025."""
from common import *
d=load(); tr,_,_=grouped_split(d); o=json.load(open('results/main.json'))['order']; N=17; t=.2; a=.01
M={k:xgb().fit(tr[o[:k]],tr.y) for k in range(3,N+1)}; lg=lambda p:np.log(p/(1-p)).reshape(-1,1)
def get(y):
    w=pd.read_pickle(f'cdc/w{y}.pkl'); X=w[F].astype('float32'); return w,np.column_stack([M[k].predict_proba(X[o[:k]])[:,1] for k in range(3,N+1)])
def bounds(V):   # same rule as 16_adaptive.py
    act=np.ones(len(V),bool); fin=V[:,-1]>=t; B={}
    for j in range(V.shape[1]-1):
        p=V[act,j]; f=fin[act]; L,U=0.,1.
        if len(p)>=500:
            i=np.argsort(p); ps=p[i]; fs=f[i]; n=np.arange(1,len(p)+1)
            ok=np.where((np.cumsum(fs)/n<=a)&(ps<t))[0]; ok=ok[ok>=99]; L=ps[ok[-1]] if len(ok) else 0.
            pr=ps[::-1]; ok=np.where((np.cumsum(~fs[::-1])/n<=a)&(pr>=t))[0]; ok=ok[ok>=99]; U=pr[ok[-1]] if len(ok) else 1.
        B[j]=(L,U); act&=(V[:,j]>=L)&(V[:,j]<=U)
    return B
def run(V,B):
    n=len(V); J=V.shape[1]-1; s=np.full(n,J); act=np.ones(n,bool)
    for j,(L,U) in B.items(): q=act&((V[:,j]<L)|(V[:,j]>U)); s[q]=j; act&=~q
    return s+3,V[np.arange(n),s]>=t
w3,P3=get(2023); w5,P5=get(2025); y3=(w3.Diabetes_012>0).values.astype(int); y5=(w5.Diabetes_012>0).values.astype(int); r3,r5=w3.race.values,w5.race.values
R3,R5=P3.copy(),P5.copy()
for g in range(1,7):   # one intercept and slope per group and question number
    a3,a5=r3==g,r5==g
    for j in range(P3.shape[1]): m=LogisticRegression(C=1e6,max_iter=1000).fit(lg(P3[a3,j]),y3[a3]); R3[a3,j]=m.predict_proba(lg(P3[a3,j]))[:,1]; R5[a5,j]=m.predict_proba(lg(P5[a5,j]))[:,1]
B=bounds(R3); st,z=run(R5,B); f=R5[:,-1]>=t; before=P5[:,-1]>=t; O=[]
for g,nm in [(0,'All'),(1,'White'),(2,'Black'),(3,'Asian'),(4,'AIAN'),(5,'Hispanic'),(6,'Other')]:
    m=np.ones(len(y5),bool) if g==0 else r5==g; k=lambda q:{x:ops(y5[m],q[m])[x] for x in('sens','spec','flag','fn')}
    O.append(dict(group=nm,n=int(m.sum()),OE_before=y5[m].mean()/P5[m,-1].mean(),OE_after=y5[m].mean()/R5[m,-1].mean(),items=st[m].mean(),agree=(z==f)[m].mean(),before=k(before),full=k(f),adaptive=k(z)))
dump(dict(n_questions=N,results=O,bounds={j+3:v for j,v in B.items()}),'adaptive_recal')
for e in O: print({k:(v if not isinstance(v,float) else round(v,4)) if not isinstance(v,dict) else {a:round(b,3) for a,b in v.items()} for k,v in e.items()})
