"""Participant characteristics by survey, full classification metrics and a description of the errors."""
from common import *
from scipy.stats import norm
CH=[]
for y in (2015,2017,2019,2021,2023,2025):
    w=pd.read_pickle(f'cdc/w{y}.pkl'); r=dict(year=y,n=len(w)); m=lambda s:float(s.mean())
    r['female']=m(w.Sex==0); r['age_18_44']=m(w.Age<=5); r['age_45_64']=m((w.Age>=6)&(w.Age<=9)); r['age_65']=m(w.Age>=10)
    r['bmi']=[float(w.BMI.mean()),float(w.BMI.std())]; r['bmi_q']=w.BMI.quantile([.25,.5,.75]).tolist(); r['obese']=m(w.BMI>=30)
    for c in F:
        if set(w[c].unique())<={0,1}: r[c]=m(w[c])
    for c in ('MentHlth','PhysHlth'): r[c]=[float(w[c].mean()),float(w[c].std())]
    r['fairpoor']=m(w.GenHlth>=4); r['college']=m(w.Education==6); r['income75']=m(w.Income==8); r['prediabetes']=m(w.Diabetes_012==1); r['diabetes']=m(w.Diabetes_012==2)
    # 2015 uses _RACE, later files _IMPRACE; the two are coded differently
    R=dict(White=[1],Black=[2],Asian=[4],AIAN=[3],Hispanic=[8],Other=[5,6,7],Unknown=[9]) if y==2015 else dict(White=[1],Black=[2],Asian=[3],AIAN=[4],Hispanic=[5],Other=[6],Unknown=[])
    r['race']={k:m(w.race.isin(v)) for k,v in R.items()}; r['race']['Unknown']+=m(w.race.isna()); CH.append(r)
def metrics(o):
    tp,fp,fn,tn=(float(o[k]) for k in ('tp','fp','fn','tn')); n=tp+fp+fn+tn
    def wil(k,N,z=1.96):
        p=k/N; c=(p+z*z/2/N)/(1+z*z/N); h=z*np.sqrt(p*(1-p)/N+z*z/4/N/N)/(1+z*z/N); return [p,c-h,c+h]
    se,sp=tp/(tp+fn),tn/(tn+fp); hb=1.96*np.sqrt(se*(1-se)/(tp+fn)+sp*(1-sp)/(tn+fp))/2
    return dict(n=int(n),tp=int(tp),fp=int(fp),fn=int(fn),tn=int(tn),acc=wil(tp+tn,n),bacc=[(se+sp)/2,(se+sp)/2-hb,(se+sp)/2+hb],sens=wil(tp,tp+fn),spec=wil(tn,tn+fp),ppv=wil(tp,tp+fp),npv=wil(tn,tn+fn),
      f1=2*tp/(2*tp+fp+fn),mcc=(tp*tn-fp*fn)/np.sqrt((tp+fp)*(tp+fn)*(tn+fp)*(tn+fn)))
A=[r for r in json.load(open('results/adaptive.json')) if r['t']==.2 and r['alpha']==.01][0]; T=json.load(open('results/temporal.json'))['waves']
MT=[dict(year=2015,form=f,**metrics({k:A[f'{p}_{k}'] for k in('tp','fp','fn','tn')})) for f,p in(('Full','full'),('Adaptive','ad'))]
for w in T:
    q=[q for q in w['policies'] if q['t']==.2 and q['alpha']==.01][0]; MT+=[dict(year=w['year'],form=f,**metrics(q[p])) for f,p in(('Full','full'),('Adaptive','ad'))]
# errors of the full and adaptive questionnaires, 2015 test data
d=load(); te=grouped_split(d)[2]; Z=np.load('results/main_probs.npz'); assert (te.y.values==Z['yt']).all()
P=np.column_stack([Z[f't{k}'] for k in range(1,22)]); n=len(P); st=np.full(n,21); act=np.ones(n,bool)
for k,(L,U) in A['bounds'].items():
    k=int(k); s=act&((P[:,k-1]<L)|(P[:,k-1]>U)); st[s]=k; act&=~s
za=P[np.arange(n),st-1]>=.2; zf=P[:,20]>=.2; assert abs((za==zf).mean()-A['agree'])<1e-9
def desc(m):
    q=te[m]; return dict(n=int(m.sum()),risk=float(np.median(P[m,20])),bmi=float(q.BMI.median()),age65=float((q.Age>=10).mean()),highbp=float(q.HighBP.mean()),highchol=float(q.HighChol.mean()),goodhealth=float((q.GenHlth<=2).mean()),items=float(st[m].mean()),outcome=float(q.y.mean()))
Y=te.y.values==1
ER={'True positive':desc(Y&zf),'False negative':desc(Y&~zf),'False positive':desc(~Y&zf),'True negative':desc(~Y&~zf),'Adaptive and full disagree':desc(za!=zf)}
dis=za!=zf; ER['disagree_within5']=float((abs(P[dis,20]-.2)<=.05).mean()); ER['fn_very_low']=float((P[Y&~zf,20]<.05).mean())
dump(dict(characteristics=CH,metrics=MT,errors=ER),'participants'); print(json.dumps(CH[0],indent=0)[:1800]); print(json.dumps(ER,indent=0)); print([ (m['year'],m['form'],[round(m[k][0],3) for k in('acc','bacc','sens','spec','ppv','npv')],round(m['f1'],3),round(m['mcc'],3)) for m in MT])
print([ {k:round(v,3) for k,v in c['race'].items()} for c in CH])
