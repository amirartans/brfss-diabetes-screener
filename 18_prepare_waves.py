"""Build harmonised analysis files from the raw CDC XPT files (BRFSS 2015-2025), one wave per call."""
import sys, glob, json, pyreadstat, numpy as np, pandas as pd
y=int(sys.argv[1]); f=glob.glob(f'cdc/x{y}/*')[0]
V={2015:dict(DM='DIABETE3',HighBP='_RFHYPE5',HighChol='TOLDHI2',CholCheck='_CHOLCHK',Fruits='_FRTLT1',Veggies='_VEGLT1',Alc='_RFDRHV5',Ins='HLTHPLN1',Cost='MEDCOST',Sex='SEX',Income='INCOME2'),
2017:dict(DM='DIABETE3',HighBP='_RFHYPE5',HighChol='TOLDHI2',CholCheck='_CHOLCH1',Fruits='_FRTLT1A',Veggies='_VEGLT1A',Alc='_RFDRHV5',Ins='HLTHPLN1',Cost='MEDCOST',Sex='SEX',Income='INCOME2'),
2019:dict(DM='DIABETE4',HighBP='_RFHYPE5',HighChol='TOLDHI2',CholCheck='_CHOLCH2',Fruits='_FRTLT1A',Veggies='_VEGLT1A',Alc='_RFDRHV7',Ins='HLTHPLN1',Cost='MEDCOST',Sex='_SEX',Income='INCOME2'),
2021:dict(DM='DIABETE4',HighBP='_RFHYPE6',HighChol='TOLDHI3',CholCheck='_CHOLCH3',Fruits='_FRTLT1A',Veggies='_VEGLT1A',Alc='_RFDRHV7',Ins='_HLTHPLN',Cost='MEDCOST1',Sex='_SEX',Income='INCOME3'),
2023:dict(DM='DIABETE4',HighBP='_RFHYPE6',HighChol='TOLDHI3',CholCheck='_CHOLCH3',Alc='_RFDRHV8',Ins='_HLTHPL1',Cost='MEDCOST1',Sex='_SEX',Income='INCOME3'),
2025:dict(DM='DIABETE4',HighBP='_RFHYPE6',HighChol='TOLDHI3',CholCheck='_CHOLCH3',Fruits='_FRTLT1A',Veggies='_VEGLT1A',Alc='_RFDRHV9',Ins='_HLTHPL2',Cost='MEDCOST1',Sex='_SEX',Income='INCOME3')}[y]
same=dict(BMI='_BMI5',Smoker='SMOKE100',Stroke='CVDSTRK3',HD='_MICHD',PhysActivity='_TOTINDA',GenHlth='GENHLTH',MentHlth='MENTHLTH',PhysHlth='PHYSHLTH',DiffWalk='DIFFWALK',Age='_AGEG5YR',Education='EDUCA',
  race='_IMPRACE' if y>2015 else '_RACE',wt='_LLCPWT',state='_STATE',seq='SEQNO',idate='IDATE',strat='_STSTR')
m={**V,**same}; r,_=pyreadstat.read_xport(f,usecols=list(set(m.values())),encoding='latin1')
g=lambda k:r[m[k]]; yn=lambda s:s.map({1:1,2:0}); D=pd.DataFrame(index=r.index)
D['Diabetes_012']=g('DM').map({1:2,2:0,3:0,4:1}); D['HighBP']=g('HighBP').map({1:0,2:1}); D['HighChol']=yn(g('HighChol')); D['CholCheck']=g('CholCheck').map({1:1,2:0,3:0})
D['BMI']=(g('BMI')/100).round(); D['Smoker']=yn(g('Smoker')); D['Stroke']=yn(g('Stroke')); D['HeartDiseaseorAttack']=yn(g('HD')); D['PhysActivity']=yn(g('PhysActivity'))
D['Fruits']=yn(g('Fruits')) if 'Fruits' in m else -1; D['Veggies']=yn(g('Veggies')) if 'Veggies' in m else -1
D['HvyAlcoholConsump']=g('Alc').map({1:0,2:1}); D['AnyHealthcare']=yn(g('Ins')); D['NoDocbcCost']=yn(g('Cost')); D['GenHlth']=g('GenHlth').where(g('GenHlth')<=5)
for c in('MentHlth','PhysHlth'): D[c]=g(c).replace(88,0).where(lambda s:s<=30)
D['DiffWalk']=yn(g('DiffWalk')); D['Sex']=yn(g('Sex')); D['Age']=g('Age').where(g('Age')<=13); D['Education']=g('Education').where(g('Education')<=6); D['Income']=g('Income').where(g('Income')<=11).clip(upper=8)
for c in('race','wt','state','seq','idate','strat'): D[c]=g(c)
n=len(D); C=[c for c in D.columns if c not in('race','wt','state','seq','idate','strat')]
ok=D[C].notna().all(axis=1); kn=D.Diabetes_012.notna()   # missing answers, and the outcome among excluded respondents
json.dump(dict(year=y,interviews=n,analysed=int(ok.sum()),missing={c:float(D[c].isna().mean()) for c in C},prev_excluded=float((D.Diabetes_012[~ok&kn]>0).mean()),
  age65_included=float((D.Age[ok]>=10).mean()),age65_excluded=float((D.Age[~ok&D.Age.notna()]>=10).mean())),open(f'results/missing_{y}.json','w'),indent=1)
D=D[ok]
D.to_pickle(f'cdc/w{y}.pkl'); print(y,n,len(D),'dup',int(D.duplicated(C).sum()),'prev',round((D.Diabetes_012>0).mean(),4),'weighted',round(np.average(D.Diabetes_012>0,weights=D.wt),4))
