import json, numpy as np, pandas as pd, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from common import *
B,O,G,INK,MUT='#257de0','#f47230','#00b894','#222222','#8a8a86'
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':8,'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':MUT,'axes.titlesize':8.5,'axes.titleweight':'bold','axes.titlelocation':'left','savefig.dpi':400,'axes.linewidth':.7,'legend.frameon':False})
J=lambda f:json.load(open(f'results/{f}.json')); Z=np.load('results/main_probs.npz'); yt=Z['yt']
def save(f,n): f.savefig(f'figures/{n}.png',bbox_inches='tight'); f.savefig(f'figures/{n}.pdf',bbox_inches='tight'); plt.close(f)
# Fig 1
f,a=plt.subplots(1,2,figsize=(7.2,2.9),gridspec_kw={'width_ratios':[1.15,1],'wspace':.38})
sim=np.mean([r['duplicates'] for r in J('collision_null')]); w=J('dup_waves')[0]
lab=['Observed','Simulated independent\nrespondents (mean of 3)','Observed, state added','State and date added','State, date and\nweight added']; v=[w['removed'],sim,w['still_state'],w['still_state_date'],w['still_state_date_wt']]
a[0].barh(range(5),v,color=[B,O,B,B,B],height=.58); a[0].set_yticks(range(5),lab); a[0].invert_yaxis(); a[0].tick_params(axis='y',length=0); a[0].set_xlim(0,29000); a[0].set_xticks([0,10000,20000],['0','10,000','20,000']); a[0].set_xlabel('Rows counted as exact duplicates')
for i,x in enumerate(v): a[0].text(x+350,i,f'{x:,.0f}',va='center',color=INK)
a[0].set_title('(a) Number of duplicate rows, BRFSS 2015')
A=J('dup_A'); 
for i,k in enumerate(('all','twin','nontwin')):
    for off,s,c,mk,l in ((-.1,'full',B,'o','Trained on all training rows'),(.1,'purged21',O,'s','Trained without the matching rows')):
        u=np.array([r[s][k] for r in A]); a[1].errorbar(i+off,u.mean(),yerr=[[u.mean()-u.min()],[u.max()-u.mean()]],fmt=mk,color=c,ms=5.5,lw=1.4,label=l if i==0 else None)
a[1].set_xticks(range(3),['All test\nrows','Matched\nrows','Unmatched\nrows']); a[1].set_xlim(-.5,2.5); a[1].set_ylim(.78,1.0); a[1].set_ylabel('Test AUC'); a[1].legend(loc='upper right',fontsize=7,bbox_to_anchor=(1.04,1.02)); a[1].set_title('(b) Effect of removing matching rows'); save(f,'Figure_1')
# Fig 2
f,a=plt.subplots(1,2,figsize=(7.2,2.8),gridspec_kw={'wspace':.32}); t=.2; full=Z['t21']>=t
a[0].plot(range(3,22),[100*((Z[f't{k}']>=t)==full).mean() for k in range(3,22)],'-o',color=MUT,ms=3.5,lw=1.5,label='Fixed length'); ad=[r for r in J('adaptive') if r['t']==t]
a[0].plot([r['mean_items'] for r in ad],[100*r['agree'] for r in ad],'-s',color=B,ms=6,lw=1.5,label='Adaptive')
for r in ad: a[0].annotate(f"α = {r['alpha']:.2f}",(r['mean_items'],100*r['agree']),xytext=(-5,3),textcoords='offset points',fontsize=7,ha='right')
a[0].set_xlabel('Questions asked (mean)'); a[0].set_ylabel('Same decision as 21-item model (%)'); a[0].set_xlim(-1.5,21.8); a[0].set_xticks([3,6,9,12,15,18,21]); a[0].legend(loc='lower right'); a[0].set_title('(a) Agreement by questionnaire length')
st=np.load('results/adaptive_run.npz')['stop']; h=np.bincount(st,minlength=22)[3:]/len(st)*100; a[1].bar(range(3,22),h,color=B,width=.75); a[1].set_xticks([3,6,9,12,15,18,21]); a[1].set_xlabel('Questions asked before stopping'); a[1].set_ylabel('Respondents (%)'); a[1].set_title('(b) Length per respondent (α = 0.01)')
a[1].text(3.6,h[0],f'{h[0]:.0f}%',va='top'); a[1].text(21,h[-1]+1,f'{h[-1]:.0f}%',ha='center'); save(f,'Figure_2'); print('hist',h.round(1))
# Fig 3
T=J('temporal'); S=J('secondary'); M=J('main'); f,a=plt.subplots(1,2,figsize=(7.2,2.8),gridspec_kw={'wspace':.75,'width_ratios':[1,1]}); yr=[2015,2017,2019,2021,2023,2025]
for y,c,mk,l in (([S['tiers']['21']['auc'][0]]+[w['auc'][0] for w in T['waves']],B,'o','21 items'),([S['tiers']['5']['auc'][0]]+[w['auc5'][0] for w in T['waves']],G,'^','First 5 items'),([S['screen']['cdc']['auc'][0]]+[w['cdc_auc'][0] for w in T['waves']],O,'s','CDC/ADA test (adapted)')):
    a[0].plot(yr,y,'-',marker=mk,color=c,lw=1.6,ms=5); a[0].text(2019,{'o':.829,'^':.796,'s':.764}[mk],l,va='center',ha='center',fontsize=7.5)
a[0].set_xticks(yr,['2015\n(test)']+yr[1:]); a[0].set_ylim(.72,.85); a[0].set_ylabel('AUC'); a[0].set_title('(a) Discrimination by survey year')
R=T['race']; R=sorted(R,key=lambda r:r['OE']); a[1].axvline(1,color=MUT,lw=1,ls='--')
for i,r in enumerate(R):
    se=np.sqrt((1-r['prev'])/(r['n']*r['prev'])); a[1].errorbar(r['OE'],i,xerr=1.96*se*r['OE'],fmt='o',color=B,ms=5.5,lw=1.4); a[1].text(r['OE']+.06,i,f"{r['OE']:.2f}",va='center',fontsize=7)
a[1].set_yticks(range(len(R)),[r['group'].replace('American Indian/','American Indian/\n') for r in R]); a[1].tick_params(axis='y',length=0); a[1].set_xlim(.8,2.1); a[1].set_ylim(-.5,5.6); a[1].set_xlabel('Observed / expected cases'); a[1].set_title('(b) Calibration by race and ethnicity,\n2017–2025'); save(f,'Figure_3')
# Fig S1 calibration + DCA
f,a=plt.subplots(1,2,figsize=(7.2,3),gridspec_kw={'wspace':.32}); a[0].plot([0,1],[0,1],'--',color=MUT,lw=1); p=Z['t21']; b=np.clip(np.ceil(p*10).astype(int)-1,0,9); a[0].plot([p[b==i].mean() for i in range(10) if (b==i).sum()>=30],[yt[b==i].mean() for i in range(10) if (b==i).sum()>=30],'-o',color=B,ms=5,lw=1.5); a[0].set_xlim(0,1); a[0].set_ylim(0,1); a[0].set_xlabel('Predicted risk'); a[0].set_ylabel('Observed proportion'); a[0].set_title('(a) Calibration, 2015 test part'); print('bins',np.bincount(b))
D=S['dca']
for k,c,l,ls in (('full',B,'21-item model','-'),('cdc',O,'CDC/ADA test (adapted), ≥5','-'),('all',MUT,'Refer everyone','--')): a[1].plot(D['t'],D[k],color=c,ls=ls,lw=1.6,label=l)
a[1].axhline(0,color=INK,lw=.8); a[1].set_ylim(-.03,.15); a[1].set_xlim(0,.5); a[1].set_xlabel('Risk threshold'); a[1].set_ylabel('Net benefit'); a[1].legend(); a[1].set_title('(b) Decision curves'); save(f,'Figure_S1')
