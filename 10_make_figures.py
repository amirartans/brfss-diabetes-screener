"""Generate all publication-quality figures (English labels) for the paper."""
import json, numpy as np, pandas as pd, os
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

FIG = 'figures'
os.makedirs(FIG, exist_ok=True)
R = 'results'
plt.rcParams.update({'font.size': 9, 'axes.titlesize': 10, 'axes.labelsize': 9,
                     'axes.spines.top': False, 'axes.spines.right': False, 'figure.dpi': 300})
C = {'blue':'#4C72B0','orange':'#DD8452','green':'#55A868','red':'#C44E52','purple':'#8172B3','gray':'#8c8c8c'}

A = json.load(open(f'{R}/stageA.json'))
B = json.load(open(f'{R}/stageB.json'))
D = json.load(open(f'{R}/stageD.json'))
EF = json.load(open(f'{R}/stageEF.json'))

# ---------- FIG 1: class distribution ----------
fig, axes = plt.subplots(1, 2, figsize=(8.2, 3.1))
ax = axes[0]
labels3 = ['No diabetes /\ngestational only', 'Prediabetes', 'Diabetes']
vals3 = [A['three_class']['0']['n'], A['three_class']['1']['n'], A['three_class']['2']['n']]
pcts3 = [A['three_class']['0']['pct'], A['three_class']['1']['pct'], A['three_class']['2']['pct']]
bars = ax.bar(labels3, vals3, color=[C['blue'], C['orange'], C['red']], width=0.55)
for b, v, p in zip(bars, vals3, pcts3):
    ax.text(b.get_x()+b.get_width()/2, v*1.01, f'{v:,}\n({p:.1f}%)', ha='center', va='bottom', fontsize=8)
ax.set_yscale('log'); ax.set_ylim(1e3, 6e5); ax.set_ylabel('Respondents (log scale)')
ax.set_title('(a) Three-class target distribution')
ax = axes[1]
vals2 = [A['binary']['neg_n'], A['binary']['pos_n']]
bars = ax.bar(['No dysglycemia (0)', 'Prediabetes or diabetes (1)'], vals2, color=[C['blue'], C['red']], width=0.5)
for b, v in zip(bars, vals2):
    ax.text(b.get_x()+b.get_width()/2, v*1.01, f'{v:,}\n({100*v/sum(vals2):.1f}%)', ha='center', va='bottom', fontsize=8)
ax.set_ylim(0, 2.6e5); ax.set_ylabel('Respondents')
ax.set_title('(b) Merged binary target (IR = %.2f)' % A['binary']['imbalance_ratio'])
plt.tight_layout(); plt.savefig(f'{FIG}/fig1_class_distribution.png', bbox_inches='tight'); plt.close()

# ---------- FIG 2: prevalence panels ----------
fig, axes = plt.subplots(2, 4, figsize=(10.5, 5.2))
def prev_bars(ax, data, order, title, xlabel, color=C['blue'], rot=0):
    ks = list(order) if isinstance(order, dict) else order
    vs = [data[k]['prev'] for k in ks]
    labels = [order[k] for k in ks] if isinstance(order, dict) else ks
    ax.bar(range(len(ks)), vs, color=color, width=0.62)
    ax.set_xticks(range(len(ks))); ax.set_xticklabels(labels, rotation=rot, fontsize=7.5)
    ax.set_title(title); ax.set_xlabel(xlabel); ax.set_ylabel('Dysglycemia prevalence (%)')
    for i, v in enumerate(vs): ax.text(i, v+0.5, f'{v:.0f}', ha='center', fontsize=7)
ax = axes[0,0]
gh = A['ordinal_features']['GenHlth']
ax.bar(range(5), [gh[str(i)]['prev'] for i in range(1,6)], color=C['blue'], width=0.6)
ax.set_xticks(range(5)); ax.set_xticklabels(['Exc.','V.good','Good','Fair','Poor'], fontsize=7)
ax.set_title('(a) General health'); ax.set_ylabel('Dysglycemia prevalence (%)')
for i in range(5): ax.text(i, gh[str(i+1)]['prev']+0.6, f"{gh[str(i+1)]['prev']:.0f}", ha='center', fontsize=7)
ax = axes[0,1]
ag = A['ordinal_features']['Age']
age_lbl = {1:'18-24',2:'25-29',3:'30-34',4:'35-39',5:'40-44',6:'45-49',7:'50-54',8:'55-59',9:'60-64',10:'65-69',11:'70-74',12:'75-79',13:'80+'}
ax.plot(range(1,14), [ag[str(i)]['prev'] for i in range(1,14)], 'o-', color=C['red'], lw=1.6, ms=4)
ax.set_xticks(range(1,14)); ax.set_xticklabels([age_lbl[i] for i in range(1,14)], rotation=90, fontsize=6.5)
ax.set_title('(b) Age group'); ax.set_ylabel('Dysglycemia prevalence (%)')
ax = axes[0,2]
bm = A['bmi_bins']
prev_bars(ax, bm, list(bm.keys()), '(c) BMI category', 'BMI (kg/m²)', color=C['green'], rot=40)
ax = axes[0,3]
inc = A['ordinal_features']['Income']
inc_lbl = {1:'<$10k',2:'10-15k',3:'15-20k',4:'20-25k',5:'25-35k',6:'35-50k',7:'50-75k',8:'>$75k'}
prev_bars(ax, inc, [str(i) for i in range(1,9)], '(d) Annual household income', 'Income category', color=C['purple'], rot=45)
ax.set_xticklabels([inc_lbl[i] for i in range(1,9)], rotation=55, fontsize=6.5)
bin_feats = [('HighBP','(e) High blood pressure'), ('HighChol','(f) High cholesterol'),
             ('DiffWalk','(g) Difficulty walking'), ('PhysActivity','(h) Physical activity')]
for j, (f, t) in enumerate(bin_feats):
    ax = axes[1, j] if j < 4 else axes[1, j-4]
    row = next(x for x in A['binary_features'] if x['feature']==f)
    bars = ax.bar(['No', 'Yes'], [row['prev_f0'], row['prev_f1']], color=[C['blue'], C['orange']], width=0.5)
    for b, v in zip(bars, [row['prev_f0'], row['prev_f1']]):
        ax.text(b.get_x()+b.get_width()/2, v+0.6, f'{v:.1f}', ha='center', fontsize=7.5)
    ax.set_title(f'{t}\n(RR = {row["risk_ratio"]:.2f})'); ax.set_ylabel('Prevalence (%)' if j==0 else '')
    ax.set_ylim(0, max(row['prev_f0'], row['prev_f1'])*1.25)
plt.tight_layout(); plt.savefig(f'{FIG}/fig2_prevalence_panels.png', bbox_inches='tight'); plt.close()

# ---------- FIG 3: correlation heatmap ----------
FEATS = ['HighBP','HighChol','CholCheck','BMI','Smoker','Stroke','HeartDiseaseorAttack','PhysActivity',
         'Fruits','Veggies','HvyAlcoholConsump','AnyHealthcare','NoDocbcCost','GenHlth','MentHlth',
         'PhysHlth','DiffWalk','Sex','Age','Education','Income','target']
M = pd.DataFrame(A['spearman_matrix'])
tv = {f: A['tests'][f]['spearman_with_target'] for f in FEATS[:-1]}
M2 = M.loc[FEATS[:-1], FEATS[:-1]].copy()
fig, ax = plt.subplots(figsize=(8.6, 7.4))
im = ax.imshow(M2.values, cmap='RdBu_r', vmin=-0.5, vmax=0.5)
ax.set_xticks(range(21)); ax.set_xticklabels(FEATS[:-1], rotation=90, fontsize=7)
ax.set_yticks(range(21)); ax.set_yticklabels(FEATS[:-1], fontsize=7)
for i in range(21):
    for j in range(21):
        v = M2.values[i, j]
        if abs(v) >= 0.3 and i != j:
            ax.text(j, i, f'{v:.2f}', ha='center', va='center', fontsize=5.6,
                    color='white' if abs(v)>0.4 else 'black')
plt.colorbar(im, ax=ax, shrink=0.75, label="Spearman's ρ")
ax.set_title('Spearman correlation among predictors')
plt.tight_layout(); plt.savefig(f'{FIG}/fig3_correlation_heatmap.png', bbox_inches='tight'); plt.close()

# ---------- FIG 4: imbalance strategies ----------
strat = B['results']
names = ['None\n(t = 0.5)', 'Class\nweighting', 'SMOTE', 'Random\nundersampling', 'Threshold\nmoving', 'Weighting +\nthreshold']
keys = ['sensitivity (recall)', 'specificity', 'F1 (positive class)', 'balanced accuracy']
metrics = [[s['recall_pos'] for s in strat], [s['specificity'] for s in strat],
           [s['f1_pos'] for s in strat], [s['balanced_acc'] for s in strat]]
fig, ax = plt.subplots(figsize=(8.2, 3.6))
x = np.arange(6); w = 0.2
cols = [C['red'], C['blue'], C['green'], C['purple']]
for i, (k, c) in enumerate(zip(keys, cols)):
    ax.bar(x + (i-1.5)*w, metrics[i], w, label=k, color=c)
ax.set_xticks(x); ax.set_xticklabels(names, fontsize=8)
ax.set_ylim(0, 1.05); ax.set_ylabel('Value')
ax.legend(ncol=4, fontsize=7.5, frameon=False, loc='upper center', bbox_to_anchor=(0.5, 1.14))
for i in range(6):
    ax.text(x[i]+w*1.5, metrics[2][i]+0.02, f'{metrics[2][i]:.3f}', ha='center', fontsize=6.6)
plt.tight_layout(); plt.savefig(f'{FIG}/fig4_strategies.png', bbox_inches='tight'); plt.close()

# ---------- FIG 5: ROC + PR curves (test) ----------
cur = np.load(f'{R}/stageD_curves.npz')
fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.7))
ax = axes[0]
cols = {'LR': C['gray'], 'RF': C['green'], 'XGB': C['red'], 'LGBM': C['purple']}
for mdl in ['LR','RF','XGB','LGBM']:
    fpr = cur[f'{mdl}_roc__0']; tpr = cur[f'{mdl}_roc__1']
    ax.plot(fpr, tpr, color=cols[mdl], lw=1.6,
            label=f"{mdl} (AUC = {D['models'][mdl]['test_default']['roc_auc']:.3f})")
ax.plot([0,1],[0,1],'--', color='lightgray', lw=1)
ax.set_xlabel('False positive rate (1 − specificity)'); ax.set_ylabel('True positive rate (sensitivity)')
ax.set_title('(a) ROC curves on the test set'); ax.legend(fontsize=7.5, loc='lower right', frameon=False)
ax.set_xlim(0,1); ax.set_ylim(0,1.02)
ax = axes[1]
for mdl in ['LR','RF','XGB','LGBM']:
    rec = cur[f'{mdl}_pr__0']; pre = cur[f'{mdl}_pr__1']
    ax.plot(rec, pre, color=cols[mdl], lw=1.6,
            label=f"{mdl} (AP = {D['models'][mdl]['test_default']['pr_auc']:.3f})")
ax.axhline(0.1729, ls='--', color='lightgray', lw=1)
ax.text(0.62, 0.185, 'prevalence = 17.3%', fontsize=7, color='gray')
ax.set_xlabel('Recall (sensitivity)'); ax.set_ylabel('Precision (PPV)')
ax.set_title('(b) Precision–recall curves on the test set'); ax.legend(fontsize=7.5, frameon=False)
ax.set_xlim(0,1); ax.set_ylim(0,0.75)
plt.tight_layout(); plt.savefig(f'{FIG}/fig5_roc_pr.png', bbox_inches='tight'); plt.close()

# ---------- FIG 6: feature importance ----------
imp = EF['importance']
order = sorted(imp['perm_auc_drop'], key=imp['perm_auc_drop'].get)
short_set = set(EF['short_model']['features'])
fig, axes = plt.subplots(1, 2, figsize=(9.6, 5.2))
ax = axes[0]
colors = [C['red'] if f in short_set else C['gray'] for f in order]
ax.barh(order, [imp['perm_auc_drop'][f] for f in order], color=colors)
ax.set_xlabel('Permutation importance (Δ ROC-AUC when shuffled)')
ax.set_title('(a) XGBoost permutation importance (validation)')
ax.legend(handles=[Patch(color=C['red'], label='retained in 9-question screener'),
                   Patch(color=C['gray'], label='not retained')], fontsize=7.5, frameon=False, loc='lower right')
ax = axes[1]
methods = {'perm_auc_drop': 'Permutation\n(ΔAUC)', 'xgb_gain': 'XGB\ngain', 'rf_impurity': 'RF\nimpurity', 'lr_abscoef': '|LR\ncoef.|'}
ranks_m = {}
for m in methods:
    s = sorted(imp[m], key=imp[m].get, reverse=True)
    ranks_m[m] = {f: i+1 for i, f in enumerate(s)}
feats_sorted = EF['importance']['consensus_order'][::-1]
Mm = np.array([[ranks_m[m][f] for m in methods] for f in feats_sorted], dtype=float)
im = ax.imshow(Mm, cmap='RdYlGn_r', aspect='auto', vmin=1, vmax=21)
ax.set_xticks(range(4)); ax.set_xticklabels(list(methods.values()), fontsize=7.5)
ax.set_yticks(range(21)); ax.set_yticklabels(feats_sorted, fontsize=7)
for i in range(Mm.shape[0]):
    for j in range(Mm.shape[1]):
        ax.text(j, i, int(Mm[i,j]), ha='center', va='center', fontsize=6.4,
                color='black')
ax.set_title('(b) Method-wise feature ranks (1 = most important)')
plt.colorbar(im, ax=ax, shrink=0.7, label='Rank')
plt.tight_layout(); plt.savefig(f'{FIG}/fig6_importance.png', bbox_inches='tight'); plt.close()

# ---------- FIG 7: tri-axis trade-off curve ----------
sc = EF['subset_curve']
ks = [c['k'] for c in sc]; aucs = [c['val_roc_auc'] for c in sc]; f1s = [c['val_f1_tuned'] for c in sc]
fig, ax = plt.subplots(figsize=(8.4, 4.4))
ax.plot(ks, aucs, 'o-', color=C['blue'], lw=2, ms=5, label='ROC-AUC (validation)')
ax.plot(ks, f1s, 's--', color=C['orange'], lw=1.6, ms=4.5, label='F1 at tuned threshold (validation)')
full_auc = sc[-1]['val_roc_auc']
ax.axhline(full_auc, color=C['blue'], ls=':', lw=1, alpha=0.7)
ax.axhline(full_auc-0.005, color=C['blue'], ls=':', lw=1, alpha=0.4)
ax.text(1.3, full_auc-0.0045+0.0012, 'tolerance: full AUC − 0.005', fontsize=7, color=C['blue'], ha='left', va='bottom')
for k in [5, 9, 15]:
    ax.scatter([k], [sc[k-1]['val_roc_auc']], s=90, facecolor='none', edgecolor=C['red'], lw=1.8, zorder=5)
tier_txt = 'Tiered screeners (circled):\n  5 items  → AUC 0.804\n  9 items  → AUC 0.811\n  15 items → AUC 0.815\n  21 items (full) → AUC 0.816'
ax.text(6.2, 0.545, tier_txt, fontsize=7.5, color=C['red'], va='top',
        bbox=dict(boxstyle='round,pad=0.4', fc='white', ec=C['red'], lw=0.7, alpha=0.95))
ax.set_xlabel('Number of questionnaire items (k)')
ax.set_ylabel('Validation performance')
ax.set_title('Performance vs. questionnaire burden')
ax.set_xticks(range(1,22)); ax.set_ylim(0.375, 0.845); ax.legend(fontsize=8, loc='lower right', frameon=False)
ax2 = ax.twinx(); ax2.spines['right'].set_visible(True)
lat_map = {1:'GenHlth',5:'GenHlth,BMI,HighBP,Age,HighChol',9:'…+DiffWalk,Income,HvyAlc,Sex',15:'…+CholCheck,CHD,PhysHlth,Edu,MentHlth',21:'all 21'}
ax2.set_ylim(0, 1); ax2.set_yticks([])
ax.text(1.2, 0.415, 'Latency (single record): XGB ≈ 0.20 ms for every k\n(model dominates cost; items add ≈ nothing)', fontsize=7.5, color='gray',
        bbox=dict(boxstyle='round,pad=0.35', fc='#f5f5f5', ec='0.7'))
plt.tight_layout(); plt.savefig(f'{FIG}/fig7_tradeoff.png', bbox_inches='tight'); plt.close()

# ---------- FIG 8: calibration ----------
fig, ax = plt.subplots(figsize=(4.8, 4.2))
for mdl in ['LR','RF','XGB','LGBM']:
    mp = cur[f'{mdl}_cal__0']; fp = cur[f'{mdl}_cal__1']
    ax.plot(mp, fp, 'o-', color=cols[mdl], lw=1.5, ms=3.5,
            label=f"{mdl} (Brier = {D['models'][mdl]['test_default']['brier']:.4f})")
ax.plot([0,1],[0,1],'--', color='lightgray', lw=1)
ax.set_xlabel('Mean predicted probability (10 equal-width bins)'); ax.set_ylabel('Observed dysglycemia rate')
ax.set_title('Calibration on the test set'); ax.legend(fontsize=7.5, frameon=False, loc='upper left')
ax.set_xlim(0,1); ax.set_ylim(0,1)
plt.tight_layout(); plt.savefig(f'{FIG}/fig8_calibration.png', bbox_inches='tight'); plt.close()

# ---------- FIG 9: latency / footprint ----------
lat = EF['latency']
names = [l['model'] for l in lat]
p50 = [l['single_ms_p50'] for l in lat]; p99 = [l['single_ms_p99'] for l in lat]
sizes = [l['serialized_mb'] for l in lat]
fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.4))
ax = axes[0]
x = np.arange(len(names))
ax.bar(x-0.2, p50, 0.4, label='p50', color=C['blue'])
ax.bar(x+0.2, p99, 0.4, label='p99', color=C['orange'])
ax.set_yscale('log'); ax.set_xticks(x); ax.set_xticklabels(names, rotation=25, ha='right', fontsize=7.5)
ax.axhline(1000, ls='--', color=C['red'], lw=1); ax.text(3.6, 1150, '1 s budget', fontsize=7.5, color=C['red'])
ax.set_ylabel('Single-record latency (ms, log)')
ax.set_title('(a) Inference latency percentiles'); ax.legend(fontsize=8, frameon=False)
for i, (a, b) in enumerate(zip(p50, p99)):
    ax.text(i-0.2, a*1.15, f'{a:g}', ha='center', fontsize=6.6); ax.text(i+0.2, b*1.15, f'{b:g}', ha='center', fontsize=6.6)
ax = axes[1]
bars = ax.bar(x, [max(s, 0.02) for s in sizes], color=C['purple'], width=0.55)
ax.set_yscale('log'); ax.set_xticks(x); ax.set_xticklabels(names, rotation=25, ha='right', fontsize=7.5)
for b, s in zip(bars, sizes): ax.text(b.get_x()+b.get_width()/2, max(s,0.02)*1.15, f'{s:.2f}', ha='center', fontsize=7)
ax.set_ylabel('Serialized model size (MB, log)')
ax.set_title('(b) Deployment footprint')
plt.tight_layout(); plt.savefig(f'{FIG}/fig9_latency.png', bbox_inches='tight'); plt.close()

print('All 9 figures generated.')
import os
for f in sorted(os.listdir(FIG)): print(' ', f, os.path.getsize(f'{FIG}/{f}')//1024, 'KB')


# ---------- FIG 10: five-curve decision curve (from rev3_analyses.json; run 12 first) ----------
import os
os.makedirs('figures', exist_ok=True)
import numpy as np
import matplotlib.pyplot as plt2
D = json.load(open(f'{R}/rev3_analyses.json'))['dca5']
ths = np.array(D['thresholds'])
fig, ax = plt2.subplots(figsize=(8.2, 3.6))
ax.plot(ths, D['nb_treat_all'], ls='--', lw=1.5, color='#8c8c8c', label='Treat all')
ax.plot(ths, D['nb_cdc_rule'], ls='-.', lw=1.6, color='#DD8452',
        label='Adapted CDC/ADA test (rule at $\\geq$5)')
ax.plot(ths, D['nb_core9'], ls='-', lw=1.7, color='#55A868', label='XGBoost core (9 items)')
ax.plot(ths, D['nb_full'], ls='-', lw=2.0, color='#4C72B0', label='XGBoost full (21 items)')
ax.axhline(0, ls=':', lw=1.2, color='black', label='Treat none')
ax.axvline(0.25, ls=':', lw=1.1, color='#C44E52')
ax.annotate('t = 0.25\nmodels 0.056, CDC rule 0.018,\ntreat-all $-$0.103',
            xy=(0.25, 0.0558), xytext=(0.315, 0.105), fontsize=8,
            arrowprops=dict(arrowstyle='->', lw=0.8))
ax.set_xlabel('Threshold probability')
ax.set_ylabel('Net benefit')
ax.set_xlim(0.02, 0.60)
ax.set_ylim(-0.16, 0.20)
ax.legend(loc='upper right', frameon=False, fontsize=8)
plt2.tight_layout(); plt2.savefig('figures/fig10_dca.png', bbox_inches='tight'); plt2.close()
print('fig10 (5 curves) saved')
