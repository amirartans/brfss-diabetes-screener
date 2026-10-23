"""Stage A: data prep, splits, descriptive analysis, 3-class feasibility check."""
import pandas as pd, numpy as np, json, os
from scipy import stats
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import classification_report, f1_score, recall_score, precision_score

SEED = 42
np.random.seed(SEED)
OUT = 'results'
os.makedirs(OUT, exist_ok=True)

df = pd.read_csv('data/diabetes_012_health_indicators_brfss2015.csv')
n_raw = len(df)
dup = df.duplicated().sum()
df = df.drop_duplicates().reset_index(drop=True)
n_clean = len(df)
df['target'] = (df['Diabetes_012'] > 0).astype(int)

res = {'n_raw': int(n_raw), 'n_duplicates_removed': int(dup), 'n_clean': int(n_clean),
       'mem_mb': float(df.memory_usage(deep=True).sum()/1e6)}

# ---- class distributions ----
c3 = df['Diabetes_012'].value_counts().sort_index()
res['three_class'] = {str(int(k)): {'n': int(v), 'pct': round(100*v/n_clean, 2)} for k, v in c3.items()}
res['binary'] = {'neg_n': int((df.target==0).sum()), 'pos_n': int((df.target==1).sum()),
                 'pos_pct': round(100*df.target.mean(), 2),
                 'imbalance_ratio': round(float((df.target==0).sum()/(df.target==1).sum()), 2)}

# ---- splits 70/15/15 stratified on binary target ----
train, temp = train_test_split(df, test_size=0.30, stratify=df['target'], random_state=SEED)
val, test = train_test_split(temp, test_size=0.50, stratify=temp['target'], random_state=SEED)
for name, d in [('train', train), ('val', val), ('test', test)]:
    res[f'split_{name}'] = {'n': len(d), 'pos_pct': round(100*d.target.mean(), 2)}
train.to_csv(f'{OUT}/train.csv', index=False); val.to_csv(f'{OUT}/val.csv', index=False); test.to_csv(f'{OUT}/test.csv', index=False)

FEATS = ['HighBP','HighChol','CholCheck','BMI','Smoker','Stroke','HeartDiseaseorAttack','PhysActivity',
         'Fruits','Veggies','HvyAlcoholConsump','AnyHealthcare','NoDocbcCost','GenHlth','MentHlth',
         'PhysHlth','DiffWalk','Sex','Age','Education','Income']
BINARY = ['HighBP','HighChol','CholCheck','Smoker','Stroke','HeartDiseaseorAttack','PhysActivity',
          'Fruits','Veggies','HvyAlcoholConsump','AnyHealthcare','NoDocbcCost','DiffWalk','Sex']
ORDINAL = ['GenHlth','MentHlth','PhysHlth','Age','Education','Income']

# ---- descriptive: binary features: dysglycemia prevalence by group, RR, chi2, Cramér's V ----
bin_tab = []
for f in BINARY:
    p0 = 100*df.loc[df[f]==0, 'target'].mean(); p1 = 100*df.loc[df[f]==1, 'target'].mean()
    ct = pd.crosstab(df[f], df['target'])
    chi2, p, _, _ = stats.chi2_contingency(ct)
    n = ct.values.sum(); r, k = ct.shape
    cv = np.sqrt(chi2 / (n * (min(r, k)-1)))
    bin_tab.append({'feature': f, 'prev_f0': round(p0,1), 'prev_f1': round(p1,1),
                    'gap_pp': round(p1-p0,1), 'risk_ratio': round(p1/p0, 2) if p0>0 else None,
                    'cramers_v': round(float(cv), 3), 'chi2_p': float(p)})
res['binary_features'] = bin_tab

# ---- descriptive: ordinal features: prevalence per level ----
ord_res = {}
for f in ORDINAL:
    g = df.groupby(f)['target'].agg(['mean','count'])
    ord_res[f] = {str(int(i)): {'prev': round(100*r['mean'],1), 'n': int(r['count'])} for i, r in g.iterrows()}
res['ordinal_features'] = ord_res

# ---- BMI bins ----
bins = [0, 18.5, 25, 30, 35, 40, 100]
labels = ['<18.5','18.5-24.9','25-29.9','30-34.9','35-39.9','>=40']
df['bmi_bin'] = pd.cut(df['BMI'], bins=bins, labels=labels)
g = df.groupby('bmi_bin', observed=True)['target'].agg(['mean','count'])
res['bmi_bins'] = {str(i): {'prev': round(100*r['mean'],1), 'n': int(r['count'])} for i, r in g.iterrows()}

# ---- MentHlth / PhysHlth bins ----
for f in ['MentHlth','PhysHlth']:
    df[f+'_bin'] = pd.cut(df[f], [-1, 0, 7, 14, 30], labels=['0','1-7','8-14','15-30'])
    g = df.groupby(f+'_bin', observed=True)['target'].agg(['mean','count'])
    res[f+'_bins'] = {str(i): {'prev': round(100*r['mean'],1), 'n': int(r['count'])} for i, r in g.iterrows()}

# ---- mean/SD by 3-class group (Table) ----
grp = df.groupby('Diabetes_012')[FEATS].agg(['mean','std']).round(2)
res['group_means'] = {f: {str(int(c)): {'mean': float(grp.loc[c, (f,'mean')]), 'std': float(grp.loc[c, (f,'std')])}
                     for c in grp.index} for f in FEATS}

# ---- Kruskal-Wallis per feature (3 groups) ----
kw = {}
for f in FEATS:
    groups = [df.loc[df['Diabetes_012']==c, f] for c in [0,1,2]]
    H, p = stats.kruskal(*groups)
    rho, rp = stats.spearmanr(df[f], df['target'])
    kw[f] = {'H': round(float(H),1), 'p': float(p), 'spearman_with_target': round(float(rho),3)}
res['tests'] = kw

# ---- Spearman feature correlation matrix (for heatmap fig) ----
res['spearman_matrix'] = df[FEATS].corr(method='spearman').round(3).to_dict()

# ---- 3-class feasibility: multinomial LR + RF on train, per-class metrics on val ----
Xtr, ytr = train[FEATS], train['Diabetes_012'].astype(int)
Xva, yva = val[FEATS], val['Diabetes_012'].astype(int)
lr3 = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, C=0.1, random_state=SEED)).fit(Xtr, ytr)
rf3 = RandomForestClassifier(n_estimators=200, max_depth=14, min_samples_leaf=5, n_jobs=-1, random_state=SEED).fit(Xtr, ytr)
out3 = {}
for name, m in [('LR3', lr3), ('RF3', rf3)]:
    yp = m.predict(Xva)
    rep = classification_report(yva, yp, output_dict=True, zero_division=0)
    out3[name] = {'accuracy': round(float((yp==yva).mean()),4),
                  'macro_f1': round(f1_score(yva, yp, average='macro'),4),
                  'per_class': {str(c): {'precision': round(rep[str(c)]['precision'],3),
                                          'recall': round(rep[str(c)]['recall'],3),
                                          'f1': round(rep[str(c)]['f1-score'],3),
                                          'support': int(rep[str(c)]['support'])} for c in [0,1,2]}}
res['three_class_models'] = out3

with open(f'{OUT}/stageA.json','w') as f:
    json.dump(res, f, indent=1, default=str)
print(json.dumps({k: res[k] for k in ['n_raw','n_duplicates_removed','n_clean','three_class','binary','split_train','split_val','split_test']}, indent=1))
print('\n3-class per-class metrics:')
print(json.dumps(out3, indent=1))
print('\nBinary features (top by Cramers V):')
for t in sorted(bin_tab, key=lambda x: -x['cramers_v'])[:8]:
    print(t)
print('\nBMI bins:', res['bmi_bins'])
print('Age prev:', res['ordinal_features']['Age'])
print('GenHlth prev:', res['ordinal_features']['GenHlth'])
print('DONE STAGE A')
