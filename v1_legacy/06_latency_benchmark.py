"""Latency and footprint benchmark for the four XGB questionnaire tiers (Table 7)
plus the five per-model rows (Table 9). In-process timing; percentiles vary
slightly between sessions and machines."""
import pandas as pd, numpy as np, json, time, pickle, os
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from sklearn.model_selection import train_test_split  # noqa

SEED = 42
OUT = 'results'
os.makedirs(OUT, exist_ok=True)
train = pd.read_csv(f'{OUT}/train.csv'); val = pd.read_csv(f'{OUT}/val.csv')
FEATS = ['HighBP','HighChol','CholCheck','BMI','Smoker','Stroke','HeartDiseaseorAttack','PhysActivity',
         'Fruits','Veggies','HvyAlcoholConsump','AnyHealthcare','NoDocbcCost','GenHlth','MentHlth',
         'PhysHlth','DiffWalk','Sex','Age','Education','Income']
Xtr, ytr = train[FEATS], train['target']
Xva = val[FEATS]
def xgb():
    return XGBClassifier(n_estimators=200, max_depth=6, learning_rate=0.05, subsample=0.8,
                         colsample_bytree=0.8, eval_metric='logloss', random_state=SEED,
                         n_jobs=-1, tree_method='hist')

ef = json.load(open(f'{OUT}/stageEF.json'))
consensus = ef['importance']['consensus_order']
f9, f5, f15 = consensus[:9], consensus[:5], consensus[:15]

def bench(name, model, X):
    row = np.asarray(X.iloc[:1])
    model.predict_proba(row)
    ts = []
    for _ in range(500):
        t0 = time.perf_counter(); model.predict_proba(row); ts.append(time.perf_counter()-t0)
    ts = np.array(ts)*1000
    t0 = time.perf_counter(); model.predict_proba(X); batch_s = time.perf_counter()-t0
    return {'model': name, 'n_features': X.shape[1],
            'single_ms_p50': round(float(np.percentile(ts,50)),3),
            'single_ms_p95': round(float(np.percentile(ts,95)),3),
            'single_ms_p99': round(float(np.percentile(ts,99)),3),
            'batch_us_per_row': round(1e6*batch_s/len(X),1),
            'serialized_mb': round(len(pickle.dumps(model))/1e6,2)}

m21 = xgb().fit(Xtr, ytr); m9 = xgb().fit(Xtr[f9], ytr); m15 = xgb().fit(Xtr[f15], ytr); m5 = xgb().fit(Xtr[f5], ytr)
out = {'tiers': {
    'k5':  bench('XGB k=5',  m5,  Xva[f5]),
    'k9':  bench('XGB k=9',  m9,  Xva[f9]),
    'k15': bench('XGB k=15', m15, Xva[f15]),
    'k21': bench('XGB k=21', m21, Xva)},
  'models': {
    'LR':   bench('LR 21f',   make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000, C=0.01, random_state=SEED)).fit(Xtr, ytr), Xva),
    'RF':   bench('RF 21f',   RandomForestClassifier(n_estimators=300, max_depth=14, min_samples_leaf=10, n_jobs=-1, random_state=SEED).fit(Xtr, ytr), Xva),
    'XGB':  bench('XGB 21f',  m21, Xva),
    'LGBM': bench('LGBM 21f', LGBMClassifier(n_estimators=400, num_leaves=15, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8, random_state=SEED, n_jobs=-1, verbose=-1).fit(Xtr, ytr), Xva),
    'XGB9': bench('XGB 9f',   m9,  Xva[f9])}}
with open(f'{OUT}/latency_benchmarks.json','w') as f:
    json.dump(out, f, indent=1)
print(json.dumps(out, indent=1))
