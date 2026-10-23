"""Sensitivity of evaluation to duplicate handling (Section 3.12 / 4.12; Table 11).
S1 global dedup (main) vs S2 no dedup vs S3 within-partition dedup."""
import pandas as pd, numpy as np, json, os
from sklearn.model_selection import train_test_split
from xgboost import XGBClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import (roc_auc_score, average_precision_score, f1_score,
                             confusion_matrix, brier_score_loss)

SEED = 42
OUT = "results"
os.makedirs(OUT, exist_ok=True)
FEATS = ['HighBP','HighChol','CholCheck','BMI','Smoker','Stroke','HeartDiseaseorAttack','PhysActivity',
         'Fruits','Veggies','HvyAlcoholConsump','AnyHealthcare','NoDocbcCost','GenHlth','MentHlth',
         'PhysHlth','DiffWalk','Sex','Age','Education','Income']

def xgb():
    return XGBClassifier(n_estimators=200, max_depth=6, learning_rate=0.05, subsample=0.8,
                         colsample_bytree=0.8, eval_metric="logloss", random_state=SEED,
                         n_jobs=-1, tree_method="hist")
def lr():
    return make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000, C=0.01, random_state=SEED))
def best_f1_threshold(y, p):
    ths = np.linspace(0.05, 0.95, 181)
    return float(ths[int(np.argmax([f1_score(y, (p>=t).astype(int), zero_division=0) for t in ths]))])
def op_metrics(y, p, thr):
    yp = (np.asarray(p) >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, yp).ravel()
    return {'threshold': round(float(thr), 3),
            'sens': round(float(tp/(tp+fn)), 4), 'spec': round(float(tn/(tn+fp)), 4),
            'ppv': round(float(tp/(tp+fp)) if (tp+fp) > 0 else 0.0, 4),
            'accuracy': round(float((yp == y).mean()), 4),
            'flag_rate': round(float(yp.mean()), 4),
            'f1': round(float(f1_score(y, yp, zero_division=0)), 4),
            'auc': round(float(roc_auc_score(y, p)), 4),
            'ap': round(float(average_precision_score(y, p)), 4),
            'brier': round(float(brier_score_loss(y, p)), 4),
            'tp': int(tp), 'fp': int(fp), 'fn': int(fn), 'tn': int(tn)}

train = pd.read_csv(f"{OUT}/train.csv"); val = pd.read_csv(f"{OUT}/val.csv"); test = pd.read_csv(f"{OUT}/test.csv")
raw = pd.read_csv("data/diabetes_012_health_indicators_brfss2015.csv")
raw["target"] = (raw["Diabetes_012"] > 0).astype(int)
ID_COLS = [c for c in raw.columns if c != "target"]
res = {}

# ---- 0) distributions ----
c_raw = raw['Diabetes_012'].value_counts().sort_index()
ded = raw.drop_duplicates().reset_index(drop=True)
c_ded = ded['Diabetes_012'].value_counts().sort_index()
res['distribution'] = {
  'raw': {'n': int(len(raw)), 'no': int(c_raw[0]), 'pre': int(c_raw[1]), 'diab': int(c_raw[2]),
          'dys_pct': round(100*raw.target.mean(), 2), 'diab_share_pct': round(100*c_raw[2]/len(raw), 2)},
  'dedup': {'n': int(len(ded)), 'no': int(c_ded[0]), 'pre': int(c_ded[1]), 'diab': int(c_ded[2]),
            'dys_pct': round(100*ded.target.mean(), 2), 'diab_share_pct': round(100*c_ded[2]/len(ded), 2)},
  'removed_breakdown': {'total': 23899,
      'no': int(c_raw[0]-c_ded[0]), 'pre': int(c_raw[1]-c_ded[1]), 'diab': int(c_raw[2]-c_ded[2])}}

# ---- 1) duplicate-handling scenarios ----
def split_stratified(df):
    tr, tmp = train_test_split(df, test_size=0.30, stratify=df['target'], random_state=SEED)
    va, te = train_test_split(tmp, test_size=0.50, stratify=tmp['target'], random_state=SEED)
    return tr, va, te
def cross_partition_duplicates(tr, te):
    ktr = pd.MultiIndex.from_frame(tr[ID_COLS]); kte = pd.MultiIndex.from_frame(te[ID_COLS])
    return int(kte.isin(ktr).sum())
def fit_eval(tr, va, te):
    out = {}
    for name, mk in [('XGB', xgb), ('LR', lr)]:
        m = mk().fit(tr[FEATS], tr['target'])
        pv = m.predict_proba(va[FEATS])[:, 1]
        pt = m.predict_proba(te[FEATS])[:, 1]
        thr = best_f1_threshold(va['target'], pv)
        out[name] = op_metrics(te['target'], pt, thr)
        out[name]['val_auc'] = round(float(roc_auc_score(va['target'], pv)), 4)
    return out

scen = {}
tr2, va2, te2 = split_stratified(raw)
scen['S2 (no dedup)'] = {'train_n': len(tr2), 'val_n': len(va2), 'test_n': len(te2),
                         'pos_pct': round(100*te2.target.mean(), 2),
                         'test_rows_with_train_twin': cross_partition_duplicates(tr2, te2),
                         'train_internal_duplicates': int(tr2.duplicated().sum())}
scen['S2 (no dedup)']['test_twin_pct'] = round(100*scen['S2 (no dedup)']['test_rows_with_train_twin']/len(te2), 2)

tr3, va3, te3 = split_stratified(raw)
tr3 = tr3.drop_duplicates().reset_index(drop=True)
va3 = va3.drop_duplicates().reset_index(drop=True)
te3 = te3.drop_duplicates().reset_index(drop=True)
scen['S3 (post-split dedup)'] = {'train_n': len(tr3), 'val_n': len(va3), 'test_n': len(te3),
                                 'pos_pct': round(100*te3.target.mean(), 2),
                                 'test_rows_with_train_twin': cross_partition_duplicates(tr3, te3),
                                 'train_internal_duplicates': 0}
scen['S1 (global dedup, main)'] = {'train_n': len(train), 'val_n': len(val), 'test_n': len(test),
                                   'pos_pct': round(100*test.target.mean(), 2),
                                   'test_rows_with_train_twin': 0, 'train_internal_duplicates': 0}
scen['S2 (no dedup)']['models'] = fit_eval(tr2, va2, te2)
scen['S3 (post-split dedup)']['models'] = fit_eval(tr3, va3, te3)
res['dedup_sensitivity'] = scen

with open(f"{OUT}/dedup_sensitivity.json", "w") as f:
    json.dump(res, f, indent=1)
print(json.dumps(res, indent=1))
