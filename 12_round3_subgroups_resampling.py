"""Stage R3: round-3 analyses (manuscript Sections 3.13, 3.14, 4.7, 4.13, 4.14;
Tables 7 (sensitivity rows) and 12; Figure 10 five-curve DCA).

A. Resampling-order demonstration: SMOTE applied to the full raw file BEFORE the
   80/20 split versus AFTER the split (training partition only); XGBoost and
   Extra Trees; plus the distributed 50/50 derivative split as-distributed vs
   after global deduplication.
B. Questionable-item sensitivity: drop HvyAlcoholConsump from the 9-item core;
   drop CholCheck from the 15-item extended set.
C. Subgroup performance and calibration (sex, age, income, education) with
   bootstrap AUC CIs and Cox calibration slope/intercept.
D. Logistic-regression top calibration bins (Section 4.8).
E. Decision-curve analysis with five curves (full model, 9-item core, adapted
   CDC rule at >=5, treat-all, treat-none) -> Figure 10.

Requires: results/{train,val,test}.csv from 01_data_preparation.py;
data/diabetes_012_health_indicators_brfss2015.csv (Kaggle);
data/diabetes_binary_5050split_health_indicators_brfss2015.csv (Kaggle;
auto-downloaded from a public mirror if absent).
Outputs: results/rev3_analyses.json (deterministic; fixed seeds).
"""
import json
import os
import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, brier_score_loss
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from imblearn.over_sampling import SMOTE
from xgboost import XGBClassifier

SEED = 42
OUT = 'results'
os.makedirs(OUT, exist_ok=True)
rng = np.random.default_rng(SEED)

RAW = 'data/diabetes_012_health_indicators_brfss2015.csv'
B50 = 'data/diabetes_binary_5050split_health_indicators_brfss2015.csv'
if not os.path.exists(B50):
    import urllib.request
    url = ('https://raw.githubusercontent.com/analystarif/PROJECTS/main/'
           'diabetes_binary_5050split_health_indicators_BRFSS2015.csv')
    print('downloading 50/50 derivative:', url)
    urllib.request.urlretrieve(url, B50)

train = pd.read_csv(f'{OUT}/train.csv')
val = pd.read_csv(f'{OUT}/val.csv')
test = pd.read_csv(f'{OUT}/test.csv')
ytr, yva, yte = train['target'].values, val['target'].values, test['target'].values
FEATS21 = ['HighBP','HighChol','CholCheck','BMI','Smoker','Stroke','HeartDiseaseorAttack',
           'PhysActivity','Fruits','Veggies','HvyAlcoholConsump','AnyHealthcare','NoDocbcCost',
           'GenHlth','MentHlth','PhysHlth','DiffWalk','Sex','Age','Education','Income']
FEATS9 = ['GenHlth','BMI','HighBP','Age','HighChol','DiffWalk','Income','HvyAlcoholConsump','Sex']
FEATS9_NOALC = ['GenHlth','BMI','HighBP','Age','HighChol','DiffWalk','Income','Sex']
FEATS15 = FEATS9 + ['CholCheck','HeartDiseaseorAttack','PhysHlth','Education','MentHlth','Stroke']
FEATS15_NOCHOL = [f for f in FEATS15 if f != 'CholCheck']

def xgb():
    return XGBClassifier(n_estimators=200, max_depth=6, learning_rate=0.05,
                         subsample=0.8, colsample_bytree=0.8, eval_metric='logloss',
                         random_state=SEED, n_jobs=-1, tree_method='hist')

def fit_eval(feats, tag):
    m = xgb().fit(train[feats], ytr)
    auc_va = roc_auc_score(yva, m.predict_proba(val[feats])[:, 1])
    pte = m.predict_proba(test[feats])[:, 1]
    auc_te = roc_auc_score(yte, pte)
    return {'features': feats, 'val_auc': round(float(auc_va), 4),
            'test_auc': round(float(auc_te), 4), 'test_probs': pte, 'model': m, 'tag': tag}

out = {}

# ---------------- A. resampling-order demonstration ----------------
raw = pd.read_csv(RAW)
X_raw = raw[FEATS21]
y_raw = (raw['Diabetes_012'] > 0).astype(int).values
smote = SMOTE(k_neighbors=5, random_state=SEED)

def eval_arms(X, y):
    res = {'n': len(y), 'prevalence_pct': round(100*y.mean(), 2)}
    Xr, yr = smote.fit_resample(X, y)
    res['composition'] = {'resampled_n': int(len(Xr)), 'original_n': int(len(X)),
                          'synthetic_n': int(len(Xr) - len(X))}
    Xtr, Xte, ytr_, yte_ = train_test_split(Xr, yr, test_size=0.2, random_state=SEED, stratify=yr)
    for name, mk in [('XGB', xgb),
                     ('ExtraTrees', lambda: ExtraTreesClassifier(random_state=SEED, n_jobs=-1))]:
        mdl = mk().fit(Xtr, ytr_)
        res[f'leaky_{name}'] = {'test_auc': round(float(roc_auc_score(yte_, mdl.predict_proba(Xte)[:, 1])), 4),
                                'train_auc': round(float(roc_auc_score(ytr_, mdl.predict_proba(Xtr)[:, 1])), 4)}
    res['leaky_test_n'] = int(len(yte_))
    Xtr2, Xte2, ytr2, yte2 = train_test_split(X, y, test_size=0.2, random_state=SEED, stratify=y)
    Xtr2r, ytr2r = smote.fit_resample(Xtr2, ytr2)
    for name, mk in [('XGB', xgb),
                     ('ExtraTrees', lambda: ExtraTreesClassifier(random_state=SEED, n_jobs=-1))]:
        mdl = mk().fit(Xtr2r, ytr2r)
        res[f'correct_{name}'] = {'test_auc': round(float(roc_auc_score(yte2, mdl.predict_proba(Xte2)[:, 1])), 4)}
    res['correct_test_n'] = int(len(yte2))
    res['correct_test_prevalence_pct'] = round(100*yte2.mean(), 2)
    return res

out['resampling_order'] = {'raw_012_file': eval_arms(X_raw, y_raw)}

b50 = pd.read_csv(B50)
b50.columns = [c if c != 'Diabetes_binary' else 'target' for c in b50.columns]
Xb = b50[FEATS21]; yb = b50['target'].astype(int).values
res50 = {'n': int(len(yb)), 'prevalence_pct': round(100*yb.mean(), 2),
         'exact_duplicate_rows': int(b50.duplicated().sum())}
Xtr, Xte, ytr_, yte_ = train_test_split(Xb, yb, test_size=0.2, random_state=SEED, stratify=yb)
tr_keys = set(map(tuple, Xtr.values))
te_rows = list(map(tuple, Xte.values))
mask_tw = np.array([r in tr_keys for r in te_rows])
twins = int(mask_tw.sum())
res50['naive_split'] = {'test_n': int(len(yte_)), 'test_rows_with_train_twin': twins,
                        'twin_share_pct': round(100*twins/len(yte_), 1)}
m = xgb().fit(Xtr, ytr_)
res50['naive_split']['xgb_test_auc'] = round(float(roc_auc_score(yte_, m.predict_proba(Xte)[:, 1])), 4)
if twins > 0:
    res50['naive_split']['xgb_auc_on_twin_rows'] = round(float(roc_auc_score(yte_[mask_tw], m.predict_proba(Xte)[:, 1][mask_tw])), 4)
    res50['naive_split']['xgb_auc_on_nontwin_rows'] = round(float(roc_auc_score(yte_[~mask_tw], m.predict_proba(Xte)[:, 1][~mask_tw])), 4)
b50d = b50.drop_duplicates()
Xd, yd = b50d[FEATS21], b50d['target'].astype(int).values
Xtr2, Xte2, ytr2, yte2 = train_test_split(Xd, yd, test_size=0.2, random_state=SEED, stratify=yd)
m2 = xgb().fit(Xtr2, ytr2)
res50['dedup_split'] = {'n': int(len(yd)), 'xgb_test_auc': round(float(roc_auc_score(yte2, m2.predict_proba(Xte2)[:, 1])), 4)}
out['resampling_order']['balanced_5050_file'] = res50

# ---------------- B. item sensitivity ----------------
k9 = fit_eval(FEATS9, 'k9')
k9na = fit_eval(FEATS9_NOALC, 'k9_no_alcohol')
k15 = fit_eval(FEATS15, 'k15')
k15nc = fit_eval(FEATS15_NOCHOL, 'k15_no_cholcheck')
out['item_sensitivity'] = {
    'k9': {k: v for k, v in k9.items() if k not in ('test_probs', 'model')},
    'k9_no_alcohol': {k: v for k, v in k9na.items() if k not in ('test_probs', 'model')},
    'delta_k9': round(k9['test_auc'] - k9na['test_auc'], 4),
    'k15': {k: v for k, v in k15.items() if k not in ('test_probs', 'model')},
    'k15_no_cholcheck': {k: v for k, v in k15nc.items() if k not in ('test_probs', 'model')},
    'delta_k15': round(k15['test_auc'] - k15nc['test_auc'], 4)}

# ---------------- C. subgroups ----------------
m21 = xgb().fit(train[FEATS21], ytr)
p21_te = m21.predict_proba(test[FEATS21])[:, 1]
p9_te = k9['test_probs']

def ece(p, y, bins=10):
    edges = np.linspace(0, 1, bins + 1); e = 0.0
    for i in range(bins):
        msk = (p > edges[i]) & (p <= edges[i+1]) if i > 0 else (p >= 0) & (p <= edges[1])
        if msk.sum() > 0:
            e += msk.mean() * abs(y[msk].mean() - p[msk].mean())
    return float(e)

def slope_intercept(p, y, eps=1e-6):
    lg = np.log(np.clip(p, eps, 1-eps) / (1 - np.clip(p, eps, 1-eps)))
    lr_ = LogisticRegression(C=1e6, max_iter=1000).fit(lg.reshape(-1, 1), y)
    return float(lr_.coef_[0][0]), float(lr_.intercept_[0])

def boot_auc_ci(y, p, n=2000):
    aucs = []
    for _ in range(n):
        idx = rng.integers(0, len(y), len(y))
        yy, pp = y[idx], p[idx]
        if yy.sum() in (0, len(yy)):
            continue
        aucs.append(roc_auc_score(yy, pp))
    aucs = np.array(aucs)
    return [round(float(np.percentile(aucs, 2.5)), 4), round(float(np.percentile(aucs, 97.5)), 4)]

def subgroup_row(name, mask):
    y = yte[mask]
    row = {'subgroup': name, 'n': int(mask.sum()), 'n_pos': int(y.sum()),
           'prevalence_pct': round(100*y.mean(), 2)}
    if y.sum() == 0 or y.sum() == len(y):
        return row
    p21_, p9_ = p21_te[mask], p9_te[mask]
    row['auc_full'] = round(float(roc_auc_score(y, p21_)), 4)
    row['auc_full_ci95'] = boot_auc_ci(y, p21_)
    row['auc_core9'] = round(float(roc_auc_score(y, p9_)), 4)
    sl, ic = slope_intercept(p9_, y)
    row['core9_slope'] = round(sl, 3); row['core9_intercept'] = round(ic, 3)
    row['core9_ece'] = round(ece(p9_, y), 4)
    row['core9_brier'] = round(float(brier_score_loss(y, p9_)), 4)
    return row

subs = []
for s, mask in [('Sex: male', test['Sex'] == 1), ('Sex: female', test['Sex'] == 0),
                ('Age 18-44', test['Age'] <= 5), ('Age 45-64', (test['Age'] >= 6) & (test['Age'] <= 9)),
                ('Age >=65', test['Age'] >= 10),
                ('Income <25k', test['Income'] <= 4), ('Income 25-50k', test['Income'].isin([5, 6])),
                ('Income >=50k', test['Income'] >= 7),
                ('Education <= high school', test['Education'] <= 4),
                ('Education > high school', test['Education'] >= 5)]:
    subs.append(subgroup_row(s, mask.values if hasattr(mask, 'values') else mask))
out['subgroups'] = subs

# ---------------- D. LR top calibration bins ----------------
lr_pipe = make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000, C=0.01, random_state=SEED)).fit(train[FEATS21], ytr)
p_lr = lr_pipe.predict_proba(test[FEATS21])[:, 1]
edges = np.linspace(0, 1, 11)
bins_lr = []
for i in range(10):
    msk = (p_lr > edges[i]) & (p_lr <= edges[i+1]) if i > 0 else (p_lr >= 0) & (p_lr <= edges[1])
    bins_lr.append({'bin': f'{edges[i]:.1f}-{edges[i+1]:.1f}', 'n': int(msk.sum()),
                    'pred_mean': round(float(p_lr[msk].mean()), 4) if msk.sum() else None,
                    'obs_rate': round(float(yte[msk].mean()), 4) if msk.sum() else None})
out['lr_calibration_bins'] = bins_lr

# ---------------- E. DCA five curves ----------------
prev = float(yte.mean())
ths = np.round(np.arange(0.02, 0.6001, 0.01), 4)
def nb_model(p, t):
    yp = (p >= t).astype(int)
    tp = float(np.sum(yp & (yte == 1))) / len(yte)
    fp = float(np.sum(yp & (yte == 0))) / len(yte)
    return tp - fp * t / (1 - t)
cdc_flags = ((test['Age'].map(lambda a: 0 if a <= 4 else (1 if a <= 6 else (2 if a <= 8 else 3))) +
              test['Sex'] + test['HighBP'] + (1 - test['PhysActivity']) +
              test['BMI'].map(lambda b: 0 if b < 25 else (1 if b < 30 else (2 if b < 40 else 3)))) >= 5).astype(int).values
tp_cdc = float(np.sum(cdc_flags & (yte == 1))) / len(yte)
fp_cdc = float(np.sum(cdc_flags & (yte == 0))) / len(yte)
out['dca5'] = {
    'thresholds': ths.tolist(),
    'nb_full': [round(nb_model(p21_te, t), 5) for t in ths],
    'nb_core9': [round(nb_model(p9_te, t), 5) for t in ths],
    'nb_cdc_rule': [round(tp_cdc - fp_cdc * t / (1 - t), 5) for t in ths],
    'nb_treat_all': [round(prev - (1 - prev) * t / (1 - t), 5) for t in ths],
    'cdc_tp_rate': round(tp_cdc, 5), 'cdc_fp_rate': round(fp_cdc, 5),
    'at_0_25': {'full': round(nb_model(p21_te, .25), 5), 'core9': round(nb_model(p9_te, .25), 5),
                'cdc_rule': round(tp_cdc - fp_cdc * .25 / .75, 5),
                'treat_all': round(prev - (1 - prev) * .25 / .75, 5)}}
cross = {}
for key in ['nb_core9', 'nb_treat_all']:
    arr = np.array(out['dca5'][key]); cdc = np.array(out['dca5']['nb_cdc_rule'])
    d = arr - cdc
    for i in range(1, len(ths)):
        if d[i-1] * d[i] < 0:
            cross[key] = float(ths[i]); break
out['dca5']['cdc_rule_crossings'] = cross

with open(f'{OUT}/rev3_analyses.json', 'w') as f:
    json.dump(out, f, indent=1)
print('resampling_order:', json.dumps(out['resampling_order'], indent=1))
print('item_sensitivity deltas:', out['item_sensitivity']['delta_k9'], out['item_sensitivity']['delta_k15'])
print('subgroups:', len(out['subgroups']), 'rows')
print('dca at 0.25:', out['dca5']['at_0_25'])
print('DONE 12_round3')
