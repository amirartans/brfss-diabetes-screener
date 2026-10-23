"""Round-2 sensitivity decomposition analyses (Section 3.12 / 4.12 / 4.11; Table 11 caption).

A. Twin vs non-twin breakdown of the S2 and S3 scenario test sets.
B. Fixed-test decomposition: identical deduplicated test set + validation-tuned threshold,
   training data varied (T1 dedup / T2 raw / T3 within-partition dedup), scored on the
   'clean core' subset of test records never seen by any variant.
C. Matched-specificity sensitivity (S1 vs S2) at specificity 0.81.
D. Reference screeners: full integer cut-off tables + linear interpolation of sensitivity
   at specificity 0.81.
E. Subgroup without diagnosed diabetes (positives = prediabetes reports only).
F. Multi-seed stability of the main split (5 seeds, XGB-21 and XGB-9).
G. Decision curve on the extended grid t in [0.02, 0.60].

Run after scripts 01, 04, 07, 08 (needs results/train|val|test.csv, results/stageD_curves.npz).
Output: results/rev2_analyses.json
"""
import pandas as pd, numpy as np, json, os
from sklearn.model_selection import train_test_split
from xgboost import XGBClassifier
from sklearn.metrics import (roc_auc_score, f1_score, confusion_matrix,
                             brier_score_loss, roc_curve)

SEED = 42
OUT = 'results'
FEATS = ['HighBP','HighChol','CholCheck','BMI','Smoker','Stroke','HeartDiseaseorAttack','PhysActivity',
         'Fruits','Veggies','HvyAlcoholConsump','AnyHealthcare','NoDocbcCost','GenHlth','MentHlth',
         'PhysHlth','DiffWalk','Sex','Age','Education','Income']
FEATS9 = ['GenHlth','BMI','HighBP','Age','HighChol','DiffWalk','Income','HvyAlcoholConsump','Sex']

def xgb(seed=SEED):
    return XGBClassifier(n_estimators=200, max_depth=6, learning_rate=0.05, subsample=0.8,
                         colsample_bytree=0.8, eval_metric="logloss", random_state=seed,
                         n_jobs=-1, tree_method="hist")

def best_f1_threshold(y, p):
    ths = np.linspace(0.05, 0.95, 181)
    return float(ths[int(np.argmax([f1_score(y, (p >= t).astype(int), zero_division=0) for t in ths]))])

def op_metrics(y, p, thr):
    yp = (np.asarray(p) >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, yp).ravel()
    return {'threshold': round(float(thr), 3), 'sens': round(float(tp/(tp+fn)), 4),
            'spec': round(float(tn/(tn+fp)), 4), 'ppv': round(float(tp/(tp+fp)) if (tp+fp) else 0.0, 4),
            'f1': round(float(f1_score(y, yp, zero_division=0)), 4),
            'auc': round(float(roc_auc_score(y, p)), 4),
            'brier': round(float(brier_score_loss(y, p)), 4)}

def sens_at_spec(y, p, spec_target):
    fpr, tpr, thr = roc_curve(y, p)
    spec = 1 - fpr
    order = np.argsort(spec)
    return float(np.interp(spec_target, spec[order], tpr[order]))

train = pd.read_csv(f'{OUT}/train.csv'); val = pd.read_csv(f'{OUT}/val.csv'); test = pd.read_csv(f'{OUT}/test.csv')
raw = pd.read_csv('data/diabetes_012_health_indicators_brfss2015.csv')
raw['target'] = (raw['Diabetes_012'] > 0).astype(int)
ID_COLS = [c for c in raw.columns if c != 'target']
Z = np.load(f'{OUT}/stageD_curves.npz')
p_xgb21_te = Z['probs_XGB']; yte = Z['ytest']

def split_stratified(df, seed=SEED):
    tr, tmp = train_test_split(df, test_size=0.30, stratify=df['target'], random_state=seed)
    va, te = train_test_split(tmp, test_size=0.50, stratify=tmp['target'], random_state=seed)
    return tr, va, te

def twin_mask(tr, te):
    ktr = pd.MultiIndex.from_frame(tr[ID_COLS]); kte = pd.MultiIndex.from_frame(te[ID_COLS])
    return np.asarray(kte.isin(ktr))

res = {}

# ============ A. twin breakdowns (S2 and S3) ============
tr2, va2, te2 = split_stratified(raw)
m2 = xgb().fit(tr2[FEATS], tr2['target'])
p2_te = m2.predict_proba(te2[FEATS])[:, 1]
tw2 = twin_mask(tr2, te2); y2 = te2['target'].values
res['s2_twin_breakdown'] = {
    'test_n': int(len(te2)), 'twin_rows': int(tw2.sum()), 'twin_share_pct': round(100*tw2.mean(), 2),
    'auc_all': round(float(roc_auc_score(y2, p2_te)), 4),
    'auc_twin_rows': round(float(roc_auc_score(y2[tw2], p2_te[tw2])), 4),
    'auc_nontwin_rows': round(float(roc_auc_score(y2[~tw2], p2_te[~tw2])), 4)}

tr3, va3, te3 = split_stratified(raw)
tr3 = tr3.drop_duplicates().reset_index(drop=True)
te3 = te3.drop_duplicates().reset_index(drop=True)
m3 = xgb().fit(tr3[FEATS], tr3['target'])
p3_te = m3.predict_proba(te3[FEATS])[:, 1]
tw3 = twin_mask(tr3, te3); y3 = te3['target'].values
res['s3_twin_breakdown'] = {
    'test_n': int(len(te3)), 'twin_rows': int(tw3.sum()), 'twin_share_pct': round(100*tw3.mean(), 1),
    'auc_all': round(float(roc_auc_score(y3, p3_te)), 4),
    'auc_twin_rows': round(float(roc_auc_score(y3[tw3], p3_te[tw3])), 4),
    'auc_nontwin_rows': round(float(roc_auc_score(y3[~tw3], p3_te[~tw3])), 4)}

# ============ B. fixed-test decomposition on the clean core ============
tw_t2 = twin_mask(tr2, test); tw_t3 = twin_mask(tr3, test)
clean = ~(tw_t2 | tw_t3)
yc = test['target'].values[clean]
variants = {}
for name, tr in [('T1', train), ('T2', tr2), ('T3', tr3)]:
    m = xgb().fit(tr[FEATS], tr['target'])
    pv = m.predict_proba(val[FEATS])[:, 1]
    thr = best_f1_threshold(val['target'].values, pv)
    pt = m.predict_proba(test[FEATS])[:, 1]
    variants[name] = {'auc_fulltest': round(float(roc_auc_score(test['target'], pt)), 4),
                      'auc_cleancore': round(float(roc_auc_score(yc, pt[clean])), 4),
                      **op_metrics(test['target'].values, pt, thr)}
res['fixed_test_decomposition'] = {
    'design': 'identical S1 test set and S1 validation-tuned thresholds; only training data varies; '
              'clean core = test rows with no 22-column twin in any training variant',
    's1test_rows_with_twin_in_T2_pct': round(100*tw_t2.mean(), 1),
    's1test_rows_with_twin_in_T3_pct': round(100*tw_t3.mean(), 1),
    'clean_core_n': int(clean.sum()), 'clean_core_pos_pct': round(100*yc.mean(), 2),
    'variants': variants}

# ============ C. matched-specificity sensitivity ============
pv2 = m2.predict_proba(va2[FEATS])[:, 1]
thr2 = best_f1_threshold(va2['target'].values, pv2)
res['matched_spec_sensitivity'] = {
    'S1_main': {'thr_f1': 0.25, 'sens_at_thr': 0.6231, 'spec_at_thr': 0.8118,
                'sens_at_spec81': round(sens_at_spec(test['target'].values, p_xgb21_te, 0.81), 4)},
    'S2_nodedup': {'thr_f1': round(thr2, 3),
                   'sens_at_thr': round(float(((p2_te >= thr2).astype(int)[y2 == 1]).mean()), 4),
                   'spec_at_thr': round(float(((p2_te >= thr2).astype(int)[y2 == 0] == 0).mean()), 4),
                   'sens_at_spec81': round(sens_at_spec(y2, p2_te, 0.81), 4)}}

# ============ D. screener cut-off tables + interpolation at spec 0.81 ============
def cdc_age_pts(a): return 0 if a <= 4 else (1 if a <= 6 else (2 if a <= 8 else 3))
def bmi_pts(b):     return 0 if b < 25 else (1 if b < 30 else (2 if b < 40 else 3))
def cdc_score(df):
    return (df['Age'].map(cdc_age_pts) + df['Sex'] + df['HighBP'] +
            (1 - df['PhysActivity']) + df['BMI'].map(bmi_pts)).astype(int)
def simple_score(df):
    return (df['Age'].map(cdc_age_pts) + df['BMI'].map(bmi_pts) + df['HighBP']).astype(int)

yte_arr = test['target'].values
def cutoff_table(y, s, kmax):
    rows = []
    for k in range(1, kmax + 1):
        yp = (s >= k).astype(int)
        if yp.sum() == 0 or yp.sum() == len(y):
            continue
        tn, fp, fn, tp = confusion_matrix(y, yp).ravel()
        rows.append({'cut': k, 'sens': round(tp/(tp+fn), 4), 'spec': round(tn/(tn+fp), 4),
                     'ppv': round(tp/(tp+fp), 4), 'flag_rate': round(float(yp.mean()), 4)})
    return rows

def sens_at_spec_interp(table, spec_target=0.81):
    pts = sorted(table, key=lambda r: r['spec'])
    for a, b in zip(pts, pts[1:]):
        if a['spec'] <= spec_target <= b['spec']:
            if b['spec'] == a['spec']:
                return a['sens'], a['cut'], b['cut']
            w = (spec_target - a['spec']) / (b['spec'] - a['spec'])
            return round(a['sens'] + w * (b['sens'] - a['sens']), 4), a['cut'], b['cut']
    return None, None, None

s_cdc = cdc_score(test).values; s_smp = simple_score(test).values
tab_cdc = cutoff_table(yte_arr, s_cdc, 9); tab_smp = cutoff_table(yte_arr, s_smp, 7)
sc81, c_lo, c_hi = sens_at_spec_interp(tab_cdc)
ss81, d_lo, d_hi = sens_at_spec_interp(tab_smp)
res['screeners_matched_spec'] = {
    'cdc_cutoff_table': tab_cdc, 'simple_cutoff_table': tab_smp,
    'cdc_sens_at_spec81_interp': {'sens': sc81, 'between_cuts': [c_lo, c_hi]},
    'simple_sens_at_spec81_interp': {'sens': ss81, 'between_cuts': [d_lo, d_hi]},
    'xgb21_sens_at_spec81': round(sens_at_spec(yte_arr, p_xgb21_te, 0.81), 4)}

# ============ E. subgroup without diagnosed diabetes ============
mask_nodx = (test['Diabetes_012'] != 2).values
y_sub = test['target'].values[mask_nodx]
p21_sub = p_xgb21_te[mask_nodx]
m9 = xgb().fit(train[FEATS9], train['target'])
p9_sub = m9.predict_proba(test[FEATS9])[:, 1][mask_nodx]

def auc_ci(y, p, n_boot=1000, seed=0):
    rng = np.random.default_rng(seed); y = np.asarray(y); p = np.asarray(p); aucs = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(y), len(y))
        if len(np.unique(y[idx])) < 2:
            continue
        aucs.append(roc_auc_score(y[idx], p[idx]))
    return round(float(np.percentile(aucs, 2.5)), 4), round(float(np.percentile(aucs, 97.5)), 4)

sub = {'n': int(mask_nodx.sum()), 'n_pos': int(y_sub.sum()),
       'prevalence_pct': round(100 * y_sub.mean(), 2)}
for nm, sc in [('xgb21', p21_sub), ('xgb9', p9_sub),
               ('cdc_score', s_cdc[mask_nodx]), ('simple_score', s_smp[mask_nodx])]:
    lo, hi = auc_ci(y_sub, sc)
    sub[nm] = {'auc': round(float(roc_auc_score(y_sub, sc)), 4), 'ci95': [lo, hi]}
res['subgroup_no_diagnosed_diabetes'] = sub

# ============ F. multi-seed stability ============
dedup = raw.drop_duplicates().reset_index(drop=True)
ms = []
for sd in [0, 1, 2, 3, 42]:
    tr, tmp = train_test_split(dedup, test_size=0.30, stratify=dedup['target'], random_state=sd)
    va, te = train_test_split(tmp, test_size=0.50, stratify=tmp['target'], random_state=sd)
    a21 = roc_auc_score(te['target'], xgb(sd).fit(tr[FEATS], tr['target']).predict_proba(te[FEATS])[:, 1])
    a09 = roc_auc_score(te['target'], xgb(sd).fit(tr[FEATS9], tr['target']).predict_proba(te[FEATS9])[:, 1])
    ms.append({'seed': sd, 'xgb21_test_auc': round(float(a21), 4), 'xgb9_test_auc': round(float(a09), 4)})
res['multiseed'] = {
    'runs': ms,
    'xgb21_mean': round(float(np.mean([r['xgb21_test_auc'] for r in ms])), 4),
    'xgb21_sd': round(float(np.std([r['xgb21_test_auc'] for r in ms], ddof=1)), 4),
    'xgb9_mean': round(float(np.mean([r['xgb9_test_auc'] for r in ms])), 4),
    'xgb9_sd': round(float(np.std([r['xgb9_test_auc'] for r in ms], ddof=1)), 4)}

# ============ G. decision curve, extended grid ============
def net_benefit(y, p, t):
    yp = (np.asarray(p) >= t).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, yp).ravel()
    n = len(y)
    return float(tp/n - (fp/n) * (t / (1 - t)))

ths = np.round(np.arange(0.02, 0.601, 0.01), 2)
prev = float(yte.mean())
res['dca_extended'] = {
    'thresholds': ths.tolist(),
    'model_nb': [round(net_benefit(yte, p_xgb21_te, t), 5) for t in ths],
    'treat_all_nb': [round(prev - (1 - prev) * t / (1 - t), 5) for t in ths]}

with open(f'{OUT}/rev2_analyses.json', 'w') as f:
    json.dump(res, f, indent=1)
print('written:', f'{OUT}/rev2_analyses.json')
print('twin AUC (S2):', res['s2_twin_breakdown']['auc_twin_rows'],
      'vs non-twin:', res['s2_twin_breakdown']['auc_nontwin_rows'])
print('clean core:', {k: v['auc_cleancore'] for k, v in variants.items()})
print('multiseed:', res['multiseed']['xgb21_mean'], '+/-', res['multiseed']['xgb21_sd'])
