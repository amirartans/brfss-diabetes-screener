"""Stage E+F: feature importance, nested-subset questionnaire reduction, latency, personas."""
import pandas as pd, numpy as np, json, time, pickle, os
from sklearn.inspection import permutation_importance
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from sklearn.metrics import (roc_auc_score, average_precision_score, f1_score, roc_curve,
                             precision_score, recall_score, confusion_matrix, balanced_accuracy_score,
                             accuracy_score, brier_score_loss)

SEED = 42
OUT = 'results'
train = pd.read_csv(f'{OUT}/train.csv'); val = pd.read_csv(f'{OUT}/val.csv'); test = pd.read_csv(f'{OUT}/test.csv')
FEATS = ['HighBP','HighChol','CholCheck','BMI','Smoker','Stroke','HeartDiseaseorAttack','PhysActivity',
         'Fruits','Veggies','HvyAlcoholConsump','AnyHealthcare','NoDocbcCost','GenHlth','MentHlth',
         'PhysHlth','DiffWalk','Sex','Age','Education','Income']
Xtr, ytr = train[FEATS], train['target']
Xva, yva = val[FEATS], val['target']
Xte, yte = test[FEATS], test['target']

def xgb(): return XGBClassifier(n_estimators=200, max_depth=6, learning_rate=0.05, subsample=0.8,
                                colsample_bytree=0.8, eval_metric='logloss', random_state=SEED, n_jobs=-1, tree_method='hist')
def rf():  return RandomForestClassifier(n_estimators=300, max_depth=14, min_samples_leaf=10, n_jobs=-1, random_state=SEED)

# ---------- E: importances ----------
m_xgb = xgb().fit(Xtr, ytr)
m_rf = rf().fit(Xtr, ytr)
m_lr = make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000, C=0.01, random_state=SEED)).fit(Xtr, ytr)

pi = permutation_importance(m_xgb, Xva, yva, scoring='roc_auc', n_repeats=5, random_state=SEED, n_jobs=-1)
perm_auc_drop = {f: float(v) for f, v in zip(FEATS, pi.importances_mean)}
xgb_gain = {f: float(v) for f, v in zip(FEATS, m_xgb.feature_importances_)}
rf_imp = {f: float(v) for f, v in zip(FEATS, m_rf.feature_importances_)}
lr_coef = {f: float(abs(v)) for f, v in zip(FEATS, m_lr.named_steps['logisticregression'].coef_[0])}

def ranks(d): s = sorted(d, key=d.get, reverse=True); return {f: i+1 for i, f in enumerate(s)}
consensus = {f: float(np.mean([ranks(perm_auc_drop)[f], ranks(xgb_gain)[f], ranks(rf_imp)[f], ranks(lr_coef)[f]])) for f in FEATS}
consensus_order = sorted(consensus, key=consensus.get)
res_imp = {'perm_auc_drop': {k: round(v,5) for k,v in perm_auc_drop.items()},
           'xgb_gain': {k: round(v,5) for k,v in xgb_gain.items()},
           'rf_impurity': {k: round(v,5) for k,v in rf_imp.items()},
           'lr_abscoef': {k: round(v,4) for k,v in lr_coef.items()},
           'consensus_rank': {k: round(v,1) for k,v in consensus.items()},
           'consensus_order': consensus_order}

# ---------- F1: nested subsets by consensus order ----------
def best_f1_threshold(y, p):
    ths = np.linspace(0.05, 0.95, 181)
    return float(ths[int(np.argmax([f1_score(y, (p>=t).astype(int), zero_division=0) for t in ths]))])

subset_curve = []
full_auc = None
for k in range(1, 22):
    feats = consensus_order[:k]
    m = xgb().fit(Xtr[feats], ytr)
    pva = m.predict_proba(Xva[feats])[:,1]
    auc = roc_auc_score(yva, pva); ap = average_precision_score(yva, pva)
    thr = best_f1_threshold(yva, pva); f1t = f1_score(yva, (pva>=thr).astype(int), zero_division=0)
    subset_curve.append({'k': k, 'features': feats, 'val_roc_auc': round(float(auc),4),
                         'val_pr_auc': round(float(ap),4), 'val_f1_tuned': round(float(f1t),4)})
    if k == 21: full_auc = float(auc)
    print(f'k={k:2d} AUC={auc:.4f} F1={f1t:.4f} last_added={consensus_order[k-1]}')

# tolerance-based k*: smallest k with AUC >= full_auc - 0.005
k_star = next(c['k'] for c in subset_curve if c['val_roc_auc'] >= full_auc - 0.005)
# knee (max distance to chord)
ks = np.array([c['k'] for c in subset_curve]); aucs = np.array([c['val_roc_auc'] for c in subset_curve])
chord = aucs[0] + (aucs[-1]-aucs[0])*(ks-1)/20
knee = int(ks[np.argmax(aucs - chord)])

# ---------- F2: short model (k*) test evaluation ----------
feats_short = consensus_order[:k_star]
m_short = xgb().fit(Xtr[feats_short], ytr)
pva_s = m_short.predict_proba(Xva[feats_short])[:,1]
thr_s = best_f1_threshold(yva, pva_s)
pte_s = m_short.predict_proba(Xte[feats_short])[:,1]
def ev(y, p, thr):
    yp=(p>=thr).astype(int); tn,fp,fn,tp=confusion_matrix(y,yp).ravel()
    return {'accuracy':round(float(accuracy_score(y,yp)),4),'balanced_acc':round(float(balanced_accuracy_score(y,yp)),4),
            'precision_pos':round(float(precision_score(y,yp,zero_division=0)),4),'recall_pos':round(float(recall_score(y,yp)),4),
            'specificity':round(float(tn/(tn+fp)),4),'f1_pos':round(float(f1_score(y,yp)),4),
            'roc_auc':round(float(roc_auc_score(y,p)),4),'pr_auc':round(float(average_precision_score(y,p)),4),
            'brier':round(float(brier_score_loss(y,p)),4)}
short_res = {'k_star': k_star, 'features': feats_short, 'threshold': round(thr_s,3),
             'val': ev(yva, pva_s, thr_s), 'test': ev(yte, pte_s, thr_s)}

# also test-eval the 15-feature tolerance set from backward elimination view (consensus top-15) for tier comparison
feats15 = consensus_order[:15]
m15 = xgb().fit(Xtr[feats15], ytr); pva15 = m15.predict_proba(Xva[feats15])[:,1]
thr15 = best_f1_threshold(yva, pva15); pte15 = m15.predict_proba(Xte[feats15])[:,1]
tier15 = {'features': feats15, 'threshold': round(thr15,3), 'val': ev(yva, pva15, thr15), 'test': ev(yte, pte15, thr15)}

# ---------- F3: latency & footprint ----------
lat = []
def bench(name, model, X):
    row = np.asarray(X.iloc[:1])
    model.predict_proba(row)  # warm-up
    ts = []
    for _ in range(500):
        t0=time.perf_counter(); model.predict_proba(row); ts.append(time.perf_counter()-t0)
    ts = np.array(ts)*1000
    t0=time.perf_counter(); model.predict_proba(X); batch_s = time.perf_counter()-t0
    size = len(pickle.dumps(model))/1e6
    n_trees = getattr(model, 'n_estimators', 0) or (model.n_estimators if hasattr(model,'n_estimators') else 0)
    lat.append({'model': name, 'n_features': X.shape[1],
                'single_ms_p50': round(float(np.percentile(ts,50)),3), 'single_ms_p95': round(float(np.percentile(ts,95)),3),
                'single_ms_p99': round(float(np.percentile(ts,99)),3),
                'batch_10k_rows_s': round(float(batch_s),3), 'batch_us_per_row': round(1e6*batch_s/len(X),1),
                'serialized_mb': round(size,2), 'n_trees': int(n_trees)})

m_lgbm = LGBMClassifier(n_estimators=400, num_leaves=15, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8, random_state=SEED, n_jobs=1, verbose=-1).fit(Xtr, ytr)
lat_rf = rf().fit(Xtr, ytr)
bench('LR (21f)', m_lr, Xva); bench('RF (21f)', lat_rf, Xva); bench('XGB (21f)', m_xgb, Xva)
bench('LGBM (21f)', m_lgbm, Xva); bench(f'XGB short ({k_star}f)', m_short, Xva[feats_short])

# ---------- F4: personas ----------
PERSONAS = {
 'P1 (M29, active, normal BMI)':        [0,0,1,23,0,0,0,1,1,1,0,1,0,1,0,0,0,1,2,6,7],
 'P2 (F52, obese, hypertensive)':       [1,1,1,32,0,0,0,0,0,1,0,1,0,3,0,2,0,0,7,4,5],
 'P3 (M38, active, overweight)':        [0,0,1,26,0,0,0,1,1,1,0,1,0,2,0,0,0,1,4,5,6],
 'P4 (M66, CHD history, HTN)':          [1,1,1,30,1,0,1,0,1,0,0,1,0,4,0,5,1,1,10,4,4],
 'P5 (F46, healthy lifestyle)':         [0,0,1,24,0,0,0,1,1,1,0,1,0,2,0,0,0,0,6,5,6],
 'P6 (F62, low income, poor health)':   [1,0,1,36,0,0,0,0,0,0,0,1,0,4,10,10,1,0,9,2,2]}
def risk_cat(p): return 'low' if p<0.10 else ('moderate' if p<0.25 else 'high')
personas_out = []
for name, v in PERSONAS.items():
    xf = pd.DataFrame([dict(zip(FEATS, v))])
    pf = float(m_xgb.predict_proba(xf[FEATS])[:,1][0])
    ps = float(m_short.predict_proba(xf[feats_short])[:,1][0])
    personas_out.append({'persona': name, 'full_model_risk_pct': round(100*pf,1), 'full_cat': risk_cat(pf),
                         'short_model_risk_pct': round(100*ps,1), 'short_cat': risk_cat(ps)})

out = {'importance': res_imp, 'subset_curve': subset_curve, 'full_val_auc': round(full_auc,4),
       'k_star': k_star, 'knee': knee, 'short_model': short_res, 'tier15': tier15,
       'latency': lat, 'personas': personas_out}
with open(f'{OUT}/stageEF.json','w') as f: json.dump(out, f, indent=1)
print('\nconsensus order:', consensus_order)
print('k* (tolerance 0.005):', k_star, ' knee:', knee)
print('short model:', short_res)
print('\nlatency:'); [print(l) for l in lat]
print('\npersonas:'); [print(p) for p in personas_out]
print('DONE STAGE EF')


# ---------- greedy backward elimination (stability check; Section 3.7 / 4.7) ----------
from sklearn.inspection import permutation_importance as _pi
def backward_elimination():
    feats = list(FEATS); removed = []; hist = []
    best = (list(FEATS), None, None)
    while len(feats) > 8:
        m = xgb().fit(Xtr[feats], ytr)
        pi = _pi(m, Xva[feats], yva, scoring='roc_auc', n_repeats=5, random_state=SEED, n_jobs=-1)
        imp = {f: float(v) for f, v in zip(feats, pi.importances_mean)}
        drop = min(imp, key=imp.get)
        trial = [f for f in feats if f != drop]
        m2 = xgb().fit(Xtr[trial], ytr)
        va = roc_auc_score(yva, m2.predict_proba(Xva[trial])[:,1])
        ta = roc_auc_score(yte, m2.predict_proba(Xte[trial])[:,1])
        if va < full_auc - 0.003:
            # a removal that drops validation AUC more than 0.003 below the
            # full model is reverted; the previous set is the final answer
            print(f'  trial removal of {drop:20s} -> {len(trial):2d} feats  val {va:.4f}  (below tolerance; reverted)')
            break
        feats = trial
        removed.append(drop)
        hist.append({'removed': drop, 'n_feats': len(feats), 'val_auc': round(float(va),4), 'test_auc': round(float(ta),4)})
        best = (list(feats), round(float(va),4), round(float(ta),4))
        print(f'  removed {drop:20s} -> {len(feats):2d} feats  val {va:.4f}  test {ta:.4f}')
        if len(feats) <= 10:
            break
    return removed, best[0], hist, best[1], best[2]
print('backward elimination:')
bw_removed, bw_kept, bw_hist, bw_val, bw_test = backward_elimination()
bw = {'removed': bw_removed, 'kept': bw_kept, 'history': bw_hist,
      'final_val_auc': bw_val, 'final_test_auc': bw_test}
with open(f'{OUT}/stageH_backward.json','w') as f:
    json.dump(bw, f, indent=1)
print('backward kept:', bw_kept)

# ---------- 5-item tier evaluation (Section 4.7; Table 7 row k=5) ----------
def best_f1_threshold_(y, p):
    ths = np.linspace(0.05, 0.95, 181)
    return float(ths[int(np.argmax([f1_score(y, (p>=t).astype(int), zero_division=0) for t in ths]))])
feats5 = consensus_order[:5]
m5 = xgb().fit(Xtr[feats5], ytr)
pva5 = m5.predict_proba(Xva[feats5])[:,1]
thr5 = best_f1_threshold_(yva, pva5)
pte5 = m5.predict_proba(Xte[feats5])[:,1]
import pickle as _pickle
k5 = {'features': feats5, 'threshold': round(thr5,3),
      'val': ev(yva, pva5, thr5), 'test': ev(yte, pte5, thr5),
      'size_mb': round(len(_pickle.dumps(m5))/1e6, 2)}
with open(f'{OUT}/stageG_k5.json','w') as f:
    json.dump(k5, f, indent=1)
print('k5 tier:', json.dumps(k5, indent=1))
