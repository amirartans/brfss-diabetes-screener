"""Stage B: class-imbalance strategy comparison (reference model: RF)."""
import pandas as pd, numpy as np, json, time
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from imblearn.over_sampling import SMOTE
from imblearn.under_sampling import RandomUnderSampler
from sklearn.metrics import (roc_auc_score, average_precision_score, accuracy_score, balanced_accuracy_score,
                             precision_score, recall_score, f1_score, confusion_matrix, brier_score_loss)
import json
brier = brier_score_loss

SEED = 42
OUT = 'results'
train = pd.read_csv(f'{OUT}/train.csv'); val = pd.read_csv(f'{OUT}/val.csv')
FEATS = ['HighBP','HighChol','CholCheck','BMI','Smoker','Stroke','HeartDiseaseorAttack','PhysActivity',
         'Fruits','Veggies','HvyAlcoholConsump','AnyHealthcare','NoDocbcCost','GenHlth','MentHlth',
         'PhysHlth','DiffWalk','Sex','Age','Education','Income']
Xtr, ytr = train[FEATS], train['target']
Xva, yva = val[FEATS], val['target']

RF_PARAMS = dict(n_estimators=300, max_depth=14, min_samples_leaf=5, n_jobs=-1, random_state=SEED)

def evaluate(y_true, p, thr=0.5, label=''):
    yp = (p >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, yp).ravel()
    # sensitivity at specificity=0.80 from ROC
    from sklearn.metrics import roc_curve
    fpr, tpr, th = roc_curve(y_true, p)
    idx = np.argmin(np.abs((1-fpr) - 0.80))
    sens_at_spec80 = float(tpr[idx]); thr_spec80 = float(th[idx])
    return {'strategy': label, 'threshold': round(float(thr),3),
            'accuracy': round(float(accuracy_score(y_true, yp)),4),
            'balanced_acc': round(float(balanced_accuracy_score(y_true, yp)),4),
            'precision_pos': round(float(precision_score(y_true, yp, zero_division=0)),4),
            'recall_pos': round(float(recall_score(y_true, yp)),4),
            'specificity': round(float(tn/(tn+fp)),4),
            'f1_pos': round(float(f1_score(y_true, yp)),4),
            'f1_macro': round(float(f1_score(y_true, yp, average='macro')),4),
            'roc_auc': round(float(roc_auc_score(y_true, p)),4),
            'pr_auc': round(float(average_precision_score(y_true, p)),4),
            'brier': round(float(brier_score_loss(y_true, p)),4),
            'sens_at_spec80': round(sens_at_spec80,4), 'thr_at_spec80': round(thr_spec80,3)}

def best_f1_threshold(y_true, p):
    from sklearn.metrics import f1_score as f1s
    ths = np.linspace(0.05, 0.95, 181)
    scores = [f1s(y_true, (p >= t).astype(int), zero_division=0) for t in ths]
    return float(ths[int(np.argmax(scores))])

results, probs_store = [], {}

t0=time.time(); rf_base = RandomForestClassifier(**RF_PARAMS).fit(Xtr, ytr); t_base=time.time()-t0
p_base = rf_base.predict_proba(Xva)[:,1]; probs_store['base']=p_base
results.append(evaluate(yva, p_base, 0.5, 'none (default t=0.5)'))

t0=time.time(); rf_w = RandomForestClassifier(**RF_PARAMS, class_weight='balanced').fit(Xtr, ytr); t_w=time.time()-t0
p_w = rf_w.predict_proba(Xva)[:,1]; probs_store['weight']=p_w
results.append(evaluate(yva, p_w, 0.5, 'class weighting'))

t0=time.time(); sm = SMOTE(random_state=SEED); Xs, ys = sm.fit_resample(Xtr, ytr); 
rf_s = RandomForestClassifier(**RF_PARAMS).fit(Xs, ys); t_sm=time.time()-t0
p_s = rf_s.predict_proba(Xva)[:,1]; probs_store['smote']=p_s
results.append(evaluate(yva, p_s, 0.5, 'SMOTE (train only)'))

t0=time.time(); ru = RandomUnderSampler(random_state=SEED); Xu, yu = ru.fit_resample(Xtr, ytr)
rf_u = RandomForestClassifier(**RF_PARAMS).fit(Xu, yu); t_ru=time.time()-t0
p_u = rf_u.predict_proba(Xva)[:,1]; probs_store['under']=p_u
results.append(evaluate(yva, p_u, 0.5, 'random undersampling'))

thr_b = best_f1_threshold(yva, p_base)
results.append(evaluate(yva, p_base, thr_b, f'threshold moving (t={thr_b:.2f})'))
thr_w = best_f1_threshold(yva, p_w)
results.append(evaluate(yva, p_w, thr_w, f'weighting + threshold (t={thr_w:.2f})'))

out = {'rf_params': RF_PARAMS, 'fit_times_s': {'base': round(t_base,1), 'weight': round(t_w,1),
       'smote_total': round(t_sm,1), 'under_total': round(t_ru,1)},
       'smote_train_shape': list(Xs.shape), 'rus_train_shape': list(Xu.shape),
       'train_shape': list(Xtr.shape), 'results': results}
with open(f'{OUT}/stageB.json','w') as f: json.dump(out, f, indent=1)
np.savez_compressed(f'{OUT}/stageB_probs.npz', yval=yva.values, **probs_store)
for r in results: print(r)
print('DONE STAGE B')


# ---------- post-hoc recalibration experiment (isotonic, 5-fold CV on validation) ----------
from sklearn.isotonic import IsotonicRegression
from sklearn.model_selection import KFold

def ece_bins(y, p, bins=10):
    edges = np.linspace(0,1,bins+1); e=0
    y = np.asarray(y); p = np.asarray(p)
    for i in range(bins):
        m = (p>edges[i])&(p<=edges[i+1]) if i>0 else (p>=edges[0])&(p<=edges[1])
        if m.sum()>0: e += m.mean()*abs(y[m].mean()-p[m].mean())
    return float(e)

def cv_isotonic(p, y, k=5):
    p_cal = np.zeros_like(np.asarray(p, dtype=float))
    kf = KFold(k, shuffle=True, random_state=SEED)
    for tr_i, te_i in kf.split(p):
        ir = IsotonicRegression(out_of_bounds='clip').fit(np.asarray(p)[tr_i], np.asarray(y)[tr_i])
        p_cal[te_i] = ir.predict(np.asarray(p)[te_i])
    return p_cal

recal_out = {}
for tag, p_va in [('unweighted', p_base), ('class weighting', p_w), ('SMOTE', p_s), ('random undersampling', p_u)]:
    pc = cv_isotonic(p_va, yva)
    recal_out[tag] = {
        'before': {'brier': round(float(brier(yva, p_va)),4), 'ece': round(ece_bins(yva,p_va),4)},
        'after_isotonic_cv': {'brier': round(float(brier(yva, pc)),4), 'ece': round(ece_bins(yva,pc),4)}}
with open(f'{OUT}/recalibration.json','w') as f:
    json.dump(recal_out, f, indent=1)
print(json.dumps(recal_out, indent=1))
print('RECALIBRATION DONE')
