"""Stage D: final models, train/val/test evaluation, ROC/PR/calibration curves, confusion matrices."""
import pandas as pd, numpy as np, json, time
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from sklearn.metrics import (roc_auc_score, average_precision_score, accuracy_score, balanced_accuracy_score,
                             precision_score, recall_score, f1_score, confusion_matrix, brier_score_loss,
                             roc_curve, precision_recall_curve)
from sklearn.calibration import calibration_curve

SEED = 42
OUT = 'results'
train = pd.read_csv(f'{OUT}/train.csv'); val = pd.read_csv(f'{OUT}/val.csv'); test = pd.read_csv(f'{OUT}/test.csv')
FEATS = ['HighBP','HighChol','CholCheck','BMI','Smoker','Stroke','HeartDiseaseorAttack','PhysActivity',
         'Fruits','Veggies','HvyAlcoholConsump','AnyHealthcare','NoDocbcCost','GenHlth','MentHlth',
         'PhysHlth','DiffWalk','Sex','Age','Education','Income']
def g(d): return d[FEATS], d['target']
Xtr, ytr = g(train); Xva, yva = g(val); Xte, yte = g(test)

def make(mdl):
    if mdl=='LR':   return make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000, C=0.01, random_state=SEED))
    if mdl=='RF':   return RandomForestClassifier(n_estimators=300, max_depth=14, min_samples_leaf=10, n_jobs=-1, random_state=SEED)
    if mdl=='XGB':  return XGBClassifier(n_estimators=200, max_depth=6, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8, eval_metric='logloss', random_state=SEED, n_jobs=-1, tree_method='hist')
    if mdl=='LGBM': return LGBMClassifier(n_estimators=400, num_leaves=15, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8, random_state=SEED, n_jobs=-1, verbose=-1)

def best_f1_threshold(y, p):
    ths = np.linspace(0.05, 0.95, 181)
    f1s = [f1_score(y, (p>=t).astype(int), zero_division=0) for t in ths]
    return float(ths[int(np.argmax(f1s))])

def ece(y, p, bins=10):
    edges = np.linspace(0,1,bins+1); e=0
    for i in range(bins):
        m = (p>edges[i])&(p<=edges[i+1]) if i>0 else (p>=edges[0])&(p<=edges[1])
        if m.sum()>0: e += m.mean()*abs(y[m].mean()-p[m].mean())
    return float(e)

def ev(y, p, thr):
    yp=(p>=thr).astype(int); tn,fp,fn,tp=confusion_matrix(y,yp).ravel()
    return {'accuracy':round(float(accuracy_score(y,yp)),4),'balanced_acc':round(float(balanced_accuracy_score(y,yp)),4),
            'precision_pos':round(float(precision_score(y,yp,zero_division=0)),4),'recall_pos':round(float(recall_score(y,yp)),4),
            'specificity':round(float(tn/(tn+fp)),4),'f1_pos':round(float(f1_score(y,yp)),4),
            'f1_macro':round(float(f1_score(y,yp,average='macro')),4),
            'roc_auc':round(float(roc_auc_score(y,p)),4),'pr_auc':round(float(average_precision_score(y,p)),4),
            'brier':round(float(brier_score_loss(y,p)),4),'ece10':round(ece(y,p),4)}

res={'models':{}}
curves={}; test_probs={}
for mdl in ['LR','RF','XGB','LGBM']:
    t0=time.time(); m=make(mdl).fit(Xtr,ytr); fit_s=time.time()-t0
    ptr=m.predict_proba(Xtr)[:,1]; pva=m.predict_proba(Xva)[:,1]; pte=m.predict_proba(Xte)[:,1]
    thr=best_f1_threshold(yva,pva)
    res['models'][mdl]={'fit_s':round(fit_s,1),'threshold_tuned_on_val':round(thr,3),
        'train':ev(ytr,ptr,0.5),'val_default':ev(yva,pva,0.5),'val_tuned':ev(yva,pva,thr),
        'test_default':ev(yte,pte,0.5),'test_tuned':ev(yte,pte,thr)}
    fpr,tpr,_=roc_curve(yte,pte); pre,rec,_=precision_recall_curve(yte,pte)
    curves[f'{mdl}_roc']=(fpr,tpr); curves[f'{mdl}_pr']=(rec,pre)
    test_probs[mdl]=pte
    # calibration curve on test
    frac_pos, mean_p = calibration_curve(yte, pte, n_bins=10, strategy='uniform')
    curves[f'{mdl}_cal']=(mean_p, frac_pos)
    if mdl=='XGB':
        res['xgb_confusion_test_tuned']={'matrix':confusion_matrix(yte,(pte>=thr).astype(int)).tolist(),'threshold':round(thr,3)}
        # sensitivity at 80% specificity on test
        fprx,tprx,thx=roc_curve(yte,pte); i=np.argmin(np.abs((1-fprx)-0.80))
        res['xgb_sens_at_spec80_test']={'sens':round(float(tprx[i]),3),'thr':round(float(thx[i]),3)}

best_auc = {k: v['test_tuned']['roc_auc'] for k,v in res['models'].items()}
res['best_by_test_auc'] = max(best_auc, key=best_auc.get)
with open(f'{OUT}/stageD.json','w') as f: json.dump(res,f,indent=1)
np.savez_compressed(f'{OUT}/stageD_curves.npz', ytest=yte.values,
    **{f'{k}__{i}': v[i] for k,v in curves.items() for i in range(len(v))},
    **{f'probs_{k}': v for k,v in test_probs.items()})
print(json.dumps(res, indent=1))
print('DONE STAGE D')
