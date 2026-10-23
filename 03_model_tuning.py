"""Stage C: hyperparameter tuning on validation for LR, RF, XGB, LGBM (base training, threshold-free AUC selection)."""
import pandas as pd, numpy as np, json, time, itertools
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from sklearn.metrics import roc_auc_score, average_precision_score

SEED = 42
OUT = 'results'
train = pd.read_csv(f'{OUT}/train.csv'); val = pd.read_csv(f'{OUT}/val.csv')
FEATS = ['HighBP','HighChol','CholCheck','BMI','Smoker','Stroke','HeartDiseaseorAttack','PhysActivity',
         'Fruits','Veggies','HvyAlcoholConsump','AnyHealthcare','NoDocbcCost','GenHlth','MentHlth',
         'PhysHlth','DiffWalk','Sex','Age','Education','Income']
Xtr, ytr = train[FEATS], train['target']
Xva, yva = val[FEATS], val['target']

grid_results = []

def log_res(model, params, fit_s, auc, ap):
    grid_results.append({'model': model, **params, 'fit_s': round(fit_s,1),
                         'val_roc_auc': round(auc,4), 'val_pr_auc': round(ap,4)})

# LR
for C in [0.01, 0.1, 1, 10]:
    t0=time.time(); m = make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000, C=C, random_state=SEED)).fit(Xtr, ytr); dt=time.time()-t0
    p = m.predict_proba(Xva)[:,1]; log_res('LR', {'C': C}, dt, roc_auc_score(yva,p), average_precision_score(yva,p))

# RF
for md, msl in itertools.product([10, 14, 18, None], [2, 5, 10]):
    t0=time.time(); m = RandomForestClassifier(n_estimators=300, max_depth=md, min_samples_leaf=msl, n_jobs=-1, random_state=SEED).fit(Xtr, ytr); dt=time.time()-t0
    p = m.predict_proba(Xva)[:,1]; log_res('RF', {'max_depth': str(md), 'min_samples_leaf': msl}, dt, roc_auc_score(yva,p), average_precision_score(yva,p))

# XGB
for ne, md, lr in itertools.product([200, 400], [4, 6], [0.05, 0.1]):
    t0=time.time(); m = XGBClassifier(n_estimators=ne, max_depth=md, learning_rate=lr, subsample=0.8, colsample_bytree=0.8,
                                      eval_metric='logloss', random_state=SEED, n_jobs=-1, tree_method='hist').fit(Xtr, ytr); dt=time.time()-t0
    p = m.predict_proba(Xva)[:,1]; log_res('XGB', {'n_estimators': ne, 'max_depth': md, 'learning_rate': lr}, dt, roc_auc_score(yva,p), average_precision_score(yva,p))

# LGBM
for ne, nl, lr in itertools.product([200, 400], [15, 31], [0.05, 0.1]):
    t0=time.time(); m = LGBMClassifier(n_estimators=ne, num_leaves=nl, learning_rate=lr, subsample=0.8, colsample_bytree=0.8,
                                       random_state=SEED, n_jobs=-1, verbose=-1).fit(Xtr, ytr); dt=time.time()-t0
    p = m.predict_proba(Xva)[:,1]; log_res('LGBM', {'n_estimators': ne, 'num_leaves': nl, 'learning_rate': lr}, dt, roc_auc_score(yva,p), average_precision_score(yva,p))

best = {}
for mdl in ['LR','RF','XGB','LGBM']:
    sub = [r for r in grid_results if r['model']==mdl]
    b = max(sub, key=lambda r: r['val_roc_auc'])
    best[mdl] = b

with open(f'{OUT}/stageC.json','w') as f:
    json.dump({'grid': grid_results, 'best': best}, f, indent=1)
for mdl, b in best.items(): print(mdl, '->', b)
print('DONE STAGE C')
