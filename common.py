import json, numpy as np, pandas as pd
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss, f1_score
SEED = 42
RAW = 'data/diabetes_012_health_indicators_brfss2015.csv'
F = ['HighBP','HighChol','CholCheck','BMI','Smoker','Stroke','HeartDiseaseorAttack','PhysActivity','Fruits','Veggies',
     'HvyAlcoholConsump','AnyHealthcare','NoDocbcCost','GenHlth','MentHlth','PhysHlth','DiffWalk','Sex','Age','Education','Income']
def load():
    d = pd.read_csv(RAW).astype('float32'); d['y'] = (d.Diabetes_012 > 0).astype(int)
    d['g'] = d.groupby(F, sort=False).ngroup(); return d
def grouped_split(d, seed=SEED):
    """70/15/15 split in which all respondents sharing a 21-item profile stay together."""
    u = np.random.default_rng(seed).random(d.g.max() + 1)[d.g.values]
    return d[u < .70], d[(u >= .70) & (u < .85)], d[u >= .85]
def xgb(seed=SEED, **k):
    return XGBClassifier(**{**dict(n_estimators=200, max_depth=6, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8,
        eval_metric='logloss', random_state=seed, n_jobs=4, tree_method='hist'), **k})
def lgbm(**k): return LGBMClassifier(**{**dict(n_estimators=400, num_leaves=15, learning_rate=0.05, subsample=0.8,
        colsample_bytree=0.8, random_state=SEED, n_jobs=4, verbose=-1), **k})
def rf(**k): return RandomForestClassifier(**{**dict(n_estimators=300, max_depth=14, min_samples_leaf=10, n_jobs=4, random_state=SEED), **k})
def lr(C=.01): return make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000, C=C))
def f1_thr(y, p):
    g = np.linspace(.05, .95, 181); return float(g[np.argmax([f1_score(y, p >= t) for t in g])])
def ece(y, p, b=10):
    i = np.clip(np.ceil(np.asarray(p)*b).astype(int)-1, 0, b-1); y = np.asarray(y)
    return float(sum((i == k).mean()*abs(y[i == k].mean()-p[i == k].mean()) for k in range(b) if (i == k).any()))
def cal(y, p):
    l = np.log(np.clip(p,1e-6,1-1e-6)/(1-np.clip(p,1e-6,1-1e-6))).reshape(-1,1)
    m = LogisticRegression(C=1e6, max_iter=1000).fit(l, y); return float(m.coef_[0][0]), float(m.intercept_[0])
def ops(y, z):
    y = np.asarray(y); z = np.asarray(z).astype(bool); tp=(z&(y==1)).sum(); fp=(z&(y==0)).sum(); P=(y==1).sum(); N=(y==0).sum()
    return dict(sens=float(tp/P), spec=float(1-fp/N), ppv=float(tp/max(tp+fp,1)), flag=float(z.mean()), tp=int(tp), fp=int(fp), fn=int(P-tp), tn=int(N-fp))
def nb(y, z, t):
    o = ops(y, z); n = len(y); return o['tp']/n - o['fp']/n*t/(1-t)
def midrank_auc_parts(y, p):
    from scipy.stats import rankdata
    y = np.asarray(y); p = np.asarray(p, float); a, b = p[y==1], p[y==0]; r = rankdata(p)
    v10 = (r[y==1]-rankdata(a))/len(b); v01 = 1-(r[y==0]-rankdata(b))/len(a); return v10.mean(), v10, v01
def delong(y, p, q):
    a, x, u = midrank_auc_parts(y, p); b, w, v = midrank_auc_parts(y, q); d = x-w; e = u-v
    se = np.sqrt(d.var(ddof=1)/len(d) + e.var(ddof=1)/len(e)); from scipy.stats import norm
    return dict(auc1=a, auc2=b, diff=a-b, lo=a-b-1.96*se, hi=a-b+1.96*se, z=(a-b)/se, p=float(2*norm.sf(abs((a-b)/se))))
def auc_ci(y, p):
    a, x, u = midrank_auc_parts(y, p); se = np.sqrt(x.var(ddof=1)/len(x)+u.var(ddof=1)/len(u)); return [a, a-1.96*se, a+1.96*se]
def dump(o, f): json.dump(o, open(f'results/{f}.json','w'), indent=1, default=float)
