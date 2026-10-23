"""Paired DeLong tests and decision curve analysis (Sections 3.8 / 4.5 / 4.11; Figure 10)."""
import pandas as pd, numpy as np, json, os
from scipy import stats as sps
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from sklearn.metrics import confusion_matrix, roc_auc_score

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

def cdc_age_pts(a): return 0 if a <= 4 else (1 if a <= 6 else (2 if a <= 8 else 3))
def bmi_pts(b):     return 0 if b < 25 else (1 if b < 30 else (2 if b < 40 else 3))
def cdc_score(df):
    return (df['Age'].map(cdc_age_pts) + df['Sex'] + df['HighBP'] +
            (1 - df['PhysActivity']) + df['BMI'].map(bmi_pts)).astype(int)
def simple_score(df):
    return (df['Age'].map(cdc_age_pts) + df['BMI'].map(bmi_pts) + df['HighBP']).astype(int)

train = pd.read_csv(f"{OUT}/train.csv"); val = pd.read_csv(f"{OUT}/val.csv"); test = pd.read_csv(f"{OUT}/test.csv")
Xtr, ytr = train[FEATS], train["target"]
Xte, yte = test[FEATS], test["target"]
ef = json.load(open(f"{OUT}/stageEF.json"))
consensus = ef["importance"]["consensus_order"]
feats9 = consensus[:9]

# --- refit final models (reproducibility; matches stageD) ---
m_xgb = xgb().fit(Xtr, ytr)
m_lgbm = LGBMClassifier(n_estimators=400, num_leaves=15, learning_rate=0.05, subsample=0.8,
                       colsample_bytree=0.8, random_state=SEED, n_jobs=-1, verbose=-1).fit(Xtr, ytr)
m_lr = make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000, C=0.01, random_state=SEED)).fit(Xtr, ytr)
m_xgb9 = xgb().fit(Xtr[feats9], ytr)
p_xgb = m_xgb.predict_proba(Xte)[:,1]; p_lgbm = m_lgbm.predict_proba(Xte)[:,1]
p_lr = m_lr.predict_proba(Xte)[:,1]; p_xgb9 = m_xgb9.predict_proba(Xte[feats9])[:,1]
s_cdc = cdc_score(test).astype(float).values
s_smp = simple_score(test).astype(float).values

# --- DeLong (midrank U-statistic method) ---
def compute_midrank(x):
    J = np.argsort(x); Z = x[J]; N = len(x); T = np.zeros(N, dtype=float)
    i = 0
    while i < N:
        j = i
        while j < N and Z[j] == Z[i]: j += 1
        T[i:j] = 0.5*(i+j-1); i = j
    T2 = np.empty(N, dtype=float); T2[J] = T + 1
    return T2

def delong_stats(y, p1, p2):
    y = np.asarray(y); p1 = np.asarray(p1, dtype=float); p2 = np.asarray(p2, dtype=float)
    pos = (y == 1)
    n1 = int(pos.sum()); n0 = len(y) - n1
    def comps(p):
        mid_all = compute_midrank(p)
        mid_pos = compute_midrank(p[pos])
        mid_neg = compute_midrank(p[~pos])
        auc = (mid_all[pos].sum() - n1*(n1+1)/2.0)/(n1*n0)
        S10 = mid_all[pos] - mid_pos
        S01 = mid_all[~pos] - mid_neg
        return auc, S10/n0 - auc, S01/n1 - auc
    a1, V10_1, V01_1 = comps(p1)
    a2, V10_2, V01_2 = comps(p2)
    var1 = (float(V10_1 @ V10_1)/(n1-1))/n1 + (float(V01_1 @ V01_1)/(n0-1))/n0
    var2 = (float(V10_2 @ V10_2)/(n1-1))/n1 + (float(V01_2 @ V01_2)/(n0-1))/n0
    cov  = (float(V10_1 @ V10_2)/(n1-1))/n1 + (float(V01_1 @ V01_2)/(n0-1))/n0
    return a1, a2, var1, var2, cov

def delong_test(p1, p2, label):
    a1, a2, var1, var2, cov = delong_stats(yte, p1, p2)
    se = float(np.sqrt(var1 + var2 - 2*cov))
    z = (a1 - a2)/se if se > 0 else 0.0
    p = 2*sps.norm.sf(abs(z))
    return {'pair': label, 'auc1': round(float(a1),4), 'auc2': round(float(a2),4),
            'diff': round(float(a1-a2),4), 'se': round(se,5), 'z': round(float(z),3),
            'p_value': round(float(p),4),
            'diff_95ci': [round(float(a1-a2-1.96*se),4), round(float(a1-a2+1.96*se),4)]}

delong_results = [
    delong_test(p_xgb, p_lgbm, 'XGB-21 vs LGBM'),
    delong_test(p_xgb, p_lr,   'XGB-21 vs LR'),
    delong_test(p_xgb, p_xgb9, 'XGB-21 vs XGB-9'),
    delong_test(p_xgb, s_cdc,  'XGB-21 vs adapted CDC/ADA score'),
    delong_test(p_xgb, s_smp,  'XGB-21 vs simple score')]

# --- decision curve analysis ---
yv = np.asarray(yte)
def net_benefit(p, t):
    yp = (np.asarray(p) >= t).astype(int)
    tn, fp, fn, tp = confusion_matrix(yv, yp).ravel()
    n = len(yv)
    return float(tp/n - (fp/n)*(t/(1-t)))
prev = float(yv.mean())
dca_at = {}
for t in [0.10, 0.15, 0.20, 0.25, 0.30, 0.40]:
    dca_at[str(t)] = {'model': round(net_benefit(p_xgb, t),5),
                      'treat_all': round(prev - (1-prev)*t/(1-t),5), 'treat_none': 0.0}
ths_grid = np.round(np.arange(0.05, 0.601, 0.01), 2)
dca_curve = {'thresholds': ths_grid.tolist(),
             'model_nb': [round(net_benefit(p_xgb, t),5) for t in ths_grid],
             'treat_all_nb': [round(prev - (1-prev)*t/(1-t),5) for t in ths_grid]}
nb025 = round(net_benefit(p_xgb, 0.25),5)

with open(f"{OUT}/delong_dca.json", "w") as f:
    json.dump({'delong': delong_results,
               'dca': {'curve': dca_curve, 'at_thresholds': dca_at, 'nb_at_0.25': nb025}}, f, indent=1)
print(json.dumps(delong_results, indent=1))
print('DCA NB@0.25:', nb025)
