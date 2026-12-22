"""Reference screeners on the S1 test set (Section 3.11 / 4.11; Table 10):
adapted CDC/ADA prediabetes risk test (5 of 7 items) and a simple
age + BMI-category + high-blood-pressure score."""
import pandas as pd, numpy as np, json, os
from sklearn.metrics import roc_auc_score, f1_score, confusion_matrix

SEED = 42
OUT = 'results'
os.makedirs(OUT, exist_ok=True)
train = pd.read_csv(f'{OUT}/train.csv'); val = pd.read_csv(f'{OUT}/val.csv'); test = pd.read_csv(f'{OUT}/test.csv')
yva, yte = val['target'].values, test['target'].values

def cdc_age_pts(a): return 0 if a <= 4 else (1 if a <= 6 else (2 if a <= 8 else 3))
def bmi_pts(b):     return 0 if b < 25 else (1 if b < 30 else (2 if b < 40 else 3))
def cdc_score(df):
    return (df['Age'].map(cdc_age_pts) + df['Sex'] + df['HighBP'] +
            (1 - df['PhysActivity']) + df['BMI'].map(bmi_pts)).astype(int)
def simple_score(df):
    return (df['Age'].map(cdc_age_pts) + df['BMI'].map(bmi_pts) + df['HighBP']).astype(int)

s_cdc_te = cdc_score(test).values; s_cdc_va = cdc_score(val).values
s_smp_te = simple_score(test).values; s_smp_va = simple_score(val).values
ths = np.linspace(0.05, 0.95, 181)
thr_smp = float(ths[int(np.argmax([f1_score(yva, (s_smp_va/7.0 >= t).astype(int), zero_division=0) for t in ths]))])

cdc_flag = (s_cdc_te >= 5).astype(int)
tn, fp, fn, tp = confusion_matrix(yte, cdc_flag).ravel()
def spec_match_cut(yva, sva, target_spec=0.81):
    cuts = np.arange(0, 10.5, 0.5); best = None
    for c in cuts:
        yp = (sva >= c).astype(int)
        t_, f_, n_, p_ = confusion_matrix(yva, yp).ravel()
        spec = t_/(t_+f_)
        if best is None or abs(spec-target_spec) < abs(best[1]-target_spec):
            best = (float(c), spec)
    return best
out = {'cdc_adapted': {
    'items': 'age (0-3), male (1), high BP (1), physically inactive (1), BMI category (0-3); 5 of 7 official items',
    'max_score': 9, 'official_threshold': 5,
    'score_auc': round(float(roc_auc_score(yte, s_cdc_te)), 4),
    'threshold': 5, 'sens': round(float(tp/(tp+fn)), 4), 'spec': round(float(tn/(tn+fp)), 4),
    'ppv': round(float(tp/(tp+fp)), 4), 'accuracy': round(float((cdc_flag == yte).mean()), 4),
    'flag_rate': round(float(cdc_flag.mean()), 4), 'f1': round(float(f1_score(yte, cdc_flag, zero_division=0)), 4),
    'tp': int(tp), 'fp': int(fp), 'fn': int(fn), 'tn': int(tn)},
  'simple_score': {
    'items': 'age points (0-3) + BMI category points (0-3) + high BP (0-1), max 7',
    'score_auc': round(float(roc_auc_score(yte, s_smp_te)), 4),
    'threshold': round(thr_smp*7, 2)}}
# simple score at its F1-optimal cut
yp = (s_smp_te >= thr_smp*7).astype(int)
tn2, fp2, fn2, tp2 = confusion_matrix(yte, yp).ravel()
out['simple_score'].update({
    'sens': round(float(tp2/(tp2+fn2)), 4), 'spec': round(float(tn2/(tn2+fp2)), 4),
    'ppv': round(float(tp2/(tp2+fp2)), 4), 'flag_rate': round(float(yp.mean()), 4),
    'f1': round(float(f1_score(yte, yp, zero_division=0)), 4)})
# specificity-matched (nearest achievable) operating points
for name, fn_, maxs in [('cdc_adapted', cdc_score, 9), ('simple_score', simple_score, 7)]:
    sva = fn_(val).values; ste = fn_(test).values
    cut, spec_val = spec_match_cut(yva, sva)
    ypm = (ste >= cut).astype(int)
    t_, f_, n_, p_ = confusion_matrix(yte, ypm).ravel()
    out[name]['spec81_cut'] = cut
    out[name]['spec81_test'] = {'sens': round(float(p_/(p_+n_)), 4), 'spec': round(float(t_/(t_+f_)), 4),
                                'ppv': round(float(p_/(p_+f_)), 4), 'flag_rate': round(float(ypm.mean()), 4),
                                'f1': round(float(f1_score(yte, ypm, zero_division=0)), 4)}
with open(f'{OUT}/reference_screeners.json', 'w') as f:
    json.dump(out, f, indent=1)
print(json.dumps(out, indent=1))
