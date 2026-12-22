"""Are exact duplicates in the BRFSS 2015 file leakage or chance collisions?

A. Purge test. Split the raw file at random, then train on (i) the full training
   part, (ii) the training part without any row whose profile occurs in the test
   part, (iii) a random removal of the same size. Score all on the same test part.
   Memorisation predicts that (ii) falls; a population effect predicts no change.
B. Same test for learners of increasing capacity.
C. Profile-grouped split that keeps every respondent.
D. Calibration on all respondents of a model developed on the deduplicated file.
"""
import sys, json, numpy as np, pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import roc_auc_score, brier_score_loss
from xgboost import XGBClassifier
raw = pd.read_csv('data/diabetes_012_health_indicators_brfss2015.csv').astype('float32')
F = [c for c in raw.columns if c != 'Diabetes_012']
raw['y'] = (raw['Diabetes_012'] > 0).astype(int)
raw['g22'] = raw.groupby(F + ['Diabetes_012'], sort=False).ngroup()
raw['g21'] = raw.groupby(F, sort=False).ngroup()
def xgb(s): return XGBClassifier(n_estimators=200, max_depth=6, learning_rate=0.05, subsample=0.8,
    colsample_bytree=0.8, eval_metric='logloss', random_state=s, n_jobs=4, tree_method='hist')
auc = lambda d, p, m=None: float(roc_auc_score(d.y.values if m is None else d.y.values[m], p if m is None else p[m]))
def purge(seed, make, tag):
    tr, te = train_test_split(raw, test_size=.15, stratify=raw.y, random_state=seed)
    r = {'seed': seed, 'model': tag}
    tw = te.g22.isin(tr.g22).values
    r['twin_pct'] = 100*tw.mean(); r['twin_prev'] = 100*te.y.values[tw].mean()
    keep22 = ~tr.g22.isin(te.g22).values; keep21 = ~tr.g21.isin(te.g21).values
    r['removed22'] = int((~keep22).sum()); r['removed21'] = int((~keep21).sum())
    rng = np.random.default_rng(seed); rk = np.ones(len(tr), bool); rk[rng.choice(len(tr), r['removed22'], False)] = False
    for nm, k in [('full', slice(None)), ('purged22', keep22), ('purged21', keep21), ('random', rk)]:
        p = make(seed).fit(tr[k][F], tr[k].y).predict_proba(te[F])[:, 1]
        r[nm] = {'all': auc(te, p), 'twin': auc(te, p, tw), 'nontwin': auc(te, p, ~tw),
                 'brier': float(brier_score_loss(te.y, p)), 'mean_p': float(p.mean()), 'prev': float(te.y.mean())}
    return r
part = sys.argv[1]
if part == 'A': out = [purge(s, xgb, 'XGB') for s in range(5)]
if part == 'B':
    M = {'LR': lambda s: make_pipeline(StandardScaler(), LogisticRegression(C=.01, max_iter=3000)),
         'RF depth 14': lambda s: RandomForestClassifier(300, max_depth=14, min_samples_leaf=10, n_jobs=4, random_state=s),
         'RF unpruned': lambda s: RandomForestClassifier(200, n_jobs=4, random_state=s),
         'ExtraTrees unpruned': lambda s: ExtraTreesClassifier(200, n_jobs=4, random_state=s)}
    out = [purge(42, m, k) for k, m in M.items()]
if part == 'C':
    out = {}
    d = raw.drop_duplicates(F + ['Diabetes_012'])
    n = raw.groupby('g22').size()
    out['groups'] = {'n': len(raw), 'unique22': int(raw.g22.nunique()), 'unique21': int(raw.g21.nunique()),
       'rows_in_repeated_profiles': int(n[n > 1].sum()), 'n_repeated_profiles': int((n > 1).sum()), 'max_mult': int(n.max()),
       'prev_all': float(raw.y.mean()), 'prev_dedup': float(d.y.mean())}
    out['dup_rate_by_genhlth'] = (raw.g22.map(n) > 1).groupby(raw.GenHlth).mean().to_dict()
    top = raw[raw.g22 == n.idxmax()].iloc[0]; out['most_common_profile'] = {k: float(top[k]) for k in F + ['Diabetes_012']}
    rows = []
    for s in range(5):
        gs = pd.Series(np.random.default_rng(s).random(raw.g21.nunique()))
        u = raw.g21.map(gs).values
        tr, te = raw[u < .85], raw[u >= .85]
        assert not te.g21.isin(tr.g21).any()
        m = xgb(s).fit(tr[F], tr.y); p = m.predict_proba(te[F])[:, 1]
        dtr = tr.drop_duplicates(F + ['Diabetes_012']); q = xgb(s).fit(dtr[F], dtr.y).predict_proba(te[F])[:, 1]
        ud = ~te.duplicated(F + ['Diabetes_012']).values
        rows.append({'seed': s, 'n_te': len(te), 'prev': float(te.y.mean()), 'keepall_auc': auc(te, p), 'keepall_meanp': float(p.mean()),
           'keepall_on_dedup_test': auc(te, p, ud), 'dedup_train_auc': auc(te, q), 'dedup_train_meanp': float(q.mean()),
           'dedup_train_on_dedup_test': auc(te, q, ud), 'OE_keepall': float(te.y.mean()/p.mean()), 'OE_dedup': float(te.y.mean()/q.mean())})
    out['grouped'] = rows
json.dump(out, open(f'results/dup_{part}.json', 'w'), indent=1)
if part in 'AB':
    print(pd.DataFrame([{**{k: r[k] for k in ('model','seed','twin_pct','twin_prev','removed22','removed21')},
      **{f'{a}_{b}': r[a][b] for a in ('full','purged22','purged21','random') for b in ('all','twin','nontwin')}} for r in out]).round(4).T.to_string())
else: print(json.dumps({k: v for k, v in out.items() if k != 'grouped'}, indent=1)); print(pd.DataFrame(out['grouped']).describe().loc[['mean','std']].round(4).T)
