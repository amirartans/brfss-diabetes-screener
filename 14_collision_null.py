"""How many exact duplicates would independent respondents produce by chance?
Each column is drawn from a decision tree conditional on the previous columns.
Leaves hold >=200 people, so no individual record can be copied. The trees are
fitted on a random half of the file, and 253,680 independent people are drawn."""
from common import *
from sklearn.tree import DecisionTreeClassifier
import sys
d = load(); C = F + ['Diabetes_012']; X = d[C].values; n = len(X); out = []
for s in range(3):
    rng = np.random.default_rng(s); h = X[rng.permutation(n)[:n//2]]; S = np.zeros((n, len(C)), 'float32')
    for j in range(len(C)):
        Z = h[:, :j] if j else np.zeros((len(h),1)); Q = S[:, :j] if j else np.zeros((n,1))
        t = DecisionTreeClassifier(min_samples_leaf=200, random_state=s).fit(Z, h[:, j])
        lf = t.apply(Q); cum = np.cumsum(t.tree_.value[:,0,:]/t.tree_.value[:,0,:].sum(1,keepdims=True), 1)
        S[:, j] = t.classes_[np.minimum((rng.random(n)[:,None] > cum[lf]).sum(1), len(t.classes_)-1)]
    q = pd.DataFrame(S, columns=C); r = q.duplicated(); y = q.Diabetes_012 > 0
    out.append(dict(seed=s, duplicates=int(r.sum()), pct=100*float(r.mean()), neg_share_of_removed=100*float((~y[r]).mean()),
        prev_all=100*float(y.mean()), prev_dedup=100*float(y[~r].mean()), max_mult=int(q.groupby(C).size().max()))); print(out[-1])
r = d.duplicated(C); print('observed', int(r.sum()), 100*r.mean(), 100*(d.y[r]==0).mean())
dump(out, 'collision_null')
