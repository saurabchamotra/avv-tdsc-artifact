"""Step 5: leave-one-actor-out, temporal and permutation tests with the current AVF-HF method (Dataset I).
Design fixed before results. Usage: python step5_robustness.py temporal|perm|loao [part parts]"""
import sys, pathlib, numpy as np, pandas as pd
REPO = str(pathlib.Path(__file__).resolve().parents[2]); sys.path.insert(0, REPO + '/scripts')
import fixed_backbone_reference as F
F.A3_TOLERANCE = 1e-6
from sklearn import metrics as M
from sklearn.decomposition import TruncatedSVD
from sklearn.cluster import KMeans
for n in ('silhouette_samples','silhouette_score','davies_bouldin_score','calinski_harabasz_score','adjusted_mutual_info_score','adjusted_rand_score'): setattr(F, n, getattr(M, n))
F.TruncatedSVD = TruncatedSVD
df = F.load_dataset(REPO + '/data/sample/sample_data_asiaccs_sanitized.csv')
cal, hold, _ = F.chronological_split(df, .6)
def elig(d):
    g = d.groupby('src_ip').agg(n=('date','size'), k=('date','nunique')); return d[d.src_ip.isin(g[(g.n>=5)&(g.k>=2)].index)]
hold = elig(hold); lab = F.build_label_audit(df); F.label_audit = lab; act = lab.set_index('src_ip').actor_label
SEEDS = F.CFG.seeds; mode = "more"

class Pipe:
    """Everything fitted on `c` only."""
    def __init__(s, c):
        s.f = F.DailyFeatureFactory(256, 32).fit(c); s.cd, s.cp = s.f.build_daily(c)
        s.v = F.ViolationCalibrator().fit(s.cd); s.tau = s.v.aggregate_thresholds_['A3']; s.cs = s.v.transform(s.cd)
        F.factory = s.f; s.X0 = F.build_feature_matrix(s.cd, s.cp, False, s.cs)
    def seed(s, sd):
        F.factory = s.f; F.A3_SCORE_THRESHOLD = s.tau; en = F.SharedEncoder(sd).fit(s.X0)
        k, _ = F.select_k_on_calibration(F.pool_ip_representations(en.transform(s.X0), s.cd, s.cs.A3, False)[0], sd); return en, k
    def rep(s, en, d, p, sc, on=('A1','A2','A3')):
        F.factory = s.f; F.A3_SCORE_THRESHOLD = s.tau
        Z = en.transform(F.build_feature_matrix(d, p, 'A1' in on, sc))
        if 'A2' in on: Z = F.apply_a2_temporal_smoothing(Z, d.index, sc.A2)
        return F.pool_ip_representations(Z, d, sc.A3, 'A3' in on)
def score(R, ips, k, sd):
    l = KMeans(k, n_init=20, random_state=sd).fit_predict(R); sv = M.silhouette_samples(R, l, metric='cosine'); y = act.reindex(ips).values
    return dict(Sil=sv.mean(), AMI=M.adjusted_mutual_info_score(y,l), ARI=M.adjusted_rand_score(y,l)), sv, y, l
rows = []
# Step 6: the ablation and the score-shuffle control on 20 further seeds (101-120), fixed before any was run.
# Added because five seeds gave different answers on two runs. All variants, shuffles and seeds are reported.
part, parts = int(sys.argv[1]), int(sys.argv[2]); NSH = 5
P = Pipe(cal); hd, hp = P.f.build_daily(hold); hs = P.v.transform(hd)
VAR = {'none':(), 'A1':('A1',), 'A2':('A2',), 'A3':('A3',), 'A1+A2':('A1','A2'), 'A1+A3':('A1','A3'), 'A2+A3':('A2','A3'), 'full':('A1','A2','A3')}
def one(sd, k, en, v, sc, q):
    R, ips, _ = P.rep(en, hd, hp, sc, VAR[v]); g, sv, y, l = score(R, ips, k, sd)
    ct = pd.crosstab(y, l); g.update(Purity=ct.max(axis=0).sum()/len(y), Frag=(ct>0).sum(axis=1).mean(), Neg=(sv<0).mean())
    rows.append(dict(seed=sd, k=k, variant=v, shuffle=q, **g))
for sd in range(101, 121)[part::parts]:
    en, k = P.seed(sd)
    for v in VAR: one(sd, k, en, v, hs, -1)
    for q in range(NSH):
        sh = pd.DataFrame(hs.values[np.random.default_rng(2000+q).permutation(len(hs))], index=hs.index, columns=hs.columns)
        for v in ('A1','full'): one(sd, k, en, v, sh, q)
    pd.DataFrame(rows).to_csv(f'step6_seeds_{part}.csv', index=False); print(sd, k, flush=True)
