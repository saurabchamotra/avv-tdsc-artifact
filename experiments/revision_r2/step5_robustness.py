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
SEEDS = F.CFG.seeds; mode = sys.argv[1]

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
if mode in ('temporal','perm'):
    P = Pipe(cal); hd, hp = P.f.build_daily(hold); hs = P.v.transform(hd)
if mode == 'temporal':
    ce = elig(cal); ed, ep = P.f.build_daily(ce); es = P.v.transform(ed)
    for sd in SEEDS:
        en, k = P.seed(sd)
        for per, a in (('calibration',(ed,ep,es)), ('later',(hd,hp,hs))):
            for v, on in (('AVF-HF',('A1','A2','A3')), ('no regulation',())):
                R, ips, _ = P.rep(en, *a, on); rows.append(dict(seed=sd, k=k, period=per, method=v, n=len(ips), **score(R, ips, k, sd)[0]))
if mode == 'perm':
    for sd in SEEDS:
        en, k = P.seed(sd)
        for v, on in (('full',('A1','A2','A3')), ('A1only',('A1',))):
            R, ips, ri = P.rep(en, hd, hp, hs, on); rows.append(dict(seed=sd, k=k, method=v, perm=-1, act=ri.A3_Activated.mean(), **score(R, ips, k, sd)[0]))
            for q in range(20):
                sh = pd.DataFrame(hs.values[np.random.default_rng(1000+q).permutation(len(hs))], index=hs.index, columns=hs.columns)
                R, ips, ri = P.rep(en, hd, hp, sh, on); rows.append(dict(seed=sd, k=k, method=v, perm=q, act=ri.A3_Activated.mean(), **score(R, ips, k, sd)[0]))
        R, ips, _ = P.rep(en, hd, hp, hs, ()); rows.append(dict(seed=sd, k=k, method='none', perm=-1, act=0, **score(R, ips, k, sd)[0])); print(sd, flush=True)
if mode == 'loao':
    part, parts = int(sys.argv[2]), int(sys.argv[3]); names = ['(none)'] + sorted(act.unique())
    for a in names[part::parts]:
        P = Pipe(cal[~cal.src_ip.isin(act.index[act == a])]); hd, hp = P.f.build_daily(hold); hs = P.v.transform(hd)
        for sd in SEEDS:
            en, k = P.seed(sd); R, ips, _ = P.rep(en, hd, hp, hs); g, sv, y, l = score(R, ips, k, sd)
            for b in (names[1:] if a == '(none)' else [a]):
                m = y == b; rows.append(dict(held_out=a, actor=b, n=int(m.sum()), seed=sd, k=k, tau=P.tau, actor_Sil=sv[m].mean(), actor_neg=(sv[m]<0).mean(), actor_DCS=pd.Series(l[m]).value_counts(normalize=True).max(), **g))
        print(a, flush=True)
    mode += str(part)
r = pd.DataFrame(rows); r.to_csv(f'step5_{mode}.csv', index=False); print(r.groupby([c for c in ('held_out','actor','period','method') if c in r]).mean(numeric_only=True).round(3).to_string())
