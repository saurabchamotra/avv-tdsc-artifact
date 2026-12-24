"""Step 2: reproduce the A1-A3 ablation, then test resetting A2 smoothing at A3 regime starts,
and sensitivity of the prespecified settings. Uses the authors' released reference functions."""
import sys as _s, pathlib as _p
REPO = str(_p.Path(__file__).resolve().parents[2])
import sys, time, pickle, numpy as np, pandas as pd
sys.path.insert(0, REPO + '/scripts')
import fixed_backbone_reference as F
F.A3_TOLERANCE = 1e-6
# The released file omits these imports from the notebook; supply them.
from sklearn import metrics as M
from sklearn.decomposition import TruncatedSVD
from sklearn.cluster import KMeans
for n in ('silhouette_samples','silhouette_score','davies_bouldin_score','calinski_harabasz_score','adjusted_mutual_info_score','adjusted_rand_score'):
    setattr(F, n, getattr(M, n))
F.TruncatedSVD = TruncatedSVD
t0 = time.time()
df = F.load_dataset(REPO + '/data/sample/sample_data_asiaccs_sanitized.csv')
cal, hold, cut = F.chronological_split(df, .6)
g = hold.groupby('src_ip').agg(n=('date','size'), d=('date','nunique'))
hold = hold[hold.src_ip.isin(g[(g.n>=5)&(g.d>=2)].index)]
fac = F.factory = F.DailyFeatureFactory(256, 32).fit(cal)
cd, cp = fac.build_daily(cal); hd, hp = fac.build_daily(hold)
V = F.ViolationCalibrator().fit(cd); cs, hs = V.transform(cd), V.transform(hd)
TAU = V.aggregate_thresholds_['A3']
F.label_audit = F.build_label_audit(df)
print('split', cut.date(), len(cal), len(hold), hold.src_ip.nunique(), len(hd), 'tau', TAU, 'min alpha', 1-.7*hs.A2.max())
print('cal A3 exactly 2/3:', np.isclose(cs.A3, 2/3, atol=1e-4).mean(), ' A3>=tau cal/hold', (cs.A3>=TAU).mean(), (hs.A3>=TAU).mean())
print('built', round(time.time()-t0), 's', flush=True)

dates = hd.index.get_level_values('date').to_numpy(); ips = hd.index.get_level_values('src_ip').to_numpy()
o = np.lexsort((dates, ips)); GROUPS = np.split(o, np.flatnonzero(ips[o][1:] != ips[o][:-1]) + 1)

def starts(a3, tau, pers):
    s = F.persistent_change_episode_starts(a3, tau, pers)[1]
    return np.minimum(s, max(0, len(a3)-2))          # same clamp as the released pooling
def smooth(Z, a2, a3, c, reset, tau, pers):
    out = Z.astype(float).copy()
    for p in GROUPS:
        rs = set(starts(a3[p], tau, pers)) if reset else ()
        st = out[p[0]].copy()
        for j in range(1, len(p)):
            al = 1. if j in rs else max(.25, 1-c*a2[p[j]])
            st = al*out[p[j]] + (1-al)*st; out[p[j]] = st
    return out.astype(np.float32)
def pool(Z, a3, on, tau, pers):
    F.A3_SCORE_THRESHOLD = tau
    old = F.CFG; F.CFG = F.Config(a3_persistence_windows=pers)
    r = F.pool_ip_representations(Z, hd, a3, on); F.CFG = old; return r
def feats(c1):
    old = F.CFG; F.CFG = F.Config(a1_sharpen_strength=c1); X = F.build_feature_matrix(hd, hp, True, hs); F.CFG = old; return X
X0c = F.build_feature_matrix(cd, cp, False, cs); X0 = F.build_feature_matrix(hd, hp, False, hs)
XA = {c: feats(c) for c in (.75, 1., 1.5, 2., 3.)}
cfgs = {}
def add(name, a1=0, a2=0, a3=0, reset=0, c1=1.5, c2=.7, q=.9, pers=2, ni=20): cfgs[name] = (a1,a2,a3,reset,c1,c2,q,pers,ni)
for a in range(2):
    for b in range(2):
        for c in range(2):
            add(f'abl {a}{b}{c}', a, b, c, ni=50)
add('abl 011 reset',0,1,1,1,ni=50); add('abl 111 reset',1,1,1,1,ni=50)
rows, acts, sil0 = [], [], {}
a2v, a3v = hs.A2.values, hs.A3.values
for s in F.CFG.seeds:
    en = F.SharedEncoder(s).fit(X0c)
    F.A3_SCORE_THRESHOLD = TAU
    k, _ = F.select_k_on_calibration(F.pool_ip_representations(en.transform(X0c), cd, cs.A3, False)[0], s)
    Z0 = en.transform(X0); ZA = {c: en.transform(x) for c, x in XA.items()}
    for n, (a1,a2,a3,rst,c1,c2,q,pers,ni) in cfgs.items():
        tau = TAU if q==.9 else float(cs.A3.quantile(q))
        Z = ZA[c1] if a1 else Z0
        if a2: Z = smooth(Z, a2v, a3v, c2, rst, tau, pers)
        R, ii, ri = pool(Z, hs.A3, bool(a3), tau, pers)
        lab = KMeans(k, n_init=ni, random_state=s).fit_predict(R)
        r, act = F.evaluate_clustering(R, lab, ii, s, n); r.update(K=k, tau=tau, A3act=ri.A3_Activated.mean()); rows.append(r); acts.append(act)
        if n == 'abl 000': sil0[s] = pd.Series(M.silhouette_samples(R, lab, metric='cosine'), index=ii)
    print('seed', s, 'k', k, round(time.time()-t0), 's', flush=True)
r = pd.DataFrame(rows); a = pd.concat(acts); r.to_csv('step2_seeds.csv', index=False); a.to_csv('step2_actors.csv', index=False)
pickle.dump((hd, hs, pd.DataFrame(sil0), F.label_audit), open('step3_inputs.pkl','wb'))
c = ['Silhouette','AMI','ARI','Purity','Fragmentation','Negative_Silhouette_Ratio','A3act','tau']
pd.set_option('display.width', 200)
print(r.groupby('Variant', sort=False)[c].mean().round(4)); print(r.groupby('Variant', sort=False)[c[:5]].std().round(4))
