"""Step 7: sensitivity of the prespecified settings, the A2-reset check and the temporal comparison on the
20 fixed seeds of step 6 (101-120). Usage: python step7_settings.py part parts"""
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
def add(name, a1=1, a2=1, a3=1, reset=0, c1=1.5, c2=.7, q=.9, pers=2, ni=20): cfgs[name] = (a1,a2,a3,reset,c1,c2,q,pers,ni)
add('reference (released code)')
add('tolerant tie, >= 2/3', q='ge')
for c in (.75,1.,2.,3.): add(f'A1 coef {c}',c1=c)
for c in (.35,.5,.9): add(f'A2 coef {c}',c2=c)
for p in (1,3): add(f'A3 persistence {p} (tolerant)',pers=p,q='ge')
add('A2 reset at A3 boundary', reset=1)
part, parts = int(sys.argv[1]), int(sys.argv[2])
cc = cal.groupby('src_ip').agg(n=('date','size'), d=('date','nunique')); ce = cal[cal.src_ip.isin(cc[(cc.n>=5)&(cc.d>=2)].index)]
ed, ep = fac.build_daily(ce); es = V.transform(ed); XE = {v: F.build_feature_matrix(ed, ep, v, es) for v in (False, True)}
rows, acts, sil0 = [], [], {}
a2v, a3v = hs.A2.values, hs.A3.values
for s in range(101,121)[part::parts]:
    en = F.SharedEncoder(s).fit(X0c)
    F.A3_SCORE_THRESHOLD = TAU
    k, _ = F.select_k_on_calibration(F.pool_ip_representations(en.transform(X0c), cd, cs.A3, False)[0], s)
    Z0 = en.transform(X0); ZA = {c: en.transform(x) for c, x in XA.items()}
    for n, (a1,a2,a3,rst,c1,c2,q,pers,ni) in cfgs.items():
        tau = {'ge':2/3-1e-6,'gt':2/3+1e-6}.get(q,TAU)
        Z = ZA[c1] if a1 else Z0
        if a2: Z = smooth(Z, a2v, a3v, c2, rst, tau, pers)
        R, ii, ri = pool(Z, hs.A3, bool(a3), tau, pers)
        lab = KMeans(k, n_init=ni, random_state=s).fit_predict(R)
        r, act = F.evaluate_clustering(R, lab, ii, s, n); r.update(K=k, tau=tau, A3act=ri.A3_Activated.mean()); rows.append(r); acts.append(act)
    F.A3_SCORE_THRESHOLD = TAU
    for v in (False, True):                       # calibration-period sources, without and with regulation
        Z = en.transform(XE[v])
        if v: Z = F.apply_a2_temporal_smoothing(Z, ed.index, es.A2)
        R, ii, _ = F.pool_ip_representations(Z, ed, es.A3, v)
        r, _ = F.evaluate_clustering(R, KMeans(k, n_init=20, random_state=s).fit_predict(R), ii, s, 'calibration period, '+('AVF-HF' if v else 'no regulation')); r.update(K=k); rows.append(r)
    pd.DataFrame(rows).to_csv(f'step7_settings_{part}.csv', index=False); print(s, k, round(time.time()-t0), flush=True)
