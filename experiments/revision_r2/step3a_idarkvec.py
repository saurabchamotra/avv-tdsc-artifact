"""Step 3a: per-IP Silhouette and actor-mismatch on i-DarkVec, for the same holdout cohort."""
import sys as _s, pathlib as _p
REPO = str(_p.Path(__file__).resolve().parents[2])
import sys, time, pickle, numpy as np, pandas as pd
sys.path.insert(0,REPO + '/scripts')
import idarkvec_reference as I, fixed_backbone_reference as F
F.A3_TOLERANCE = 1e-6
import community as cl
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_samples
from sklearn.preprocessing import normalize
hd,hs,sil0,la=pickle.load(open('step3_inputs.pkl','rb'))
df=F.load_dataset(REPO + '/data/sample/sample_data_asiaccs_sanitized.csv')
ips=list(sil0.index); h=df[(df.date>='2024-04-24')&df.src_ip.isin(ips)].copy()
h['service']=I.auto_defined_service_mapper(h)
y=la.set_index('src_ip').actor_label.reindex(ips).values
K=pd.read_csv('step2_seeds.csv').groupby('Seed').K.first().astype(int).to_dict()   # calibration-selected counts from step 2
out={}
def mism(lab):
    t=pd.crosstab(lab,y); return (t.idxmax(axis=1).reindex(lab).values!=y).astype(int)
t=time.time()
for s,k in K.items():
    m=I.incremental_train_idarkvec(h,seed=s,workers=1)
    miss=[i for i in ips if i not in m.wv]; 
    X=normalize(np.vstack([m.wv[i] if i in m.wv else np.zeros(I.EMBED_DIM) for i in ips]))
    km=KMeans(k,n_init=20,random_state=s).fit_predict(X)
    lv=pd.Series(cl.best_partition(I.build_mutual_knn_graph(X,ips),weight='weight',random_state=s)).reindex(ips).values
    for n,l in (('km',km),('lv',lv)): out[(n,s)]=(silhouette_samples(X,l,metric='cosine'),mism(l))
    print(s,'missing',len(miss),'sil km/lv',out[('km',s)][0].mean().round(3),out[('lv',s)][0].mean().round(3),'clusters',len(set(lv)),round(time.time()-t),flush=True)
pickle.dump((ips,y,out),open('step3a.pkl','wb'))
