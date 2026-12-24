"""Step 4: does A1-A3 add information beyond entropy+JSD for the TF-IDF+SVD and Bag-of-Ports baselines?
Same models, folds, bootstrap and activity control as step3c (fixed before running)."""
import sys as _s, pathlib as _p
REPO = str(_p.Path(__file__).resolve().parents[2])
import io, contextlib
src=open('step3c_table8.py').read(); src=src[:src.index("for k,t in Y.items():")]
with contextlib.redirect_stdout(io.StringIO()): exec(src)
import sys; sys.path.insert(0,REPO + '/scripts'); import fixed_backbone_reference as F
F.A3_TOLERANCE = 1e-6
from sklearn import metrics as M
from sklearn.cluster import KMeans
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfTransformer
F.TruncatedSVD=TruncatedSVD; F.TfidfTransformer=TfidfTransformer
df=F.load_dataset(REPO + '/data/sample/sample_data_asiaccs_sanitized.csv')
cal,hold,_=F.chronological_split(df,.6); hold=hold[hold.src_ip.isin(ips)]
F.factory=F.DailyFeatureFactory(256,32).fit(cal)
cc,_=F.build_ip_port_counts(cal); hc,_=F.build_ip_port_counts(hold,ips)
sb=F.SimpleBaselineFactory().fit(cc); X={'TF-IDF+SVD':sb.tfidf_svd(hc),'Bag-of-Ports':sb.bag_of_ports(hc)}
K=pd.read_csv('step2_seeds.csv').groupby('Seed').K.first().astype(int).to_dict()
for n,x in X.items():
    S_,m=[],[]
    for s,k in K.items():
        l=KMeans(k,n_init=20,random_state=s).fit_predict(x); sv=M.silhouette_samples(x,l,metric='cosine'); S_.append(sv)
        m.append((sv.mean(),M.adjusted_mutual_info_score(y,l),M.adjusted_rand_score(y,l),F.purity_score(y,l)))
    v=np.mean(S_,axis=0); t=(v<0).astype(int)
    print('\n==',n,'Sil/AMI/ARI/Pur',np.mean(m,axis=0).round(3),'negatives',t.sum(),'by actor',pd.Series(y[t==1]).value_counts().to_dict())
    print(' single AUROC',{c:round(auc(t,P[c]),3) for c in('entropy','jsd','A1','A2','A3','AVS')})
    print(' ent+jsd+AVF vs ent+jsd',ci(t,cv2(['entropy','jsd']+AV,t,1),cv2(['entropy','jsd'],t,1)))
    print(' + activity both sides ',ci(t,cv2(['entropy','jsd']+act+AV,t,1),cv2(['entropy','jsd']+act,t,1)))
