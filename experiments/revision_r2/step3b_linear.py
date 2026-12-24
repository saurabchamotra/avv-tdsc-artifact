"""Step 3b: does AVF add predictive value beyond entropy? Plan fixed before results."""
import pickle, itertools, numpy as np, pandas as pd, warnings; warnings.filterwarnings('ignore')
from scipy.stats import spearmanr, rankdata
from sklearn.metrics import roc_auc_score as auc
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import StratifiedKFold
hd,hs,sil0,la=pickle.load(open('step3_inputs.pkl','rb')); ips,y,out=pickle.load(open('step3a.pkl','rb'))
D=hd[['entropy','jsd']].join(hs); D['AVS']=hs.mean(axis=1)
D=D.sort_index(level='date'); D=D[D.groupby(level='src_ip').cumcount()>0]
print('eligible windows',len(D)); P=D.groupby(level='src_ip').mean().reindex(ips); print('IPs with missing',P.isna().any(axis=1).sum())
T={'Backbone':sil0.reindex(ips).mean(axis=1).values}
for n,l in(('km','i-DarkVec KMeans'),('lv','i-DarkVec Louvain')): T[l]=np.mean([out[(n,s)][0] for s in sil0],axis=0)
Y={k+' | neg Sil':(v<0).astype(int) for k,v in T.items()}
for n,l in(('km','i-DarkVec KMeans'),('lv','i-DarkVec Louvain')): Y[l+' | actor mismatch']=(np.mean([out[(n,s)][1] for s in sil0],axis=0)>.5).astype(int)
S={'entropy':['entropy'],'entropy+JSD':['entropy','jsd'],'A1-A3':['A1','A2','A3'],'entropy+A1-A3':['entropy','A1','A2','A3'],'entropy+JSD+A1-A3':['entropy','jsd','A1','A2','A3']}
rng=np.random.default_rng(0); B=[rng.integers(0,len(ips),len(ips)) for _ in range(2000)]
def cv(cols,t):
    p=np.zeros((10,len(t)))
    for r in range(10):
        for a,b in StratifiedKFold(5,shuffle=True,random_state=r).split(P,t):
            p[r,b]=make_pipeline(StandardScaler(),LogisticRegression(max_iter=1000)).fit(P[cols].values[a],t[a]).predict_proba(P[cols].values[b])[:,1]
    return p.mean(0)
def fauc(t,s):
    r=rankdata(s);n=t.sum();return (r[t==1].sum()-n*(n+1)/2)/(n*(len(t)-n))
rows=[]
for k,t in Y.items():
    print('\n==',k,'positives',t.sum(),round(t.mean(),4)); print(' single AUROC',{c:round(auc(t,P[c]),3) for c in P})
    q={n:cv(c,t) for n,c in S.items()}; print(' CV AUROC   ',{n:round(auc(t,v),3) for n,v in q.items()})
    for a,b in(('entropy+A1-A3','entropy'),('entropy+A1-A3','entropy+JSD'),('entropy+JSD+A1-A3','entropy+JSD')):
        d=[fauc(t[i],q[a][i])-fauc(t[i],q[b][i]) for i in B]; lo,hi=np.percentile(d,[2.5,97.5]); d0=auc(t,q[a])-auc(t,q[b])
        print(f'  {a} vs {b}: {d0:+.3f} [{lo:+.3f},{hi:+.3f}]'); rows.append((k,a,b,d0,lo,hi))
print('\nSpearman with mean Silhouette, and partial Spearman given entropy')
R=P.rank()
def res(v): X=np.c_[np.ones(len(R)),R.entropy]; return v-X@np.linalg.lstsq(X,v,rcond=None)[0]
for k,v in T.items():
    print(k,{c:round(spearmanr(P[c],v)[0],3) for c in P},'| partial',{c:round(np.corrcoef(res(R[c].values),res(rankdata(v)))[0,1],3) for c in('jsd','A1','A2','A3','AVS')})
print(P.corr('spearman').round(2).to_string())
big=pd.Series(y).isin(['cortexxpanse']).values
print('\nWithin-actor mean Spearman (actors n>=28)')
for k,v in T.items():
    print(k,{c:round(np.mean([spearmanr(P[c].values[y==a],v[y==a])[0] for a in set(y) if (y==a).sum()>=28]),3) for c in P})
pd.DataFrame(rows,columns=['outcome','model','baseline','dAUROC','lo','hi']).to_csv('step3_incremental.csv',index=False)
