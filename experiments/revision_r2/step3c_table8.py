"""Step 3c: robustness checks added AFTER seeing step 3b (exploratory)."""
import io,contextlib
with contextlib.redirect_stdout(io.StringIO()): exec(open('step3b_linear.py').read())
from sklearn.preprocessing import SplineTransformer
from sklearn.model_selection import LeaveOneGroupOut
P['log_records']=np.log1p(hd.groupby(level='src_ip').req_count.sum().reindex(ips)); P['log_days']=np.log1p(hd.groupby(level='src_ip').size().reindex(ips))
AV=['A1','A2','A3']; act=['log_records','log_days']
mk=lambda sp:make_pipeline(StandardScaler(),SplineTransformer(n_knots=5,degree=3,extrapolation='linear'),LogisticRegression(max_iter=3000)) if sp else make_pipeline(StandardScaler(),LogisticRegression(max_iter=1000))
def cv2(cols,t,sp):
    p=np.zeros((5,len(t)))
    for r in range(5):
        for a,b in StratifiedKFold(5,shuffle=True,random_state=r).split(P,t): p[r,b]=mk(sp).fit(P[cols].values[a],t[a]).predict_proba(P[cols].values[b])[:,1]
    return p.mean(0)
def ci(t,a,b):
    d=[fauc(t[i],a[i])-fauc(t[i],b[i]) for i in B[:1000]]; return f'{auc(t,a):.3f} vs {auc(t,b):.3f}: {auc(t,a)-auc(t,b):+.3f} [{np.percentile(d,2.5):+.3f},{np.percentile(d,97.5):+.3f}]'
for k,t in Y.items():
    print('\n==',k)
    m=mk(0).fit(P[['entropy']+AV].values,t); print(' coef entropy,A1,A2,A3',m[-1].coef_[0].round(2))
    print(' spline  ent+AVF vs ent       ',ci(t,cv2(['entropy']+AV,t,1),cv2(['entropy'],t,1)))
    print(' spline  ent+jsd+AVF vs ent+jsd',ci(t,cv2(['entropy','jsd']+AV,t,1),cv2(['entropy','jsd'],t,1)))
    print(' spline  +activity both sides ',ci(t,cv2(['entropy','jsd']+act+AV,t,1),cv2(['entropy','jsd']+act,t,1)))
    # train on other actors, score within each held-out actor (needs both classes, >=5 each)
    r=[]
    for a,b in LeaveOneGroupOut().split(P,t,y):
        if min(t[b].sum(),(1-t[b]).sum())<5: continue
        f=lambda c:auc(t[b],mk(0).fit(P[c].values[a],t[a]).predict_proba(P[c].values[b])[:,1]); r.append((y[b][0],int(t[b].sum()),round(f(['entropy']),3),round(f(['entropy']+AV),3),round(auc(t[b],P.AVS.values[b]),3)))
    print(' held-out actor (actor,pos,entropy,entropy+AVF,AVS alone):',r); 
    if r: print('  mean',np.mean([x[2:] for x in r],axis=0).round(3))
    print(' positives by actor',pd.Series(y[t==1]).value_counts().to_dict())
