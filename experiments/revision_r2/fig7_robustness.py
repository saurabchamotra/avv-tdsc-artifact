"""Fig. 7: (a) leave-one-actor-out (step 5, five seeds); (b) score-shuffle control (step 6, seeds 101-120)."""
import numpy as np, pandas as pd, matplotlib as mpl; mpl.use('Agg'); import matplotlib.pyplot as plt
mpl.rcParams.update({'font.family':'serif','font.serif':['Times New Roman','Liberation Serif'],'mathtext.fontset':'stix','font.size':8,'pdf.fonttype':42,'axes.linewidth':.6})
B,O,R='#2a78d6','#6b6a66','#eb6834'
l=pd.concat([pd.read_csv(f'step5_loao{i}.csv') for i in (0,1)]); g=l.groupby(['held_out','actor']).actor_Sil
b=g.mean().loc['(none)']; h=l[l.held_out!='(none)'].groupby('actor').actor_Sil.agg(['mean','std']); n=l.groupby('actor').n.first(); od=h['mean'].sort_values().index
r=pd.concat([pd.read_csv(f'step6_seeds_{i}.csv') for i in (0,1)]); m=['Sil','ARI','AMI']
s={'Real scores':r[(r.variant=='full')&(r['shuffle']<0)].groupby('seed')[m].mean(),'Shuffled':r[(r.variant=='full')&(r['shuffle']>=0)].groupby('seed')[m].mean(),'No regulation':r[r.variant=='none'].groupby('seed')[m].mean()}
fig,(a,c)=plt.subplots(1,2,figsize=(3.5,2.5),gridspec_kw={'width_ratios':[1.25,1]})
for i,k in enumerate(od): a.plot([b[k],h['mean'][k]],[i,i],color='#c9c8c2',lw=1.2,zorder=1)
a.scatter(b[od],range(len(od)),marker='s',s=16,fc='white',ec=O,lw=.9,label='Included',zorder=2)
a.errorbar(h['mean'][od],range(len(od)),xerr=h['std'][od],fmt='o',ms=4,color=B,elinewidth=.7,capsize=1.6,label='Held out',zorder=3)
a.set_yticks(range(len(od)),[f"{k.replace('_',' ')} ({n[k]})" for k in od],fontsize=6.8); a.set_xlim(0,1); a.set_xticks([0,.25,.5,.75,1],['0','.25','.50','.75','1']); a.set_xlabel('(a) Actor Silhouette')
st={'Real scores':dict(fmt='o',color=B,ms=4.2),'Shuffled':dict(fmt='D',color=R,ms=3.8),'No regulation':dict(fmt='s',mfc='white',color=O,ms=4)}
for j,(k,v) in enumerate(s.items()):
    c.errorbar(np.arange(3)+(j-1)*.24,v.mean(),yerr=2.093*v.std()/20**.5,elinewidth=.8,capsize=1.6,label=k,**st[k])
c.set_xticks(range(3),['Silh.','ARI','AMI']); c.set_xlim(-.55,2.55); c.set_ylim(.2,.75); c.set_yticks([.2,.3,.4,.5,.6,.7]); c.set_xlabel('(b) Score shuffling')
for x in (a,c): x.spines[['top','right']].set_visible(False); x.tick_params(length=2,width=.5,labelsize=6.8); x.set_axisbelow(True)
a.grid(axis='x',color='#e4e3df',lw=.5); c.grid(axis='y',color='#e4e3df',lw=.5)
kw=dict(frameon=False,fontsize=6.8,handletextpad=.3,borderpad=0,labelspacing=.25)
a.legend(loc='lower left',bbox_to_anchor=(-.02,1.0),ncol=2,columnspacing=.8,**kw); H,L=c.get_legend_handles_labels(); c.legend([x[0] for x in H],L,loc='upper right',bbox_to_anchor=(1.02,1.03),**kw)
fig.subplots_adjust(left=.265,right=.99,top=.92,bottom=.135,wspace=.26); fig.savefig('fig7_robustness.pdf'); fig.savefig('fig7_robustness.png',dpi=300)
