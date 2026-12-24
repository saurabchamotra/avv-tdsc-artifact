"""Fig. 8: sensitivity of the prespecified settings (step 7, seeds 101-120)."""
import pandas as pd, matplotlib as mpl
mpl.use("Agg"); import matplotlib.pyplot as plt
mpl.rcParams.update({"font.family":"serif","font.serif":["Times New Roman","Liberation Serif"],
    "mathtext.fontset":"stix","font.size":8,"pdf.fonttype":42,"axes.linewidth":.6})
g = pd.concat([pd.read_csv(f"step7_settings_{i}.csv") for i in (0,1)]).groupby("Variant")
mean, sd = g.mean(numeric_only=True), g.std(numeric_only=True)
REF, TOL = "reference (released code)", "tolerant tie, >= 2/3"
panels = [
 ("(a) A1 coefficient", {.75:"A1 coef 0.75",1:"A1 coef 1.0",1.5:REF,2:"A1 coef 2.0",3:"A1 coef 3.0"}, 1.5, [1,1.5,2,3]),
 ("(b) A2 coefficient", {.35:"A2 coef 0.35",.5:"A2 coef 0.5",.7:REF,.9:"A2 coef 0.9"}, .7, [.35,.5,.7,.9]),
 ("(c) A3 persistence\n(windows)", {1:"A3 persistence 1 (tolerant)",2:TOL,3:"A3 persistence 3 (tolerant)"}, 2, [1,2,3])]
series = [("Silhouette","#2a78d6","o","-"),("ARI","#1baf7a","s","--"),("AMI","#eda100","^",":")]
fig, axs = plt.subplots(1,3,figsize=(3.5,2.05),sharey=True)
for ax,(title,m,ref,ticks) in zip(axs,panels):
    x = list(m)
    ax.axvline(ref,color="#8a8984",lw=.7,ls=(0,(3,2)),zorder=0)
    for name,c,mk,ls in series:
        ax.errorbar(x,mean.loc[list(m.values()),name],yerr=sd.loc[list(m.values()),name],color=c,marker=mk,ls=ls,
                    ms=4,lw=1.3,elinewidth=.7,capsize=1.8,capthick=.7,mec="white",mew=.4,label=name)
    pad=(max(x)-min(x))*.14; ax.set_xlim(min(x)-pad,max(x)+pad)
    ax.set_xticks(ticks,[f"{t:g}" for t in ticks]); ax.set_xlabel(title,labelpad=2)
    ax.set_ylim(.2,.7); ax.set_yticks([.2,.3,.4,.5,.6,.7]); ax.grid(axis="y",color="#e4e3df",lw=.5); ax.set_axisbelow(True)
    ax.spines[["top","right"]].set_visible(False); ax.tick_params(length=2,width=.5,labelsize=7)
axs[0].set_ylabel("Score")
h,l=axs[0].get_legend_handles_labels()
fig.legend(h,l,ncol=3,loc="upper center",frameon=False,handlelength=2.6,columnspacing=1.4,bbox_to_anchor=(.54,1.02))
fig.subplots_adjust(left=.115,right=.995,top=.89,bottom=.235,wspace=.12)
fig.savefig("fig8_sensitivity.pdf"); fig.savefig("fig8_sensitivity.png",dpi=400)
