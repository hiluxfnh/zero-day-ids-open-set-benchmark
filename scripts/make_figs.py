import pandas as pd, numpy as np, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, collections, os
os.makedirs("figs",exist_ok=True)
plt.rcParams.update({"font.size":9,"font.family":"serif","axes.grid":True,"grid.alpha":.3})
ORDER=["IsolationForest","OneClassSVM","PCA-Reconstruction","MLP-Autoencoder","Prototype-Contrastive"]
SHORT={"IsolationForest":"IsoForest","OneClassSVM":"OC-SVM","PCA-Reconstruction":"PCA-Recon","MLP-Autoencoder":"MLP-AE","Prototype-Contrastive":"Proto-Contr","Prototype-PerClassCov":"Proto-PerClass","Mahalanobis-BenignOnly":"Maha-Benign"}
COL=dict(zip(ORDER,["#4C72B0","#DD8452","#55A868","#C44E52","#8172B3"]))
D={k:pd.read_csv(f"res/multiseed_{k}.csv") for k in ["nslkdd","ciciot2023"]}
def grouped(ds,metric,fn,ylabel,title):
    d=D[ds]; d=d[d.detector.isin(ORDER)]
    cats=sorted(d.held_out_category.unique()); w=.16
    fig,ax=plt.subplots(figsize=(7,3))
    for i,n in enumerate(ORDER):
        m=[d[(d.detector==n)&(d.held_out_category==c)][metric].mean() for c in cats]
        s=[d[(d.detector==n)&(d.held_out_category==c)][metric].std() for c in cats]
        ax.bar(np.arange(len(cats))+(i-2)*w,m,w,yerr=s,capsize=1.5,label=SHORT[n],color=COL[n])
    ax.set_xticks(range(len(cats)));ax.set_xticklabels(cats);ax.set_ylabel(ylabel);ax.set_ylim(0,1.05)
    ax.axhline(.5,color="k",lw=.6,ls="--") if metric.startswith("auroc") else None
    ax.legend(ncol=5,fontsize=7,loc="upper center",bbox_to_anchor=(.5,1.17));fig.tight_layout();fig.savefig(f"figs/{fn}.png",dpi=200);plt.close()
grouped("nslkdd","auroc_unknown","fig3_nsl_auroc","AUROC (unknown)","")
grouped("nslkdd","udr_at_5pct_fpr","fig4_nsl_udr","UDR @ 5% FPR","")
grouped("ciciot2023","auroc_unknown","fig6_ci_auroc","AUROC (unknown)","")
grouped("ciciot2023","udr_at_5pct_fpr","fig7_ci_udr","UDR @ 5% FPR","")
# class distribution ciciot
c=collections.Counter(np.load("cat_ciciot.npy")); k=sorted(c,key=c.get,reverse=True)
fig,ax=plt.subplots(figsize=(3.4,2.6)); ax.barh(k[::-1],[c[x] for x in k[::-1]],color="#4C72B0"); ax.set_xscale("log"); ax.set_xlabel("rows (log scale)")
for i,x in enumerate(k[::-1]): ax.text(c[x]*1.1,i,f"{c[x]:,}",va="center",fontsize=7)
ax.set_xlim(100,6e6); fig.tight_layout(); fig.savefig("figs/fig5_ci_classes.png",dpi=200); plt.close()
# ablation
fig,axs=plt.subplots(1,2,figsize=(7,2.8),sharey=True)
ABL=["Prototype-Contrastive","Prototype-PerClassCov","Mahalanobis-BenignOnly"]; ac=["#8172B3","#B7A6E0","#2a9d8f"]
for ax,(ds,t) in zip(axs,[("nslkdd","NSL-KDD"),("ciciot2023","CICIoT2023")]):
    d=D[ds]; ps=d[d.detector.isin(ABL)].groupby(["detector","seed"]).auroc_unknown.mean().groupby("detector").agg(["mean","std"]).loc[ABL]
    ax.bar([SHORT[a] for a in ABL],ps["mean"],yerr=ps["std"],capsize=3,color=ac); ax.set_title(t); ax.axhline(.5,color="k",lw=.6,ls="--"); ax.set_ylim(0,1)
    for i,v in enumerate(ps["mean"]): ax.text(i,v+.02,f"{v:.3f}",ha="center",fontsize=8)
axs[0].set_ylabel("mean AUROC (unknown)"); fig.tight_layout(); fig.savefig("figs/fig8_ablation.png",dpi=200); plt.close()
# UDR vs FPR
fig,axs=plt.subplots(1,2,figsize=(7,2.8),sharey=True)
for ax,(ds,t) in zip(axs,[("nslkdd","NSL-KDD"),("ciciot2023","CICIoT2023")]):
    d=D[ds]
    for n in ORDER:
        v=[d[d.detector==n].groupby("seed")[f"udr_at_{f}pct_fpr"].mean().mean() for f in (1,5,10)]
        ax.plot([1,5,10],v,marker="o",label=SHORT[n],color=COL[n])
    ax.set_title(t); ax.set_xlabel("benign FPR (%)"); ax.set_xticks([1,5,10])
axs[0].set_ylabel("mean UDR"); axs[1].legend(fontsize=7); fig.tight_layout(); fig.savefig("figs/fig9_udr_vs_fpr.png",dpi=200); plt.close()
# tradeoff
fig,axs=plt.subplots(1,2,figsize=(7,2.8))
for ax,(ds,t) in zip(axs,[("nslkdd","NSL-KDD"),("ciciot2023","CICIoT2023")]):
    d=D[ds]
    for n in ORDER:
        x=d[d.detector==n].infer_time_per_sample_ms.mean(); y=d[d.detector==n].groupby("seed").auroc_unknown.mean().mean()
        ax.scatter(x,y,s=40+d[d.detector==n].model_size_kb.mean()/4,color=COL[n],label=SHORT[n],alpha=.85)
    ax.set_xscale("log"); ax.set_xlabel("inference ms/sample (log)"); ax.set_title(t)
axs[0].set_ylabel("mean AUROC (unknown)"); axs[1].legend(fontsize=6); fig.tight_layout(); fig.savefig("figs/fig10_tradeoff.png",dpi=200); plt.close()
# cross-dataset
fig,ax=plt.subplots(figsize=(3.4,3)); 
for n in ORDER:
    a=D["nslkdd"][D["nslkdd"].detector==n].groupby("seed").auroc_unknown.mean().mean(); b=D["ciciot2023"][D["ciciot2023"].detector==n].groupby("seed").auroc_unknown.mean().mean()
    ax.scatter(a,b,color=COL[n],s=60,label=SHORT[n])
ax.plot([.4,1],[.4,1],"k--",lw=.6); ax.set_xlabel("NSL-KDD mean AUROC"); ax.set_ylabel("CICIoT2023 mean AUROC"); ax.legend(fontsize=6); fig.tight_layout(); fig.savefig("figs/fig11_cross.png",dpi=200); plt.close()
print(os.listdir("figs"))
