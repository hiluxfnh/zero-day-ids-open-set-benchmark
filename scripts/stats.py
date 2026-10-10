import pandas as pd, numpy as np, json, collections
MAIN=["IsolationForest","OneClassSVM","PCA-Reconstruction","MLP-Autoencoder","Prototype-Contrastive"]
EXTRA=["Prototype-PerClassCov","Mahalanobis-BenignOnly"]
ALL=MAIN+EXTRA
NICE={"IsolationForest":"Isolation Forest","OneClassSVM":"One-Class SVM","PCA-Reconstruction":"PCA-Reconstruction","MLP-Autoencoder":"MLP-Autoencoder","Prototype-Contrastive":"Prototype-Contrastive","Prototype-PerClassCov":"Proto.-PerClassCov (variant)","Mahalanobis-BenignOnly":"Mahalanobis-Benign (ablation)"}
out={"nice":NICE,"main":MAIN,"all":ALL}
for ds in ["nslkdd","ciciot2023"]:
    d=pd.read_csv(f"res/multiseed_{ds}.csv"); cats=sorted(d.held_out_category.unique())
    o={"cats":cats,"n_seeds":int(d.seed.nunique())}
    for met in ["auroc_unknown","udr_at_5pct_fpr","auroc_known","aupr_unknown","udr_at_1pct_fpr","udr_at_10pct_fpr"]:
        percat={n:{c:[float(d[(d.detector==n)&(d.held_out_category==c)][met].mean()),float(d[(d.detector==n)&(d.held_out_category==c)][met].std())] for c in cats} for n in ALL}
        ps=d.groupby(["detector","seed"])[met].mean().groupby("detector").agg(["mean","std"])
        o[met]={"percat":percat,"overall":{n:[float(ps.loc[n,"mean"]),float(ps.loc[n,"std"])] for n in ALL}}
    o["cost"]={n:[float(d[d.detector==n][k].mean()) for k in ["train_time_s","infer_time_per_sample_ms","model_size_kb"]] for n in ALL}
    out[ds]=o
c=collections.Counter(np.load("cat_ciciot.npy")); out["cic_counts"]=dict(c)
n=collections.Counter(np.load("cat_nsl.npy")); out["nsl_counts"]=dict(n)
json.dump(out,open("stats.json","w"),indent=1)
print(out["nsl_counts"], out["cic_counts"])
print({k:round(v[0],3) for k,v in out["nslkdd"]["udr_at_5pct_fpr"]["overall"].items()})
print({k:round(v[0],3) for k,v in out["ciciot2023"]["udr_at_5pct_fpr"]["overall"].items()})
print(out["ciciot2023"]["cost"]); print(out["nslkdd"]["cost"])
for ds in ["nslkdd","ciciot2023"]:
    print(ds,{n:round(out[ds]["auroc_known"]["overall"][n][0],3) for n in ALL})
