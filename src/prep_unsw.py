"""Build .npy caches for UNSW-NB15 (third dataset) from the official partition CSVs.

Download UNSW_NB15_training-set.csv and UNSW_NB15_testing-set.csv from
https://research.unsw.edu.au/projects/unsw-nb15-dataset, then:
    python prep_unsw.py UNSW_NB15_training-set.csv UNSW_NB15_testing-set.csv ../cache
and run:
    python run_multiseed.py --dataset unswnb15 --cache ../cache/X_unsw.npy ../cache/cat_unsw.npy \
           --out ../results/multiseed_unswnb15.csv
Categories: Generic, Exploits, Fuzzers, DoS, Reconnaissance, Analysis and Malware
(= Backdoor + Shellcode + Worms, merged because each is tiny). Train and test files are
pooled; the leave-category-out splits are made by run_multiseed.py.
"""
import sys, os, numpy as np, pandas as pd
from sklearn.preprocessing import StandardScaler

MERGE = {"Normal": "Benign", "Backdoor": "Malware", "Shellcode": "Malware", "Worms": "Malware"}

def load(paths):
    df = pd.concat([pd.read_csv(p) for p in paths], ignore_index=True)
    df.columns = [c.strip() for c in df.columns]
    cat = df["attack_cat"].astype(str).str.strip().replace(MERGE)
    cat = cat.where(df["label"] == 1, "Benign")           # label==0 is always benign
    feats = df.drop(columns=[c for c in ["id", "label", "attack_cat"] if c in df.columns])
    for c in ["proto", "service", "state"]:                 # one-hot, rare values pooled
        top = feats[c].value_counts().index[:10]
        feats[c] = feats[c].where(feats[c].isin(top), "other")
    feats = pd.get_dummies(feats, columns=["proto", "service", "state"], dtype=float)
    feats = feats.replace([np.inf, -np.inf], np.nan).fillna(0.0)
    X = StandardScaler().fit_transform(feats.values.astype(float))
    return X, cat.values.astype(str)

if __name__ == "__main__":
    tr, te, out = sys.argv[1:4]; os.makedirs(out, exist_ok=True)
    X, c = load([tr, te])
    np.save(f"{out}/X_unsw.npy", X.astype(np.float32)); np.save(f"{out}/cat_unsw.npy", c)
    print(X.shape, dict(zip(*np.unique(c, return_counts=True))))
