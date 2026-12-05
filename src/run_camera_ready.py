"""Camera-ready NSL-KDD benchmark (ICISSP 2027, paper #12).

Changes relative to run_multiseed.py, made in response to the reviews:
  * Preprocessing (one-hot encoder + standard scaler) is fit on the TRAINING
    rows of each fold only, never on test rows or on the held-out category.
  * Operating thresholds (1/5/10% benign FPR) are calibrated on a benign
    VALIDATION split carved out of the training pool; the realised test FPR
    is reported alongside the Unknown Detection Rate (UDR).
  * Two zero-day settings:
      lco      leave-one-category-out on pooled KDDTrain+ and KDDTest+
      official train on KDDTrain+, test on KDDTest+; the 17 attack types that
               never occur in KDDTrain+ are the unknowns
  * Added baselines: kNN distance (benign only), and two label-using
    closed-set controls built on the same MLP classifier: maximum softmax
    probability rejection (MSP) and 1 - P(benign).

Usage:
  python run_camera_ready.py --train KDDTrain+.txt --test KDDTest+.txt \
         --setting lco --out ../results/camera_ready/lco.csv
Resumable: rows already in --out are skipped.
"""
from __future__ import annotations
import argparse, csv, os, time, io, pickle
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.neighbors import NearestNeighbors
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import roc_auc_score, average_precision_score
from open_set_methods import (BaseDetector, IsolationForestDetector, OneClassSVMDetector,
                              PCAReconstructionDetector, MLPAutoencoderDetector,
                              PrototypeContrastiveDetector, MahalanobisBenignOnlyDetector)

COLS = ["duration", "protocol_type", "service", "flag", "src_bytes", "dst_bytes", "land",
        "wrong_fragment", "urgent", "hot", "num_failed_logins", "logged_in", "num_compromised",
        "root_shell", "su_attempted", "num_root", "num_file_creations", "num_shells",
        "num_access_files", "num_outbound_cmds", "is_host_login", "is_guest_login", "count",
        "srv_count", "serror_rate", "srv_serror_rate", "rerror_rate", "srv_rerror_rate",
        "same_srv_rate", "diff_srv_rate", "srv_diff_host_rate", "dst_host_count",
        "dst_host_srv_count", "dst_host_same_srv_rate", "dst_host_diff_srv_rate",
        "dst_host_same_src_port_rate", "dst_host_srv_diff_host_rate", "dst_host_serror_rate",
        "dst_host_srv_serror_rate", "dst_host_rerror_rate", "dst_host_srv_rerror_rate",
        "label", "difficulty"]
CAT_COLS = ["protocol_type", "service", "flag"]
CATMAP = {"normal": "Benign",
          **{k: "DoS" for k in ["back", "land", "neptune", "pod", "smurf", "teardrop", "mailbomb",
                                "processtable", "udpstorm", "apache2", "worm"]},
          **{k: "Probe" for k in ["ipsweep", "nmap", "portsweep", "satan", "mscan", "saint"]},
          **{k: "R2L" for k in ["ftp_write", "guess_passwd", "imap", "multihop", "phf", "spy",
                                "warezclient", "warezmaster", "httptunnel", "named", "sendmail",
                                "snmpgetattack", "snmpguess", "xlock", "xsnoop"]},
          **{k: "U2R" for k in ["buffer_overflow", "loadmodule", "perl", "rootkit", "ps",
                                "sqlattack", "xterm"]}}
EVAL_CAP = 50_000
VAL_FRAC = 0.2          # share of the benign training pool used to calibrate thresholds
FPR_LEVELS = (0.01, 0.05, 0.10)


def load(path, split):
    df = pd.read_csv(path, names=COLS).drop(columns=["difficulty"])
    df["category"] = df["label"].map(CATMAP)
    assert df["category"].notna().all()
    df["split"] = split
    return df


def make_preprocessor():
    num = [c for c in COLS if c not in CAT_COLS + ["label", "difficulty"]]
    return ColumnTransformer([("num", StandardScaler(), num),
                              ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CAT_COLS)])


# ---------------------------------------------------------------- new detectors
class KNNDetector(BaseDetector):
    """Mean Euclidean distance to the k nearest benign training records."""
    name = "kNN"

    def __init__(self, k=5, max_ref=10_000, seed=42):
        self.k, self.max_ref, self.seed = k, max_ref, seed

    def fit(self, X_benign, X_known_attacks=None, y_known=None):
        if len(X_benign) > self.max_ref:
            X_benign = X_benign[np.random.RandomState(self.seed).choice(len(X_benign), self.max_ref, replace=False)]
        self.nn = NearestNeighbors(n_neighbors=self.k).fit(X_benign)
        return self

    def score(self, X):
        return self.nn.kneighbors(X)[0].mean(axis=1)


class _ClassifierBase(BaseDetector):
    """Closed-set MLP classifier over Benign + known attack categories."""

    def __init__(self, seed=42):
        self.model = MLPClassifier(hidden_layer_sizes=(64,), max_iter=200, early_stopping=True,
                                   random_state=seed)

    def fit(self, X_benign, X_known_attacks=None, y_known=None):
        X = np.vstack([X_benign, X_known_attacks])
        y = np.concatenate([np.array(["Benign"] * len(X_benign)), y_known])
        self.labels_, y_int = np.unique(y, return_inverse=True)  # int labels (sklearn early-stopping bug with str)
        self.model.fit(X, y_int)
        self.benign_idx = list(self.labels_).index("Benign")
        return self


class MSPDetector(_ClassifierBase):
    """Open-set rejection by maximum softmax probability: score = 1 - max_c p(c|x)."""
    name = "MLP-MSP"

    def score(self, X):
        return 1.0 - self.model.predict_proba(X).max(axis=1)


class ClassifierNotBenignDetector(_ClassifierBase):
    """Supervised control: score = 1 - p(Benign|x)."""
    name = "MLP-Clf"

    def score(self, X):
        return 1.0 - self.model.predict_proba(X)[:, self.benign_idx]


DETECTORS = {
    "IsolationForest": IsolationForestDetector, "OneClassSVM": OneClassSVMDetector,
    "PCA-Reconstruction": PCAReconstructionDetector, "MLP-Autoencoder": MLPAutoencoderDetector,
    "kNN": KNNDetector, "Mahalanobis-BenignOnly": MahalanobisBenignOnlyDetector,
    "Prototype-Contrastive": PrototypeContrastiveDetector, "MLP-MSP": MSPDetector,
    "MLP-Clf": ClassifierNotBenignDetector,
}
LABEL_USING = {"Prototype-Contrastive", "MLP-MSP", "MLP-Clf"}


def size_kb(det):
    buf = io.BytesIO(); pickle.dump(det, buf); return buf.tell() / 1024


def metrics(s_val, s_ben, s_kno, s_unk):
    out = {}
    if len(s_kno):
        out["auroc_known"] = roc_auc_score(np.r_[np.zeros(len(s_ben)), np.ones(len(s_kno))], np.r_[s_ben, s_kno])
    y = np.r_[np.zeros(len(s_ben)), np.ones(len(s_unk))]; s = np.r_[s_ben, s_unk]
    out["auroc_unknown"] = roc_auc_score(y, s)
    out["aupr_unknown"] = average_precision_score(y, s)
    out["unknown_prevalence"] = len(s_unk) / len(y)
    for f in FPR_LEVELS:
        t = np.quantile(s_val, 1 - f); p = int(round(f * 100))
        out[f"udr_{p}"] = float(np.mean(s_unk > t))
        out[f"test_fpr_{p}"] = float(np.mean(s_ben > t))
    return out


def folds(df, setting, seed):
    """Yield (held_out_name, train_df, val_df, test_ben, test_kno, test_unk, extra_unk_groups)."""
    rng = np.random.RandomState(seed)
    cap = lambda d: d if len(d) <= EVAL_CAP else d.sample(EVAL_CAP, random_state=rng)
    if setting == "lco":
        for held in ["DoS", "Probe", "R2L", "U2R"]:
            ben = df[df.category == "Benign"]; kno = df[(df.category != "Benign") & (df.category != held)]
            ben_pool, ben_te = train_test_split(ben, test_size=0.3, random_state=seed)
            ben_fit, ben_val = train_test_split(ben_pool, test_size=VAL_FRAC, random_state=seed)
            kno_tr, kno_te = train_test_split(kno, test_size=0.3, random_state=seed, stratify=kno.category)
            yield held, ben_fit, kno_tr, ben_val, cap(ben_te), cap(kno_te), cap(df[df.category == held]), {}
    else:  # official
        tr, te = df[df.split == "train"], df[df.split == "test"]
        seen = set(tr.label)
        ben_fit, ben_val = train_test_split(tr[tr.category == "Benign"], test_size=VAL_FRAC, random_state=seed)
        kno_tr = tr[tr.category != "Benign"]
        te_ben = te[te.category == "Benign"]
        te_kno = te[(te.category != "Benign") & te.label.isin(seen)]
        te_unk = te[(te.category != "Benign") & ~te.label.isin(seen)]
        groups = {c: g for c, g in te_unk.groupby("category")}
        yield "official_novel", ben_fit, kno_tr, ben_val, te_ben, te_kno, te_unk, groups


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", required=True); ap.add_argument("--test", required=True)
    ap.add_argument("--setting", choices=["lco", "official"], required=True)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--detectors", nargs="*")
    ap.add_argument("--out", required=True)
    ap.add_argument("--budget-s", type=float, default=1e9, help="stop after this many seconds (resumable)")
    a = ap.parse_args()
    t_start = time.time()
    df = pd.concat([load(a.train, "train"), load(a.test, "test")], ignore_index=True)
    names = a.detectors or list(DETECTORS)
    done = set()
    if os.path.exists(a.out):
        d = pd.read_csv(a.out); done = set(zip(d.seed, d.held_out, d.detector))
    for seed in a.seeds:
        for held, ben_fit, kno_tr, ben_val, te_ben, te_kno, te_unk, groups in folds(df, a.setting, seed):
            todo = [n for n in names if (seed, held, n) not in done]
            if not todo:
                continue
            pre = make_preprocessor().fit(pd.concat([ben_fit, kno_tr]))   # training rows only
            T = lambda d: pre.transform(d).astype(np.float64)
            Xb, Xk, Xv = T(ben_fit), T(kno_tr), T(ben_val)
            yk = kno_tr.category.values
            Xte = np.vstack([T(te_ben), T(te_kno), T(te_unk)])
            nb, nk = len(te_ben), len(te_kno)
            for n in todo:
                if time.time() - t_start > a.budget_s:
                    print("budget reached; re-run to continue"); return
                det = DETECTORS[n](seed=seed)
                t0 = time.perf_counter(); det.fit(Xb, X_known_attacks=Xk, **({'y_known': yk} if 'y_known' in det.fit.__code__.co_varnames else {})); tr_t = time.perf_counter() - t0
                t0 = time.perf_counter(); s = det.score(Xte); inf_t = time.perf_counter() - t0
                s_val = det.score(Xv)
                m = metrics(s_val, s[:nb], s[nb:nb + nk], s[nb + nk:])
                for c, g in groups.items():   # per-category breakdown of novel types (official setting)
                    mask = te_unk.category.values == c
                    mc = metrics(s_val, s[:nb], np.array([]), s[nb + nk:][mask])
                    m[f"auroc_unknown_{c}"] = mc["auroc_unknown"]; m[f"udr_5_{c}"] = mc["udr_5"]
                    m[f"n_unknown_{c}"] = int(mask.sum())
                row = dict(setting=a.setting, seed=seed, held_out=held, detector=n,
                           uses_attack_labels=n in LABEL_USING, n_features=Xb.shape[1],
                           n_train_benign=len(Xb), n_train_known=len(Xk), n_val_benign=len(Xv),
                           n_test_benign=nb, n_test_known=nk, n_test_unknown=len(te_unk),
                           train_time_s=tr_t, infer_ms_per_sample=1000 * inf_t / len(Xte),
                           model_size_kb=size_kb(det), **m)
                new = not os.path.exists(a.out)
                with open(a.out, "a", newline="") as f:
                    w = csv.DictWriter(f, fieldnames=list(row))
                    if new: w.writeheader()
                    w.writerow(row)
                print(f"{a.setting} s={seed} {held:15s} {n:22s} AUROC={m['auroc_unknown']:.3f} "
                      f"UDR5={m['udr_5']:.3f} FPR5={m['test_fpr_5']:.3f} train={tr_t:.1f}s", flush=True)


if __name__ == "__main__":
    main()
