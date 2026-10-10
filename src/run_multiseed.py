"""Multi-seed leave-category-out benchmark (resumable, chunk-friendly).

Each seed changes: the benign/known train-test split, every detector's random
state, and the evaluation subsample. Results are appended row by row to a CSV;
existing (dataset, seed, held_out, detector) rows are skipped, so the script can
be re-run until complete.

  python run_multiseed.py --dataset ciciot2023 --cache X.npy cat.npy \\
         --seeds 0 1 2 3 4 --out results/multiseed_ciciot2023.csv
Without --cache the dataset is loaded from --nslkdd-train/--nslkdd-test or --ciciot-dir.
"""
from __future__ import annotations
import argparse, os, time, csv
import numpy as np
from sklearn.model_selection import train_test_split
from data_prep import (load_nslkdd, featurize_nslkdd, load_ciciot2023_sampled,
                       featurize_ciciot2023)
from open_set_methods import ALL_DETECTORS, make_detector, profile_detector
from evaluate import evaluate_split

EVAL_CAP = 50_000  # max rows per evaluation group (benign / known / unknown); documented in paper


def subsample(X, n, rng):
    return X if len(X) <= n else X[rng.choice(len(X), n, replace=False)]


def load(args):
    if args.cache:
        return np.load(args.cache[0]).astype(np.float64), np.load(args.cache[1])
    if args.dataset == "nslkdd":
        X, c, _ = featurize_nslkdd(load_nslkdd(args.nslkdd_train, args.nslkdd_test))
    else:
        X, c, _ = featurize_ciciot2023(load_ciciot2023_sampled(args.ciciot_dir, frac_per_file=args.sample_frac))
    return X, np.asarray(c)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--cache", nargs=2)
    ap.add_argument("--nslkdd-train"); ap.add_argument("--nslkdd-test")
    ap.add_argument("--ciciot-dir"); ap.add_argument("--sample-frac", type=float, default=0.18)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--categories", nargs="*"); ap.add_argument("--detectors", nargs="*")
    ap.add_argument("--min-category-count", type=int, default=30)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    X, cats = load(a)
    names = a.detectors or list(ALL_DETECTORS)
    unknown_cats = [c for c in np.unique(cats) if c != "Benign" and (not a.categories or c in a.categories)]
    done = set()
    if os.path.exists(a.out):
        import pandas as pd
        d = pd.read_csv(a.out)
        done = set(zip(d.seed, d.held_out_category, d.detector))
    writer = None
    for seed in a.seeds:
        for held in unknown_cats:
            if (cats == held).sum() < a.min_category_count:
                continue
            todo = [n for n in names if (seed, held, n) not in done]
            if not todo:
                continue
            rng = np.random.RandomState(seed)
            ben, kno, unk = cats == "Benign", (cats != "Benign") & (cats != held), cats == held
            Xb_tr, Xb_te = train_test_split(X[ben], test_size=0.3, random_state=seed)
            Xk_tr, Xk_te, yk_tr, _ = train_test_split(X[kno], cats[kno], test_size=0.3, random_state=seed)
            Xb_te, Xk_te, Xu = (subsample(Z, EVAL_CAP, rng) for Z in (Xb_te, Xk_te, X[unk]))
            Xte = np.vstack([Xb_te, Xk_te, Xu]); nb, nk = len(Xb_te), len(Xk_te)
            for n in todo:
                t0 = time.time()
                det = make_detector(n, seed)
                kw = {"X_known_attacks": Xk_tr}
                if n.startswith("Prototype") or n.startswith("Mahalanobis"):
                    kw["y_known"] = yk_tr
                prof = profile_detector(det, Xb_tr, Xte, **kw)
                s = prof["scores"]
                m = evaluate_split(s[:nb], s[nb:nb + nk], s[nb + nk:])
                row = dict(dataset=a.dataset, seed=seed, held_out_category=held, detector=n,
                           n_unknown_total=int(unk.sum()), train_time_s=prof["train_time_s"],
                           infer_time_per_sample_ms=prof["infer_time_per_sample_ms"],
                           model_size_kb=prof["model_size_kb"], **m)
                new = not os.path.exists(a.out)
                with open(a.out, "a", newline="") as f:
                    w = csv.DictWriter(f, fieldnames=list(row)); 
                    if new: w.writeheader()
                    w.writerow(row)
                print(f"seed={seed} {held:10s} {n:22s} AUROC_u={m['auroc_unknown']:.3f} "
                      f"UDR5={m['udr_at_5pct_fpr']:.3f} ({time.time()-t0:.1f}s)", flush=True)

if __name__ == "__main__":
    main()
