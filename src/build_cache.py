"""Build fast-loading .npy caches (features + category labels) for both datasets.
Usage: python build_cache.py <nslkdd_train> <nslkdd_test> <ciciot_csv_dir> <out_dir>"""
import sys, os, numpy as np
from data_prep import *
tr, te, cic, out = sys.argv[1:5]; os.makedirs(out, exist_ok=True)
X, c, _ = featurize_ciciot2023(load_ciciot2023_sampled(cic, frac_per_file=0.18))
np.save(f"{out}/X_ciciot.npy", X.astype(np.float32)); np.save(f"{out}/cat_ciciot.npy", np.asarray(c, dtype=str))
X, c, _ = featurize_nslkdd(load_nslkdd(tr, te))
np.save(f"{out}/X_nsl.npy", X.astype(np.float32)); np.save(f"{out}/cat_nsl.npy", np.asarray(c, dtype=str))
