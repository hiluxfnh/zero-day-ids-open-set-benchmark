# Lightweight Open-Set Learning for Zero-Day Attack Detection in IoT Networks

**Repository:** https://github.com/hiluxfnh/zero-day-ids-open-set-benchmark

Code, results and figures for a cross-dataset, compute-constrained benchmark of CPU-only open-set detectors, evaluated on NSL-KDD and CICIoT2023 with a leave-attack-category-out protocol, five random seeds, and several operating points.

**Author:** Hilux Fokou Ngoumo, M.Sc. Information Security, Faculty of Secure Information Technologies, ITMO University, Saint Petersburg, Russia.
**Supervisor:** Prof. Sergey V. Bezzateev. **Working consultant:** Maxim Y. Fedosenko.


## ICISSP 2027 paper (NSL-KDD, camera-ready)

H. Fokou Ngoumo and M. Patidar, "Lightweight Open-Set Learning for Zero-Day Network Intrusion Detection: A Compute-Constrained Benchmark on NSL-KDD," in *Proc. ICISSP 2027* (accepted as a short paper; to appear, SCITEPRESS).

The camera-ready version re-ran the NSL-KDD study with stricter controls:
preprocessing fit on training rows only, thresholds calibrated on a benign validation split,
a second zero-day setting (official KDDTest+ novel attack types), and extra baselines
(kNN distance; MLP classifier with max-softmax rejection; MLP classifier 1 - p(benign)).

| Detector | LCO AUROC | Official AUROC | LCO UDR@5% | Train s | ms/record | KB |
|---|---|---|---|---|---|---|
| IsolationForest | 0.892 ± 0.008 | 0.944 ± 0.005 | 0.478 | 0.243 | 0.0048 | 730.5 |
| OneClassSVM | 0.877 ± 0.006 | 0.853 ± 0.007 | 0.701 | 0.111 | 0.0208 | 204.2 |
| PCA-Reconstruction | 0.917 ± 0.002 | 0.936 ± 0.002 | 0.493 | 0.027 | 0.0011 | 22.1 |
| MLP-Autoencoder | 0.929 ± 0.011 | 0.911 ± 0.027 | 0.661 | 3.054 | 0.0013 | 204.7 |
| kNN | 0.946 ± 0.002 | 0.907 ± 0.007 | 0.808 | 0.005 | 0.0917 | 9402.9 |
| Mahalanobis-BenignOnly | 0.944 ± 0.007 | 0.921 ± 0.005 | 0.691 | 0.119 | 0.0317 | 228.9 |
| Prototype-Contrastive | 0.950 ± 0.002 | 0.928 ± 0.002 | 0.678 | 0.264 | 0.1240 | 231.8 |
| MLP-MSP | 0.679 ± 0.066 | 0.803 ± 0.035 | 0.256 | 14.443 | 0.0007 | 196.6 |
| MLP-Clf | 0.831 ± 0.018 | 0.848 ± 0.039 | 0.568 | 14.935 | 0.0007 | 196.7 |

Files: `src/run_camera_ready.py`, `src/make_camera_ready_figs.py`, `results/camera_ready/` (per-run CSVs + `summary_camera_ready.json`), `figures/camera_ready/`.

```bash
cd src
python run_camera_ready.py --train ../data/nslkdd/KDDTrain+.txt --test ../data/nslkdd/KDDTest+.txt --setting lco      --out ../results/camera_ready/lco.csv
python run_camera_ready.py --train ../data/nslkdd/KDDTrain+.txt --test ../data/nslkdd/KDDTest+.txt --setting official --out ../results/camera_ready/official.csv
python make_camera_ready_figs.py ../results/camera_ready ../figures/camera_ready
```
Both runs are resumable (`--budget-s` stops early; re-run to continue). Total runtime is under 30 minutes on a 2-core CPU.

The sections below describe the extended cross-dataset study (NSL-KDD + CICIoT2023), which is a separate manuscript in preparation.

## Headline findings
1. Rankings are stable across seeds (std of mean AUROC <= 0.010) but **do not transfer across datasets**: the prototype detector ties for first on NSL-KDD and is last on CICIoT2023.
2. A per-class-covariance variant does **not** fix it. Removing the known-attack prototypes does: a benign-only Mahalanobis detector reaches 0.845 on CICIoT2023, so known-attack prototypes absorb unseen attacks that resemble them.
3. Benign-only models are the robust choice; PCA-Reconstruction is the cheapest.

Mean zero-day AUROC (mean ± std over 5 seeds of the category mean):

| Detector | NSL-KDD AUROC (unknown) | CICIoT2023 AUROC (unknown) | Train s (CIC) | ms/sample (CIC) | KB (CIC) |
|---|---|---|---|---|---|
| Isolation Forest | 0.892 ± 0.002 | 0.791 ± 0.007 | 0.281 | 0.0043 | 994.8 |
| One-Class SVM | 0.870 ± 0.005 | 0.696 ± 0.010 | 0.088 | 0.0167 | 80.0 |
| PCA-Reconstruction | 0.932 ± 0.004 | 0.795 ± 0.002 | 0.016 | 0.0006 | 5.0 |
| MLP-Autoencoder | 0.951 ± 0.002 | 0.835 ± 0.005 | 11.420 | 0.0009 | 95.0 |
| Prototype-Contrastive | 0.949 ± 0.003 | 0.430 ± 0.009 | 2.663 | 0.0348 | 37.1 |
| Proto.-PerClassCov (variant) | 0.849 ± 0.006 | 0.442 ± 0.007 | 1.593 | 0.0366 | 119.3 |
| Mahalanobis-Benign (ablation) | 0.940 ± 0.008 | 0.845 ± 0.008 | 0.012 | 0.0047 | 34.3 |

![Ablation](figures/fig8_ablation.png)

## Layout
```
src/        data_prep.py, open_set_methods.py, evaluate.py, run_multiseed.py, build_cache.py
scripts/    stats.py (aggregate results), make_figs.py (figures)
results/    multiseed_nslkdd.csv, multiseed_ciciot2023.csv, summary_stats.json
figures/    paper figures (see mapping below)
docs/       METHODOLOGY.md - how the research was carried out
data/       dataset download instructions (data not redistributed)
legacy/     earlier single-seed version (kept for traceability)
```

## Reproduce
```bash
pip install -r src/requirements.txt
cd src
# 1. one-time: build feature caches (CICIoT2023: 18% sample, seed 42)
python build_cache.py ../data/nslkdd/KDDTrain+.txt ../data/nslkdd/KDDTest+.txt ../data/ciciot2023/csv ../cache
# 2. run all seeds/categories/detectors (resumable: re-run until it finishes)
python run_multiseed.py --dataset nslkdd     --cache ../cache/X_nsl.npy    ../cache/cat_nsl.npy    --out ../results/multiseed_nslkdd.csv
python run_multiseed.py --dataset ciciot2023 --cache ../cache/X_ciciot.npy ../cache/cat_ciciot.npy --out ../results/multiseed_ciciot2023.csv
# 3. aggregate and plot (run from the folder holding cache/ and results/ as res/)
python ../scripts/stats.py && python ../scripts/make_figs.py
```
`--detectors` and `--categories` restrict a run; `--seeds` changes the seed list. The scripts in `scripts/` expect `res/multiseed_*.csv` and `*.npy` in the working directory; adjust the paths at the top if you organise files differently.

## Citation
```
H. Fokou Ngoumo, "Lightweight Open-Set Learning for Zero-Day Attack Detection in IoT Networks:
A Cross-Dataset, Compute-Constrained Benchmark," 2026 (manuscript).
```
License: MIT.
