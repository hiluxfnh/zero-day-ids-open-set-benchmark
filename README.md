# Lightweight Open-Set Learning for Zero-Day Attack Detection in IoT Networks

**Repository:** https://github.com/hiluxfnh/zero-day-ids-open-set-benchmark

Code, results and figures for a cross-dataset, compute-constrained benchmark of CPU-only open-set detectors, evaluated on NSL-KDD and CICIoT2023 with a leave-attack-category-out protocol, five random seeds, and several operating points.

**Author:** Hilux Fokou Ngoumo, M.Sc. Information Security, Faculty of Secure Information Technologies, ITMO University, Saint Petersburg, Russia.
**Supervisor:** Prof. Sergey V. Bezzateev. **Working consultant:** Maxim Y. Fedosenko.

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
paper/      manuscript (docx + pdf)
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

## Paper figure numbers
Fig. 1 `fig2_pipeline` | Fig. 2 `fig5_ci_classes` | Fig. 3 `fig1_nsl_classes` | Fig. 4 `fig3_nsl_auroc` | Fig. 5 `fig4_nsl_udr` | Fig. 6 `fig6_ci_auroc` | Fig. 7 `fig7_ci_udr` | Fig. 8 `fig9_udr_vs_fpr` | Fig. 9 `fig8_ablation` | Fig. 10 `fig11_cross` | Fig. 11 `fig10_tradeoff`

## Citation
```
H. Fokou Ngoumo, "Lightweight Open-Set Learning for Zero-Day Attack Detection in IoT Networks:
A Cross-Dataset, Compute-Constrained Benchmark," 2026 (manuscript).
```
License: MIT.
