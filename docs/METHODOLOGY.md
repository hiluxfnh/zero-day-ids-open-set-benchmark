# How the research was carried out

## 1. Problem
Supervised IDS models only recognise attacks seen in training; zero-day attacks are unseen by definition. The study asks which lightweight, CPU-only detectors best flag unseen attack categories, how much they cost to run, and whether the answer holds on a second dataset.

## 2. Protocol: leave-attack-category-out, five seeds
For every attack category C and every seed s in {0,...,4}:
1. Withhold all of C from training (C plays the zero-day attack).
2. Split benign traffic and the remaining (known) attack data 70/30 into train/test with `random_state=s`.
3. Cap each test group (benign, known, unknown) at 50,000 randomly chosen rows to bound scoring time.
4. Fit each detector on the training portion only (benign, plus known attacks for prototype methods) with random state s.
5. Score the test set; record metrics and cost.

## 3. Datasets
| Dataset | Rows | Categories held out one at a time |
|---|---|---|
| NSL-KDD (Train+ and Test+ pooled) | 148,517 | DoS, Probe, R2L, U2R |
| CICIoT2023 (18% random sample per partition, seed 42, streamed in chunks) | 916,246 | DDoS, DoS, Recon, Web, BruteForce, Spoofing, Mirai |

CICIoT2023's 34 labels map to 7 categories plus Benign (`src/data_prep.py`). Features are standardised. Rows with an unmapped label (2 corrupt rows in our copy) are dropped with a warning.

## 4. Detectors (scikit-learn/NumPy only)
Isolation Forest (100 trees); One-Class SVM (RBF, nu=0.05, 4,000-row training cap); PCA-Reconstruction (95% variance); MLP-Autoencoder (32-8-32, early stopping); Prototype-Contrastive (per-class centroids, one Ledoit-Wolf covariance shared over known data, nearest-prototype Mahalanobis score). Diagnostic variants: Prototype-PerClassCov (own covariance per class) and Mahalanobis-BenignOnly (benign centroid and covariance only).

## 5. Metrics
AUROC (known and unknown), AUPR (unknown), UDR (recall on the held-out category) at thresholds giving 1%, 5%, 10% benign FPR, training time, per-sample latency, pickled model size.

## 6. What changed relative to the first (single-seed) version
- Added seeds 0-4 and standard deviations; added AUPR and three FPR levels.
- The first version attributed the prototype collapse to shared covariance under class imbalance. Two added variants refuted that: per-class covariance did not help, removing attack prototypes did. The paper reports this correction.
- The CICIoT2023 loader now reproducibly yields 916,246 rows (the earlier draft quoted a different sample size from an earlier loading procedure), so all CICIoT2023 numbers were regenerated.

## 7. Limitations
One fixed CICIoT2023 sample; test groups capped at 50,000 rows; two small categories (BruteForce 275, Web 467 rows); category-level holdouts can resemble known categories; hyperparameters not tuned; timings from a 2-core shared environment; the prototype explanation is post hoc.
