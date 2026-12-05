"""Aggregate camera-ready results and draw the paper figures (no in-plot titles)."""
import json, sys, os
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

R = sys.argv[1] if len(sys.argv) > 1 else "../results/camera_ready"
F = sys.argv[2] if len(sys.argv) > 2 else "../figures/camera_ready"
os.makedirs(F, exist_ok=True)
plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"],
                     "font.size": 8, "axes.linewidth": 0.6, "savefig.dpi": 300})
ORDER = ["IsolationForest", "OneClassSVM", "PCA-Reconstruction", "MLP-Autoencoder", "kNN",
         "Mahalanobis-BenignOnly", "Prototype-Contrastive", "MLP-MSP", "MLP-Clf"]
SHORT = dict(zip(ORDER, ["IF", "OC-SVM", "PCA", "MLP-AE", "kNN", "Maha-B", "Proto-C", "MSP", "Clf"]))
LABEL = {"Prototype-Contrastive", "MLP-MSP", "MLP-Clf"}
lco = pd.read_csv(f"{R}/lco.csv"); off = pd.read_csv(f"{R}/official.csv")

summary = {}
for name, d in [("lco", lco), ("official", off)]:
    s = {}
    for det in ORDER:
        x = d[d.detector == det]
        per_seed = x.groupby("seed").mean(numeric_only=True)
        e = {k: float(per_seed[k].mean()) for k in ["auroc_unknown", "aupr_unknown", "udr_1", "udr_5", "udr_10",
                                                     "test_fpr_1", "test_fpr_5", "test_fpr_10", "auroc_known",
                                                     "train_time_s", "infer_ms_per_sample", "model_size_kb"]}
        e["auroc_unknown_std"] = float(per_seed["auroc_unknown"].std())
        e["udr_5_std"] = float(per_seed["udr_5"].std())
        e["aupr_unknown_std"] = float(per_seed["aupr_unknown"].std())
        if name == "lco":
            e["per_category_auroc"] = x.groupby("held_out").auroc_unknown.mean().round(4).to_dict()
            e["per_category_auroc_std"] = x.groupby("held_out").auroc_unknown.std().round(4).to_dict()
            e["per_category_udr5"] = x.groupby("held_out").udr_5.mean().round(4).to_dict()
        else:
            e["per_category_auroc"] = {c: float(x[f"auroc_unknown_{c}"].mean()) for c in ["DoS", "Probe", "R2L", "U2R"]}
            e["per_category_udr5"] = {c: float(x[f"udr_5_{c}"].mean()) for c in ["DoS", "Probe", "R2L", "U2R"]}
        s[det] = e
    summary[name] = s
json.dump(summary, open(f"{R}/summary_camera_ready.json", "w"), indent=1)

# ---- Figure 1: pipeline (full text width, one row) -------------------------------
fig, ax = plt.subplots(figsize=(6.9, 1.25)); ax.set_xlim(0, 30); ax.set_ylim(0, 4.2); ax.axis("off")
def box(x, t, fc="#eef2f7", w=4.3):
    ax.add_patch(FancyBboxPatch((x, 0.35), w, 3.5, boxstyle="round,pad=0.05,rounding_size=0.25", fc=fc, ec="#33475b", lw=0.6))
    ax.text(x + w / 2, 2.1, t, ha="center", va="center", fontsize=6.4, linespacing=1.25)
steps = ["NSL-KDD\nKDDTrain+ and\nKDDTest+ records",
         "Zero-day split\nLCO: hold out one\nof four categories\nOfficial: 17 novel\nKDDTest+ types",
         "Partition into\ntrain, benign\nvalidation and test\n(seed-dependent)",
         "Fit encoder and\nscaler on training\nrows only; fit\n9 detectors",
         "Set thresholds at\n1, 5, 10% FPR on\nbenign validation\nscores",
         "Score test set:\nAUROC, AUPR, UDR,\nrealised FPR, train\ntime, latency, size"]
xs = [0.1 + i * 5.0 for i in range(6)]
for i, (x, t) in enumerate(zip(xs, steps)):
    box(x, t, fc="#f7f1e6" if i == 5 else "#eef2f7")
    if i < 5:
        ax.annotate("", (xs[i + 1], 2.1), (x + 4.3, 2.1), arrowprops=dict(arrowstyle="-|>", lw=0.7, color="#33475b", mutation_scale=7))
fig.tight_layout(pad=0.05); fig.savefig(f"{F}/fig1_pipeline.png"); plt.close(fig)

# ---- Figure 2: accuracy vs inference cost (LCO) ---------------------------------
fig, ax = plt.subplots(figsize=(3.3, 2.35))
for det in ORDER:
    e = summary["lco"][det]; o = summary["official"][det]
    c = "#c0392b" if det in LABEL else "#1f5f8b"
    ax.scatter(e["infer_ms_per_sample"], e["auroc_unknown"], s=12 + 2.2 * np.sqrt(e["model_size_kb"]),
               c=c, alpha=0.75, edgecolors="k", linewidths=0.4, zorder=3)
    ax.scatter(o["infer_ms_per_sample"], o["auroc_unknown"], marker="x", c=c, s=14, linewidths=0.8, zorder=3)
    ax.plot([e["infer_ms_per_sample"], o["infer_ms_per_sample"]], [e["auroc_unknown"], o["auroc_unknown"]],
            c=c, lw=0.4, alpha=0.6)
    dy = {"kNN": -0.034, "Maha-B": -0.022, "Proto-C": 0.014, "PCA": -0.022, "MLP-AE": 0.012}.get(SHORT[det], 0.012)
    ax.annotate(SHORT[det], (e["infer_ms_per_sample"], e["auroc_unknown"] + dy), fontsize=6.3, ha="center")
ax.set_xscale("log"); ax.set_xlabel("Inference latency (ms per record, log scale)")
ax.set_ylabel("Mean zero-day AUROC"); ax.set_ylim(0.64, 1.0); ax.grid(alpha=0.3, lw=0.4)
from matplotlib.lines import Line2D
ax.legend(handles=[Line2D([], [], marker="o", ls="", c="#1f5f8b", label="benign-only"),
                   Line2D([], [], marker="o", ls="", c="#c0392b", label="uses attack labels"),
                   Line2D([], [], marker="o", ls="", mfc="none", c="grey", label="LCO (size = model KB)"),
                   Line2D([], [], marker="x", ls="", c="grey", label="official split")],
          fontsize=5.8, loc="lower right", frameon=True, framealpha=0.9)
fig.tight_layout(pad=0.2); fig.savefig(f"{F}/fig2_accuracy_cost.png"); plt.close(fig)
print("ok")
