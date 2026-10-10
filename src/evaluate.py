"""Metrics for the leave-category-out open-set / zero-day evaluation.

AUROC_known / AUROC_unknown : benign vs known attacks / benign vs the held-out
    ("zero-day") category.
AUPR_unknown : average precision, held-out category as positive class.
UDR@x%FPR : recall on the held-out category at the threshold calibrated so that
    x% of benign test traffic is flagged (x = 1, 5, 10).
"""
from __future__ import annotations
import numpy as np
from sklearn.metrics import roc_auc_score, average_precision_score

FPR_LEVELS = (0.01, 0.05, 0.10)


def threshold_at_fpr(benign_scores, target_fpr=0.05):
    return np.quantile(benign_scores, 1 - target_fpr)


def evaluate_split(scores_benign, scores_known_attack, scores_unknown_attack, fpr_levels=FPR_LEVELS):
    y_k = np.concatenate([np.zeros(len(scores_benign)), np.ones(len(scores_known_attack))])
    s_k = np.concatenate([scores_benign, scores_known_attack])
    auroc_known = roc_auc_score(y_k, s_k) if len(scores_known_attack) else float("nan")
    y_u = np.concatenate([np.zeros(len(scores_benign)), np.ones(len(scores_unknown_attack))])
    s_u = np.concatenate([scores_benign, scores_unknown_attack])
    out = {
        "auroc_known": auroc_known,
        "auroc_unknown": roc_auc_score(y_u, s_u) if len(scores_unknown_attack) else float("nan"),
        "aupr_unknown": average_precision_score(y_u, s_u) if len(scores_unknown_attack) else float("nan"),
    }
    for f in fpr_levels:
        t = threshold_at_fpr(scores_benign, f)
        pct = int(round(f * 100))
        out[f"udr_at_{pct}pct_fpr"] = float(np.mean(scores_unknown_attack >= t))
        out[f"actual_fpr_at_{pct}pct"] = float(np.mean(scores_benign >= t))
    return out
