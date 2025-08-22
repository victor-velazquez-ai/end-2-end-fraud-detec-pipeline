
from typing import Dict, Optional, Tuple
import numpy as np
from sklearn.metrics import (
    classification_report, roc_auc_score, average_precision_score,
    precision_recall_curve, roc_curve
)

def compute_threshold_by_f1(y_true, y_proba) -> Tuple[float, Dict]:
    precision, recall, thresholds = precision_recall_curve(y_true, y_proba)
    # thresholds length is len(precision)-1
    f1 = 2 * (precision[:-1] * recall[:-1]) / (precision[:-1] + recall[:-1] + 1e-9)
    idx = int(np.argmax(f1))
    thr = float(thresholds[idx])
    return thr, {
        "best_f1": float(np.max(f1)),
        "precision": float(precision[idx]),
        "recall": float(recall[idx]),
    }

def summarize_classification(y_true, y_pred, y_proba) -> Dict:
    return {
        "roc_auc": float(roc_auc_score(y_true, y_proba)),
        "pr_auc": float(average_precision_score(y_true, y_proba)),
        "report": classification_report(y_true, y_pred, output_dict=True)
    }
