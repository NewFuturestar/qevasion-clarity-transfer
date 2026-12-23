"""Independent, dependency-light verification of the hierarchy recheck artifacts.

Run: python verify_artifacts.py
Reads only CSV/JSON files shipped alongside this script. No model training is needed.
"""
from pathlib import Path
import json
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
OOF = pd.read_csv(ROOT / "artifacts" / "hierarchy_oof.csv")
TEST = pd.read_csv(ROOT / "artifacts" / "hierarchy_test_predictions.csv")
META = json.loads((ROOT / "artifacts" / "hierarchy_recheck.json").read_text(encoding="utf-8-sig"))
LABELS3 = ["Clear Reply", "Ambivalent", "Clear Non-Reply"]
LABELS9 = ["Explicit", "Dodging", "Implicit", "General", "Deflection",
           "Partial/half-answer", "Declining to answer", "Claims ignorance", "Clarification"]
PARENT = {
    "Explicit": "Clear Reply",
    **{k: "Ambivalent" for k in ["Implicit", "Dodging", "General", "Deflection", "Partial/half-answer"]},
    **{k: "Clear Non-Reply" for k in ["Declining to answer", "Claims ignorance", "Clarification"]},
}

def macro_f1(y_true, y_pred, labels):
    y_true = np.asarray(y_true); y_pred = np.asarray(y_pred)
    f1s = []
    for lab in labels:
        tp = np.sum((y_true == lab) & (y_pred == lab))
        fp = np.sum((y_true != lab) & (y_pred == lab))
        fn = np.sum((y_true == lab) & (y_pred != lab))
        den = 2 * tp + fp + fn
        f1s.append(2 * tp / den if den else 0.0)
    return float(np.mean(f1s))

def metrics(y_true, y_pred, labels):
    acc = float(np.mean(np.asarray(y_true) == np.asarray(y_pred)))
    rows = []
    for lab in labels:
        tp = np.sum((np.asarray(y_true) == lab) & (np.asarray(y_pred) == lab))
        fp = np.sum((np.asarray(y_true) != lab) & (np.asarray(y_pred) == lab))
        fn = np.sum((np.asarray(y_true) == lab) & (np.asarray(y_pred) != lab))
        p = tp / (tp + fp) if tp + fp else 0.0
        r = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0
        rows.append({"label": lab, "n": int(np.sum(np.asarray(y_true) == lab)), "p": float(p), "r": float(r), "f1": float(f1)})
    return {"accuracy": acc, "macro_f1": macro_f1(y_true, y_pred, labels), "per_class": rows}

y = TEST["label_3"].tolist()
pred_direct = TEST["pred_direct"].tolist()
pred_fused = TEST["pred_fused"].tolist()
pred_bottom = [PARENT[x] for x in TEST["pred_9"].tolist()]
out = {"n_test": len(TEST), "test": {
    "coarse_direct": metrics(y, pred_direct, LABELS3),
    "fused_alpha_0.85": metrics(y, pred_fused, LABELS3),
    "argmax_nine_mapped_diagnostic": metrics(y, pred_bottom, LABELS3),
}}
out["note"]="bottom_up uses class-probability mass and equals 0.4917 per hierarchy_recheck.json; mapping only the hard pred_9 argmax is shown here as a diagnostic and is not expected to be identical."
out["gain_fused_minus_direct_test"] = out["test"]["fused_alpha_0.85"]["macro_f1"] - out["test"]["coarse_direct"]["macro_f1"]
# Paired bootstrap over the same test items (fixed predictions, resample rows).
rng = np.random.default_rng(2026)
yb = np.asarray(y); pd_ = np.asarray(pred_direct); pf = np.asarray(pred_fused)
deltas = []
for _ in range(2000):
    idx = rng.integers(0, len(yb), len(yb))
    deltas.append(macro_f1(yb[idx], pf[idx], LABELS3) - macro_f1(yb[idx], pd_[idx], LABELS3))
out["paired_bootstrap_delta_macro_f1"] = {
    "n_boot": 2000, "seed": 2026, "mean": float(np.mean(deltas)),
    "ci95": [float(np.quantile(deltas, 0.025)), float(np.quantile(deltas, 0.975))],
}
out["nine_class_oof_macro_f1"] = macro_f1(OOF["label_9"], OOF["pred_9_oof"], LABELS9)
out["n_train_oof"] = len(OOF)
out["consistency_checks"] = {
    "test_n_pairs_csv_equals_json": len(TEST) == META["counts"]["test_pairs"],
    "direct_macro_f1_matches_json_within_5e-5": abs(out["test"]["coarse_direct"]["macro_f1"] - META["test_coarse_direct"]["macro_f1"]) < 5e-5,
    "fused_macro_f1_matches_json_within_5e-5": abs(out["test"]["fused_alpha_0.85"]["macro_f1"] - META["test_fused_selected"]["macro_f1"]) < 5e-5,
}
(ROOT / "artifacts" / "verification_summary.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
print(json.dumps({k: out[k] for k in ["n_test", "gain_fused_minus_direct_test", "paired_bootstrap_delta_macro_f1", "nine_class_oof_macro_f1", "n_train_oof", "consistency_checks"]}, ensure_ascii=False, indent=2))
print({k: round(v["macro_f1"], 4) for k, v in out["test"].items()})
