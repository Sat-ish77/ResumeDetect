"""ResumeDetect: re-test the TF-IDF + XGBoost baseline
on the paraphrased resumes.

Same setup as train_baseline.py, per fold: train on the original train
folds (fold != k), then predict TWO test sets with the same model:
  (a) the original test-fold rows (fold == k)
  (b) the paraphrased test-fold AI rows (fold == k) plus the original
      authentic test-fold rows (authentic resumes were not paraphrased)
So the drop is measured on identical resumes.

Output: results/paraphrase_baseline.json
Run with the project venv:
  ../hidden_files/venv/bin/python paraphrase_test_baseline.py
"""

import json
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.utils.class_weight import compute_sample_weight
from xgboost import XGBClassifier

BASE = Path(__file__).parent
CORPUS = BASE / "corpus"
PARA = BASE / "results" / "paraphrased" / "paraphrased.jsonl"
OUT = BASE / "results" / "paraphrase_baseline.json"

CLASSES = ["authentic", "ai_generated", "ai_enhanced"]
CLS2IDX = {c: i for i, c in enumerate(CLASSES)}
SEED = 42


def load_original():
    folds = json.loads((CORPUS / "folds.json").read_text(encoding="utf-8"))
    rows = []
    for line in open(CORPUS / "authentic_it_engineering.jsonl",
                     encoding="utf-8"):
        r = json.loads(line)
        rows.append({"id": r["id"], "text": r["text"],
                     "label": "authentic", "fold": folds[r["id"]]})
    for line in open(CORPUS / "generated" / "ai_generated.jsonl",
                     encoding="utf-8"):
        r = json.loads(line)
        rows.append({"id": r["id"], "text": r["text"],
                     "label": "ai_generated", "fold": int(r["fold"])})
    for line in open(CORPUS / "enhanced" / "ai_enhanced.jsonl",
                     encoding="utf-8"):
        r = json.loads(line)
        rows.append({"id": r["id"], "text": r["text"],
                     "label": "ai_enhanced", "fold": int(r["fold"])})
    return rows


def load_paraphrased():
    rows = []
    for line in open(PARA, encoding="utf-8"):
        r = json.loads(line)
        rows.append({"id": r["original_id"], "text": r["text"],
                     "label": r["true_class"], "fold": int(r["fold"])})
    return rows


def metrics(y_true, y_pred):
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1, 2])
    rec = {}
    for i, name in enumerate(CLASSES):
        rec[name] = (float(cm[i, i] / cm[i].sum())
                     if cm[i].sum() else None)
    bin_acc = accuracy_score((np.array(y_true) > 0).astype(int),
                             (np.array(y_pred) > 0).astype(int))
    return {"accuracy": float(accuracy_score(y_true, y_pred)),
            "macro_f1": float(f1_score(y_true, y_pred, average="macro",
                                       zero_division=0)),
            "binary_accuracy": float(bin_acc),
            "per_class_recall": rec,
            "confusion_matrix": cm.tolist()}


def main():
    orig = load_original()
    para = load_paraphrased()
    print(f"original rows: {len(orig)}, paraphrased rows: {len(para)}",
          flush=True)
    assert len(para) == 216, f"expected 216 paraphrased rows, got {len(para)}"
    para_by_id = {r["id"]: r for r in para}

    per_fold = []
    for k in range(5):
        train = [r for r in orig if r["fold"] != k]
        test_orig = [r for r in orig if r["fold"] == k]
        # paraphrased test set: AI rows replaced by their paraphrase,
        # authentic rows unchanged (they were never paraphrased)
        test_para = []
        for r in test_orig:
            if r["label"] == "authentic":
                test_para.append(r)
            else:
                test_para.append(para_by_id[r["id"]])
        assert len(test_orig) == len(test_para)

        vec = TfidfVectorizer(ngram_range=(1, 2), max_features=50000,
                              min_df=2, sublinear_tf=True)
        X_train = vec.fit_transform([r["text"] for r in train])
        clf = XGBClassifier(
            n_estimators=400, max_depth=6, learning_rate=0.1,
            subsample=0.9, colsample_bytree=0.9, tree_method="hist",
            eval_metric="mlogloss", random_state=SEED, n_jobs=2)
        weights = compute_sample_weight(
            "balanced", [CLS2IDX[r["label"]] for r in train])
        clf.fit(X_train, [CLS2IDX[r["label"]] for r in train],
                sample_weight=weights)

        y_o = [CLS2IDX[r["label"]] for r in test_orig]
        y_p = [CLS2IDX[r["label"]] for r in test_para]
        pred_o = clf.predict(vec.transform([r["text"] for r in test_orig]))
        pred_p = clf.predict(vec.transform([r["text"] for r in test_para]))
        m_o, m_p = metrics(y_o, pred_o.tolist()), metrics(y_p, pred_p.tolist())
        per_fold.append({"fold": k, "n_test": len(test_orig),
                         "original": m_o, "paraphrased": m_p})
        print(f"fold {k}: original acc={m_o['accuracy']:.4f} "
              f"gen_rec={m_o['per_class_recall']['ai_generated']:.3f} "
              f"enh_rec={m_o['per_class_recall']['ai_enhanced']:.3f} "
              f"bin={m_o['binary_accuracy']:.4f} | paraphrased "
              f"acc={m_p['accuracy']:.4f} "
              f"gen_rec={m_p['per_class_recall']['ai_generated']:.3f} "
              f"enh_rec={m_p['per_class_recall']['ai_enhanced']:.3f} "
              f"bin={m_p['binary_accuracy']:.4f}", flush=True)

    # pooled over folds: sum confusion matrices
    def pooled(key):
        cm = np.zeros((3, 3), dtype=int)
        for f in per_fold:
            cm += np.array(f[key]["confusion_matrix"])
        y_t, y_p = [], []
        # rebuild label lists from the confusion matrix alone is not
        # possible, so pooled accuracy comes from the summed matrix
        acc = float(np.trace(cm) / cm.sum())
        rec = {name: float(cm[i, i] / cm[i].sum())
               for i, name in enumerate(CLASSES)}
        # binary accuracy from the summed matrix: authentic row/col 0
        # vs everything else
        bin_correct = cm[0, 0] + cm[1:, 1:].sum()
        bin_acc = float(bin_correct / cm.sum())
        return {"accuracy": acc, "per_class_recall": rec,
                "binary_accuracy": bin_acc,
                "confusion_matrix": cm.tolist(),
                "n": int(cm.sum())}

    out = {"model": "TF-IDF + XGBoost baseline (same setup as "
                    "train_baseline.py)",
           "per_fold": per_fold,
           "pooled_original": pooled("original"),
           "pooled_paraphrased": pooled("paraphrased")}
    OUT.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nsaved {OUT}")
    print("pooled original:    ", json.dumps(out["pooled_original"]))
    print("pooled paraphrased: ", json.dumps(out["pooled_paraphrased"]))


if __name__ == "__main__":
    main()
