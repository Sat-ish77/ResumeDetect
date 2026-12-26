"""ResumeDetect - Step 3: the TF-IDF + XGBoost baseline.

This reproduces the classic baseline from the proposal (Loizidou et al.
reported 95.29% in-domain accuracy with TF-IDF + XGBoost on their data).
Our problem is harder in one way and different in another: we have THREE
classes (authentic / ai_generated / ai_enhanced), not two, and our texts
are resumes, not their dataset. So the headline number to compare loosely
against 95.29% is the binary view (authentic vs any AI), which this script
also reports. The 3-class numbers are the real baseline for our project.

Evaluation is 5-fold cross-validation using the folds fixed in Step 1
(corpus/folds.json and the fold field on every AI row). Folds are split
BY SOURCE RESUME: an authentic resume and its enhanced versions are
always in the same fold, so the model never trains on one version of a
resume and gets tested on another version of the same resume. That would
leak and inflate the score.

Features: TF-IDF over word 1-2 grams, fit on the training folds only.
Model: XGBoost gradient-boosted trees, balanced class weights (the
classes are unequal: 238 authentic, 180 enhanced, 36 generated).

Outputs:
  results/baseline_results.json - every number, per fold and averaged
  a printed summary table

Run with the project venv:
  ../hidden_files/venv/bin/python train_baseline.py
"""

import json
from collections import Counter
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix, f1_score)
from sklearn.utils.class_weight import compute_sample_weight
from xgboost import XGBClassifier

BASE = Path(__file__).parent
CORPUS = BASE / "corpus"
RESULTS = BASE / "results" / "baseline_results.json"

CLASSES = ["authentic", "ai_generated", "ai_enhanced"]
CLS2IDX = {c: i for i, c in enumerate(CLASSES)}
SEED = 42


def load_corpus():
    """All 454 resumes as (text, label, fold) rows."""
    folds = json.loads((CORPUS / "folds.json").read_text(encoding="utf-8"))
    rows = []
    for line in open(CORPUS / "authentic_it_engineering.jsonl",
                     encoding="utf-8"):
        r = json.loads(line)
        rows.append((r["text"], "authentic", folds[r["id"]]))
    for line in open(CORPUS / "generated" / "ai_generated.jsonl",
                     encoding="utf-8"):
        r = json.loads(line)
        rows.append((r["text"], "ai_generated", r["fold"]))
    for line in open(CORPUS / "enhanced" / "ai_enhanced.jsonl",
                     encoding="utf-8"):
        r = json.loads(line)
        rows.append((r["text"], "ai_enhanced", r["fold"]))
    return rows


def main():
    rows = load_corpus()
    texts = np.array([t for t, _, _ in rows])
    y = np.array([CLS2IDX[label] for _, label, _ in rows])
    fold_id = np.array([f for _, _, f in rows])
    print(f"corpus: {len(rows)} resumes, "
          f"classes: {dict(Counter(y))} "
          f"(0=authentic, 1=ai_generated, 2=ai_enhanced)")

    per_fold = []
    total_cm = np.zeros((3, 3), dtype=int)
    for k in range(5):
        train = fold_id != k
        test = fold_id == k
        vec = TfidfVectorizer(ngram_range=(1, 2), max_features=50000,
                              min_df=2, sublinear_tf=True)
        X_train = vec.fit_transform(texts[train])
        X_test = vec.transform(texts[test])
        clf = XGBClassifier(
            n_estimators=400, max_depth=6, learning_rate=0.1,
            subsample=0.9, colsample_bytree=0.9, tree_method="hist",
            eval_metric="mlogloss", random_state=SEED, n_jobs=2)
        weights = compute_sample_weight("balanced", y[train])
        clf.fit(X_train, y[train], sample_weight=weights)
        pred = clf.predict(X_test)

        acc = accuracy_score(y[test], pred)
        macro_f1 = f1_score(y[test], pred, average="macro",
                            zero_division=0)
        # binary view: authentic (0) vs any AI (1 or 2)
        bin_acc = accuracy_score((y[test] > 0).astype(int),
                                 (pred > 0).astype(int))
        cm = confusion_matrix(y[test], pred, labels=[0, 1, 2])
        total_cm += cm
        per_fold.append({"fold": k, "n_test": int(test.sum()),
                         "accuracy": acc, "macro_f1": macro_f1,
                         "binary_accuracy": bin_acc,
                         "confusion_matrix": cm.tolist()})
        print(f"fold {k}: n={int(test.sum())} acc={acc:.4f} "
              f"macroF1={macro_f1:.4f} binary_acc={bin_acc:.4f}")

    accs = np.array([f["accuracy"] for f in per_fold])
    f1s = np.array([f["macro_f1"] for f in per_fold])
    bins = np.array([f["binary_accuracy"] for f in per_fold])
    print("\n=== BASELINE (TF-IDF + XGBoost), 5-fold mean +/- std ===")
    print(f"3-class accuracy : {accs.mean():.4f} +/- {accs.std():.4f}")
    print(f"3-class macro F1 : {f1s.mean():.4f} +/- {f1s.std():.4f}")
    print(f"binary accuracy  : {bins.mean():.4f} +/- {bins.std():.4f} "
          f"(authentic vs any AI; Loizidou et al. reported 0.9529 "
          f"in-domain on their data)")
    print("\nconfusion matrix, all folds summed "
          "(rows = true class, cols = predicted):")
    print("              pred_auth  pred_gen  pred_enh")
    for name, row in zip(CLASSES, total_cm):
        print(f"{name:>13} {row[0]:>9} {row[1]:>9} {row[2]:>8}")
    # per-class recall from the summed matrix, the number that matters
    # most for the false-positive story (authentic called AI)
    print("\nper-class recall (summed folds):")
    for i, name in enumerate(CLASSES):
        rec = total_cm[i, i] / total_cm[i].sum()
        print(f"  {name}: {rec:.4f} ({total_cm[i, i]}/{total_cm[i].sum()})")

    RESULTS.parent.mkdir(parents=True, exist_ok=True)
    RESULTS.write_text(json.dumps({
        "model": "TF-IDF (word 1-2 grams, 50k features) + XGBoost "
                 "(400 trees, depth 6)",
        "classes": CLASSES,
        "per_fold": per_fold,
        "mean_accuracy": float(accs.mean()), "std_accuracy":
        float(accs.std()),
        "mean_macro_f1": float(f1s.mean()), "std_macro_f1":
        float(f1s.std()),
        "mean_binary_accuracy": float(bins.mean()),
        "std_binary_accuracy": float(bins.std()),
        "summed_confusion_matrix": total_cm.tolist(),
    }, indent=2), encoding="utf-8")
    print(f"\nsaved {RESULTS}")


if __name__ == "__main__":
    main()
