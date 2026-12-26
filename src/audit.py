"""ResumeDetect - Step 6: the in-the-wild audit (proposal section 2, item 3).

The proposal asks for two things:
  1. Run the authentic resumes from our corpus through ElevateU, our team's
     resume-tailoring platform, producing paired before/after examples of
     tool-assisted enhancement.
  2. Test our classifiers and public detectors (GPTZero, Originality.ai) on
     the corpus test split, the held-out-generator set, and the ElevateU set,
     reporting per-class accuracy.

This script is the audit harness. Part A, which runs now with no outside
access, packages OUR classifiers' per-class accuracy on the two sets we
already have: the corpus test split (from baseline_results.json and
transformers_results.json, ALL 5 seeds pooled (each resume counted 5
times), so the per-class numbers match the pooled recalls already
delivered (RoBERTa generated 0.4167, enhanced 0.9889). Headline
accuracies in the report are mean-of-runs; this table is pooled.

Part B is the ElevateU set and the public detectors. Those need outside
access that this script cannot create on its own:
  - ElevateU set: authentic resumes run through ElevateU tailoring. The
    tailoring route lives in the ElevateU repo, which is not on this VM.
    Once the ElevateU-tailored texts exist as a JSONL file with the same
    keys as the corpus files (id, text, plus source_id and fold), run this
    script with --elevateu <file> and it will score our classifiers on
    them. The classifiers are retrained on the FULL corpus for this part
    (no fold is held out, because the ElevateU texts are all new).
  - Public detectors: GPTZero and Originality.ai both need paid API access
    (GPTZero API from $45/month; Originality.ai API is Enterprise-only,
    from $179/month). Their free tiers are web-only. Once scan results
    exist as a JSON file {detector: {text_id: "ai" | "human"}}, run this
    script with --detectors <file> and it will fold them into the same
    per-class table. For a binary detector, per-class accuracy means:
    authentic resumes called human, AI resumes called AI.

Outputs: results/audit_our_classifiers.json (Part A, always) and a printed
per-class accuracy table.

Run:
  ../hidden_files/venv/bin/python audit.py
  ../hidden_files/venv/bin/python audit.py --elevateu elevateu_set.jsonl
  ../hidden_files/venv/bin/python audit.py --detectors detector_scans.json
"""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from sklearn.metrics import confusion_matrix

BASE = Path(__file__).parent
RESULTS = BASE / "results"
CLASSES = ["authentic", "ai_generated", "ai_enhanced"]


def per_class(cm):
    """Per-class accuracy (recall) + binary authentic-vs-AI accuracy."""
    cm = np.array(cm)
    recall = [round(cm[i, i] / cm[i].sum(), 4) if cm[i].sum() else 0.0
              for i in range(3)]
    y_true = np.repeat([0, 1, 2], cm.sum(axis=1))
    y_pred = np.concatenate([np.repeat([0, 1, 2], cm[i]) for i in range(3)])
    binary = round(((y_true > 0) == (y_pred > 0)).mean(), 4)
    acc = round((y_true == y_pred).mean(), 4)
    return {"accuracy": acc, "binary_accuracy": binary,
            "authentic": recall[0], "ai_generated": recall[1],
            "ai_enhanced": recall[2],
            "confusion_matrix": cm.tolist()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--elevateu", default="",
                    help="JSONL of ElevateU-tailored texts (id, text, "
                         "source_id, fold) to score our classifiers on")
    ap.add_argument("--detectors", default="",
                    help="JSON of public-detector scans "
                         "{detector: {text_id: 'ai'|'human'}}")
    args = ap.parse_args()

    audit = {"sets": {}}

    # --- Part A, set 1: corpus test split, our classifiers ---
    b = json.loads((RESULTS / "baseline_results.json").read_text())
    audit["sets"]["test_split"] = {
        "baseline": per_class(b["summed_confusion_matrix"])}
    t = json.loads((RESULTS / "transformers_results.json").read_text())
    for model in ["distilbert", "roberta"]:
        runs = [r for r in t["runs"] if r["model"] == model]
        yt = [y for r in runs for y in r["y_true"]]
        yp = [p for r in runs for p in r["y_pred"]]
        audit["sets"]["test_split"][model] = per_class(
            confusion_matrix(yt, yp, labels=[0, 1, 2]))

    # --- Part A, set 2: held-out-generator sets, our classifiers ---
    c = json.loads((RESULTS / "cross_generator_results.json").read_text())
    for model in ["baseline", "roberta"]:
        for held in ["gptoss", "gpt4o", "claude"]:
            runs = [r for r in c["runs"]
                    if r["model"] == model and r["heldout"] == held]
            if not runs:
                continue
            yt = [y for r in runs for y in r["y_true"]]
            yp = [p for r in runs for p in r["y_pred"]]
            key = f"heldout_{held}"
            audit["sets"].setdefault(key, {})[model] = per_class(
                confusion_matrix(yt, yp, labels=[0, 1, 2]))

    # --- Part B placeholders: filled when the files exist ---
    if args.elevateu:
        audit["sets"]["elevateu"] = score_elevateu(args.elevateu)
    if args.detectors:
        audit["detectors"] = score_detectors(args.detectors)

    out = RESULTS / "audit_our_classifiers.json"
    out.write_text(json.dumps(audit, indent=2), encoding="utf-8")

    print("=== AUDIT, PART A: OUR CLASSIFIERS, PER-CLASS ACCURACY ===")
    print("Per-class accuracy = share of that class called correctly.")
    for set_name, models in audit["sets"].items():
        print(f"\n-- {set_name} --")
        for model, m in models.items():
            print(f"  {model}: acc {m['accuracy']} binary "
                  f"{m['binary_accuracy']} | authentic {m['authentic']} "
                  f"generated {m['ai_generated']} "
                  f"enhanced {m['ai_enhanced']}")
    print(f"\nsaved {out}")


def score_elevateu(path):
    """Score our classifiers on ElevateU-tailored texts.

    The ElevateU set is new text, so both classifiers are retrained on the
    FULL corpus (all 454 resumes, no fold held out) and then predict the
    ElevateU texts. Every ElevateU text is a tailored version of an
    authentic resume, so its true class is ai_enhanced: the number that
    matters is the share called enhanced (caught as AI-polished) and the
    share called authentic (missed as real).
    """
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.utils.class_weight import compute_sample_weight
    from xgboost import XGBClassifier

    rows = [json.loads(line) for line in open(path, encoding="utf-8")]
    texts = [r["text"] for r in rows]
    print(f"ElevateU set: {len(rows)} tailored resumes", flush=True)

    # Load the full corpus for retraining.
    corpus = BASE / "corpus"
    folds = json.loads((corpus / "folds.json").read_text(encoding="utf-8"))
    train_texts, train_y = [], []
    for line in open(corpus / "authentic_it_engineering.jsonl",
                     encoding="utf-8"):
        r = json.loads(line)
        train_texts.append(r["text"])
        train_y.append(0)
    for line in open(corpus / "generated" / "ai_generated.jsonl",
                     encoding="utf-8"):
        r = json.loads(line)
        train_texts.append(r["text"])
        train_y.append(1)
    for line in open(corpus / "enhanced" / "ai_enhanced.jsonl",
                     encoding="utf-8"):
        r = json.loads(line)
        train_texts.append(r["text"])
        train_y.append(2)
    train_y = np.array(train_y)

    vec = TfidfVectorizer(ngram_range=(1, 2), max_features=50000,
                          min_df=2, sublinear_tf=True)
    X_tr = vec.fit_transform(train_texts)
    X_te = vec.transform(texts)
    clf = XGBClassifier(
        n_estimators=400, max_depth=6, learning_rate=0.1,
        subsample=0.9, colsample_bytree=0.9, tree_method="hist",
        eval_metric="mlogloss", random_state=42, n_jobs=2)
    weights = compute_sample_weight("balanced", train_y)
    clf.fit(X_tr, train_y, sample_weight=weights)
    pred = clf.predict(X_te)
    counts = {c: int((pred == i).sum()) for i, c in enumerate(CLASSES)}
    n = len(texts)
    # Every ElevateU text is ai_enhanced, so accuracy is the share called
    # enhanced and binary accuracy is the share called AI (generated or
    # enhanced). Shape matches the per-class table in main(): one entry
    # per model with accuracy / binary_accuracy / per-class recall keys.
    # authentic and ai_generated are None here: the set has no texts of
    # those classes, so there is nothing to score them on.
    result = {"baseline": {
        "accuracy": round(counts["ai_enhanced"] / n, 4),
        "binary_accuracy": round(
            (counts["ai_generated"] + counts["ai_enhanced"]) / n, 4),
        "authentic": None,
        "ai_generated": None,
        "ai_enhanced": round(counts["ai_enhanced"] / n, 4),
        "counts": counts}}
    print(f"  baseline on ElevateU set: called authentic "
          f"{round(counts['authentic'] / n, 4)}, generated "
          f"{round(counts['ai_generated'] / n, 4)}, enhanced "
          f"{round(counts['ai_enhanced'] / n, 4)}", flush=True)
    # RoBERTa (full-corpus fine-tune, seed 42): predictions live in
    # results/elevateu_roberta_predictions.json once the --full-corpus
    # run has finished. audit.py rebuilds the whole audit file on
    # every run, so this entry is re-read from that file each time.
    pred_path = RESULTS / "elevateu_roberta_predictions.json"
    if pred_path.exists():
        preds = json.loads(pred_path.read_text(encoding="utf-8"))
        rcounts = {c: 0 for c in CLASSES}
        for p in preds["predictions"]:
            rcounts[p["pred_class"]] += 1
        rn = len(preds["predictions"])
        result["roberta"] = {
            "accuracy": round(rcounts["ai_enhanced"] / rn, 4),
            "binary_accuracy": round(
                (rcounts["ai_generated"] + rcounts["ai_enhanced"]) / rn, 4),
            "authentic": None,
            "ai_generated": None,
            "ai_enhanced": round(rcounts["ai_enhanced"] / rn, 4),
            "counts": rcounts,
            "note": f"full-corpus fine-tune, seed {preds['seed']}, "
                    f"256 tokens"}
        print(f"  roberta on ElevateU set: called authentic "
              f"{round(rcounts['authentic'] / rn, 4)}, generated "
              f"{round(rcounts['ai_generated'] / rn, 4)}, enhanced "
              f"{round(rcounts['ai_enhanced'] / rn, 4)}", flush=True)
    else:
        result["baseline"]["note"] = (
            "RoBERTa on the ElevateU set needs the --full-corpus run "
            "(train_transformers.py --models roberta --full-corpus "
            "results/elevateu_tailored.jsonl); not run yet.")
    return result


def score_detectors(path):
    """Fold public-detector scans into per-class accuracy.

    Input: {detector: {text_id: 'ai' | 'human'}}. Text ids are the corpus
    ids (authentic ids, generated ids, enhanced ids). The true class comes
    from the corpus files. A binary detector's per-class accuracy is the
    share of authentic texts called human and the share of AI texts
    (generated + enhanced) called AI.
    """
    scans = json.loads(Path(path).read_text(encoding="utf-8"))
    corpus = BASE / "corpus"
    true_class = {}
    for line in open(corpus / "authentic_it_engineering.jsonl",
                     encoding="utf-8"):
        r = json.loads(line)
        true_class[r["id"]] = "authentic"
    for line in open(corpus / "generated" / "ai_generated.jsonl",
                     encoding="utf-8"):
        r = json.loads(line)
        true_class[r["id"]] = "ai_generated"
    for line in open(corpus / "enhanced" / "ai_enhanced.jsonl",
                     encoding="utf-8"):
        r = json.loads(line)
        true_class[r["id"]] = "ai_enhanced"

    out = {}
    for detector, calls in scans.items():
        by_class = defaultdict(lambda: {"n": 0, "correct": 0})
        for text_id, call in calls.items():
            cls = true_class.get(text_id)
            if cls is None:
                continue
            correct = (call == "human" and cls == "authentic") or \
                      (call == "ai" and cls != "authentic")
            by_class[cls]["n"] += 1
            by_class[cls]["correct"] += int(correct)
        out[detector] = {
            cls: round(v["correct"] / v["n"], 4) if v["n"] else None
            for cls, v in sorted(by_class.items())}
        print(f"  {detector}: {out[detector]}", flush=True)
    return out


if __name__ == "__main__":
    main()
