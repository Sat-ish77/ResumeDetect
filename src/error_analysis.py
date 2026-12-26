"""ResumeDetect: false-positive and error analysis.

Maps every model's per-resume predictions back to resume IDs and asks
where the models go wrong, because a false alarm on a real resume can
cost a real person a job. Plain numbers, no decoration.

What it does:
  1. Rebuilds the corpus in load_corpus() order (authentic file order,
     then generated, then enhanced) with each resume's id, class, fold,
     generator, source, and category, and checks that the stored
     y_true lists in transformers_results.json and
     cross_generator_results.json match that order exactly.
  2. Majority-vote predictions per resume for DistilBERT and RoBERTa
     (5 seeds per fold), so one lucky or unlucky seed does not decide
     a resume's fate.
  3. Retrains the TF-IDF + XGBoost baseline per fold with the exact
     setup from train_baseline.py and records its per-resume
     predictions, then checks the summed confusion matrix against
     baseline_results.json.
  4. Reports false-positive rate on authentic resumes (split by
     called-generated vs called-enhanced), false-negative rate on AI
     resumes, and the full confusion pattern per model, pooled and
     per fold. Same buckets for the cross-generator runs.
  5. Characterizes the errors: word count, generator, fold, category,
     source clustering, bracketed placeholders, markdown bold,
     generic phrasing, numbers and percents, section structure.
  6. Folds in the 15-resume public-detector sample (GPTZero,
     Originality.ai) as a small-sample comparison.

Outputs: results/error_analysis.json
Run with the project venv:
  ../hidden_files/venv/bin/python error_analysis.py
"""

import json
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import confusion_matrix
from sklearn.utils.class_weight import compute_sample_weight
from xgboost import XGBClassifier

BASE = Path(__file__).parent
CORPUS = BASE / "corpus"
RESULTS = BASE / "results"

CLASSES = ["authentic", "ai_generated", "ai_enhanced"]
CLS2IDX = {c: i for i, c in enumerate(CLASSES)}
SEED = 42

GENERIC_PHRASES = [
    "results-driven", "detail-oriented", "passionate", "leverage",
    "dynamic", "proficient", "team player", "fast-paced",
    "cutting-edge", "proven track record", "spearheaded", "utilize",
    "adept", "strong communication", "self-motivated",
    "problem-solving", "hardworking", "dedicated",
]
SECTION_WORDS = ["summary", "objective", "experience", "education",
                 "skills", "projects", "certifications"]


def load_corpus_with_ids():
    """All 454 resumes in load_corpus() order, with metadata."""
    folds = json.loads((CORPUS / "folds.json").read_text(encoding="utf-8"))
    rows = []
    for line in open(CORPUS / "authentic_it_engineering.jsonl",
                     encoding="utf-8"):
        r = json.loads(line)
        rows.append({"id": r["id"], "text": r["text"], "label": 0,
                     "fold": int(folds[r["id"]]), "generator": None,
                     "source_id": r["id"], "category": r["category"],
                     "persona_id": None, "jd_id": None})
    for name, label in (("generated", 1), ("enhanced", 2)):
        path = CORPUS / name / f"{CLASSES[label]}.jsonl"
        for line in open(path, encoding="utf-8"):
            r = json.loads(line)
            rows.append({"id": r["id"], "text": r["text"], "label": label,
                         "fold": int(r["fold"]), "generator": r["generator"],
                         "source_id": r.get("source_id"),
                         "category": None,
                         "persona_id": r.get("persona_id"),
                         "jd_id": r.get("jd_id")})
    return rows


def features(text):
    low = text.lower()
    words = text.split()
    return {
        "words": len(words),
        "chars": len(text),
        "brackets": text.count("["),
        "bold_md": text.count("**"),
        "digits": sum(c.isdigit() for c in text),
        "percents": text.count("%"),
        "generic_hits": sum(p in low for p in GENERIC_PHRASES),
        "generic_list": [p for p in GENERIC_PHRASES if p in low],
        "sections": [s for s in SECTION_WORDS if s in low],
        "n_sections": sum(s in low for s in SECTION_WORDS),
    }


def summarize_feat(rows_meta, ids):
    """Mean feature values for a set of resume ids vs the rest."""
    by_id = {r["id"]: r for r in rows_meta}
    sel = [by_id[i] for i in ids if i in by_id]
    rest = [r for r in rows_meta if r["id"] not in set(ids)]
    out = {}
    for key in ["words", "brackets", "bold_md", "digits", "percents",
                "generic_hits", "n_sections"]:
        out[key] = {
            "error_mean": round(float(np.mean([r["feat"][key] for r in sel])), 1) if sel else None,
            "rest_mean": round(float(np.mean([r["feat"][key] for r in rest])), 1) if rest else None,
        }
    return out


def bucket_stats(rows_meta, pred_by_id, model_key):
    """Confusion counts, FPR/FNR, and id lists per error bucket."""
    true = np.array([r["label"] for r in rows_meta])
    pred = np.array([pred_by_id[r["id"]] for r in rows_meta])
    cm = confusion_matrix(true, pred, labels=[0, 1, 2]).tolist()
    n_auth = int((true == 0).sum())
    n_gen = int((true == 1).sum())
    n_enh = int((true == 2).sum())
    buckets = {
        "fp_auth_as_generated": [r["id"] for r in rows_meta
                                 if r["label"] == 0 and pred_by_id[r["id"]] == 1],
        "fp_auth_as_enhanced": [r["id"] for r in rows_meta
                                if r["label"] == 0 and pred_by_id[r["id"]] == 2],
        "fn_gen_as_authentic": [r["id"] for r in rows_meta
                                if r["label"] == 1 and pred_by_id[r["id"]] == 0],
        "gen_as_enhanced": [r["id"] for r in rows_meta
                            if r["label"] == 1 and pred_by_id[r["id"]] == 2],
        "fn_enh_as_authentic": [r["id"] for r in rows_meta
                                if r["label"] == 2 and pred_by_id[r["id"]] == 0],
        "enh_as_generated": [r["id"] for r in rows_meta
                             if r["label"] == 2 and pred_by_id[r["id"]] == 1],
    }
    fp = len(buckets["fp_auth_as_generated"]) + len(buckets["fp_auth_as_enhanced"])
    return {
        "model": model_key,
        "n": len(rows_meta),
        "confusion_matrix": cm,  # rows true, cols pred; order authentic, generated, enhanced
        "accuracy": round(float((true == pred).mean()), 4),
        "false_positive_rate_authentic": round(fp / n_auth, 4) if n_auth else None,
        "fp_auth_as_generated": len(buckets["fp_auth_as_generated"]),
        "fp_auth_as_enhanced": len(buckets["fp_auth_as_enhanced"]),
        "false_negative_rate_generated": round(len(buckets["fn_gen_as_authentic"]) / n_gen, 4) if n_gen else None,
        "false_negative_rate_enhanced": round(len(buckets["fn_enh_as_authentic"]) / n_enh, 4) if n_enh else None,
        "generated_recall": round(cm[1][1] / n_gen, 4) if n_gen else None,
        "enhanced_recall": round(cm[2][2] / n_enh, 4) if n_enh else None,
        "authentic_recall": round(cm[0][0] / n_auth, 4) if n_auth else None,
        "buckets": buckets,
    }


def main():
    rows = load_corpus_with_ids()
    for r in rows:
        r["feat"] = features(r["text"])
    print(f"corpus: {len(rows)} resumes")

    # ---- 1. verify the y_true mapping for transformer runs ----
    tr = json.loads((RESULTS / "transformers_results.json").read_text())
    check = {"transformer_runs_checked": 0, "mismatches": 0}
    votes = {"distilbert": defaultdict(Counter), "roberta": defaultdict(Counter)}
    per_fold_true = {}
    for run in tr["runs"]:
        k = run["fold"]
        test_rows = [r for r in rows if r["fold"] == k]
        expect = [r["label"] for r in test_rows]
        check["transformer_runs_checked"] += 1
        if run["y_true"] != expect:
            check["mismatches"] += 1
            print(f"  MISMATCH {run['model']} fold {k} seed {run['seed']}")
        for i, p in enumerate(run["y_pred"]):
            votes[run["model"]][test_rows[i]["id"]][p] += 1
    print(f"transformer y_true check: {check['transformer_runs_checked']} runs, "
          f"{check['mismatches']} mismatches")

    maj = {}
    for model in votes:
        maj[model] = {rid: c.most_common(1)[0][0]
                      for rid, c in votes[model].items()}
    # vote agreement: how often the 5 seeds agreed unanimously
    agree = {}
    for model in votes:
        unan = sum(1 for c in votes[model].values() if len(c) == 1)
        agree[model] = {"unanimous_of_454": unan,
                        "unanimous_share": round(unan / 454, 4)}
    print("seed agreement:", agree)

    # ---- 2. retrain the baseline per fold, per-resume predictions ----
    texts = np.array([r["text"] for r in rows])
    y = np.array([r["label"] for r in rows])
    fold_id = np.array([r["fold"] for r in rows])
    base_pred = {}
    total_cm = np.zeros((3, 3), dtype=int)
    per_fold_base = []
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
        test_rows = [r for r in rows if r["fold"] == k]
        for r, p in zip(test_rows, pred):
            base_pred[r["id"]] = int(p)
        cm = confusion_matrix(y[test], pred, labels=[0, 1, 2])
        total_cm += cm
        per_fold_base.append({"fold": k, "confusion_matrix": cm.tolist()})
        print(f"baseline fold {k}: n={int(test.sum())} "
              f"acc={(y[test] == pred).mean():.4f}")
    saved_base = json.loads((RESULTS / "baseline_results.json").read_text())
    cm_match = total_cm.tolist() == saved_base["summed_confusion_matrix"]
    print(f"baseline retrain summed confusion matches saved file: {cm_match}")
    if not cm_match:
        print("  retrained:", total_cm.tolist())
        print("  saved:    ", saved_base["summed_confusion_matrix"])

    # ---- 3. main-experiment stats per model ----
    main_stats = {}
    for key, pred_by_id in [("baseline", base_pred),
                            ("distilbert", maj["distilbert"]),
                            ("roberta", maj["roberta"])]:
        main_stats[key] = bucket_stats(rows, pred_by_id, key)
    # per-fold FPR/FNR for each model
    per_fold = {}
    for key, pred_by_id in [("baseline", base_pred),
                            ("distilbert", maj["distilbert"]),
                            ("roberta", maj["roberta"])]:
        per_fold[key] = []
        for k in range(5):
            sub = [r for r in rows if r["fold"] == k]
            s = bucket_stats(sub, pred_by_id, f"{key}_fold{k}")
            per_fold[key].append({
                "fold": k, "n": s["n"],
                "fpr_authentic": s["false_positive_rate_authentic"],
                "fnr_generated": s["false_negative_rate_generated"],
                "fnr_enhanced": s["false_negative_rate_enhanced"],
                "accuracy": s["accuracy"],
            })

    # ---- 4. cross-generator mapping + stats ----
    cg = json.loads((RESULTS / "cross_generator_results.json").read_text())
    cg_check = {"runs_checked": 0, "mismatches": 0}
    cg_pred = {}  # (model, heldout) -> {id: pred}
    for run in cg["runs"]:
        k, held = run["fold"], run["heldout"]
        test_rows = [r for r in rows if r["fold"] == k
                     and (r["generator"] is None or r["generator"] == held)]
        expect = [r["label"] for r in test_rows]
        cg_check["runs_checked"] += 1
        if run["y_true"] != expect:
            cg_check["mismatches"] += 1
            print(f"  CG MISMATCH {run['model']} {held} fold {k}")
        key = (run["model"], held)
        cg_pred.setdefault(key, {})
        for r, p in zip(test_rows, run["y_pred"]):
            cg_pred[key][r["id"]] = int(p)
    print(f"cross-generator y_true check: {cg_check['runs_checked']} runs, "
          f"{cg_check['mismatches']} mismatches")
    cg_stats = {}
    for (model, held), pred_by_id in sorted(cg_pred.items()):
        sub = [r for r in rows
               if r["generator"] is None or r["generator"] == held]
        cg_stats[f"{model}_heldout_{held}"] = bucket_stats(sub, pred_by_id,
                                                           f"{model} heldout {held}")

    # ---- 5. error characterization ----
    char = {}
    for key, pred_by_id in [("baseline", base_pred),
                            ("distilbert", maj["distilbert"]),
                            ("roberta", maj["roberta"])]:
        s = main_stats[key]
        fp_ids = (s["buckets"]["fp_auth_as_generated"]
                  + s["buckets"]["fp_auth_as_enhanced"])
        fn_enh = s["buckets"]["fn_enh_as_authentic"]
        fn_gen = s["buckets"]["fn_gen_as_authentic"]
        gen_enh = s["buckets"]["gen_as_enhanced"]
        fp_rows = [r for r in rows if r["id"] in set(fp_ids)]
        char[key] = {
            "false_positives": {
                "n": len(fp_ids),
                "by_fold": dict(Counter(r["fold"] for r in fp_rows)),
                "by_category": dict(Counter(r["category"] for r in fp_rows)),
                "feature_means_vs_rest": summarize_feat(rows, fp_ids),
            },
            "missed_enhanced": {
                "n": len(fn_enh),
                "by_generator": dict(Counter(
                    next(r["generator"] for r in rows if r["id"] == i)
                    for i in fn_enh)),
                "by_fold": dict(Counter(
                    next(r["fold"] for r in rows if r["id"] == i)
                    for i in fn_enh)),
                "feature_means_vs_rest": summarize_feat(rows, fn_enh),
            },
            "generated_as_enhanced": {
                "n": len(gen_enh),
                "by_generator": dict(Counter(
                    next(r["generator"] for r in rows if r["id"] == i)
                    for i in gen_enh)),
                "feature_means_vs_rest": summarize_feat(rows, gen_enh),
            },
            "missed_generated": {
                "n": len(fn_gen),
                "ids": fn_gen,
            },
        }
    # enhanced errors by generator, all models pooled view (baseline)
    enh_by_gen = {}
    for gen in ["gptoss", "gpt4o", "claude"]:
        sub = [r for r in rows if r["label"] == 2 and r["generator"] == gen]
        enh_by_gen[gen] = {
            "n": len(sub),
            "baseline_missed": sum(1 for r in sub if base_pred[r["id"]] == 0),
            "baseline_called_generated": sum(1 for r in sub if base_pred[r["id"]] == 1),
            "distilbert_missed": sum(1 for r in sub if maj["distilbert"][r["id"]] == 0),
            "roberta_missed": sum(1 for r in sub if maj["roberta"][r["id"]] == 0),
        }
    # source clustering: for each of the 60 authentic sources, how many
    # of its 3 polished versions did the baseline miss?
    src_miss = Counter()
    for r in rows:
        if r["label"] == 2 and base_pred[r["id"]] == 0:
            src_miss[r["source_id"]] += 1
    src_cluster = dict(Counter(src_miss.values()))
    src_all_missed = [s for s, c in src_miss.items() if c == 3]
    src_none_missed = 60 - len(src_miss)
    # do the same source's authentic resumes get flagged?
    src_fp = set(main_stats["baseline"]["buckets"]["fp_auth_as_enhanced"]
                 + main_stats["baseline"]["buckets"]["fp_auth_as_generated"])
    overlap = sorted(set(src_miss) & src_fp)
    # cross-model agreement on errors
    fp_all = {}
    for key, pred_by_id in [("baseline", base_pred),
                            ("distilbert", maj["distilbert"]),
                            ("roberta", maj["roberta"])]:
        s = main_stats[key]
        fp_all[key] = set(s["buckets"]["fp_auth_as_generated"]
                          + s["buckets"]["fp_auth_as_enhanced"])
    fn_enh_all = {}
    for key, pred_by_id in [("baseline", base_pred),
                            ("distilbert", maj["distilbert"]),
                            ("roberta", maj["roberta"])]:
        fn_enh_all[key] = set(main_stats[key]["buckets"]["fn_enh_as_authentic"])
    char["cross_model"] = {
        "false_positives_shared_by_all_3": sorted(
            fp_all["baseline"] & fp_all["distilbert"] & fp_all["roberta"]),
        "false_positives_shared_baseline_distilbert": sorted(
            fp_all["baseline"] & fp_all["distilbert"]),
        "false_positives_shared_baseline_roberta": sorted(
            fp_all["baseline"] & fp_all["roberta"]),
        "missed_enhanced_shared_by_all_3": sorted(
            fn_enh_all["baseline"] & fn_enh_all["distilbert"]
            & fn_enh_all["roberta"]),
        "missed_enhanced_shared_baseline_only": sorted(
            fn_enh_all["baseline"] - fn_enh_all["distilbert"]
            - fn_enh_all["roberta"]),
        "enhanced_by_generator": enh_by_gen,
        "baseline_missed_by_source": {
            "sources_with_0_missed": src_none_missed,
            "sources_with_1_missed": src_cluster.get(1, 0),
            "sources_with_2_missed": src_cluster.get(2, 0),
            "sources_with_3_missed": src_cluster.get(3, 0),
            "sources_all_3_missed": sorted(src_all_missed),
            "authentic_flagged_and_its_polished_missed": overlap,
        },
    }

    # ---- 6. public detectors, 15-file sample ----
    sample = json.loads((RESULTS / "free_detector_sample.json").read_text())
    gz = json.loads((RESULTS / "detector_scans_gptzero.json").read_text())["gptzero"]
    org = json.loads((RESULTS / "detector_scans_originality.json").read_text())["originality"]
    org_scores = json.loads((RESULTS / "detector_scores_originality.json").read_text())["scores"]
    det = {"n": len(sample), "per_class": {}}
    for cls in ["authentic", "ai_generated", "ai_enhanced"]:
        sub = [s for s in sample if s["true_class"] == cls]
        det["per_class"][cls] = {
            "n": len(sub),
            "gptzero_correct_binary": sum(1 for s in sub
                if gz[s["id"]] == ("human" if cls == "authentic" else "ai")),
            "originality_correct_binary": sum(1 for s in sub
                if org[s["id"]] == ("human" if cls == "authentic" else "ai")),
            "originality_ai_pct": [org_scores[s["file"]]["ai_pct"] for s in sub],
            "ids": [s["id"] for s in sub],
        }
    det["note"] = ("GPTZero called 2 of the 5 enhanced resumes Mixed "
                   "('AI Polished', 99-100% Mixed) instead of a clean AI "
                   "call; which two is not recorded in the saved scan "
                   "file, only in the session notes. n=5 per class, so "
                   "all detector numbers here are a pilot result.")
    # our models on the same 15 ids, for a direct comparison
    det["our_models_on_same_15"] = {}
    for key, pred_by_id in [("baseline", base_pred),
                            ("distilbert", maj["distilbert"]),
                            ("roberta", maj["roberta"])]:
        correct3 = sum(1 for s in sample
                       if pred_by_id[s["id"]] == CLS2IDX[s["true_class"]])
        correct_bin = sum(1 for s in sample
                          if (pred_by_id[s["id"]] > 0) == (s["true_class"] != "authentic"))
        det["our_models_on_same_15"][key] = {
            "correct_3class": correct3, "correct_binary": correct_bin}
    det["our_models_on_same_15"]["note"] = (
        "Same 15 resumes, so the comparison is apples to apples, "
        "but n=15 is too small to rank detectors.")

    out = {
        "method": {
            "mapping_check": check,
            "cross_generator_mapping_check": cg_check,
            "seed_agreement": agree,
            "baseline_retrain_matches_saved_confusion": cm_match,
            "transformer_predictions": "majority vote of 5 seeds per fold",
            "baseline_predictions": "single deterministic run per fold, exact setup from train_baseline.py",
            "cross_generator_predictions": "1 seed (42) for RoBERTa, deterministic baseline",
            "classes": CLASSES,
        },
        "main_experiment": main_stats,
        "main_experiment_per_fold": per_fold,
        "cross_generator": cg_stats,
        "error_characterization": char,
        "public_detectors_sample": det,
    }
    (RESULTS / "error_analysis.json").write_text(
        json.dumps(out, indent=2), encoding="utf-8")
    print("saved results/error_analysis.json")


if __name__ == "__main__":
    main()
