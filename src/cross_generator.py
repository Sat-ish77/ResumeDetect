"""ResumeDetect - Step 5: cross-generator evaluation (proposal section 2).

The proposal asks: train on resumes from two generators and evaluate on a
third, held-out frontier model, measuring how much accuracy drops when the
generator changes. This script does exactly that, one held-out generator
at a time (leave-one-generator-out).

Design, kept identical to the main experiment wherever possible:
  - Same corpus (454), same 3 classes, same 5 folds split BY SOURCE.
  - For held-out generator G and fold k:
      train = authentic rows with fold != k
            + AI rows from the OTHER TWO generators with fold != k
      test  = authentic rows with fold == k
            + AI rows from generator G with fold == k
    Testing only fold k for the held-out generator is what keeps the
    no-leakage rule: an enhanced test resume's source authentic resume
    is in fold k, which is never in the training folds.
  - Each test resume is predicted exactly once per held-out generator
    (the 5 folds partition the data), so the pooled numbers per held-out
    generator are directly comparable to the main experiment's pooled
    numbers.
  - Baseline uses the EXACT TF-IDF + XGBoost setup from
    train_baseline.py (same vectorizer, same XGBoost params, same seed).
  - Transformers reuse run_one() from train_transformers.py (same
    256 tokens, batch 8, 3 epochs, lr 2e-5).

Seeds: the baseline is deterministic, so it runs once per split
(15 splits). Transformers default to one seed (42): 15 runs per model.
Five seeds would be 75 runs per model and is not needed here, because
the headline is the per-held-out-generator pooled result, not a
seed average. Override with --seeds if the team wants more.

Outputs: results/cross_generator_results.json, saved after every run;
a run already present is skipped, so an interrupted job picks up
where it stopped when relaunched.

Run (CPU; baseline takes minutes, RoBERTa about 45 min per run):
  ../hidden_files/venv/bin/python cross_generator.py --models baseline
  ../hidden_files/venv/bin/python cross_generator.py --models roberta
  ../hidden_files/venv/bin/python cross_generator.py --models baseline,roberta
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.utils.class_weight import compute_sample_weight
from xgboost import XGBClassifier

BASE = Path(__file__).parent
CORPUS = BASE / "corpus"
RESULTS = BASE / "results" / "cross_generator_results.json"

CLASSES = ["authentic", "ai_generated", "ai_enhanced"]
CLS2IDX = {c: i for i, c in enumerate(CLASSES)}
GENERATORS = ["gptoss", "gpt4o", "claude"]
SEED = 42

# In-domain mean 3-class accuracy from the main 5-fold experiment
# (train_baseline.py / train_transformers.py). Used only to report the
# accuracy drop when the generator changes, as the proposal asks.
IN_DOMAIN_ACC = {"baseline": 0.908, "distilbert": 0.9295, "roberta": 0.9516}


def load_corpus():
    """All 454 resumes as (text, label_idx, fold, generator) rows.

    generator is None for authentic resumes, else one of
    'gptoss', 'gpt4o', 'claude' (the 'generator' field on AI rows).
    """
    folds = json.loads((CORPUS / "folds.json").read_text(encoding="utf-8"))
    rows = []
    for line in open(CORPUS / "authentic_it_engineering.jsonl",
                     encoding="utf-8"):
        r = json.loads(line)
        rows.append((r["text"], CLS2IDX["authentic"], int(folds[r["id"]]),
                     None))
    for line in open(CORPUS / "generated" / "ai_generated.jsonl",
                     encoding="utf-8"):
        r = json.loads(line)
        rows.append((r["text"], CLS2IDX["ai_generated"], int(r["fold"]),
                     r["generator"]))
    for line in open(CORPUS / "enhanced" / "ai_enhanced.jsonl",
                     encoding="utf-8"):
        r = json.loads(line)
        rows.append((r["text"], CLS2IDX["ai_enhanced"], int(r["fold"]),
                     r["generator"]))
    return rows


def run_baseline(train_rows, test_rows):
    """TF-IDF + XGBoost, exact setup from train_baseline.py."""
    texts_tr = [t for t, _, _, _ in train_rows]
    y_tr = np.array([y for _, y, _, _ in train_rows])
    texts_te = [t for t, _, _, _ in test_rows]
    y_te = np.array([y for _, y, _, _ in test_rows])
    vec = TfidfVectorizer(ngram_range=(1, 2), max_features=50000,
                          min_df=2, sublinear_tf=True)
    X_tr = vec.fit_transform(texts_tr)
    X_te = vec.transform(texts_te)
    clf = XGBClassifier(
        n_estimators=400, max_depth=6, learning_rate=0.1,
        subsample=0.9, colsample_bytree=0.9, tree_method="hist",
        eval_metric="mlogloss", random_state=SEED, n_jobs=2)
    weights = compute_sample_weight("balanced", y_tr)
    clf.fit(X_tr, y_tr, sample_weight=weights)
    pred = clf.predict(X_te)
    return y_te.tolist(), pred.tolist()


def metrics(y_true, y_pred):
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)
    acc = accuracy_score(y_true, y_pred)
    macro_f1 = f1_score(y_true, y_pred, average="macro", zero_division=0)
    bin_acc = accuracy_score((y_true > 0).astype(int),
                             (y_pred > 0).astype(int))
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1, 2])
    recalls = [cm[i, i] / cm[i].sum() if cm[i].sum() else 0.0
               for i in range(3)]
    return acc, macro_f1, bin_acc, cm, recalls


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default="baseline",
                    help="comma-separated: baseline, distilbert, roberta")
    ap.add_argument("--seeds", default="42",
                    help="comma-separated seeds for transformer models")
    ap.add_argument("--heldout", default="",
                    help="comma-separated held-out generators "
                         "(default: all three)")
    ap.add_argument("--folds", default="",
                    help="comma-separated folds to run (default: all 5)")
    args = ap.parse_args()
    wanted = [m.strip() for m in args.models.split(",") if m.strip()]
    seeds = [int(x) for x in args.seeds.split(",") if x.strip()]
    heldouts = ([h.strip() for h in args.heldout.split(",") if h.strip()]
                or GENERATORS)
    folds = ([int(x) for x in args.folds.split(",") if x.strip()]
             or list(range(5)))

    rows = load_corpus()
    print(f"corpus: {len(rows)} resumes", flush=True)

    saved = {"runs": []}
    if RESULTS.exists():
        saved = json.loads(RESULTS.read_text(encoding="utf-8"))
    done = {(r["model"], r["heldout"], r["fold"], r["seed"])
            for r in saved["runs"]}

    for short in wanted:
        for held in heldouts:
            for k in folds:
                train_rows = [r for r in rows
                              if r[2] != k
                              and (r[3] is None or r[3] != held)]
                test_rows = [r for r in rows
                             if r[2] == k
                             and (r[3] is None or r[3] == held)]
                for seed in seeds:
                    if short == "baseline" and seed != seeds[0]:
                        continue  # baseline is deterministic
                    if (short, held, k, seed) in done:
                        print(f"skip {short} heldout {held} fold {k} "
                              f"seed {seed} (already done)", flush=True)
                        continue
                    t0 = time.time()
                    if short == "baseline":
                        y_true, preds = run_baseline(train_rows, test_rows)
                    else:
                        from train_transformers import MODELS, run_one
                        rows3 = [(t, y, f) for t, y, f, _ in train_rows]
                        test3 = [(t, y, f) for t, y, f, _ in test_rows]
                        y_true, preds = run_one(MODELS[short], rows3,
                                                test3, seed)
                    acc, macro_f1, bin_acc, cm, recalls = metrics(y_true,
                                                                  preds)
                    saved["runs"].append({
                        "model": short, "heldout": held, "fold": k,
                        "seed": seed, "n_test": len(test_rows),
                        "accuracy": acc, "macro_f1": macro_f1,
                        "binary_accuracy": bin_acc,
                        "y_true": y_true, "y_pred": preds})
                    RESULTS.parent.mkdir(parents=True, exist_ok=True)
                    RESULTS.write_text(json.dumps(saved), encoding="utf-8")
                    print(f"{short} heldout {held} fold {k} seed {seed}: "
                          f"n_test={len(test_rows)} acc={acc:.4f} "
                          f"macroF1={macro_f1:.4f} binary={bin_acc:.4f} "
                          f"({time.time() - t0:.0f}s)", flush=True)

    # Summary: per held-out generator, pooled across folds (first seed
    # only, so each test resume counts exactly once).
    print("\n=== CROSS-GENERATOR SUMMARY (leave-one-generator-out) ===")
    for short in wanted:
        for held in heldouts:
            runs = [r for r in saved["runs"]
                    if r["model"] == short and r["heldout"] == held
                    and r["seed"] == seeds[0]]
            if not runs:
                continue
            yt = [t for r in runs for t in r["y_true"]]
            yp = [p for r in runs for p in r["y_pred"]]
            acc, macro_f1, bin_acc, cm, recalls = metrics(yt, yp)
            fold_accs = np.array([r["accuracy"] for r in runs])
            print(f"{short} heldout {held}: pooled acc {acc:.4f} "
                  f"(per-fold {fold_accs.mean():.4f} "
                  f"+/- {fold_accs.std():.4f}), macroF1 {macro_f1:.4f}, "
                  f"binary {bin_acc:.4f}")
            print(f"  drop vs in-domain {IN_DOMAIN_ACC[short]:.4f}: "
                  f"{IN_DOMAIN_ACC[short] - acc:+.4f}")
            print(f"  per-class recall (auth, gen, enh): "
                  f"{[round(x, 4) for x in recalls]}")
            print(f"  pooled confusion (rows true, cols pred):\n{cm}")
    print(f"saved {RESULTS}")


if __name__ == "__main__":
    main()
