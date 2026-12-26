"""ResumeDetect - Step 4: fine-tune DistilBERT and RoBERTa.

The transformer step of the proposal. The TF-IDF + XGBoost baseline only
counts words; these two models read word order and context, so the open
question is whether they beat the baseline where it is weakest: the
ai_enhanced class (baseline recall 80%, 28 of 180 polished resumes read
as fully human).

Protocol, matched to the baseline so the numbers compare cleanly:
  - same corpus (454), same 3 classes, same 5 folds split BY SOURCE
  - each model is fine-tuned on each fold with 5 different seeds
    (25 runs per model), and we report mean +/- std across all runs,
    because one lucky seed proves nothing
  - text is truncated to 256 tokens. Resumes are longer than that, so
    the models see the first ~256 tokens only. The baseline sees the
    full text. This asymmetry is real and gets noted in the report.
    (Originally 512 tokens; cut to 256 on Nov 21 because a measured
    512-token run took hours on this small VM. The cut applies equally
    to both models and all folds.)
  - 3 epochs, batch 8, AdamW at lr 2e-5: the standard small-data
    fine-tuning recipe for BERT-family models. (Batch is 8, not the
    usual 16, because this machine has about 6 GB of RAM; batch 16
    at 512 tokens ran it out of memory.)

  --full-corpus mode (added Nov 28, 2026): train on ALL 454 corpus
  resumes (no fold held out) with seed 42 only, then predict a set of
  new texts (the ElevateU-tailored set). One seed only: this is a
  scoring run, not an experiment, and 5 seeds would be ~12 hours.
  Predictions go to results/elevateu_<model>_predictions.json, which
  audit.py folds into the ElevateU audit table. Do not run this while
  another fine-tuning job is using the CPU: two concurrent trainings
  on this VM thrash and risk OOM.

Resume support: results are saved after every run, and a run already
present in the results file is skipped, so an interrupted job picks up
where it stopped when relaunched.

Outputs: results/transformers_results.json + printed progress.

Run (CPU on a small shared VM: slow. Per-run times print as runs
finish, and results save after every run, so progress is never lost):
  ../hidden_files/venv/bin/python train_transformers.py
  ../hidden_files/venv/bin/python train_transformers.py --models distilbert
  ../hidden_files/venv/bin/python train_transformers.py --models roberta \
      --full-corpus results/elevateu_tailored.jsonl
"""

import argparse
import json
import random
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score)
from torch.utils.data import DataLoader, Dataset
from transformers import (AutoModelForSequenceClassification, AutoTokenizer,
                          get_linear_schedule_with_warmup)

BASE = Path(__file__).parent
CORPUS = BASE / "corpus"
RESULTS = BASE / "results" / "transformers_results.json"

CLASSES = ["authentic", "ai_generated", "ai_enhanced"]
CLS2IDX = {c: i for i, c in enumerate(CLASSES)}
MODELS = {"distilbert": "distilbert-base-uncased",
          "roberta": "roberta-base"}
SEEDS = [42, 1, 7, 123, 2024]
EPOCHS = 3
BATCH = 8  # small on purpose: this VM has ~6 GB RAM; batch 16 OOM-killed
LR = 2e-5
MAX_LEN = 256  # cut from 512 on Nov 21: measured hours per run at 512

torch.set_num_threads(2)


def load_corpus():
    folds = json.loads((CORPUS / "folds.json").read_text(encoding="utf-8"))
    rows = []
    for line in open(CORPUS / "authentic_it_engineering.jsonl",
                     encoding="utf-8"):
        r = json.loads(line)
        rows.append((r["text"], CLS2IDX["authentic"], folds[r["id"]]))
    for name, label in (("generated", "ai_generated"),
                        ("enhanced", "ai_enhanced")):
        path = CORPUS / name / f"{label}.jsonl"
        for line in open(path, encoding="utf-8"):
            r = json.loads(line)
            rows.append((r["text"], CLS2IDX[label], r["fold"]))
    return rows


class ResumeDataset(Dataset):
    def __init__(self, encodings, labels):
        self.encodings = encodings
        self.labels = labels

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, i):
        item = {k: torch.tensor(v[i]) for k, v in self.encodings.items()}
        item["labels"] = torch.tensor(self.labels[i])
        return item


def collate(batch):
    keys = batch[0].keys()
    out = {}
    for k in keys:
        if k == "labels":
            out[k] = torch.stack([b[k] for b in batch])
        else:
            maxlen = max(len(b[k]) for b in batch)
            padded = []
            for b in batch:
                v = b[k]
                pad_val = 0
                padded.append(torch.cat(
                    [v, torch.full((maxlen - len(v),), pad_val,
                                   dtype=v.dtype)]))
            out[k] = torch.stack(padded)
    return out


def run_one(model_name, train_rows, test_rows, seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    tok = AutoTokenizer.from_pretrained(model_name)
    train_enc = tok([t for t, _, _ in train_rows], truncation=True,
                    max_length=MAX_LEN)
    test_enc = tok([t for t, _, _ in test_rows], truncation=True,
                   max_length=MAX_LEN)
    train_ds = ResumeDataset(train_enc, [y for _, y, _ in train_rows])
    test_ds = ResumeDataset(test_enc, [y for _, y, _ in test_rows])
    train_dl = DataLoader(train_ds, batch_size=BATCH, shuffle=True,
                          collate_fn=collate)
    test_dl = DataLoader(test_ds, batch_size=16, collate_fn=collate)

    model = AutoModelForSequenceClassification.from_pretrained(
        model_name, num_labels=3)
    opt = torch.optim.AdamW(model.parameters(), lr=LR)
    steps = len(train_dl) * EPOCHS
    sched = get_linear_schedule_with_warmup(
        opt, int(0.1 * steps), steps)
    model.train()
    for _ in range(EPOCHS):
        for batch in train_dl:
            opt.zero_grad()
            out = model(**batch)
            out.loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
    model.eval()
    preds = []
    with torch.no_grad():
        for batch in test_dl:
            labels = batch.pop("labels")
            logits = model(**batch).logits
            preds.extend(logits.argmax(dim=-1).tolist())
    y_true = [y for _, y, _ in test_rows]
    return y_true, preds


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default="distilbert,roberta")
    ap.add_argument("--folds", default="",
                    help="comma-separated folds to run, e.g. 3,4 (default: all)")
    ap.add_argument("--full-corpus", default="",
                    help="JSONL of new texts to score (e.g. the ElevateU "
                         "set): train on ALL 454 corpus resumes, seed 42 "
                         "only, predict the file's texts")
    args = ap.parse_args()
    wanted = [m.strip() for m in args.models.split(",") if m.strip()]
    folds = ([int(x) for x in args.folds.split(",") if x.strip()]
             if args.folds else list(range(5)))

    rows = load_corpus()
    print(f"corpus: {len(rows)} resumes", flush=True)

    if args.full_corpus:
        # Scoring mode: one seed, full corpus as train, the file as test.
        new_rows = [json.loads(line)
                    for line in open(args.full_corpus, encoding="utf-8")]
        test_rows = [(r["text"], CLS2IDX["ai_enhanced"], r.get("fold", 0))
                     for r in new_rows]
        for short in wanted:
            model_name = MODELS[short]
            t0 = time.time()
            y_true, preds = run_one(model_name, rows, test_rows, SEEDS[0])
            out_path = (RESULTS.parent /
                        f"elevateu_{short}_predictions.json")
            counts = Counter(preds)
            out = {"model": short, "seed": SEEDS[0],
                   "trained_on": "full corpus (454 resumes, no fold held "
                                 "out)",
                   "scored_file": args.full_corpus,
                   "predictions": [
                       {"id": r["id"], "source_id": r.get("source_id"),
                        "fold": r.get("fold"), "jd_id": r.get("jd_id"),
                        "true_class": "ai_enhanced",
                        "pred": int(p),
                        "pred_class": CLASSES[p]}
                       for r, p in zip(new_rows, preds)]}
            out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
            print(f"{short} full-corpus (seed {SEEDS[0]}): "
                  f"{len(preds)} scored in {time.time() - t0:.0f}s; "
                  f"called authentic {counts.get(0, 0)}, generated "
                  f"{counts.get(1, 0)}, enhanced {counts.get(2, 0)}",
                  flush=True)
            print(f"saved {out_path}", flush=True)
        return

    saved = {"runs": []}
    if RESULTS.exists():
        saved = json.loads(RESULTS.read_text(encoding="utf-8"))
    done_keys = {(r["model"], r["fold"], r["seed"]) for r in saved["runs"]}
    # majority-vote predictions per test doc, per model: key -> Counter
    votes = {}

    for short in wanted:
        model_name = MODELS[short]
        for k in folds:
            train_rows = [r for r in rows if r[2] != k]
            test_rows = [r for r in rows if r[2] == k]
            for seed in SEEDS:
                if (short, k, seed) in done_keys:
                    print(f"skip {short} fold {k} seed {seed} "
                          f"(already done)", flush=True)
                    continue
                t0 = time.time()
                y_true, preds = run_one(model_name, train_rows,
                                        test_rows, seed)
                acc = accuracy_score(y_true, preds)
                f1 = f1_score(y_true, preds, average="macro",
                              zero_division=0)
                saved["runs"].append({
                    "model": short, "fold": k, "seed": seed,
                    "accuracy": acc, "macro_f1": f1,
                    "y_true": y_true, "y_pred": preds})
                RESULTS.parent.mkdir(parents=True, exist_ok=True)
                RESULTS.write_text(json.dumps(saved), encoding="utf-8")
                print(f"{short} fold {k} seed {seed}: acc={acc:.4f} "
                      f"macroF1={f1:.4f} ({time.time() - t0:.0f}s)",
                      flush=True)

    # summary: mean +/- std over runs, and a majority-vote confusion
    # matrix (one prediction per test doc: the vote of the 5 seeds)
    print("\n=== TRANSFORMER SUMMARY ===")
    summary = {}
    for short in wanted:
        runs = [r for r in saved["runs"] if r["model"] == short]
        if not runs:
            continue
        accs = np.array([r["accuracy"] for r in runs])
        f1s = np.array([r["macro_f1"] for r in runs])
        vote = {}
        for r in runs:
            # test docs are identified by (fold, position in fold)
            for i, (t, p) in enumerate(zip(r["y_true"], r["y_pred"])):
                vote.setdefault((r["fold"], i), [t, Counter()])[1][p] += 1
        y_t = [v[0] for v in vote.values()]
        y_p = [v[1].most_common(1)[0][0] for v in vote.values()]
        cm = confusion_matrix(y_t, y_p, labels=[0, 1, 2])
        vote_acc = accuracy_score(y_t, y_p)
        summary[short] = {
            "n_runs": len(runs),
            "mean_accuracy": float(accs.mean()),
            "std_accuracy": float(accs.std()),
            "mean_macro_f1": float(f1s.mean()),
            "std_macro_f1": float(f1s.std()),
            "majority_vote_accuracy": float(vote_acc),
            "majority_vote_confusion_matrix": cm.tolist(),
        }
        print(f"{short}: {len(runs)} runs, acc {accs.mean():.4f} "
              f"+/- {accs.std():.4f}, macroF1 {f1s.mean():.4f} "
              f"+/- {f1s.std():.4f}, majority-vote acc {vote_acc:.4f}")
        print(f"  majority-vote confusion (rows true, cols pred; "
              f"order {CLASSES}):\n{cm}")
    saved["summary"] = summary
    RESULTS.write_text(json.dumps(saved), encoding="utf-8")
    print(f"saved {RESULTS}")


if __name__ == "__main__":
    main()
