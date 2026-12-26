"""ResumeDetect: re-test DistilBERT and RoBERTa on the
paraphrased resumes.

Same setup as train_transformers.py (256 tokens, batch 8, 3 epochs,
lr 2e-5), seed 42 ONLY (1 seed; the main experiment used 5 seeds and
that is too slow to repeat here). For each model and each fold k:
train once on the original train folds (fold != k), then predict TWO
test sets with the same trained model:
  (a) the original test-fold rows (fold == k)
  (b) the paraphrased test-fold AI rows (fold == k) plus the original
      authentic test-fold rows (authentic resumes were not paraphrased)
The training loop is copied line for line from run_one() in
train_transformers.py, so the (a) predictions should match the stored
seed-42 runs in results/transformers_results.json exactly; the script
checks that and reports it.

Progress saves after every run to
results/paraphrase_transformer_runs.json, so an interrupted job picks
up where it stopped.

Output: results/paraphrase_transformer_runs.json (+ summary printed)
Run with the project venv:
  ../hidden_files/venv/bin/python paraphrase_test_transformers.py
"""

import gc
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from torch.utils.data import DataLoader
from transformers import (AutoModelForSequenceClassification, AutoTokenizer,
                          get_linear_schedule_with_warmup)

from train_transformers import (BATCH, CLASSES, CLS2IDX, EPOCHS, LR,
                                MAX_LEN, MODELS, ResumeDataset, collate)

BASE = Path(__file__).parent
CORPUS = BASE / "corpus"
PARA = BASE / "results" / "paraphrased" / "paraphrased.jsonl"
RUNS_FILE = BASE / "results" / "paraphrase_transformer_runs.json"
STORED = BASE / "results" / "transformers_results.json"

SEED = 42
MODELS_TO_RUN = ["distilbert", "roberta"]


def load_original():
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
            rows.append((r["text"], CLS2IDX[label], int(r["fold"])))
    return rows


def load_paraphrased():
    rows = []
    for line in open(PARA, encoding="utf-8"):
        r = json.loads(line)
        rows.append((r["text"], CLS2IDX[r["true_class"]],
                     int(r["fold"]), r["original_id"]))
    return rows


def run_one_two_tests(model_name, train_rows, test_rows_orig,
                      test_rows_para, seed):
    """Mirror of run_one() in train_transformers.py, but predicts two
    test sets from the one trained model. Training is identical."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    tok = AutoTokenizer.from_pretrained(model_name)
    train_enc = tok([t for t, _, _ in train_rows], truncation=True,
                    max_length=MAX_LEN)
    test_enc_o = tok([t for t, _, _ in test_rows_orig], truncation=True,
                     max_length=MAX_LEN)
    test_enc_p = tok([t for t, _, _ in test_rows_para], truncation=True,
                     max_length=MAX_LEN)
    train_ds = ResumeDataset(train_enc, [y for _, y, _ in train_rows])
    test_ds_o = ResumeDataset(test_enc_o, [y for _, y, _ in test_rows_orig])
    test_ds_p = ResumeDataset(test_enc_p, [y for _, y, _ in test_rows_para])
    train_dl = DataLoader(train_ds, batch_size=BATCH, shuffle=True,
                          collate_fn=collate)
    test_dl_o = DataLoader(test_ds_o, batch_size=16, collate_fn=collate)
    test_dl_p = DataLoader(test_ds_p, batch_size=16, collate_fn=collate)

    model = AutoModelForSequenceClassification.from_pretrained(
        model_name, num_labels=3)
    opt = torch.optim.AdamW(model.parameters(), lr=LR)
    steps = len(train_dl) * EPOCHS
    sched = get_linear_schedule_with_warmup(opt, int(0.1 * steps), steps)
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

    def predict(dl):
        preds = []
        with torch.no_grad():
            for batch in dl:
                batch.pop("labels")
                logits = model(**batch).logits
                preds.extend(logits.argmax(dim=-1).tolist())
        return preds

    pred_o = predict(test_dl_o)
    pred_p = predict(test_dl_p)
    y_o = [y for _, y, _ in test_rows_orig]
    y_p = [y for _, y, _ in test_rows_para]
    del model
    gc.collect()
    return (y_o, pred_o), (y_p, pred_p)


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
    para_by_id = {r[3]: r for r in para}
    # map original id -> paraphrased row; need ids for original rows
    folds = json.loads((CORPUS / "folds.json").read_text(encoding="utf-8"))
    orig_ids = []
    for line in open(CORPUS / "authentic_it_engineering.jsonl",
                     encoding="utf-8"):
        orig_ids.append(json.loads(line)["id"])
    for name in ("generated", "enhanced"):
        label = "ai_generated" if name == "generated" else "ai_enhanced"
        for line in open(CORPUS / name / f"{label}.jsonl",
                         encoding="utf-8"):
            orig_ids.append(json.loads(line)["id"])
    assert len(orig_ids) == len(orig)

    stored = json.loads(STORED.read_text(encoding="utf-8"))
    stored_pred = {(r["model"], r["fold"]): r["y_pred"]
                   for r in stored["runs"] if r["seed"] == SEED}

    saved = {"runs": []}
    if RUNS_FILE.exists():
        saved = json.loads(RUNS_FILE.read_text(encoding="utf-8"))
    done = {(r["model"], r["fold"]) for r in saved["runs"]}
    print(f"already done: {len(done)} of 10 runs", flush=True)

    for short in MODELS_TO_RUN:
        model_name = MODELS[short]
        for k in range(5):
            if (short, k) in done:
                print(f"skip {short} fold {k} (already done)", flush=True)
                continue
            train_rows = [r for r in orig if r[2] != k]
            test_orig = [r for r in orig if r[2] == k]
            test_para = []
            for r, oid in zip(test_orig, [o for o, row in
                                          zip(orig_ids, orig)
                                          if row[2] == k]):
                if r[1] == CLS2IDX["authentic"]:
                    test_para.append(r)
                else:
                    p = para_by_id[oid]
                    test_para.append((p[0], p[1], p[2]))
            t0 = time.time()
            (y_o, pred_o), (y_p, pred_p) = run_one_two_tests(
                model_name, train_rows, test_orig, test_para, SEED)
            m_o, m_p = metrics(y_o, pred_o), metrics(y_p, pred_p)
            match = (stored_pred.get((short, k)) == pred_o)
            saved["runs"].append({
                "model": short, "fold": k, "seed": SEED,
                "seconds": round(time.time() - t0, 1),
                "matches_stored_seed42_original": bool(match),
                "y_true_orig": y_o, "y_pred_orig": pred_o,
                "y_true_para": y_p, "y_pred_para": pred_p,
                "metrics_original": m_o, "metrics_paraphrased": m_p})
            RUNS_FILE.write_text(json.dumps(saved), encoding="utf-8")
            print(f"{short} fold {k}: {time.time() - t0:.0f}s "
                  f"orig acc={m_o['accuracy']:.4f} "
                  f"gen={m_o['per_class_recall']['ai_generated']:.3f} "
                  f"enh={m_o['per_class_recall']['ai_enhanced']:.3f} "
                  f"bin={m_o['binary_accuracy']:.4f} | para "
                  f"acc={m_p['accuracy']:.4f} "
                  f"gen={m_p['per_class_recall']['ai_generated']:.3f} "
                  f"enh={m_p['per_class_recall']['ai_enhanced']:.3f} "
                  f"bin={m_p['binary_accuracy']:.4f} | "
                  f"matches stored seed-42: {match}", flush=True)

    print(f"\nsaved {RUNS_FILE} ({len(saved['runs'])} runs)")


if __name__ == "__main__":
    main()
