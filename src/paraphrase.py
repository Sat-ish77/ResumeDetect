"""ResumeDetect: paraphrasing robustness.

One round of automatic paraphrasing applied to the AI-labeled resumes
(36 generated + 180 enhanced = 216), then the detectors are re-tested
on the paraphrased versions (see paraphrase_test_baseline.py and
paraphrase_test_transformers.py).

Paraphraser: Vamsi/T5_Paraphrase_Paws (T5-base, free, local, CPU).
No API keys, no paid service. Fallback if outputs are poor:
tuner007/pegasus_paraphrase.

Method: resumes are split into lines, then sentences. A sentence with
8 or more words is paraphrased once with sampling (top_k=120,
top_p=0.98). Short lines (headings, skill lists, contact lines,
placeholders) are left unchanged, because a paraphrase model garbles
fragments. Markdown bold markers (**) are stripped before paraphrasing;
the paraphrased resume keeps the line breaks and bullet structure but
not the bold markers. Content and facts are kept, wording changes.

If a paraphrase comes back identical to its input, it is retried once
with a fresh sample. If it is still identical, empty, or under 40% of
the input length, the original sentence is kept and counted.

Progress is saved after every resume (append to the jsonl + a progress
file), so an interrupted run picks up where it stopped.

Output: results/paraphrased/paraphrased.jsonl, one row per resume:
  id, original_id, text, original_text, true_class, generator, fold,
  paraphraser

Run with the project venv:
  ../hidden_files/venv/bin/python paraphrase.py
"""

import json
import re
import time
from pathlib import Path

import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

BASE = Path(__file__).parent
CORPUS = BASE / "corpus"
OUT_DIR = BASE / "results" / "paraphrased"
OUT_FILE = OUT_DIR / "paraphrased.jsonl"
PROGRESS_FILE = BASE / "results" / "paraphrase_progress.json"
EXAMPLES_FILE = OUT_DIR / "examples.txt"

PARAPHRASER = "Vamsi/T5_Paraphrase_Paws"
BATCH = 8
MIN_WORDS = 8
MAX_INPUT_TOKENS = 128
MAX_NEW_TOKENS = 128

torch.set_num_threads(2)

SENT_SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(])")


def split_sentences(text):
    """Resume text -> list of (line_no, sent_no, sentence) plus a map
    to rebuild the text. Returns (lines, flat) where lines is a list of
    lists of sentence dicts."""
    lines = []
    for line in text.split("\n"):
        stripped = line.strip()
        bullet = stripped.startswith("- ")
        core = stripped[2:] if bullet else stripped
        core = core.replace("**", "").strip()
        if not core:
            lines.append({"bullet": bullet, "sents": []})
            continue
        parts = [p.strip() for p in SENT_SPLIT.split(core) if p.strip()]
        # do not split after abbreviations like B.S., M.S., Ph.D., Dr.
        merged = []
        for p in parts:
            if merged and re.search(r"\b[A-Za-z]{1,2}\.$", merged[-1]):
                merged[-1] = merged[-1] + " " + p
            else:
                merged.append(p)
        parts = merged
        lines.append({"bullet": bullet,
                      "sents": [{"text": p,
                                 "paraphrase": len(p.split()) >= MIN_WORDS}
                                for p in parts]})
    return lines


def rebuild(lines):
    out = []
    for ln in lines:
        if not ln["sents"]:
            out.append("")
            continue
        joined = " ".join(s["text"] for s in ln["sents"])
        out.append(("- " if ln["bullet"] else "") + joined)
    return "\n".join(out)


def norm(s):
    return re.sub(r"\s+", " ", s.strip().lower()).rstrip(".!? ")


def main():
    rows = []
    for line in open(CORPUS / "generated" / "ai_generated.jsonl",
                     encoding="utf-8"):
        rows.append(json.loads(line))
    for line in open(CORPUS / "enhanced" / "ai_enhanced.jsonl",
                     encoding="utf-8"):
        rows.append(json.loads(line))
    print(f"AI rows to paraphrase: {len(rows)}", flush=True)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    done_ids = set()
    if OUT_FILE.exists():
        for line in open(OUT_FILE, encoding="utf-8"):
            done_ids.add(json.loads(line)["original_id"])
    print(f"already done: {len(done_ids)}", flush=True)
    todo = [r for r in rows if r["id"] not in done_ids]
    print(f"to do: {len(todo)}", flush=True)

    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(PARAPHRASER)
    model = AutoModelForSeq2SeqLM.from_pretrained(PARAPHRASER)
    model.eval()
    print(f"model loaded in {time.time() - t0:.0f}s", flush=True)

    stats = {"resumes_done": len(done_ids), "sentences_seen": 0,
             "sentences_paraphrased": 0, "sentences_unchanged_short": 0,
             "identical_after_retry": 0, "failed_kept_original": 0,
             "resumes_identical_to_original": 0,
             "resumes_empty": 0}
    if PROGRESS_FILE.exists():
        stats = json.loads(PROGRESS_FILE.read_text(encoding="utf-8"))

    examples = []
    if EXAMPLES_FILE.exists():
        examples = EXAMPLES_FILE.read_text(encoding="utf-8").splitlines()

    def paraphrase_batch(sents):
        """One sampled paraphrase per input sentence. Returns list of
        strings, same order."""
        inputs = ["paraphrase: " + s + " </s>" for s in sents]
        enc = tok(inputs, padding=True, truncation=True,
                  max_length=MAX_INPUT_TOKENS, return_tensors="pt")
        with torch.no_grad():
            out = model.generate(
                **enc, max_new_tokens=MAX_NEW_TOKENS, do_sample=True,
                top_k=120, top_p=0.98, early_stopping=True,
                num_return_sequences=1, pad_token_id=tok.pad_token_id)
        return [tok.decode(o, skip_special_tokens=True,
                           clean_up_tokenization_spaces=True).strip()
                for o in out]

    def paraphrase_one(s):
        """Paraphrase a single sentence, with one retry if the first
        try comes back identical. Returns (text, status) where status
        is 'ok', 'identical', or 'failed'."""
        outs = paraphrase_batch([s])
        cand = outs[0]
        if norm(cand) == norm(s) or not cand:
            cand = paraphrase_batch([s])[0]
        if norm(cand) == norm(s):
            return s, "identical"
        if not cand or len(cand.split()) < 0.4 * len(s.split()):
            return s, "failed"
        return cand, "ok"

    n_done = 0
    for r in todo:
        lines = split_sentences(r["text"])
        # collect the sentences that need paraphrasing
        todo_sents = []
        for ln in lines:
            for s in ln["sents"]:
                if s["paraphrase"]:
                    todo_sents.append(s)
                    stats["sentences_seen"] += 1
                else:
                    stats["sentences_unchanged_short"] += 1
        # batch them for speed; retries handled one by one after
        for i in range(0, len(todo_sents), BATCH):
            chunk = todo_sents[i:i + BATCH]
            outs = paraphrase_batch([s["text"] for s in chunk])
            for s, cand in zip(chunk, outs):
                if norm(cand) == norm(s["text"]) or not cand:
                    cand, status = paraphrase_one(s["text"])
                    if status == "identical":
                        stats["identical_after_retry"] += 1
                    elif status == "failed":
                        stats["failed_kept_original"] += 1
                    else:
                        stats["sentences_paraphrased"] += 1
                        s["text"] = cand
                        continue
                    s["text"] = cand  # kept original
                elif len(cand.split()) < 0.4 * len(s["text"].split()):
                    stats["failed_kept_original"] += 1
                    # keep original: s["text"] unchanged
                else:
                    stats["sentences_paraphrased"] += 1
                    s["text"] = cand
        new_text = rebuild(lines)
        if not new_text.strip():
            stats["resumes_empty"] += 1
            print(f"WARNING empty paraphrase for {r['id']}, keeping "
                  f"original", flush=True)
            new_text = r["text"]
        if norm(new_text) == norm(r["text"]):
            stats["resumes_identical_to_original"] += 1
        if len(examples) < 12:
            # keep a few before/after pairs for the writeup
            examples.append(f"--- {r['id']} ({r['class']}) ---")
            examples.append("ORIGINAL (first 400 chars): "
                            + r["text"][:400].replace("\n", " | "))
            examples.append("PARAPHRASED (first 400 chars): "
                            + new_text[:400].replace("\n", " | "))
        row = {"id": "para_" + r["id"], "original_id": r["id"],
               "text": new_text, "original_text": r["text"],
               "true_class": r["class"], "generator": r["generator"],
               "fold": int(r["fold"]), "paraphraser": PARAPHRASER}
        with open(OUT_FILE, "a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
        stats["resumes_done"] += 1
        n_done += 1
        PROGRESS_FILE.write_text(json.dumps(stats, indent=2),
                                 encoding="utf-8")
        if n_done % 10 == 0:
            el = time.time() - t0
            print(f"{stats['resumes_done']}/216 resumes, "
                  f"{stats['sentences_paraphrased']} sentences "
                  f"paraphrased, {el:.0f}s elapsed "
                  f"({el / max(n_done, 1):.1f}s per resume)",
                  flush=True)

    EXAMPLES_FILE.write_text("\n".join(examples) + "\n", encoding="utf-8")
    print("\n=== PARAPHRASING DONE ===")
    print(json.dumps(stats, indent=2))
    print(f"saved {OUT_FILE}")
    print(f"examples in {EXAMPLES_FILE}")


if __name__ == "__main__":
    main()
