"""ResumeDetect - Step 1: fold assignment (pre-registration).

Why this is first: the proposal says train/test splits are made BY SOURCE
RESUME, so an authentic resume and its AI-enhanced version always land on
the same side of the split. We assign folds NOW, before any AI text is
generated, so no later step can accidentally leak.

Input : files/corpus/authentic_it_engineering.jsonl (238 rows, fields id/category/text/html)
Output: files/corpus/folds.json  {resume_id: fold 0-4}
Method: stratified 5-fold by category (IT vs Engineering), seeded RNG so the
split is reproducible. Run with:  python3 fold_assignment.py
"""

import json
import random
from collections import Counter
from pathlib import Path

CORPUS = Path(__file__).parent / "corpus" / "authentic_it_engineering.jsonl"
OUT = Path(__file__).parent / "corpus" / "folds.json"
N_FOLDS = 5
SEED = 42

rows = [json.loads(line) for line in open(CORPUS, encoding="utf-8")]
print(f"loaded {len(rows)} resumes")

# Group ids by category so each fold gets a fair share of IT and Engineering.
by_category = {}
for r in rows:
    by_category.setdefault(r["category"], []).append(r["id"])

rng = random.Random(SEED)
folds = {}
for category, ids in by_category.items():
    rng.shuffle(ids)  # same seed -> same shuffle every run
    for i, rid in enumerate(ids):
        folds[rid] = i % N_FOLDS

with open(OUT, "w", encoding="utf-8") as f:
    json.dump(folds, f, indent=1, sort_keys=True)

counts = Counter(folds.values())
print(f"wrote {OUT} ({len(folds)} ids)")
for fold in range(N_FOLDS):
    per_cat = Counter(
        r["category"] for r in rows if folds[r["id"]] == fold
    )
    print(f"  fold {fold}: {counts[fold]} total  {dict(per_cat)}")
