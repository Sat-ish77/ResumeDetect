# Paraphrasing robustness (proposal step 5)

## What was done

One round of automatic paraphrasing was applied to all 216 AI resumes
(36 fully AI-written + 180 AI-polished). Each resume was split into
sentences, and every sentence of 8 or more words was rewritten once by
a paraphrase model. Short lines (headings, skill lists, contact lines,
placeholders) were left unchanged, because a paraphrase model garbles
fragments. The 238 authentic resumes were not paraphrased. All three
classifiers were then re-tested on the paraphrased resumes and compared
against the same resumes before paraphrasing, so the drop is measured
on identical resumes.

Paraphraser: Vamsi/T5_Paraphrase_Paws (T5-base, free, local, CPU).
No API keys and no paid service were used. Sampling with top_k=120,
top_p=0.98. The work took about 2 hours on CPU.

Paraphrase quality: 5,625 sentences were candidates, 5,427 were
rewritten (96.5 percent). 196 sentences came back identical even after
one retry and 2 failed, so those were kept as the original and counted.
No resume came out empty and no resume came out identical to its
original. Word counts barely moved (500 words on average before, 516
after). The rewrites keep the meaning in almost all cases, but the
model has small flaws: it sometimes rewords a placeholder (for
example "[City, State]" became "[Metropolitan] [Land & State]"),
drops a hyphen ("hands-on" became "handson"), and in testing it once
misspelled a proper noun ("Coursera" became "Cursera"). These flaws
are part of what automatic paraphrasing looks like, and they are
reported here rather than hidden.

## Headline numbers

Pooled over all 5 folds (454 test resumes). Transformer numbers are
seed 42 only. The original side was re-run with the same trained
models, not copied from the main experiment, and the re-run predictions
on the original resumes match the stored seed-42 runs exactly.

| Model | Accuracy, original to paraphrased | Real vs AI, original to paraphrased | Fully AI-written recall | AI-polished recall |
|---|---|---|---|---|
| TF-IDF + XGBoost baseline | 0.9053 to 0.8722 (drop 0.033) | 0.9229 to 0.8965 (drop 0.026) | 1.000 to 1.000 (36 of 36, no change) | 0.800 to 0.717 (144 to 129 of 180) |
| DistilBERT | 0.9273 to 0.8458 (drop 0.082) | 0.9846 to 0.9229 (drop 0.062) | 0.278 to 0.028 (10 to 1 of 36) | 0.983 to 0.828 (177 to 149 of 180) |
| RoBERTa | 0.9449 to 0.9405 (drop 0.004) | 1.0000 to 1.0000 (no change) | 0.306 to 0.278 (11 to 10 of 36) | 1.000 to 0.994 (180 to 179 of 180) |

Authentic recall is unchanged for every model (baseline 0.971,
DistilBERT 0.983, RoBERTa 1.000), because the authentic resumes were
not paraphrased, so their predictions are the same by construction.

## Which class evades most

Two different things happen, and they should not be mixed up.

First, fully AI-written resumes collapse for DistilBERT. Its
generated recall falls from 0.278 to 0.028: after paraphrasing, only
1 of 36 fully AI-written resumes is still called fully AI-written.
But those resumes do not escape as real. They are called polished
instead (35 of 36). So DistilBERT loses the distinction between
fully written and polished, not the real-vs-AI distinction.

Second, AI-polished resumes escape as real. This is the binary
evasion that matters most, and it grows for two models:

| Model | AI resumes called real, original | AI resumes called real, paraphrased |
|---|---|---|
| Baseline | 28 of 216 (all polished) | 40 of 216 (all polished) |
| DistilBERT | 3 of 216 (all polished) | 31 of 216 (all polished) |
| RoBERTa | 0 of 216 | 0 of 216 |

No fully AI-written resume was ever called real, before or after
paraphrasing, by any model.

## What it means

Paraphrasing is a real evasion attack, but it does not beat every
model. DistilBERT is the most hurt: it loses 0.082 accuracy and its
fully AI-written detection nearly disappears. The baseline is hurt
less: its accuracy drops 0.033, its fully AI-written recall stays
perfect at 36 of 36, and only polished resumes slip through more
often. RoBERTa is barely touched: accuracy drops 0.004, real-vs-AI
stays perfect at 1.0000, and no AI resume escapes as real. Across
the 5 folds, RoBERTa changed its prediction on only 4 of 454 resumes
after paraphrasing. That makes RoBERTa the most paraphrase-proof
model in this project, and it strengthens the case for RoBERTa as the
best model overall, even though it still cannot separate fully
AI-written from polished resumes.

## Limitations

- Transformers were re-tested with seed 42 only. The main experiment
  used 5 seeds. One seed is enough to show the direction and size of
  the drop, but the exact numbers would move a little with more seeds.
- Both transformers see only the first 256 tokens of each resume.
  Paraphrasing later in a resume is invisible to them. That may
  partly explain why RoBERTa looks so robust here, and the report
  should say so.
- Only one paraphrase round was run, with a small T5-base paraphraser.
  A stronger paraphraser, or a second round, might evade more.
- Short lines were left unchanged, so the paraphrased resumes are
  not fully rewritten. A human paraphrasing the whole resume,
  including headings and skill lines, could evade more.
- The public-detector part is not done yet. A 10-file sample (5
  fully AI-written + 5 polished, 3,088 words) is ready in
  results/paraphrase_sample/ with a manifest in
  results/paraphrase_sample.json. It fits the free credit left:
  GPTZero has 4,556 words left and Originality has 37 credits left
  (3,700 words). The scans have not been run.

## Where the numbers live

- results/paraphrased/paraphrased.jsonl: the 216 paraphrased resumes
  (with the original text kept alongside)
- results/paraphrase_results.json: the full per-model numbers
- results/paraphrase_transformer_runs.json: all 10 transformer runs
  (5 folds x 2 models, seed 42), with predictions
- results/paraphrase_baseline.json: the baseline re-test
- results/paraphrase_progress.json: paraphrasing stats
- results/paraphrase_sample.json + results/paraphrase_sample/:
  the 10-file sample for GPTZero and Originality
- paraphrase.py, paraphrase_test_baseline.py,
  paraphrase_test_transformers.py, paraphrase_sample.py,
  combine_paraphrase_results.py: the code that produced them
