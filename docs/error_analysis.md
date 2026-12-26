# ResumeDetect: false-positive and error analysis

Plain numbers first, then what they mean.
All figures come from `results/error_analysis.json`, built by `error_analysis.py`.

## How the numbers were made

Every prediction was mapped back to its resume id. The stored `y_true`
lists in `transformers_results.json` (50 runs) and
`cross_generator_results.json` (30 runs) were checked against the corpus
order and matched with 0 mismatches, so the mapping is exact.

Transformer predictions are the majority vote of the 5 seeds per fold,
one prediction per resume. This is the honest deployment view: it is
stricter than pooling all 5 seeds together, and it changes the
fully AI-written recall. Pooled across seeds, RoBERTa catches 75 of 180
generated predictions; by majority vote it catches 12 of 36 resumes.
DistilBERT pools at 38 of 180 and votes at 6 of 36. The report should
quote one of these two views and say which one it is.

The baseline has no stored per-resume predictions, so it was retrained
per fold with the exact setup from `train_baseline.py`. The retrained
summed confusion matrix matches the saved file exactly, so the
per-resume baseline predictions are the same model that produced the
headline numbers.

The 5 seeds agree with each other on most resumes: DistilBERT is
unanimous on 428 of 454 resumes (94.3 percent), RoBERTa on 424 of 454
(93.4 percent). The disagreement sits almost entirely on the
fully AI-written class, which is where both transformers are weakest.

## Headline numbers, main experiment (majority vote, one prediction per resume)

Confusion tables, rows are the true class, columns are the predicted class,
order authentic, fully AI-written, AI-polished.

| Model | Accuracy | False-positive rate on real resumes | Real resumes flagged | AI-polished missed (called real) | Fully AI-written caught |
|---|---|---|---|---|---|
| Baseline | 0.9053 | 2.94 percent (7 of 238) | 7 | 28 of 180 (15.6 percent) | 36 of 36 (100 percent) |
| DistilBERT | 0.9229 | 1.26 percent (3 of 238) | 3 | 2 of 180 (1.1 percent) | 6 of 36 (16.7 percent) |
| RoBERTa | 0.9427 | 0.00 percent (0 of 238) | 0 | 1 of 180 (0.6 percent) | 12 of 36 (33.3 percent) |

Real vs AI (binary) accuracy by majority vote: baseline 0.9229,
DistilBERT 0.9890, RoBERTa 0.9978. No model ever called a fully
AI-written resume real: the false-negative rate on fully AI-written
resumes is 0 for all three models. The errors are all about the line
between real, polished, and fully written, never about missing AI
altogether.

Per-fold false-positive rate for the baseline: fold 0 is 0 percent,
fold 1 is 2.08 percent, fold 2 is 2.08 percent, fold 3 is 6.38 percent,
fold 4 is 4.26 percent. The baseline misses polished resumes worst in
fold 1 (25.6 percent of that fold's polished resumes called real) and
best in fold 2 (4.8 percent).

## False positives: real resumes flagged as AI

This is the part with direct hiring harm. A false positive means a real
person's resume gets marked as AI-written.

Two facts soften the harm and one fact sharpens it. First, no model ever
called a real resume fully AI-written. All 7 baseline false positives,
all 3 DistilBERT false positives, and all 0 RoBERTa false positives are
"polished" calls, not "fully written" calls. Second, RoBERTa flagged
zero real resumes in all 25 runs, not just by majority vote: 0 of 1190
pooled predictions. Third, the resumes that do get flagged are not
random. They are a recognizable kind of resume, which means the harm
would fall unevenly.

Who gets flagged by the baseline (7 resumes: 48037995, 24647794,
25930778, 15858254, 12488356, 17488801, 38220146):

- 6 of the 7 are ENGINEERING resumes, against about half of the real
  corpus. Only 1 is INFORMATION-TECHNOLOGY.
- They are shorter than other real resumes: 645 words on average
  against 890 for the rest of the real class.
- They carry fewer numbers: 68 digits on average against 98, and 0.3
  percent signs against 0.9.
- Generic phrasing is not the trigger: they average 1.3 generic phrases,
  exactly the same as other real resumes.
- Two of them are repeat offenders. Resumes 38220146 and 25930778 are
  flagged in at least 3 of the 4 settings tested (in-domain plus the
  three cross-generator runs). Resume 38220146 is flagged by the baseline
  in-domain, held out GPT-OSS, and held out GPT-4o.

Example, resume 24647794, flagged by both the baseline and DistilBERT:
"Proficient Entry Level Electrical Engineer with excellent technical,
analytical and communication skills."

Example, resume 38220146, flagged by the baseline in three settings:
"Operations and Manufacturing Engineering Manager with more than 12
years of experience in high-volume global operations."

No resume is flagged by all three models. The baseline and DistilBERT
share 2 false positives (24647794, 38220146). RoBERTa shares none,
because it has none. So the false-positive sets are small and mostly
model-specific, except for the two short ENGINEERING resumes above,
which two different models both mistrust.

Reading: the baseline mistrusts short, number-light ENGINEERING resumes.
A real engineer who writes a short resume with few quantified results
looks, to a word-counting model, like a polished resume. That is a
plausible bias against junior or non-IT engineers, and it is worth one
line in the report.

## False negatives: AI resumes called real

The baseline's weak spot is polished resumes called real: 28 of 180
(15.6 percent). The transformers almost never make this mistake:
DistilBERT misses 2 of 180, RoBERTa misses 1 of 180.

The baseline misses are not spread evenly across generators:

| Polishing model | Missed by baseline (called real) |
|---|---|
| Claude | 18 of 60 (30.0 percent) |
| GPT-4o | 8 of 60 (13.3 percent) |
| GPT-OSS | 2 of 60 (3.3 percent) |

Claude polishes smoothest, GPT-OSS least. The missed polished resumes
carry far fewer bracketed placeholders than other polished resumes
(1.2 per resume against 4.0), less markdown bold (18.5 against 23.6),
and slightly fewer digits (47 against 52). The baseline leans on
placeholders like [Your Name] as an AI tell, and Claude and GPT-4o leave
fewer of them behind.

The misses also cluster by source resume. Of the 60 source resumes,
39 have none of their 3 polished versions missed, 15 have 1 missed,
5 have 2 missed, and 1 has all 3 missed. That source is 17108676, a
mechanical engineering intern resume of 722 words. All three polished
versions are much shorter (GPT-OSS 412 words, GPT-4o 390, Claude 465)
and all three slipped past the baseline.

Example, enh-claude-17108676, missed by the baseline: "Mechanical
engineering graduate (B.S.) and certified Engineer-in-Training (EIT,
October 2015) with hands-on experience in SolidWorks and AutoCAD
design." Zero brackets, zero bold markers. It reads exactly like a clean
human resume, because the polish condensed the resume by about a third
and stripped every formatting tell.

Another hard source is 24083609, a retired infosec specialist. Its
Claude polish is only 276 words, with zero brackets and zero bold, and
it is missed by both the baseline and DistilBERT. The same source's
authentic version is in the free detector sample, where both public
detectors correctly called it human.

The other direction also happens: 8 polished resumes are called fully
AI-written by the baseline, and these are the heavily formatted ones,
with 35 bold markers on average against 22 for other polished resumes,
75 digits against 50, and 1.4 percent signs against 0.8. So the
baseline's polished class is squeezed from both sides: quiet polishes
read as real, loud polishes read as fully written.

RoBERTa's single miss is enh-gptoss-12763627. It is the opposite of a
quiet polish: 706 words, 6 brackets, 54 bold markers, 3 percent signs.
It opens with "**[Your Name]** [City, State] • [Phone] • [Email] •
[LinkedIn] • [GitHub]". Heavy formatting does not always mean AI to
RoBERTa. Its source, 12763627, is a hard source in general: the baseline
missed all three of its polished versions too.

## The generated vs polished collapse

Both transformers catch fully AI-written resumes badly, and they fail
in the same direction: they call them polished, never real. DistilBERT
calls 30 of 36 fully written resumes polished. RoBERTa calls 24 of 36
polished. The 6 that DistilBERT catches and the 12 that RoBERTa catches
are not the longest or the most formatted ones. Within the fully written
class, the collapsed resumes carry more digits (DistilBERT 17.8 against
9.3 for the caught ones, RoBERTa 19.6 against 10.0) and more generic
phrases (DistilBERT 2.3 against 0.8). Length is the same (about 356
words either way) and bracket counts are the same. So there is no simple
surface signal that separates fully written from polished for these
models. The boundary is fragile, and the seed disagreement proves it:
most of the 36 fully written resumes are caught by some seeds and missed
by others, which is why the pooled recall (RoBERTa 75 of 180) looks much
better than the majority-vote recall (12 of 36).

Example, gen-gptoss-p01-jd_backend_python, called polished by both
transformers: "Backend-focused software engineer with a B.S. in Computer
Science." Example, gen-claude-p02-jd_backend_python, called polished by
both: "Data-focused engineer with 2 years of experience building and
maintaining production Python and SQL pipelines."

For the report, the honest line is: the transformers are excellent at
real vs AI, but they cannot reliably tell a fully AI-written resume from
a polished one. Only the baseline can, and it pays for that with its
15.6 percent miss rate on polished resumes.

## Cross-generator errors

Baseline, per held-out generator (310 test resumes each):

| Held out | False-positive rate | Polished missed (called real) | Fully written caught |
|---|---|---|---|
| GPT-OSS | 2.94 percent (7 of 238) | 1 of 60 (1.7 percent) | 11 of 12 |
| GPT-4o | 0.42 percent (1 of 238) | 40 of 60 (66.7 percent) | 11 of 12 |
| Claude | 1.26 percent (3 of 238) | 55 of 60 (91.7 percent) | 11 of 12 |

The baseline's cross-generator failure is entirely about polished
resumes from GPT-4o and Claude. And it is driven by the source resume,
not the generator: 38 sources are missed under both held-out GPT-4o and
held-out Claude. The same real resumes polish into human-looking text no
matter which model polishes them. Of the 28 polished resumes the baseline
misses in-domain, 18 are also missed under held-out Claude and 8 under
held-out GPT-4o.

RoBERTa cross-generator: zero false positives on all three held-out
generators, zero polished resumes missed, but zero fully written resumes
caught (0 of 12 on each). Every fully written resume is called polished.
The two models are exact opposites on this test, and that contrast is
the cleanest result in the project.

## Public detectors on the 15-resume sample

Small sample, 5 per class, so these are pilot numbers, not stable
estimates. GPTZero and Originality.ai both score 15 of 15 on the binary
call (real vs AI). GPTZero called 2 of the 5 polished resumes Mixed
("AI Polished", 99 to 100 percent Mixed) instead of a clean AI call,
which is the only hesitation either public detector showed. Originality
scored the polished resumes at 87 to 97 percent Likely AI, with the two
lowest scores (87 and 90 percent) on the GPT-4o and Claude polishes.
On the same 15 resumes, our models score 15 of 15 binary as well; on
the 3-class call the baseline gets 15 of 15, DistilBERT 13 of 15, and
RoBERTa 12 of 15, because the transformers call fully written resumes
polished. With n equal to 15, this comparison cannot rank the detectors.
It only shows the public detectors do not share our models' weak spot
on this tiny sample.

## What this means for hiring fairness

1. RoBERTa is the safest model for real applicants: zero false positives
   in 25 runs. If a hiring screen must use one model, it is RoBERTa,
   and any flag it raises should still go to a human.
2. The baseline's false positives fall on short, number-light
   ENGINEERING resumes. Deployed as a screen, it would mistrust exactly
   the applicants who write plainly and quantify least, which is a bias
   worth naming in the report.
3. No model in this project ever called a real resume fully AI-written.
   The worst false alarm is a "polished" call. A deployment should keep
   that distinction, because "polished" is a weaker claim than "faked".
4. The baseline misses polished resumes from Claude at 30 percent
   in-domain and 91.7 percent on a new generator. A screen built on it
   would pass most Claude-polished resumes while flagging short real
   ones. That is the worst combination for fairness, and it is the main
   reason the baseline cannot be the deployed model on its own.
5. The generated vs polished line is not a solved problem for any model
   here. Any claim in the report about catching fully AI-written resumes
   should carry the majority-vote numbers (RoBERTa 12 of 36), not the
   pooled-across-seeds numbers (75 of 180), because the pooled numbers
   count the same resume five times.

## Limits of this analysis

- The fully AI-written class has only 36 resumes. Every generated-class
  rate here has a wide margin, and one resume is worth 2.8 percentage
  points.
- Majority vote is one reasonable way to combine 5 seeds. A deployed
  model would be a single seed, and its numbers would sit somewhere
  between the pooled and majority-vote views.
- The transformers see only the first 256 tokens of each resume. Errors
  that depend on later sections are invisible to them and invisible to
  this analysis.
- The public-detector comparison uses 15 resumes. It is a pilot, and the
  GPTZero Mixed calls are recorded from session notes, not from the
  saved scan file, which stores binary calls only.
- Feature comparisons (word counts, brackets, bold markers, digits) are
  averages over small error sets. They describe patterns, they do not
  prove causes. The generator gradient (Claude smoothest, GPT-OSS
  least) is the one pattern with enough counts to trust.
