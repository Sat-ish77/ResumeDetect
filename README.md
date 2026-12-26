# ResumeDetect

Can small classifiers separate **real resumes**, **AI-polished resumes**, and **fully invented resumes**?

ResumeDetect is an evaluation project about a harder hiring question than “human or AI?” A real person who used AI for wording is different from a fake person. Fully AI-written does not automatically mean dishonest. It means verify more carefully.

## Headline finding

RoBERTa scored **95.2% overall accuracy** and still caught only **12 of 36** fully invented resumes by majority vote.

A simple **TF-IDF + XGBoost** baseline caught **36 of 36**.

Accuracy hid the failure that mattered most.

![Main results](figures/01_main_results.svg)

## Dataset design

The study corpus contained **454 resumes**:

- **238 authentic** IT and engineering resumes from a public CC0 resume dataset
- **180 AI-polished** resumes: 60 authentic source resumes polished once each by GPT-4o, GPT-OSS, and Claude
- **36 fully invented** resumes: 12 created by each generator from fictional personas and job descriptions

Evaluation used five source-level folds. Each authentic resume and all polished versions derived from it stayed in the same fold, so models could not memorize a person in training and recognize that person in testing.

Raw resumes are **not redistributed in this public repository**. See [DATA.md](DATA.md).

## Models compared

- **TF-IDF + XGBoost baseline:** word unigrams and bigrams, 50,000 features, sublinear TF, 400 XGBoost trees. Reads the full resume.
- **DistilBERT:** fine-tuned pretrained transformer. Reads the first 256 tokens.
- **RoBERTa:** fine-tuned pretrained transformer. Reads the first 256 tokens.

Transformer evaluation used 5 folds x 5 seeds = 25 runs per model.

## Main results

| Model | Overall accuracy | Macro F1 | Real vs AI-involved | Fully invented caught |
| --- | ---: | ---: | ---: | ---: |
| TF-IDF + XGBoost | 90.8% | 0.902 | 92.6% | 36/36 |
| DistilBERT | 93.0% | 0.741 | 99.1% | 6/36 majority vote |
| RoBERTa | 95.2% | 0.823 | 99.9% | 12/36 majority vote |

RoBERTa was strongest at separating real resumes from AI-involved resumes. The baseline was strongest at exact invented-resume detection. They failed on opposite boundaries:

- **Real | Polished:** “Did AI touch this?” RoBERTa was strong.
- **Polished | Fully invented:** “Is this person fake?” TF-IDF + XGBoost was strong.

## Unseen generator test

Each generator was held out once. Models trained on AI resumes from two generators and tested on the third.

![Cross-generator results](figures/02_cross_generator.svg)

- RoBERTa scored **0/12** exact fully invented resumes for every held-out generator, usually calling them polished.
- TF-IDF + XGBoost caught **11/12** fully invented resumes for every held-out generator.
- The baseline missed most held-out GPT-4o and Claude polished resumes.

## Additional stress tests

- **Paraphrasing:** all 216 AI resumes were paraphrased once. DistilBERT was hurt most. The baseline kept 36/36 fully invented recall. RoBERTa changed little, with the caveat that it reads only 256 tokens.
- **Public detector pilot:** GPTZero and Originality.ai separated real from AI-involved resumes in a tiny 15-resume pilot, but often overcalled polished resumes as fully AI. This was a pilot, not a stable accuracy estimate.
- **Resume-tailoring audit:** 30 authentic resumes were tailored by a resume tool. The baseline flagged 29/30 as AI-involved and RoBERTa flagged 30/30, while exact polished versus fully written labels were unstable.
- **False accusations:** in the main test, RoBERTa falsely flagged 0/238 authentic resumes, DistilBERT flagged 3/238, and the baseline flagged 7/238. No model called an authentic resume fully invented.

## Lesson

A resume detector should be a **triage signal for human verification**, not an automatic rejection machine.

AI assistance is not the same as fabrication. A flag should trigger claim checking, work-sample review, references, or interview depth. It should not decide a person’s future by itself.

## Repository contents

- `src/` experiment and training scripts
- `results/` aggregate result JSON files
- `figures/` result charts
- `docs/` error-analysis and paraphrase-robustness notes
- `DATA.md` data provenance, privacy, and reconstruction notes

## Reproduction outline

Install dependencies:

```bash
pip install -r requirements.txt
```

Prepare a corpus with the schema described in `DATA.md`, then run the scripts in `src/`. API keys for optional corpus generation must be supplied through environment variables. Never commit keys or raw resumes.

## Limitations

- 454 resumes is small.
- Authentic resumes were older, pre-LLM-era style.
- Fully invented class contained only 36 resumes.
- Transformers read only the first 256 tokens.
- Public-detector testing used only 15 resumes.
- Results describe this controlled setup, not universal production accuracy.

## License

Code is released under the MIT License. Dataset rights and privacy constraints are described in `DATA.md`.
