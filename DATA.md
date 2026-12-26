# Data and privacy

This public repository does not redistribute raw resumes.

## Why

The authentic portion of the study corpus contains real people’s resume text. Even when a source dataset is publicly available, republishing full resumes in a new repository can amplify privacy exposure. The public-safe release therefore contains code, aggregate results, figures, and reconstruction notes, but not the raw corpus, tailored resume outputs, detector sample texts, or paraphrased resume texts.

## Corpus recipe

- 238 authentic IT and engineering resumes from the public `opensporks/resumes` dataset, derived from Kaggle/LiveCareer material and distributed as CC0 by that dataset.
- 60 authentic source resumes selected for polishing.
- GPT-4o, GPT-OSS 120B, and Claude each polished each selected source once, producing 180 AI-polished resumes.
- Six fictional personas crossed with four job descriptions produced 36 fully invented resumes, 12 per generator.
- Five folds were assigned at source-resume level before AI variants were evaluated. Authentic resumes and their polished variants shared a fold.

## Expected local schema

Training scripts expect JSONL files with fields similar to:

```json
{"id": "example-id", "class": "authentic", "fold": "0", "text": "Resume text..."}
{"id": "example-id", "class": "ai_enhanced", "generator": "gpt4o", "source_id": "source-id", "fold": "0", "text": "Resume text..."}
{"id": "example-id", "class": "ai_generated", "generator": "claude", "persona_id": "p01", "fold": "0", "text": "Resume text..."}
```

Keep local corpus files outside Git history. The included `.gitignore` excludes common corpus and credential paths, but always inspect `git status` before committing.

## Credentials

Optional generation scripts read provider keys from environment variables:

- `GROQ_API_KEY`
- `OPENAI_API_KEY`
- `ANTHROPIC_API_KEY`

Never commit `.env` files or API keys.
