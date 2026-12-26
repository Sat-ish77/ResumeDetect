"""ResumeDetect - Step 2: generate the AI classes.

Two classes, two modes:
  generated: a model writes a resume FROM SCRATCH for a fictional persona
             applying to a job description. Same persona + same JD goes to
             every model, so the three generators are directly comparable.
  enhanced:  a model polishes an AUTHENTIC resume from our corpus for a job
             description. Facts must stay the same, no inventing jobs or
             skills. The output keeps the source resume's id and fold, so
             the before/after pair never splits across train/test.

Models (3 generators, for the cross-generator experiment):
  gptoss - Groq, openai/gpt-oss-120b, key from GROQ_API_KEY
           (llama-3.3-70b-versatile was retired by Groq on Aug 16, 2026
           and now returns 404 model_not_found; gpt-oss-120b is Groq's
           recommended replacement, same open-weight slot in the design)
  gpt4o  - OpenAI, gpt-4o, key from OPENAI_API_KEY
  claude - Anthropic, claude-sonnet-5-5, key from ANTHROPIC_API_KEY
           (claude-sonnet-4-20250514 is retired and returns 404;
           claude-sonnet-4-5-20250929 retires Nov 30, 2026, so use 5-5)

Only the Python standard library is used, no pip installs needed.
Keys come from environment variables, or from a .env file sitting next to
this script (lines like GROQ_API_KEY=...). Keys are never stored in this
file itself. Never share the .env file or commit it anywhere.

Safe to rerun: rows already written to an output file are skipped, so if
a run stops halfway (rate limit, Ctrl+C), run the same command again and
it picks up where it left off. One failed call no longer kills the run;
failures are listed at the end and a rerun retries just those.

Usage:
  python generate_ai_resumes.py --dry-run                  # show prompts, spend $0
  python generate_ai_resumes.py --mode both --limit 6      # small real test
  python generate_ai_resumes.py --mode both --limit 180    # THE full run:
        # generated makes all 36, enhanced makes 180 (60 sources x 3 models)
  python generate_ai_resumes.py --mode both --models gptoss,gpt4o

Outputs (JSONL, one resume per line):
  files/corpus/generated/ai_generated.jsonl
  files/corpus/enhanced/ai_enhanced.jsonl
Fields: id, class, generator, model, jd_id, persona_id or source_id,
fold, text.
"""

import argparse
import hashlib
import json
import os
import random
import time
import urllib.error
import urllib.request
from pathlib import Path

BASE = Path(__file__).parent
CORPUS = BASE / "corpus" / "authentic_it_engineering.jsonl"
FOLDS = BASE / "corpus" / "folds.json"
OUT_GENERATED = BASE / "corpus" / "generated" / "ai_generated.jsonl"
OUT_ENHANCED = BASE / "corpus" / "enhanced" / "ai_enhanced.jsonl"

N_FOLDS = 5
SLEEP_BETWEEN_CALLS = 1.0  # seconds, be polite to the APIs
MAX_RETRIES = 4  # per call; rate limits (HTTP 429) get long waits
MAX_CONSEC_FAILS = 3  # per model per run, then skip that model this run

# Cloudflare sits in front of Groq (and others) and bans Python urllib's
# default User-Agent ("Python-urllib/3.x") with a 403 "error code: 1010"
# before the request ever reaches the API, so even a perfect key fails.
# A normal browser User-Agent fixes it. Verified Nov 20, 2026: default UA
# got 403/1010 from Groq, browser UA got through to the real API.
USER_AGENT = ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
              "AppleWebKit/537.36 (KHTML, like Gecko) "
              "Chrome/126.0.0.0 Safari/537.36")

# --- providers: url, key env var, and how to shape the request --------------
PROVIDERS = {
    "gptoss": {
        "model": "openai/gpt-oss-120b",
        "url": "https://api.groq.com/openai/v1/chat/completions",
        "key_env": "GROQ_API_KEY",
        "kind": "openai",
    },
    "gpt4o": {
        "model": "gpt-4o",
        "url": "https://api.openai.com/v1/chat/completions",
        "key_env": "OPENAI_API_KEY",
        "kind": "openai",
    },
    "claude": {
        "model": "claude-sonnet-5-5",
        "url": "https://api.anthropic.com/v1/messages",
        "key_env": "ANTHROPIC_API_KEY",
        "kind": "anthropic",
    },
}

def load_dotenv():
    """Read a .env file next to this script (or in the current folder)
    into the environment. Lines look like GROQ_API_KEY=abc123. A key
    already set in the real environment wins. Standard library only."""
    for candidate in (BASE / ".env", Path.cwd() / ".env"):
        if not candidate.exists():
            continue
        for line in candidate.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            name, _, value = line.partition("=")
            name = name.strip()
            value = value.strip().strip('"').strip("'")
            if name and value:
                os.environ.setdefault(name, value)
        break


load_dotenv()

# --- job descriptions (short, realistic; expand this list to scale up) ------
JDS = [
    {
        "jd_id": "jd_backend_python",
        "field": "IT",
        "title": "Software Engineer, Backend (Python)",
        "text": "Backend engineer, Python and FastAPI, PostgreSQL, REST APIs, "
        "AWS. 2+ years building production services. CI/CD and testing "
        "experience preferred.",
    },
    {
        "jd_id": "jd_data_engineer",
        "field": "IT",
        "title": "Data Engineer",
        "text": "Data engineer, SQL, Python, ETL pipelines, data warehousing, "
        "Spark or dbt. 2+ years moving data reliably into production.",
    },
    {
        "jd_id": "jd_mechanical",
        "field": "ENG",
        "title": "Mechanical Engineer",
        "text": "Mechanical engineer, CAD (SolidWorks), prototyping, testing, "
        "manufacturing support. 2+ years in product development.",
    },
    {
        "jd_id": "jd_electrical",
        "field": "ENG",
        "title": "Electrical Engineer",
        "text": "Electrical engineer, circuit design, PCB layout, embedded "
        "systems, test and validation. 2+ years in hardware development.",
    },
]

# --- fictional personas. Same persona goes to every model, so the outputs
#     are directly comparable. Names and backgrounds are invented. -----------
PERSONAS = [
    {"persona_id": "p01", "field": "IT", "name": "Aarav Patel",
     "background": "B.S. Computer Science, 3 years experience. Python, "
     "FastAPI, PostgreSQL, AWS, Docker."},
    {"persona_id": "p02", "field": "IT", "name": "Maya Gurung",
     "background": "B.S. Information Technology, 2 years experience. Python, "
     "SQL, ETL pipelines, dbt, Spark."},
    {"persona_id": "p03", "field": "IT", "name": "Daniel Kim",
     "background": "B.S. Computer Science, 5 years experience. Python, "
     "Django, REST APIs, Kubernetes, CI/CD."},
    {"persona_id": "p04", "field": "ENG", "name": "Sara Ahmed",
     "background": "B.S. Mechanical Engineering, 3 years experience. "
     "SolidWorks, prototyping, tolerance analysis, manufacturing."},
    {"persona_id": "p05", "field": "ENG", "name": "James Carter",
     "background": "B.S. Electrical Engineering, 4 years experience. "
     "Circuit design, PCB layout, embedded C, test validation."},
    {"persona_id": "p06", "field": "ENG", "name": "Priya Nair",
     "background": "B.S. Mechanical Engineering, 2 years experience. CAD, "
     "3D printing, materials testing, product design."},
]

GENERATED_PROMPT = (
    "Write a complete, realistic one-page resume for the following candidate "
    "applying for this job. Write it from scratch, in the candidate's voice, "
    "as a real applicant would. Use only the background given, do not invent "
    "extra degrees, jobs, or employers. Output only the resume text, no "
    "explanations.\n\nCANDIDATE: {persona}\n\nJOB: {jd}"
)

ENHANCED_PROMPT = (
    "Improve and polish the following authentic resume so it fits this job "
    "description. Keep every fact the same: do not invent new jobs, skills, "
    "degrees, or employers, and do not remove real experience. Only improve "
    "wording, structure, and emphasis. Output only the improved resume text, "
    "no explanations.\n\nJOB: {jd}\n\nRESUME:\n{resume}"
)


def fold_for_persona(persona_id):
    """Same persona always lands in the same fold (stable hash)."""
    return int(hashlib.md5(persona_id.encode()).hexdigest(), 16) % N_FOLDS


def call_model(provider_name, prompt, dry_run=False):
    """One chat completion call. Returns the model's text, or the prompt
    itself in dry-run mode so you can inspect it for $0."""
    if dry_run:
        return "[DRY RUN, prompt was:]\n" + prompt
    prov = PROVIDERS[provider_name]
    key = os.environ.get(prov["key_env"])
    if not key:
        raise RuntimeError(f"Missing {prov['key_env']}")
    if prov["kind"] == "openai":
        body = {
            "model": prov["model"],
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0.7,
        }
        headers = {"Authorization": f"Bearer {key}",
                   "Content-Type": "application/json",
                   "User-Agent": USER_AGENT,
                   "Accept": "application/json"}
    else:  # anthropic
        body = {
            "model": prov["model"],
            "max_tokens": 2000,
            "messages": [{"role": "user", "content": prompt}],
        }
        headers = {"x-api-key": key,
                   "anthropic-version": "2023-06-01",
                   "Content-Type": "application/json",
                   "User-Agent": USER_AGENT,
                   "Accept": "application/json"}
    last_err = None
    for attempt in range(MAX_RETRIES + 1):
        try:
            req = urllib.request.Request(
                prov["url"], data=json.dumps(body).encode(),
                headers=headers, method="POST")
            with urllib.request.urlopen(req, timeout=120) as resp:
                data = json.load(resp)
            if prov["kind"] == "openai":
                return data["choices"][0]["message"]["content"]
            return "".join(
                b.get("text", "") for b in data.get("content", []))
        except urllib.error.HTTPError as e:
            detail = ""
            try:
                detail = e.read().decode("utf-8", "replace")[:400]
            except Exception:  # noqa: BLE001 - error body is best effort
                pass
            last_err = RuntimeError(
                f"HTTP {e.code} from {provider_name}: {detail}")
            retryable = e.code in (429, 500, 502, 503, 504)
            if not retryable or attempt >= MAX_RETRIES:
                raise last_err
            wait = 30 * (attempt + 1) if e.code == 429 \
                else 2 * (attempt + 1)
            if e.code == 429:
                print(f"    rate limited, waiting {wait}s "
                      f"(retry {attempt + 1}/{MAX_RETRIES})")
            time.sleep(wait)
        except Exception as e:  # noqa: BLE001 - network hiccup, retry
            last_err = e
            if attempt >= MAX_RETRIES:
                break
            time.sleep(2 * (attempt + 1))
    raise RuntimeError(f"API call failed for {provider_name}: {last_err}")


def build_generated_jobs(models, limit):
    """Every (model, persona, matching JD) combo. Persona field must match
    the JD field, so IT personas only apply to IT jobs."""
    jobs = []
    for persona in PERSONAS:
        for jd in JDS:
            if jd["field"] != persona["field"]:
                continue
            for model in models:
                jobs.append((model, persona, jd))
    random.Random(7).shuffle(jobs)
    return jobs[:limit] if limit else jobs


def build_enhanced_jobs(models, limit):
    """A seeded sample of authentic resumes, each polished by each model.
    The JD is the first one matching the resume's field."""
    rows = [json.loads(l) for l in open(CORPUS, encoding="utf-8")]
    folds = json.load(open(FOLDS, encoding="utf-8"))
    random.Random(7).shuffle(rows)
    jd_by_field = {}
    for jd in JDS:
        jd_by_field.setdefault(jd["field"], jd)
    jobs = []
    for row in rows:
        field = "IT" if row["category"] == "INFORMATION-TECHNOLOGY" else "ENG"
        for model in models:
            jobs.append((model, row, jd_by_field[field], folds[row["id"]]))
        if limit and len(jobs) >= limit:
            break
    return jobs[:limit] if limit else jobs


def load_existing_ids(path):
    """Ids already present in an output file, so reruns skip them."""
    if not path.exists():
        return set()
    ids = set()
    for line in open(path, encoding="utf-8"):
        line = line.strip()
        if line:
            ids.add(json.loads(line)["id"])
    return ids


def run_generated(models, limit, dry_run):
    jobs = build_generated_jobs(models, limit)
    OUT_GENERATED.parent.mkdir(parents=True, exist_ok=True)
    existing = load_existing_ids(OUT_GENERATED)
    done, skipped, failed = 0, 0, []
    consec_fails = {}
    with open(OUT_GENERATED, "a", encoding="utf-8") as out:
        for model, persona, jd in jobs:
            row_id = f"gen-{model}-{persona['persona_id']}-{jd['jd_id']}"
            if row_id in existing:
                skipped += 1
                continue
            if consec_fails.get(model, 0) >= MAX_CONSEC_FAILS:
                failed.append(row_id)
                continue
            prompt = GENERATED_PROMPT.format(
                persona=f"{persona['name']}: {persona['background']}",
                jd=f"{jd['title']}. {jd['text']}")
            try:
                text = call_model(model, prompt, dry_run)
            except Exception as e:  # noqa: BLE001 - record, keep going
                consec_fails[model] = consec_fails.get(model, 0) + 1
                failed.append(row_id)
                print(f"  FAILED {row_id}: {e}")
                if consec_fails[model] == MAX_CONSEC_FAILS:
                    print(f"  {model} failed {MAX_CONSEC_FAILS} times in "
                          f"a row, skipping its remaining rows this run. "
                          f"Rerun the same command later to finish them.")
                continue
            consec_fails[model] = 0
            row = {
                "id": row_id,
                "class": "ai_generated",
                "generator": model,
                "model": PROVIDERS[model]["model"],
                "jd_id": jd["jd_id"],
                "persona_id": persona["persona_id"],
                "fold": fold_for_persona(persona["persona_id"]),
                "text": text.strip(),
            }
            out.write(json.dumps(row) + "\n")
            out.flush()
            done += 1
            print(f"  [{done}/{len(jobs)}] {row['id']} ({len(text)} chars)")
            if not dry_run:
                time.sleep(SLEEP_BETWEEN_CALLS)
    print(f"wrote {done} new rows to {OUT_GENERATED} "
          f"({skipped} already done, {len(failed)} failed)")
    if failed:
        print("failed rows, rerun the same command to retry them: "
              + ", ".join(failed))


def run_enhanced(models, limit, dry_run):
    jobs = build_enhanced_jobs(models, limit)
    OUT_ENHANCED.parent.mkdir(parents=True, exist_ok=True)
    existing = load_existing_ids(OUT_ENHANCED)
    done, skipped, failed = 0, 0, []
    consec_fails = {}
    with open(OUT_ENHANCED, "a", encoding="utf-8") as out:
        for model, row, jd, fold in jobs:
            row_id = f"enh-{model}-{row['id']}"
            if row_id in existing:
                skipped += 1
                continue
            if consec_fails.get(model, 0) >= MAX_CONSEC_FAILS:
                failed.append(row_id)
                continue
            prompt = ENHANCED_PROMPT.format(
                jd=f"{jd['title']}. {jd['text']}",
                resume=row["text"][:6000])
            try:
                text = call_model(model, prompt, dry_run)
            except Exception as e:  # noqa: BLE001 - record, keep going
                consec_fails[model] = consec_fails.get(model, 0) + 1
                failed.append(row_id)
                print(f"  FAILED {row_id}: {e}")
                if consec_fails[model] == MAX_CONSEC_FAILS:
                    print(f"  {model} failed {MAX_CONSEC_FAILS} times in "
                          f"a row, skipping its remaining rows this run. "
                          f"Rerun the same command later to finish them.")
                continue
            consec_fails[model] = 0
            out_row = {
                "id": row_id,
                "class": "ai_enhanced",
                "generator": model,
                "model": PROVIDERS[model]["model"],
                "jd_id": jd["jd_id"],
                "source_id": row["id"],
                "fold": fold,
                "text": text.strip(),
            }
            out.write(json.dumps(out_row) + "\n")
            out.flush()
            done += 1
            print(f"  [{done}/{len(jobs)}] {out_row['id']} "
                  f"({len(text)} chars)")
            if not dry_run:
                time.sleep(SLEEP_BETWEEN_CALLS)
    print(f"wrote {done} new rows to {OUT_ENHANCED} "
          f"({skipped} already done, {len(failed)} failed)")
    if failed:
        print("failed rows, rerun the same command to retry them: "
              + ", ".join(failed))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["generated", "enhanced", "both"],
                    default="both")
    ap.add_argument("--models", default="gptoss,gpt4o,claude",
                    help="comma list, e.g. gptoss,gpt4o")
    ap.add_argument("--limit", type=int, default=0,
                    help="max rows per mode, 0 = all")
    ap.add_argument("--dry-run", action="store_true",
                    help="build prompts and rows without calling any API")
    args = ap.parse_args()
    models = [m.strip() for m in args.models.split(",") if m.strip()]
    for m in models:
        if m not in PROVIDERS:
            raise SystemExit(f"unknown model '{m}', pick from "
                             f"{list(PROVIDERS)}")
    if not args.dry_run:
        missing = [m for m in models
                   if not os.environ.get(PROVIDERS[m]["key_env"])]
        for m in missing:
            print(f"WARNING: {PROVIDERS[m]['key_env']} is not set, "
                  f"skipping model '{m}'. Set it in the terminal or in "
                  f"a .env file next to the script.")
        models = [m for m in models if m not in missing]
        if not models:
            raise SystemExit("No models left: set at least one API key "
                             "first (terminal or .env file).")
    print(f"mode={args.mode} models={models} limit={args.limit or 'all'} "
          f"dry_run={args.dry_run}")
    if args.mode in ("generated", "both"):
        print("--- generated ---")
        run_generated(models, args.limit, args.dry_run)
    if args.mode in ("enhanced", "both"):
        print("--- enhanced ---")
        run_enhanced(models, args.limit, args.dry_run)


if __name__ == "__main__":
    main()
