# University Web Scraper

A production-ready web scraping system for collecting institutional data (courses, accommodation, qualifications) from university websites. Features intelligent JavaScript detection, data validation, FAQ integration, and multi-format export.

## 🚀 Quick Start

```bash
# 1. Setup
python -m venv venv
venv\Scripts\activate            # Windows
pip install -r requirements.txt
playwright install chromium      # For JavaScript rendering

# 2. Environment
copy .env.example .env           # Windows

# 3. Scrape a single institution
python main.py --institution aston_university --data-type courses

# 4. Batch scraping
python main.py --batch batch_config_example.json --export json csv
```

## 🏗️ Architecture

```
URL → Smart Router → HTML/JS Scraper → Data Processor → FAQ Integrator → Storage
                          ↓
                    Detection of JS requirement
```

| Component       | Technology        | Purpose                            |
| --------------- | ----------------- | ---------------------------------- |
| HTML Scraping   | BeautifulSoup4    | Parse static HTML content          |
| JS Rendering    | Playwright        | Execute JavaScript and capture DOM |
| Smart Routing   | URL Probing       | Detect if page needs JS rendering  |
| Data Validation | Pydantic          | Type validation and normalization  |
| Logging         | loguru            | Structured application logging     |
| Storage         | SQLite/PostgreSQL | Database storage                   |
| Export          | JSON/CSV          | Multi-format data export           |
| FAQ Integration | Text Similarity   | Cross-reference with FAQ corpus    |

## ⚙️ Configuration

### institutions.yaml

```yaml
institutions:
  aston_university:
    name: "Aston University"
    country: "UK"
    base_url: "https://www.aston.ac.uk"
    data_sources:
      courses:
        url: "https://www.aston.ac.uk/study/find-courses"
        type: "html" # or "javascript"
        paginated: true
        pagination_param: "page"
        max_pages: 50
        delay: 1.5
```

### selectors.yaml

```yaml
aston_university:
  courses:
    container: ".course-item, [data-course-item]"
    fields:
      title: "h2.course-title"
      url: "a.course-link::attr(href)"
      description: ".course-description"
      level: ".qualification-level"
      fees: ".fees-amount::text"
```

**Pseudo-selectors:**

- `::text` — extract text content
- `::attr(name)` — extract HTML attribute
- `::html` — extract inner HTML
- `::all` — extract all matches (list)

## 🎯 Usage

### Single institution

```bash
python main.py --institution aston_university --data-type courses --export json csv
python main.py --institution oxford_university --data-type postgraduate --force-js
python main.py --institution cambridge_university --data-type accommodation --force-html
```

### Batch scraping

```bash
python main.py --batch batch_config_example.json --export json csv database
```

### Distributed workers

```bash
python main.py --batch batch_config.json --worker-id 1
python main.py --batch batch_config.json --worker-id 2
```

### Programmatic usage

```python
from scrapers.smart_scraper import SmartScraper
from processors.data_processor import DataProcessor
from storage.storage import StorageManager
from faq.faq_integrator import FAQIntegrator

scraper = SmartScraper("aston_university", "courses")
raw_data = scraper.scrape()

processor = DataProcessor()
processed_data = processor.process_courses(raw_data)

integrator = FAQIntegrator()
enriched_data = integrator.enrich_records(processed_data, "courses")

storage = StorageManager()
storage.save_results("aston_university", "courses", enriched_data, scraper.metadata, formats=["json", "csv", "database"])
```

## 📁 Project Structure

```
Scrapper/
├── main.py                      # Scraper entry point
├── requirements.txt             # Core dependencies (+ requirements-ml.txt, requirements-app.txt)
│
├── config/  models/  scrapers/  processors/  storage/  faq/   # scraper pipeline (Ch. 3)
│   └── models/                  # Pydantic schemas (package) + classifier artifacts
│
├── CounsellorForms/             # EML assessment-form extraction (see its README)
│
├── leads/                       # Lead scoring (rule + ML hybrid)
│   ├── features.py              # Counsellor-form feature extraction (Cold/Warm/Hot label)
│   ├── rubric.py                # Explainable rule-based scorer
│   ├── personas.py              # Synthetic session generators (v1 hand-set, v2 label-model)
│   ├── train_ml.py              # RF / LogReg, CV, generalization (--group-by-lead)
│   ├── eval_augmentation.py     # real-only / +v1 / +v2 / +distill (--group-split, --render-only)
│   ├── alpha_calibration.py     # train-only, lead-grouped alpha sweep
│   ├── hybrid.py                # alpha*rule + (1-alpha)*ml, live model loading + preprocessing
│   ├── live_config.py           # builds artifacts/config.json (model, alpha, imputation table)
│   └── RESULTS.md / RESULTS_v2.md / RESULTS_v2_grouped.md
│
├── chatbot/                     # Retrieval chatbot
│   ├── retriever.py             # TF-IDF + keyword bonus (KEYWORD_BONUS)
│   ├── embeddings.py            # Sentence-BERT retriever (optional, requirements-ml.txt)
│   ├── classifier.py            # question-type classifier (TF-IDF + LogReg)
│   ├── responder.py             # grounded answer / abstain / escalate (gate constants live here)
│   ├── session_features.py      # live chat -> rubric evidence + engagement features
│   └── demo.py                  # CLI demo
│
├── evaluation/                  # H1 retrieval evaluation
│   ├── retrieval_eval.py  compare_retrievers.py  adaptation_loop.py
│   └── gold_queries.json (A, 39) / gold_queries_b.json (B, 40)   # author-written, NOT blind
│
├── dashboard/app.py             # Streamlit counsellor test platform (chat + live scoring)
│
├── artifacts/                   # metrics/config JSON tracked; *.pkl gitignored
│   ├── config.json              # live-scoring config (model_file, alpha, imputation) - python -m leads.live_config
│   ├── *_corrected.json         # regenerated after fixes; the tagged originals are kept as evidence
│   └── eval_augmentation_grouped*.json, alpha_calibration.json, classifier_cv.json
│
├── data/faq_corpus.json         # 98 original entries (hand-curated); appended-to only from here on
├── data/faq_candidates/         # staged drafts awaiting human review (gitignored)
├── scratch/                     # one-off exploration scripts (gitignored; original corpus assembly lives here)
└── tests/                       # SBERT tests skip without requirements-ml.txt
```

### Growing the FAQ corpus (config-driven, not ad hoc)

The original 98 entries were hand-authored after three separate one-off
scrapes; nothing turned a scraped page into an FAQ entry automatically, and
`faq/faq_integrator.py` does the opposite (it attaches existing FAQs onto
scraped course records, it never creates one). That gap is closed for new
entries:

```bash
python scripts/scrape_faq_facts.py                 # all configured institutions
python scripts/scrape_faq_facts.py --institution birmingham_city_university
python scripts/review_faq_candidates.py --candidates data/faq_candidates/<file>.json
python scripts/weekly_refresh.py                   # the proposal's weekly-refresh objective
```

`scrape_faq_facts.py` scrapes each institution's `extract_mode: facts` source
in `config/institutions.yaml` (whole-page-text regex extraction via
`processors/requirements_extractor.py` + `processors/faq_fact_extractors.py`,
not the CSS-item path courses/accommodation use), and
`faq/faq_candidate_generator.py` turns the extracted fields into draft
entries. **Nothing merges into `data/faq_corpus.json` without a human
reviewing it** via `review_faq_candidates.py` — a wrong fact told to a real
student is a real harm, so this is deliberately not automatic. Appends are
dedup'd by content hash (`data/faq_candidates/.processed_hashes.json`), so an
unchanged re-scrape produces nothing to re-review. New entries are always
appended at the end: `data/faq_corpus.json` is positionally indexed
(`evaluation/gold_queries*.json` reference entries by list position via
`gold_id`), so the existing 98 are never reordered or edited by this pipeline.

Six institutions are configured (`birmingham_city_university`,
`salford_university`, `robert_gordon_university`, `south_wales_university`,
`central_lancashire_university`, `hertfordshire_university`), with
URLs/alt-URLs/accordion flags ported from the one-off
`scrape_all_universities.py` rather than freshly guessed — **verify them
against the live sites before trusting scraped output**, since this hasn't
been run against the live internet as part of this change.

## 🧠 Lead Scoring Pipeline

```bash
python -m leads.features                      # feature matrix + data-quality warnings
python -m leads.rubric                        # rule-based Cold/Warm/Hot scores
python -m leads.personas --n 1000 --seed 42   # synthetic sessions (v1); --generator v2 for v2
python -m leads.train_ml --cv 5 --cv-repeat 2 [--group-by-lead]
python -m leads.eval_augmentation --seeds 1,7,42 [--group-split]
python -m leads.alpha_calibration             # train-only alpha sweep -> artifacts/alpha_calibration.json
python -m leads.live_config [--check]         # artifacts/config.json for the dashboard
streamlit run dashboard/app.py                # needs requirements-app.txt (+ requirements-ml.txt for SBERT)
```

Headline (full detail: [leads/RESULTS.md](leads/RESULTS.md),
[leads/RESULTS_v2.md](leads/RESULTS_v2.md), [leads/RESULTS_v2_grouped.md](leads/RESULTS_v2_grouped.md)):

- The combined model's **0.90 macro F1 is a confound**: it rides on engagement
  features that exist only in synthetic data. On real leads the defensible figure
  is macro F1 **~0.62-0.64**, Hot F1 ~0.3-0.4 (about 12 Hot rows per holdout).
- **v1 synthetic augmentation hurts** in every configuration. **v2** appeared to help
  in the full feature set (+0.107 mean under the row-level split), but that gain
  does not survive a lead-grouped split (+0.048, seed range [-0.012, +0.092]) and is
  absent in the fair no-engagement set (<= 0 at all three seeds when grouped).
- The blend weight **alpha = 0.5 is an uncalibrated default**. The train-only,
  lead-grouped calibration (`artifacts/alpha_calibration.json`) finds alpha = 0.1
  best (macro F1 0.623) versus 0.471 at 0.5 and 0.166 for the rubric alone: on
  counsellor labels the form rubric adds nothing (it agrees with the counsellor
  ~19% of the time). This does not transfer to the dashboard's chat rule score.

### Running the dashboard

```bash
streamlit run dashboard/app.py
```

The first start loads the Sentence-BERT model (a few seconds; a `Loading weights`
progress bar is normal). The page header states which retriever is active
(`Retrieval: sbert · abstains below 0.60`); if SBERT cannot start you get a warning
and TF-IDF at a lower gate. The terminal should be nearly silent. Two messages are
benign and **not from the app**: the `Loading weights` progress bar, and on Windows a
`ConnectionResetError: [WinError 10054]` from asyncio when a browser tab closes
abruptly. (Importing `transformers` used to make Streamlit's file watcher log ~400
tracebacks about a missing `torchvision`; `dashboard/app.py` filters exactly those
records, and the model now loads from the local HuggingFace cache first, so there is
no "unauthenticated requests" warning.)

## 🔧 Fix pass, 2026-12-10: persona-benchmark findings

A human-designed 4-persona/20-question lead-scoring benchmark (expected to span
Excellent/Good/Good/Cold) was run against the live dashboard and came back with all
four personas scoring **Warm** — no spread at all. Root-caused and fixed; replayed
live against the fix in `tests/test_persona_benchmark_regression.py` using the real
transcripts (`tests/fixtures/persona_benchmark_20261209/`), not just asserted:

- **Deployed model swapped**: `artifacts/config.json` named `lead_model_rf_full.pkl`
  (71% of its importance on synthetic-only engagement/turn-count features — a
  deliberately low-intent "just browsing" test persona scored 83.5% ML-probability-Warm
  under it). Now names `lead_model_rf_realonly.pkl`, with its own correctly recomputed
  imputation table (`leads/live_config.py --variant rf_realonly`; `rf_full` stays
  buildable with `--variant rf_full` for comparison, just no longer the default).
- **Three new text extractors** in `chatbot/session_features.py` — a stated
  qualification ("I have a 2:1" → `qual_level`), an IELTS band ("IELTS 7.0" →
  `english_band`), and visa intent — all previously invisible or category-dependent
  only, regardless of what the visitor actually wrote.
- **Two new guards in `chatbot/responder.py`**: `chatbot/level_guard.py` abstains on a
  confident but degree-level-mismatched top hit (e.g. an undergraduate FAQ answering a
  masters question) instead of answering wrong; a classifier prediction that doesn't
  clear the uniform floor (1/9) on abstain now falls back to "General Enquiries"
  instead of reporting a specific-looking wrong category. Neither touches retrieval
  scores, so the tagged H1 evaluation artifacts are unaffected.
- **Not yet wired**: `mentions_urgency` (decision-urgency/timeline language, e.g. "book
  a call this week") is detected and surfaced in `session_flags`, but deliberately not
  added to `leads/rubric.py::WEIGHTS` — that rubric is frozen and dissertation-reported,
  and adding a weighted dimension needs an explicit decision on which existing weight
  it comes from, not a silent change alongside a bug-fix pass.

See "Known limitations" below for the exact before/after figures this corrected.

## 🔎 Known limitations (read before citing numbers)

- **Repeated leads.** 39% of the 861 labelled rows (336) belong to a CRM id that
  occurs more than once, almost always with the same label. A row-level split puts a
  same-lead sibling in train for 38-42% of holdout rows. `--group-by-lead` /
  `--group-split` remove this; the default splits are unchanged so tagged results
  stay reproducible. `python -m leads.features` prints this warning.
- **Sparse features.** 238 distinct profile vectors among 861 rows (corrected
  2026-12-09 from an earlier, since-retracted "127" figure that used a buggy label
  filter -- see `scripts/generate_dissertation_figures.py::fig10()`, the reproducible
  source); 44% of rows sit in a vector with conflicting labels. `assessment_notes` is
  empty in all 964 records (so `note_word_count` is constant). `passport_status =
  valid` is a *default* (94% of rows, all Hot), not an observation.
- **Live scoring is provisional, ML arm fixed 2026-12-10.** The dashboard's rule
  score covers only what a chat can observe (course / intake / English topics, plus
  a partial exception for `funding_clarity`/`qual_level`/`english_band` -- see
  `chatbot/session_features.py`'s extractors); unobservable fields are imputed from
  the training table in `artifacts/config.json`, never assumed negative. Its ML score
  was `lead_model_rf_full.pkl`, an *engagement-persona* model (~71% of importance on
  synthetic-only engagement features) that a live persona benchmark showed rewards
  turn/word count regardless of content (a deliberately low-intent "just browsing"
  test persona scored 83.5% ML-probability-Warm). `artifacts/config.json` now
  defaults to `lead_model_rf_realonly.pkl` (real rows only, no synthetic
  augmentation) via `leads/live_config.py --variant rf_realonly`; `rf_full` remains
  buildable for comparison (`--variant rf_full`) but is no longer the deployed
  default. The `*.pkl` files are gitignored: on a clean clone the dashboard is
  rule-only and the classifier falls back to "General Enquiries".
- **Retrieval evaluation.** The gold sets are author-written against an author-built
  corpus (not blind); 65-84% of answerable queries contain a keyword of their own gold
  entry. SBERT-vs-TF-IDF differences are not statistically significant on either set.
  The TF-IDF abstention metrics depend on `KEYWORD_BONUS`: the tagged artifacts used
  0.05, the code later moved to 0.10 (see `artifacts/compare_gold_*_corrected.json`).
  The adaptation loop cannot discriminate targeted from full restoration with 8
  withheld entries over 9 categories (`artifacts/adaptation_results_corrected.json`).
  `chatbot/responder.py` gained two live-path guards 2026-12-10, neither changing
  retrieval scores (the tagged artifacts above are unaffected): `chatbot/level_guard.py`
  abstains on a confident but degree-level-mismatched top hit (e.g. an undergraduate
  FAQ answering a masters question), and a confident-but-worse-than-uniform classifier
  prediction now falls back to "General Enquiries" on abstain instead of reporting a
  specific-looking wrong category.
- **Data governance.** `CounsellorForms/output/*.json` retains numeric CRM ids
  (`PII_Removal_Checklist.txt` says "preserved"), whereas the research proposal
  promised to remove them - a decision for the author / ethics sign-off. These
  exports were tracked in git from `cfdac78` onward and are now untracked
  (`CounsellorForms/output/.gitignore`), but remain in that history and in any
  existing clone or fork; untracking does not retroactively remove them.

## Deviations from the proposal

| Proposal | As built |
|---|---|
| SBERT + FAISS, live web-search (Tavily) fallback, weekly refresh | SBERT with exact dot product (no FAISS); no web fallback; no scheduler |
| DistilBERT classifier arm; XGBoost | TF-IDF + LogReg only; RF + LogReg |
| "Only synthetic" lead-scoring (RQ2), n~50-100 real forms | 861 real counsellor rows + synthetic; no synthetic-only run |
| H1 on cosine vs gold *answers* > 0.80 | Query-to-document raw cosine (falsified) + rank metrics (post hoc) |
| H2 on synthetic personas, F1 > 0.80 | Real counsellor labels (not met: ~0.62-0.64) |
| H3 (score rises with intent) tested with ANOVA | Not a statistical test; scripted demo only |

## ✨ Key Features

1. **Smart JavaScript Detection** — analyzes HTML for React/Vue/Angular indicators, API placeholders, sparse content; falls back to HTML scraper when possible. Override with `--force-js` / `--force-html`.
2. **Data Validation** — Pydantic models with automatic normalization of qualification levels and study modes.
3. **Pagination** — multi-page support, configurable limits, smart next-page detection.
4. **FAQ Integration** — keyword + text-similarity matching against `data/faq_corpus.json`.
5. **Multi-Format Export** — JSON (full + metadata), CSV (flattened), SQLite/PostgreSQL.
6. **Error Handling** — retries with exponential backoff, 429 detection, screenshots on JS errors.
7. **Monitoring & Logging** — structured loguru logging to console and file.

## 🐛 Troubleshooting

**"No items found with selector"** → inspect page, update `selectors.yaml`, test with `--force-html`.

**JS content not loading** → use `--force-js`, set `type: "javascript"`, increase `WAIT_SELECTOR_TIMEOUT`.

**Playwright crashes** → reinstall: `pip uninstall playwright && pip install playwright && playwright install chromium`.

**Rate limited (429)** → increase delay: `--delay 3.0`.

## 📊 Sample Output

```json
{
  "metadata": {
    "institution": "aston_university",
    "data_type": "courses",
    "scraped_at": "2024-01-15T10:30:00",
    "total_items": 127,
    "total_errors": 3
  },
  "data": [
    {
      "title": "BSc Computer Science",
      "url": "https://www.aston.ac.uk/study/courses/bsc-computer-science",
      "description": "A comprehensive degree in computer science...",
      "level": "bachelor",
      "duration": "3 years",
      "study_type": "full_time",
      "fees": "£9250",
      "related_faqs": [
        {
          "question": "How long does the course take?",
          "answer": "Most undergraduate courses take 3-4 years...",
          "relevance_score": 0.92
        }
      ]
    }
  ]
}
```

## 🐛 Best Practices

- Respect `robots.txt` and use reasonable delays
- Set a proper User-Agent identifying your scraper
- Prefer the HTML scraper when possible (faster)
- Deduplicate entries before storage
- Monitor `logs/scraper.log` regularly

## 📝 License

MIT License

## 🗺️ Roadmap

- [ ] Async scraping support
- [ ] Distributed scraping with Celery
- [ ] Web dashboard for monitoring
- [ ] Advanced search indexing
- [ ] Real-time data updates
- [ ] Machine learning for field extraction
- [ ] GraphQL API for data access
