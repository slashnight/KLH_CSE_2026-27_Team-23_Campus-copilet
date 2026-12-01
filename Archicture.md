# Project Architecture — KLH Multilingual Course & Campus Policy Copilot

A Windows-native AI course and campus policy assistant powered by **Ollama (`llama3.2:latest`)**, **MongoDB (`campus_copilot`)**, **FastAPI**, and **React**.

---

## 1. System Architecture

```text
  +-------------------------------------------------------------------+
  |  1. FRONTEND (Web App in Browser)          http://localhost:5173  |
  |  React + Tailwind UI (frontend/src/App.tsx)                       |
  |  - Pick a Course, Upload Files, Ask Questions in Any Language     |
  |  - View Citations, Revise Saved Q&As, or Summarize Full Chat      |
  +---------------------------------+---------------------------------+
                                    |
                                    |  Sends Question (HTTP / JSON)
                                    v
  +-------------------------------------------------------------------+
  |  2. BACKEND SERVER (FastAPI)               http://127.0.0.1:8080  |
  |  Main Gateway (backend/app/main.py)                               |
  |                                                                   |
  |  Step A -> Safety Check (safety.py)                               |
  |            Blocks prompt attacks & hides personal info (PII)      |
  |                                                                   |
  |  Step B -> Language & Intent Router (router.py)                   |
  |            Detects English, Telugu, Hindi, Tamil, Kannada, etc.   |
  |            Checks if you want: Calculation | Summary | Course Q&A |
  +----------+----------------------+----------------------+----------+
             |                      |                      |
             | (Calculation)        | (Similar Q&A?)       | (Read Course Files)
             v                      v                      v
  +------------------+   +---------------------+   +------------------+
  | Python Tools     |   | MongoDB Database    |   | Course Retriever |
  | academic_tools.py|   | 127.0.0.1:27017     |   | retriever.py     |
  |                  |   | DB: campus_copilot  |   |                  |
  | Exact CGPA,      |   |                     |   | Searches 17      |
  | Attendance &     |   | Checks qa_history:  |   | course files     |
  | Exam math        |   | If >=72% match,     |   | (data/raw_pdfs/) |
  +--------+---------+   | returns fast!       |   +--------+---------+
           |             +----------+----------+            |
           |                        ^                       |
           | saves result           | saves Q&A + logs      | sends matching
           +----------------------->|                       | course pages
                                    |                       v
                         +----------+---------------------------------+
                         |  3. OLLAMA AI (Local LLM)  127.0.0.1:11434 |
                         |  Model: llama3.2:latest (client.py)        |
                         |                                            |
                         |  Reads your question + course excerpts     |
                         |  Writes the answer in your language        |
                         |  Adds source file citations                |
                         +--------------------------------------------+
```

---

## 2. How Ollama (`llama3.2:latest`) Is Connected

- **Endpoint & Model:** Configured in `.env` (`OLLAMA_BASE_URL=http://127.0.0.1:11434/v1`, `DEFAULT_LLM_MODEL=llama3.2:latest`) and loaded by `backend/app/config.py`.
- **Auto-Start & Pre-Warm:** `scripts/dev.mjs` starts `ollama serve` silently if offline, and `warm_ollama_model_background()` in `backend/app/llm/client.py` pre-loads `llama3.2:latest` into RAM (`keep_alive: "30m"`).
- **Prompting & Reliability:** `UnifiedLLMClient` (`backend/app/llm/client.py`) calls `/v1/chat/completions` via the OpenAI Python SDK (`timeout=360.0`, `max_retries=0`) with automatic Indic token scaling (`min(1800, max(950, files * 190))`) and direct excerpt fallback if Ollama is unreachable.

---

## 3. How MongoDB (`campus_copilot`) Is Connected

- **Connection:** Configured in `.env` (`MONGODB_URI=mongodb://127.0.0.1:27017`, `MONGODB_DB=campus_copilot`) via **PyMongo**, with automatic in-memory fallback if MongoDB is stopped.
- **6 Collections Used:**
  - `qa_history` (`qa_store.py`): Saved Q&As, citations, `rating`, and `reuse_count`; powers the UI **Revise** tab and `>= 0.72` similar-question cache (with strict numeric guards and typo/synonym tolerance).
  - `query_logs` (`qa_store.py`): Complete audit trail of every incoming question (live LLM, cache hit, tool, abstention, or blocked injection).
  - `documents` (`ingest.py`): Metadata for every indexed course file.
  - `pages` (`ingest.py`): Extracted raw text per PDF page, Word doc, slide, or Excel sheet.
  - `llm_traces` (`client.py`): Per-call token counts, latency, and daily cost tracking.
  - `feedback` (`main.py`): User thumbs-up (`+1`) and thumbs-down (`-1`) ratings linked by `trace_id`.

---

## 4. Complete Project Folder Structure (Every File)

*(Excludes auto-generated `node_modules/`, `.venv/`, `.git/`, `__pycache__/`, `.pytest_cache/`, and `dist/`.)*

```text
campus-policy-copilot/
├── .env                                              # Active local config (Ollama, MongoDB, thresholds)
├── .env.example                                      # Shareable template for .env
├── .gitignore                                        # Blocks secrets, env files, local index, caches & build output
├── Archicture.md                                     # System architecture and complete folder tree (this file)
├── explaining.md                                     # Folder-by-folder explanation of every file
├── README.md                                         # Quick-start instructions and capabilities overview
├── package.json                                      # Root npm scripts (install, dev, start, test, build, ingest)
├── package-lock.json                                 # Root npm lockfile
├── pyrightconfig.json                                # Pyright/Pylance .venv and backend path config
│
├── .github/
│   └── workflows/
│       └── ci-cd.yml                                 # GitHub Actions CI (pytest + frontend build on Windows)
├── .vscode/
│   └── settings.json                                 # VS Code Python interpreter (.venv) & pytest config
│
├── backend/
│   ├── pyproject.toml                                # Python project & pytest settings
│   ├── requirements.txt                              # Minimal runtime & test Python dependencies (13 packages)
│   ├── app/
│   │   ├── __init__.py                               # Marks backend/app as a Python package
│   │   ├── config.py                                 # Loads .env settings into Pydantic Settings
│   │   ├── main.py                                   # FastAPI server, middleware & all REST endpoints
│   │   ├── db/
│   │   │   ├── __init__.py                           # Marks db as a Python package
│   │   │   └── qa_store.py                           # MongoDB Q&A memory, query logs & similarity matcher
│   │   ├── guardrails/
│   │   │   ├── __init__.py                           # Marks guardrails as a Python package
│   │   │   └── safety.py                             # Prompt-injection filter, PII redactor & citation validator
│   │   ├── llm/
│   │   │   ├── __init__.py                           # Marks llm as a Python package
│   │   │   ├── client.py                             # OpenAI-SDK Ollama/cloud client, warmup & llm_traces logger
│   │   │   └── router.py                             # Language detector, intent router & search helper
│   │   ├── rag/
│   │   │   ├── __init__.py                           # Marks rag as a Python package
│   │   │   ├── ingest.py                             # Multi-format document parser, chunker & MongoDB sync
│   │   │   └── retriever.py                          # Course-scoped IDF-BM25 & exhaustive all-files retriever
│   │   └── tools/
│   │       ├── __init__.py                           # Marks tools as a Python package
│   │       └── academic_tools.py                     # Deterministic CGPA, attendance & exam calculators
│   ├── prompts/
│   │   └── rag_policy_v1.yaml                        # Active multilingual grounded Q&A prompt
│   └── tests/
│       ├── __init__.py                               # Marks tests as a Python package
│       ├── test_api.py                               # 11 FastAPI gateway, cache, summary & abstention tests
│       ├── test_judge.py                             # 6 academic tool, language & rubric tests
│       ├── test_retrieval.py                         # 5 Hit Rate@5, MRR, trap & parser tests
│       └── test_security.py                          # 7 adversarial injection, PII & schema tests
│
├── data/
│   ├── golden_set.json                               # 52 multilingual evaluation items (used by test_retrieval.py)
│   ├── knowledge_base.json                           # Persisted local search index (17 files, 249 chunks)
│   └── raw_pdfs/
│       ├── AOOP course/
│       │   ├── AOOP — Advanced Object Oriented Programming.pdf
│       │   └── Sessions/
│       │       ├── Session 1.docx
│       │       ├── Session 2.docx
│       │       └── Session 3.docx
│       ├── CIS course/                               # Empty course folder (ready for CIS files)
│       ├── CNNP course/
│       │   ├── CNNP Course Handout.pdf
│       │   └── SKILL exp/
│       │       ├── CN-Skill-1.pdf
│       │       ├── CN-Skill-2.pdf
│       │       ├── CN-Skill-3.pdf
│       │       └── CN-Skill-4.pdf
│       └── GEN AI course/
│           ├── GALE — Generative Ai And Ai Platform Engineering.pdf
│           └── WEEK exp/
│               ├── Week1.docx
│               ├── Week2.docx
│               ├── Week3.docx
│               ├── WEEK4.docx
│               ├── WEEK5.docx
│               ├── Week6.docx
│               └── Week7.docx
│
├── frontend/
│   ├── index.html                                    # Dark-mode HTML host page
│   ├── package.json                                  # React 18, Vite 5, Tailwind CSS, lucide-react
│   ├── package-lock.json                             # Frontend npm lockfile
│   ├── postcss.config.js                             # PostCSS config (Tailwind + Autoprefixer)
│   ├── tailwind.config.js                            # Tailwind CSS scan paths & theme config
│   ├── tsconfig.json                                 # Strict TypeScript compiler config
│   ├── vite.config.ts                                # Vite dev server config (:5173)
│   └── src/
│       ├── App.tsx                                   # Chat workspace, Courses/Revise tabs, upload & citations
│       ├── index.css                                 # Tailwind CSS base/components/utilities
│       ├── main.tsx                                  # React DOM entrypoint
│       └── vite-env.d.ts                             # Vite env TypeScript types
│
└── scripts/
    ├── dev.mjs                                       # Unified live launcher (npm run dev / npm start)
    └── setup.mjs                                     # Automated dependency installer (npm install)
```
