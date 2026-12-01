# Complete File-by-File Explanation (`explaining.md`)

This guide explains **what every folder and every file** in `campus-policy-copilot` does and **its exact purpose**.

*(Auto-generated directories like `node_modules/`, `.venv/`, `.git/`, `__pycache__/`, `.pytest_cache/`, and `dist/` are excluded.)*

---

## 1. Root Folder (`campus-policy-copilot/`)

| File | What It Does & Purpose |
| :--- | :--- |
| `.env` | Active local Windows settings: Ollama URL (`http://127.0.0.1:11434/v1`), model (`llama3.2:latest`), MongoDB URI (`mongodb://127.0.0.1:27017`), database (`campus_copilot`), similarity threshold (`0.72`), and daily budget cap (`5.00`). |
| `.env.example` | Clean, shareable template of `.env` with default settings and blank optional cloud API keys. |
| `.gitignore` | Blocks `.env`, API keys/certificates, `data/knowledge_base.json`, `repomix-output.*`, logs, `.venv/`, `node_modules/`, `dist/`, and OS/Office temp files from being pushed to GitHub. |
| `Archicture.md` | Visual architecture diagram, Ollama & MongoDB connection details, and complete project folder tree. |
| `explaining.md` | This document — explains every folder and file in the repository. |
| `README.md` | Front-door overview, prerequisites, quick-start commands (`npm install`, `npm run dev`), and feature summary. |
| `package.json` | Defines unified root npm scripts: `install` (`postinstall`), `dev`, `start`, `test`, `build`, and `ingest`. |
| `package-lock.json` | Root npm lockfile. |
| `pyrightconfig.json` | Configures Pyright/Pylance to resolve imports from `.venv` and `backend/`. |

---

## 2. CI/CD & IDE Folders (`.github/` and `.vscode/`)

| File | What It Does & Purpose |
| :--- | :--- |
| `.github/workflows/ci-cd.yml` | GitHub Actions workflow running `pytest` and `npm run build` on `windows-latest` on pushes and pull requests. |
| `.vscode/settings.json` | Points VS Code to `.venv\Scripts\python.exe` and configures `pytest` discovery in `backend/tests`. |

---

## 3. Automation Scripts (`scripts/`)

| File | What It Does & Purpose |
| :--- | :--- |
| `scripts/setup.mjs` | Triggered automatically by `npm install`: creates `.env` from `.env.example` if missing, installs `frontend/` npm packages, creates `.venv`, and installs `backend/requirements.txt`. |
| `scripts/dev.mjs` | Triggered by `npm run dev` / `npm start`: auto-starts Ollama silently if offline, checks MongoDB on `127.0.0.1:27017`, launches FastAPI (`:8080`) and Vite (`:5173`), and prints the live URLs. |

---

## 4. Backend Root (`backend/`)

| File | What It Does & Purpose |
| :--- | :--- |
| `backend/pyproject.toml` | Python package metadata and `pytest` configuration (`pythonpath = ["."]`, `testpaths = ["tests"]`, `asyncio_mode = "auto"`). |
| `backend/requirements.txt` | Lists the 13 runtime and test Python dependencies (`fastapi`, `uvicorn`, `python-multipart`, `pydantic`, `pydantic-settings`, `pyyaml`, `openai`, `PyMuPDF`, `python-docx`, `openpyxl`, `pymongo`, `pytest`, `pytest-asyncio`). |

---

## 5. Backend Application (`backend/app/`)

### `backend/app/` (Core Gateway & Config)
| File | What It Does & Purpose |
| :--- | :--- |
| `backend/app/__init__.py` | Marks `backend/app` as a Python package. |
| `backend/app/config.py` | Loads `.env` and environment variables into a cached `Settings` model (`get_settings()`). |
| `backend/app/main.py` | FastAPI server: auto-indexes `data/raw_pdfs/` and pre-warms `llama3.2:latest` on startup, enforces daily spend middleware, and serves `/health`, `/api/v1/chat`, `/api/v1/courses`, `/api/v1/documents`, `/api/v1/ingest`, `/api/v1/ingest-folder`, `/api/v1/rescan`, `/api/v1/history`, and `/api/v1/feedback`. |

### `backend/app/db/` (MongoDB Persistence & Cache)
| File | What It Does & Purpose |
| :--- | :--- |
| `backend/app/db/__init__.py` | Marks `db` as a Python package. |
| `backend/app/db/qa_store.py` | `MongoQAStore`: stores every Q&A (`qa_history`) and query event (`query_logs`), performs typo/synonym-tolerant similarity matching (`>= 0.72` with strict numeric guards) for instant answer reuse, updates ratings, and falls back to memory when MongoDB is offline. |

### `backend/app/guardrails/` (Security & Citation Validation)
| File | What It Does & Purpose |
| :--- | :--- |
| `backend/app/guardrails/__init__.py` | Marks `guardrails` as a Python package. |
| `backend/app/guardrails/safety.py` | Blocks prompt-injection and system-leakage attempts (`detect_prompt_injection`), redacts emails/phones/12-digit IDs (`redact_pii`), and validates structured citations (`PolicyAnswerSchema`, `validate_with_retry`). |

### `backend/app/llm/` (Ollama Client & Language/Intent Router)
| File | What It Does & Purpose |
| :--- | :--- |
| `backend/app/llm/__init__.py` | Marks `llm` as a Python package. |
| `backend/app/llm/client.py` | Calls local Ollama (`http://127.0.0.1:11434/v1`) or optional cloud providers via the OpenAI SDK (`UnifiedLLMClient`), pre-loads `llama3.2:latest` in RAM (`warm_ollama_model_background`), checks readiness (`check_ollama_status`), and logs token/latency/cost traces to `llm_traces` (`AuditLogger`). |
| `backend/app/llm/router.py` | Detects explicit language requests and Indic scripts (`en`, `te`, `hi`, `ta`, `kn`, `ml`, `code_mixed`), classifies intent (`rag_lookup`, `tool_call`, `abstain`), provides language examples, and translates non-ASCII queries into English search terms. |

### `backend/app/rag/` (Document Parsing & Retrieval)
| File | What It Does & Purpose |
| :--- | :--- |
| `backend/app/rag/__init__.py` | Marks `rag` as a Python package. |
| `backend/app/rag/ingest.py` | Parses `.pdf` (including tables), `.doc`, `.docx`, `.pptx`, `.xlsx`, `.csv`, `.txt`, `.md`, and `.json` files, chunks text with overlap, saves `data/knowledge_base.json`, and syncs `documents` + `pages` to MongoDB. |
| `backend/app/rag/retriever.py` | Auto-detects target course folders (`AOOP`, `CNNP`, `GEN AI`, `CIS`), runs IDF-BM25 + filename/course-code ranked search (`HybridRetriever`), and returns Page 1 of every file in a folder when asked about all files. |

### `backend/app/tools/` (Deterministic Academic Calculators)
| File | What It Does & Purpose |
| :--- | :--- |
| `backend/app/tools/__init__.py` | Marks `tools` as a Python package. |
| `backend/app/tools/academic_tools.py` | Executes exact Python math for `calculate_cgpa_target`, `check_attendance_eligibility`, and `get_exam_schedule`, and extracts arguments from natural-language questions (`extract_tool_args_from_query`). |

---

## 6. Backend Prompts & Tests (`backend/prompts/` and `backend/tests/`)

| File | What It Does & Purpose |
| :--- | :--- |
| `backend/prompts/rag_policy_v1.yaml` | Active grounded system prompt instructing `llama3.2:latest` on mandatory target language, full multi-file coverage, examples, detailed follow-ups, and prompt-injection defense. |
| `backend/tests/__init__.py` | Marks `tests` as a Python package. |
| `backend/tests/test_api.py` | 11 API tests covering `/health`, injection blocking, out-of-scope abstention traps, NL academic tools, folder ingestion, Telugu course scoping, all-files coverage, MongoDB Q&A cache/invalidation, follow-ups/examples/chat summary, kill-switch, and feedback. |
| `backend/tests/test_judge.py` | 6 tests verifying CGPA/attendance/exam calculators, natural-language argument extraction, explicit language detection, and judge rubric scoring. |
| `backend/tests/test_retrieval.py` | 5 tests verifying `Hit Rate@5` & `MRR` on `data/golden_set.json`, abstention traps, metadata filters, chunk overlap, and multi-format parsers. |
| `backend/tests/test_security.py` | 7 tests verifying 15 adversarial injection/leakage prompts, benign queries, PII redaction, and Pydantic citation retry/fallback. |

---

## 7. Data & Course Materials (`data/`)

| File / Folder | What It Does & Purpose |
| :--- | :--- |
| `data/golden_set.json` | 52 multilingual policy evaluation questions (including 10 abstention traps) used by `backend/tests/test_retrieval.py`. |
| `data/knowledge_base.json` | Local persisted search index of all 17 course files (249 chunks), auto-generated from `data/raw_pdfs/`. |
| `data/raw_pdfs/AOOP course/` | Course folder with `AOOP — Advanced Object Oriented Programming.pdf` and `Sessions/Session 1.docx`, `Session 2.docx`, `Session 3.docx` (4 files). |
| `data/raw_pdfs/CIS course/` | Empty course folder reserved for CIS course materials. |
| `data/raw_pdfs/CNNP course/` | Course folder with `CNNP Course Handout.pdf` and `SKILL exp/CN-Skill-1.pdf` through `CN-Skill-4.pdf` (5 files). |
| `data/raw_pdfs/GEN AI course/` | Course folder with `GALE — Generative Ai And Ai Platform Engineering.pdf` and `WEEK exp/Week1.docx` through `Week7.docx` (8 files). |

---

## 8. Frontend Web App (`frontend/` and `frontend/src/`)

| File | What It Does & Purpose |
| :--- | :--- |
| `frontend/index.html` | Dark-themed HTML host page mounting `#root`. |
| `frontend/package.json` | Declares React 18, TypeScript, Vite 5, Tailwind CSS, and `lucide-react` icons plus `dev`/`build`/`preview` scripts. |
| `frontend/package-lock.json` | Locks exact frontend npm dependency versions. |
| `frontend/postcss.config.js` | Configures PostCSS with Tailwind CSS and Autoprefixer. |
| `frontend/tailwind.config.js` | Configures Tailwind CSS class scanning across `index.html` and `src/`. |
| `frontend/tsconfig.json` | Strict TypeScript compiler settings for `frontend/src/`. |
| `frontend/vite.config.ts` | Configures the Vite development server on port `5173`. |
| `frontend/src/main.tsx` | React DOM entrypoint rendering `<App />`. |
| `frontend/src/index.css` | Loads Tailwind CSS base, component, and utility styles. |
| `frontend/src/vite-env.d.ts` | TypeScript definitions for Vite's `import.meta.env`. |
| `frontend/src/App.tsx` | Full chat workspace: Ollama & MongoDB status pills, Courses & Revise (MongoDB) sidebar tabs, course/file filtering, Upload & Folder indexing, starter cards, multi-turn chat, **Summarize Chat**, clickable citations + quote preview, cache reuse banner with **Re-ask llama3.2 fresh**, tool calculation cards, and feedback buttons. |
