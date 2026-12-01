# KLH Multilingual Course & Campus Policy Copilot

A **100% Windows-native** Multilingual Course & Campus Policy Copilot powered by **Ollama (`llama3.2:latest`)**, **MongoDB (`campus_copilot`)**, **FastAPI**, and **React + Vite** (TypeScript + Tailwind CSS).

Students can organize or upload course materials (`.pdf`, `.doc`, `.docx`, `.pptx`, `.xlsx`, `.csv`, `.txt`, `.md`, `.json`) under `data/raw_pdfs/<Course>/` and ask questions in **English, Telugu, Hindi, Tamil, Kannada, Malayalam, or Tenglish/Hinglish** with clickable source citations.

---

## Prerequisites (Windows)
1. **Node.js 20+** and **Python 3.12+**
2. **Ollama for Windows** with `llama3.2:latest` pulled:
   ```powershell
   ollama pull llama3.2:latest
   ```
3. **MongoDB Community Server** on `mongodb://127.0.0.1:27017` *(optional: automatically falls back to in-memory storage if offline)*

---

## Quick Start

```powershell
npm install       # Creates .env, installs frontend packages + Python .venv dependencies
npm run dev       # Auto-starts Ollama + FastAPI (:8080) + React UI (:5173)
```

- **Web App:** `http://localhost:5173`
- **API Docs:** `http://127.0.0.1:8080/docs`

### Additional Commands
```powershell
npm start         # Alias for npm run dev
npm test          # Run all 29 automated pytest tests
npm run build     # Type-check (tsc) and build the React frontend
npm run ingest    # Re-index all course folders inside data/raw_pdfs/
```

---

## Key Capabilities
- **Local Ollama `llama3.2:latest`:** Grounded course-scoped answers, practical examples, multi-turn follow-ups, complete conversation summaries, and automatic Indic output-token scaling (`$0.00` local inference cost).
- **MongoDB Q&A Memory & Cache (`campus_copilot`):** Saves every Q&A (`qa_history`), query event (`query_logs`), document/page text, LLM trace, and rating; reuses verified similar answers (`>= 72%` match) in `< 1s`.
- **Multi-Format & Exhaustive Folder Retrieval:** Indexes PDFs (including tables), Word `.doc`/`.docx`, PowerPoint `.pptx`, Excel `.xlsx`, CSV, Markdown, TXT, and JSON, including full per-file breakdowns when asked about all files in a course folder.
- **Deterministic Academic Calculators:** Exact Python math for CGPA targets, attendance eligibility/margins, and exam schedules (`academic_tools.py`).
- **Security Guardrails:** Prompt-injection blocking, PII redaction (email, phone, 12-digit IDs), citation validation, and daily spend kill-switch (`safety.py`).

---

## Project Documentation
- **[Archicture.md](./Archicture.md):** Visual system architecture diagram, Ollama & MongoDB connection flow, and complete folder/file tree.
- **[explaining.md](./explaining.md):** Folder-by-folder explanation of every file in the repository and its purpose.
