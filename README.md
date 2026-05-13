# EDITH — Even Dead, I'm The Hero

A local, offline-friendly RAG assistant that remembers your daily work updates and answers questions about them later. Built for a single developer on macOS (M1), runs entirely on your machine.

---

## What it does

- **Logs work updates** in a structured way (repos, branch, Python/TensorFlow versions, models/services, deploy status, cluster, namespace, links, notes, date).
- **Answers questions** about your past work in plain English, with the supporting dates and links.
- **Stack-aware lookup** — "show every entry on Python 3.11 + TF 2.16" without hitting the LLM.
- **Streams the agent's reasoning** in real time and renders a collapsible details table.
- **Edit any past entry** later (e.g. flip deploy status after rollout).

Everything is local: Ollama for chat + embeddings, ChromaDB on disk for memory, FastAPI for the API/UI.

---

## Stack

| Layer            | Tech                                                                 |
| ---------------- | -------------------------------------------------------------------- |
| LLM              | `gemma4:e4b` via [Ollama](https://ollama.com)                        |
| Embeddings       | `nomic-embed-text` via Ollama                                        |
| Vector store     | [ChromaDB](https://www.trychroma.com) (persistent, local)            |
| Orchestration    | [LangGraph](https://langchain-ai.github.io/langgraph/) (retrieve → generate) |
| API              | FastAPI + Server-Sent Events for streaming                           |
| UI               | Bootstrap 5 + vanilla JS, dark theme, three-pane layout              |
| Package manager  | [uv](https://github.com/astral-sh/uv)                                |

---

## Repo layout

```
Edith/
├── app.py              FastAPI entry point + all HTTP routes
├── agent.py            LangGraph nodes, prompt, hit scoring, streaming
├── pipeline.py         Chroma I/O: embed, save, search, stack lookup
├── models.py           Pydantic schemas (WorkUpdate, StructuredAnswer, …)
├── helpers.py          Logging, env, version + deploy-status normalizers
├── templates/
│   └── index.html      Workspace / Stack lookup / Assistant UI
├── static/
│   └── style.css       Dark theme, streaming chat styles
├── chroma_db/          Persistent vector store (auto-created)
├── docs/
│   └── RAG_PIPELINE.md Deep-dive on retrieval + generation
├── pyproject.toml
└── uv.lock
```

---

## Setup

### Prerequisites

1. macOS / Linux (tested on macOS M1, 16 GB).
2. [Ollama](https://ollama.com/download) running locally.
3. [uv](https://github.com/astral-sh/uv) for dependency management.

### One-shot installer (recommended)

```bash
./install.sh
```

Bootstraps Homebrew (if needed) → installs Ollama → starts the daemon → **prompts** before pulling `gemma4:e4b` and `nomic-embed-text` (with short “why”) → offers `uv` install → **prompts** before `uv sync`. Set `EDITH_YES=1` to auto-accept all prompts (CI / unattended).

### Or do it manually

```bash
ollama pull gemma4:e4b
ollama pull nomic-embed-text
uv sync
uv run python app.py
```

The app boots on `http://localhost:8000`. ChromaDB persists in `./chroma_db/`.

---

## UI tour

The left rail has three panes:

1. **Workspace** — save a new log entry, or pick an existing one and edit it. Sections:
   - **Stack facts** — Python / TF / models / services / work date.
   - **Repos & URLs** — repos, links, **branch (optional)**, tags.
   - **Deployment status** — `Unknown` / `Not Deployed` / `Sent for deployment` / `Deployed`, plus cluster + namespace.
   - **Notes** — optional free-text.
2. **Stack lookup** — exact match on normalized Python + TF (no LLM call). Each row has an "Edit" shortcut back to Workspace.
3. **Assistant** — chat with EDITH. Multi-turn, with:
   - Live **status pill** (`Searching memory…` → `Thinking aloud…` → `Composing answer…`).
   - **Collapsible thinking panel** that streams in real time.
   - **Friendly summary** (millennial-teammate tone) — the actual answer.
   - **Collapsible details table** with repos, branch, dates, links, deploy status, and the source entry ids the answer is built from.

---

## HTTP API

| Method + Path             | Purpose                                                                 |
| ------------------------- | ----------------------------------------------------------------------- |
| `GET  /`                  | Render the UI                                                           |
| `POST /api/log`           | Save (or update if `entry_id` is set) a `WorkUpdate`                    |
| `GET  /api/entries`       | List recent entries (for the "Edit saved" dropdown)                     |
| `GET  /api/entry/{id}`    | Fetch a single entry for editing                                        |
| `GET  /api/match`         | Stack lookup by `python` and/or `tensorflow` query params               |
| `POST /api/chat`          | One-shot chat (returns the full structured answer)                      |
| `POST /api/chat/stream`   | SSE stream: `status` / `thinking` / `final` / `error` events            |
| `GET  /api/query?q=…`     | Convenience GET wrapper around chat                                     |

### Environment variables (optional)

| Variable                       | Default              | Notes                                  |
| ------------------------------ | -------------------- | -------------------------------------- |
| `EDITH_OLLAMA_CHAT_MODEL`      | `gemma4:e4b`         | Any Ollama chat model                  |
| `EDITH_OLLAMA_EMBED_MODEL`     | `nomic-embed-text`   | Any Ollama embedding model             |
| `EDITH_OLLAMA_NUM_PREDICT`     | `700`                | Max generation tokens                  |
| `EDITH_OLLAMA_NUM_CTX`         | `4096`               | Context window                         |
| `EDITH_SEARCH_TOP_K`           | `6`                  | Vector hits pulled before filtering    |
| `EDITH_LOG_LEVEL`              | `INFO`               | Standard Python log level              |

---

## How it answers questions (TL;DR)

EDITH runs a **self-correcting RAG** loop (CRAG-style, fully offline). Eight LangGraph nodes, two retry loops, zero extra LLM calls for grading:

1. **Plan.** Classify intent (`meta` / `empty` / `listing` / `factual`), resolve follow-ups by prepending the previous user turn, extract key terms. No LLM. Greetings short-circuit straight to a static answer.
2. **Retrieve.** Stack hints (`python 3.11`, `tf216`) → exact Chroma match. Always also do a semantic vector search. Merge + score with identifier-aware keyword weights. Keep ≤3 for specific questions, ≤6 for listish.
3. **Grade docs.** Heuristic verdict `good` / `weak` / `none`. If weak/none on the first try → rewrite the query with synonyms (`updated` ↔ `upgraded`, `tf` ↔ `tensorflow`, …) and retrieve once more. If still nothing → switch to "empty-context" mode.
4. **Generate.** Prompt the LLM. Model writes a `<think>…</think>` block (streamed live), then a JSON object with `entry_ids` — the exact log ids it relied on — plus a friendly `summary`, `headline`, and `details`.
5. **Grade answer.** Heuristic check: did the model commit `entry_ids`? Is the summary ≥ 25 chars? Does it mention the user's important terms? If not → regenerate **once** with reviewer feedback.
6. **Finalize.** The structured table (repos, models, dates, deploy status, branch, links) is **rebuilt from the metadata of only those chosen `entry_ids`**. The LLM cannot leak fields from unrelated entries — if it picked `log_A`, the table reflects `log_A`.

Every step emits an SSE `status` event, and the full self-correction trace is shown in the collapsible Details panel.

Full details: [`docs/RAG_PIPELINE.md`](docs/RAG_PIPELINE.md).

---

## Logging your first entry

1. Open Workspace, pick **New**.
2. Fill what you actually changed — at minimum one of: notes, repos, models, Python, or TensorFlow (the API rejects empty entries).
3. Hit **Save entry**. The toast shows the generated `log_…` id.

To revisit later: switch to **Edit saved**, pick the entry, change the fields (e.g. flip deploy status to `Deployed`), save again — same id, updated metadata.

---

## Troubleshooting

- **Ollama connection refused** — `ollama serve` not running, or models not pulled.
- **Empty answers / "No matching logs"** — your query terms don't appear in any saved entry; check the Stack lookup tab to confirm what's in memory.
- **Old entries show `Unknown` deploy status** — they were saved before the three-state field existed; load and re-save them once.
- **Reset memory** — stop the server, `rm -rf chroma_db/`, restart.
