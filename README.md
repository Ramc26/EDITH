# EDITH — Even Dead, I'm The Hero

A **TF Serving / model deployment log**. You record what went where (environment, K8s namespace, branch, models, NFS paths, handoffs, deploy status) and ask about it later in plain English. Memory stays on disk (Chroma); chat and embeddings use OpenAI (`gpt-4o-mini`).

The related API wiring lives in **fr-flask-pp** (`constants.py` / `utilities.py`). This repo is the deploy log, not that app.

---

## What it does

- **Logs TF Serving deploys** — environment / cluster, K8s namespace, git branch, model names, NFS paths, who handed off which model, image tag / commits (in notes), deploy status.
- **Answers questions** like “what’s on `manappuram-dkyc-stag`?” or “who handed off `watermark_classifier`?” with dates and links from memory.
- **Optional lookup** (hidden by default; toggle in the nav) — exact match on namespace, model name, or Python/TF, without hitting the LLM.
- **Streams the agent's reasoning** and renders a collapsible details table (namespace, models, deploy status, branch).
- **Edit any past entry** later (e.g. flip status to `Deployed` after rollout).

ChromaDB, FastAPI, and the UI run on your machine. Chat and embeddings call OpenAI. Put `OPENAI_API_KEY` in `.env` (gitignored) — never in log notes.

---

## Stack

| Layer            | Tech                                                                 |
| ---------------- | -------------------------------------------------------------------- |
| LLM              | `gpt-4o-mini` via [OpenAI](https://platform.openai.com)              |
| Embeddings       | `text-embedding-3-small` via OpenAI                                  |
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
├── pipeline.py         Chroma I/O: embed, save, search, lookup
├── models.py           Pydantic schemas (WorkUpdate, StructuredAnswer, …)
├── helpers.py          Logging, env, version + deploy-status normalizers
├── .env.example        OPENAI_API_KEY template (copy to .env)
├── templates/
│   └── index.html      Workspace / Lookup / Edith UI
├── static/
│   └── style.css       Dark theme, streaming chat styles
├── chroma_db/          Persistent vector store (gitignored; auto-created)
├── pyproject.toml
└── uv.lock
```

---

## Setup

### Prerequisites

1. macOS / Linux.
2. An [OpenAI API key](https://platform.openai.com/api-keys).
3. [uv](https://github.com/astral-sh/uv) for dependency management.

### One-shot installer (recommended)

```bash
./install.sh
```

Installs `uv` if needed → **prompts** before `uv sync` → stores `OPENAI_API_KEY` in `.env` (hidden input, file mode 600). Set `EDITH_YES=1` to auto-accept prompts (CI / unattended); export `OPENAI_API_KEY` in that case.

### Or do it manually

```bash
cp .env.example .env   # then paste OPENAI_API_KEY=
uv sync
uv run python app.py
```

The app boots on `http://localhost:8000`. ChromaDB persists in `./chroma_db/`. Switching from Ollama embeddings re-indexes existing rows on the next save or search.

---

## UI tour

The left rail has three panes (Lookup is off until you toggle it):

1. **Workspace** — save a new deploy, or pick an existing one and edit/delete it. Sections:
   - **From notes** — paste a deploy in plain English → **Fill form from notes** (does not save). Correct blanks, then Save.
   - **Environment & deploy** — status (`Unknown` / `Not Deployed` / `Sent for deployment` / `Deployed`), environment / cluster display name, K8s namespace, work date.
   - **Models** — TF Serving model names (and NFS paths if you paste them). Example: `old_people_classifier`, `watermark_classifier`, `tilt_classifier`.
   - **Git & links** — repos, branch, tags, URLs. Branch is first-class (e.g. `manappuram-stag`).
   - **Notes** — who handed off which model and when, image tag, commit SHAs, extra NFS detail. No secrets.
   - **Stack (optional, collapsed)** — Python / TensorFlow versions, if you still care.
2. **Lookup** (toggle in the nav footer) — exact match on namespace and/or model name; Python/TF filters are secondary. Each row has Edit and Delete.
3. **Edith** — chat with EDITH. Multi-turn, with:
   - Live **status pill** (`Searching memory…` → `Thinking aloud…` → `Composing answer…`).
   - **Collapsible thinking panel** that streams in real time.
   - **Friendly summary** — the actual answer (namespace, models, deploy status).
   - **Collapsible details table** rebuilt from the source entry ids.

---

## HTTP API

| Method + Path             | Purpose                                                                 |
| ------------------------- | ----------------------------------------------------------------------- |
| `GET  /`                  | Render the UI                                                           |
| `POST /api/log`           | Save (or update if `entry_id` is set) a `WorkUpdate`                    |
| `GET  /api/entries`       | List recent entries (for the "Edit saved" dropdown)                     |
| `GET  /api/entry/{id}`    | Fetch a single entry for editing                                        |
| `DELETE /api/entry/{id}`  | Remove an entry (duplicates, mistakes) from Chroma                      |
| `POST /api/parse`         | NL notes → form fields (`filled` / `unfilled`); does not save           |
| `GET  /api/match`         | Lookup by `ns`, `model`, and/or `python` / `tensorflow` query params    |
| `POST /api/chat`          | One-shot chat (returns the full structured answer)                      |
| `POST /api/chat/stream`   | SSE stream: `status` / `thinking` / `final` / `error` events            |
| `GET  /api/query?q=…`     | Convenience GET wrapper around chat                                     |

### Environment variables (optional)

| Variable                       | Default              | Notes                                  |
| ------------------------------ | -------------------- | -------------------------------------- |
| `OPENAI_API_KEY`               | _(required)_         | Also accepts `EDITH_OPENAI_API_KEY`    |
| `EDITH_OPENAI_CHAT_MODEL`      | `gpt-4o-mini`        | Any OpenAI chat model                  |
| `EDITH_OPENAI_EMBED_MODEL`     | `text-embedding-3-small` | Any OpenAI embedding model         |
| `EDITH_OPENAI_MAX_TOKENS`      | `700`                | Max generation tokens                  |
| `EDITH_SEARCH_TOP_K`           | `6`                  | Vector hits pulled before filtering    |
| `EDITH_LOG_LEVEL`              | `INFO`               | Standard Python log level              |

---

## How it answers questions (TL;DR)

EDITH runs a **self-correcting RAG** loop (CRAG-style). Eight LangGraph nodes, two retry loops, zero extra LLM calls for grading:

1. **Plan.** Classify intent (`meta` / `empty` / `listing` / `factual`), resolve follow-ups, extract key terms (namespace, model names). No LLM. Greetings short-circuit.
2. **Retrieve.** Namespace / model / stack hints → exact Chroma match. Always also do a semantic vector search. Merge + score with identifier-aware weights (namespace, models, branch, repos). Keep ≤3 for specific questions, ≤6 for listish.
3. **Grade docs.** Heuristic verdict `good` / `weak` / `none`. Weak/none on the first try → rewrite with synonyms and retrieve once more.
4. **Generate.** Prompt the LLM. Model writes a `<think>…</think>` block (streamed live), then JSON with `entry_ids` plus a friendly `summary`, `headline`, and `details`.
5. **Grade answer.** Heuristic check: did the model commit `entry_ids`? Is the summary grounded in namespace / model terms?
6. **Finalize.** The structured table (namespace, models, deploy status, branch, dates, links) is **rebuilt from the metadata of only those chosen `entry_ids`**.

---

## Logging your first deploy

Example shape (Manappuram staging):

- Environment: `Manappuram Staging`
- Namespace: `manappuram-dkyc-stag`
- Branch: `manappuram-stag`
- Models: `old_people_classifier`, `watermark_classifier`, `tilt_classifier`
- Notes: handoffs (Anjali, 29 Sep / Naveen, 21 Sep) and NFS path
  `jiovishwam-all-app-nfs-models/skyc_loadtest_2_models/tilt_classifier/3`

Steps:

1. Open Workspace, pick **New**.
2. Either fill the fields, or paste the story into **From notes** and click **Fill form from notes**, then correct anything blank or wrong.
3. Hit **Save entry**. The toast shows the generated `log_…` id.

To revisit later: **Edit saved**, pick the entry, change fields (or **Delete** a duplicate), save again.

Then ask Edith: `what's on ns manappuram-dkyc-stag?` or `who handed off watermark_classifier?`

---

## Troubleshooting

- **Missing OpenAI API key** — copy `.env.example` to `.env` and set `OPENAI_API_KEY`.
- **401 / insufficient_quota** — key invalid or the OpenAI project is out of credit.
- **Empty answers / "No matching logs"** — query terms don't appear in any saved entry; toggle Lookup and filter by namespace or model.
- **Old entries show `Unknown` deploy status** — they were saved before the three-state field existed; load and re-save them once.
- **Reset memory** — stop the server, `rm -rf chroma_db/`, restart.
