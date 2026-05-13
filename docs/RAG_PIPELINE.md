# EDITH RAG Pipeline (Self-Correcting / CRAG-style)

A complete walkthrough of how a `WorkUpdate` becomes a vector, and how a question becomes a grounded, structured answer through an offline self-correcting RAG loop.

```
              ┌────────────────────┐
POST /api/log │   WorkUpdate JSON  │
              └─────────┬──────────┘
                        │ normalize → embed
                        ▼
              ┌────────────────────┐
              │   ChromaDB row     │  (vector + metadata)
              └────────────────────┘

POST /api/chat[/stream]
        │
        ▼
   ┌──────┐    ┌──────────┐    ┌────────────┐    ok    ┌──────────┐
   │ plan │──▶ │ retrieve │──▶ │ grade_docs │────────▶ │ generate │
   └───┬──┘    └────▲─────┘    └─────┬──────┘          └─────┬────┘
       │meta        │ retry          │ weak/none              │
       │empty       │                ▼                        ▼
       ▼            └──┐         ┌─────────┐           ┌──────────────┐
   ┌─────────────┐     └─────────│ rewrite │           │ grade_answer │
   │ meta_answer │               └─────────┘           └──────┬───────┘
   └──────┬──────┘                                            │ ok / give up
          │                  out of retries                   ▼
          │                  + no hits                       END
          │                       │
          │                       ▼
          │              ┌────────────────┐
          │              │ generate_empty │ (still calls LLM, but with
          │              └────────┬───────┘  "no memory found" context)
          │                       ▼
          │                  grade_answer ──▶ END
          ▼
         END
```

Every transition is gated by a deterministic check — no extra LLM calls for grading. Worst-case path costs **2 LLM invocations** (initial generate + 1 regenerate); best case is **0** (meta intent) or **1**.

---

## 1. Data model

### `WorkUpdate` — input to `/api/log`

Defined in `models.py`. Pydantic validators normalize input before it ever reaches the vector store.

| Field                 | Type            | Notes                                                                                                |
| --------------------- | --------------- | ---------------------------------------------------------------------------------------------------- |
| `summary`             | `str`           | Optional free-text notes.                                                                            |
| `repos`               | `List[str]`     | CSV string is accepted (split by validator).                                                         |
| `links`               | `List[str]`     | Same.                                                                                                |
| `tags`                | `List[str]`     | Same.                                                                                                |
| `python_version`      | `Optional[str]` | Stored raw and as `python_norm` (e.g. `"py 3.11"` → `3.11`).                                         |
| `tensorflow_version`  | `Optional[str]` | Stored raw and as `tensorflow_norm` (e.g. `tf216` → `2.16`).                                         |
| `ml_models`           | `List[str]`     | Models or services (e.g. `skyc`, `sufi_dkyc`).                                                       |
| `branch`              | `Optional[str]` | Optional git branch (e.g. `master_tf216_py310`).                                                     |
| `work_date`           | `Optional[date]`| Defaults to `today()` on save if absent.                                                             |
| `entry_id`            | `Optional[str]` | If set, save updates that row instead of inserting.                                                  |
| `deployed`            | `Optional[str]` | Canonical: `not_deployed` / `sent_for_deployment` / `deployed`. Accepts booleans + legacy strings.   |
| `cluster`, `namespace`| `Optional[str]` | K8s targets.                                                                                         |

A `model_validator` enforces "at least one of: notes, repos, models, Python, or TensorFlow" — empty logs are rejected with `422`.

### `RetrievalHit`, `StructuredAnswer`, `MatchRow`, `MemoryEntrySummary`

- `RetrievalHit` — a single Chroma row, decoded back into typed fields. Carries `entry_id` so the LLM can reference it.
- `StructuredAnswer` — the answer schema returned to the UI. Includes `entry_ids: List[str]` — the **single source of truth for which logs the final table comes from**.
- `MatchRow` — a stack-lookup row (no semantic distance).
- `MemoryEntrySummary` — compact row for the "Edit saved" dropdown.

---

## 2. Write path: `WorkUpdate` → ChromaDB

`pipeline.save_to_memory(update)`:

### 2a. Effective summary

`_effective_summary` returns either `update.summary`, or — if blank — a synthetic line built from stack/repo/model fields, so empty-notes entries still embed meaningfully:

```
TensorFlow/stack: 2.16; Python: 3.11; Models/services: skyc; Repos: fr-flask-sudi
```

### 2b. Normalized versions

`_stack_norm(update)` runs in three layers:

1. Explicit `python_version` / `tensorflow_version` → `normalize_python_version` / `normalize_tensorflow_version` (handles `tf216`, `tf_216`, `python3.11`, `3.11`, `py311`).
2. If still empty, scan the notes with `infer_python_from_text` / `infer_tensorflow_from_text`.
3. If still empty, scan a concatenation of notes + tags + repos + model names.

Result: two canonical strings, `python_norm` and `tensorflow_norm` (e.g. `"3.11"`, `"2.16"`), stored alongside the raw values. These power the **Stack lookup** tab without ever calling the LLM.

### 2c. Embedding document

`_doc_for_embedding` produces a structured, key-value-shaped string. This shape matters: the embedding model (and any later keyword scoring) sees the same labels regardless of which fields the user filled in.

```
Work date: 2026-05-12.
Python (normalized): 3.11.
TensorFlow (normalized): 2.16.
Repos: fr-flask-sudi.
Branch: master_skyc.
Models/services: skyc, local-loading.
Tags: upgrade, loading.
Links: https://gitlab.com/...
Deploy status: deployed.
Cluster: prod-1.
Namespace: dkyc.
Summary: ...
```

It is embedded via `OllamaEmbeddings(model="nomic-embed-text")`.

### 2d. Metadata

`_metadata_for_update` writes:

- The raw lists (`repos`, `links`, `tags`, `ml_models`) JSON-encoded so Chroma can store them.
- Both raw and normalized version strings.
- `branch`, `cluster`, `namespace`.
- Both `deployed` (legacy human string) and `deploy_status` (canonical) — the latter is the source of truth on read.
- `logged_at` and `updated_at` (ISO timestamps).

### 2e. Upsert

- `entry_id` set → `collection.update(...)` (preserves original `logged_at`, bumps `updated_at`).
- Otherwise → `collection.add(...)` with id `log_<YYYYMMDDHHMMSSffffff>`.

---

## 3. Read path: query → answer (self-correcting)

Driven by `agent.py` and `pipeline.py`. The LangGraph workflow has **eight nodes** and **two retry loops**:

| Node              | Role                                                                                | Uses LLM? |
| ----------------- | ----------------------------------------------------------------------------------- | --------- |
| `plan`            | Classify intent, resolve follow-ups, extract key terms                              | No        |
| `meta_answer`     | Static reply for greetings / "what can you do" prompts                              | No        |
| `retrieve`        | Stack match + semantic search + score/filter                                        | No        |
| `grade_docs`      | Verdict `good` / `weak` / `none` based on identifier overlap                        | No        |
| `rewrite`         | Synonym-expand the query and trigger a second retrieval                             | No        |
| `generate`        | Stream `<think>` + structured JSON                                                  | **Yes**   |
| `generate_empty`  | Same prompt but with an "I have nothing" context block                              | **Yes**   |
| `grade_answer`    | Verdict `ok` / `regenerate` — checks `entry_ids`, summary length, key-term grounding| No        |

### 3a. Plan — `_plan_query(messages)`

Heuristic, no LLM. Builds a `plan` dict with:

- `intent`: `meta` | `empty` | `listing` | `factual`.
- `is_followup`: `True` when the latest user message is short or references prior turns (`it`, `that`, `what about …`).
- `refined_query`: the latest user message, optionally prefixed by the **previous** user turn to resolve pronouns. E.g.
  - prev: "did we update skyc?" → curr: "what about dkyc?"
  - refined: "did we update skyc?. what about dkyc?"
- `key_terms` / `important_terms`: tokens worth grading against (technical identifiers + words ≥ 4 chars, minus stopwords). The grader later checks the summary mentions them.
- `py_hint`, `tf_hint`, `listish`: cheap regex-extracted version hints used by retrieval.

Intent dispatch (in `_route_after_plan`):

- `meta` / `empty` → `meta_answer` node returns a friendly static `StructuredAnswer` and ends the run. **Zero LLM calls.**
- `listing` / `factual` → retrieval loop.

### 3b. Query parsing — `extract_query_filters(q)`

- Detects "list-style" wording (`list`, `every`, `which`, `how many`, `show me all`, …).
- Extracts explicit Python (`python 3.11`, `py3.11`) and TensorFlow (`tensorflow 2.16`, `tf216`, `tf 2.16`) hints and normalizes them.

Returns `(python_hint, tensorflow_hint, is_listish)`.

### 3c. Stack-first retrieval — `pipeline.match_stack`

If either hint exists, fetch every Chroma row whose normalized stack matches exactly. These are **deterministic, vector-free hits**, converted to `RetrievalHit` via `match_rows_to_hits`.

### 3d. Semantic retrieval — `pipeline.search_memory`

Embed the raw query with `nomic-embed-text`, call `collection.query(n_results=SEARCH_TOP_K)` (default 6), decode each row into a `RetrievalHit` that includes its Chroma distance.

### 3e. Merge

`_merge_hits_ordered(stack_hits, semantic_hits)` keeps stack hits first (highest precision) and dedupes by `entry_id`. The list order matters — `_score_and_filter_hits` later uses position as a proxy for semantic rank.

### 3f. Score & filter — `_score_and_filter_hits` + `_kw_score_for_hit`

This is the keystone of "no off-topic logs in the table". For each hit:

```
rank_score   = 1.0 - (i / N)              # higher for hits closer to the front
strong_set   = tokens(h.repos ∪ h.ml_models ∪ h.branch)
kw_score     = Σ w(t)  for t in q_tokens ∩ h_tokens
               w(t) = 0.70 if t ∈ strong_set         (direct hit on an identifier field)
                    = 0.60 if t contains digit/'-'/'_'/'.' (technical id)
                    = 0.18 otherwise                  (generic word)
total        = rank_score + kw_score
```

The `strong_set` rule matters: a 4-char identifier like `dkyc` has no charclass signal, but if it appears in a hit's `ml_models`, it's clearly the right log. This is what lets the question *"what about dkyc?"* find an entry whose only `dkyc`-shaped token is in `ml_models = "dkyc, ekyc"`.

Tokenization (`_tokenize`) keeps both the **joint identifier** and its **sub-parts**:

```
sufi_dkyc       → {sufi_dkyc, sufi, dkyc}
fr-flask-pp-2.4 → {fr-flask-pp-2.4, flask, fr, pp}
```

This way a query mentioning `dkyc` correctly matches a log that only stored `sufi_dkyc`, but completely unrelated rows still score 0.

Trimming rules, applied to `scored` (sorted high → low):

1. The top hit is always kept.
2. Stop when `len(kept) == k_max` (`3` for specific questions, `6` for listish).
3. Stop when the top hit had any keyword signal **and** the current hit has `kw == 0`.
4. Stop when `total < 0.55 × best_total`.

### 3g. Doc grader — `_grade_documents`

After filter, the grader recomputes `_kw_score_for_hit` on the kept set and returns:

| Verdict | Trigger                                                  | Next node                                          |
| ------- | -------------------------------------------------------- | -------------------------------------------------- |
| `good`  | `top_kw >= 0.5`                                          | `generate`                                         |
| `weak`  | `0 < top_kw < 0.5` (for `factual` intent)                | `rewrite` (if first try) else `generate`           |
| `none`  | `top_kw == 0`                                            | `rewrite` (if first try) else `generate_empty`     |

`listing` intents bypass the `weak` verdict — they're allowed to pass any non-zero signal because the user explicitly wants breadth.

### 3h. Query rewriter — `_expand_query_with_synonyms`

Pure-Python synonym expansion (no LLM). Triggered on retry. Adds parenthesized alternates:

```
in : "did we update skyc"
out: "did we update skyc (upgrade migrate bump move change)"
```

The synonym map (`_SYNONYMS`) covers verb forms (`update` ↔ `upgrade` ↔ `migrate`), TF/Python aliases (`tf` ↔ `tensorflow`), service vocabulary (`model` ↔ `service` ↔ `pipeline`), etc. The rewritten query is re-sent to `retrieve`, which still runs both stack and semantic searches.

### 3i. Context build — `_build_context_from_hits`

Each kept hit becomes one `--- Memory entry ---` block. **The `id: log_…` line is included** — the LLM is required to cite back those ids. When the doc verdict is `none` after retries, `generate_empty` instead passes a tombstone context:

```
No relevant memories found.
If the user asks a factual work-log question, you MUST set entry_ids to [],
say so plainly in summary, and suggest logging an update via the Workspace tab.
```

---

## 4. Generation + answer grading

Two execution modes share the same prompt and finalization: synchronous (`generate_node` → `chat_edith`) and streaming (`stream_chat_edith`).

### 4a. The prompt

`_PROMPT_TEMPLATE` (in `agent.py`) commands the LLM to:

1. Use **only** facts in MEMORY.
2. Pick the **smallest set of entry ids** that answer the question — usually one, sometimes two. Drop off-topic entries even if retrieved.
3. Return TWO parts in order:
   - `<think>…</think>` block (3-6 sentences): what is the user really asking, which ids it committed to and why, which ids it discarded.
   - One JSON object with these keys:
     - `entry_ids: string[]` — **must be a subset of the MEMORY ids**.
     - `summary` — 2-4 sentences, casual millennial tone, direct answer first.
     - `headline`, `details` (bulleted), `repos`, `models`, `work_dates`, `links`, `branch`, `python_version`, `tensorflow_version`, `cluster`, `namespace`.
     - `deployed`: one of `"deployed" | "not_deployed" | "sent_for_deployment" | null`.

### 4b. Streaming protocol

`stream_chat_edith` yields Server-Sent Events for **every step** of the self-correcting flow:

| Event             | Payload                                                                                   |
| ----------------- | ----------------------------------------------------------------------------------------- |
| `status`          | `{ text: "Reading question…" / "Searching memory…" / "Grading relevance…" / "Reframing query and retrying…" / "Thinking aloud…" / "Composing answer…" / "Sanity-checking the answer…" / "Refining response…" }` |
| `thinking`        | `{ delta: "<chunk of <think> text>" }`                                                    |
| `thinking_reset`  | Emitted before a regeneration. UI clears the thinking panel to start a fresh trace.       |
| `final`           | `{ answer, summary, thinking, structured, checks, source_dates, relevant_links }`         |
| `error`           | `{ message }`                                                                             |

`checks` is the **self-correction trace**: a list like

```
[
  "intent=factual",
  "retrieval#1 kept=4",
  "doc_grade=weak top_kw=0.18",
  "query rewritten with synonyms",
  "retrieval#2 kept=3",
  "doc_grade=good top_kw=0.7",
  "generation#1 entry_ids=['log_A']",
  "answer_grade=ok ()"
]
```

The UI renders it inside the collapsible Details panel for transparency.

The streaming loop splits tokens at the first `{`. Everything before it is treated as thinking and flushed to the UI immediately; everything from `{` onward is buffered until the LLM finishes (then parsed as JSON).

`_strip_thinking_noise` removes `<think>`, `</think>`, `Thinking Process:`, `...done thinking.`, etc. — boilerplate Gemma sometimes emits.

### 4c. JSON extraction

LLMs occasionally wrap JSON in code fences or precede it with chatter. `extract_json_object`:

1. Strips ```` ``` ```` / ```` ```json ```` fences.
2. Walks from the **last** `{` backward, depth-counting, returning the latest balanced object that `json.loads` accepts.

If parsing still fails, `_parse_llm_json` returns `None` and the pipeline falls back to a metadata-only answer.

### 4d. Answer grader — `_grade_answer`

Runs **after** every `generate` call. No LLM. Verdict `regenerate` if **any** of:

1. Summary contains the literal `"unparseable"` (the parser's failure marker).
2. Summary is < 25 characters.
3. Intent is `factual`, there were retrieved hits, and `entry_ids` is empty — the model avoided the question.
4. The user's `important_terms` intersect the chosen entries' metadata (a *must-mention* set), but **none of those terms appear in the summary or headline**. The model picked an entry but didn't actually speak to the user.

Otherwise → `ok`. When the verdict is `regenerate` and `generation_attempts < 2`, the graph routes back to `generate` with a `feedback` line prepended to the prompt:

```
Reviewer feedback from your previous attempt: summary missed key terms (dkyc, skyc).
Commit to one (or two) entry_ids explicitly, ground every fact in those entries, and
start the summary with a direct yes/no when applicable.
```

This bounded self-correction is the "C" in CRAG, kept cheap because the grader is heuristic.

### 4e. Finalization — `_finalize_answer(llm_sa, fallback, hits_dicts)`

This is where retrieval and generation reconcile:

1. Build a `hits_by_id` map.
2. **If the LLM provided `entry_ids` that are a subset of the retrieved hits**, rebuild the structured table from the **metadata of only those entries** (`_structured_fallback_from_hits([chosen])`). Repos, models, dates, links, branch, deploy status, cluster, namespace — all come from real Chroma rows, never from the LLM's free-form output.
3. Otherwise, fall back to the aggregated table over all retrieved hits.
4. Overlay the LLM's narrative fields (`summary`, `headline`, `details`) on top.
5. If the LLM produced no summary, synthesize one via `_craft_friendly_summary` (a deterministic template that turns dates / repos / models / deploy state / branch into a millennial-tone sentence).

The result: even if the LLM hallucinates a wrong repo name in its JSON, that hallucination is silently discarded because the table is keyed off `entry_ids`.

---

## 5. Why this design

| Failure mode in naïve RAG                                   | EDITH's defense                                                              |
| ----------------------------------------------------------- | ---------------------------------------------------------------------------- |
| Vector search returns 6 similar logs, LLM mashes them all   | `_score_and_filter_hits` trims to ≤3 before the LLM ever sees them.          |
| Sub-string identifiers (`sufi_dkyc`) miss bare queries      | `_tokenize` emits both joint and sub-parts.                                  |
| LLM ignores instructions and lists every retrieved entry    | Prompt requires `entry_ids`; finalize rebuilds the table from those ids.     |
| LLM hallucinates a repo or link not in memory               | The rebuilt table comes from Chroma metadata, not from the LLM's JSON lists. |
| "List all logs on TF 2.16" gets fuzzy semantic results      | Stack lookup runs first — exact match on `python_norm` / `tensorflow_norm`.  |
| Empty / structured-only entries don't embed well            | `_effective_summary` synthesizes a label-shaped sentence for them.           |
| LLM JSON wrapped in fences / preceded by chatter            | `extract_json_object` walks back from the last `{` until a parse succeeds.   |
| Stale entries (deploy state changed after the fact)         | `entry_id` carries through; resave from the Workspace tab updates in place.  |
| Vague follow-up ("what about dkyc?") lacks context          | `_plan_query` resolves coref by prepending the previous user turn.           |
| First retrieval misses due to phrasing (`updated` vs `upgraded`) | `_expand_query_with_synonyms` rewrites with synonyms and retries once. |
| LLM produces a summary that ignores the user's question     | `_grade_answer` checks key-term grounding and triggers one regeneration.     |
| Greetings ("hi", "what can you do?") burn an LLM call       | `_plan_query` routes them to a static `meta_answer` node.                    |

---

## 6. Tunable knobs

| Knob                              | Where                            | Effect                                                |
| --------------------------------- | -------------------------------- | ----------------------------------------------------- |
| `EDITH_SEARCH_TOP_K`              | `pipeline.SEARCH_TOP_K`          | How many semantic hits we pull before filtering.      |
| `k_max` (3 vs 6)                  | `_retrieve` (listish branch)     | Max kept hits after scoring.                          |
| Threshold `0.55 × best_total`     | `_score_and_filter_hits`         | Aggressiveness of "drop low-signal hits".             |
| Keyword weights (`0.6` / `0.18`)  | `_score_and_filter_hits`         | How much technical tokens dominate generic words.     |
| `_QUERY_STOPWORDS`                | `agent.py`                       | Words excluded from query/hit token sets.             |
| `temperature`, `num_predict`      | `agent._llm_kw`                  | LLM determinism vs verbosity.                         |
| Prompt instructions               | `_PROMPT_TEMPLATE`               | What the LLM is allowed to commit to.                 |

---

## 7. Adding a new field end-to-end (recipe)

Suppose you want to start tracking `jira_ticket`. The flow:

1. **`models.WorkUpdate`** — add `jira_ticket: Optional[str] = None` + a `strip_optional_str` validator entry.
2. **`models.StructuredAnswer`** / **`MemoryEntrySummary`** / **`RetrievalHit`** — add the field with a default.
3. **`pipeline._doc_for_embedding`** — append `f"Jira: {update.jira_ticket or 'n/a'}.\n"` so it influences embeddings.
4. **`pipeline._metadata_for_update`** — persist `"jira_ticket": update.jira_ticket or ""`.
5. **`pipeline._hit_from_row`** + **`get_memory_entry`** — read it back.
6. **`agent._build_context_from_hits`** — include it in the LLM context block.
7. **`agent._collect_from_hits`** + **`_structured_fallback_from_hits`** — aggregate it into the fallback structured answer.
8. **`agent._PROMPT_TEMPLATE`** — list `"jira_ticket"` in the JSON contract.
9. **`templates/index.html`** — add an `<input id="jira_ticket">`, include it in `buildLogPayload`, populate it in `loadSelectedEntry`, and add a row to `renderStructuredCard`.

The Chroma collection is schemaless — old rows simply return `""` for the new field.
