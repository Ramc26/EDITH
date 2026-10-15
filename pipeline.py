from __future__ import annotations

import json
from datetime import date, datetime
from typing import Any, List, Tuple

import chromadb
from langchain_openai import OpenAIEmbeddings

from helpers import (
    env_int,
    env_str,
    infer_python_from_text,
    infer_tensorflow_from_text,
    log,
    normalize_deploy_status,
    normalize_python_version,
    normalize_tensorflow_version,
    project_root,
    require_openai_key,
)
from models import MatchRow, MemoryEntrySummary, RetrievalHit, WorkUpdate

_chroma_path = project_root() / "chroma_db"
chroma_client = chromadb.PersistentClient(path=str(_chroma_path))
collection = chroma_client.get_or_create_collection(name="edith_memory")

SEARCH_TOP_K = env_int("EDITH_SEARCH_TOP_K", 6)
_embeddings_model: OpenAIEmbeddings | None = None
_embed_compat_checked = False


def _embeddings() -> OpenAIEmbeddings:
    global _embeddings_model
    if _embeddings_model is None:
        _embeddings_model = OpenAIEmbeddings(
            model=env_str("EDITH_OPENAI_EMBED_MODEL", "text-embedding-3-small"),
            openai_api_key=require_openai_key(),
        )
    return _embeddings_model


def _stored_embedding_dim() -> int | None:
    try:
        got = collection.get(include=["embeddings"], limit=1)
    except Exception:
        return None
    if not (got.get("ids") or []):
        return None
    embs = got.get("embeddings")
    if embs is None:
        return None
    row = embs[0] if len(embs) else None
    if row is None:
        return None
    try:
        return len(row)
    except TypeError:
        return None


def _ensure_embed_compat() -> None:
    """Re-index Chroma if we switched embedding models (dimension changed)."""
    global collection, _embed_compat_checked
    if _embed_compat_checked:
        return
    _embed_compat_checked = True
    stored = _stored_embedding_dim()
    if stored is None:
        return
    try:
        probe = _embeddings().embed_query("edith embed dim probe")
    except Exception as ex:
        log.warning("Could not probe OpenAI embeddings: %s", ex)
        return
    if len(probe) == stored:
        return
    log.warning(
        "Embedding dimension changed (%s → %s). Re-indexing existing memories for OpenAI.",
        stored,
        len(probe),
    )
    raw = collection.get(include=["documents", "metadatas"])
    ids = raw.get("ids") or []
    docs = raw.get("documents") or []
    metas = list(raw.get("metadatas") or [])
    chroma_client.delete_collection("edith_memory")
    collection = chroma_client.get_or_create_collection(name="edith_memory")
    if not ids:
        return
    clean_docs = [d if isinstance(d, str) else str(d or "") for d in docs]
    clean_metas = [dict(m or {}) for m in metas]
    vectors = _embeddings().embed_documents(clean_docs)
    collection.add(
        ids=list(ids),
        embeddings=vectors,
        documents=clean_docs,
        metadatas=clean_metas,
    )
    log.info("Re-indexed %s memories.", len(ids))


def _deployed_str(update: WorkUpdate) -> str:
    return normalize_deploy_status(update.deployed) or "unknown"


def _effective_summary(update: WorkUpdate) -> str:
    s = (update.summary or "").strip()
    if s:
        return s
    parts: list[str] = []
    if update.namespace:
        parts.append(f"Namespace: {update.namespace}")
    if update.cluster:
        parts.append(f"Environment/cluster: {update.cluster}")
    if update.ml_models:
        parts.append("Models: " + ", ".join(update.ml_models))
    if update.branch:
        parts.append(f"Branch: {update.branch}")
    if update.tensorflow_version:
        parts.append(f"TensorFlow/stack: {update.tensorflow_version}")
    if update.python_version:
        parts.append(f"Python: {update.python_version}")
    if update.repos:
        parts.append("Repos: " + ", ".join(update.repos))
    return "; ".join(parts) if parts else "Deploy log entry"


def _stack_norm(update: WorkUpdate) -> tuple[str, str]:
    py_raw = update.python_version or ""
    tf_raw = update.tensorflow_version or ""
    pn = normalize_python_version(py_raw) if py_raw else ""
    tn = normalize_tensorflow_version(tf_raw) if tf_raw else ""
    if not pn and update.summary:
        pn = infer_python_from_text(update.summary)
    if not tn and update.summary:
        tn = infer_tensorflow_from_text(update.summary)
    blob = " ".join(
        [
            update.summary or "",
            " ".join(update.tags),
            " ".join(update.repos),
            " ".join(update.ml_models),
        ]
    )
    if not pn:
        pn = infer_python_from_text(blob)
    if not tn:
        tn = infer_tensorflow_from_text(blob)
    return pn, tn


def _doc_for_embedding(update: WorkUpdate, work_date_str: str, summary: str, py_n: str, tf_n: str) -> str:
    repos = ", ".join(update.repos) if update.repos else "none"
    tags = ", ".join(update.tags) if update.tags else "none"
    links = ", ".join(update.links) if update.links else "none"
    models = ", ".join(update.ml_models) if update.ml_models else "none"
    dep = _deployed_str(update)
    cluster = update.cluster or "n/a"
    ns = update.namespace or "n/a"
    branch = update.branch or "n/a"
    return (
        f"Work date: {work_date_str}.\n"
        f"Namespace: {ns}.\n"
        f"Cluster: {cluster}.\n"
        f"Deploy status: {dep}.\n"
        f"Models: {models}.\n"
        f"Branch: {branch}.\n"
        f"Repos: {repos}.\n"
        f"Python (normalized): {py_n or 'n/a'}.\n"
        f"TensorFlow (normalized): {tf_n or 'n/a'}.\n"
        f"Tags: {tags}.\n"
        f"Links: {links}.\n"
        f"Summary: {summary}"
    )


def _metadata_for_update(
    update: WorkUpdate,
    work_date_str: str,
    summary: str,
    py_n: str,
    tf_n: str,
    logged_at: str,
    updated_at: str,
) -> dict[str, Any]:
    return {
        "work_date": work_date_str,
        "repos": json.dumps(update.repos),
        "links": json.dumps(update.links),
        "tags": json.dumps(update.tags),
        "ml_models": json.dumps(update.ml_models),
        "summary": summary[:2000],
        "python_version": update.python_version or "",
        "tensorflow_version": update.tensorflow_version or "",
        "python_norm": py_n,
        "tensorflow_norm": tf_n,
        "branch": update.branch or "",
        "deployed": _deployed_str(update),
        "deploy_status": normalize_deploy_status(update.deployed) or "",
        "cluster": update.cluster or "",
        "namespace": update.namespace or "",
        "logged_at": logged_at,
        "updated_at": updated_at,
    }


def save_to_memory(update: WorkUpdate) -> str:
    _ensure_embed_compat()
    work_date = update.work_date or date.today()
    work_date_str = work_date.isoformat()
    now = datetime.now().isoformat(timespec="seconds")
    summary = _effective_summary(update)
    py_n, tf_n = _stack_norm(update)
    if update.python_version:
        u = normalize_python_version(update.python_version)
        if u:
            py_n = u
    if update.tensorflow_version:
        u = normalize_tensorflow_version(update.tensorflow_version)
        if u:
            tf_n = u
    doc_text = _doc_for_embedding(update, work_date_str, summary, py_n, tf_n)
    meta = _metadata_for_update(update, work_date_str, summary, py_n, tf_n, now, now)

    vector = _embeddings().embed_query(doc_text)

    if update.entry_id:
        got = collection.get(ids=[update.entry_id], include=["metadatas"])
        if not got.get("ids"):
            raise ValueError(f"Unknown entry_id: {update.entry_id}")
        old_meta = (got.get("metadatas") or [None])[0] or {}
        logged_at = str(old_meta.get("logged_at") or now)
        meta = _metadata_for_update(update, work_date_str, summary, py_n, tf_n, logged_at, now)
        log.info("Updating EDITH memory id=%s ...", update.entry_id)
        collection.update(
            ids=[update.entry_id],
            embeddings=[vector],
            documents=[doc_text],
            metadatas=[meta],
        )
        return update.entry_id

    doc_id = f"log_{datetime.now().strftime('%Y%m%d%H%M%S%f')}"
    meta = _metadata_for_update(update, work_date_str, summary, py_n, tf_n, now, now)
    log.info("Saving update to EDITH memory: %s...", summary[:50])
    collection.add(ids=[doc_id], embeddings=[vector], documents=[doc_text], metadatas=[meta])
    return doc_id


def _meta_list(val: Any) -> List[str]:
    if val is None:
        return []
    if isinstance(val, list):
        return [str(x).strip() for x in val if str(x).strip()]
    s = str(val).strip()
    if not s:
        return []
    try:
        out = json.loads(s)
        if isinstance(out, list):
            return [str(x).strip() for x in out if str(x).strip()]
    except json.JSONDecodeError:
        pass
    return [x.strip() for x in s.split(",") if x.strip()]


def _meta_pick_str(m: dict[str, Any], key: str) -> str:
    return str(m.get(key) or "").strip()


def _resolve_stack_from_meta(m: dict[str, Any]) -> tuple[str, str]:
    pn = _meta_pick_str(m, "python_norm")
    tn = _meta_pick_str(m, "tensorflow_norm")
    if pn and tn:
        return pn, tn
    blob = " ".join(
        [
            str(m.get("summary") or ""),
            " ".join(_meta_list(m.get("tags"))),
            " ".join(_meta_list(m.get("repos"))),
            " ".join(_meta_list(m.get("ml_models"))),
        ]
    )
    if not pn:
        pn = _meta_pick_str(m, "python_version")
        pn = normalize_python_version(pn) if pn else infer_python_from_text(blob)
    if not tn:
        tr = _meta_pick_str(m, "tensorflow_version")
        tn = normalize_tensorflow_version(tr) if tr else infer_tensorflow_from_text(blob)
    return pn or "", tn or ""


def _hit_from_row(
    eid: str,
    doc: str,
    m: dict[str, Any],
    dist: float | None,
) -> RetrievalHit:
    repos = _meta_list(m.get("repos"))
    links = _meta_list(m.get("links"))
    tags = _meta_list(m.get("tags"))
    models = _meta_list(m.get("ml_models"))
    pn, tn = _resolve_stack_from_meta(m)
    work_date = str(m.get("work_date", "") or "")
    raw_dep = m.get("deploy_status")
    if raw_dep in (None, ""):
        raw_dep = m.get("deployed", "")
    deployed = normalize_deploy_status(raw_dep)
    branch = str(m.get("branch", "") or "")
    cluster = str(m.get("cluster", "") or "")
    namespace = str(m.get("namespace", "") or "")
    py_disp = _meta_pick_str(m, "python_version") or pn
    tf_disp = _meta_pick_str(m, "tensorflow_version") or tn
    return RetrievalHit(
        entry_id=eid,
        document=doc,
        work_date=work_date,
        repos=", ".join(repos),
        links=", ".join(links),
        tags=", ".join(tags),
        ml_models=", ".join(models),
        branch=branch,
        python_version=py_disp,
        tensorflow_version=tf_disp,
        deployed=deployed,
        cluster=cluster,
        namespace=namespace,
        distance=float(dist) if dist is not None else None,
    )


def search_memory(query: str, n_results: int | None = None) -> Tuple[str, List[RetrievalHit]]:
    _ensure_embed_compat()
    k = n_results if n_results is not None else SEARCH_TOP_K
    log.info("Searching memory for: %s", query[:80])
    query_vector = _embeddings().embed_query(query)

    results = collection.query(
        query_embeddings=[query_vector],
        n_results=k,
        include=["documents", "metadatas", "distances"],
    )

    ids_list = results.get("ids") or [[]]
    docs = results.get("documents") or [[]]
    metas = results.get("metadatas") or [[]]
    dists = results.get("distances") or [[]]

    row_ids = ids_list[0] if ids_list else []
    row_docs = docs[0] if docs else []
    row_metas = metas[0] if metas else []
    row_dists = dists[0] if dists else []

    if not row_docs:
        return "No relevant memories found.", []

    hits: List[RetrievalHit] = []
    blocks: List[str] = []

    for i, doc in enumerate(row_docs):
        eid = row_ids[i] if i < len(row_ids) else ""
        meta = row_metas[i] if i < len(row_metas) else {}
        dist = row_dists[i] if i < len(row_dists) else None
        m = meta or {}
        h = _hit_from_row(str(eid), doc, m, float(dist) if dist is not None else None)
        hits.append(h)
        blocks.append(
            "--- Memory entry ---\n"
            f"id: {h.entry_id}\n"
            f"Work date: {h.work_date}\n"
            f"Python: {h.python_version or 'n/a'} (normalized may appear in doc)\n"
            f"TensorFlow: {h.tensorflow_version or 'n/a'}\n"
            f"Models/services: {h.ml_models or 'n/a'}\n"
            f"Branch: {h.branch or 'n/a'}\n"
            f"Deploy status: {h.deployed or 'unknown'}\n"
            f"Cluster: {h.cluster or 'n/a'} | Namespace: {h.namespace or 'n/a'}\n"
            f"Repos: {h.repos or 'n/a'}\n"
            f"Tags: {h.tags or 'n/a'}\n"
            f"Links: {h.links or 'n/a'}\n"
            f"Details:\n{doc}\n"
        )

    return "\n".join(blocks), hits


def match_stack(
    python_query: str | None,
    tensorflow_query: str | None,
    limit: int = 80,
    namespace: str | None = None,
    model: str | None = None,
) -> List[MatchRow]:
    want_py = normalize_python_version(python_query) if python_query else ""
    want_tf = normalize_tensorflow_version(tensorflow_query) if tensorflow_query else ""
    want_ns = (namespace or "").strip().lower()
    want_model = (model or "").strip().lower()

    raw = collection.get(include=["metadatas"], limit=min(500, max(limit, 120)))
    ids = raw.get("ids") or []
    metas = raw.get("metadatas") or []

    out: List[MatchRow] = []
    for i, eid in enumerate(ids):
        m = metas[i] if i < len(metas) else {}
        mm = dict(m or {})
        pn, tn = _resolve_stack_from_meta(mm)
        if want_py and pn != want_py:
            continue
        if want_tf and tn != want_tf:
            continue
        row_ns = str(mm.get("namespace") or "").strip().lower()
        if want_ns and (not row_ns or want_ns not in row_ns):
            continue
        models = _meta_list(mm.get("ml_models"))
        if want_model:
            model_blob = " ".join(models).lower()
            if want_model not in model_blob:
                continue
        if not (want_py or want_tf or want_ns or want_model):
            continue

        repos = _meta_list(mm.get("repos"))
        links = _meta_list(mm.get("links"))

        raw_dep = mm.get("deploy_status") or mm.get("deployed") or ""
        out.append(
            MatchRow(
                entry_id=eid,
                work_date=str(mm.get("work_date", "")),
                summary=str(mm.get("summary", "")),
                repos=repos,
                ml_models=models,
                python_norm=pn,
                tensorflow_norm=tn,
                branch=str(mm.get("branch", "") or ""),
                links=links,
                deployed=normalize_deploy_status(raw_dep),
                cluster=str(mm.get("cluster", "") or ""),
                namespace=str(mm.get("namespace", "") or ""),
            )
        )

    def sk(r: MatchRow) -> str:
        return str(r.work_date)

    out.sort(key=sk, reverse=True)
    return out[:limit]


def match_rows_to_hits(rows: List[MatchRow]) -> List[RetrievalHit]:
    hits: List[RetrievalHit] = []
    for r in rows:
        doc = (
            f"Summary: {r.summary}\n"
            f"Work date: {r.work_date}\n"
            f"Namespace: {r.namespace or 'n/a'}\n"
            f"Cluster: {r.cluster or 'n/a'}\n"
            f"Deploy status: {r.deployed or 'unknown'}\n"
            f"Models: {', '.join(r.ml_models) or 'none'}\n"
            f"Branch: {r.branch or 'n/a'}\n"
            f"Repos: {', '.join(r.repos) or 'none'}\n"
            f"Python (normalized): {r.python_norm or 'n/a'}\n"
            f"TensorFlow (normalized): {r.tensorflow_norm or 'n/a'}\n"
            f"Links: {', '.join(r.links) or 'none'}"
        )
        hits.append(
            RetrievalHit(
                entry_id=r.entry_id,
                document=doc,
                work_date=r.work_date,
                repos=", ".join(r.repos),
                links=", ".join(r.links),
                tags="",
                ml_models=", ".join(r.ml_models),
                branch=r.branch,
                python_version=r.python_norm,
                tensorflow_version=r.tensorflow_norm,
                deployed=r.deployed,
                cluster=r.cluster,
                namespace=r.namespace,
                distance=None,
            )
        )
    return hits


def list_memory_entries(limit: int = 40) -> List[MemoryEntrySummary]:
    raw = collection.get(include=["metadatas"], limit=min(500, max(limit * 5, 50)))
    ids = raw.get("ids") or []
    metas = raw.get("metadatas") or []

    rows: List[MemoryEntrySummary] = []
    for i, eid in enumerate(ids):
        m = metas[i] if i < len(metas) else {}
        mm = m or {}
        summary = str(mm.get("summary", ""))
        wd = str(mm.get("work_date", ""))
        repos = _meta_list(mm.get("repos"))
        models = _meta_list(mm.get("ml_models"))
        py_v = _meta_pick_str(mm, "python_version")
        tf_v = _meta_pick_str(mm, "tensorflow_version")
        pn, tn = _resolve_stack_from_meta(mm)
        pv = py_v or pn
        tv = tf_v or tn
        raw_dep = mm.get("deploy_status") or mm.get("deployed") or ""
        rows.append(
            MemoryEntrySummary(
                entry_id=eid,
                work_date=wd,
                summary=summary[:240] + ("…" if len(summary) > 240 else ""),
                repos=repos,
                ml_models=models,
                branch=str(mm.get("branch", "") or ""),
                python_version=pv,
                tensorflow_version=tv,
                cluster=str(mm.get("cluster", "") or ""),
                namespace=str(mm.get("namespace", "") or ""),
                deployed=normalize_deploy_status(raw_dep),
                logged_at=str(mm.get("logged_at", "")),
                updated_at=str(mm.get("updated_at", "")),
            )
        )

    def sort_key(r: MemoryEntrySummary) -> str:
        return r.updated_at or r.logged_at or r.work_date or ""

    rows.sort(key=sort_key, reverse=True)
    return rows[:limit]


def delete_memory_entry(entry_id: str) -> str:
    eid = (entry_id or "").strip()
    if not eid:
        raise ValueError("Unknown entry")
    got = collection.get(ids=[eid], include=["metadatas"])
    if not got.get("ids"):
        raise ValueError("Unknown entry")
    log.info("Deleting EDITH memory id=%s", eid)
    collection.delete(ids=[eid])
    return eid


def get_memory_entry(entry_id: str) -> dict[str, Any]:
    got = collection.get(ids=[entry_id], include=["metadatas", "documents"])
    if not got.get("ids"):
        raise ValueError("Unknown entry")
    m = (got.get("metadatas") or [None])[0] or {}
    raw_dep = m.get("deploy_status") or m.get("deployed") or ""
    deployed = normalize_deploy_status(raw_dep) or None
    pn, tn = _resolve_stack_from_meta(dict(m))
    return {
        "entry_id": entry_id,
        "summary": m.get("summary", ""),
        "repos": _meta_list(m.get("repos")),
        "links": _meta_list(m.get("links")),
        "tags": _meta_list(m.get("tags")),
        "ml_models": _meta_list(m.get("ml_models")),
        "python_version": m.get("python_version") or pn,
        "tensorflow_version": m.get("tensorflow_version") or tn,
        "branch": m.get("branch") or "",
        "work_date": m.get("work_date") or None,
        "deployed": deployed,
        "cluster": m.get("cluster") or "",
        "namespace": m.get("namespace") or "",
    }
