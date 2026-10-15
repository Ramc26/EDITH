from __future__ import annotations

import json
import re
from datetime import date
from typing import Any, AsyncIterator, TypedDict

from langchain_core.prompts import PromptTemplate
from langchain_openai import ChatOpenAI
from langgraph.graph import END, StateGraph

from helpers import (
    DEPLOY_STATUS_LABELS,
    env_int,
    env_str,
    log,
    normalize_deploy_status,
    normalize_python_version,
    normalize_tensorflow_version,
    require_openai_key,
)
from models import ParseLogResponse, RetrievalHit, StructuredAnswer
from pipeline import SEARCH_TOP_K, match_rows_to_hits, match_stack, search_memory

_llm_model = env_str("EDITH_OPENAI_CHAT_MODEL", "gpt-4o-mini")
_max_tokens = env_int("EDITH_OPENAI_MAX_TOKENS", 700)
_llm: ChatOpenAI | None = None


def _chat() -> ChatOpenAI:
    global _llm
    if _llm is None:
        _llm = ChatOpenAI(
            model=_llm_model,
            temperature=0.2,
            max_tokens=_max_tokens,
            openai_api_key=require_openai_key(),
            streaming=True,
        )
    return _llm

_THINK_NOISE = re.compile(
    r"</?think>|Thinking Process:|Thinking\.\.\.|\.\.\.done thinking\.",
    re.IGNORECASE,
)


def _strip_thinking_noise(text: str) -> str:
    return _THINK_NOISE.sub("", text)


def _chunk_text(chunk: Any) -> str:
    c = chunk.content if hasattr(chunk, "content") else chunk
    if isinstance(c, str):
        return c
    if isinstance(c, list):
        parts: list[str] = []
        for item in c:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict):
                parts.append(str(item.get("text") or ""))
        return "".join(parts)
    return str(c or "")


_PROMPT_TEMPLATE = PromptTemplate(
    input_variables=["context", "transcript", "focus", "feedback", "negation_rules"],
    template=(
        "You are EDITH, a local TF Serving / model-deployment log.\n"
        "The MEMORY block holds candidate deploy entries (each starts with `id: log_…`).\n"
        "Your job: ANSWER THE LATEST QUESTION about what was deployed where — namespace, model names, "
        "branch, NFS path, who handed off a model, image tag, and deploy status. Be focused — never repeat irrelevant entries.\n"
        "{feedback}"
        "{negation_rules}"
        "Focus terms (must guide your choice of entry if they appear): {focus}\n\n"
        "Hard rules:\n"
        "1. Use ONLY facts from the MEMORY block. Never invent dates, namespaces, model names, NFS paths, "
        "image tags, commit SHAs, handoffs, branches, or links.\n"
        "2. Pick the SMALLEST set of entry ids (usually exactly 1). Use 2+ only if the user explicitly asks to compare or list.\n"
        "   - Answer ONLY what was asked — no extra deploys, namespaces, models, or dates the user did not ask for.\n"
        "   - If the user names a date (e.g. 2026-09-09), use ONLY entries with that work date.\n"
        "   - For version / v1 / build id / commit / SHA / image tag / docker tag: quote exact strings from "
        "that entry's summary or links. If absent, say **Not in these logs.** with entry_ids: [].\n"
        "   - If the user names a namespace or model, ONLY use entries that mention that exact term.\n"
        "   - If two entries are about different namespaces or different models, pick the one that matches and drop the others.\n"
        "   - Prefer deploy facts: environment/cluster, K8s namespace, model names, NFS paths, handoff (who/when), "
        "branch, image tag, deploy status.\n"
        "   - If the user asks for an EXCLUSION (e.g. NOT local .h5 / not loading `.weights.h5`), never cite an entry whose facts ONLY describe "
        "local `.h5` / `.weights.h5` / `local-loading` inference as proof they match that exclusion query — they contradict it.\n"
        "3. Put the chosen ids in `entry_ids`. The UI rebuilds the details table from THOSE ids, so be honest — do not list ids you didn't actually use.\n"
        "4. If nothing in memory truly answers the question, return `entry_ids: []`, say so plainly, and suggest logging a deploy on the Workspace tab.\n\n"
        "Reply with TWO parts, in this exact order:\n\n"
        "1) A <think>...</think> block (3-6 sentences):\n"
        "   - what is the user really asking (one sentence)?\n"
        "   - which entry id(s) you committed to and why\n"
        "   - which retrieved entries you discarded as off-topic and why\n"
        "   Keep it conversational.\n\n"
        "2) ONE JSON object (no markdown fence, no preamble after </think>) with EXACTLY these keys:\n"
        '   "entry_ids": string[] — the log_… ids you actually used. MUST be a subset of ids in MEMORY.\n'
        '   "summary": At most 2 short sentences AFTER the headline — only facts that answer THIS question. '
        "Never open with 'Found N entries' or list unrelated deploys.\n"
        '   "headline": ONE line that IS the direct answer (<=120 chars). For yes/no style questions start with '
        "**Yes.** / **No.** / **Not in these logs.** / **Unclear —** then the reason. "
        "Example: `Yes. — old_people_classifier is on manappuram-dkyc-stag (Deployed).` "
        "NOT a section title like 'Headline' or '2 related log entries'.\n"
        '   "details": short newline-separated bullets covering ONLY the chosen entries.\n'
        '   "repos": string[] — only repos from the chosen entries.\n'
        '   "models": string[] — only model names from the chosen entries.\n'
        '   "work_dates": yyyy-mm-dd string[] — only the chosen entries\' dates.\n'
        '   "links": URL string[] — only the chosen entries\' links.\n'
        '   "branch": string ("" if unknown), "python_version": string, "tensorflow_version": string,\n'
        '   "deployed": one of "deployed" | "not_deployed" | "sent_for_deployment" | null,\n'
        '   "cluster": string, "namespace": string.\n\n'
        "MEMORY:\n{context}\n\nConversation so far:\n{transcript}\n\n"
        "Begin now with <think>:"
    ),
)


_QUERY_STOPWORDS = {
    "the", "and", "for", "with", "from", "are", "any", "all", "this", "that",
    "what", "where", "when", "why", "how", "did", "was", "were", "have", "has",
    "had", "you", "your", "make", "made", "change", "changes", "today", "past",
    "yes", "no", "is", "in", "on", "to", "of", "if", "we", "my", "me", "us",
    "do", "does", "models", "model", "repo", "repos", "need", "should", "give",
    "tell", "show", "list", "about", "now",
}


_PRONOUN_RE = re.compile(
    r"\b(it|its|they|them|their|that|this|those|these|same|there)\b",
    re.IGNORECASE,
)

_META_RE = re.compile(
    r"\b(what can you do|who are you|help me|how do (i|you) use|how does this work|"
    r"hello|hi+|hey+|howdy|sup|yo|wassup|what'?s up|thanks|thank you)\b",
    re.IGNORECASE,
)
_GREET_ONLY_RE = re.compile(
    r"^(sup|yo|hi+|hey+|hello|howdy|what'?s up|wassup|thanks|thank you|ok|okay|cool)[\s!?.]*$",
    re.IGNORECASE,
)

_FOLLOWUP_PREFIX_RE = re.compile(
    r"^(and|or|also|then|so|what about|how about|any|tell me more|more on)\b",
    re.IGNORECASE,
)

# Synonyms used by the deterministic query rewriter on retry.
_SYNONYMS: dict[str, list[str]] = {
    "tf": ["tensorflow"],
    "tensorflow": ["tf"],
    "py": ["python"],
    "python": ["py"],
    "ns": ["namespace"],
    "namespace": ["ns"],
    "deploy": ["deployment", "deployed", "rollout"],
    "deployed": ["deploy", "deployment"],
    "deployment": ["deploy", "deployed"],
    "updated": ["upgraded", "migrated", "bumped", "moved", "changed"],
    "update": ["upgrade", "migrate", "bump", "move", "change"],
    "upgrade": ["update", "migrate", "bump", "move"],
    "upgraded": ["updated", "migrated", "bumped", "moved"],
    "migrate": ["upgrade", "move", "bump"],
    "migrated": ["upgraded", "moved", "bumped"],
    "model": ["service", "pipeline"],
    "models": ["services", "pipelines"],
    "service": ["model", "pipeline"],
    "repo": ["repository", "service"],
    "repos": ["repositories", "services"],
    "branch": ["ref"],
    "cluster": ["k8s", "kube"],
    "loading": ["load", "serve", "serving"],
    "load": ["loading", "serve", "serving"],
    "stag": ["staging"],
    "staging": ["stag"],
    "manappuram": ["manappuram-dkyc-stag", "manappuram-stag"],
    "skyc": ["selfkyc-prod", "selfkyc"],
    "selfkyc": ["skyc", "selfkyc-prod"],
    "classifier": ["model"],
    "nfs": ["nfs-models"],
    "handoff": ["handed", "owner"],
    "image": ["tag", "image_tag"],
    "serving": ["tf-serving", "tensorflow-serving"],
}


def _tokenize(text: str) -> set[str]:
    """Tokenize, keeping joint identifiers AND their sub-parts.

    e.g. 'sufi_dkyc' -> {'sufi_dkyc', 'sufi', 'dkyc'}; 'fr-flask-pp-2.4' ->
    {'fr-flask-pp-2.4', 'flask', 'pp'}. This helps queries with bare terms
    ('dkyc') match metadata where the term is glued ('sufi_dkyc').
    """
    out: set[str] = set()
    for raw in re.findall(r"[a-zA-Z0-9_\-\.]+", (text or "").lower()):
        if len(raw) >= 3 and raw not in _QUERY_STOPWORDS:
            out.add(raw)
        for sub in re.split(r"[_\-\.]+", raw):
            if len(sub) >= 3 and sub not in _QUERY_STOPWORDS:
                out.add(sub)
    return out


def _kw_score_for_hit(h: RetrievalHit, q_tokens: set[str]) -> float:
    # Tokens that appear in repos / models / branch are *identifiers* — a direct
    # query→identifier match is the strongest possible relevance signal, no
    # matter the charclass (`dkyc`, `skyc`, etc. don't have digits/dashes).
    strong_tokens = (
        _tokenize(h.repos or "")
        | _tokenize(h.ml_models or "")
        | _tokenize(h.branch or "")
        | _tokenize(h.namespace or "")
        | _tokenize(h.cluster or "")
    )
    hit_text = " ".join(
        [
            h.repos or "",
            h.ml_models or "",
            h.tags or "",
            h.branch or "",
            h.namespace or "",
            h.cluster or "",
            (h.document or "")[:600],
        ]
    ).lower()
    h_tokens = _tokenize(hit_text)
    kw = 0.0
    for t in q_tokens:
        if t in strong_tokens:
            kw += 0.7
        elif t in h_tokens:
            if re.search(r"[\d_\-\.]", t):
                kw += 0.6
            else:
                kw += 0.18
    return kw


def _score_and_filter_hits(
    hits: list[RetrievalHit],
    query: str,
    k_max: int = 3,
) -> list[RetrievalHit]:
    """Rank hits using semantic order + token overlap with the query, then trim."""
    if not hits:
        return hits
    if len(hits) == 1:
        return hits

    q_tokens = _tokenize(query)
    scored: list[tuple[float, float, RetrievalHit]] = []

    for i, h in enumerate(hits):
        # Semantic rank: first hit -> 1.0, last hit -> ~0
        rank_score = 1.0 - (i / max(1, len(hits)))
        kw_score = _kw_score_for_hit(h, q_tokens)
        total = rank_score + kw_score
        scored.append((total, kw_score, h))

    scored.sort(key=lambda x: x[0], reverse=True)

    best_total = scored[0][0]
    best_kw = scored[0][1]
    has_kw_signal = best_kw > 0

    kept: list[RetrievalHit] = []
    for total, kw, h in scored:
        if not kept:
            kept.append(h)
            continue
        if len(kept) >= k_max:
            break
        # If the top entry had a keyword match and this one does not, drop it.
        if has_kw_signal and kw == 0:
            break
        if total < best_total * 0.55:
            break
        kept.append(h)
    return kept


class AgentState(TypedDict, total=False):
    messages: list[dict]
    query: str
    plan: dict[str, Any]
    context: str
    hits: list[dict]
    doc_grade: dict[str, Any]
    retrieval_attempts: int
    generation_attempts: int
    empty_context: bool
    answer: str
    structured: dict[str, Any]
    thinking: str
    answer_grade: dict[str, Any]
    checks: list[str]
    source_dates: list[str]
    relevant_links: list[str]


def _hit_signals_local_h5(h: dict) -> bool:
    """True if this log row clearly mentions local .h5-style artifact loading."""
    blob = (
        str(h.get("ml_models", "") or "")
        + " "
        + str(h.get("document", "") or "")[:4000]
        + " "
        + str(h.get("repos", "") or "")
    ).lower()
    return (
        ".h5" in blob
        or "weights.h5" in blob
        or "local-loading" in blob
        or "local_loading" in blob
        or "local loading" in blob
    )


def _negation_meta(low: str) -> dict[str, Any]:
    """Flags for exclusion-style questions (e.g. without local .h5)."""
    neg_h5 = bool(
        re.search(
            r"\b(?:not|without|excluding|except)\b.{0,200}\bh5\b|\bh5\b.{0,80}\b(?:not|without)\b",
            low,
            re.DOTALL,
        )
        or re.search(r"\bnot\b.{0,100}\blocal\b.{0,120}\bh5\b", low)
        or re.search(r"\bwithout\b.{0,100}\blocal\b.{0,120}\bh5\b", low)
    )
    wants_tfs = bool(
        re.search(r"\btf[\s_-]*serv", low)
        or "tensorflow serving" in low
        or "tf serving" in low
    )
    drop_focus: set[str] = set()
    if neg_h5:
        drop_focus.update({"h5", "weights", "loading", "local-loading", "local_loading", "weights.h5"})
    return {
        "negation_h5": neg_h5,
        "wants_tf_serving": wants_tfs,
        "drop_from_focus": sorted(drop_focus),
    }


def _hits_respecting_negation(hits: list[dict], plan: dict[str, Any]) -> list[dict]:
    """Drop rows that contradict an active “no local .h5” style filter."""
    neg = plan.get("negation") or {}
    if not neg.get("negation_h5"):
        return hits
    return [h for h in hits if not _hit_signals_local_h5(h)]


def _negation_rules_block(plan: dict[str, Any]) -> str:
    neg = plan.get("negation") or {}
    if not neg.get("negation_h5"):
        return ""
    extra = ""
    if neg.get("wants_tf_serving"):
        extra = (
            "The user is asking about TensorFlow Serving — entries that only document local `.weights.h5` "
            "loading are the opposite of what they want.\n"
        )
    return (
        "\nACTIVE FILTER — EXCLUDE LOCAL `.h5` INFERENCE:\n"
        "The user wants entries that do **not** load model weights from local `.h5` / `.weights.h5` files.\n"
        "- If an entry’s facts mention `.h5`, `.weights.h5`, or `local-loading` for serving, it **fails** this filter.\n"
        "- If MEMORY below is empty because everything was filtered out, or nothing describes TF Serving **without** "
        "local `.h5`, answer **Not in these logs.** / **No.** with `entry_ids: []`.\n"
        "- Never lead with **Yes** while citing `.h5` / `.weights.h5` / `local-loading` as the proof of a match.\n"
        f"{extra}"
    )


def _plan_query(messages: list[dict]) -> dict[str, Any]:
    """Heuristic query planner — runs before retrieval. No LLM."""
    q = _last_user_query(messages)
    low = q.lower().strip()

    py_hint, tf_hint, listish = extract_query_filters(q)

    # Coref / follow-up handling: prepend the previous user turn when current
    # message is short or references prior turns ("what about dkyc?").
    prev_user = ""
    user_turns = [m for m in messages if m.get("role") == "user"]
    if len(user_turns) >= 2:
        prev_user = str(user_turns[-2].get("content", "")).strip()
    is_greeting = bool(_GREET_ONLY_RE.match(low)) or (
        bool(_META_RE.search(low)) and len(q) < 40 and not re.search(r"\b(ns|namespace|model|deploy)\b", low)
    )
    is_followup = (
        bool(prev_user)
        and not is_greeting
        and (
            len(q) < 24
            or bool(_PRONOUN_RE.search(low))
            or bool(_FOLLOWUP_PREFIX_RE.search(low))
            or bool(re.search(r"\b(that|same|gimme|build|commit|sha|mentioned|happened on)\b", low))
        )
    )
    # A new named env/model in this turn is a new question, not a follow-up.
    cur_ns, cur_model = _extract_deploy_hints(q)
    prev_ns, prev_model = _extract_deploy_hints(prev_user) if prev_user else ("", "")
    if is_followup and ((cur_ns and cur_ns not in (prev_user or "").lower()) or (cur_model and cur_model not in (prev_user or "").lower())):
        is_followup = False
    refined_query = (prev_user + ". " + q) if is_followup else q
    low_ref = refined_query.lower().strip()
    ns_hint, model_hint = _extract_deploy_hints(refined_query)
    date_hint = _extract_date_hint(refined_query)
    scalar_focus = _is_scalar_question(refined_query) and not listish
    exclude_loadtest = bool(
        re.search(r"\bprod\b", low_ref) and "loadtest" not in low_ref
    )

    if not q:
        intent = "empty"
    elif is_greeting or (_META_RE.search(low) and len(q) < 80 and not cur_ns and not cur_model):
        intent = "meta"
    elif listish:
        intent = "listing"
    else:
        intent = "factual"

    terms = sorted(_tokenize(refined_query))
    neg = _negation_meta(low_ref)
    # "important" terms — drop tokens tied to things the user explicitly excluded
    ban = {x.lower() for x in (neg.get("drop_from_focus") or [])}
    if neg.get("negation_h5"):
        ban.update({".h5", "(h5)", "h5)"})

    def _keep_term(t: str) -> bool:
        tl = t.lower()
        if tl in ban:
            return False
        if neg.get("negation_h5") and (tl.endswith("h5") or ".h5" in tl):
            return False
        return (re.search(r"[\d_\-\.]", t) or len(t) >= 4)

    important = [t for t in terms if _keep_term(t)]

    return {
        "intent": intent,
        "is_followup": is_followup,
        "refined_query": refined_query,
        "key_terms": terms,
        "important_terms": important,
        "negation": neg,
        "py_hint": py_hint,
        "tf_hint": tf_hint,
        "ns_hint": ns_hint,
        "model_hint": model_hint,
        "date_hint": date_hint,
        "scalar_focus": scalar_focus,
        "exclude_loadtest": exclude_loadtest,
        "listish": listish,
    }


def _expand_query_with_synonyms(plan: dict[str, Any]) -> str:
    """Deterministic rewrite used on retrieval retry — no LLM."""
    base = plan.get("refined_query", "")
    extras: list[str] = []
    seen: set[str] = set()
    for t in plan.get("key_terms", []):
        for syn in _SYNONYMS.get(t, []):
            if syn not in seen and syn not in plan.get("key_terms", []):
                seen.add(syn)
                extras.append(syn)
    if extras:
        return f"{base} ({' '.join(extras)})"
    return base


def _grade_documents(hits: list[RetrievalHit], plan: dict[str, Any]) -> dict[str, Any]:
    """Heuristic relevance grader.

    Returns {verdict: 'good'|'weak'|'none', top_kw, top_id, scores}.
    """
    if not hits:
        return {"verdict": "none", "top_kw": 0.0, "top_id": "", "scores": []}

    q_tokens = _tokenize(plan.get("refined_query", ""))
    scores = [(h.entry_id, _kw_score_for_hit(h, q_tokens)) for h in hits]
    top_id, top_kw = max(scores, key=lambda s: s[1]) if scores else ("", 0.0)

    has_important = bool(plan.get("important_terms"))
    if top_kw >= 0.5:
        verdict = "good"
    elif top_kw > 0:
        # Listing/meta intents are lenient — any signal is enough.
        verdict = "good" if plan.get("intent") in ("listing",) else "weak"
    else:
        verdict = "none" if has_important else "weak"
    return {"verdict": verdict, "top_kw": round(top_kw, 3), "top_id": top_id, "scores": [(eid, round(s, 3)) for eid, s in scores]}


def _meta_answer(plan: dict[str, Any]) -> StructuredAnswer:
    """Static structured answer for greetings / "what can you do" prompts."""
    sa = StructuredAnswer(
        headline="Hey — I’m Edith.",
        summary=(
            "Ask about a namespace, model, or deploy status from your log. "
            "Example: “what’s on ns manappuram-dkyc-stag?”"
        ),
        details="",
    )
    return sa


def _grade_answer(
    plan: dict[str, Any],
    structured: StructuredAnswer,
    chosen_ids: list[str],
    hits: list[dict],
) -> dict[str, Any]:
    """Heuristic answer grader. No LLM.

    Returns {verdict: 'ok'|'regenerate', reason}.
    """
    summary = (structured.summary or "").strip()
    headline = (structured.headline or "").strip()
    summary_lc = summary.lower()
    headline_lc = headline.lower()

    if "unparseable" in summary_lc or "unparseable" in headline_lc:
        return {"verdict": "regenerate", "reason": "model reply was unparseable"}

    if len(summary) < 25:
        combined = f"{headline} {summary}".strip()
        if len(combined) < 25:
            return {"verdict": "regenerate", "reason": "summary too short"}

    intent = plan.get("intent")
    important = plan.get("important_terms", [])
    neg = plan.get("negation") or {}
    neg_h5 = bool(neg.get("negation_h5"))

    hits_by_id = {str(h.get("entry_id") or ""): h for h in hits if h.get("entry_id")}
    if neg_h5 and chosen_ids:
        bad = [eid for eid in chosen_ids if eid in hits_by_id and _hit_signals_local_h5(hits_by_id[eid])]
        if bad:
            return {"verdict": "regenerate", "reason": "entry_ids contradict exclusion (local .h5)"}

    if neg_h5 and not chosen_ids and hits and all(_hit_signals_local_h5(h) for h in hits):
        lead_yes = summary_lc.startswith("yes") or headline_lc.startswith("yes") or "**yes" in headline_lc
        if lead_yes:
            return {"verdict": "regenerate", "reason": "Yes answer contradicts exclusion — retrieved rows only mention local .h5"}

    # When we had hits and the question is specific, the model MUST have
    # committed to entry_ids — otherwise it's avoiding the question.
    if intent == "factual" and hits and not chosen_ids and important:
        exclusion_ok = bool(
            neg_h5 and hits and all(_hit_signals_local_h5(h) for h in hits)
        )
        if not exclusion_ok:
            return {"verdict": "regenerate", "reason": "no entry_ids committed"}

    if not important:
        return {"verdict": "ok"}

    if neg_h5 and not chosen_ids and hits and all(_hit_signals_local_h5(h) for h in hits):
        return {"verdict": "ok"}

    chosen_hits = [h for h in hits if (h.get("entry_id") or "") in (chosen_ids or [])]
    source_hits = chosen_hits or hits
    fact_parts: list[str] = []
    for h in source_hits:
        fact_parts.append(str(h.get("repos") or ""))
        fact_parts.append(str(h.get("ml_models") or ""))
        fact_parts.append(str(h.get("branch") or ""))
        fact_parts.append(str(h.get("document") or "")[:400])
    fact_blob = " ".join(fact_parts).lower()

    # Terms that are both user-important AND actually present in the chosen entry.
    # Those are the terms the summary must speak to.
    must_mention = [t for t in important if t in fact_blob]
    if not must_mention:
        # User's terms don't intersect with the chosen entry's facts — could be
        # a deploy/stack question. Don't fail on grounding alone.
        return {"verdict": "ok"}

    speaks_to_user = any(t in (summary_lc + " " + headline_lc) for t in must_mention)
    if not speaks_to_user:
        preview = ", ".join(must_mention[:3])
        return {"verdict": "regenerate", "reason": f"summary missed key terms ({preview})"}

    date_hint = (plan.get("date_hint") or "").strip()
    if date_hint and len(chosen_ids) > 1:
        return {"verdict": "regenerate", "reason": "too many entry_ids for date-specific question"}

    if plan.get("scalar_focus") and len(chosen_ids) > 1:
        return {"verdict": "regenerate", "reason": "scalar question needs one entry_id"}

    ns_hint = (plan.get("ns_hint") or "").strip().lower()
    if ns_hint and chosen_ids:
        chosen_hits = [h for h in hits if (h.get("entry_id") or "") in chosen_ids]
        blob = " ".join(
            f"{h.get('namespace') or ''} {h.get('cluster') or ''} {h.get('document') or ''}"
            for h in chosen_hits
        ).lower()
        if ns_hint not in blob:
            return {"verdict": "regenerate", "reason": f"entry_ids miss named env ({ns_hint})"}

    if not plan.get("listish"):
        inv = ("found", "matching deploy", "deploy log entries", "across")
        if any(p in summary_lc for p in inv) and len(chosen_ids) > 1:
            return {"verdict": "regenerate", "reason": "inventory-style answer for specific question"}

    return {"verdict": "ok"}


def _last_user_query(messages: list[dict]) -> str:
    for m in reversed(messages):
        if m.get("role") == "user":
            return str(m.get("content", "")).strip()
    return ""


def _extract_date_hint(q: str) -> str:
    """ISO work_date if the question pins a calendar day."""
    if not q:
        return ""
    m = re.search(r"\b(20\d{2})[-/](0[1-9]|1[0-2])[-/](0[1-9]|[12]\d|3[01])\b", q)
    if m:
        return f"{m.group(1)}-{m.group(2)}-{m.group(3)}"
    low = q.lower()
    m = re.search(
        r"\b(?:on|for|dated|happened on|deployment on|deploy on)\s+(20\d{2}-\d{2}-\d{2})\b",
        low,
    )
    if m:
        return m.group(1)
    return ""


def _is_scalar_question(q: str) -> bool:
    low = (q or "").lower()
    return bool(
        re.search(
            r"\b("
            r"version|v\d+\b|build\s*id|commit|sha|image\s*tag|docker|"
            r"mention of|is there any|any mention|gimme|give me the"
            r")\b",
            low,
        )
    )


def _filter_hits_for_plan(hits: list[RetrievalHit], plan: dict[str, Any] | None) -> list[RetrievalHit]:
    if not hits or not plan:
        return hits
    out = hits
    date_hint = (plan.get("date_hint") or "").strip()
    if date_hint:
        matched = [h for h in out if (h.work_date or "")[:10] == date_hint]
        if matched:
            out = matched
    model_hint = (plan.get("model_hint") or "").strip().lower()
    if model_hint:
        matched = [h for h in out if model_hint in (h.ml_models or "").lower()]
        if matched:
            out = matched
    ns_hint = (plan.get("ns_hint") or "").strip().lower()
    if ns_hint:
        def _ns_blob(h: RetrievalHit) -> str:
            return " ".join(
                [h.namespace or "", h.cluster or "", h.document or ""]
            ).lower()

        matched = [h for h in out if ns_hint in _ns_blob(h)]
        if plan.get("exclude_loadtest"):
            matched = [
                h for h in matched if "loadtest" not in (h.namespace or "").lower()
            ]
        # Named env in the question: drop unrelated deploys instead of showing them.
        return matched
    if plan.get("exclude_loadtest"):
        out = [h for h in out if "loadtest" not in (h.namespace or "").lower()]
    return out


def _scalar_lead_from_hits(plan: dict[str, Any] | None, work_hits: list[dict], links: list[str]) -> str:
    """Direct one-line answer for build/commit/version questions."""
    if not plan or not plan.get("scalar_focus") or len(work_hits) != 1:
        return ""
    low = (plan.get("refined_query") or "").lower()
    doc = (work_hits[0].get("document") or "").lower()
    blob = " ".join(links) + " " + doc
    if re.search(r"\b(commit|sha)\b", low):
        for lk in links:
            m = re.search(r"/commit/([0-9a-f]{7,40})\b", lk, re.I)
            if m:
                return f"Commit: `{m.group(1)}` (from deploy log links)."
        m = re.search(r"\bcommit[:\s]+([0-9a-f]{7,40})\b", blob, re.I)
        if m:
            return f"Commit: `{m.group(1)}`."
    if re.search(r"\b(build\s*id|docker|image\s*tag)\b", low):
        for lk in links:
            if "pkg.dev" in lk.lower() or "docker" in lk.lower():
                if ":" in lk:
                    tag = lk.rsplit(":", 1)[-1]
                    return f"Image tag / build: `{tag}`."
        for lk in links:
            if ":" in lk and ("/" in lk or "pkg.dev" in lk):
                return f"Image tag / build: `{lk.rsplit(':', 1)[-1]}`."
    if re.search(r"\b(version|v1|v2)\b", low):
        m = re.search(r"\b(glare\s+model\s+v(\d+)|model\s+version\s+(\d+)|\bv(\d+)\b)", doc)
        if m:
            ver = next(g for g in m.groups() if g)
            return f"Yes — version {ver} is mentioned in the log for this deploy."
        if "v1" in low and "v1" in doc:
            return "Yes — version 1 (v1) is mentioned in the deploy log."
    return ""


def _extract_deploy_hints(q: str) -> tuple[str, str]:
    """Pull namespace / model identifiers from a question. No LLM."""
    low = (q or "").lower()
    ns = ""
    m = re.search(r"\b(?:ns|namespace)\s*[:#=]?\s*([a-z0-9][a-z0-9._\-]{2,})", low)
    if m:
        ns = m.group(1).strip("-._")
    model = ""
    m = re.search(r"\b([a-z][a-z0-9]*_(?:classifier|model|detector|network))\b", low)
    if not m:
        m = re.search(
            r"\b((?:face|watermark|tilt|old_people)[a-z0-9_]*(?:classifier|model|glare)[a-z0-9_]*)\b",
            low,
        )
    if not m:
        m = re.search(r"\bmodel(?:s)?\s*[:#=]\s*([a-z][a-z0-9_\-]{2,})", low)
    if m:
        model = m.group(1)
    if not model and re.search(r"\bface\s*[_\s-]*glare\b", low):
        model = "face_glare_classifier"
    if not ns:
        if re.search(r"\bskyc[\s_-]*prod\b", low) or re.search(r"\bselfkyc[\s_-]*prod\b", low):
            ns = "selfkyc-prod"
        elif re.search(r"\bmanappuram\b", low):
            ns = "manappuram"
        elif re.search(r"\bskyc\b|\bselfkyc\b", low):
            ns = "selfkyc"
    if not ns:
        m = re.search(r"\b([a-z][a-z0-9]+(?:-[a-z0-9._\-]{2,})+)\b", low)
        if m and not m.group(1).startswith("http"):
            ns = m.group(1)
    return ns, model


def extract_query_filters(q: str) -> tuple[str, str, bool]:
    low = q.lower()
    scalar = _is_scalar_question(q)
    listing = bool(
        re.search(
            r"\b(list|lists|enumerate|listing|every|each|what are|show me(?: all)?|which|how many)",
            low,
        )
    ) and not scalar
    if not listing and re.search(r"\bgive me(?: all)?\b", low) and not scalar:
        listing = True
    if not listing and not scalar and re.search(r"\b(recent|recently|latest)\b", low) and re.search(
        r"\b(models?|deploys?|deployments?)\b", low
    ):
        listing = True
    py_hint = ""
    m = re.search(r"python[\s_:=-]*([\d_\.]{2,})", low)
    if m:
        py_hint = normalize_python_version(m.group(1))
    if not py_hint:
        m = re.search(r"\bpy\s*([\d\.]+)", low)
        if m:
            py_hint = normalize_python_version(m.group(1))

    tf_hint = ""
    m = re.search(r"tensorflow[\s_:=-]*([\d_\.]{2,})", low)
    if m:
        tf_hint = normalize_tensorflow_version(m.group(1))
    if not tf_hint:
        m = re.search(r"tf[_\-]?(\d{3})(?!\d)", low)
        if m:
            tf_hint = normalize_tensorflow_version(m.group(1))
    if not tf_hint:
        m = re.search(r"tf\s*[:]?\s*(\d+)\.(\d+)\b", low)
        if m:
            tf_hint = normalize_tensorflow_version(f"{m.group(1)}.{m.group(2)}")

    return py_hint or "", tf_hint or "", listing


def _merge_hits_ordered(primary: list[RetrievalHit], secondary: list[RetrievalHit]) -> list[RetrievalHit]:
    seen: set[str] = set()
    out: list[RetrievalHit] = []
    for h in primary + secondary:
        eid = (h.entry_id or "").strip()
        key = eid or f"h{len(out)}_{hash(h.document)}"
        if key in seen:
            continue
        seen.add(key)
        out.append(h)
    return out


def _build_context_from_hits(hits: list[RetrievalHit]) -> str:
    blocks: list[str] = []
    for h in hits:
        dep_label = DEPLOY_STATUS_LABELS.get(h.deployed or "", "unknown")
        blocks.append(
            "--- Memory entry ---\n"
            f"id: {h.entry_id}\n"
            f"Work date: {h.work_date}\n"
            f"Namespace: {h.namespace or 'n/a'}\n"
            f"Cluster: {h.cluster or 'n/a'}\n"
            f"Deploy status: {dep_label}\n"
            f"Models: {h.ml_models or 'n/a'}\n"
            f"Branch: {h.branch or 'n/a'}\n"
            f"Repos: {h.repos or 'n/a'}\n"
            f"Python: {h.python_version or 'n/a'}\n"
            f"TensorFlow: {h.tensorflow_version or 'n/a'}\n"
            f"Links: {h.links or 'n/a'}\n"
            f"Details:\n{h.document}\n"
        )
    return "\n".join(blocks) if blocks else "No relevant memories found."


def _format_transcript(messages: list[dict], max_chars: int = 2800) -> str:
    parts: list[str] = []
    for m in messages:
        role = m.get("role", "")
        content = str(m.get("content", "")).strip()
        if not content:
            continue
        label = "User" if role == "user" else "Edith"
        parts.append(f"{label}: {content}")
    text = "\n".join(parts)
    if len(text) <= max_chars:
        return text
    return text[-max_chars:]


def extract_json_object(text: str) -> str | None:
    s = (text or "").strip()
    s = re.sub(r"^```(?:json)?\s*", "", s, flags=re.IGNORECASE)
    s = re.sub(r"\s*```\s*$", "", s)
    brace_idx = [i for i, c in enumerate(s) if c == "{"]
    for start in reversed(brace_idx):
        depth = 0
        for j in range(start, len(s)):
            if s[j] == "{":
                depth += 1
            elif s[j] == "}":
                depth -= 1
                if depth == 0:
                    cand = s[start : j + 1]
                    try:
                        json.loads(cand)
                        return cand
                    except Exception:
                        break
    return None


def _parse_llm_json(text: str) -> StructuredAnswer | None:
    t = (text or "").strip()
    if t.startswith("```"):
        t = re.sub(r"^```(?:json)?\s*", "", t, flags=re.IGNORECASE).strip()
        t = re.sub(r"\s*```\s*$", "", t)

    cand = extract_json_object(t) or ""
    if cand:
        try:
            data = json.loads(cand)
            if isinstance(data, dict):
                return StructuredAnswer.model_validate(data)
        except Exception:
            pass
    try:
        return StructuredAnswer.model_validate(json.loads(t))
    except Exception:
        return None


def _collect_from_hits(
    hits: list[dict],
) -> tuple[list[str], list[str], list[str], list[str], str, str, list[str]]:
    dates: list[str] = []
    links: list[str] = []
    repos: list[str] = []
    models: list[str] = []
    branches: list[str] = []
    py_vals: list[str] = []
    tf_vals: list[str] = []

    def add_unique(lst: list[str], val: str) -> None:
        v = val.strip()
        if v and v not in lst:
            lst.append(v)

    for h in hits:
        wd = str(h.get("work_date") or "").strip()
        add_unique(dates, wd)
        pv = str(h.get("python_version") or "").strip()
        if pv:
            add_unique(py_vals, pv)
        tv = str(h.get("tensorflow_version") or "").strip()
        if tv:
            add_unique(tf_vals, tv)
        for link in [x.strip() for x in str(h.get("links") or "").split(",") if x.strip()]:
            add_unique(links, link)
        for rp in [x.strip() for x in str(h.get("repos") or "").split(",") if x.strip()]:
            add_unique(repos, rp)
        for mo in [x.strip() for x in str(h.get("ml_models") or "").split(",") if x.strip()]:
            add_unique(models, mo)
        br = str(h.get("branch") or "").strip()
        if br:
            add_unique(branches, br)
    py = ", ".join(py_vals) if py_vals else ""
    tf = ", ".join(tf_vals) if tf_vals else ""
    return dates, links, repos, models, py, tf, branches


def _craft_friendly_summary(
    sa: StructuredAnswer,
    n_hits: int,
    focus_terms: list[str] | None = None,
) -> str:
    """Build a newline-separated friendly summary.

    Format:
        <lead sentence>
        • Namespace: …
        • Models: …
        • Deploy: …
        • Branch: …
        • Repos: …
        • Stack: …
    """
    if n_hits == 0:
        return (
            "Honestly, I couldn’t find anything in your deploy logs that matches.\n"
            "Try rewording it, or log a deploy on the Workspace tab and I’ll remember it for next time."
        )

    repos = sa.repos[:5]
    models = sa.models[:5]
    dates = sa.work_dates[:4]
    ft = [t for t in (focus_terms or []) if len(t) >= 3]
    blob = (
        " ".join(models)
        + " "
        + " ".join(repos)
        + " "
        + (sa.namespace or "")
        + " "
        + (sa.cluster or "")
    ).lower()
    anchor = next((t for t in ft if t in blob), "")

    if n_hits == 1:
        when = dates[0] if dates else "previously"
        target = (
            sa.namespace
            or (models[0] if models else "")
            or (repos[0] if repos else "")
            or "this deploy"
        )
        lead = f"Yep — `{target}` shows up in your deploy logs on {when}."
    elif anchor and sa.namespace:
        lead = f"Yes — your logs tie `{anchor}` to namespace `{sa.namespace}` across {n_hits} deploys."
        if dates:
            lead += f" Dates: {', '.join(dates)}."
    elif anchor and (sa.tensorflow_version or sa.python_version):
        pyb = f"Python {sa.python_version}" if sa.python_version else ""
        tfb = f"TensorFlow {sa.tensorflow_version}" if sa.tensorflow_version else ""
        stack = ", ".join(x for x in (pyb, tfb) if x)
        lead = f"Yes — your logs tie `{anchor}` to {stack} across {n_hits} saved entries."
        if dates:
            lead += f" Dates: {', '.join(dates)}."
    else:
        lead = f"{n_hits} matching deploy logs — see details."
        if dates:
            lead = f"{n_hits} logs ({', '.join(dates[:3])}) — see details."

    bullets: list[str] = []
    if sa.namespace:
        bullets.append(f"• Namespace: `{sa.namespace}`")
    if sa.cluster:
        bullets.append(f"• Environment / cluster: `{sa.cluster}`")
    if models:
        bullets.append(f"• Models: {', '.join(models)}")
    if repos:
        bullets.append(f"• Repos: {', '.join(repos)}")

    stack_bits: list[str] = []
    if sa.python_version:
        stack_bits.append(f"Python {sa.python_version}")
    if sa.tensorflow_version:
        stack_bits.append(f"TF {sa.tensorflow_version}")
    if stack_bits:
        bullets.append("• Stack: " + ", ".join(stack_bits))

    dep = (sa.deployed or "").strip()
    if dep == "deployed":
        where_bits: list[str] = []
        if sa.cluster:
            where_bits.append(f"cluster `{sa.cluster}`")
        if sa.namespace:
            where_bits.append(f"namespace `{sa.namespace}`")
        suffix = f" ({', '.join(where_bits)})" if where_bits else ""
        bullets.append(f"• Deploy: deployed{suffix}")
    elif dep == "sent_for_deployment":
        bullets.append("• Deploy: sent for deployment")
    elif dep == "not_deployed":
        bullets.append("• Deploy: not deployed yet")

    if sa.branch:
        bullets.append(f"• Branch: `{sa.branch}`")

    return lead + ("\n" + "\n".join(bullets) if bullets else "")


_DEPLOY_PRIORITY = {"deployed": 3, "sent_for_deployment": 2, "not_deployed": 1, "": 0}


def _structured_fallback_from_hits(
    hits: list[dict],
    focus_terms: list[str] | None = None,
    plan: dict[str, Any] | None = None,
) -> StructuredAnswer:
    neg = (plan or {}).get("negation") or {}
    neg_h5 = bool(neg.get("negation_h5"))
    work_hits = (
        [h for h in hits if not _hit_signals_local_h5(h)] if neg_h5 else list(hits)
    )
    date_hint = ((plan or {}).get("date_hint") or "").strip()
    if date_hint:
        on_date = [h for h in work_hits if str(h.get("work_date") or "")[:10] == date_hint]
        if on_date:
            work_hits = on_date
    if (plan or {}).get("scalar_focus") and len(work_hits) > 1:
        work_hits = work_hits[:1]

    dates, links, repos, models, py, tf, branches = _collect_from_hits(work_hits)
    branch_join = ", ".join(branches)
    if not work_hits:
        if neg_h5 and hits:
            sa = StructuredAnswer(
                headline="**Not in these logs.** — No entries match without local `.h5` inference.",
                details=(
                    "Retrieved memories only describe local `.h5` / `.weights.h5` or `local-loading` — "
                    "they contradict a query asking for TF Serving (or other paths) **without** local `.h5`."
                ),
                work_dates=dates,
                links=links,
                repos=repos,
                models=models,
                branch=branch_join,
                python_version=py,
                tensorflow_version=tf,
                entry_ids=[],
            )
            sa.summary = _craft_friendly_summary(sa, 0, focus_terms)
            return sa
        sa = StructuredAnswer(
            headline="No matching deploy logs in memory.",
            details="Log a deploy on Workspace or adjust filters.",
            work_dates=dates,
            links=links,
            repos=repos,
            models=models,
            branch=branch_join,
            python_version=py,
            tensorflow_version=tf,
        )
        sa.summary = _craft_friendly_summary(sa, 0, focus_terms)
        return sa

    ns_vals = []
    for h in work_hits:
        nsv = str(h.get("namespace") or "").strip()
        if nsv and nsv not in ns_vals:
            ns_vals.append(nsv)
    ns_join = ", ".join(ns_vals[:3])
    ft = [t for t in (focus_terms or []) if len(t) >= 3]
    blob = (" ".join(models) + " " + " ".join(repos) + " " + ns_join).lower()
    anchor = next((t for t in ft if t in blob), "")
    if len(work_hits) > 5:
        headline = f"{len(work_hits)} deploy logs matched."
    elif anchor and ns_join:
        headline = f"Yes — `{anchor}` appears on `{ns_join}` in your deploy logs."
    elif anchor and (py or tf):
        bits = [x for x in (f"Python {py}" if py else "", f"TensorFlow {tf}" if tf else "") if x]
        headline = f"Yes — `{anchor}` appears with {' / '.join(bits)} in your saved logs."
    elif len(work_hits) == 1:
        headline = "One matching deploy log found."
    else:
        headline = f"{len(work_hits)} matching deploy log entries."
    bullets: list[str] = []
    for h in work_hits[:12]:
        repo_parts = [x.strip() for x in str(h.get("repos") or "").split(",") if x.strip()]
        r = ", ".join(repo_parts)
        model_parts = [x.strip() for x in str(h.get("ml_models") or "").split(",") if x.strip()]
        md = ", ".join(model_parts)
        line_parts = []
        if h.get("work_date"):
            line_parts.append(str(h.get("work_date")))
        if r:
            line_parts.append(f"repos: {r}")
        if md:
            line_parts.append(f"models: {md}")
        ns = str(h.get("namespace") or "").strip()
        if ns:
            line_parts.append(f"ns: {ns}")
        br = str(h.get("branch") or "").strip()
        if br:
            line_parts.append(f"branch: {br}")
        bullets.append(" · ".join(line_parts) if line_parts else str(h.get("entry_id")))

    deployed_val = ""
    cluster = ""
    namespace = ""
    for h in work_hits:
        dep = normalize_deploy_status(h.get("deployed"))
        if _DEPLOY_PRIORITY.get(dep, 0) > _DEPLOY_PRIORITY.get(deployed_val, 0):
            deployed_val = dep
        if not cluster and str(h.get("cluster") or "").strip():
            cluster = str(h.get("cluster") or "")
        if not namespace and str(h.get("namespace") or "").strip():
            namespace = str(h.get("namespace") or "")

    sa = StructuredAnswer(
        headline=headline,
        details="\n".join(bullets),
        repos=repos,
        models=models,
        work_dates=dates,
        links=links,
        branch=branch_join,
        python_version=py,
        tensorflow_version=tf,
        deployed=deployed_val or None,
        cluster=cluster,
        namespace=namespace,
        entry_ids=[str(h.get("entry_id") or "") for h in work_hits if h.get("entry_id")],
    )
    scalar_lead = _scalar_lead_from_hits(plan, work_hits, links)
    if scalar_lead:
        sa.headline = scalar_lead.strip()[:120]
        sa.summary = scalar_lead
        if plan and plan.get("scalar_focus"):
            sa.details = "\n".join(bullets[:1]) if bullets else sa.details
    else:
        sa.summary = _craft_friendly_summary(sa, len(work_hits), focus_terms)
    return sa


def _finalize_answer(
    llm_sa: StructuredAnswer | None,
    fallback: StructuredAnswer,
    hits_dicts: list[dict],
    focus_terms: list[str] | None = None,
    plan: dict[str, Any] | None = None,
) -> StructuredAnswer:
    """Build the final structured answer.

    Strategy:
    - If the LLM names valid `entry_ids` (subset of retrieved hits), the
      structured table is rebuilt from ONLY those entries (deterministic — no
      hallucinated repos/links/dates can sneak in).
    - Otherwise, fall back to the aggregate built from all hits.
    - The LLM's narrative (summary, headline, details) is always overlaid on
      top when present.
    """
    hits_by_id = {str(h.get("entry_id") or ""): h for h in hits_dicts if h.get("entry_id")}
    neg = (plan or {}).get("negation") or {}
    neg_h5 = bool(neg.get("negation_h5"))

    chosen_ids: list[str] = []
    if llm_sa and llm_sa.entry_ids:
        for eid in llm_sa.entry_ids:
            sid = str(eid or "").strip()
            if sid in hits_by_id and sid not in chosen_ids:
                chosen_ids.append(sid)

    if neg_h5 and chosen_ids:
        chosen_ids = [
            eid
            for eid in chosen_ids
            if not _hit_signals_local_h5(hits_by_id[eid])
        ]

    plan_date = ((plan or {}).get("date_hint") or "").strip()
    if plan_date and chosen_ids:
        on_date = [
            eid for eid in chosen_ids if (hits_by_id[eid].get("work_date") or "")[:10] == plan_date
        ]
        if on_date:
            chosen_ids = on_date

    if (plan or {}).get("scalar_focus") and len(chosen_ids) > 1:
        chosen_ids = chosen_ids[:1]

    if chosen_ids:
        chosen = [hits_by_id[eid] for eid in chosen_ids]
        base = _structured_fallback_from_hits(chosen, focus_terms, plan)
        base.entry_ids = chosen_ids
    else:
        base = fallback.model_copy(deep=True)

    if llm_sa:
        if (llm_sa.summary or "").strip():
            base.summary = llm_sa.summary.strip()
        hl = (llm_sa.headline or "").strip()
        if hl and "unparseable" not in hl.lower():
            base.headline = hl
        if (llm_sa.details or "").strip():
            base.details = llm_sa.details.strip()
        # Only let the LLM override scalar fields when entries weren't pinned.
        # When chosen_ids exist, the metadata-derived values are authoritative.
        if not chosen_ids:
            if (llm_sa.cluster or "").strip():
                base.cluster = llm_sa.cluster.strip()
            if (llm_sa.namespace or "").strip():
                base.namespace = llm_sa.namespace.strip()
            if (llm_sa.branch or "").strip():
                base.branch = llm_sa.branch.strip()
            if (llm_sa.python_version or "").strip():
                base.python_version = llm_sa.python_version.strip()
            if (llm_sa.tensorflow_version or "").strip():
                base.tensorflow_version = llm_sa.tensorflow_version.strip()
            dep = normalize_deploy_status(llm_sa.deployed)
            if dep:
                base.deployed = dep

    if not (base.summary or "").strip():
        base.summary = _craft_friendly_summary(
            base, len(chosen_ids) or len(hits_dicts), focus_terms
        )

    miss_blob = f"{base.headline or ''} {base.summary or ''}".lower()
    if "not in these logs" in miss_blob or "no matching deploy" in miss_blob:
        base.entry_ids = []
        base.details = ""
        base.repos = []
        base.models = []
        base.links = []
        base.work_dates = []
        base.branch = None
        base.namespace = None
        base.cluster = None
        base.deployed = None
        base.python_version = None
        base.tensorflow_version = None

    return base


def _headline_is_vague_inventory(hl: str) -> bool:
    low = hl.lower()
    needles = (
        "related log",
        "log entr",
        "matched (semantic",
        "matching deploy log",
        "deploy logs matched",
    )
    return any(n in low for n in needles)


_SUMMARY_LEADS_DIRECT = re.compile(
    r"^\s*(yes\b|no\b|nope\b|yep\b|not in\b|unclear\b|partially\b|partial\b|some\b|doesn'?t\b|don'?t\b)",
    re.IGNORECASE,
)


def _public_answer_text(sa: StructuredAnswer, plan: dict[str, Any] | None) -> str:
    """Prefer a direct headline up front for factual / listing answers (UI shows summary first)."""
    sm = (sa.summary or "").strip()
    hl = (sa.headline or "").strip()
    if not plan or plan.get("intent") not in ("factual", "listing"):
        return sm or hl
    if not hl or "unparseable" in hl.lower():
        return sm or hl
    if not sm:
        return hl
    if _headline_is_vague_inventory(hl):
        return hl if hl else sm
    if plan.get("scalar_focus") and hl:
        return hl
    if _SUMMARY_LEADS_DIRECT.match(sm):
        return sm
    prefix_len = min(len(hl), 80)
    if prefix_len and sm.lower().startswith(hl.lower()[:prefix_len]):
        return sm
    return f"{hl}\n\n{sm}"


def _apply_public_answer(sa: StructuredAnswer, plan: dict[str, Any] | None) -> StructuredAnswer:
    text = _public_answer_text(sa, plan).strip()
    if not text:
        return sa
    out = sa.model_copy(deep=True)
    out.summary = text
    return out


def _retrieve(query: str, plan: dict[str, Any] | None = None) -> tuple[str, list[RetrievalHit]]:
    if plan is None:
        py_f, tf_f, listish = extract_query_filters(query)
        ns_f, model_f = _extract_deploy_hints(query)
    else:
        py_f, tf_f, listish = plan.get("py_hint", ""), plan.get("tf_hint", ""), plan.get("listish", False)
        ns_f, model_f = plan.get("ns_hint", ""), plan.get("model_hint", "")

    rows: list[Any] = []
    if py_f or tf_f or ns_f or model_f:
        rows = match_stack(
            py_f or None,
            tf_f or None,
            limit=80,
            namespace=ns_f or None,
            model=model_f or None,
        )
    stack_hits = match_rows_to_hits(rows)
    _, sem_hits = search_memory(query)
    merged = _merge_hits_ordered(stack_hits, sem_hits)

    if plan:
        listish = plan.get("listish", listish)
    k_max = 6 if listish else 1 if (plan and plan.get("scalar_focus")) else 2
    filtered = _score_and_filter_hits(merged, query, k_max=k_max)
    if plan:
        filtered = _filter_hits_for_plan(filtered, plan)

    log.info(
        "Retrieve: q=%r stack=%s semantic=%s merged=%s -> kept=%s (listish=%s)",
        (query or "")[:80],
        len(rows),
        len(sem_hits),
        len(merged),
        len(filtered),
        listish,
    )
    return _build_context_from_hits(filtered), filtered


def _build_prompt(
    context: str,
    transcript: str,
    plan: dict[str, Any],
    feedback: str = "",
) -> str:
    focus_terms = ", ".join(plan.get("important_terms") or plan.get("key_terms") or []) or "(none)"
    fb_block = f"\nReviewer feedback from your previous attempt: {feedback}\n" if feedback else ""
    neg_block = _negation_rules_block(plan)
    return _PROMPT_TEMPLATE.format(
        context=context,
        transcript=transcript,
        focus=focus_terms,
        feedback=fb_block,
        negation_rules=neg_block,
    )


def _empty_context_block() -> str:
    return (
        "No relevant memories found.\n"
        "If the user asks a factual deploy-log question, you MUST set entry_ids to [],\n"
        "say so plainly in summary, and suggest logging a deploy via the Workspace tab."
    )


def _run_llm(prompt: str) -> tuple[str, str, StructuredAnswer | None]:
    """Sync LLM call. Returns (raw, thinking, parsed_structured)."""
    thinking_text = ""
    llm_sa: StructuredAnswer | None = None
    raw = ""
    try:
        response = _chat().invoke(prompt)
        raw = _chunk_text(response)
        cand = extract_json_object(raw)
        if cand:
            thinking_text = _strip_thinking_noise(raw.split(cand, 1)[0]).strip()
        llm_sa = _parse_llm_json(raw)
    except Exception as ex:
        log.warning("LLM skipped: %s", ex)
    return raw, thinking_text, llm_sa


# -------- Graph nodes --------

def plan_node(state: AgentState) -> dict[str, Any]:
    plan = _plan_query(state["messages"])
    return {
        "query": _last_user_query(state["messages"]),
        "plan": plan,
        "retrieval_attempts": 0,
        "generation_attempts": 0,
        "checks": [f"intent={plan['intent']}"],
    }


def meta_answer_node(state: AgentState) -> dict[str, Any]:
    plan = state.get("plan") or {}
    sa = _meta_answer(plan)
    checks = list(state.get("checks") or [])
    checks.append("served meta response (no retrieval)")
    return {
        "answer": sa.summary,
        "structured": sa.model_dump(),
        "thinking": "",
        "hits": [],
        "context": "",
        "doc_grade": {"verdict": "skip", "top_kw": 0.0, "top_id": ""},
        "answer_grade": {"verdict": "ok", "reason": "meta intent"},
        "checks": checks,
        "source_dates": [],
        "relevant_links": [],
    }


def retrieve_node(state: AgentState) -> dict[str, Any]:
    plan = state.get("plan") or _plan_query(state["messages"])
    attempts = int(state.get("retrieval_attempts") or 0)
    if attempts == 0:
        q = plan.get("refined_query", state.get("query", ""))
    else:
        q = _expand_query_with_synonyms(plan)
    ctx, hits = _retrieve(q, plan=plan)
    checks = list(state.get("checks") or [])
    checks.append(f"retrieval#{attempts + 1} kept={len(hits)} q={q[:60]!r}")
    return {
        "context": ctx,
        "hits": [h.model_dump() for h in hits],
        "retrieval_attempts": attempts + 1,
        "checks": checks,
    }


def grade_docs_node(state: AgentState) -> dict[str, Any]:
    plan = state.get("plan") or {}
    raw_hits = state.get("hits") or []
    typed_hits = [RetrievalHit.model_validate(h) for h in raw_hits]
    grade = _grade_documents(typed_hits, plan)
    checks = list(state.get("checks") or [])
    checks.append(f"doc_grade={grade['verdict']} top_kw={grade['top_kw']}")
    return {"doc_grade": grade, "checks": checks}


def rewrite_node(state: AgentState) -> dict[str, Any]:
    plan = dict(state.get("plan") or {})
    plan["_was_rewritten"] = True
    checks = list(state.get("checks") or [])
    checks.append("query rewritten with synonyms")
    return {"plan": plan, "checks": checks}


def generate_node(state: AgentState) -> dict[str, Any]:
    plan = state.get("plan") or {}
    hits: list[dict] = state.get("hits") or []
    focus = plan.get("important_terms")
    fallback_sa = _structured_fallback_from_hits(hits, focus, plan)

    empty_ctx = bool(state.get("empty_context"))
    if empty_ctx:
        context = _empty_context_block()
    else:
        filtered = _hits_respecting_negation(hits, plan)
        typed = [RetrievalHit.model_validate(h) for h in filtered]
        context = (
            _build_context_from_hits(typed)
            if typed
            else (
                _empty_context_block()
                if not hits
                else (
                    "FILTER RESULT:\n"
                    "Every retrieved candidate mentions local `.h5` / `.weights.h5` or `local-loading` inference — "
                    "none satisfy a query asking for paths WITHOUT local `.h5`. "
                    "Return entry_ids: [] and answer Not in these logs.\n"
                )
            )
        )
    transcript = _format_transcript(state["messages"])

    feedback = ""
    attempts = int(state.get("generation_attempts") or 0)
    if attempts >= 1:
        prev_grade = state.get("answer_grade") or {}
        feedback = (
            f"Last attempt failed grading: {prev_grade.get('reason', 'unknown')}. "
            "Commit to one (or two) entry_ids explicitly, ground every fact in those entries, "
            "and put a clear **Yes./No./Not in logs.** in BOTH `headline` and the first sentence of `summary`."
        )

    prompt = _build_prompt(context, transcript, plan, feedback=feedback)
    raw, thinking_text, llm_sa = _run_llm(prompt)

    merged = _finalize_answer(llm_sa, fallback_sa, hits, focus, plan)
    merged = _apply_public_answer(merged, plan)
    answer = merged.summary or merged.headline

    checks = list(state.get("checks") or [])
    checks.append(f"generation#{attempts + 1} entry_ids={merged.entry_ids}")

    return {
        "answer": answer,
        "structured": merged.model_dump(),
        "thinking": thinking_text,
        "generation_attempts": attempts + 1,
        "checks": checks,
        "source_dates": list(merged.work_dates),
        "relevant_links": list(merged.links),
    }


def grade_answer_node(state: AgentState) -> dict[str, Any]:
    plan = state.get("plan") or {}
    structured = StructuredAnswer.model_validate(state.get("structured") or {})
    chosen_ids = list(structured.entry_ids or [])
    hits = state.get("hits") or []
    grade = _grade_answer(plan, structured, chosen_ids, hits)
    checks = list(state.get("checks") or [])
    checks.append(f"answer_grade={grade['verdict']} ({grade.get('reason', '')})")
    return {"answer_grade": grade, "checks": checks}


# -------- Conditional routing --------

def _route_after_plan(state: AgentState) -> str:
    plan = state.get("plan") or {}
    return "meta_answer" if plan.get("intent") in ("meta", "empty") else "retrieve"


def _route_after_grade_docs(state: AgentState) -> str:
    grade = (state.get("doc_grade") or {}).get("verdict", "none")
    attempts = int(state.get("retrieval_attempts") or 0)
    if grade == "good":
        return "generate"
    if attempts < 2 and grade in ("weak", "none"):
        return "rewrite"
    # Out of retries: still generate, but in empty-context mode if we have nothing.
    if grade == "none":
        return "generate_empty"
    return "generate"


def _route_after_grade_answer(state: AgentState) -> str:
    grade = (state.get("answer_grade") or {}).get("verdict", "ok")
    attempts = int(state.get("generation_attempts") or 0)
    if grade == "ok" or attempts >= 2:
        return END
    return "generate"


def generate_empty_node(state: AgentState) -> dict[str, Any]:
    """Wrapper that flips empty_context=True before calling generate."""
    return generate_node({**state, "empty_context": True, "hits": [], "context": _empty_context_block()})


workflow = StateGraph(AgentState)
workflow.add_node("plan", plan_node)
workflow.add_node("meta_answer", meta_answer_node)
workflow.add_node("retrieve", retrieve_node)
workflow.add_node("grade_docs", grade_docs_node)
workflow.add_node("rewrite", rewrite_node)
workflow.add_node("generate", generate_node)
workflow.add_node("generate_empty", generate_empty_node)
workflow.add_node("grade_answer", grade_answer_node)

workflow.set_entry_point("plan")
workflow.add_conditional_edges("plan", _route_after_plan, {"meta_answer": "meta_answer", "retrieve": "retrieve"})
workflow.add_edge("meta_answer", END)
workflow.add_edge("retrieve", "grade_docs")
workflow.add_conditional_edges(
    "grade_docs",
    _route_after_grade_docs,
    {"generate": "generate", "rewrite": "rewrite", "generate_empty": "generate_empty"},
)
workflow.add_edge("rewrite", "retrieve")
workflow.add_edge("generate", "grade_answer")
workflow.add_edge("generate_empty", "grade_answer")
workflow.add_conditional_edges("grade_answer", _route_after_grade_answer, {"generate": "generate", END: END})

edith_app = workflow.compile()


def chat_edith(messages: list[dict]) -> dict[str, Any]:
    result = edith_app.invoke(
        {
            "messages": messages,
            "query": "",
            "plan": {},
            "context": "",
            "hits": [],
            "doc_grade": {},
            "retrieval_attempts": 0,
            "generation_attempts": 0,
            "empty_context": False,
            "answer": "",
            "structured": {},
            "thinking": "",
            "answer_grade": {},
            "checks": [],
            "source_dates": [],
            "relevant_links": [],
        }
    )
    return {
        "answer": result.get("answer", ""),
        "structured": result.get("structured") or StructuredAnswer().model_dump(),
        "thinking": result.get("thinking", ""),
        "checks": result.get("checks", []),
        "source_dates": result.get("source_dates", []),
        "relevant_links": result.get("relevant_links", []),
    }


def ask_edith(query: str) -> dict[str, Any]:
    return chat_edith([{"role": "user", "content": query}])


async def _stream_one_generation(
    context: str,
    transcript: str,
    plan: dict[str, Any],
    feedback: str,
) -> AsyncIterator[dict]:
    """Stream a single LLM generation. Yields thinking deltas + a 'done' event.

    The 'done' event payload: {'type': 'done', 'thinking': str, 'json_text': str, 'full_text': str}.
    """
    prompt = _build_prompt(context, transcript, plan, feedback=feedback)
    full_text = ""
    thinking_buffer = ""
    json_started = False
    json_buffer = ""
    composing_emitted = False

    try:
        async for chunk in _chat().astream(prompt):
            token = _chunk_text(chunk)
            if not token:
                continue
            full_text += token

            if not json_started:
                idx = token.find("{")
                if idx == -1:
                    thinking_buffer += token
                    cleaned = _strip_thinking_noise(token)
                    if cleaned:
                        yield {"type": "thinking", "delta": cleaned}
                else:
                    before = token[:idx]
                    if before:
                        thinking_buffer += before
                        cleaned = _strip_thinking_noise(before)
                        if cleaned:
                            yield {"type": "thinking", "delta": cleaned}
                    json_started = True
                    json_buffer += token[idx:]
                    if not composing_emitted:
                        yield {"type": "status", "text": "Composing answer…"}
                        composing_emitted = True
            else:
                json_buffer += token
    except Exception as ex:
        log.warning("LLM stream failed: %s", ex)

    clean_thinking = _strip_thinking_noise(thinking_buffer).strip()
    if not clean_thinking and not json_started:
        clean_thinking = _strip_thinking_noise(full_text).strip()

    yield {
        "type": "done",
        "thinking": clean_thinking,
        "json_text": json_buffer,
        "full_text": full_text,
    }


async def stream_chat_edith(messages: list[dict]) -> AsyncIterator[dict]:
    """Yield SSE-shaped events for the streaming chat endpoint.

    Mirrors the LangGraph self-correcting flow with rich status events.
    """
    checks: list[str] = []

    yield {"type": "status", "text": "Reading question…"}
    plan = _plan_query(messages)
    checks.append(f"intent={plan['intent']}")

    # Meta / empty intents: skip retrieval entirely.
    if plan["intent"] in ("meta", "empty"):
        sa = _meta_answer(plan)
        checks.append("served meta response (no retrieval)")
        yield {
            "type": "final",
            "answer": sa.summary,
            "summary": sa.summary,
            "thinking": "",
            "structured": sa.model_dump(),
            "checks": checks,
            "source_dates": [],
            "relevant_links": [],
        }
        return

    # --- Retrieval loop (up to 2 attempts) ---
    transcript = _format_transcript(messages)
    hits: list[RetrievalHit] = []
    ctx = ""
    doc_verdict = "none"

    for attempt in range(2):
        if attempt == 0:
            yield {"type": "status", "text": "Searching memory…"}
            q = plan["refined_query"]
        else:
            yield {"type": "status", "text": "Reframing query and retrying…"}
            q = _expand_query_with_synonyms(plan)
            checks.append("query rewritten with synonyms")

        ctx, hits = _retrieve(q, plan=plan)
        checks.append(f"retrieval#{attempt + 1} kept={len(hits)}")
        yield {
            "type": "status",
            "text": f"Pulled {len(hits)} relevant log{'s' if len(hits) != 1 else ''}.",
        }

        yield {"type": "status", "text": "Grading relevance…"}
        grade = _grade_documents(hits, plan)
        doc_verdict = grade["verdict"]
        checks.append(f"doc_grade={doc_verdict} top_kw={grade['top_kw']}")
        if doc_verdict == "good":
            break
        if attempt == 1:
            break  # out of retries

    empty_ctx = doc_verdict == "none" and not hits
    if empty_ctx:
        ctx = _empty_context_block()
        checks.append("empty-context mode")

    hits_dicts = [h.model_dump() for h in hits]
    fallback_sa = _structured_fallback_from_hits(hits_dicts, plan.get("important_terms"), plan)

    # --- Generation loop (up to 2 attempts) ---
    feedback = ""
    final_sa: StructuredAnswer = fallback_sa
    final_thinking = ""

    for gen_attempt in range(2):
        if gen_attempt == 0:
            yield {"type": "status", "text": "Thinking aloud…"}
        else:
            yield {"type": "status", "text": "Refining response…"}
            # Reset the live thinking panel so the second pass streams fresh.
            yield {"type": "thinking_reset"}

        filtered_ctx = _hits_respecting_negation(hits_dicts, plan)
        typed_ctx = [RetrievalHit.model_validate(h) for h in filtered_ctx]
        if empty_ctx:
            ctx = _empty_context_block()
        elif typed_ctx:
            ctx = _build_context_from_hits(typed_ctx)
        elif hits_dicts:
            ctx = (
                "FILTER RESULT:\n"
                "Every retrieved candidate mentions local `.h5` / `.weights.h5` or `local-loading` inference — "
                "none satisfy a query asking for paths WITHOUT local `.h5`. "
                "Return entry_ids: [] and answer Not in these logs.\n"
            )
        else:
            ctx = _empty_context_block()

        thinking_buf = ""
        json_text = ""
        async for ev in _stream_one_generation(ctx, transcript, plan, feedback):
            if ev["type"] == "done":
                thinking_buf = ev["thinking"]
                json_text = ev["json_text"] or ev["full_text"]
            else:
                yield ev

        llm_sa = _parse_llm_json(json_text)
        merged_sa = _finalize_answer(
            llm_sa, fallback_sa, hits_dicts, plan.get("important_terms"), plan
        )
        final_sa = merged_sa
        final_thinking = thinking_buf
        checks.append(f"generation#{gen_attempt + 1} entry_ids={merged_sa.entry_ids}")

        answer_grade = _grade_answer(plan, merged_sa, list(merged_sa.entry_ids or []), hits_dicts)
        checks.append(f"answer_grade={answer_grade['verdict']} ({answer_grade.get('reason', '')})")
        yield {
            "type": "status",
            "text": (
                "Sanity-checking the answer…"
                if gen_attempt == 0
                else "Final pass complete."
            ),
        }

        if answer_grade["verdict"] == "ok":
            break
        feedback = (
            f"Last attempt failed grading: {answer_grade.get('reason', 'unknown')}. "
            "Commit to one (or two) entry_ids explicitly, ground every fact in those entries, "
            "and put a clear **Yes./No./Not in logs.** in BOTH `headline` and the first sentence of `summary`."
        )

    final_sa = _apply_public_answer(final_sa, plan)

    yield {
        "type": "final",
        "answer": final_sa.summary or final_sa.headline,
        "summary": final_sa.summary,
        "thinking": final_thinking,
        "structured": final_sa.model_dump(),
        "checks": checks,
        "source_dates": list(final_sa.work_dates),
        "relevant_links": list(final_sa.links),
    }


_PARSE_KEYS = (
    "cluster",
    "namespace",
    "deployed",
    "work_date",
    "ml_models",
    "branch",
    "repos",
    "links",
    "tags",
    "python_version",
    "tensorflow_version",
    "summary",
)


def _parse_filled(val: Any) -> bool:
    if val is None:
        return False
    if isinstance(val, list):
        return any(str(x).strip() for x in val)
    return bool(str(val).strip())


def parse_deploy_text(text: str) -> ParseLogResponse:
    """Turn informal deploy notes into form fields. Does not save."""
    raw = (text or "").strip()
    if len(raw) < 8:
        raise ValueError("Paste a bit more detail (namespace, models, status…).")

    prompt = (
        "Extract a TF Serving / model-deploy log from informal notes.\n"
        f"Today's date is {date.today().isoformat()}. "
        "For dates like '29 Sep' with no year, use this year.\n"
        "Return ONE JSON object (no markdown fence) with EXACTLY these keys. "
        "Use null or [] when unknown. Never invent NFS paths, image tags, people, or commits.\n"
        '- "cluster": environment display name (e.g. "Manappuram Staging") or null\n'
        '- "namespace": Kubernetes namespace or null\n'
        '- "deployed": "not_deployed" | "sent_for_deployment" | "deployed" | null\n'
        '- "work_date": YYYY-MM-DD or null\n'
        '- "ml_models": string[] of model names only (e.g. old_people_classifier)\n'
        '- "branch": git branch or null\n'
        '- "repos": string[] of repo names\n'
        '- "links": URL string[]\n'
        '- "tags": short tags[]\n'
        '- "python_version": string or null\n'
        '- "tensorflow_version": string or null\n'
        '- "summary": leftover notes — who handed off which model and when, NFS paths, '
        "image tag, commit SHAs. No secrets. Do not repeat fields that already have keys.\n\n"
        f"NOTES:\n{raw}\n"
    )

    try:
        response = _chat().invoke(prompt)
        blob = _chunk_text(response)
    except Exception as ex:
        log.warning("Parse LLM failed: %s", ex)
        raise RuntimeError(f"Could not parse notes: {ex}") from ex

    cand = extract_json_object(blob) or ""
    data: dict[str, Any] = {}
    if cand:
        try:
            parsed = json.loads(cand)
            if isinstance(parsed, dict):
                data = parsed
        except Exception:
            data = {}
    if not data:
        raise ValueError("Could not read structured fields from those notes. Try shorter, clearer sentences.")

    def _str(key: str) -> str | None:
        v = data.get(key)
        if v is None:
            return None
        s = str(v).strip()
        return s or None

    def _list(key: str) -> list[str]:
        v = data.get(key)
        if v is None:
            return []
        if isinstance(v, list):
            return [str(x).strip() for x in v if str(x).strip()]
        return [x.strip() for x in str(v).split(",") if x.strip()]

    wd = _str("work_date")
    if wd:
        try:
            date.fromisoformat(wd[:10])
            wd = wd[:10]
        except ValueError:
            wd = None

    out = ParseLogResponse(
        cluster=_str("cluster"),
        namespace=_str("namespace"),
        deployed=normalize_deploy_status(_str("deployed")) or None,
        work_date=wd,
        ml_models=_list("ml_models"),
        branch=_str("branch"),
        repos=_list("repos"),
        links=_list("links"),
        tags=_list("tags"),
        python_version=_str("python_version"),
        tensorflow_version=_str("tensorflow_version"),
        summary=(_str("summary") or ""),
    )
    dumped = out.model_dump()
    filled = [k for k in _PARSE_KEYS if _parse_filled(dumped.get(k))]
    unfilled = [k for k in _PARSE_KEYS if k not in filled]
    out.filled = filled
    out.unfilled = unfilled
    return out
