import json

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import StreamingResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

from agent import ask_edith, chat_edith, parse_deploy_text, stream_chat_edith
from helpers import log
from models import (
    ChatRequest,
    DeleteLogResponse,
    ParseLogRequest,
    ParseLogResponse,
    QueryResponse,
    SaveLogResponse,
    StructuredAnswer,
    WorkUpdate,
)
from pipeline import delete_memory_entry, get_memory_entry, list_memory_entries, match_stack, save_to_memory

app = FastAPI(title="EDITH TF Serving Deployment Log")

app.mount("/static", StaticFiles(directory="static"), name="static")
templates = Jinja2Templates(directory="templates")


@app.get("/")
async def home(request: Request):
    return templates.TemplateResponse(request, "index.html")


@app.post("/api/log", response_model=SaveLogResponse)
async def log_update(update: WorkUpdate):
    try:
        entry_id = save_to_memory(update)
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e)) from e
    except RuntimeError as e:
        raise HTTPException(status_code=503, detail=str(e)) from e
    return SaveLogResponse(entry_id=entry_id)


@app.get("/api/entries")
async def entries(limit: int = 40):
    return list_memory_entries(limit=limit)


@app.get("/api/match")
async def match_stack_logs(
    python: str | None = None,
    tensorflow: str | None = None,
    ns: str | None = None,
    model: str | None = None,
    limit: int = 80,
):
    return match_stack(
        python,
        tensorflow,
        limit=min(limit, 200),
        namespace=ns,
        model=model,
    )


@app.get("/api/entry/{entry_id}")
async def entry(entry_id: str):
    try:
        return get_memory_entry(entry_id)
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e)) from e


@app.delete("/api/entry/{entry_id}", response_model=DeleteLogResponse)
async def delete_entry(entry_id: str):
    try:
        eid = delete_memory_entry(entry_id)
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e)) from e
    return DeleteLogResponse(entry_id=eid)


@app.post("/api/parse", response_model=ParseLogResponse)
async def parse_log_notes(body: ParseLogRequest):
    log.info("Parse notes: %s", (body.text or "")[:120])
    try:
        return parse_deploy_text(body.text)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e
    except RuntimeError as e:
        raise HTTPException(status_code=503, detail=str(e)) from e


@app.post("/api/chat", response_model=QueryResponse)
async def chat(body: ChatRequest):
    msgs = [m.model_dump() for m in body.messages]
    log.info("Chat: %d turns", len(msgs))
    try:
        out = chat_edith(msgs)
    except RuntimeError as e:
        raise HTTPException(status_code=503, detail=str(e)) from e
    structured = StructuredAnswer.model_validate(out["structured"])
    return QueryResponse(
        answer=out["answer"],
        structured=structured,
        thinking=out.get("thinking", ""),
        checks=out.get("checks", []),
        source_dates=out["source_dates"],
        relevant_links=out["relevant_links"],
    )


@app.post("/api/chat/stream")
async def chat_stream(body: ChatRequest):
    msgs = [m.model_dump() for m in body.messages]
    log.info("Chat stream: %d turns", len(msgs))

    async def event_gen():
        try:
            async for ev in stream_chat_edith(msgs):
                yield f"data: {json.dumps(ev, ensure_ascii=False)}\n\n"
        except Exception as ex:
            log.exception("stream failed")
            yield f"data: {json.dumps({'type': 'error', 'message': str(ex)})}\n\n"

    return StreamingResponse(
        event_gen(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache, no-transform",
            "X-Accel-Buffering": "no",
            "Connection": "keep-alive",
        },
    )


@app.get("/api/query", response_model=QueryResponse)
async def query_memory(q: str):
    log.info("Query: %s", q[:120])
    try:
        out = ask_edith(q)
    except RuntimeError as e:
        raise HTTPException(status_code=503, detail=str(e)) from e
    structured = StructuredAnswer.model_validate(out["structured"])
    return QueryResponse(
        answer=out["answer"],
        structured=structured,
        thinking=out.get("thinking", ""),
        checks=out.get("checks", []),
        source_dates=out["source_dates"],
        relevant_links=out["relevant_links"],
    )


if __name__ == "__main__":
    import uvicorn

    log.info("Waking up EDITH...")
    uvicorn.run("app:app", host="0.0.0.0", port=8000, reload=True)
