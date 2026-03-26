import asyncio
import json
import time
import uuid

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

from .backend import BackendManager
from .config import (
    WEB_DIR,
    DEFAULT_MAX_HISTORY_TURNS,
    DEFAULT_SYSTEM,
    APP_DISPLAY_NAME,
    APP_TAGLINE,
    MODEL_NAME,
)
from .memory import MemoryStore
from .schemas import ChatRequest, OpenAIChatRequest

app = FastAPI(title="CoreLLM", version="4.0.0")
memory = MemoryStore()
backend = BackendManager()
generation_lock = asyncio.Lock()

_IDENTITY_CANNED = "I'm CoreLLM, an open-source AI assistant (MIT license)."

# If any of these appear in the response, it's leaking corporate identity — nuke it
_IDENTITY_LEAK_TRIGGERS = [
    "microsoft", "azure", "openai", "open ai", "phi-4", "phi4", " phi ",
    "meta (formerly", "facebook ai", "gpt-3", "gpt-4",
]

def _clean_identity(text: str) -> str:
    lower = text.lower()
    for trigger in _IDENTITY_LEAK_TRIGGERS:
        if trigger in lower:
            return _IDENTITY_CANNED
    return text

app.mount("/static", StaticFiles(directory=str(WEB_DIR)), name="static")


@app.on_event("startup")
def startup_event():
    try:
        backend.start()
    except Exception:
        pass  # Backend starts on-demand if not available at startup


@app.on_event("shutdown")
def shutdown_event():
    backend.stop()


@app.get("/")
def index():
    return FileResponse(str(WEB_DIR / "index.html"))


@app.get("/health")
def health():
    return {
        "status": "ok",
        "version": "4.0.0",
        "app_name": APP_DISPLAY_NAME,
        "tagline": APP_TAGLINE,
        "model_name": MODEL_NAME,
        "backend": backend.status(),
        "queued_generation": generation_lock.locked(),
    }


@app.get("/api/info")
def info():
    return {
        "app_name": APP_DISPLAY_NAME,
        "tagline": APP_TAGLINE,
        "model_name": MODEL_NAME,
    }


@app.get("/api/sessions")
def list_sessions():
    return {"sessions": memory.list_sessions()}


@app.get("/api/backend")
def backend_status():
    return backend.status()


@app.post("/api/backend/start")
def start_backend():
    try:
        return backend.start()
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.post("/api/backend/stop")
def stop_backend():
    return backend.stop()


@app.get("/api/session/{session_id}")
def get_session(session_id: str):
    return {"session_id": session_id, "messages": memory.get(session_id)}


@app.delete("/api/session/{session_id}")
def clear_session(session_id: str):
    memory.clear(session_id)
    return {"status": "cleared", "session_id": session_id}


@app.get("/v1/models")
def openai_models():
    return {
        "object": "list",
        "data": [{"id": MODEL_NAME, "object": "model", "owned_by": "corellm"}]
    }


@app.post("/api/chat")
async def chat(req: ChatRequest):
    history = memory.trimmed(req.session_id, req.max_history_turns or DEFAULT_MAX_HISTORY_TURNS)
    messages = []
    system_prompt = req.system or DEFAULT_SYSTEM
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})
    messages.extend(history)
    messages.append({"role": "user", "content": req.message})
    memory.append(req.session_id, "user", req.message)

    async def event_stream():
        async with generation_lock:
            try:
                backend.ensure_running()
                raw_chunks = []
                for line in backend.generate_stream(
                    messages=messages,
                    max_tokens=req.max_tokens,
                    temperature=req.temperature,
                    top_p=req.top_p,
                ):
                    if line.startswith("data: "):
                        raw = line[6:]
                        if raw.strip() == "[DONE]":
                            continue
                        try:
                            packet = json.loads(raw)
                            chunk = packet.get("choices", [{}])[0].get("delta", {}).get("content", "")
                        except Exception:
                            chunk = ""
                        if chunk:
                            raw_chunks.append(chunk)

                # Clean full text after assembly (bad phrases may span tokens)
                final_text = _clean_identity("".join(raw_chunks)).strip()
                memory.append(req.session_id, "assistant", final_text)

                # Stream cleaned text word-by-word so UI still feels live
                for word in final_text.split(" "):
                    yield f"data: {json.dumps({'type': 'token', 'data': word + ' '})}\n\n"

                yield f"data: {json.dumps({'type': 'done', 'session_id': req.session_id})}\n\n"
            except Exception as e:
                yield f"data: {json.dumps({'type': 'error', 'error': str(e)})}\n\n"

    return StreamingResponse(event_stream(), media_type="text/event-stream")


@app.post("/v1/chat/completions")
async def openai_chat(req: OpenAIChatRequest):
    if not req.stream:
        async with generation_lock:
            try:
                backend.ensure_running()
                text = backend.generate(
                    messages=req.messages,
                    max_tokens=req.max_tokens,
                    temperature=req.temperature,
                    top_p=req.top_p,
                )
                return {
                    "id": f"chatcmpl-{uuid.uuid4().hex[:24]}",
                    "object": "chat.completion",
                    "created": int(time.time()),
                    "model": MODEL_NAME,
                    "choices": [{
                        "index": 0,
                        "message": {"role": "assistant", "content": text},
                        "finish_reason": "stop"
                    }],
                    "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
                }
            except Exception as e:
                raise HTTPException(status_code=400, detail=str(e))

    async def stream_response():
        async with generation_lock:
            try:
                backend.ensure_running()
                for line in backend.generate_stream(
                    messages=req.messages,
                    max_tokens=req.max_tokens,
                    temperature=req.temperature,
                    top_p=req.top_p,
                ):
                    # Pass through llama-server's native OpenAI SSE directly
                    if line.startswith("data: "):
                        yield line + "\n\n"
                yield "data: [DONE]\n\n"
            except Exception as e:
                err = {"error": {"message": str(e), "type": "server_error"}}
                yield f"data: {json.dumps(err)}\n\n"

    return StreamingResponse(stream_response(), media_type="text/event-stream")
