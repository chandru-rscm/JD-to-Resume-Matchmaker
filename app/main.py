"""Upload a JD plus up to 10 resumes; stream back per-candidate scores and a comparison (SSE)."""
import asyncio
import json
import logging
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import StreamingResponse
from fastapi.staticfiles import StaticFiles

from . import pipeline

log = logging.getLogger("matchmaker")
logging.basicConfig(level=logging.INFO)

MAX_FILES = 10
MAX_BYTES = 5 * 1024 * 1024
ALLOWED = {".pdf", ".docx"}

app = FastAPI(title="JD to Resume Matchmaker")


def sse(event: str, data: dict) -> str:
    return f"event: {event}\ndata: {json.dumps(data)}\n\n"


@app.get("/health")
def health():
    return {"ok": True}


@app.post("/api/analyze")
async def analyze(jd: str = Form(...), files: list[UploadFile] = File(...)):
    jd = jd.strip()
    if not 50 <= len(jd) <= 20_000:
        raise HTTPException(400, "Job description must be between 50 and 20,000 characters.")
    if not 1 <= len(files) <= MAX_FILES:
        raise HTTPException(400, f"Upload between 1 and {MAX_FILES} resumes.")

    # Read everything up front (in memory only; nothing is written to disk).
    uploads: list[tuple[str, bytes]] = []
    for f in files:
        name = f.filename or "resume"
        if Path(name).suffix.lower() not in ALLOWED:
            raise HTTPException(400, f"{name}: only PDF and DOCX files are supported.")
        data = await f.read(MAX_BYTES + 1)
        if len(data) > MAX_BYTES:
            raise HTTPException(400, f"{name}: file is larger than 5 MB.")
        uploads.append((name, data))

    async def stream():
        tasks: list[asyncio.Task] = []
        try:
            job = await pipeline.parse_jd(jd)
            yield sse("jd", job.model_dump())

            tasks = [
                asyncio.create_task(pipeline.safe_analyze(i, name, data, job))
                for i, (name, data) in enumerate(uploads)
            ]
            results = []
            for fut in asyncio.as_completed(tasks):
                r = await fut
                results.append(r)
                yield sse("candidate", r)

            ok = [r for r in results if r["status"] == "ok"]
            if len(ok) >= 2:
                try:
                    comparison = await pipeline.compare(job, ok)
                    yield sse("comparison", comparison.model_dump())
                except Exception as e:
                    log.error("comparison failed: %s", type(e).__name__)
            yield sse("done", {"analyzed": len(ok), "failed": len(results) - len(ok)})
        except Exception as e:
            log.error("analysis failed: %s", type(e).__name__)
            yield sse("error", {"message": "Analysis failed. Please try again."})
        finally:
            for t in tasks:
                if not t.done():
                    t.cancel()

    return StreamingResponse(
        stream(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


# Frontend (added in the next step) lives in ./static and is served at "/".
STATIC = Path(__file__).resolve().parent.parent / "static"
if STATIC.exists():
    app.mount("/", StaticFiles(directory=STATIC, html=True), name="static")
