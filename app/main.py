"""Matchmaker API: parse a JD, score up to 10 resumes (streamed), generate interview questions."""
import asyncio
import hmac
import json
import logging
import os
from pathlib import Path
from typing import Annotated

from fastapi import Depends, FastAPI, File, Form, Header, HTTPException, UploadFile
from fastapi.responses import StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, StringConstraints, ValidationError

from . import pipeline
from .extract import ExtractError, extract_text
from .schemas import JD

log = logging.getLogger("matchmaker")
logging.basicConfig(level=logging.INFO)

MAX_FILES = 10
MAX_BYTES = 5 * 1024 * 1024
ALLOWED = {".pdf", ".docx"}
JD_ALLOWED = {".pdf", ".docx", ".txt"}

# Comma-separated access codes, e.g. ACCESS_CODES=hr-anita,hr-ravi (one per person, easy to revoke).
CODES = [c.strip() for c in os.getenv("ACCESS_CODES", "").split(",") if c.strip()]
if not CODES:
    log.warning("ACCESS_CODES is not set: the API is open to anyone who has the URL.")

app = FastAPI(title="JD to Resume Matchmaker")


def require_code(x_access_code: str = Header(default="")):
    if not CODES:
        return
    if not any(hmac.compare_digest(x_access_code.encode(), c.encode()) for c in CODES):
        raise HTTPException(401, "Invalid access code.")


def sse(event: str, data: dict) -> str:
    return f"event: {event}\ndata: {json.dumps(data)}\n\n"


async def read_jd(jd: str, jd_file: UploadFile | None) -> str:
    """JD from an uploaded document (wins) or pasted text."""
    if jd_file is not None and jd_file.filename:
        if Path(jd_file.filename).suffix.lower() not in JD_ALLOWED:
            raise HTTPException(400, "Job description file must be PDF, DOCX or TXT.")
        data = await jd_file.read(MAX_BYTES + 1)
        if len(data) > MAX_BYTES:
            raise HTTPException(400, "Job description file is larger than 5 MB.")
        try:
            jd = extract_text(jd_file.filename, data)
        except ExtractError as e:
            raise HTTPException(400, f"Job description file: {e}")
    jd = jd.strip()
    if not 50 <= len(jd) <= 20_000:
        raise HTTPException(400, "Job description must be between 50 and 20,000 characters.")
    return jd


@app.get("/health")
def health():
    return {"ok": True}


@app.get("/api/check", dependencies=[Depends(require_code)])
def check():
    return {"ok": True, "gated": bool(CODES)}


@app.post("/api/parse-jd", dependencies=[Depends(require_code)])
async def api_parse_jd(jd: str = Form(""), jd_file: UploadFile | None = File(None)):
    text = await read_jd(jd, jd_file)
    try:
        job = pipeline.normalize_jd(await pipeline.parse_jd(text))
    except Exception as e:
        log.error("jd parse failed: %s", type(e).__name__)
        raise HTTPException(502, "Could not analyze the job description. Please try again.")
    return job.model_dump()


@app.post("/api/analyze", dependencies=[Depends(require_code)])
async def analyze(
    files: list[UploadFile] = File(...),
    jd: str = Form(""),
    jd_file: UploadFile | None = File(None),
    jd_json: str = Form(""),
):
    # Either the recruiter-reviewed requirements (jd_json) or a raw JD (text / document).
    preset: JD | None = None
    jd_text = ""
    if jd_json.strip():
        try:
            preset = pipeline.normalize_jd(JD.model_validate_json(jd_json))
        except ValidationError:
            raise HTTPException(400, "Invalid job requirements.")
    else:
        jd_text = await read_jd(jd, jd_file)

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
            job = preset or pipeline.normalize_jd(await pipeline.parse_jd(jd_text))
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


Short = Annotated[str, StringConstraints(max_length=300)]


class QuestionsReq(BaseModel):
    role: Short = ""
    skills: list[Short] = Field(default=[], max_length=40)
    strengths: list[Short] = Field(default=[], max_length=10)
    gaps: list[Short] = Field(default=[], max_length=10)
    missing_skills: list[Short] = Field(default=[], max_length=30)
    must_have: list[Short] = Field(default=[], max_length=30)


@app.post("/api/questions", dependencies=[Depends(require_code)])
async def questions(req: QuestionsReq):
    try:
        q = await pipeline.generate_questions(req.model_dump())
    except Exception as e:
        log.error("questions failed: %s", type(e).__name__)
        raise HTTPException(502, "Could not generate questions. Please try again.")
    return q.model_dump()


# Frontend lives in ./static and is served at "/".
STATIC = Path(__file__).resolve().parent.parent / "static"
if STATIC.exists():
    app.mount("/", StaticFiles(directory=STATIC, html=True), name="static")
