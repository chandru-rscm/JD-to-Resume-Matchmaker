"""Offline smoke test: the LLM is mocked, so no API key or credits are needed.

Run:  uv run pytest -q
"""
import os
from io import BytesIO

os.environ.setdefault("GROQ_API_KEY", "test-key")

from docx import Document
from fastapi.testclient import TestClient

from app import llm
from app.main import app
from app.schemas import JD, Comparison, Resume, Score, SkillMatch

client = TestClient(app)


async def fake_call_json(system, user, model_cls, max_attempts=4):
    if model_cls is JD:
        return JD(role="SDE Intern", req_skills=["Python", "Algorithms"], preferred_skills=["AWS"])
    if model_cls is Resume:
        return Resume(name="Test Person", skills=["Python"])
    if model_cls is Score:
        n = len(user) % 40
        return Score(
            skills_score=50 + n,
            experience_score=60,
            education_score=100,
            skill_matches=[SkillMatch(skill="Python", level="strong", evidence="built X")],
            strengths=["Python"],
            gaps=["AWS"],
            verdict="ok",
        )
    return Comparison(summary="s", why_top_ranked_first="w", key_differences=["d"])


def make_docx(text: str) -> bytes:
    buf = BytesIO()
    doc = Document()
    doc.add_paragraph(text)
    doc.save(buf)
    return buf.getvalue()


JD_TEXT = "We are hiring a software engineering intern with Python and algorithms skills. " * 2
DOCX_MIME = "application/vnd.openxmlformats-officedocument.wordprocessingml.document"


def test_full_flow(monkeypatch):
    monkeypatch.setattr(llm, "call_json", fake_call_json)
    files = [
        ("files", ("a.docx", make_docx("Alice Python developer with projects. " * 5), DOCX_MIME)),
        ("files", ("b.docx", make_docx("Bob builds data pipelines in Python. " * 8), DOCX_MIME)),
    ]
    r = client.post("/api/analyze", data={"jd": JD_TEXT}, files=files)
    assert r.status_code == 200
    body = r.text
    assert "event: jd" in body
    assert body.count("event: candidate") == 2
    assert "event: comparison" in body
    assert "event: done" in body


def test_bad_resume_does_not_kill_batch(monkeypatch):
    monkeypatch.setattr(llm, "call_json", fake_call_json)
    files = [
        ("files", ("ok.docx", make_docx("Alice Python developer with projects. " * 5), DOCX_MIME)),
        ("files", ("bad.pdf", b"not a real pdf", "application/pdf")),
    ]
    r = client.post("/api/analyze", data={"jd": JD_TEXT}, files=files)
    assert r.status_code == 200
    assert '"status": "error"' in r.text
    assert '"status": "ok"' in r.text


def test_rejects_wrong_type():
    files = [("files", ("x.txt", b"hello", "text/plain"))]
    assert client.post("/api/analyze", data={"jd": JD_TEXT}, files=files).status_code == 400


def test_rejects_too_many():
    files = [("files", (f"{i}.docx", make_docx("x" * 80), DOCX_MIME)) for i in range(11)]
    assert client.post("/api/analyze", data={"jd": JD_TEXT}, files=files).status_code == 400


def test_rejects_short_jd():
    files = [("files", ("a.docx", make_docx("x" * 80), DOCX_MIME))]
    assert client.post("/api/analyze", data={"jd": "too short"}, files=files).status_code == 400
