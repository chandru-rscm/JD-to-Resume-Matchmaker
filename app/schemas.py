from typing import Literal

from pydantic import BaseModel, Field, model_validator


class Lenient(BaseModel):
    """Drops null values so field defaults apply (LLMs love returning null for lists)."""

    @model_validator(mode="before")
    @classmethod
    def drop_nulls(cls, data):
        if isinstance(data, dict):
            return {k: v for k, v in data.items() if v is not None}
        return data


class JD(Lenient):
    role: str = ""
    req_skills: list[str] = []
    preferred_skills: list[str] = []
    min_exp: float | None = None
    education_requirements: list[str] = []
    responsibilities: list[str] = []
    must_have: list[str] = []  # knockout skills, set by the recruiter (never by the LLM)


class Experience(Lenient):
    company: str | None = None
    role: str | None = None
    duration: str | None = None
    description: str | None = None
    skills_used: list[str] = []


class Resume(Lenient):
    name: str | None = None
    email: str | None = None
    phone: str | None = None
    total_exp_years: float | None = None
    skills: list[str] = []
    experiences: list[Experience] = []
    education: list[str] = []
    projects: list[str] = []
    certifications: list[str] = []


class SkillMatch(Lenient):
    skill: str
    level: Literal["strong", "partial", "none"]
    evidence: str = ""


class Score(Lenient):
    skills_score: float = Field(ge=0, le=100)
    experience_score: float = Field(ge=0, le=100)
    education_score: float = Field(ge=0, le=100)
    skill_matches: list[SkillMatch] = []
    experience_met: bool | None = None
    strengths: list[str] = []
    gaps: list[str] = []
    verdict: str = ""


class Comparison(Lenient):
    summary: str = ""
    why_top_ranked_first: str = ""
    key_differences: list[str] = []


class Question(Lenient):
    question: str
    why: str = ""


class Questions(Lenient):
    questions: list[Question] = []
