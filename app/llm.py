import asyncio
import json
import logging
import os
from typing import TypeVar

from dotenv import load_dotenv
from groq import APIConnectionError, AsyncGroq, RateLimitError
from pydantic import BaseModel, ValidationError

load_dotenv()
log = logging.getLogger("matchmaker")

MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-120b")
_api_key = os.getenv("GROQ_API_KEY")
if not _api_key:
    raise RuntimeError("GROQ_API_KEY is not set")

client = AsyncGroq(api_key=_api_key)
# Caps parallel LLM calls so 10 resumes don't blow through rate limits.
_sem = asyncio.Semaphore(int(os.getenv("LLM_CONCURRENCY", "3")))

T = TypeVar("T", bound=BaseModel)


async def call_json(system: str, user: str, model_cls: type[T], max_attempts: int = 4) -> T:
    """Call the LLM and return a validated pydantic object.

    Retries on rate limits / connection errors (exponential backoff) and on invalid
    JSON or schema violations (feeds the validation error back to the model).
    """
    schema = json.dumps(model_cls.model_json_schema())
    messages = [
        {
            "role": "system",
            "content": (
                f"{system}\n\nReturn ONLY one JSON object matching this JSON Schema. "
                f"Fill it with real values; never return the schema itself.\n{schema}"
            ),
        },
        {"role": "user", "content": user},
    ]

    for attempt in range(1, max_attempts + 1):
        try:
            async with _sem:
                resp = await client.chat.completions.create(
                    model=MODEL,
                    messages=messages,
                    response_format={"type": "json_object"},
                    temperature=0,
                )
            content = resp.choices[0].message.content or ""
            try:
                return model_cls.model_validate_json(content)
            except ValidationError as e:
                if attempt == max_attempts:
                    raise
                log.warning("invalid model output (attempt %d), retrying", attempt)
                messages = messages + [
                    {"role": "assistant", "content": content},
                    {
                        "role": "user",
                        "content": f"That JSON was invalid: {str(e)[:600]}\nReturn corrected JSON only.",
                    },
                ]
        except (RateLimitError, APIConnectionError) as e:
            if attempt == max_attempts:
                raise
            delay = 2**attempt
            log.warning("%s, retrying in %ss", type(e).__name__, delay)
            await asyncio.sleep(delay)

    raise RuntimeError("unreachable")
