"""
openai_client.py — Async OpenAI client for legal answer generation.
Enforces structured JSON output with citation grounding.
"""
import json
import logging
import shutil
import subprocess
from typing import Any

from openai import AsyncOpenAI

from backend.config import settings
from backend.models import LegalChunk
from backend.llm.prompt_builder import (
    SYSTEM_PROMPT,
    build_query_prompt,
    build_insufficient_context_response,
)

log = logging.getLogger(__name__)

_client: AsyncOpenAI | None = None


def get_local_model_suggestions() -> list[str]:
    return settings.suggested_local_models


def _ollama_available() -> bool:
    return shutil.which("ollama") is not None


def _run_ollama_query(prompt: str) -> str:
    try:
        command = [
            "ollama",
            "query",
            settings.local_llm_model,
            prompt,
        ]
        proc = subprocess.run(
            command,
            capture_output=True,
            text=True,
            timeout=120,
        )
        if proc.returncode != 0:
            raise RuntimeError(proc.stderr.strip() or "Ollama query failed")
        return proc.stdout.strip()
    except Exception as e:
        raise RuntimeError(f"Ollama local model failed: {e}")


def generate_mock_legal_answer(query: str, chunks: list[LegalChunk]) -> dict[str, Any]:
    """Generate a concise legal response directly from the top retrieved chunk."""
    if not chunks:
        return build_insufficient_context_response(query)

    top_chunk = chunks[0]
    act_title = top_chunk.act_title
    sec_num = top_chunk.section_number
    sec_head = top_chunk.section_heading
    body_text = top_chunk.text or ""

    # Shorten answer if necessary
    preview = body_text.replace("\n", " ").strip()
    if len(preview) > 420:
        preview = preview[:420].rsplit(" ", 1)[0] + "..."

    answer = (
        f"According to Section {sec_num} of the {act_title} ({sec_head}), the law provides: {preview}"
    )

    section = f"Section {sec_num}" if sec_num else sec_head
    reference = f"{act_title} ({top_chunk.act_id})"

    return {
        "answer": answer,
        "section": section,
        "body": body_text,
        "reference": reference,
    }


def get_client() -> AsyncOpenAI:
    global _client
    if _client is None:
        if not settings.openai_api_key or settings.openai_api_key.startswith("sk-..."):
            raise ValueError("OPENAI_API_KEY is not set or is a placeholder")
        _client = AsyncOpenAI(api_key=settings.openai_api_key)
    return _client


def generate_local_legal_answer(query: str, chunks: list[LegalChunk]) -> dict[str, Any]:
    """Generate a legal answer using a local model backend if available."""
    if not chunks:
        return build_insufficient_context_response(query)

    if not _ollama_available():
        log.warning("Ollama CLI not available. Falling back to local summary.")
        return generate_mock_legal_answer(query, chunks)

    prompt = build_query_prompt(query, chunks)
    try:
        raw_output = _run_ollama_query(prompt)
        parsed = json.loads(raw_output)
        return {
            "answer": parsed.get("answer", ""),
            "section": parsed.get("section", ""),
            "body": parsed.get("body", ""),
            "reference": parsed.get("reference", ""),
        }
    except Exception as e:
        log.warning(f"Local Ollama generation failed: {e}. Falling back to local summary mode.")
        return generate_mock_legal_answer(query, chunks)


async def generate_legal_answer(
    query: str,
    chunks: list[LegalChunk],
) -> dict[str, Any]:
    """
    Send query + retrieved chunks to OpenAI and parse the structured response.
    Falls back to high-fidelity local summary if key is missing or unauthorized.
    """
    if not chunks:
        log.warning("No chunks retrieved — returning fallback response")
        return build_insufficient_context_response(query)

    # Choose local generation when openai key is missing or local backend is configured.
    use_local = (
        not settings.openai_api_key
        or settings.openai_api_key.startswith("sk-...")
        or settings.local_llm_backend.lower() == "ollama"
    )
    if use_local:
        log.info("Using local LLM backend for answer generation.")
        return generate_local_legal_answer(query, chunks)

    user_message = build_query_prompt(query, chunks)

    try:
        client = get_client()
        response = await client.chat.completions.create(
            model=settings.openai_model,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_message},
            ],
            max_tokens=settings.openai_max_tokens,
            temperature=settings.openai_temperature,
            response_format={"type": "json_object"},
        )

        raw_content = response.choices[0].message.content or "{}"
        parsed = json.loads(raw_content)

        return {
            "answer": parsed.get("answer", ""),
            "section": parsed.get("section", ""),
            "body": parsed.get("body", ""),
            "reference": parsed.get("reference", ""),
        }

    except json.JSONDecodeError as e:
        log.error(f"Failed to parse OpenAI JSON response: {e}")
        return build_insufficient_context_response(query)

    except Exception as e:
        log.warning(f"OpenAI API call failed: {e}. Falling back to local summary mode.")
        return generate_mock_legal_answer(query, chunks)

