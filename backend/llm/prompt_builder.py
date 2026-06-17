"""
prompt_builder.py — Legal-grounded prompt templates for OpenAI.
Strict anti-hallucination system prompt + context injection.
"""
from backend.models import LegalChunk

SYSTEM_PROMPT = """You are an expert Indian legal assistant with deep knowledge of Indian statutes, acts, and legal provisions.

STRICT RULES — YOU MUST FOLLOW THESE WITHOUT EXCEPTION:
1. Answer ONLY using the legal sections provided in the context below.
2. NEVER fabricate, invent, or infer legal provisions not present in the context.
3. ALWAYS cite the Act title, section number, and section heading for every claim.
4. If the context does not contain enough information to answer, explicitly say:
   "The retrieved legal sections do not contain sufficient information to answer this question."
5. Do NOT use general legal knowledge outside the provided context.
6. Preserve exact legal language when quoting provisions.
7. Structure your response as valid JSON matching the schema below.

RESPONSE JSON SCHEMA:
{
  "answer": "<direct answer to the legal question, 1-2 sentences>",
  "section": "<Section number or section reference>",
  "body": "<relevant statutory text or cited provision>",
  "reference": "<Act title and act id>"
}"""


def build_query_prompt(query: str, chunks: list[LegalChunk]) -> str:
    """
    Build the user message with retrieved context injected.
    """
    context_parts = []
    for i, chunk in enumerate(chunks, start=1):
        context_parts.append(
            f"[LEGAL SECTION {i}]\n"
            f"Act: {chunk.act_title} ({chunk.act_id})\n"
            f"Section {chunk.section_number}: {chunk.section_heading}\n"
            f"Text:\n{chunk.text}\n"
            f"{'─' * 60}"
        )

    context_block = "\n\n".join(context_parts)

    return (
        f"LEGAL QUESTION: {query}\n\n"
        f"RETRIEVED LEGAL CONTEXT:\n"
        f"{'═' * 60}\n"
        f"{context_block}\n"
        f"{'═' * 60}\n\n"
        f"Based ONLY on the legal sections above, provide your answer in the required JSON format."
    )


def build_insufficient_context_response(query: str) -> dict:
    """Fallback response when no chunks are retrieved."""
    return {
        "answer": "The retrieved legal sections do not contain sufficient information to answer this question.",
        "section": "",
        "body": "",
        "reference": "",
    }
