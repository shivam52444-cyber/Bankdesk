from google import genai

from rag_app.config import GEMINI_API_KEY, GEN_MODEL


def _context_prompt(context: list[dict[str, object]]) -> str:
    if not context:
        return "No context was supplied."

    entries: list[str] = []
    for index, item in enumerate(context, start=1):
        source = item.get("source", "unknown")
        page = item.get("page", "unknown")
        text = item.get("text", "")
        entries.append(f"[Context {index} | source={source} | page={page}]\n{text}")
    return "\n\n".join(entries)


def generate_answer(
    question: str,
    context: list[dict[str, object]],
) -> str:
    """Generate a grounded answer from retrieved context."""
    prompt = (
        "Answer ONLY from the supplied context. "
        "If the context is missing or does not contain the answer, "
        "Answer the user's question using ONLY the provided context chunks. Even if the question is in Hindi/Hinglish and context is in English, synthesize the answer accurately from the context. Only say 'I don't know' if the context has zero relevant information."
        'say exactly "I don\'t know".\n\n'
        f"Question: {question}\n\n"
        f"Context:\n{_context_prompt(context)}"
    )

    gemini_client = genai.Client(api_key=GEMINI_API_KEY)
    response = gemini_client.models.generate_content(
        model=GEN_MODEL,
        contents=prompt,
    )
    text = response.text
    if text is None or not text.strip():
        raise RuntimeError("Gemini returned no response text")
    return text
