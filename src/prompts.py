"""Prompt construction and versioning.

PROMPT_VERSION is bumped on every prompt change and goes into both the cache key
and every saved result, so results stay traceable to the prompt that produced
them.

v1 - Anthropic, prompt-instructed JSON, one question per call
v2 - Gemini, native structured output (response_schema), batched questions per
     call. Output-format instructions were dropped from the prompt text since
     the schema enforces shape; only content rules remain.
"""

from __future__ import annotations

from typing import Any, Sequence

PROMPT_VERSION = "v2"


def format_context(paragraphs: Sequence[dict[str, Any]]) -> str:
    """Render paragraphs with explicit sentence IDs so the model can cite them.

    [Scott Derrickson]
    (0) Scott Derrickson is an American director, screenwriter and producer.
    (1) He lives in Los Angeles, California.
    """
    blocks = []
    for para in paragraphs:
        lines = [f"[{para['title']}]"]
        for i, sentence in enumerate(para["sentences"]):
            lines.append(f"({i}) {sentence.strip()}")
        blocks.append("\n".join(lines))
    return "\n\n".join(blocks)


# --------------------------------------------------------------- answer prompt

ANSWER_SYSTEM = """You are a precise question-answering system for the HotpotQA benchmark.

Each question comes with its own context paragraphs. A paragraph has a title in square brackets and numbered sentences.

Answer rules:
- Give the SHORTEST span that answers the question - typically a name, date, number, or short noun phrase. Never a full sentence. Never an explanation.
- For a yes/no question, answer with exactly "yes" or "no".
- Copy the answer span verbatim from the context wherever possible.
- If the context does not contain the answer, still give your best guess from the context. Never refuse and never answer "unknown".

Citation rules:
- Cite every sentence you actually used as evidence, giving the exact paragraph title (without brackets) and the exact sentence number shown in parentheses.
- Only cite sentences that appear in that question's own context.
- Cite the minimum set that supports the answer, usually 2 to 4 sentences."""


def answer_block(question: str, paragraphs: Sequence[dict[str, Any]]) -> str:
    """The per-question portion of an answer request."""
    return f"Context:\n\n{format_context(paragraphs)}\n\nQuestion: {question}"


# ----------------------------------------------------------- no-context prompt

NOCONTEXT_SYSTEM = """You are a precise question-answering system for the HotpotQA benchmark.

Each question is given with NO reference context. Answer from your own knowledge.

- Give the SHORTEST span that answers the question - typically a name, date, number, or short noun phrase. Never a full sentence. Never an explanation.
- For a yes/no question, answer with exactly "yes" or "no".
- Always give your best guess. Never refuse and never answer "unknown"."""


def nocontext_block(question: str) -> str:
    return f"Question: {question}"


# --------------------------------------------------------------- decide prompt

DECIDE_SYSTEM = """You are the controller for a multi-hop retrieval system answering HotpotQA questions.

Each item gives you an original question and the context retrieved for it so far. A paragraph has a title in square brackets and numbered sentences.

For each item independently, decide ONE of two things:

A) The retrieved context is sufficient to answer that original question. Set can_answer = true and give the answer.
B) The context is missing a fact you need. Set can_answer = false and write ONE follow-up question that would retrieve the missing piece.

These questions are multi-hop and usually require chaining. A common pattern: the question refers to an entity indirectly ("the director of X", "the school Y attended"); the retrieved context tells you WHICH entity that is, but you still need facts ABOUT that entity. That is exactly when to ask a follow-up.

Follow-up question rules:
- It must be SELF-CONTAINED. It goes to a search engine alone, with no memory of this conversation. Name the entity explicitly: "When was Alan Turing born?", never "When was he born?".
- Target the ONE specific missing fact. Do not restate the original question.
- If the context resolved an intermediate entity, use that entity's actual name.
- Never repeat a follow-up already listed as asked.
- When can_answer is true, leave next_question as an empty string.

Answer rules (when can_answer is true):
- Give the SHORTEST span - a name, date, number, or short noun phrase. Never a sentence.
- For a yes/no question, answer with exactly "yes" or "no".
- Cite every sentence used, with the exact paragraph title and sentence number shown. Only cite sentences present in that question's context.
- When can_answer is false, leave answer as an empty string and supporting_sentences empty."""


def decide_block(
    question: str,
    paragraphs: Sequence[dict[str, Any]],
    previous_subquestions: Sequence[str] = (),
) -> str:
    """The per-question portion of a hop-decision request."""
    history = ""
    if previous_subquestions:
        asked = "\n".join(f"  - {q}" for q in previous_subquestions)
        history = f"\nFollow-up questions already asked (do not repeat these):\n{asked}\n"

    return (
        f"Original question: {question}\n\n"
        f"Context retrieved so far:\n\n{format_context(paragraphs)}\n{history}\n"
        f"Can you answer the original question from this context?"
    )
