"""Gemini structured-output schemas.

Each request returns an array with one element per question, tagged with its
question_id, so a batched response can be split back to the questions that
produced it.

Supporting sentences are objects rather than [title, sent_id] pairs because
OpenAPI-style schemas cannot express fixed-length heterogeneous tuples. The
coercion layer in llm.py accepts both shapes.
"""

from __future__ import annotations

_SUPPORTING_SENTENCES = {
    "type": "ARRAY",
    "description": "Sentences used as evidence. Use the exact paragraph title and sentence number shown in the context.",
    "items": {
        "type": "OBJECT",
        "properties": {
            "title": {"type": "STRING", "description": "Exact paragraph title, without brackets."},
            "sent_id": {"type": "INTEGER", "description": "Sentence number as shown in parentheses."},
        },
        "required": ["title", "sent_id"],
        "propertyOrdering": ["title", "sent_id"],
    },
}

_QUESTION_ID = {
    "type": "STRING",
    "description": "The exact question_id this element answers, copied verbatim from the prompt.",
}


ANSWER_SCHEMA = {
    "type": "ARRAY",
    "items": {
        "type": "OBJECT",
        "properties": {
            "question_id": _QUESTION_ID,
            "answer": {
                "type": "STRING",
                "description": "Shortest span that answers the question, or exactly 'yes'/'no' for yes-no questions.",
            },
            "supporting_sentences": _SUPPORTING_SENTENCES,
        },
        "required": ["question_id", "answer", "supporting_sentences"],
        "propertyOrdering": ["question_id", "answer", "supporting_sentences"],
    },
}


NOCONTEXT_SCHEMA = {
    "type": "ARRAY",
    "items": {
        "type": "OBJECT",
        "properties": {
            "question_id": _QUESTION_ID,
            "answer": {
                "type": "STRING",
                "description": "Shortest span that answers the question, from your own knowledge. Never empty, never 'unknown'.",
            },
        },
        "required": ["question_id", "answer"],
        "propertyOrdering": ["question_id", "answer"],
    },
}


DECIDE_SCHEMA = {
    "type": "ARRAY",
    "items": {
        "type": "OBJECT",
        "properties": {
            "question_id": _QUESTION_ID,
            "can_answer": {
                "type": "BOOLEAN",
                "description": "True if the retrieved context is sufficient to answer the original question.",
            },
            "answer": {
                "type": "STRING",
                "description": "The answer when can_answer is true. Empty string when can_answer is false.",
            },
            "supporting_sentences": _SUPPORTING_SENTENCES,
            "next_question": {
                "type": "STRING",
                "description": "A self-contained follow-up question when can_answer is false. Empty string when can_answer is true.",
            },
        },
        "required": ["question_id", "can_answer", "answer", "supporting_sentences", "next_question"],
        "propertyOrdering": [
            "question_id",
            "can_answer",
            "answer",
            "supporting_sentences",
            "next_question",
        ],
    },
}

SCHEMA_NAMES = {
    id(ANSWER_SCHEMA): "answer_v1",
    id(NOCONTEXT_SCHEMA): "nocontext_v1",
    id(DECIDE_SCHEMA): "decide_v1",
}


def schema_name(schema: dict) -> str:
    return SCHEMA_NAMES.get(id(schema), "custom")
