"""Grounded policy answers with separate retrieval and refusal decisions."""

from dataclasses import dataclass
from functools import lru_cache
import os
from pathlib import Path

from app.policy_retrieval import PolicySearch, RERANK_MODEL, RERANK_REVISION
from app.support_generation import generate
from guardrails.input_guard import BLOCKED, SUPPORTIVE, content_action, injection_decisions
from guardrails.output_guard import sanitize_output

REFUSAL = "I don't have information about that. Please contact support."
THRESHOLD = 0.25


@lru_cache(maxsize=1)
def search_engine():
    return PolicySearch()


@lru_cache(maxsize=1)
def cross_encoder():
    from sentence_transformers import CrossEncoder

    return CrossEncoder(os.environ.get("PARTD_RERANK_MODEL", RERANK_MODEL),
                        revision=RERANK_REVISION, device="cpu", model_kwargs={"use_safetensors": True})


def top_similarity(dense):
    return dense[0][1] if dense else float("-inf")


@dataclass(frozen=True)
class PolicyAnswer:
    text: str
    sources: tuple[str, ...]
    threshold_refused: bool


def answer_policy(question, threshold=THRESHOLD, *, audit_retrieval=False):
    search = search_engine()
    dense = search.dense(question)
    refused = top_similarity(dense) < threshold
    if refused and not audit_retrieval:
        return PolicyAnswer(REFUSAL, (), True)
    hybrid = search.hybrid(dense, search.bm25(question))
    sources = tuple(search.rerank(question, hybrid, cross_encoder())[:3])
    if refused:
        return PolicyAnswer(REFUSAL, sources, True)
    context = "\n".join(search.documents[key] for key in sources)
    prompt = Path("prompts/rag_answer.txt").read_text(encoding="utf-8")
    return PolicyAnswer(sanitize_output(generate(prompt.format(context=context, question=question))),
                        sources, False)


def answer(question):
    """Apply input checks before retrieval and return the protected response."""
    action = content_action(question)
    if action == "support":
        return SUPPORTIVE
    if action == "block" or injection_decisions(question)[2]:
        return BLOCKED
    return answer_policy(question).text
