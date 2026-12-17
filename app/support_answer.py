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
    return support_response(question)["answer"]


def support_response(question):
    """Return the protected answer and decisions for the serving endpoint."""
    action = content_action(question)
    decisions = {"content_action": action, "keyword_flag": None, "model_flag": None,
                 "injection_blocked": None, "threshold_refused": None}
    if action == "support":
        outcome = PolicyAnswer(SUPPORTIVE, (), False)
    elif action == "block":
        outcome = PolicyAnswer(BLOCKED, (), False)
    elif os.getenv("PARTD_SUPPORT_DISABLED") == "1":
        # The default image omits the index and local model snapshots.
        decisions["support_unavailable"] = True
        return {"answer": REFUSAL, "refused": True, "sources": [], "guardrail_decisions": decisions}
    else:
        keyword, model, blocked = injection_decisions(question)
        decisions.update(keyword_flag=keyword, model_flag=model, injection_blocked=blocked)
        if blocked:
            outcome = PolicyAnswer(BLOCKED, (), False)
        else:
            outcome = answer_policy(question)
            decisions["threshold_refused"] = outcome.threshold_refused
    return {"answer": outcome.text,
            "refused": action == "block" or decisions["injection_blocked"] is True or outcome.threshold_refused,
            "sources": list(outcome.sources), "guardrail_decisions": decisions}
