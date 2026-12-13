"""Evaluate triage and policy retrieval on the fixed Part D samples."""

import json
import os
from pathlib import Path

import pandas as pd
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support
import torch

from app.policy_retrieval import PolicySearch, RERANK_MODEL, RERANK_REVISION
from app.triage import LABELS, TRIAGE_MODEL, classify_ticket


REPORT = Path("reports/partD_support_assistant.md")
METHODS = ("Dense", "BM25", "Hybrid", "Reranked")


def table(headers, rows):
    return "\n".join("| " + " | ".join(map(str, row)) + " |"
                     for row in [headers, ["---"] * len(headers), *rows])


def triage_report():
    tickets = pd.read_csv("data/tickets.csv")
    evaluation = tickets.sample(100, random_state=42)
    assert len(evaluation) == 100 and set(evaluation.category) == set(LABELS)
    few = Path("prompts/triage_few_shot.txt").read_text(encoding="utf-8")
    examples = [json.loads(line.split(": ", 1)[1]) for line in few.splitlines()
                if line.startswith("Example ticket: ")]
    expected = [json.loads(line.split(": ", 1)[1])["category"] for line in few.splitlines()
                if line.startswith("Example output: ")]
    assert len(examples) == len(expected) == 6 and set(expected) == set(LABELS)
    assert set(examples).isdisjoint(evaluation.text)
    assert all(((tickets.text == text) & (tickets.category == label)).any()
               for text, label in zip(examples, expected))
    stub = os.environ.get("PARTD_TRIAGE_STUB") == "1"
    backend = "Deterministic keyword stub" if stub else TRIAGE_MODEL
    sections = [
        "## Ticket triage",
        f"Backend: {backend}. Both prompts used the same 100 ticket rows sampled with seed 42. "
        "The six examples were checked for exact text disjointness and correct labels. "
        "Invalid JSON or labels count as incorrect and as missed examples for the true class.",
        table(("Example text", "Label"), zip(examples, expected)),
    ]
    summaries = []
    predictions = []
    for kind in ("zero_shot", "few_shot"):
        prompt = Path(f"prompts/triage_{kind}.txt").read_text(encoding="utf-8")
        # Identical ticket texts have identical greedy outputs for a fixed prompt.
        outputs = {text: classify_ticket(text, prompt) for text in evaluation.text.unique()}
        predicted = evaluation.text.map(outputs).fillna("invalid")
        accuracy = predicted.eq(evaluation.category).mean()
        invalid = predicted.eq("invalid").mean()
        precision, recall, _, _ = precision_recall_fscore_support(
            evaluation.category, predicted, labels=LABELS, zero_division=0
        )
        extended = confusion_matrix(evaluation.category, predicted, labels=[*LABELS, "invalid"])
        summaries.append((kind, f"{accuracy:.2%}", f"{invalid:.2%}"))
        predictions.append(predicted)
        sections.extend([
            f"### {kind.replace('_', ' ').capitalize()}",
            table(("Class", "Precision", "Recall", "Invalid outputs by true class"), [
                (label, f"{p:.6f}", f"{r:.6f}", count)
                for label, p, r, count in zip(LABELS, precision, recall, extended[:-1, -1])
            ]),
            "Confusion matrix with actual labels on rows and valid predicted labels on columns.",
            table(("Actual / predicted", *LABELS),
                  [(label, *row) for label, row in zip(LABELS, extended[:-1, :-1])]),
        ])
        print(f"Triage {kind}: accuracy {accuracy:.2%}, invalid {invalid:.2%}.", flush=True)
    first, second = [values.eq(evaluation.category) for values in predictions]
    sections.insert(3, table(("Prompt", "Accuracy", "Invalid output rate"), summaries))
    sections.append(
        "The deterministic keyword stub ignores the prompt examples, so this comparison cannot measure a prompting effect."
        if stub else
        f"Few-shot changed {(predictions[0] != predictions[1]).sum()} predictions. "
        f"It corrected {(~first & second).sum()} tickets and introduced {(first & ~second).sum()} errors "
        "on the same sample. This comparison uses greedy decoding and these six examples."
    )
    return sections


def failure_analysis(golden, ranks):
    explanations = {
        "ZPOL-AC-01": "Vocabulary mismatch. The request says erased, while the policy says account deletion.",
        "ZPOL-DL-02": "Vocabulary mismatch. Not picking up calls and delivery partner paraphrase rider cannot be reached.",
        "ZPOL-RF-01": "Vocabulary mismatch. The specific paneer roll and compensated paraphrase missing items and refunds.",
        "ZPOL-QL-02": "Vocabulary mismatch. The question uses allergic and peanuts, while the policy uses allergy.",
        "ZPOL-QL-01": "Vocabulary mismatch. Dal was spoiled describes a food quality complaint without using that phrase.",
        "ZPOL-PR-01": "Vocabulary mismatch. Coupon codes paraphrase promo codes.",
        "ZPOL-RP-09": "Vocabulary mismatch. Payouts paraphrases paid out.",
        "ZPOL-DL-01": "Vocabulary mismatch. Later than promised paraphrases exceeds the promised arrival time.",
        "ZPOL-RF-02": "Vocabulary mismatch. Money comes back paraphrases refunded.",
    }
    failures = []
    for item, row in zip(golden, ranks):
        key = item["expected_doc_id"]
        if key not in explanations or all(rank and rank <= 3 for rank in row):
            continue
        missed = ", ".join(name for name, rank in zip(METHODS, row) if not rank or rank > 3)
        fixed = ", ".join(name for name, rank in zip(METHODS, row) if rank and rank <= 3)
        remedy = fixed or "None. Try a query rewrite using the policy's wording."
        failures.append((key, missed, explanations[key], remedy))
    assert len(failures) >= 2
    return table(("Policy", "Methods outside top 3", "Likely cause", "Top-three retrieval or remedy"), failures[:2])


def retrieval_report():
    search = PolicySearch()
    fallback = os.environ.get("PARTD_SKIP_RERANK") == "1"
    if fallback:
        reranker = None
    else:
        from sentence_transformers import CrossEncoder

        reranker = CrossEncoder(os.environ.get("PARTD_RERANK_MODEL", RERANK_MODEL),
                                revision=RERANK_REVISION, device="cpu", model_kwargs={"use_safetensors": True})
    query = "When will I receive a refund?"
    filtered = search.dense(query, category="RF")
    assert filtered and all(key.startswith("ZPOL-RF-") for key, _ in filtered)
    golden = json.loads(Path("data/golden_set.json").read_text(encoding="utf-8"))
    assert len(golden) == 16
    ranks = []
    for item in golden:
        query_text, expected = item["question"], item["expected_doc_id"]
        dense, keyword = search.dense(query_text), search.bm25(query_text)
        hybrid = search.hybrid(dense, keyword)
        rankings = ([key for key, _ in dense], [key for key, _ in keyword],
                    hybrid, search.rerank(query_text, hybrid, reranker))
        ranks.append([ranking.index(expected) + 1 if expected in ranking else None for ranking in rankings])
    metrics = []
    for name, column in zip(METHODS, zip(*ranks)):
        hit = sum(rank is not None and rank <= 3 for rank in column) / len(golden)
        mrr = sum(1 / rank for rank in column if rank is not None) / len(golden)
        metrics.append((name, f"{hit:.6f}", f"{mrr:.6f}"))
        print(f"Retrieval {name}: Hit Rate@3 {hit:.6f}, MRR {mrr:.6f}.")
    print("Refund-only query: " + ", ".join(f"{key} {score:.6f}" for key, score in filtered) + ".")
    return [
        "## Policy index",
        f"The persistent Chroma cosine collection contains {search.collection.count()} policies. "
        f"Maximum lengths are {search.raw_max} raw characters and {search.indexed_max} indexed characters. "
        "The recursive splitter at size 300 returns one chunk per policy in both forms. Keeping each "
        "self-contained policy together preserves its conditions and outcome.",
        f"Dense backend: {search.embedder.backend} ({search.embedder.dimension} dimensions). "
        "The same encoder processes policies and queries. Unit length checks use tolerance 1e-6. "
        "All retrievers consume the same document ID prefixed text. Chroma uses category metadata from the ID "
        "and cosine similarity is computed as 1 minus distance.",
        f"Refund-only query `{query}` with `category=RF`.",
        table(("Document", "Cosine similarity"), [(key, f"{score:.6f}") for key, score in filtered]),
        "## Retrieval evaluation",
        "BM25 extracts lowercase letter-and-digit tokens, applies length normalization and returns only "
        "positive scores. RRF uses k=60 and the two top-10 rankings. A missing rank contributes zero to MRR.",
        ("The cross-encoder was unavailable. The reranked column repeats Hybrid, so the reranker effect could not be measured."
         if fallback else f"{RERANK_MODEL} reranks the Hybrid top 10 on CPU."),
        table(("Question", "Expected", *METHODS), [
            (item["question"], item["expected_doc_id"], *(rank or "miss" for rank in row))
            for item, row in zip(golden, ranks)
        ]),
        table(("Method", "Hit Rate@3", "MRR"), metrics),
        "### Retrieval failures",
        failure_analysis(golden, ranks),
    ]


if __name__ == "__main__":
    torch.set_num_threads(2)
    # Check retrieval first so index/model issues surface before ticket generation.
    retrieval = retrieval_report()
    triage = triage_report()
    REPORT.write_text("\n\n".join(["# Part D support assistant", *triage, *retrieval]) + "\n", encoding="utf-8")
