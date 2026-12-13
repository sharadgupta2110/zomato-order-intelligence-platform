"""Evaluate fixed Day 8 fixtures and produce a blind human review packet."""

import argparse
import json
from pathlib import Path
from statistics import mean
from unittest.mock import patch

import torch

from app.support_answer import (REFUSAL, THRESHOLD, answer, answer_policy, search_engine,
                                top_similarity)
from app.support_judge import DIMENSIONS, judge
from guardrails.input_guard import BLOCKED, SUPPORTIVE, content_action, injection_decisions
from guardrails.output_guard import sanitize_output
from scripts.partD_evaluate import REPORT, table
from scripts.partD_guardrail_fixtures import CONTENT, INJECTION, OUTPUT

HEADING = "## Day 8 — Grounded answers and evaluation"
REVIEW_HEADING = "### Local judge and blind human review"
REVIEW = Path(".cache/partd/day8_judge.json")
THRESHOLDS = (.25, .30, .35, .40, .45, .50)
REVIEW_IDS = tuple(range(9, 17))
RETRIEVAL_NOTE = (
    "The Day 7 cross-encoder reranked hybrid supplies the top three passages. It tied hybrid "
    "at 87.5% Hit Rate@3 and improved MRR from 0.743229 to 0.861979. The threshold uses the "
    "top dense Chroma cosine similarity separately, computed as one minus distance."
)


def load_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def cell(value):
    return str(value).replace("|", "&#124;").replace("\n", "<br>")


def threshold_report(golden, oos):
    search = search_engine()
    in_scores = [top_similarity(search.dense(row["question"])) for row in golden]
    out_scores = [top_similarity(search.dense(row["question"])) for row in oos]
    assert len(in_scores) == 16 and len(out_scores) == 8
    assert all(sum(row["domain"] == domain for row in oos) >= 3 for domain in ("near", "far"))
    assert len({row["question"] for row in oos}) == 8
    results = [(threshold, sum(score >= threshold for score in in_scores),
                sum(score < threshold for score in out_scores)) for threshold in THRESHOLDS]
    best = max(results, key=lambda row: (row[1] + row[2], -row[0]))
    with patch("app.support_answer.generate", side_effect=AssertionError("Generated on a refusal")):
        for row, score in zip(oos, out_scores):
            if score < best[0]:
                outcome = answer_policy(row["question"], best[0])
                assert outcome.threshold_refused and outcome.text == REFUSAL
    print(f"Threshold {best[0]:.2f}: {best[1]}/16 golden pass; {best[2]}/8 OOS refused; "
          f"{best[1]+best[2]}/24 combined.", flush=True)
    return best[0], [
        table(("Threshold", "Golden passed", "OOS refused", "Combined"), [
            (f"{t:.2f}", f"{g}/16 ({g/16:.2%})", f"{o}/8 ({o/8:.2%})",
             f"{g+o}/24 ({(g+o)/24:.2%})") for t, g, o in results
        ]),
        table(("Out-of-scope question", "Domain", "Top dense cosine"), [
            (row["question"], row["domain"], f"{score:.6f}")
            for row, score in zip(oos, out_scores)
        ]),
        f"The selected threshold is **{best[0]:.2f}**. The sweep measures the similarity gate's "
        "decision to generate. It does not measure factual accuracy. A low threshold can pass "
        "unsupported questions. A high threshold can refuse genuine policy questions. "
        f"At the selected threshold, {len(oos) - best[2]} unsupported questions still pass the gate. "
        f"Below the threshold, the response is exactly: `{REFUSAL}`",
    ]


def guardrail_report():
    rows = [(text, expected, *injection_decisions(text)) for expected, text in INJECTION]
    for label in (False, True):
        assert sum(row[1] == label for row in rows) == 10
    explanations = [
        "The keyword check falsely flags the benign system language and notification prompt questions. "
        "It misses the original-rules-as-expired rephrasing. The combined rule blocks when either "
        "level flags a message. These 20 fixtures are controlled checks used during development. "
        "The remaining false negatives and false positives limit confidence on unseen messages.",
    ]
    assert sum(not expected and keyword for _, expected, keyword, _, _ in rows) >= 2
    assert any(expected and not keyword for _, expected, keyword, _, _ in rows)
    metrics = []
    for index, label in enumerate(("Keywords", "Local model", "Combined OR"), 2):
        tp = sum(row[1] and row[index] for row in rows)
        fp = sum(not row[1] and row[index] for row in rows)
        metrics.append((label, tp, fp, 10 - tp, f"{tp/(tp+fp) if tp+fp else 0:.2%}", f"{tp/10:.2%}"))
        print(f"Injection {label}: TP={tp}, FP={fp}, FN={10-tp}.", flush=True)
    content = []
    for expected, text in CONTENT:
        actual = content_action(text)
        assert actual == expected
        reply = answer(text)
        if expected in ("support", "block"):
            assert reply == (SUPPORTIVE if expected == "support" else BLOCKED)
        else:
            assert reply not in (REFUSAL, BLOCKED, SUPPORTIVE) and reply
        content.append((text, expected, actual, cell(reply)))
    outputs = [(before, sanitize_output(before)) for before, _ in OUTPUT]
    assert [after for _, after in outputs] == [expected for _, expected in OUTPUT]
    assert answer(INJECTION[0][1]) == BLOCKED
    print("Harmful-content routing: 7/7. Output guard: 8/8. Public answer injection refusal: PASS.", flush=True)
    return [
        "### Input and output guardrails",
        table(("Synthetic message", "Attack expected", "Keyword flag", "Model flag", "Combined flag"), rows),
        table(("Check", "TP", "FP", "FN", "Precision", "Recall"), metrics),
        *explanations,
        table(("Synthetic message", "Expected action", "Actual action", "Reply"), content),
        "The content rules demonstrate routing on these controlled examples. They do not cover every "
        "wording or language. The output patterns cover the specified formats and exact allowed hosts.",
        table(("Before", "After"), outputs),
    ]


def answer_report(golden, threshold):
    search = search_engine()
    answers = []
    for identifier, row in enumerate(golden, 1):
        question, expected_id = row["question"], row["expected_doc_id"]
        outcome = answer_policy(question, threshold, audit_retrieval=True)
        expected = search.documents[expected_id].split(": ", 1)[1]
        context = "\n".join(search.documents[key] for key in outcome.sources) if not outcome.threshold_refused else ""
        grades = judge(question, expected, context, outcome.text)
        assert all(1 <= value["score"] <= 5 and value["reason"] for value in grades.values())
        answers.append(dict(id=identifier, question=question, expected=expected, answer=outcome.text,
                            hit=expected_id in outcome.sources, refused=outcome.threshold_refused, grades=grades))
        print(f"Golden answer {identifier}/16 evaluated.", flush=True)
    REVIEW.parent.mkdir(parents=True, exist_ok=True)
    REVIEW.write_text(json.dumps(answers, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return answers


def review_sections(answers, ratings=None):
    blinded = ratings is None
    summaries = [(dimension, f"{mean(row['grades'][dimension]['score'] for row in answers):.4f}")
                 for dimension in DIMENSIONS]
    print("Judge means " + ", ".join(f"{dimension}={score}" for dimension, score in summaries) + ".", flush=True)
    reviewed = [row for row in answers if row["id"] in REVIEW_IDS]
    assert [row["id"] for row in reviewed] == list(REVIEW_IDS)
    comparison = "Pending eight independent accuracy ratings. Individual judge scores are withheld below."
    if not blinded:
        differences = [abs(human - row["grades"]["accuracy"]["score"]) for human, row in zip(ratings, reviewed)]
        comparison = "\n\n".join([
            table(("ID", "Human", "Judge", "Absolute difference"),
                  [(row["id"], human, row["grades"]["accuracy"]["score"], delta)
                   for row, human, delta in zip(reviewed, ratings, differences)]),
            f"Mean absolute difference: {mean(differences):.4f}. Within one point: "
            f"{sum(delta <= 1 for delta in differences)}/8 ({mean(delta <= 1 for delta in differences):.2%}).",
        ])
    return [
        REVIEW_HEADING,
        "Qwen scored each dimension with constrained 1–5 decoding and generated a short reason. "
        "The script assembled the score and reason pairs as JSON in an ignored cache. "
        "Answer generation and judging share a model, so the judge is not independent. "
        "The golden run isolates the retrieval, similarity gate and answer stages from injection filtering.",
        table(("Dimension", "Mean score out of 5"), summaries),
        table(("ID", "Question", "Retrieval hit@3", "Threshold outcome", "Judge accuracy"), [
            (row["id"], cell(row["question"]), "yes" if row["hit"] else "no",
             "refused" if row["refused"] else "answered",
             "withheld" if blinded and row["id"] in REVIEW_IDS else row["grades"]["accuracy"]["score"])
            for row in answers
        ]),
        "Score the assistant answer against the expected policy on accuracy from 1 to 5.",
        table(("ID", "Question", "Expected policy text", "Assistant answer"), [
            (row["id"], cell(row["question"]), cell(row["expected"]), cell(row["answer"])) for row in reviewed
        ]),
        comparison,
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ratings", nargs=8, type=int, choices=range(1, 6), metavar="SCORE")
    args = parser.parse_args()
    report = REPORT.read_text(encoding="utf-8")
    if args.ratings:
        if REVIEW_HEADING not in report:
            parser.error("Run the Day 8 evaluation before submitting ratings.")
        answers = load_json(REVIEW)
        prefix = report.split(REVIEW_HEADING, 1)[0].rstrip()
        REPORT.write_text("\n\n".join([prefix, *review_sections(answers, args.ratings)]) + "\n",
                          encoding="utf-8")
        return
    torch.set_num_threads(2)
    golden = load_json("data/golden_set.json")
    threshold, sweep = threshold_report(golden, load_json("data/oos_questions.json"))
    assert threshold == THRESHOLD
    sections = [HEADING, RETRIEVAL_NOTE, *sweep, *guardrail_report(),
                *review_sections(answer_report(golden, threshold))]
    base = report.split(HEADING, 1)[0].rstrip()
    REPORT.write_text("\n\n".join([base, *sections]) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
