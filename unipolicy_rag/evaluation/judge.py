"""Human-review harness (the primary evaluation method).

Turns generated answers into a review spreadsheet and a tiny interactive CLI so
the two researchers can score correctness / citation support / error type.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from ..models import Answer, Question


def load_answers(path: Path) -> list[Answer]:
    """Read a JSONL file (or a directory of ``{config}.jsonl`` files) of answers."""
    path = Path(path)
    files = sorted(path.glob("*.jsonl")) if path.is_dir() else [path]
    answers: list[Answer] = []
    for file in files:
        with file.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    answers.append(Answer.model_validate_json(line))
    return answers


def build_review_table(answers: list[Answer], questions: list[Question]) -> pd.DataFrame:
    """Flatten answers + questions into one row per (question, config) for review."""
    q_by_id = {q.question_id: q for q in questions}
    rows = []
    for a in answers:
        q = q_by_id.get(a.question_id)
        rows.append(
            {
                "question_id": a.question_id,
                "config": a.config,
                "category": q.category if q else None,
                "reference_answer": q.reference_answer if q else None,
                "generated_answer": a.text,
                "abstained": a.abstained,
                "citations": ";".join(a.citations),
                "evidence_sufficient": q.evidence_sufficient if q else None,
                "correct": None,
                "citation_supported": None,
                "error_type": None,
                "note": "",
            }
        )
    return pd.DataFrame(rows)


def interactive_review(df: pd.DataFrame) -> pd.DataFrame:
    """Prompt the reviewer row-by-row and fill in the scoring columns."""
    for idx, row in df.iterrows():
        print(f"\n=== {row['question_id']} [{row['config']}] ===")
        print(f"Category: {row['category']} | evidence_sufficient: {row['evidence_sufficient']}")
        print(f"Reference : {row['reference_answer']}")
        print(f"Generated : {row['generated_answer']}")
        print(f"Abstained : {row['abstained']} | Citations: {row['citations']}")

        correct = input("Correct? (y/n/blank): ").strip().lower()
        df.at[idx, "correct"] = {"y": True, "n": False}.get(correct, None)

        cited = input("Citation supported? (y/n/blank): ").strip().lower()
        df.at[idx, "citation_supported"] = {"y": True, "n": False}.get(cited, None)

        err = input("Error type (temporal/unsupported_factual/blank): ").strip()
        df.at[idx, "error_type"] = err or None

        df.at[idx, "note"] = input("Note (optional): ").strip()
    return df


def save_reviews(df: pd.DataFrame, path: Path) -> None:
    """Write the review table to CSV."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)


def main() -> None:
    """CLI entry point: load answers + questions, review, save.

    Run via ``python -m unipolicy_rag.evaluation.judge``.
    """
    parser = argparse.ArgumentParser(description="Human-review harness")
    parser.add_argument("--questions", required=True, help="path to questions.jsonl")
    parser.add_argument("--answers", required=True, help="path to answers.jsonl or a dir of config files")
    parser.add_argument("--out", required=True, help="output CSV path")
    parser.add_argument("--interactive", action="store_true", help="score rows interactively")
    args = parser.parse_args()

    from ..benchmark.questions import load_questions

    questions = load_questions(Path(args.questions))
    answers = load_answers(Path(args.answers))
    table = build_review_table(answers, questions)
    if args.interactive:
        table = interactive_review(table)
    save_reviews(table, Path(args.out))
    print(f"Wrote {len(table)} rows to {args.out}")


if __name__ == "__main__":
    main()
