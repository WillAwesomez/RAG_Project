"""Human-review harness (the primary evaluation method).

Turns generated answers into a review spreadsheet and a resumable interactive
CLI so the two researchers can score correctness / citation support / error
type. The review is resumable: completed rows are skipped on restart, and the
spreadsheet is saved after every row, so you can start and stop at any time
without losing finished work.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from ..models import Answer, Question

#: Columns the reviewer fills in (correct / citation_supported are required to
#: mark a row "complete"; error_type and note are optional).
_SCORE_COLS = ["correct", "citation_supported", "error_type", "note"]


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


def _parse_bool(value) -> bool | None:
    """Convert a CSV cell back into a bool (or None for blank).

    ``pd.read_csv`` returns bool columns as ``"True"``/``"False"`` strings or
    ``NaN`` floats, so this normalizes both back to real Python values.
    """
    if value is None:
        return None
    if isinstance(value, bool):
        return value
    if isinstance(value, float) and pd.isna(value):
        return None
    s = str(value).strip().lower()
    if s in ("true", "1", "yes", "y"):
        return True
    if s in ("false", "0", "no", "n"):
        return False
    return None


def is_complete(row: pd.Series) -> bool:
    """True if the row's required scoring fields are all filled.

    ``correct`` is always required. ``citation_supported`` is required only for
    the RAG configs — standalone has no citations, so it is complete on
    ``correct`` alone. ``error_type`` and ``note`` are optional and do not gate
    completeness.
    """
    if _parse_bool(row.get("correct")) is None:
        return False
    if row.get("config") == "standalone":
        return True
    return _parse_bool(row.get("citation_supported")) is not None


def load_existing_reviews(path: Path) -> pd.DataFrame:
    """Load a previously-saved review CSV, restoring its bool columns.

    Returns an empty DataFrame (with the score columns) when ``path`` does not
    exist, so callers can merge it without branching.
    """
    if not Path(path).exists():
        return pd.DataFrame(columns=_SCORE_COLS)
    # keep_default_na=False keeps empty cells as "" (strings), not NaN. Otherwise
    # an all-empty column (note/error_type) reloads as float64 and later string
    # assignment raises "Invalid value '' for dtype 'float64'".
    df = pd.read_csv(path, keep_default_na=False)
    if "correct" in df.columns:
        df["correct"] = df["correct"].map(_parse_bool)
    if "citation_supported" in df.columns:
        df["citation_supported"] = df["citation_supported"].map(_parse_bool)
    return df


def merge_reviews(fresh: pd.DataFrame, existing: pd.DataFrame) -> pd.DataFrame:
    """Copy scored columns from ``existing`` onto ``fresh`` by (question, config).

    This preserves prior work even if the underlying answers were regenerated —
    scores are keyed on ``question_id`` + ``config``, not on the answer text.
    """
    if existing.empty:
        return fresh
    key = ["question_id", "config"]
    existing = existing.set_index(key)
    fresh = fresh.set_index(key)
    for col in _SCORE_COLS:
        if col in existing.columns:
            fresh[col] = existing[col]
    return fresh.reset_index()


def interactive_review(df: pd.DataFrame, out_path: Path) -> pd.DataFrame:
    """Prompt for each incomplete row and save after every row.

    Rows already marked complete (see :func:`is_complete`) are skipped, so the
    review resumes from the first unanswered row. The spreadsheet is written
    after every row and on Ctrl-C, so stopping never loses finished work.
    """
    total = len(df)
    print(f"Reviewing {total} rows. Press Ctrl-C anytime to save and quit.")
    try:
        for idx, row in df.iterrows():
            if is_complete(row):
                continue

            print(f"\n=== {row['question_id']} [{row['config']}]  ({idx + 1}/{total}) ===")
            print(f"Category: {row['category']} | evidence_sufficient: {row['evidence_sufficient']}")
            print(f"Reference : {row['reference_answer']}")
            print(f"Generated : {row['generated_answer']}")
            print(f"Abstained : {row['abstained']} | Citations: {row['citations']}")

            correct = input("Correct? (y/n/blank): ").strip().lower()
            df.at[idx, "correct"] = {"y": True, "n": False}.get(correct, None)

            if row["config"] != "standalone":
                cited = input("Citation supported? (y/n/blank): ").strip().lower()
                df.at[idx, "citation_supported"] = {"y": True, "n": False}.get(cited, None)

            err = input("Error type (temporal/unsupported_factual/blank): ").strip()
            df.at[idx, "error_type"] = err or None

            df.at[idx, "note"] = input("Note (optional): ").strip()

            save_reviews(df, out_path)
    except (KeyboardInterrupt, EOFError):
        print("\n\nInterrupted — saving progress.")
    save_reviews(df, out_path)
    return df


def save_reviews(df: pd.DataFrame, path: Path) -> None:
    """Write the review table to CSV."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)


def main() -> None:
    """CLI entry point: load answers + questions, review, save.

    Resumable: by default it merges any existing scores at ``--out`` and skips
    completed rows. Pass ``--fresh`` to ignore prior work and start over.

    Run via ``python -m unipolicy_rag.evaluation.judge``.
    """
    parser = argparse.ArgumentParser(description="Human-review harness (resumable)")
    parser.add_argument("--questions", required=True, help="path to questions.jsonl")
    parser.add_argument("--answers", required=True, help="path to answers.jsonl or a dir of config files")
    parser.add_argument("--out", required=True, help="output CSV path")
    parser.add_argument("--interactive", action="store_true", help="score rows interactively")
    parser.add_argument("--fresh", action="store_true", help="ignore any existing review CSV and start over")
    args = parser.parse_args()

    from ..benchmark.questions import load_questions

    questions = load_questions(Path(args.questions))
    answers = load_answers(Path(args.answers))
    table = build_review_table(answers, questions)

    out_path = Path(args.out)
    if not args.fresh:
        table = merge_reviews(table, load_existing_reviews(out_path))

    if args.interactive:
        table = interactive_review(table, out_path)

    save_reviews(table, out_path)
    n_done = int(table.apply(is_complete, axis=1).sum())
    print(f"Wrote {len(table)} rows ({n_done} scored) to {out_path}")


if __name__ == "__main__":
    main()
