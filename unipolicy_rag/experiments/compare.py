"""Aggregate results into the per-config comparison table (answers RQ1–RQ3).

Entry point: ``python -m unipolicy_rag.experiments.compare``.
"""
from __future__ import annotations

from collections import Counter
from pathlib import Path

import pandas as pd

from ..models import Answer, EvalResult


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


def load_evals(path: Path) -> list[EvalResult]:
    """Read a JSONL file of eval results."""
    evals: list[EvalResult] = []
    with Path(path).open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                evals.append(EvalResult.model_validate_json(line))
    return evals


def summarize(answers: list[Answer], evals: list[EvalResult]) -> pd.DataFrame:
    """Produce one row per config with headline metrics.

    ``n_answers`` comes from the generated answers; correctness / citation /
    abstention / recall rates come from the ``evals`` (skipped when not scored).
    """
    n_by_config = Counter(a.config for a in answers)

    rows = []
    if evals:
        eval_df = pd.DataFrame([e.model_dump() for e in evals])
        for config, group in eval_df.groupby("config"):
            row = {"config": config, "n_answers": n_by_config.get(config, len(group))}
            row["correctness_rate"] = _rate(group["correct"])
            row["citation_support_rate"] = _rate(group["citation_supported"])
            row["abstention_accuracy"] = _rate(group["abstain_ok"])
            if "recall_at_k" in group and group["recall_at_k"].notna().any():
                row["recall_mean"] = group["recall_at_k"].mean()
            rows.append(row)
    else:
        rows = [{"config": c, "n_answers": n} for c, n in n_by_config.items()]

    return pd.DataFrame(rows)


def _rate(series: pd.Series) -> float | None:
    """Mean of a boolean series, or None if nothing is scored."""
    scored = series.dropna()
    return float(scored.mean()) if len(scored) else None


def print_comparison(summary: pd.DataFrame) -> None:
    """Print the comparison table to the console."""
    print(summary.to_string(index=False))


def main() -> None:
    """CLI: load answers + evals, summarize, print.

    Run via ``python -m unipolicy_rag.experiments.compare``.
    """
    import argparse

    parser = argparse.ArgumentParser(description="Summarize experiment results")
    parser.add_argument("--answers", required=True, help="answers.jsonl or a dir of config files")
    parser.add_argument("--evals", default=None, help="evals.jsonl (optional)")
    args = parser.parse_args()

    answers = load_answers(Path(args.answers))
    evals = load_evals(Path(args.evals)) if args.evals else []
    print_comparison(summarize(answers, evals))


if __name__ == "__main__":
    main()
