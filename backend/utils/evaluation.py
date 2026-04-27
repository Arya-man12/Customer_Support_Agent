from __future__ import annotations

import json
from pathlib import Path
from statistics import mean
from typing import Callable


def load_eval_dataset(path: Path) -> list[dict]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, list):
        raise ValueError("Evaluation dataset must be a JSON array")

    required_fields = {"question", "ground_truth"}
    normalized_rows = []
    for index, row in enumerate(raw, start=1):
        if not isinstance(row, dict):
            raise ValueError(f"Row {index} must be an object")
        missing = required_fields - set(row)
        if missing:
            raise ValueError(
                f"Row {index} is missing required fields: {', '.join(sorted(missing))}"
            )

        normalized_rows.append(
            {
                "question": str(row["question"]).strip(),
                "ground_truth": str(row["ground_truth"]).strip(),
                "mode": str(row.get("mode", "strict")).strip() or "strict",
            }
        )
    return normalized_rows


def run_ragas_evaluation(
    dataset_path: Path,
    answer_fn: Callable[[str, str], dict],
) -> dict:
    dataset_rows = load_eval_dataset(dataset_path)
    samples = []

    for row in dataset_rows:
        result = answer_fn(row["question"], row["mode"])
        contexts = [
            doc["content"]
            for doc in result.get("retrieved_docs", [])
            if isinstance(doc, dict) and doc.get("content")
        ]
        samples.append(
            {
                "question": row["question"],
                "answer": result.get("response", ""),
                "contexts": contexts,
                "ground_truth": row["ground_truth"],
                "mode": row["mode"],
                "retrieval_score": float(
                    result.get("score", 0.0)
                ),
            }
        )

    try:
        from datasets import Dataset
        from ragas import evaluate
        from ragas.metrics import (
            answer_correctness,
            answer_relevancy,
            context_entity_recall,
            context_precision,
            context_recall,
            faithfulness,
        )
    except ImportError as exc:
        raise RuntimeError(
            "RAGAS dependencies are not installed. Install backend requirements, including ragas and datasets."
        ) from exc

    ragas_dataset = Dataset.from_list(samples)
    score = evaluate(
        ragas_dataset,
        metrics=[
            faithfulness,
            answer_relevancy,
            answer_correctness,
            context_precision,
            context_recall,
            context_entity_recall,
        ],
    )
    score_dict = dict(score)

    return {
        "rows": len(samples),
        "metrics": score_dict,
        "average_retrieval_score": (
            mean(sample["retrieval_score"] for sample in samples) if samples else 0.0
        ),
        "samples": samples,
    }

