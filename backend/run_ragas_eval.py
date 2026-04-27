from pathlib import Path

from app import generate_response
from utils.evaluation import run_ragas_evaluation


def answer_fn(question: str, mode: str) -> dict:
    """Wrapper so evaluation can call the Flask endpoint logic directly."""
    from app import retriever, build_prompt, generation_settings, call_sarvam, fallback_response

    docs, score = retriever.retrieve(question)
    prompt = build_prompt(mode, docs, question, score)
    settings = generation_settings(mode)

    try:
        response_text = call_sarvam(prompt, settings)
        provider = "sarvam" if response_text else "fallback"
    except Exception:
        response_text = None
        provider = "fallback_after_error"

    if not response_text:
        response_text = fallback_response(question, docs, mode, score)

    return {
        "response": response_text,
        "retrieved_docs": docs,
        "score": score,
        "provider": provider,
    }


if __name__ == "__main__":
    dataset_path = Path(__file__).resolve().parent / "eval_dataset.sample.json"
    results = run_ragas_evaluation(
        dataset_path,
        answer_fn=answer_fn,
    )
    print(results)

