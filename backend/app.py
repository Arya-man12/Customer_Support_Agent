import json
import logging
import os
from pathlib import Path

from dotenv import load_dotenv
from flask import Flask, jsonify, request
from flask_cors import CORS

from utils.evaluation import run_ragas_evaluation
from utils.retrieval import PolicyRetriever

try:
    from sarvamai import SarvamAI
except ImportError:  # pragma: no cover
    SarvamAI = None


BASE_DIR = Path(__file__).resolve().parent
LOG_DIR = BASE_DIR / "logs"
POLICIES_PATH = BASE_DIR / "policies.json"

load_dotenv(BASE_DIR / ".env")
LOG_DIR.mkdir(exist_ok=True)

logging.basicConfig(
    filename=LOG_DIR / "queries.log",
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
)

app = Flask(__name__)
CORS(app)

with POLICIES_PATH.open(encoding="utf-8") as file_handle:
    policies = json.load(file_handle)

retriever = PolicyRetriever(policies)

SARVAM_API_KEY = os.getenv("SARVAM_API_KEY", "").strip()
SARVAM_MODEL = os.getenv("SARVAM_MODEL", "sarvam-m")
client = SarvamAI(api_subscription_key=SARVAM_API_KEY) if (SarvamAI and SARVAM_API_KEY) else None


def build_prompt(mode, docs, query, score):
    if score <= 0:
        return (
            "No relevant policy was found.\n"
            'Respond with: "Please escalate this issue to a human support agent."'
        )

    context = "\n".join(f"{doc['title']}: {doc['content']}" for doc in docs)

    if mode == "strict":
        return (
            "You are a professional customer support assistant.\n"
            "Use ONLY the provided policy context.\n"
            "Do not add extra assumptions.\n"
            f"Context:\n{context}\n"
            f"Customer Issue:\n{query}\n"
            "Give a clear and concise response."
        )
    if mode == "friendly":
        return (
            "You are a polite and empathetic support agent.\n"
            "Use the policy context but respond in a friendly tone.\n"
            f"Context:\n{context}\n"
            f"Customer Issue:\n{query}"
        )

    return f"Context:\n{context}\nCustomer Issue:\n{query}"


def generation_settings(mode):
    if mode == "strict":
        return {"temperature": 0.2, "max_tokens": 150}
    if mode == "friendly":
        return {"temperature": 0.7, "max_tokens": 200}
    return {"temperature": 0.5, "max_tokens": 150}


def fallback_response(query, docs, mode, score):
    if score <= 0:
        return "Please escalate this issue to a human support agent."

    lead = {
        "strict": "Based on the current policy:",
        "friendly": "Here's the most relevant guidance I found:",
    }.get(mode, "Here is the applicable policy guidance:")

    summary = " ".join(f"{doc['title']}: {doc['content']}" for doc in docs[:2])
    return f"{lead} {summary} Customer issue noted: {query}"


def extract_response_text(response):
    choice = response.choices[0]
    message = getattr(choice, "message", None)

    if isinstance(message, dict):
        content = message.get("content")
    else:
        content = getattr(message, "content", None)

    if isinstance(content, list):
        text_parts = [part.get("text", "") for part in content if isinstance(part, dict)]
        return "".join(text_parts).strip() or None

    if content is None:
        return None

    return str(content).strip() or None


def call_sarvam(prompt, settings):
    if not client:
        return None

    response = client.chat.completion(
        model=SARVAM_MODEL,
        messages=[{"role": "user", "content": prompt}],
        temperature=settings["temperature"],
        max_tokens=settings["max_tokens"],
    )
    return extract_response_text(response)


@app.get("/health")
def health_check():
    return jsonify(
        {
            "status": "ok",
            "policy_count": len(policies),
            "provider": "sarvam" if client else "fallback",
            "model": SARVAM_MODEL if client else None,
        }
    )


@app.post("/generate")
def generate_response():
    data = request.get_json(silent=True) or {}
    query = (data.get("query") or "").strip()
    mode = (data.get("mode") or "strict").strip().lower()

    if not query:
        return jsonify({"error": "Query is required."}), 400

    if mode not in {"strict", "friendly", "balanced"}:
        return jsonify({"error": "Mode must be strict, friendly, or balanced."}), 400

    docs, score = retriever.retrieve(query)
    prompt = build_prompt(mode, docs, query, score)
    settings = generation_settings(mode)

    try:
        response_text = call_sarvam(prompt, settings)
        provider = "sarvam" if response_text else "fallback"
    except Exception as exc:  # pragma: no cover
        logging.exception("Sarvam generation failed")
        response_text = None
        provider = f"fallback_after_error:{type(exc).__name__}"

    if not response_text:
        response_text = fallback_response(query, docs, mode, score)

    logging.info(
        "query=%s mode=%s score=%.4f provider=%s docs=%s settings=%s",
        query,
        mode,
        score,
        provider,
        [doc["title"] for doc in docs],
        settings,
    )

    return jsonify(
        {
            "response": response_text,
            "retrieved_docs": docs,
            "prompt_used": prompt,
            "parameters": settings,
            "provider": provider,
            "score": score,
            "retrieval": {
                "reranking_enabled": True,
                "reranker_available": retriever.reranker.available,
                "reranker_model": retriever.reranker.model_name,
            },
        }
    )


@app.post("/evaluate/ragas")
def evaluate_ragas():
    data = request.get_json(silent=True) or {}
    dataset_path = data.get("dataset_path")

    if not dataset_path:
        return jsonify({"error": "dataset_path is required"}), 400

    resolved_path = (
        BASE_DIR / dataset_path
    ).resolve() if not Path(dataset_path).is_absolute() else Path(dataset_path)

    if not resolved_path.exists():
        return jsonify({"error": f"Dataset not found: {resolved_path}"}), 404

    try:
        results = run_ragas_evaluation(
            resolved_path,
            answer_fn=lambda question, mode: _generate_support_response(
                question, mode
            ),
        )
    except RuntimeError as exc:
        return jsonify({"error": str(exc)}), 400
    except Exception:
        logging.exception("RAGAS evaluation failed")
        return jsonify({"error": "Failed to run RAGAS evaluation"}), 500

    return jsonify(
        {
            "dataset_path": str(resolved_path),
            "results": results,
        }
    )


def _generate_support_response(question: str, mode: str = "strict") -> dict:
    """Standalone helper for RAGAS and external callers."""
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
    app.run(host="0.0.0.0", port=5000, debug=True)
