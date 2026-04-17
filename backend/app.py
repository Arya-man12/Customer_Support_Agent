from flask import Flask, request, jsonify
from flask_cors import CORS
import json, logging
from utils.retrieval import PolicyRetriever
from sarvamai import SarvamAI

app = Flask(__name__)
CORS(app)

# Logging setup
logging.basicConfig(filename="logs/queries.log", level=logging.INFO, format="%(asctime)s - %(message)s")

# Load dataset
with open("policies.json") as f:
    policies = json.load(f)

retriever = PolicyRetriever(policies)

# Initialize Sarvam client
client = SarvamAI(api_subscription_key="sk_n0hz84tp_2E826zE6qhBbidAL3wJpvBW7")  # replace with your key

def build_prompt(mode, docs, query, score):
    if score < 0.1:
        return "No relevant policy found.\nRespond with:\n\"Please escalate this issue to a human support agent.\""

    context = "\n".join([f"{d['title']}: {d['content']}" for d in docs])

    if mode == "strict":
        return f"""You are a professional customer support assistant.
Use ONLY the provided policy context.
Do not add extra assumptions.
Context:
{context}
Customer Issue:
{query}
Give a clear and concise response."""
    elif mode == "friendly":
        return f"""You are a polite and empathetic support agent.
Use the policy context but respond in a friendly tone.
Context:
{context}
Customer Issue:
{query}"""
    else:
        return f"Context:\n{context}\nCustomer Issue:\n{query}"

def call_sarvam(prompt, temperature, max_tokens):
    # Use Sarvam's Chat Completion API
    response = client.chat.completion(
        model="sarvam-m",   # <-- specify model type here
        messages=[{"role": "user", "content": prompt}],
        temperature=temperature,
        max_tokens=max_tokens
    )
    return response

@app.route("/generate", methods=["POST"])
def generate_response():
    data = request.json
    query = data.get("query")
    mode = data.get("mode", "strict")

    docs, score = retriever.retrieve(query)
    prompt = build_prompt(mode, docs, query, score)

    if mode == "strict":
        temperature, max_tokens = 0.2, 150
    elif mode == "friendly":
        temperature, max_tokens = 0.7, 200
    else:
        temperature, max_tokens = 0.5, 150

    ai_response = call_sarvam(prompt, temperature, max_tokens)

    # Logging
    logging.info(f"Query: {query} | Mode: {mode} | Docs: {docs} | Prompt: {prompt} | Params: {temperature}, {max_tokens}")

    return jsonify({
        "response": ai_response.choices[0].message["content"],  # extract text
        "retrieved_docs": docs,
        "prompt_used": prompt,
        "parameters": {"temperature": temperature, "max_tokens": max_tokens}
    })

if __name__ == "__main__":
    app.run(port=5000, debug=True)
