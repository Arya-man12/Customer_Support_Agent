import { useEffect, useState } from "react";

const modes = [
  { id: "strict", label: "Strict", description: "Policy-only response" },
  { id: "friendly", label: "Friendly", description: "Empathetic guidance" },
  { id: "balanced", label: "Balanced", description: "Middle-ground response" },
];

const starterPrompts = [
  "My package has been delayed for a week. Can I get compensation?",
  "The product arrived damaged. How do I get a replacement?",
  "I want to return an unused item after delivery.",
];

const initialResult = {
  response: "",
  retrieved_docs: [],
  prompt_used: "",
  parameters: null,
  provider: "",
  score: 0,
};

export default function App() {
  const [query, setQuery] = useState(starterPrompts[0]);
  const [mode, setMode] = useState("friendly");
  const [result, setResult] = useState(initialResult);
  const [health, setHealth] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");

  useEffect(() => {
    let active = true;

    async function loadHealth() {
      try {
        const response = await fetch("/api/health");
        if (!response.ok) {
          throw new Error("Health check failed");
        }
        const payload = await response.json();
        if (active) {
          setHealth(payload);
        }
      } catch {
        if (active) {
          setHealth({ status: "offline" });
        }
      }
    }

    loadHealth();
    return () => {
      active = false;
    };
  }, []);

  async function handleSubmit(event) {
    event.preventDefault();
    setLoading(true);
    setError("");

    try {
      const response = await fetch("/api/generate", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ query, mode }),
      });
      const payload = await response.json();

      if (!response.ok) {
        throw new Error(payload.error || "Request failed");
      }

      setResult(payload);
    } catch (err) {
      setError(err.message || "Unexpected error");
    } finally {
      setLoading(false);
    }
  }

  return (
    <main className="page-shell">
      <section className="hero-panel">
        <div className="hero-copy">
          <p className="eyebrow">Customer Support Console</p>
          <h1>Support responses with retrieval-backed policy context.</h1>
          <p className="hero-text">
            A rebuilt frontend for triaging customer issues, previewing retrieved
            policy evidence, and generating agent-ready responses from the Flask
            backend.
          </p>
          <div className="health-row">
            <span className={`health-dot ${health?.status === "ok" ? "live" : "down"}`} />
            <span>
              {health?.status === "ok"
                ? `Backend live • ${health.provider} • ${health.policy_count} policies`
                : "Backend unavailable"}
            </span>
          </div>
        </div>
        <div className="hero-card">
          <p className="card-label">Suggested workflows</p>
          {starterPrompts.map((prompt) => (
            <button key={prompt} className="ghost-prompt" onClick={() => setQuery(prompt)}>
              {prompt}
            </button>
          ))}
        </div>
      </section>

      <section className="workspace">
        <form className="composer" onSubmit={handleSubmit}>
          <label className="field-label" htmlFor="issue">
            Customer issue
          </label>
          <textarea
            id="issue"
            value={query}
            onChange={(event) => setQuery(event.target.value)}
            placeholder="Describe the customer request or complaint..."
            rows={7}
          />

          <div className="mode-grid">
            {modes.map((option) => (
              <button
                key={option.id}
                type="button"
                className={`mode-card ${mode === option.id ? "active" : ""}`}
                onClick={() => setMode(option.id)}
              >
                <strong>{option.label}</strong>
                <span>{option.description}</span>
              </button>
            ))}
          </div>

          <button className="submit-button" type="submit" disabled={loading}>
            {loading ? "Generating..." : "Generate response"}
          </button>

          {error ? <p className="error-text">{error}</p> : null}
        </form>

        <section className="results">
          <div className="response-panel">
            <div className="panel-header">
              <p className="card-label">Generated response</p>
              {result.provider ? <span className="provider-chip">{result.provider}</span> : null}
            </div>
            <p className="response-copy">
              {result.response || "The generated answer will appear here after you submit a query."}
            </p>
            {result.parameters ? (
              <div className="meta-row">
                <span>Temperature {result.parameters.temperature}</span>
                <span>Max tokens {result.parameters.max_tokens}</span>
                <span>Score {result.score.toFixed(2)}</span>
              </div>
            ) : null}
          </div>

          <div className="evidence-panel">
            <p className="card-label">Retrieved policy evidence</p>
            {result.retrieved_docs.length ? (
              result.retrieved_docs.map((doc) => (
                <article key={doc.title} className="evidence-card">
                  <h3>{doc.title}</h3>
                  <p>{doc.content}</p>
                </article>
              ))
            ) : (
              <p className="muted-copy">
                Matching policy documents will appear here for review.
              </p>
            )}
          </div>
        </section>
      </section>
    </main>
  );
}
