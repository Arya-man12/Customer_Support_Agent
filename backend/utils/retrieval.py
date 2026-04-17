from rank_bm25 import BM25Okapi

class PolicyRetriever:
    def __init__(self, policies):
        self.policies = policies
        self.corpus = [p["content"] for p in policies]
        self.bm25 = BM25Okapi([doc.split() for doc in self.corpus])

    def retrieve(self, query, top_n=3):
        scores = self.bm25.get_scores(query.split())
        top_indices = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:top_n]
        return [self.policies[i] for i in top_indices], max(scores)
