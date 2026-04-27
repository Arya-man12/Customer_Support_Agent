# Reranking & RAGAS Enhancement TODO

## Steps:
1. [x] Update `backend/utils/retrieval.py` — add cross-encoder reranking with fallback to heuristic
2. [x] Update `backend/utils/evaluation.py` — add `answer_correctness` and `context_entity_recall` metrics
3. [x] Update `backend/requirements.txt` — add `sentence-transformers`, `ragas`, `datasets`, `openai`
4. [x] Update `backend/app.py` — reflect active reranker in metadata, add `/evaluate/ragas` endpoint
5. [x] Create `backend/eval_dataset.sample.json`
6. [x] Create `backend/run_ragas_eval.py`
7. [ ] Install new dependencies: `pip install -r backend/requirements.txt`
8. [ ] Test retrieval with sample query
9. [ ] Test RAGAS evaluation with sample dataset

