# AtlasRAG — case study

## Measured offline baseline
Built an end-to-end hybrid RAG prototype and tested it against 60 manually specified questions on a nine-document fictional company knowledge base. The evaluation covers technical identifiers, routine lookups, multi-document questions, unknown answers, and ambiguity.

| Chunking | Search | Expected-term correctness | Section recall@5 | Section precision@5 | Citation exact-match |
|---|---|---:|---:|---:|---:|
| Fixed | Hybrid | 90.0% | 100% | 21.45% | 100% |
| Fixed | Dense | 90.0% | 100% | 21.45% | 100% |
| Recursive | Hybrid | 90.0% | 100% | 21.45% | 100% |
| Recursive | Dense | 90.0% | 100% | 21.45% | 100% |
| Semantic | Hybrid | 90.0% | 100% | 25.09% | 100% |
| Semantic | Dense | 90.0% | 100% | 24.73% | 100% |

The local extractive faithfulness proxy is 100% among generated claims because they are copied from evidence and checked for literal inclusion. This is **not a measured LLM semantic faithfulness score**. Correctness is based on expected strings or appropriate abstention and cannot measure subtle correctness. Source recall and precision exclude questions without labeled sources. Citation accuracy excludes responses without citation checks; see raw result files for abstention details.

The corpus contains nine synthetic documents, with 26 fixed/recursive or 30 semantic chunks in the bundled run. Semantic chunks yielded a modest section precision improvement, and hybrid and dense tied in answer correctness. Semantic hybrid had a 0.36 percentage-point retrieval precision advantage versus semantic dense on this tiny corpus. This is not evidence of general superiority. The default five-source context is overbroad (~21–25% labeled precision), and incorrect or partially answered cases need review. More realistic documents, a harder held-out corpus, and hosted evaluation are next steps.

## Design decisions
- RRF avoids adding incomparable cosine and BM25 raw scores.
- Dense search captures semantic similarity in hosted mode; BM25 explicitly retains technical identifiers like AUTH_TOKEN_EXPIRED.
- Immutable index generations and a single-process lock prevent stale BM25 from mismatching vector metadata during rebuild.
- Independent per-claim citation judgment prevents unsupported generated text from being returned; an intentional simulated hallucination is rejected.
- An explicit insufficient-evidence path is better than forcing the model to give an answer.

## Interview summary
“I built a hybrid RAG prototype with three chunking strategies, dense search, BM25, weighted RRF, reranking, and citation verification. On a 60-question offline extractive baseline, it reached 90% expected-term correctness and 100% labeled section recall; semantic chunking increased section precision from about 21% to 25%. I separately tested citation rejection with a simulated hallucination and exposed the system through FastAPI and Docker. I would validate the hosted semantic/LLM configuration and harder datasets before making production performance claims.”

## Next experiments
Measure retrieval recall@k, nDCG and exact identifier accuracy before reranking; then compare cross-encoder vs LLM reranking. Tune chunk sizes, RRF weights, and abstention thresholds on development data. Keep an independent held-out set to avoid evaluation leakage. Run hosted evaluation with an independent model and human annotations.
