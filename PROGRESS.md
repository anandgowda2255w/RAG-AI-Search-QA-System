# Project 2 · checkpoint log
1. Baseline 7264532. Python 3.12 baseline 28 passed and 9 PostgreSQL cases skipped without TEST_DATABASE_URL. Added 40 fictional policies and 180 locked questions grouped by topic (60 development, 40 validation, 80 test). Original BM25 numbers in reports/baseline.json. No hosted model calls.
2. Added selectable chunkers, local embeddings with zero-padding to preserve cosine distance in pgvector, Sudachi, graph expansion, reranking and validation experiments. 31 local tests passed, 9 database cases pending. Neural weights and benchmarks running separately.
3. Model gateway, guarded hosted demo, local fallback, bounded LangGraph recovery, graph links, synonym cache, usage and isolation. All 49 tests passed including SQLite and PostgreSQL. Validation ablations in reports. Quality gate uses development cases only.

## Checkpoint 4
Dashboard, browser smoke test, locked synthetic evaluation and 30 local judge decisions. Manual spot check of validation cases ja-01-fact-10, ja-01-multi-12 and ja-01-absent-13 yielded three passes. The multi-hop answer cites policy-01.md and approval-01.md. Neither supplies an overseas phone number. The judge passed the first two and failed the refusal, giving 2/3 agreement. This tiny all-pass sample cannot establish judge reliability.

## Checkpoint 5
Reproducible README, screenshots, interview guide and Compose API citation assertion. Local Docker hit a disk limit. Use the final GitHub Actions run for full-stack verification. No paid APIs used.

## Checkpoint 6
Challenge set of 95 questions on 21 policies without workflow numbers, locked before any change. The released version answered 11 of 39 held-out questions. Question parts, document versions, a two-model evidence search with a six-weight relevance score and a near-miss check raise that to 31 of 39, with 4 wrong answers in 50 (3 before). `rag/models/local.py` had never been committed because `.gitignore` excluded every folder called models; it is now part of the repository and uses ONNX Runtime instead of PyTorch.
