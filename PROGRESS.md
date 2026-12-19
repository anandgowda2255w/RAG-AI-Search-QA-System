# Project 2 · checkpoint log
1. Baseline 7264532. Python 3.12 baseline 28 passed and 9 PostgreSQL cases skipped without TEST_DATABASE_URL. Added 40 fictional policies and 180 locked questions grouped by topic (60 development, 40 validation, 80 test). Original BM25 numbers in reports/baseline.json. No hosted model calls.
2. Added selectable chunkers, local embeddings with zero-padding to preserve cosine distance in pgvector, Sudachi, graph expansion, reranking and validation experiments. 31 local tests passed, 9 database cases pending. Neural weights and benchmarks running separately.
