# Japanese and English policy search

Find the deadline in one policy and the exception approver in another. Each claim links to the document and exact passage. A read-only synthetic library lets you inspect retrieval, refusals and evaluation without a model download or API key.

![Answer with evidence](docs/ask.png)

## Run locally

Use Docker with Compose 2.24 or newer. From the repository root run

```sh
docker compose up
```

Open [Streamlit](http://localhost:8501) and click **Ask sample**, or open [FastAPI docs](http://localhost:8001/docs). The demo includes 40 benchmark documents plus two original samples. Try a two-document question.

```sh
curl -fsS http://localhost:8001/ask -H 'Content-Type: application/json' \
  -d '{"question":"育児休業の提出期限と例外の承認者は？"}'
```

For private libraries, copy `.env.example` to `.env`, run `docker compose run --rm --no-deps api python -m rag.workspaces team`, put the line it prints in `.env` together with your own `POSTGRES_PASSWORD`, and recreate the services with `docker compose up -d --force-recreate`. This disables public demo access. Give the printed key to the users of that library; `.env` holds only its hash. Use the key in the UI or as an HTTP Bearer token. Upload via POST /documents (409 if the name is taken; add `?replace=true` for a new version), list via GET /documents and remove via DELETE /documents/{name}. Keep the PostgreSQL volume private. The default Compose password and loopback ports are for local use.

**Before real use:** put an HTTPS proxy in front of both ports and back up the database volume. The API accepts files up to 25 MB, 1,000 PDF pages and 60 requests a minute per library. A key belongs to a library, not a person: everyone holding it can add and delete documents, and the system cannot tell them apart. To remove someone, issue a new key. The prompt-injection filter is pattern based and will miss some wording, so only upload documents you trust.

## One key for generation

The default is fast sentence extraction. No local generation server is required. To opt into hosted inference on synthetic examples, put these values in the ignored `.env` file and recreate the services.

```dotenv
LLM_API_KEY=<provider-key>
LLM_MODEL=<provider-model-id>
```

Set LLM_PROVIDER explicitly for ambiguous key prefixes, especially DeepSeek or Mistral keys resembling OpenAI keys. The router also recognizes Groq, Gemini, OpenRouter and Anthropic. A custom LLM_BASE_URL must point to a trusted compatible chat endpoint including its API version. The endpoint receives your key. Model support for JSON and images varies. See [.env.example](.env.example) for role overrides. Hosted calls can incur charges. No hosted calls were used for the results below.

Only allowlisted questions in the immutable demo can use hosted generation. History is excluded on that route. Free text and private workspaces stay extractive unless a local model is enabled. For local Ollama set USE_LOCAL_LLM=1 and OLLAMA_MODEL to an installed model, leaving the hosted settings empty. For a native local compatible server set LLM_BASE_URL=http://127.0.0.1:8855/v1 and LLM_MODEL. In Docker use host.docker.internal for the host. Keep private data out of the bundled samples and evaluation files.

## Architecture

```mermaid
flowchart TD
  A[Streamlit or FastAPI] --> B[Workspace and question guards]
  B --> C[Scoped answer cache]
  C --> D[Retrieval and workflow links]
  E[Demo files or private PostgreSQL / SQLite] --> D
  D --> F[Extract quoted sentences]
  D --> G[Optional LangGraph model route]
  G --> H[Check evidence and numbers]
  H -->|bounded retry| D
  G -->|provider error| F
  H --> I[Cited answer or refusal]
  F --> I
  I --> J[Timing and usage trace]
```

Graph retrieval expands lexical matches through shared workflow identifiers across documents. This is a small explicit graph without LLM-generated communities. EXCERPT_SEARCH controls extraction retrieval and SEARCH_MODE controls agent retrieval. Before quoting, `rag/retrieval/subject.py` checks that a sentence, its heading, its document title or a document linked by workflow number names the subject of the question. Without that match the answer is a refusal, even when the sentence has the right form, such as another policy's deadline. The check compares words, so an unlisted synonym (“parental” for “childcare”) is refused too. The bounded in-memory cache uses conservative synonym rules, workspace, corpus revision and model context. It skips follow-up histories and does not recognize arbitrary paraphrases. Traces record stage timings, calls and estimated yen per answer. Set INPUT_JPY_PER_MILLION and OUTPUT_JPY_PER_MILLION for provider pricing. Unknown remote costs remain null. Local cost measures API spend only.

## Locked synthetic results

The [benchmark](evals/cases.json) contains 90 Japanese and 90 English questions split by topic into 60 development, 40 validation and 80 test cases. [Test results](reports/quality-test.json) compare the original BM25 retriever with workflow expansion on the same 40 documents. Recall averages the fraction of required document–quote pairs retrieved per answerable question. MRR uses the first matching passage in the top five.

| Test metric | Original BM25 | Graph |
|---|---:|---:|
| Recall@5, 52 answerable | 74.04% | 100% |
| Japanese Recall@5, 26 | 71.15% | 100% |
| English Recall@5, 26 | 76.92% | 100% |
| MRR@5 | 0.8558 | 0.9231 |
| Retrieval time for 52 queries | 0.113 s | 0.204 s |

The extractive route matched the complete expected evidence set on 52/52 answerable cases and refused 27/28 negatives. It answered one ambiguous English question incorrectly. All 67 claims were literal quotes. **66/67 matched the expected evidence** (98.51% faithfulness proxy). Literal citation alone cannot guarantee relevance. Offline p95 was 45 ms excluding HTTP, model generation and UI. No baseline generation metrics were collected.

![Evaluation](docs/evaluation.png)

### Why this retriever

[Validation runs](reports/) used 28 answerable queries. Times include ranking and any lazy initialization inside the scoring loop. They exclude preprocessing such as building document vectors.

| Strategy | Recall@5 | JA Recall@5 | MRR@5 | Seconds |
|---|---:|---:|---:|---:|
| BM25 | .6786 | .6786 | .7857 | .031 |
| Rewrite | .6786 | .6786 | .7857 | .122 |
| Sudachi | .6964 | .6786 | .7857 | 2.485 |
| E5 dense | .9107 | .8214 | .8690 | 5.702 |
| Hybrid fusion | .7857 | .6786 | .8155 | 4.312 |
| Japanese cross-encoder | .7321 | .6786 | .8214 | 163.471 |
| Workflow graph | 1.0000 | 1.0000 | .8929 | 1.326 |

Fixed and semantic chunks each reached .6786 recall, section and sentence chunks each reached .6429. The graph won on this structured corpus. Repeated templates, explicit identifiers and domain-specific intent rules give it an advantage. Retest on unseen writing styles before deployment. Answers can mix languages.

[Multilingual E5 small](https://huggingface.co/intfloat/multilingual-e5-small) and the [Japanese reranker](https://huggingface.co/hotchpotch/japanese-reranker-xsmall-v2) are MIT-licensed CPU options. The local [Qwen3.5-0.8B](https://huggingface.co/Qwen/Qwen3.5-0.8B) judge (Apache 2.0, Q4_K_M via llama.cpp) passed 22 of [30 validation answers](reports/judge.json). In [three human spot checks](PROGRESS.md), it agreed twice and incorrectly failed a valid refusal. All human ratings were passes. This sample is too small for calibration. The judge is advisory. Hosted generation quality and latency remain unmeasured.

![Evidence explorer](docs/evidence.png)

## Reproduce

Use Python 3.12 in a virtual environment. Point TEST_DATABASE_URL at a disposable pgvector database for database tests.

```sh
pip install -r requirements.txt
python -m pytest -q
python -m evals.quality --gate
python -m evals.research lexical
python -m evals.quality validation
# Only for a frozen release
python -m evals.quality test
```

CI checks tests, development Recall@5, MRR@5, exact answers, refusal accuracy, evidence support and Compose startup. Keep the locked cases unchanged. For optional experiments install requirements-research.txt and set EMBED_PATH and RERANK_PATH to local snapshots of the linked models. Run `python -m evals.research dense` and `python -m evals.research rerank`. For judge replay start a local compatible server, set LLM_BASE_URL and LLM_MODEL as above, then run `LLM_MAX_TOKENS=16 LLM_TIMEOUT=100 python -m evals.judge`. Experiments overwrite the corresponding reports. To refresh screenshots install Playwright and Chromium, start the keyless demo and run `python evals/browser.py`.

[Demo and interview questions](docs/interview.md) · [Review screen](docs/grade.png) · [Performance](docs/performance.png)

## 日本語概要

日英の社内規程を検索し、根拠となる文書名と原文を回答に添えるシステムです。共通の申請番号で複数文書を結び、期限と例外承認者をまとめて検索できます。合成データのテストでは、日本語26問の Recall@5 が71.15%から100%に向上しました。実際の社内文書での精度は未検証です。APIキーなしでデモを実行できます。
