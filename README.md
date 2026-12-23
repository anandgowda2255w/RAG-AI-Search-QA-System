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

**Answers by meaning (optional).** Two small open models let the app answer ordinary wording and questions in the other language. They run on the CPU and send nothing away. In Docker, set `LOCAL_MODELS=1` in `.env` and rebuild with `docker compose up --build`. Natively:

```sh
pip install -r requirements-local.txt
python -m rag.models.local   # about 270 MB, once
```

Upload documents again afterwards, so that their vectors are stored. `EVIDENCE_MODE=rules` switches the models off.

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
  C --> V[Split the question, drop superseded versions]
  V --> D[Word rules and workflow links]
  D -->|no reliable match| M[Local embeddings and cross-encoder]
  M --> K[Relevance score, near-miss check]
  K --> F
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

### From question to quote

1. **Parts.** "When is X due, and who approves it?" becomes two questions. Each is answered or refused alone, and the reply names the part it could not find.
2. **Versions.** Documents with the same title and different dates of effect are versions. The one in force today answers. The reply lists the older ones, and naming a year asks for that version.
3. **Rules first** (`rules.py`). Set phrases and workflow numbers are exact, instant and need no model.
4. **Meaning second** (`evidence.py`). BM25 and multilingual E5 pick passages, merged by reciprocal rank. Repeated boilerplate counts once. A cross-encoder reads each candidate sentence with the question.
5. **A learned decision.** A logistic model with six weights turns the signals into a relevance score. The strongest signal is how far a sentence stands out from the runner-up. Below the threshold the app refuses.
6. **Near misses.** "Annual leave" and "parental leave" are neighbours to an embedding. `other_kind` spots the same thing with another qualifier, and the cross-encoder lets clear English synonyms through (missing or lost laptop). Deadlines, phone numbers and birth dates must appear in the sentence itself.

![Half of a question answered, the other half named as missing](docs/parts.png)

## Ordinary policies, without workflow numbers

The benchmark below uses templates and shared workflow numbers. To see what happens without them, a [challenge set](evals/challenge/) of 21 fictional policies and 95 questions was written and locked before the search was changed. It has paraphrases, the other language, near-identical deadlines, two versions of a policy, double questions and unanswerable ones. Topics never cross the split.

| 50 held-out questions, 39 answerable | Before | Rules only | Rules and local models |
|---|---:|---:|---:|
| Correct answers | 28.2% | 41.0% | **79.5%** |
| Needless refusals | 61.5% | 53.8% | **12.8%** |
| Correct refusals, 11 questions | 11/11 | 11/11 | 10/11 |
| Wrong answers, all 50 | 3 | 1 | **4** |
| Median time | 3 ms | 2 ms | 135 ms |

The original benchmark did not change: 52/52 answers and 27/28 refusals in every mode.

**What this means.** The old headline hid a weakness: on ordinary text the app refused most answerable questions. The models fix much of that, at the price of one more wrong answer than before in 50. Choose `EVIDENCE_MODE=rules` where a wrong answer is worse than none.

**Where it still fails.** Half of the held-out questions asked in the other language (5 of 10) are missed or wrong. Two wrong answers quote the sentence next to the right one. One unanswerable question about a service bonus got a sentence about an allowance.

**How far to trust it.** The questions and the system have the same author, the policies are fictional and 39 questions are few: the 95% interval for 79.5% is roughly 64% to 89%. The held-out set was run three times: a safety test and a try-out with fresh questions each led to a fix after a run. All runs gave the same result, and no fix was based on a held-out question. In a library of 1,001 passages, the development score was 26 of 34 instead of 27, with a median of 0.3 s.

**Alternatives tried on development questions.** Embeddings alone ranked the right sentence first for 29 of 34, but could not tell when nothing fits. Adding word overlap and answer type as extra signals did not help, so they were left out.

Reproduce with `python -m evals.calibrate` (development questions only), then `python -m evals.challenge dev` and `python -m evals.challenge test`. Set `EVIDENCE_MODE=rules` for the middle column. Reports: [before](reports/challenge-baseline-test.json), [rules](reports/challenge-rules-test.json), [models](reports/challenge-models-test.json).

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

CI checks tests, development Recall@5, MRR@5, exact answers, refusal accuracy, evidence support and Compose startup. A second job repeats the tests with the local models. Keep the locked cases unchanged. For the earlier retrieval experiments install requirements-research.txt and download the local models. Those reports were made with full-size weights, so the smaller files give slightly different numbers. Run `python -m evals.research dense` and `python -m evals.research rerank`. For judge replay start a local compatible server, set LLM_BASE_URL and LLM_MODEL as above, then run `LLM_MAX_TOKENS=16 LLM_TIMEOUT=100 python -m evals.judge`. Experiments overwrite the corresponding reports. To refresh screenshots install Playwright and Chromium, start the keyless demo and run `python evals/browser.py`.

[Demo and interview questions](docs/interview.md) · [Review screen](docs/grade.png) · [Performance](docs/performance.png)

## 日本語概要

日英の社内規程を検索し、根拠となる文書名と原文を回答に添えるシステムです。共通の申請番号で複数文書を結び、期限と例外承認者をまとめて検索できます。合成データのテストでは、日本語26問の Recall@5 が71.15%から100%に向上しました。申請番号のない一般的な規程39問では、ローカルモデルの追加により正答率が28%から79%に向上しました（誤答は50問中3件から4件）。実際の社内文書での精度は未検証です。APIキーなしでデモを実行できます。
