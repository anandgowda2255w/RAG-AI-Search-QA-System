# RAG AI Search and Q&A System

RAG型AI検索・質問応答システム

Ask questions about your own PDFs, text files and images, in English or Japanese. Every statement in an answer is checked against a word-for-word quote from your files, and the app is designed to say so when the answer isn't there.

![An answer with its quoted source](docs/answer.jpg)

## Private libraries

Set `RAG_WORKSPACES` in the server's .env file to a JSON object mapping a workspace name to a unique secret key for each library. Use lowercase ASCII names beginning with a letter (up to 40 letters, digits or underscores). Generate each key with `python -c "import secrets; print(secrets.token_urlsafe(32))"`. Enter the assigned key in the sidebar, or send it in the API's Authorization header as a Bearer token. Use HTTPS for remote deployments. An empty configuration denies access.

To grant access to an existing pre-upgrade database, assign its owner the reserved workspace name `legacy`. Other workspaces start empty. Rotate a key by replacing its value under the same name and restarting the services.

## How it works

```mermaid
flowchart LR
  Q[Question] --> G[Guardrails] --> P[Plan searches] --> R[Search and rerank] --> A[Draft claims with quotes] --> V[Verify claims]
  V -->|something is missing| R
  V --> F[Answer with sources]
```

| Part | What it does |
| --- | --- |
| Agent | A LangGraph agent rewrites the question, splits it into searches, and searches again when the first results don't cover it |
| Search | BGE-M3 or Gemini embeddings and BM25 keyword search, merged by rank, then reranked: by the BGE reranker for English questions, and by the chat model for Japanese questions or when Cloudflare isn't set up |
| Images | A vision model describes images so they can be searched, and the original is shown with the answer |
| Grounding | The quote and every number must appear in the source, and a second model call checks each claim |
| Guardrails | Refuses prompt injection, hides suspicious passages, and removes card numbers and API keys |
| Models | Uses free cloud models and moves to the next one when a provider is busy, ending with Ollama on your computer |

## Run it

You need Python 3.12 or newer.

```bash
pip install -r requirements.txt
cp .env.example .env
streamlit run app.py
```

Add at least one free key to `.env`. The file says where to get each one.

| Provider | Used for |
| --- | --- |
| [Gemini](https://aistudio.google.com/apikey) | Answers, images and embeddings |
| [Groq](https://console.groq.com/keys) | Backup for answers and images |
| [Cloudflare Workers AI](https://dash.cloudflare.com) | BGE-M3 embeddings and the BGE reranker (English) |
| [Ollama](https://ollama.com) | Local backup, with no key |

Google may use data sent to Gemini's free tier to improve its products, so use Ollama for private documents. To run fully on Ollama, leave the keys empty and run `ollama pull qwen2.5:3b` and `ollama pull bge-m3`.

### With PostgreSQL and pgvector

```bash
docker compose up
```

This starts the web app on port 8501, the REST API on port 8000 and a pgvector database. Without Docker, documents are kept in a local SQLite file.

## REST API

Start it with `uvicorn api.main:app`. The interactive docs are at `/docs`.

| Request | Does |
| --- | --- |
| `POST /documents` | Add a file |
| `GET /documents` | List files |
| `DELETE /documents/{name}` | Remove a file |
| `POST /ask` | Get an answer with its quotes |

## Where things are

| Folder | Contents |
| --- | --- |
| `rag/agent` | The agent's steps, prompts and graph |
| `rag/guardrails` | Question checks, redaction and grounding |
| `rag/ingestion` | Reading and splitting files |
| `rag/models` | Providers, fallback, embeddings and reranking |
| `rag/retrieval` | Keyword and hybrid search |
| `rag/storage` | SQLite and pgvector |
| `ui`, `api` | Web app and REST API |
| `evals` | Questions that measure the agent on the sample documents |

Run the tests with `pytest` and the evaluation with `python -m evals.run`.
