# PeopleOS architecture

## System flow

~~~mermaid
flowchart TD
    Employee[Employee / HR / Admin] --> UI[React + TypeScript PeopleOS UI]
    UI -->|/api requests| API[FastAPI + session authorization]
    API --> SQLITE[(SQLite source of truth)]
    API --> PDF[PDF extraction and page-aware chunking]
    PDF --> EMBED[Ollama nomic-embed-text]
    EMBED --> CHROMA[(Persistent ChromaDB)]
    API --> RETRIEVE[Top-k semantic retrieval + threshold]
    CHROMA --> RETRIEVE
    RETRIEVE --> EVIDENCE[Evidence and page citations]
    EVIDENCE --> CHAT[Ollama qwen3:8b]
    CHAT --> VALIDATE[Citation index validation]
    VALIDATE --> ANSWER[Grounded answer]
    VALIDATE --> ESCALATE[HR escalation]
    API --> ANALYTICS[Date-filtered analytics]
    SQLITE --> ANALYTICS
    HR[HR Specialist / Admin] --> AUDIT[Human claim audit]
    AUDIT --> SQLITE
~~~

Development mode sends frontend /api requests through the Vite proxy to FastAPI on localhost port 8000. Ollama is configured at localhost port 11434. Chroma and SQLite persist under data/.

## Request flow

1. Authentication middleware validates the signed session and loads the active account and role.
2. A chat request loads only the selected employee's conversation history when authentication is enabled.
3. Retrieval searches the current Chroma collection using Ollama embeddings and the configured top-k and similarity threshold. Metadata filtering restricts results to documents still present in SQLite.
4. If semantic retrieval is unavailable, lexical retrieval is explicitly labeled and the response explains the fallback.
5. Evidence is passed to the configured generator. Ollama is the default local provider; OpenAI and Gemini remain optional server-side providers.
6. The backend validates the response's citation indices. Invalid citations cause escalation instead of displaying an unsupported answer.
7. Unsupported, sensitive, and individualized-judgment questions are escalated to HR.

## Components

- backend/main.py: FastAPI routes, role checks, PDF lifecycle, chat persistence, analytics, audit records, evaluation, and provider settings.
- backend/auth.py: expiring signed sessions, role checks, and bcrypt password verification. Legacy scrypt password hashes remain verifiable.
- backend/ollama_client.py: local model discovery, embedding requests, chat generation, and provider health.
- backend/vector_store.py: persistent Chroma client, model-specific collections, page-aware metadata, safe upsert/re-index, deletion synchronization, and retrieval thresholds.
- backend/rag.py: PDF text extraction, page-preserving chunking, lexical fallback, and sensitive-topic detection.
- backend/assistant.py: evidence assembly, grounding instructions, citation checks, conservative fallback, and escalation routing.
- backend/db.py: SQLite schema and additive migrations.
- backend/evaluation.py: case-study formulas and scenario data.
- src/App.tsx and src/style.css: PeopleOS workspace, login/setup, Knowledge Base state, analytics, audit workflow, and responsive design.

## Stored data

SQLite remains the source of truth for document records and extracted text, conversation and message history, token and latency values, user accounts, escalations, evaluations, feedback, and human claim audits.

Chroma stores one vector per chunk. Metadata includes document ID/name, source page label and number, chunk ID/index, original chunk text, and upload timestamp. Collections are separated by embedding provider/model. Re-indexing creates or updates the selected model collection; previous collections are retained. Failed embedding work does not remove previously stored vectors.

The database schema adds indexing status/timestamp/model/error fields and expands claim-audit verdicts while preserving existing audit rows. A backup of SQLite and Chroma made before the Ollama migration is under data/backups/pre_ollama_20261107.

## Security boundaries

The local .env contains the signing secret and is not sent to the browser. The first administrator can be created once from the setup page; later setup attempts are rejected. Passwords are bcrypt hashes. Roles are checked by the backend, and employee conversation access is owner-filtered.

The development API binds to 127.0.0.1. Do not expose it publicly without HTTPS, secure cookies, rate limiting, secret management, and deployment-specific access controls. Demo mode without a valid AUTH_SECRET is not a production authorization boundary.

## Analytics and evaluation

Analytics use persisted assistant turns, measured latency, provider token counts, escalations, evaluations, and human-audited claims. Date and interval filters affect database queries. Local Ollama usage has no token invoice; electricity and hardware costs are not estimated. Hosted-provider cost is an estimate from configured input/output token prices.

Automated evaluation measures retrieval and routing behavior. It does not establish factual correctness. Hallucination rate is unavailable until claims are reviewed by an authorized human, and only incorrect or unsupported verdicts count as failures.

## Known limitations

- Ollama generation is non-streaming.
- Scanned PDFs need OCR before ingestion.
- OCR, SSO/MFA, rate limiting, and production deployment controls are not configured.
- Fictional demo policies must be replaced with current approved policy documents before operational use.
