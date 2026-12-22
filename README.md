# PeopleOS — HR Policy Intelligence

PeopleOS is a local-first HR policy assistant. It combines a React and TypeScript workspace, a FastAPI backend, SQLite records, persistent ChromaDB vectors, local Ollama chat and embeddings, role-based sessions, live analytics, claim audits, and escalation workflows.

The included HR policies are fictional academic examples. Replace them with approved current policies before relying on answers. The application is not an employment decision system.

## Architecture

See [ARCHITECTURE.md](ARCHITECTURE.md) for the request flow, components, data model, and data-handling boundaries.

The default local configuration uses Ollama at http://127.0.0.1:11434 with qwen3:8b for generation and nomic-embed-text for embeddings. ChromaDB stores page-aware vectors under data/chroma. SQLite remains the source of truth for documents, conversations, evaluations, audits, and escalations.

## Prerequisites

- Python 3.11 or later
- Node.js and npm
- Ollama installed and running
- Local models: qwen3:8b and nomic-embed-text

Install the required models once:

~~~powershell
ollama pull qwen3:8b
ollama pull nomic-embed-text
ollama list
~~~

If Ollama is stopped, the API remains available in policy-only fallback mode. It labels lexical retrieval explicitly, returns policy excerpts when possible, and escalates unsupported or sensitive questions. It does not claim semantic retrieval is active when embeddings are unavailable.

## Configuration and secure first administrator

Copy the example configuration if the project does not already have a local .env file:

~~~powershell
Copy-Item .env.example .env
~~~

Set a private random signing secret in .env. Do not commit .env or share its value. The local workspace can then be opened at http://localhost:5173; when no account exists, PeopleOS offers a one-time administrator setup screen. The first account is assigned the administrator role, and subsequent setup attempts are rejected.

~~~powershell
$authSecret = python -c "import secrets; print(secrets.token_urlsafe(48))"
$content = Get-Content .env
$content = $content -replace '^AUTH_SECRET=.*$', "AUTH_SECRET=$authSecret"
Set-Content .env $content
~~~

The Ollama defaults are configured in .env.example:

- OLLAMA_BASE_URL=http://127.0.0.1:11434
- OLLAMA_CHAT_MODEL=qwen3:8b
- OLLAMA_EMBEDDING_MODEL=nomic-embed-text
- LLM_PROVIDER=ollama
- EMBEDDING_PROVIDER=ollama

Authentication is enabled only when AUTH_SECRET contains at least 32 characters. Never use a shared or hardcoded production secret. Set AUTH_COOKIE_SECURE=true when serving over HTTPS.

## Start PeopleOS

Open two PowerShell terminals in the project directory.

Terminal 1 — API:

~~~powershell
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m uvicorn backend.main:app --reload --host 127.0.0.1 --port 8000
~~~

Terminal 2 — frontend:

~~~powershell
npm install
npm run dev
~~~

Open the Vite address (normally http://localhost:5173). API documentation is available at http://127.0.0.1:8000/docs.

For a production frontend build:

~~~powershell
npm run build
~~~

## Retrieval and answer flow

1. A PDF is validated, extracted page by page, and split into chunks while preserving page boundaries.
2. The selected embedding provider creates vectors. Ollama embeddings are sent only to the configured local Ollama service.
3. ChromaDB stores each vector with document ID/name, page number, chunk ID/index, original text, and upload timestamp.
4. A question is embedded and searched using configurable top-k and similarity threshold settings.
5. The answer model receives retrieved excerpts and conversation history, with instructions to rely only on evidence and cite source indices.
6. The backend validates citation indices. The UI maps them to the actual document and page cards.
7. Unsupported, sensitive, or individualized questions are routed to HR. If Ollama is unavailable, the assistant uses an explicitly labeled policy-only fallback.

Changing the embedding provider or model requires re-indexing. Settings checks model availability first and rebuilds the selected collection while retaining the prior collection until the new index is usable. SQLite document records remain intact.

## Authentication and roles

Authentication uses expiring signed HTTP-only sessions. Passwords are stored with bcrypt hashes. The first administrator is created through the one-time setup screen. Administrators can provision Employee, HR Specialist, and Administrator accounts.

Backend authorization controls document writes and system settings, HR escalation assignment/resolution, evaluation and claim audits, and employee-owned conversations. Employees can view only their own escalation tickets; HR specialists and administrators can manage the queue. Without AUTH_SECRET, the workspace is in clearly labeled demo mode and the role selector is not a security boundary.

## Knowledge Base and status

The Policy Knowledge Base shows indexed-document count, embedded chunk count, embedding provider/model, last index time, and documents that need re-indexing. PDF upload stores extracted text in SQLite and attempts Chroma embedding. If embedding fails, the document remains available and is marked Lexical fallback.

The status endpoint is GET /api/knowledge/status. The general provider and database status endpoint is GET /api/health.

## Analytics and factual audits

Analytics filters query actual stored conversations, escalations, model tokens, evaluations, and audit records by the chosen dates and interval. Local Ollama token usage is reported, but electricity and hardware costs are not estimated. Hosted-provider costs use configured token prices and are estimates.

Hallucination rate is calculated only from human-audited claims classified as incorrect or unsupported. Claims marked uncertain or requires review are excluded. With no audited claims, the rate is unavailable.

## API map

- Health/configuration: GET /api/health, GET /api/meta
- Sessions and setup: GET /api/auth/session, POST /api/auth/setup, POST /api/auth/login, POST /api/auth/logout
- Admin users: GET and POST /api/admin/users
- Knowledge: GET /api/documents, GET /api/knowledge/status, POST /api/documents/upload, GET /api/documents/search, POST /api/documents/{id}/reindex, DELETE /api/documents/{id}
- Assistant: POST /api/chat, GET /api/conversations, GET /api/conversations/{id}, POST /api/feedback
- Escalations: GET /api/escalations (HR/admin), GET /api/escalations/mine (employee-owned tickets), POST /api/escalations, PATCH /api/escalations/{id} (HR/admin)
- Evaluations: POST /api/evaluation/run, GET /api/evaluation/results, GET /api/evaluation/scenarios, GET /api/evaluation/export
- Analytics and audits: GET /api/analytics/dashboard, GET /api/audits/candidates, GET and POST /api/audits/claims
- Administrator settings: GET and PUT /api/settings/ai, POST /api/provider/health

Protected endpoints require the appropriate signed-in role when authentication is enabled.

## Database, backups, and migrations

SQLite defaults to data/hr_agent.sqlite3. ChromaDB defaults to data/chroma. Additive schema migrations preserve existing conversations and records. Before model re-indexing, a backup was created under data/backups/pre_ollama_20261107; keep backups outside source control and follow the institution's retention rules.

Uploaded PDF files are not retained after extraction, but their text is stored in SQLite. Protect the data directory because it may contain confidential policy content.

## Tests

Install test dependencies and run the backend suite and frontend build:

~~~powershell
python -m pip install -r requirements-dev.txt
python -m pytest -q
npm run build
~~~

The automated suite covers formulas, PDF extraction, Ollama request contracts, Chroma indexing and deletion safety, audit-table migration, administrator bootstrap, API behavior, upload validation, and role permissions. Automated routing checks do not replace human verification of policy claims.

## Current limitations

- Ollama generation is non-streaming.
- Scanned image-only PDFs require OCR before upload.
- Local inference cost in electricity/hardware is not measured.
- Demo policies are fictional and do not represent legal or company guidance.
- Rate limiting, SSO/MFA, organization-specific retention policies, and deployment hardening are not configured.
