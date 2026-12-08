# RAGCore

**Self-hosted document retrieval with scoped access and versioned citations.**

RAGCore gives applications one API for ingesting documents, searching an
authorized knowledge space, and getting bounded context or cited answers.
Use the REST API, typed SDKs or read-only MCP service from your application.

[Run locally](#run-locally) · [Integrate](#integrate) · [Deployment guide](docs/09_OPERATIONS/UNRAID_DEPLOYMENT.md)

![RAGCore dashboard showing source-to-answer stages and demo knowledge spaces](docs/08_UI/screenshots/dashboard.png)

_The dashboard follows document sources, ingestion, retrieval and cited answers.
The screenshots use fictional workspace data and a synthetic retrieval trace._

## From documents to cited evidence

1. **Register and ingest sources.** Use uploads, folders or Git. RAGCore records immutable document versions and processes them through durable ingestion jobs.
2. **Control what applications can search.** Define knowledge spaces and scoped grants. Search only traverses the spaces the caller may use.
3. **Retrieve with provenance.** Combine dense and sparse candidates using reciprocal rank fusion. Use result filters, bounded context packs and versioned citations.
4. **Inspect or answer.** Follow the retrieval trace in Query Lab, or use optional generation to produce a cited answer. Search and context retrieval remain available when generation is unavailable.

![RAGCore Query Lab showing an example query and its synthetic retrieval trace](docs/08_UI/screenshots/query-lab.png)

_Query Lab shows scope and evidence alongside the query. Ranking signals describe result order._ [Screenshot provenance](docs/08_UI/screenshots/README.md)

## Run locally

Python development requires **Python 3.13** and **uv**. Deployment requires Docker Compose and sufficient storage for PostgreSQL, Qdrant, immutable document blobs and parsing/model artifacts.

```bash
git clone https://github.com/Jens-ITWorx/RAGcore.git
cd RAGcore
cp .env.example .env
# Configure independent strong secrets, database credentials and provider settings.
docker compose up --build
```

The app listens on `http://localhost:8088`; MCP uses port `8090`. The stack contains app, worker, MCP, PostgreSQL and Qdrant. The optional `models` profile adds Ollama. State defaults to `.state/`; persist and back it up independently of the checkout.

Configure `RAGCORE_BOOTSTRAP_EMBEDDING_PROVIDER` and `RAGCORE_BOOTSTRAP_EMBEDDING_MODEL` together, or activate a profile through the control plane. Retrieval needs an active compatible embedding profile and an available provider; starting the containers alone does not create a useful corpus. Model changes require an explicit selection/reindex workflow.

For folder/Git sources, mount only the intended corpus read-only into the worker and set `RAGCORE_SOURCE_ROOTS` to its container path. An empty allowlist deliberately disables filesystem-backed sources. Create the workspace/application, issue a scoped service credential, grant its knowledge spaces, ingest content and wait for successful publication before searching.

## Integrate

```python
import os
from ragcore_sdk import RAGCoreClient

# Supply a scoped credential through your environment; never hard-code it.
service_token = os.environ["RAGCORE_SERVICE_TOKEN"]

with RAGCoreClient(base_url="https://ragcore.example.test", token=service_token) as client:
    response = client.search(query="What is the retention policy?")
    for result in response.results:
        print(result.rank, result.citation.source_uri)
```

Install the Python SDK from `sdk/python`; the TypeScript SDK is in `sdk/typescript`. The [REST contract](docs/contracts/openapi.yaml) and [MCP specification](docs/11_MCP/MCP_SPECIFICATION.md) describe supported operations and authentication.

## Troubleshoot an empty result set

| Check | Why it matters |
| --- | --- |
| Ingestion job completed and the document is published | Accepted uploads are not necessarily searchable yet. |
| Active embedding profile and reachable provider | The index must match the selected embedding configuration. |
| Caller has a grant to the intended knowledge space | Search applies authorization rather than exposing the entire corpus. |
| Query filters and source versions | A valid filter can intentionally exclude otherwise relevant documents. |

If optional answer generation is unavailable, use search or context retrieval and inspect the returned citations. Do not replace missing evidence with an uncited answer. Keep PostgreSQL and immutable blobs in the recovery plan; a vector-index backup alone is not a complete source backup.

## Production considerations

Use HTTPS, a deliberately trusted reverse proxy, independent secrets and configured OIDC roles. Keep PostgreSQL and Qdrant private. Production validation rejects weak credentials and unsafe storage/network settings. PostgreSQL and blobs are authoritative; Qdrant is rebuildable. On Unraid, place active database/vector storage on direct pool paths. Review the [deployment guide](docs/09_OPERATIONS/UNRAID_DEPLOYMENT.md), [backup/restore guide](docs/09_OPERATIONS/BACKUP_RESTORE.md) and [security controls](docs/07_SECURITY/SECURITY_CONTROLS.md) before deployment.

The shipped parsing image does not OCR scanned PDFs without a text layer. Model weights and parsing artifacts may need downloads during image construction. This source snapshot is not a claim that experimental ModelForge routes or a particular live deployment have been qualified.

## Development

```bash
uv sync --all-extras --group dev
uv run ruff check src tests
uv run mypy src
uv run pytest
```

Integration tests require disposable PostgreSQL/Qdrant and model services; use the supplied test Compose files rather than production data. [Architecture](docs/01_ARCHITECTURE/SYSTEM_ARCHITECTURE.md) explains module boundaries and data flows.

## Source distribution and licensing

This is the curated public source edition. Reviewed snapshots are published from a dedicated publication branch without private Git history, operational evidence, corpora or credentials.

The package declares **Proprietary** and no repository-wide distribution license has been selected. Public visibility does not grant reuse or redistribution rights. See [licensing status](docs/LICENSING.md); model, dataset and third-party terms must be reviewed separately.
