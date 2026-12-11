# Local Development Runbook

## Prerequisites

Python 3.13, uv, Docker Engine and Docker Compose.

## Bootstrap

```bash
cp .env.example .env
uv sync --all-extras --group dev
docker compose up -d postgres qdrant
uv run python scripts/wait_for_services.py
uv run pytest tests/api/test_health.py tests/unit/test_config.py
uv run uvicorn ragcore.main:app --reload
```

Worker in a second terminal:

```bash
uv run python -m ragcore.worker
```

## Verify a change

```bash
make verify   # CI contract, repository hygiene, Ruff, mypy and pytest
```

On Windows, tests that use PostgreSQL need the Linux `ci` image (psycopg's
async mode cannot use the default Proactor event loop); see
`.github/workflows/ci.yml` for the clean-room invocation.

## Reset disposable state

```bash
docker compose down -v
rm -rf .state
```

Never apply this reset to production paths.
