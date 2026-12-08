"""Job ownership as a first-class, database-level attribute --- and the job a
failed source item is waiting on.

Why a column and not the payload
--------------------------------

``jobs.jobs.payload`` already carried ``workspace_id`` for every operation the
platform enqueues today, and the Control Plane read it from there. A JSON
field is fine for *handler input*; it is the wrong home for the attribute an
authorization decision is made on:

* nothing constrains it --- a payload may omit it, spell it differently, or
  carry a workspace that no longer exists;
* it cannot be indexed for the queries the operator screens actually run
  (recent jobs of one workspace, status counts of one workspace);
* it cannot be made ``NOT NULL``, so "this job has no owner" and "this job's
  owner is unknown" stay indistinguishable at the storage layer --- exactly
  the ambiguity a fail-open ``payload.get("workspace_id") or viewer``
  fallback was built on.

So ownership becomes a real column with a real index, and every ownership
decision (list, count, detail, retry) is a predicate PostgreSQL evaluates,
not a comparison the web layer performs after the rows are already in hand.

Backfill, deliberately fail-closed
----------------------------------

Existing rows are backfilled from ``payload->>'workspace_id'`` **only** when
that value is a syntactically valid UUID *and* names a workspace that really
exists in ``control.workspaces``. Anything else --- missing, malformed, or
pointing at a workspace that was deleted --- is left ``NULL``, which the
runtime treats as *legacy / unscoped*: invisible and immutable for every
workspace-scoped principal, inspectable only by a platform administrator.

Guessing here would be the whole bug in migration form. Assigning an unowned
job to whoever happens to look at it is precisely the cross-tenant leak this
round exists to close, so a job whose owner cannot be established keeps no
owner at all.

The column stays nullable *for legacy rows only*. New jobs cannot be written
without an owner: ``JobService.enqueue`` requires one and
``PostgresJobRepository.enqueue`` writes it, so ``NULL`` can only ever mean
"enqueued before this migration".

Source-item failure provenance
------------------------------

Second, small, related change: ``content.source_items`` gains
``last_failure_job_id``. A terminally failed item is deliberately *not*
re-enqueued by the next sync (its discovered fingerprint is unchanged, so
there is nothing new to apply); recovery runs through retrying the child
ingest job that failed. Until now the registry forgot which job that was the
moment it recorded the failure --- ``mark_item_failed`` cleared
``pending_job_id`` --- which left the Control Plane able to say *that* an item
failed but not *what to retry*.
"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op

revision = "0018_job_workspace_ownership"
down_revision = "0017_source_convergence"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column(
        "jobs",
        sa.Column("workspace_id", sa.Uuid(), nullable=True),
        schema="jobs",
    )
    # Only a payload workspace that is both well formed and real is trusted.
    # ``::uuid`` would raise on a malformed value for the whole statement, so
    # the shape is checked with a regex before the cast is ever attempted.
    op.execute(
        sa.text(
            """
            UPDATE jobs.jobs AS j
               SET workspace_id = (j.payload ->> 'workspace_id')::uuid
             WHERE j.payload ->> 'workspace_id' ~*
                   '^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$'
               AND EXISTS (
                     SELECT 1
                       FROM control.workspaces AS w
                      WHERE w.id = (j.payload ->> 'workspace_id')::uuid
                   )
            """
        )
    )
    op.create_index(
        "ix_jobs_workspace_recent",
        "jobs",
        ["workspace_id", "updated_at"],
        schema="jobs",
    )

    op.add_column(
        "source_items",
        sa.Column("last_failure_job_id", sa.Uuid(), nullable=True),
        schema="content",
    )


def downgrade() -> None:
    op.drop_column("source_items", "last_failure_job_id", schema="content")
    op.drop_index("ix_jobs_workspace_recent", "jobs", schema="jobs")
    op.drop_column("jobs", "workspace_id", schema="jobs")
