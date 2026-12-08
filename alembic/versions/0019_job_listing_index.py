"""The index the operator jobs listing actually queries on.

Migration 0018 made ownership a real column and indexed
``(workspace_id, updated_at)`` --- exactly right for "the most recent jobs of
one workspace", which is all the screen could ask for at the time, because it
read a bounded page and then filtered it in Python.

That filtering is now a predicate: status (and operation) travel into the same
``WHERE`` as the ownership scope, so the query can have to look at every job a
workspace has ever enqueued before it finds the page the operator asked for.
``(workspace_id, status, updated_at)`` keeps that a range scan over just the
matching status, still in the order the listing sorts by.

``operation`` stays out of the index on purpose: it has two distinct values in
this runtime (``ingest_upload``, ``sync_source``), so as a fourth column it
would add write cost without narrowing anything the first three have not.
"""

from __future__ import annotations

from alembic import op

revision = "0019_job_listing_index"
down_revision = "0018_job_workspace_ownership"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_index(
        "ix_jobs_workspace_status_recent",
        "jobs",
        ["workspace_id", "status", "updated_at"],
        schema="jobs",
    )


def downgrade() -> None:
    op.drop_index("ix_jobs_workspace_status_recent", "jobs", schema="jobs")
