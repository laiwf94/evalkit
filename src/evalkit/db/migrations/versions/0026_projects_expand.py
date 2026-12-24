"""Projects, expand step: a ``projects`` table with the default project, and a
``project_id`` column on every project-owned table, backfilled to it.

Expand then contract. This revision only adds: the new column is nullable and
defaults to ``default`` on the database side, so code that does not know about
projects keeps working against it, and every row it writes lands in the
default project. Revision 0027 (contract) then makes the column required, adds
its foreign key and puts the project into the keys.

The backfill costs no table rewrite. A column added with a constant default is
filled in place for existing rows (PostgreSQL 11 and later keep the default in
the catalogue; SQLite reads it from the schema), so the ``UPDATE`` below finds
nothing to do on a database that went through this revision normally. Revision
0027 runs it again before making the column required, for rows written with an
explicit NULL between the two steps.

``rate_limits`` is not project-owned: a provider's quota belongs to the
operator's account, which every project's runs draw on.

Revision ID: 0026
Revises: 0025
"""

from collections.abc import Sequence
from datetime import UTC, datetime

import sqlalchemy as sa
from alembic import op

revision: str = "0026"
down_revision: str | None = "0025"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

DEFAULT_PROJECT = "default"

# Every project-owned table, parents before children.
OWNED = (
    "datasets",
    "dataset_cases",
    "matrices",
    "tournaments",
    "runs",
    "results",
    "result_turns",
    "result_steps",
    "result_stages",
    "run_aggregates",
    "run_metric_aggregates",
    "run_latency_buckets",
    "run_scores",
    "case_leases",
    "run_workers",
    "response_cache",
    "judge_calibrations",
    "prompts",
    "prompt_versions",
    "prompt_labels",
    "embedding_cache",
    "generations",
    "case_drafts",
    "annotation_queues",
    "annotation_tasks",
    "annotation_assignments",
    "traces",
    "spans",
    "online_scores",
    "online_budgets",
    "drift_monitors",
    "drift_windows",
    "alerts",
    "alert_deliveries",
    "alert_silences",
)


def upgrade() -> None:
    projects = op.create_table(
        "projects",
        sa.Column("id", sa.String(32), nullable=False),
        sa.Column("slug", sa.String(64), nullable=False),
        sa.Column("name", sa.String(128), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint("slug", name="uq_projects_slug"),
    )
    op.bulk_insert(
        projects,
        [
            {
                "id": DEFAULT_PROJECT,
                "slug": DEFAULT_PROJECT,
                "name": "Default",
                "created_at": datetime.now(UTC),
            }
        ],
    )
    for table in OWNED:
        op.add_column(
            table,
            sa.Column(
                "project_id",
                sa.String(32),
                nullable=True,
                server_default=sa.text(f"'{DEFAULT_PROJECT}'"),
            ),
        )
    for table in OWNED:
        op.execute(
            sa.text(f"UPDATE {table} SET project_id = :p WHERE project_id IS NULL").bindparams(  # noqa: S608
                p=DEFAULT_PROJECT
            )
        )


def downgrade() -> None:
    for table in reversed(OWNED):
        op.drop_column(table, "project_id")
    op.drop_table("projects")
