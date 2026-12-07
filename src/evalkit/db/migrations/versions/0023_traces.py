"""Production traces: ingested spans and one summary row per trace and day.

On PostgreSQL both tables are partitioned by range on ``day``, one partition
per UTC day, created when the first span of that day arrives
(``evalkit.traces``). Dropping a day of traces is then dropping two tables, not
deleting millions of rows. SQLite has no partitioning, and there they are
ordinary tables with the same columns and keys.

Revision ID: 0023
Revises: 0022
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "0023"
down_revision: str | None = "0022"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.create_table(
        "traces",
        sa.Column("day", sa.Date(), nullable=False),
        sa.Column("trace_id", sa.String(32), nullable=False),
        sa.Column("service", sa.String(256), nullable=False),
        sa.Column("root_name", sa.String(1024), nullable=True),
        sa.Column("start_ns", sa.BigInteger(), nullable=False),
        sa.Column("end_ns", sa.BigInteger(), nullable=False),
        sa.Column("span_count", sa.Integer(), nullable=False),
        sa.Column("error_count", sa.Integer(), nullable=False),
        sa.Column("input_tokens", sa.BigInteger(), nullable=False),
        sa.Column("output_tokens", sa.BigInteger(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
        sa.PrimaryKeyConstraint("day", "trace_id"),
        postgresql_partition_by="RANGE (day)",
    )
    op.create_index("ix_traces_trace", "traces", ["trace_id"])
    op.create_index("ix_traces_service", "traces", ["service", "start_ns"])
    op.create_table(
        "spans",
        sa.Column("day", sa.Date(), nullable=False),
        sa.Column("trace_id", sa.String(32), nullable=False),
        sa.Column("span_id", sa.String(16), nullable=False),
        sa.Column("parent_span_id", sa.String(16), nullable=True),
        sa.Column("name", sa.String(1024), nullable=False),
        sa.Column("kind", sa.String(16), nullable=False),
        sa.Column("service", sa.String(256), nullable=False),
        sa.Column("scope", sa.String(256), nullable=False),
        sa.Column("start_ns", sa.BigInteger(), nullable=False),
        sa.Column("end_ns", sa.BigInteger(), nullable=False),
        sa.Column("status", sa.String(8), nullable=False),
        sa.Column("status_message", sa.Text(), nullable=False),
        sa.Column("operation", sa.String(256), nullable=True),
        sa.Column("provider", sa.String(256), nullable=True),
        sa.Column("request_model", sa.String(256), nullable=True),
        sa.Column("response_model", sa.String(256), nullable=True),
        sa.Column("input_tokens", sa.Integer(), nullable=True),
        sa.Column("output_tokens", sa.Integer(), nullable=True),
        sa.Column("finish_reasons", sa.JSON(), nullable=True),
        sa.Column("input_text", sa.Text(), nullable=True),
        sa.Column("output_text", sa.Text(), nullable=True),
        sa.Column("messages", sa.JSON(), nullable=True),
        sa.Column("attributes", sa.JSON(), nullable=False),
        sa.Column("resource", sa.JSON(), nullable=False),
        sa.Column("events", sa.JSON(), nullable=False),
        sa.Column("links", sa.JSON(), nullable=False),
        sa.Column("redactions", sa.JSON(), nullable=False),
        sa.Column("ingested_at", sa.DateTime(timezone=True), nullable=False),
        sa.PrimaryKeyConstraint("day", "trace_id", "span_id"),
        postgresql_partition_by="RANGE (day)",
    )
    op.create_index("ix_spans_trace", "spans", ["trace_id"])
    op.create_index("ix_spans_service", "spans", ["service", "start_ns"])


def downgrade() -> None:
    # Dropping a partitioned table drops its partitions.
    op.drop_index("ix_spans_service", table_name="spans")
    op.drop_index("ix_spans_trace", table_name="spans")
    op.drop_table("spans")
    op.drop_index("ix_traces_service", table_name="traces")
    op.drop_index("ix_traces_trace", table_name="traces")
    op.drop_table("traces")
