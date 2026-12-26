"""Run budgets: each project's limits and the cost ledger (``evalkit.budget``).

Both tables are project-owned and created with ``project_id`` in their
primary key, referencing ``projects`` as revision 0027 left every
project-owned table.

Revision ID: 0030
Revises: 0029
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "0030"
down_revision: str | None = "0029"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.create_table(
        "project_budgets",
        sa.Column("project_id", sa.String(32), nullable=False),
        sa.Column("monthly_limit_micros", sa.BigInteger(), nullable=True),
        sa.Column("run_limit_micros", sa.BigInteger(), nullable=True),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
        sa.PrimaryKeyConstraint("project_id"),
        sa.ForeignKeyConstraint(
            ["project_id"], ["projects.id"], name="fk_project_budgets_project", ondelete="RESTRICT"
        ),
    )
    op.create_table(
        "cost_ledger",
        sa.Column("project_id", sa.String(32), nullable=False),
        sa.Column("scope", sa.String(8), nullable=False),
        sa.Column("key", sa.String(32), nullable=False),
        sa.Column("spent_micros", sa.BigInteger(), nullable=False),
        sa.Column("reserved_micros", sa.BigInteger(), nullable=False),
        sa.Column("calls", sa.Integer(), nullable=False),
        sa.Column("refused", sa.Integer(), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
        sa.PrimaryKeyConstraint("project_id", "scope", "key"),
        sa.ForeignKeyConstraint(
            ["project_id"], ["projects.id"], name="fk_cost_ledger_project", ondelete="RESTRICT"
        ),
    )


def downgrade() -> None:
    op.drop_table("cost_ledger")
    op.drop_table("project_budgets")
