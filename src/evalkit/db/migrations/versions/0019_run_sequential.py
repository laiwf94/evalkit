"""What a sequential gate decided about a run: ``runs.sequential``.

Set on runs executed by ``evalkit gate-run``: the baseline, alpha, min_effect
and batch, the decision and the checkpoint it was taken at, each metric's
confidence interval there, and the cases and cost the early stop saved.
Other runs have none.

Revision ID: 0019
Revises: 0018
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "0019"
down_revision: str | None = "0018"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    # A plain ADD COLUMN on both dialects: a batch rebuild of ``runs`` on SQLite
    # would cascade-delete its results (see 0009).
    op.add_column("runs", sa.Column("sequential", sa.JSON(), nullable=True))


def downgrade() -> None:
    if op.get_context().dialect.name == "sqlite":
        op.execute("ALTER TABLE runs DROP COLUMN sequential")
    else:
        op.drop_column("runs", "sequential")
