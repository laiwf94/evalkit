"""Repeated-sample summaries on compacted runs: ``run_scores.samples`` and
``run_scores.repeated``.

For a completed run with ``samples`` above 1, ``samples`` holds one metric's
score of every (case, sample) as a cases x samples float64 matrix (case-id
order, NaN where that sample has no score), which the paired two-level
interval of a comparison resamples; ``repeated`` holds the run summary's
pass@k, pass^k, consistency, unstable cases and two-level interval, computed
once at compaction. Both are NULL for runs with one sample per case. Runs
compacted before this revision are compacted again the next time they are
read.

Revision ID: 0021
Revises: 0020
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "0021"
down_revision: str | None = "0020"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.add_column("run_scores", sa.Column("samples", sa.LargeBinary(), nullable=True))
    op.add_column("run_scores", sa.Column("repeated", sa.JSON(), nullable=True))


def downgrade() -> None:
    if op.get_context().dialect.name == "sqlite":
        op.execute("ALTER TABLE run_scores DROP COLUMN repeated")
        op.execute("ALTER TABLE run_scores DROP COLUMN samples")
    else:
        op.drop_column("run_scores", "repeated")
        op.drop_column("run_scores", "samples")
