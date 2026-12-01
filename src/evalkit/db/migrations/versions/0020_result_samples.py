"""Repeated samples: a ``sample`` column on results, their turns, steps and
stages, and case leases.

A run with ``samples = N`` executes every case N times. Each sample is its own
result row, written under its own lease, so the sample index joins the case id
in the unique key of ``results`` and in the primary keys of ``result_turns``,
``result_steps``, ``result_stages`` and ``case_leases``. Existing rows are
sample 0, which is what a run with one sample per case writes.

None of these tables is referenced by another, so rebuilding them on SQLite
(batch mode) cascades nowhere.

Revision ID: 0020
Revises: 0019
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "0020"
down_revision: str | None = "0019"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

# Table, and its primary key after the change, sample before the last column.
_KEYED = (
    ("result_turns", ("run_id", "case_id", "sample", "turn")),
    ("result_steps", ("run_id", "case_id", "sample", "step")),
    ("result_stages", ("run_id", "case_id", "sample", "position")),
    ("case_leases", ("run_id", "case_id", "sample")),
)


def _sample() -> sa.Column[int]:
    return sa.Column("sample", sa.Integer(), nullable=False, server_default="0")


def _unkeyed(table: str) -> sa.Table:
    """``table`` as it is now, without its primary key, for SQLite's rebuild in
    batch mode: reflected with their primary-key flags, the old key columns would
    contradict the new key. Every table here references ``runs``, and only
    ``case_leases`` has an index."""
    reflected = sa.Table(table, sa.MetaData(), autoload_with=op.get_bind())
    extras: list[sa.schema.SchemaItem] = [
        sa.ForeignKeyConstraint(["run_id"], ["runs.id"], ondelete="CASCADE")
    ]
    if table == "case_leases":
        extras.append(sa.Index("ix_case_leases_claimable", "run_id", "done", "position"))
    return sa.Table(
        table,
        sa.MetaData(),
        *(
            sa.Column(c.name, c.type, nullable=c.nullable, server_default=c.server_default)
            for c in reflected.columns
        ),
        *extras,
    )


def upgrade() -> None:
    sqlite = op.get_context().dialect.name == "sqlite"
    with op.batch_alter_table("results") as batch:
        batch.add_column(_sample())
        batch.drop_constraint("uq_results_run_case", type_="unique")
        batch.create_unique_constraint(
            "uq_results_run_case_sample", ["run_id", "case_id", "sample"]
        )
    for table, key in _KEYED:
        if sqlite:
            with op.batch_alter_table(table, copy_from=_unkeyed(table)) as batch:
                batch.add_column(_sample())
                batch.create_primary_key(f"{table}_pkey", list(key))
        else:
            op.add_column(table, _sample())
            op.drop_constraint(f"{table}_pkey", table, type_="primary")
            op.create_primary_key(f"{table}_pkey", table, list(key))


def downgrade() -> None:
    sqlite = op.get_context().dialect.name == "sqlite"
    # Only sample 0 fits the old keys; later samples of repeated runs are dropped.
    for table, key in _KEYED:
        op.execute(sa.text(f"DELETE FROM {table} WHERE sample <> 0"))  # noqa: S608
        old = [c for c in key if c != "sample"]
        if sqlite:
            with op.batch_alter_table(table, copy_from=_unkeyed(table)) as batch:
                batch.create_primary_key(f"{table}_pkey", old)
                batch.drop_column("sample")
        else:
            op.drop_constraint(f"{table}_pkey", table, type_="primary")
            op.create_primary_key(f"{table}_pkey", table, old)
            op.drop_column(table, "sample")
    op.execute(sa.text("DELETE FROM results WHERE sample <> 0"))
    with op.batch_alter_table("results") as batch:
        batch.drop_constraint("uq_results_run_case_sample", type_="unique")
        batch.create_unique_constraint("uq_results_run_case", ["run_id", "case_id"])
        batch.drop_column("sample")
