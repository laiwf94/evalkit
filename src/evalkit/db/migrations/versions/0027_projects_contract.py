"""Projects, contract step: ``project_id`` becomes required on every
project-owned table, references ``projects``, and joins the keys that people
and clients choose.

After this revision every row is written with its project by the scoped
session (``evalkit.db.scoped``), so the column loses its database default:
a write that forgot the project fails instead of landing in the default one.

Keys. Names chosen by people (dataset, prompt and annotation queue names, a
firing alert's monitor) are unique per project, and the tables keyed by names
or by ids that clients send (traces and spans, online scores and budgets,
drift monitors and their windows) get the project in front of their primary
key, so two projects can both use the same trace id or monitor name. Tables
keyed by generated ids keep their keys. The response and embedding caches keep
theirs too: making their keys per project is a later change.

PostgreSQL alters the tables in place (``spans`` and ``traces`` are partitioned
by day, and the new primary keys keep ``day``, as a partitioned table's must).
SQLite cannot add a foreign key or a primary key to a table, so each table is
rebuilt from its reflected definition with the changes applied; ``env.py``
turns foreign key enforcement off around migrations on SQLite, as SQLite's
documented procedure for rebuilding a table requires, and checks every
reference afterwards.

Downgrading is refused while any project other than the default one exists:
their rows would collide in the keys this revision widened.

Revision ID: 0027
Revises: 0026
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "0027"
down_revision: str | None = "0026"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

DEFAULT_PROJECT = "default"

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

# Primary keys that get the project in front.
KEYED = {
    "traces": ["day", "trace_id"],
    "spans": ["day", "trace_id", "span_id"],
    "online_scores": ["evaluator", "day", "trace_id", "span_id"],
    "online_budgets": ["evaluator", "day"],
    "drift_monitors": ["name"],
    "drift_windows": ["monitor", "start"],
}

# Unique constraints that get the project in front: (name after, columns
# before, PostgreSQL's name before). Two were created unnamed (``unique=True``).
UNIQUES = {
    "datasets": [
        ("uq_datasets_name_version", ["name", "version"], "uq_datasets_name_version"),
        ("uq_datasets_name_hash", ["name", "content_hash"], "uq_datasets_name_hash"),
    ],
    "prompts": [("uq_prompts_name", ["name"], "prompts_name_key")],
    "annotation_queues": [("uq_annotation_queues_name", ["name"], "annotation_queues_name_key")],
    "alerts": [("uq_alerts_open_key", ["open_key"], "uq_alerts_open_key")],
}

# Indexes for listing a project's rows, newest first.
INDEXES = {
    "matrices": [("ix_matrices_project", ["project_id", "created_at"])],
    "tournaments": [("ix_tournaments_project", ["project_id", "created_at"])],
    "runs": [("ix_runs_project", ["project_id", "created_at"])],
    "judge_calibrations": [("ix_judge_calibrations_project", ["project_id", "created_at"])],
    "generations": [("ix_generations_project", ["project_id", "created_at"])],
    "alert_silences": [("ix_alert_silences_project", ["project_id", "ends_at"])],
}


def _sqlite() -> bool:
    return op.get_context().dialect.name == "sqlite"


def upgrade() -> None:
    # The backfill again, for rows written with an explicit NULL since 0026.
    for table in OWNED:
        op.execute(
            sa.text(f"UPDATE {table} SET project_id = :p WHERE project_id IS NULL").bindparams(  # noqa: S608
                p=DEFAULT_PROJECT
            )
        )
    for table in OWNED:
        if _sqlite():
            _rebuild(table, contract=True)
            continue
        op.alter_column(table, "project_id", nullable=False, server_default=None)
        op.create_foreign_key(
            f"fk_{table}_project", table, "projects", ["project_id"], ["id"], ondelete="RESTRICT"
        )
        if table in KEYED:
            op.drop_constraint(f"{table}_pkey", table, type_="primary")
            op.create_primary_key(f"{table}_pkey", table, ["project_id", *KEYED[table]])
        for name, columns, old_name in UNIQUES.get(table, []):
            op.drop_constraint(old_name, table, type_="unique")
            op.create_unique_constraint(name, table, ["project_id", *columns])
        for name, columns in INDEXES.get(table, []):
            op.create_index(name, table, columns)


def downgrade() -> None:
    others = op.get_bind().execute(
        sa.text("SELECT slug FROM projects WHERE id <> :p ORDER BY slug").bindparams(
            p=DEFAULT_PROJECT
        )
    )
    slugs = [row[0] for row in others]
    if slugs:
        raise RuntimeError(
            "cannot downgrade below revision 0027 while projects other than the default "
            f"exist ({', '.join(slugs)}): their rows would collide in the narrower keys"
        )
    for table in reversed(OWNED):
        if _sqlite():
            _rebuild(table, contract=False)
            continue
        for name, _columns in INDEXES.get(table, []):
            op.drop_index(name, table)
        for name, columns, old_name in UNIQUES.get(table, []):
            op.drop_constraint(name, table, type_="unique")
            op.create_unique_constraint(old_name, table, columns)
        if table in KEYED:
            op.drop_constraint(f"{table}_pkey", table, type_="primary")
            op.create_primary_key(f"{table}_pkey", table, KEYED[table])
        op.drop_constraint(f"fk_{table}_project", table, type_="foreignkey")
        op.alter_column(
            table,
            "project_id",
            nullable=True,
            server_default=sa.text(f"'{DEFAULT_PROJECT}'"),
        )


def _rebuild(table: str, *, contract: bool) -> None:
    """Rebuild a SQLite table as it is, with the project changes applied
    (``contract``) or undone. Batch mode copies the rows across."""
    bind = op.get_bind()
    inspector = sa.inspect(bind)
    reflected = sa.Table(table, sa.MetaData(), autoload_with=bind)

    columns = []
    for c in reflected.columns:
        if c.name == "project_id":
            server_default = None if contract else sa.text(f"'{DEFAULT_PROJECT}'")
            columns.append(
                sa.Column(c.name, c.type, nullable=not contract, server_default=server_default)
            )
        else:
            columns.append(
                sa.Column(c.name, c.type, nullable=c.nullable, server_default=c.server_default)
            )
    # The project first, as the models declare it.
    columns.sort(key=lambda c: c.name != "project_id")

    key = list(inspector.get_pk_constraint(table)["constrained_columns"])
    if table in KEYED:
        key = ["project_id", *KEYED[table]] if contract else list(KEYED[table])
    items: list[sa.schema.SchemaItem] = [sa.PrimaryKeyConstraint(*key)]

    for fk in inspector.get_foreign_keys(table):
        if fk["constrained_columns"] == ["project_id"]:
            continue
        items.append(
            sa.ForeignKeyConstraint(
                fk["constrained_columns"],
                [f"{fk['referred_table']}.{c}" for c in fk["referred_columns"]],
                name=fk.get("name"),
                ondelete=fk.get("options", {}).get("ondelete"),
            )
        )
    if contract:
        items.append(
            sa.ForeignKeyConstraint(
                ["project_id"], ["projects.id"], name=f"fk_{table}_project", ondelete="RESTRICT"
            )
        )

    changed = {tuple(cols): (name, cols) for name, cols, _old in UNIQUES.get(table, [])}
    for uq in inspector.get_unique_constraints(table):
        cols = list(uq["column_names"])
        bare = cols[1:] if cols and cols[0] == "project_id" else cols
        if tuple(bare) in changed:
            name, base = changed[tuple(bare)]
            items.append(
                sa.UniqueConstraint(*(["project_id", *base] if contract else base), name=name)
            )
        else:
            items.append(sa.UniqueConstraint(*cols, name=uq.get("name")))

    new_indexes = {name for name, _cols in INDEXES.get(table, [])}
    for ix in inspector.get_indexes(table):
        if ix["name"] in new_indexes:
            continue
        names = [c for c in ix["column_names"] if c is not None]
        items.append(sa.Index(ix["name"], *names, unique=bool(ix.get("unique"))))
    if contract:
        items.extend(sa.Index(name, *cols) for name, cols in INDEXES.get(table, []))

    copy = sa.Table(table, sa.MetaData(), *columns, *items)
    with op.batch_alter_table(table, copy_from=copy, recreate="always"):
        pass
