"""The audit log, and the response and embedding caches keyed per project.

``audit_log`` holds one entry per audited transaction (``evalkit.audit``). It
is not project-owned: changes such as creating a project or a user belong to
no project, so ``project_id`` is nullable, and reads always name the project.

The caches get ``project_id`` in front of their primary key and their
least-recently-used index, as revision 0027 did for the tables keyed by names
that clients choose. Existing entries keep their keys in the project they were
written in. PostgreSQL alters the keys in place; SQLite cannot change a primary
key, so each table is rebuilt from its reflected definition (``env.py`` turns
foreign key enforcement off around migrations on SQLite and checks every
reference afterwards).

Downgrading is refused while two projects hold an entry under the same key,
since the narrower key cannot hold both.

Revision ID: 0031
Revises: 0030
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "0031"
down_revision: str | None = "0030"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

CACHES = {
    "response_cache": "ix_response_cache_last_used",
    "embedding_cache": "ix_embedding_cache_last_used",
}


def _sqlite() -> bool:
    return op.get_context().dialect.name == "sqlite"


def upgrade() -> None:
    op.create_table(
        "audit_log",
        sa.Column(
            "id",
            sa.BigInteger().with_variant(sa.Integer(), "sqlite"),
            primary_key=True,
            autoincrement=True,
        ),
        sa.Column("project_id", sa.String(32), nullable=True),
        sa.Column("at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("actor_kind", sa.String(16), nullable=False),
        sa.Column("actor_id", sa.String(32), nullable=True),
        sa.Column("actor", sa.String(254), nullable=False),
        sa.Column("key_id", sa.String(16), nullable=True),
        sa.Column("via", sa.String(16), nullable=False),
        sa.Column("action", sa.String(128), nullable=False),
        sa.Column("request_id", sa.String(64), nullable=True),
        sa.Column("changes", sa.JSON(), nullable=False),
        sa.ForeignKeyConstraint(
            ["project_id"], ["projects.id"], name="fk_audit_log_project", ondelete="RESTRICT"
        ),
    )
    op.create_index("ix_audit_log_project", "audit_log", ["project_id", "id"])
    for table, index in CACHES.items():
        _rekey(table, index, ["project_id", "key"])


def downgrade() -> None:
    for table in CACHES:
        shared = op.get_bind().scalar(
            sa.text(
                f"SELECT count(*) FROM (SELECT key FROM {table} GROUP BY key "  # noqa: S608
                "HAVING count(*) > 1) AS shared"
            )
        )
        if shared:
            raise RuntimeError(
                f"cannot downgrade below revision 0031: {shared} keys of {table} are held "
                "by more than one project; sweep the cache first"
            )
    for table, index in CACHES.items():
        _rekey(table, index, ["key"])
    op.drop_index("ix_audit_log_project", "audit_log")
    op.drop_table("audit_log")


def _rekey(table: str, index: str, key: list[str]) -> None:
    lru = ["last_used_at", *key]
    if not _sqlite():
        op.drop_constraint(f"{table}_pkey", table, type_="primary")
        op.create_primary_key(f"{table}_pkey", table, key)
        op.drop_index(index, table)
        op.create_index(index, table, lru)
        return
    bind = op.get_bind()
    inspector = sa.inspect(bind)
    reflected = sa.Table(table, sa.MetaData(), autoload_with=bind)
    columns = [
        sa.Column(c.name, c.type, nullable=c.nullable, server_default=c.server_default)
        for c in reflected.columns
    ]
    items: list[sa.schema.SchemaItem] = [sa.PrimaryKeyConstraint(*key)]
    for fk in inspector.get_foreign_keys(table):
        items.append(
            sa.ForeignKeyConstraint(
                fk["constrained_columns"],
                [f"{fk['referred_table']}.{c}" for c in fk["referred_columns"]],
                name=fk.get("name"),
                ondelete=fk.get("options", {}).get("ondelete"),
            )
        )
    for ix in inspector.get_indexes(table):
        if ix["name"] == index:
            continue
        names = [c for c in ix["column_names"] if c is not None]
        items.append(sa.Index(ix["name"], *names, unique=bool(ix.get("unique"))))
    items.append(sa.Index(index, *lru))
    copy = sa.Table(table, sa.MetaData(), *columns, *items)
    with op.batch_alter_table(table, copy_from=copy, recreate="always"):
        pass
