from alembic import context
from sqlalchemy import Connection, Engine, text

from evalkit.db.models import Base

# Arbitrary constant: every evalkit process uses the same lock id, so replicas
# starting together migrate one at a time instead of racing on CREATE TABLE.
MIGRATION_LOCK_ID = 7_301_482_911


def _check_references(connection: Connection) -> None:
    broken = connection.exec_driver_sql("PRAGMA foreign_key_check").fetchall()
    if broken:
        raise RuntimeError(f"migration left rows whose references are broken: {broken[:5]}")


engine: Engine | None = context.config.attributes.get("engine")
if engine is None:
    raise RuntimeError("run migrations through evalkit.db.upgrade, which supplies the engine")

with engine.connect() as connection:
    postgres = connection.dialect.name == "postgresql"
    sqlite = connection.dialect.name == "sqlite"
    if postgres:
        connection.execute(text("SELECT pg_advisory_lock(:id)"), {"id": MIGRATION_LOCK_ID})
        connection.commit()
    if sqlite:
        # Rebuilding a table (batch mode) drops it, and with enforcement on, a
        # DROP of a referenced table deletes or blocks on the rows that refer to
        # it. SQLite's procedure for schema changes turns enforcement off first
        # (outside a transaction, where the pragma has no effect) and checks the
        # references after; ``_check_references`` below does.
        connection.exec_driver_sql("PRAGMA foreign_keys=OFF")
        connection.commit()
    try:
        context.configure(
            connection=connection,
            target_metadata=Base.metadata,
            render_as_batch=connection.dialect.name == "sqlite",
            compare_type=True,
        )
        with context.begin_transaction():
            context.run_migrations()
            if sqlite:
                _check_references(connection)
    finally:
        if sqlite:
            connection.exec_driver_sql("PRAGMA foreign_keys=ON")
            connection.commit()
        if postgres:
            connection.execute(text("SELECT pg_advisory_unlock(:id)"), {"id": MIGRATION_LOCK_ID})
            connection.commit()
