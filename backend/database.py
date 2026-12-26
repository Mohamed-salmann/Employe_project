"""SQLite database setup (SQLAlchemy 2.0)."""

from __future__ import annotations

import logging
from pathlib import Path

from sqlalchemy import create_engine, event, inspect, text
from sqlalchemy.engine import Engine
from sqlalchemy.orm import DeclarativeBase, sessionmaker
from sqlalchemy.pool import StaticPool

logger = logging.getLogger(__name__)


class Base(DeclarativeBase):
    pass


class Database:
    """Owns the SQLAlchemy engine + session factory for one SQLite database."""

    def __init__(self, db_path: str | Path) -> None:
        raw = str(db_path)
        if raw.startswith("sqlite:"):
            url = raw
        else:
            url = f"sqlite:///{Path(raw).as_posix()}"
        self.url = url
        connect_args = {"check_same_thread": False}
        engine_kwargs: dict = {"connect_args": connect_args, "future": True}
        if url in {"sqlite://", "sqlite:///:memory:"}:
            engine_kwargs["poolclass"] = StaticPool
        self.engine: Engine = create_engine(url, **engine_kwargs)

        @event.listens_for(self.engine, "connect")
        def _set_sqlite_pragmas(dbapi_connection, _connection_record):  # pragma: no cover - driver hook
            cursor = dbapi_connection.cursor()
            try:
                cursor.execute("PRAGMA foreign_keys=ON")
                cursor.execute("PRAGMA busy_timeout=5000")
                if ":memory:" not in url:
                    cursor.execute("PRAGMA journal_mode=WAL")
                    cursor.execute("PRAGMA synchronous=NORMAL")
            finally:
                cursor.close()

        self.SessionLocal = sessionmaker(
            bind=self.engine, autoflush=False, expire_on_commit=False, future=True
        )

    def create_all(self) -> None:
        import models  # noqa: F401  (registers ORM tables on Base.metadata)

        Base.metadata.create_all(self.engine)
        self._add_missing_columns()

    def _add_missing_columns(self) -> None:
        """Bring tables created by an older version up to date (additive only).

        ``create_all`` never alters existing tables, so a database created before
        a nullable column was introduced would fail on every INSERT.
        """
        inspector = inspect(self.engine)
        quote = self.engine.dialect.identifier_preparer.quote
        for table in Base.metadata.sorted_tables:
            existing = {column["name"] for column in inspector.get_columns(table.name)}
            for column in table.columns:
                if column.name in existing:
                    continue
                if not column.nullable:
                    raise RuntimeError(
                        f"Database table '{table.name}' lacks required column '{column.name}'; it needs a manual migration."
                    )
                column_type = column.type.compile(self.engine.dialect)
                with self.engine.begin() as connection:
                    connection.execute(
                        text(f"ALTER TABLE {quote(table.name)} ADD COLUMN {quote(column.name)} {column_type}")
                    )
                logger.warning("Database upgraded: added %s.%s", table.name, column.name)

    def session(self):
        return self.SessionLocal()

    def dispose(self) -> None:
        self.engine.dispose()
