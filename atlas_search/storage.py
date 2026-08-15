"""Document persistence backends.

PostgreSQL is the production authority. JSON remains available for fixtures,
offline demos, and one-time bootstrap imports.
"""

from __future__ import annotations

import json
import os
import tempfile
from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Protocol

from .models import Document


class DocumentStore(Protocol):
    def load(self) -> list[Document]: ...
    def upsert(self, document: Document) -> int: ...
    def delete(self, document_id: int) -> tuple[bool, int]: ...
    def revision(self) -> int: ...


class JSONDocumentStore:
    """Load and atomically save documents in a human-readable JSON file."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)

    def load(self) -> list[Document]:
        if not self.path.exists():
            return []
        with self.path.open("r", encoding="utf-8") as file:
            payload = json.load(file)
        if not isinstance(payload, list):
            raise TypeError("Document store must contain a JSON array")
        return [Document.from_dict(item) for item in payload]

    def save(self, documents: Iterable[Document]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        payload = [document.to_dict() for document in sorted(documents, key=lambda d: d.id)]

        file_descriptor, temporary_name = tempfile.mkstemp(
            prefix=f".{self.path.name}.",
            suffix=".tmp",
            dir=self.path.parent,
            text=True,
        )
        try:
            with os.fdopen(file_descriptor, "w", encoding="utf-8") as file:
                json.dump(payload, file, ensure_ascii=False, indent=2)
                file.write("\n")
                file.flush()
                os.fsync(file.fileno())
            os.replace(temporary_name, self.path)
        except Exception:
            try:
                os.unlink(temporary_name)
            except FileNotFoundError:
                pass
            raise


class PostgreSQLDocumentStore:
    """Authoritative PostgreSQL store with a monotonic collection revision."""

    def __init__(self, dsn: str) -> None:
        if not dsn:
            raise ValueError("PostgreSQL DSN cannot be empty")
        self.dsn = dsn

    @contextmanager
    def _connection(self) -> Iterator[Any]:
        try:
            import psycopg
        except ImportError as error:  # pragma: no cover - depends on optional runtime
            raise RuntimeError("Install atlas-search[production] to use PostgreSQL") from error
        with psycopg.connect(self.dsn) as connection:
            yield connection

    def initialize(self) -> None:
        with self._connection() as connection, connection.cursor() as cursor:
            cursor.execute(
                """
                CREATE TABLE IF NOT EXISTS atlas_documents (
                    id BIGINT PRIMARY KEY,
                    university TEXT NOT NULL,
                    program TEXT NOT NULL,
                    description TEXT NOT NULL DEFAULT '',
                    city TEXT NOT NULL,
                    language TEXT NOT NULL,
                    degree TEXT NOT NULL,
                    tuition_usd INTEGER CHECK (tuition_usd IS NULL OR tuition_usd >= 0),
                    scholarship_available BOOLEAN NOT NULL DEFAULT FALSE,
                    university_type TEXT NOT NULL DEFAULT 'Unknown',
                    updated_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP
                )
                """
            )
            cursor.execute(
                """
                CREATE TABLE IF NOT EXISTS atlas_metadata (
                    singleton BOOLEAN PRIMARY KEY DEFAULT TRUE CHECK (singleton),
                    revision BIGINT NOT NULL DEFAULT 0
                )
                """
            )
            cursor.execute(
                "INSERT INTO atlas_metadata (singleton, revision) VALUES (TRUE, 0) "
                "ON CONFLICT (singleton) DO NOTHING"
            )

    def load(self) -> list[Document]:
        with self._connection() as connection, connection.cursor() as cursor:
            cursor.execute(
                "SELECT id, university, program, description, city, language, degree, "
                "tuition_usd, scholarship_available, university_type "
                "FROM atlas_documents ORDER BY id"
            )
            return [Document(*row) for row in cursor.fetchall()]

    def load_shard(self, shard_id: int, shard_count: int) -> list[Document]:
        if shard_count < 1 or not 0 <= shard_id < shard_count:
            raise ValueError("invalid shard configuration")
        with self._connection() as connection, connection.cursor() as cursor:
            cursor.execute(
                "SELECT id, university, program, description, city, language, degree, "
                "tuition_usd, scholarship_available, university_type "
                "FROM atlas_documents WHERE MOD(id, %s) = %s ORDER BY id",
                (shard_count, shard_id),
            )
            return [Document(*row) for row in cursor.fetchall()]

    def get(self, document_id: int) -> Document | None:
        with self._connection() as connection, connection.cursor() as cursor:
            cursor.execute(
                "SELECT id, university, program, description, city, language, degree, "
                "tuition_usd, scholarship_available, university_type "
                "FROM atlas_documents WHERE id = %s",
                (document_id,),
            )
            row = cursor.fetchone()
            return Document(*row) if row else None

    @staticmethod
    def _bump_revision(cursor: Any) -> int:
        cursor.execute(
            "UPDATE atlas_metadata SET revision = revision + 1 WHERE singleton = TRUE "
            "RETURNING revision"
        )
        return int(cursor.fetchone()[0])

    def upsert(self, document: Document) -> int:
        values = document.to_dict()
        with self._connection() as connection, connection.cursor() as cursor:
            cursor.execute(
                """
                INSERT INTO atlas_documents (
                    id, university, program, description, city, language, degree,
                    tuition_usd, scholarship_available, university_type
                ) VALUES (
                    %(id)s, %(university)s, %(program)s, %(description)s, %(city)s,
                    %(language)s, %(degree)s, %(tuition_usd)s,
                    %(scholarship_available)s, %(university_type)s
                )
                ON CONFLICT (id) DO UPDATE SET
                    university = EXCLUDED.university,
                    program = EXCLUDED.program,
                    description = EXCLUDED.description,
                    city = EXCLUDED.city,
                    language = EXCLUDED.language,
                    degree = EXCLUDED.degree,
                    tuition_usd = EXCLUDED.tuition_usd,
                    scholarship_available = EXCLUDED.scholarship_available,
                    university_type = EXCLUDED.university_type,
                    updated_at = CURRENT_TIMESTAMP
                """,
                values,
            )
            return self._bump_revision(cursor)

    def bulk_upsert(self, documents: Iterable[Document]) -> tuple[int, int]:
        source = list(documents)
        if not source:
            return 0, self.revision()
        query = """
            INSERT INTO atlas_documents (
                id, university, program, description, city, language, degree,
                tuition_usd, scholarship_available, university_type
            ) VALUES (
                %(id)s, %(university)s, %(program)s, %(description)s, %(city)s,
                %(language)s, %(degree)s, %(tuition_usd)s,
                %(scholarship_available)s, %(university_type)s
            )
            ON CONFLICT (id) DO UPDATE SET
                university = EXCLUDED.university,
                program = EXCLUDED.program,
                description = EXCLUDED.description,
                city = EXCLUDED.city,
                language = EXCLUDED.language,
                degree = EXCLUDED.degree,
                tuition_usd = EXCLUDED.tuition_usd,
                scholarship_available = EXCLUDED.scholarship_available,
                university_type = EXCLUDED.university_type,
                updated_at = CURRENT_TIMESTAMP
        """
        with self._connection() as connection, connection.cursor() as cursor:
            cursor.executemany(query, [document.to_dict() for document in source])
            return len(source), self._bump_revision(cursor)

    def delete(self, document_id: int) -> tuple[bool, int]:
        with self._connection() as connection, connection.cursor() as cursor:
            cursor.execute("DELETE FROM atlas_documents WHERE id = %s", (document_id,))
            if cursor.rowcount == 0:
                return False, self.revision()
            return True, self._bump_revision(cursor)

    def revision(self) -> int:
        with self._connection() as connection, connection.cursor() as cursor:
            cursor.execute("SELECT revision FROM atlas_metadata WHERE singleton = TRUE")
            row = cursor.fetchone()
            return int(row[0]) if row else 0

    def seed_if_empty(self, documents: Iterable[Document]) -> bool:
        """Import bootstrap data once without making JSON an ongoing authority."""
        source = list(documents)
        if not source:
            return False
        with self._connection() as connection, connection.cursor() as cursor:
            cursor.execute("SELECT EXISTS (SELECT 1 FROM atlas_documents)")
            if cursor.fetchone()[0]:
                return False
            for document in source:
                values = document.to_dict()
                cursor.execute(
                    """
                    INSERT INTO atlas_documents (
                        id, university, program, description, city, language, degree,
                        tuition_usd, scholarship_available, university_type
                    ) VALUES (
                        %(id)s, %(university)s, %(program)s, %(description)s, %(city)s,
                        %(language)s, %(degree)s, %(tuition_usd)s,
                        %(scholarship_available)s, %(university_type)s
                    )
                    """,
                    values,
                )
            self._bump_revision(cursor)
            return True
