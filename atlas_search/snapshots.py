"""Atomic, checksummed snapshots for the derived in-memory index."""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .engine import SearchEngine


SNAPSHOT_FORMAT_VERSION = 1


class InvalidSnapshotError(ValueError):
    """Raised when a snapshot is malformed, stale, or corrupted."""


@dataclass(frozen=True, slots=True)
class SnapshotMetadata:
    format_version: int
    source_revision: int
    checksum: str


class IndexSnapshotStore:
    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)

    @staticmethod
    def _canonical_bytes(state: dict[str, Any]) -> bytes:
        return json.dumps(
            state, ensure_ascii=False, sort_keys=True, separators=(",", ":")
        ).encode("utf-8")

    @classmethod
    def checksum(cls, state: dict[str, Any]) -> str:
        return hashlib.sha256(cls._canonical_bytes(state)).hexdigest()

    def save(self, engine: SearchEngine, source_revision: int) -> SnapshotMetadata:
        state = engine.export_index_state()
        checksum = self.checksum(state)
        payload = {
            "format_version": SNAPSHOT_FORMAT_VERSION,
            "source_revision": source_revision,
            "checksum": checksum,
            "index": state,
        }
        self.path.parent.mkdir(parents=True, exist_ok=True)
        descriptor, temporary_name = tempfile.mkstemp(
            prefix=f".{self.path.name}.", suffix=".tmp", dir=self.path.parent, text=True
        )
        try:
            with os.fdopen(descriptor, "w", encoding="utf-8") as file:
                json.dump(payload, file, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
                file.flush()
                os.fsync(file.fileno())
            os.replace(temporary_name, self.path)
        except Exception:
            try:
                os.unlink(temporary_name)
            except FileNotFoundError:
                pass
            raise
        return SnapshotMetadata(SNAPSHOT_FORMAT_VERSION, source_revision, checksum)

    def load(self, engine: SearchEngine, expected_revision: int) -> SnapshotMetadata:
        if not self.path.exists():
            raise InvalidSnapshotError("snapshot does not exist")
        try:
            with self.path.open("r", encoding="utf-8") as file:
                payload = json.load(file)
            version = int(payload["format_version"])
            revision = int(payload["source_revision"])
            checksum = str(payload["checksum"])
            state = payload["index"]
        except (KeyError, TypeError, ValueError, json.JSONDecodeError) as error:
            raise InvalidSnapshotError("snapshot is malformed") from error
        if version != SNAPSHOT_FORMAT_VERSION:
            raise InvalidSnapshotError(f"unsupported snapshot format version: {version}")
        if revision != expected_revision:
            raise InvalidSnapshotError(
                f"snapshot revision {revision} does not match source revision {expected_revision}"
            )
        if not isinstance(state, dict) or self.checksum(state) != checksum:
            raise InvalidSnapshotError("snapshot checksum mismatch")
        try:
            engine.import_index_state(state)
        except (KeyError, TypeError, ValueError) as error:
            raise InvalidSnapshotError("snapshot index state is invalid") from error
        return SnapshotMetadata(version, revision, checksum)
