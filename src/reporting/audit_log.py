"""Append-only SHA-256 hash-chained JSONL audit log for cases and moderator actions."""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


class AuditLogger:
    def __init__(self, log_path: str | Path = "artifacts/audit/audit_log.jsonl") -> None:
        self.log_path = Path(log_path)

    def _last_hash(self) -> str:
        if not self.log_path.exists():
            return "GENESIS"
        lines = [ln for ln in self.log_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        if not lines:
            return "GENESIS"
        try:
            return str(json.loads(lines[-1]).get("entry_hash", "GENESIS"))
        except json.JSONDecodeError:
            return "GENESIS"

    def record(self, event_type: str, case_id: str, actor: str = "system", payload: dict[str, Any] | None = None) -> dict[str, Any]:
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        prev_hash = self._last_hash()
        entry: dict[str, Any] = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "event_type": event_type,
            "case_id": case_id,
            "actor": actor,
            "payload": payload or {},
            "prev_hash": prev_hash,
        }
        canonical = json.dumps(entry, sort_keys=True, separators=(",", ":")).encode("utf-8")
        entry["entry_hash"] = hashlib.sha256(canonical).hexdigest()
        with self.log_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(entry) + "\n")
        return entry
