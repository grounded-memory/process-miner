"""Local-only ingestion and privacy auditing for event logs."""

from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .ocel import (
    OcelAttribute, OcelEvent, OcelEventType, OcelLog, OcelObject, OcelObjectType,
    OcelRelationship, validate_ocel_log,
)

FORBIDDEN_FIELD_NAMES: frozenset[str] = frozenset({
    "manuscript_text", "prompt_text", "source_text", "private_notes",
    "raw_draft", "raw_prompt", "private_content", "full_text",
})
FORBIDDEN_PATH_PATTERNS: tuple[str, ...] = (
    "/workspace/books", "private-book-pipeline", "/private/", ".env", "manuscripts/",
)
_REDACTED = "[redacted]"


@dataclass
class PrivacyAuditReport:
    local_only: bool
    external_calls: int
    records_scanned: int
    fields_stripped: int
    paths_blocked: int
    violations: list[str]
    passed: bool
    timestamp: str
    checked_source: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _forbidden_field(value: Any) -> bool:
    return isinstance(value, str) and value.casefold() in FORBIDDEN_FIELD_NAMES


def _blocked_path(value: Any) -> bool:
    if not isinstance(value, str):
        return False
    normalized = value.casefold().replace("\\", "/")
    return any(pattern in normalized for pattern in FORBIDDEN_PATH_PATTERNS)


def sanitize_record(record: dict[str, Any]) -> tuple[dict[str, Any], int, int]:
    """Copy a JSON record, dropping forbidden fields and redacting blocked strings."""
    fields_stripped = paths_blocked = 0
    drop = object()

    def clean(value: Any) -> Any:
        nonlocal fields_stripped, paths_blocked
        if isinstance(value, dict):
            # OCEL attributes can also encode the field as a name/value entry.
            if "value" in value and _forbidden_field(value.get("name")):
                fields_stripped += 1
                return drop
            result = {}
            for key, item in value.items():
                if _forbidden_field(key):
                    fields_stripped += 1
                elif _blocked_path(key):
                    paths_blocked += 1
                else:
                    cleaned = clean(item)
                    if cleaned is not drop:
                        result[key] = cleaned
            return result
        if isinstance(value, list):
            return [item for entry in value if (item := clean(entry)) is not drop]
        if _blocked_path(value):
            paths_blocked += 1
            return _REDACTED
        return value

    cleaned = clean(record)
    return ({} if cleaned is drop else cleaned), fields_stripped, paths_blocked


def audit_ocel_log(log: OcelLog, *, source_label: str = "in-memory") -> PrivacyAuditReport:
    violations: list[str] = []

    def inspect(record: dict[str, Any], label: str) -> None:
        _, fields, paths = sanitize_record(record)
        if fields:
            violations.append(f"{label}: forbidden field ({fields})")
        if paths:
            violations.append(f"{label}: blocked path ({paths})")

    for label, items in (
        ("object", log.objects), ("event", log.events),
        ("object type", log.object_types), ("event type", log.event_types),
    ):
        for index, item in enumerate(items, 1):
            raw = asdict(item)
            if label.endswith(" type"):
                # Mark declarations as name/value entries for the same field rule.
                raw["attributes"] = [{**attr, "value": None} for attr in raw["attributes"]]
            inspect(raw, f"{label} {index}")
    inspect({"domain": log.domain, "tenant_id": log.tenant_id}, "log metadata")
    if _blocked_path(source_label):
        violations.append("source label: blocked path")
        source_label = _REDACTED
    return PrivacyAuditReport(
        local_only=True, external_calls=0, records_scanned=len(log.objects) + len(log.events),
        fields_stripped=0, paths_blocked=0, violations=violations, passed=not violations,
        timestamp=datetime.now(timezone.utc).isoformat(), checked_source=source_label,
    )


_ATTRIBUTE_TYPES = {str: "string", int: "integer", float: "float", bool: "boolean"}
_EVENT_FIELDS = {
    "id", "event_id", "type", "step", "activity", "time", "timestamp", "attributes", "attrs",
    "relationships", "object_id", "object_ids", "object_type", "book_id", "question_id", "qualifier",
}


class LocalLogAdapter:
    def load_jsonl_to_ocel(
        self, path: str | Path, *, domain: str = "book_pipeline", tenant_id: str = "tenant-local",
    ) -> tuple[OcelLog, PrivacyAuditReport]:
        """Read one event per line; accept explicit relationships or flat object IDs.

        Event attributes may be a mapping, OCEL name/value entries, or flat scalar fields.
        """
        log = OcelLog([], [], [], [], domain=domain, tenant_id=tenant_id)
        raw_path = os.fspath(path)
        if _blocked_path(raw_path):
            return self._blocked(log)
        resolved = Path(raw_path).resolve()
        if _blocked_path(str(resolved)):
            return self._blocked(log)

        default_type = {"book_pipeline": "book", "question_review": "question"}.get(domain, "object")
        objects: dict[str, OcelObject] = {}
        declarations: dict[str, dict[str, str]] = {}
        fields_stripped = paths_blocked = 0
        with resolved.open(encoding="utf-8") as stream:
            for line_no, line in enumerate(stream, 1):
                if not line.strip():
                    continue
                try:
                    record = json.loads(line)
                    if not isinstance(record, dict):
                        raise ValueError
                    record, stripped, blocked = sanitize_record(record)
                    fields_stripped += stripped
                    paths_blocked += blocked
                    event, linked = self._to_event(record, line_no, default_type)
                    for obj in linked:
                        if objects.setdefault(obj.id, obj).type != obj.type:
                            raise ValueError
                    attr_types = declarations.setdefault(event.type, {})
                    for attr in event.attributes:
                        attr_type = _ATTRIBUTE_TYPES[type(attr.value)]
                        if attr_types.setdefault(attr.name, attr_type) != attr_type:
                            raise ValueError
                    log.events.append(event)
                except (KeyError, TypeError, ValueError):
                    raise ValueError(f"Invalid event record on JSONL line {line_no}") from None

        log.objects = list(objects.values())
        log.object_types = [OcelObjectType(name, []) for name in sorted({obj.type for obj in log.objects})]
        log.event_types = [
            OcelEventType(name, [{"name": attr, "type": kind} for attr, kind in sorted(attrs.items())])
            for name, attrs in sorted(declarations.items())
        ]
        if validate_ocel_log(log):
            raise ValueError("JSONL events do not form a valid OCEL log")
        report = audit_ocel_log(log, source_label=resolved.name)
        report.fields_stripped = fields_stripped
        report.paths_blocked = paths_blocked
        return log, report

    @staticmethod
    def _blocked(log: OcelLog) -> tuple[OcelLog, PrivacyAuditReport]:
        report = audit_ocel_log(log, source_label=_REDACTED)
        report.paths_blocked = 1
        report.violations.append("input file: blocked path")
        report.passed = False
        return log, report

    @staticmethod
    def _to_event(record: dict[str, Any], line_no: int, default_type: str) -> tuple[OcelEvent, list[OcelObject]]:
        event = OcelEvent(
            record.get("id", record.get("event_id", f"event-{line_no}")),
            record.get("step", record.get("activity", record.get("type"))),
            record.get("time", record.get("timestamp")),
        )
        raw_attrs = record.get("attributes", record.get("attrs", {}))
        attrs = {key: val for key, val in record.items() if key not in _EVENT_FIELDS and type(val) in _ATTRIBUTE_TYPES}
        if isinstance(raw_attrs, list):
            attrs.update((entry["name"], entry["value"]) for entry in raw_attrs)
        elif isinstance(raw_attrs, dict):
            attrs.update(raw_attrs)
        else:
            raise ValueError
        event.attributes = [OcelAttribute(name, val) for name, val in sorted(attrs.items()) if type(val) in _ATTRIBUTE_TYPES]

        qualifier = record.get("qualifier", "related")
        object_type = record.get("object_type", default_type)
        links = record.get("relationships")
        if links is None:
            object_id = record.get("object_id", record.get("book_id", record.get("question_id")))
            ids = record.get("object_ids", [object_id] if object_id is not None else [])
            if not isinstance(ids, list):
                raise ValueError
            links = [{"objectId": item} for item in ids]
        if not isinstance(links, list):
            raise ValueError
        objects = []
        for link in links:
            if not isinstance(link, dict):
                raise ValueError
            obj_id = link.get("objectId", link.get("object_id"))
            obj_type = link.get("objectType", link.get("object_type", object_type))
            event.relationships.append(OcelRelationship(obj_id, link.get("qualifier", qualifier)))
            objects.append(OcelObject(obj_id, obj_type))
        return event, objects
