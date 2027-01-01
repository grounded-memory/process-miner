"""Typed OCEL 2.0 event logs and canonical evidence records."""

from __future__ import annotations

import json
import math
import re
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from decimal import Decimal
from pathlib import Path
from typing import Any

BOOK_PIPELINE_STEPS: tuple[str, ...] = (
    "plan", "sources", "prompts", "outsourcing_round", "editing", "blind_solve", "build", "checks",
)
QUESTION_REVIEW_STEPS: tuple[str, ...] = ("draft", "blind_solve", "mismatch", "revision")


@dataclass
class OcelAttribute:
    name: str
    value: str | int | float | bool


@dataclass
class OcelRelationship:
    object_id: str
    qualifier: str


@dataclass
class OcelObjectType:
    name: str
    attributes: list[dict[str, str]]


@dataclass
class OcelEventType:
    name: str
    attributes: list[dict[str, str]]


@dataclass
class OcelObject:
    id: str
    type: str
    attributes: list[OcelAttribute] = field(default_factory=list)


@dataclass
class OcelEvent:
    id: str
    type: str
    time: str
    attributes: list[OcelAttribute] = field(default_factory=list)
    relationships: list[OcelRelationship] = field(default_factory=list)


@dataclass
class OcelLog:
    object_types: list[OcelObjectType]
    event_types: list[OcelEventType]
    objects: list[OcelObject]
    events: list[OcelEvent]
    domain: str = "generic"
    tenant_id: str = "tenant-synthetic"


_ISO_DATETIME = re.compile(
    r"([0-9]{4}-[0-9]{2}-[0-9]{2}[Tt ](?:[01][0-9]|2[0-3]):[0-5][0-9]:[0-5][0-9])"
    r"(?:[.,]([0-9]+))?([Zz]|[+-](?:[01][0-9]|2[0-3]):?[0-5][0-9])?"
)
_ATTRIBUTE_TYPES = {"string", "integer", "float", "boolean", "time"}


def _timestamp_key(value: str) -> tuple[datetime, Decimal]:
    """Normalize offsets for ordering; interpret a naive timestamp as UTC."""
    match = _ISO_DATETIME.fullmatch(value) if isinstance(value, str) else None
    if match is None:
        raise ValueError("expected an ISO-8601 date and time")
    whole, fraction, offset = match.groups()
    if offset is None or offset in ("Z", "z"):
        offset = "+00:00"
    elif len(offset) == 5:
        offset = offset[:3] + ":" + offset[3:]
    parsed = datetime.fromisoformat(whole + offset).astimezone(timezone.utc)
    return parsed, Decimal("0." + fraction) if fraction else Decimal(0)


def load_ocel_json(path: str | Path) -> OcelLog:
    """Read the event-log projection; timed object attributes become name/value pairs."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))

    def attributes(row: dict[str, Any], *, timed: bool = False) -> list[OcelAttribute]:
        result = []
        for attr in row.get("attributes", []):
            if timed:
                _timestamp_key(attr["time"])
            result.append(OcelAttribute(attr["name"], attr["value"]))
        return result

    return OcelLog(
        object_types=[OcelObjectType(row["name"], row["attributes"]) for row in data["objectTypes"]],
        event_types=[OcelEventType(row["name"], row["attributes"]) for row in data["eventTypes"]],
        objects=[OcelObject(row["id"], row["type"], attributes(row, timed=True)) for row in data["objects"]],
        events=[
            OcelEvent(
                row["id"], row["type"], row["time"], attributes(row),
                [OcelRelationship(rel["objectId"], rel["qualifier"]) for rel in row.get("relationships", [])],
            )
            for row in data["events"]
        ],
        domain=data.get("x-grounded-domain", "generic"),
        tenant_id=data.get("x-grounded-tenant", "tenant-synthetic"),
    )


def dump_ocel_json(log: OcelLog, path: str | Path) -> None:
    """Write OCEL JSON, treating the model's untimed object attributes as initial values."""
    data = {
        "objectTypes": [asdict(item) for item in log.object_types],
        "eventTypes": [asdict(item) for item in log.event_types],
        "objects": [
            {"id": obj.id, "type": obj.type, "attributes": [
                {**asdict(attr), "time": "1970-01-01T00:00:00Z"} for attr in obj.attributes
            ]}
            for obj in log.objects
        ],
        "events": [
            {"id": event.id, "type": event.type, "time": event.time,
             "attributes": [asdict(attr) for attr in event.attributes],
             "relationships": [{"objectId": rel.object_id, "qualifier": rel.qualifier}
                               for rel in event.relationships]}
            for event in log.events
        ],
        "x-grounded-domain": log.domain,
        "x-grounded-tenant": log.tenant_id,
    }
    Path(path).write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")


def validate_ocel_log(log: OcelLog) -> list[str]:
    errors: list[str] = []

    def nonempty(value: Any) -> bool:
        return isinstance(value, str) and bool(value.strip())

    def rows(value: Any, label: str) -> list[Any]:
        if isinstance(value, list):
            return value
        errors.append(f"{label} must be a list")
        return []

    def unique(value: Any, seen: set[str], label: str) -> None:
        if not nonempty(value):
            errors.append(f"Missing or invalid {label}")
        elif value in seen:
            errors.append(f"Duplicate {label}: {value!r}")
        else:
            seen.add(value)

    def types(value: Any, cls: type, label: str) -> set[str]:
        seen: set[str] = set()
        for item in rows(value, f"{label}s"):
            if not isinstance(item, cls):
                errors.append(f"Invalid {label} declaration")
                continue
            unique(item.name, seen, f"{label} name")
            names: set[str] = set()
            for attr in rows(item.attributes, f"{label} attributes"):
                if not isinstance(attr, dict):
                    errors.append(f"Invalid {label} attribute declaration")
                    continue
                unique(attr.get("name"), names, f"{label} attribute name")
                datatype = attr.get("type")
                if not isinstance(datatype, str) or datatype not in _ATTRIBUTE_TYPES:
                    errors.append(f"Invalid {label} attribute type")
        return seen

    def check_record(item: OcelObject | OcelEvent, seen: set[str], declared: set[str], label: str) -> None:
        unique(item.id, seen, f"{label} ID")
        if not nonempty(item.type) or item.type not in declared:
            errors.append(f"Unknown or missing {label} type for {item.id!r}: {item.type!r}")
        for attr in rows(item.attributes, f"{label} attributes"):
            if not isinstance(attr, OcelAttribute) or not nonempty(attr.name):
                errors.append(f"Missing or invalid attribute name for {label} {item.id!r}")
            elif not isinstance(attr.value, (str, int, float, bool)) or (
                isinstance(attr.value, float) and not math.isfinite(attr.value)
            ):
                errors.append(f"Invalid attribute value for {label} {item.id!r}")

    object_types = types(log.object_types, OcelObjectType, "object type")
    event_types = types(log.event_types, OcelEventType, "event type")
    object_ids: set[str] = set()
    event_ids: set[str] = set()
    for obj in rows(log.objects, "objects"):
        if isinstance(obj, OcelObject):
            check_record(obj, object_ids, object_types, "object")
        else:
            errors.append("Invalid object record")
    for event in rows(log.events, "events"):
        if not isinstance(event, OcelEvent):
            errors.append("Invalid event record")
            continue
        check_record(event, event_ids, event_types, "event")
        try:
            _timestamp_key(event.time)
        except (ValueError, OverflowError):
            errors.append(f"Invalid ISO-8601 timestamp for event {event.id!r}")
        for rel in rows(event.relationships, "event relationships"):
            if not isinstance(rel, OcelRelationship):
                errors.append(f"Invalid relationship for event {event.id!r}")
                continue
            if not nonempty(rel.object_id) or rel.object_id not in object_ids:
                errors.append(f"Unknown relationship objectId for event {event.id!r}: {rel.object_id!r}")
            if not isinstance(rel.qualifier, str):
                errors.append(f"Missing or invalid relationship qualifier for event {event.id!r}")
    return errors


def format_event_record(event: OcelEvent) -> str:
    def token(value: Any, separators: str) -> str:
        if not isinstance(value, str):
            return json.dumps(value, allow_nan=False)
        if not value or any(not char.isprintable() or char in separators for char in value):
            return json.dumps(value, ensure_ascii=True)
        return value

    objects = ",".join(token(obj_id, ',"\\') for obj_id in sorted({rel.object_id for rel in event.relationships}))
    attrs = ",".join(
        f"{name}={value}" for name, value in sorted(
            (token(attr.name, ',="\\'), token(attr.value, ',="\\')) for attr in event.attributes
        )
    )
    return f"[{token(event.id, ']')}] time={token(event.time, '')} step={token(event.type, '')} objects={objects} attrs={attrs}"


def event_attr(event: OcelEvent, name: str, default: Any = None) -> Any:
    return next((attr.value for attr in event.attributes if attr.name == name), default)
